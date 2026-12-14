"""PyTorch implementation of PicoHop-5M (bit-compatible with cpp/src/model.cpp).

All arithmetic is float32. QK-Norm gains are fixed buffers (not trainable).
The base model has 4,954,240 trainable parameters; the six global pairs add
49,152 pair-shared GLA gate parameters, so ``sum(p.numel()) == 5,003,392``.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from config import CONFIG, PicoHopConfig

# ---------------------------------------------------------------------------
# FP8 E4M3 (FN, max finite 448) emulation, matching cpp/src/fp8_kv.cpp
# ---------------------------------------------------------------------------


def _e4m3_decode(code: int) -> float:
    sign = -1.0 if code & 0x80 else 1.0
    e = (code >> 3) & 0x0F
    m = code & 7
    if e == 15 and m == 7:  # NaN code -> finite placeholder
        return 0.0
    if e == 0:
        return sign * m * (2.0 ** -9)
    return sign * (1.0 + m / 8.0) * (2.0 ** (e - 7))


_ALL_CODES = np.array([i for i in range(256) if i not in (0x7F, 0xFF)], dtype=np.int64)
_ALL_VALUES = np.array([_e4m3_decode(int(i)) for i in _ALL_CODES], dtype=np.float64)
_ORDER = np.argsort(_ALL_VALUES)
_SORTED_VALUES = _ALL_VALUES[_ORDER]
_SORTED_CODES = _ALL_CODES[_ORDER]
_BY_CODE = np.zeros(256, dtype=np.float64)
_BY_CODE[_ALL_CODES] = _ALL_VALUES


def fp8_quantize_dequantize(x: torch.Tensor) -> torch.Tensor:
    """Scale = max(amax/448, 1e-12), all-zero rows use scale 1.0."""
    a = x.detach().cpu().numpy().astype(np.float32)
    amax = np.max(np.abs(a), axis=-1, keepdims=True)
    scale = np.where(
        amax > 0,
        np.maximum(amax / np.float32(448), np.float32(1e-12)),
        np.float32(1.0),
    ).astype(np.float32)
    y = a / scale
    hi = np.clip(np.searchsorted(_SORTED_VALUES, y), 0, len(_SORTED_VALUES) - 1)
    lo = np.clip(hi - 1, 0, len(_SORTED_VALUES) - 1)
    d_hi = np.abs(_SORTED_VALUES[hi] - y)
    d_lo = np.abs(_SORTED_VALUES[lo] - y)
    choose_hi = d_hi < d_lo
    tie = d_hi == d_lo
    choose_hi = np.where(tie, (_SORTED_CODES[hi] % 2) == 0, choose_hi)
    codes = np.where(choose_hi, _SORTED_CODES[hi], _SORTED_CODES[lo])
    out = (_BY_CODE[codes] * scale).astype(np.float32)
    return torch.from_numpy(out).to(x.device)


def quantize_kv(x: torch.Tensor, use_fp8_kv: bool) -> torch.Tensor:
    """Round-trip a [T, head_dim] K/V tensor through the selected KV format."""
    if use_fp8_kv:
        return fp8_quantize_dequantize(x)
    return x.half().float()  # local + FP16-mode global slots


# ---------------------------------------------------------------------------
# Operations shared with the C++ engine
# ---------------------------------------------------------------------------


def rmsnorm(x: torch.Tensor, g: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * g


def apply_rope(v: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """v [..., head_dim]; cos/sin [T, head_dim/2]. RMSNorm happens before this."""
    shape = v.shape[:-1]
    npairs = v.shape[-1] // 2
    v = v.view(*shape, npairs, 2)
    a, b = v[..., 0], v[..., 1]
    view_shape = (v.shape[0],) + (1,) * (len(shape) - 1) + (npairs,)
    c = cos[:v.shape[0]].reshape(view_shape)
    s = sin[:v.shape[0]].reshape(view_shape)
    out = torch.stack((a * c - b * s, a * s + b * c), dim=-1)
    return out.reshape(*shape, npairs * 2)


class PicoHopLayer(nn.Module):
    def __init__(self, cfg: PicoHopConfig, layer_idx: int):
        super().__init__()
        D, Hq, hd, F = cfg.d_model, cfg.n_q_heads, cfg.head_dim, cfg.d_ff
        self.layer_idx = layer_idx
        self.has_kv = (layer_idx % 2 == 0)
        self.global_pair = ((layer_idx // 2) % 2 == 1)
        # GLA gates live on the global Source (even) layer and are shared with
        # its Reader, matching the C++ pair-shared layout.
        self.has_gla = (layer_idx % 4 == 2)

        self.attn_norm = nn.Parameter(torch.ones(D))
        self.ffn_norm = nn.Parameter(torch.ones(D))
        # Fixed QK-Norm gains: serialized in model.bin but not trainable.
        self.register_buffer("q_norm", torch.ones(hd), persistent=True)
        self.register_buffer("k_norm", torch.ones(hd), persistent=True)

        self.wq = nn.Parameter(torch.empty(Hq * hd, D))
        if self.has_kv:
            self.wk = nn.Parameter(torch.empty(hd, D))
            self.wv = nn.Parameter(torch.empty(hd, D))
        if self.has_gla:
            self.w_alpha = nn.Parameter(torch.empty(hd, D))
            self.w_beta = nn.Parameter(torch.empty(hd, D))
        self.wo = nn.Parameter(torch.empty(D, Hq * hd))
        self.w_gate = nn.Parameter(torch.empty(F, D))
        self.w_up = nn.Parameter(torch.empty(F, D))
        self.w_down = nn.Parameter(torch.empty(D, F))

    def init_weights(self, std: float) -> None:
        for name, p in self.named_parameters():
            if name in ("w_alpha", "w_beta"):
                # sigmoid(0) = 0.5: neutral forget/write gates at init.
                nn.init.zeros_(p)
            elif name.endswith("_norm"):
                nn.init.ones_(p)
            else:
                nn.init.normal_(p, mean=0.0, std=std)


class PicoHopModel(nn.Module):
    def __init__(self, cfg: PicoHopConfig = CONFIG):
        super().__init__()
        self.cfg = cfg
        self.tok_embeddings = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.final_norm = nn.Parameter(torch.ones(cfg.d_model))
        self.layers = nn.ModuleList([PicoHopLayer(cfg, l) for l in range(cfg.n_layers)])

        hd = cfg.head_dim
        npairs = hd // 2
        t = np.arange(cfg.max_seq_len, dtype=np.float64)[:, None]
        i = np.arange(npairs, dtype=np.float64)[None, :]
        freq = np.power(cfg.rope_theta, -2.0 * i / hd)
        angle = t * freq
        self.register_buffer("rope_cos", torch.from_numpy(np.cos(angle)).float(), persistent=False)
        self.register_buffer("rope_sin", torch.from_numpy(np.sin(angle)).float(), persistent=False)

        self.init_weights()

    def init_weights(self, std: float = 0.02) -> None:
        nn.init.normal_(self.tok_embeddings.weight, mean=0.0, std=std)
        nn.init.ones_(self.final_norm)
        for layer in self.layers:
            layer.init_weights(std)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, tokens: torch.Tensor, use_fp8_kv: Optional[bool] = None,
                return_all: bool = False, return_hidden: bool = False) -> torch.Tensor:
        """Vectorized forward; returns logits [T, V] (or last-position [V]).

        With return_hidden=True, returns the pre-final-norm residual stream
        [T, D] instead (used by the sampled-candidate training loss).
        """
        cfg = self.cfg
        if use_fp8_kv is None:
            use_fp8_kv = cfg.use_fp8_kv
        if tokens.dim() == 2:  # accept [1, T] as well as [T]
            if tokens.shape[0] != 1:
                raise ValueError("PicoHopModel.forward supports batch size 1 only")
            tokens = tokens[0]
        T = tokens.shape[0]
        assert 0 < T <= cfg.max_seq_len
        N = cfg.n_q_heads
        hd = cfg.head_dim
        eps = cfg.rms_norm_eps
        scale = 1.0 / math.sqrt(hd)
        pos = torch.arange(T, device=tokens.device)
        cos, sin = self.rope_cos[:T], self.rope_sin[:T]
        rows = torch.arange(T, device=tokens.device)

        x = self.tok_embeddings(tokens).float()
        global_k0: dict[int, torch.Tensor] = {}
        global_k1: dict[int, torch.Tensor] = {}
        global_v: dict[int, torch.Tensor] = {}
        local_k0: dict[int, torch.Tensor] = {}
        local_k1: dict[int, torch.Tensor] = {}
        local_v: dict[int, torch.Tensor] = {}

        for l, layer in enumerate(self.layers):
            xn = rmsnorm(x, layer.attn_norm, eps)
            q = (xn @ layer.wq.t()).view(T, N, hd)
            q = apply_rope(rmsnorm(q, layer.q_norm, eps), cos, sin)

            if layer.has_kv:
                k_raw = xn @ layer.wk.t()
                v_raw = xn @ layer.wv.t()
                k0 = apply_rope(rmsnorm(k_raw, layer.k_norm, eps), cos, sin)
                k1 = apply_rope(rmsnorm(k_raw, self.layers[l + 1].k_norm, eps), cos, sin)
                if layer.global_pair and cfg.use_gla:
                    # GLA keeps unquantized K/V (no KV cache on global pairs).
                    vq = v_raw
                else:
                    # Only global Source slots use FP8; local SWA stays FP16.
                    kv_fp8 = use_fp8_kv and layer.global_pair
                    k0 = quantize_kv(k0, kv_fp8)
                    k1 = quantize_kv(k1, kv_fp8)
                    vq = quantize_kv(v_raw, kv_fp8)
                slot = (l - 2) // 4 if layer.global_pair else l // 4
                if layer.global_pair:
                    global_k0[slot], global_k1[slot], global_v[slot] = k0, k1, vq
                else:
                    local_k0[slot], local_k1[slot], local_v[slot] = k0, k1, vq

            if layer.global_pair and cfg.use_gla:
                # Linear-time recurrence: S_t = diag(alpha) S_{t-1} + kbar v^T.
                # K/V here are the unquantized pair-shared tensors, matching
                # cpp/src/backward.cpp and the inference path.
                slot = (l - 2) // 4 if layer.has_kv else (l - 3) // 4
                K = global_k0[slot] if layer.has_kv else global_k1[slot]
                V = global_v[slot]
                gate_layer = layer if layer.has_kv else self.layers[l - 1]
                gate_alpha = torch.sigmoid(xn @ gate_layer.w_alpha.t())
                gate_beta = torch.sigmoid(xn @ gate_layer.w_beta.t())
                state = torch.zeros(hd, hd, dtype=x.dtype, device=x.device)
                outs = []
                for t in range(T):
                    state = gate_alpha[t].unsqueeze(1) * state + torch.outer(
                        gate_beta[t] * K[t], V[t])
                    outs.append(q[t] @ state)
                o = torch.stack(outs, dim=0).reshape(T, N * hd)
                x = x + o @ layer.wo.t()
                xf = rmsnorm(x, layer.ffn_norm, eps)
                down = (torch.nn.functional.silu(xf @ layer.w_gate.t())
                        * (xf @ layer.w_up.t())) @ layer.w_down.t()
                x = x + down
                continue

            if layer.global_pair:
                slot = (l - 2) // 4 if layer.has_kv else (l - 3) // 4
                K = global_k0[slot] if layer.has_kv else global_k1[slot]
                V = global_v[slot]
                mask = rows[:, None] >= rows[None, :]
            else:
                slot = l // 4
                K = local_k0[slot] if layer.has_kv else local_k1[slot]
                V = local_v[slot]
                mask = (rows[:, None] >= rows[None, :]) & (
                    rows[:, None] - rows[None, :] < cfg.swa_window
                )

            scores = torch.einsum("thd,jd->thj", q, K) * scale
            scores = scores.masked_fill(~mask[:, None, :], float("-inf"))
            alpha = torch.softmax(scores, dim=-1)
            o = torch.einsum("thj,jd->thd", alpha, V).reshape(T, N * hd)
            x = x + o @ layer.wo.t()

            xf = rmsnorm(x, layer.ffn_norm, eps)
            gate = xf @ layer.w_gate.t()
            up = xf @ layer.w_up.t()
            down = (torch.nn.functional.silu(gate) * up) @ layer.w_down.t()
            x = x + down

        if return_hidden:
            return x
        y = rmsnorm(x, self.final_norm, eps)
        logits = y @ self.tok_embeddings.weight.t()
        return logits if return_all else logits[-1]


def build_model(cfg: PicoHopConfig = CONFIG, std: float = 0.02) -> PicoHopModel:
    model = PicoHopModel(cfg)
    model.init_weights(std)
    assert model.count_parameters() == cfg.count_serialized_parameters()
    return model
