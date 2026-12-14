"""Serialize a PyTorch checkpoint into the 64-byte-aligned model.bin format.

FP8 KV scales are runtime metadata (BINARY_FORMAT.md section 2C) and are
computed at KV write time, not stored in model.bin.
"""
from __future__ import annotations

import argparse
import struct

import numpy as np
import torch

from config import CONFIG, PicoHopConfig

MAGIC = 0x354D4C53  # "SLM5"
HEADER_BYTES = 256


def _aligned(t: torch.Tensor, dtype: int) -> bytes:
    arr = t.detach().cpu().numpy()
    arr = np.ascontiguousarray(arr, dtype=np.float16 if dtype == 1 else np.float32)
    raw = arr.tobytes()
    return raw + (b"\x00" * ((-len(raw)) % 64))


def export_weights(model: torch.nn.Module, path: str, dtype: int = 1,
                   use_fp8_kv: bool = True, cfg: PicoHopConfig = CONFIG) -> int:
    assert dtype in (0, 1)
    version = 2 if cfg.use_gla else 1
    h = bytearray(HEADER_BYTES)
    fields = [
        (0x00, "I", MAGIC), (0x04, "I", version), (0x08, "I", dtype),
        (0x0C, "I", cfg.vocab_size), (0x10, "I", cfg.d_model),
        (0x14, "I", cfg.n_layers), (0x18, "I", cfg.n_q_heads),
        (0x1C, "I", cfg.n_kv_heads), (0x20, "I", cfg.d_ff),
        (0x24, "I", cfg.max_seq_len), (0x28, "I", cfg.swa_window),
        (0x2C, "I", cfg.kv_share_factor),
    ]
    for offset, fmt, value in fields:
        struct.pack_into("<" + fmt, h, offset, value)
    struct.pack_into("<f", h, 0x30, cfg.rope_theta)
    struct.pack_into("<f", h, 0x34, cfg.rms_norm_eps)
    for offset, value in [
        (0x38, cfg.global_layer_mask), (0x3C, int(cfg.tie_embeddings)),
        (0x40, int(cfg.use_csa2)), (0x44, int(use_fp8_kv)),
        (0x48, int(cfg.use_q8_local_kv)), (0x4C, cfg.fp8_e4m3_max),
    ]:
        struct.pack_into("<I", h, offset, value)
    # 0x50 stays the base trainable checksum (4,954,240). 0x58 flags the
    # +49,152 pair-shared GLA gates and version 2 payload.
    struct.pack_into("<Q", h, 0x50, cfg.count_parameters())
    struct.pack_into("<I", h, 0x58, int(cfg.use_gla))

    sd = model.state_dict()
    buf = bytearray(h)
    buf += _aligned(sd["tok_embeddings.weight"], dtype)
    buf += _aligned(sd["final_norm"], 0)  # norms are always float32

    for l in range(cfg.n_layers):
        p = f"layers.{l}."
        buf += _aligned(sd[p + "attn_norm"], 0)
        buf += _aligned(sd[p + "q_norm"], 0)
        buf += _aligned(sd[p + "k_norm"], 0)
        buf += _aligned(sd[p + "wq"], dtype)
        if l % 2 == 0:  # only even layers own W_k / W_v
            buf += _aligned(sd[p + "wk"], dtype)
            buf += _aligned(sd[p + "wv"], dtype)
        buf += _aligned(sd[p + "wo"], dtype)
        if cfg.use_gla and l % 4 == 2:
            # Pair-shared gates on the global Source layer, read by its Reader.
            buf += _aligned(sd[p + "w_alpha"], dtype)
            buf += _aligned(sd[p + "w_beta"], dtype)
        buf += _aligned(sd[p + "ffn_norm"], 0)
        buf += _aligned(sd[p + "w_gate"], dtype)
        buf += _aligned(sd[p + "w_up"], dtype)
        buf += _aligned(sd[p + "w_down"], dtype)

    with open(path, "wb") as f:
        f.write(buf)
    return len(buf)


def read_model_bin(path: str, template=None, cfg: PicoHopConfig = CONFIG):
    """Read back a model.bin into a PyTorch state_dict (used by parity tests)."""
    with open(path, "rb") as f:
        data = f.read()
    if len(data) < 256 or struct.unpack_from("<I", data, 0)[0] != MAGIC:
        raise ValueError(f"{path}: bad model.bin magic")
    version = struct.unpack_from("<I", data, 4)[0]
    dtype = struct.unpack_from("<I", data, 8)[0]
    use_gla = bool(struct.unpack_from("<I", data, 0x58)[0]) if version >= 2 else False
    pos = 256

    def read(n: int, force_f32: bool = False) -> torch.Tensor:
        nonlocal pos
        elem = 4 if (force_f32 or dtype == 0) else 2
        np_dtype = "<f4" if elem == 4 else "<f2"
        arr = np.frombuffer(data, dtype=np_dtype, count=n, offset=pos)
        pos += (-n * elem) % 64 + n * elem
        return torch.from_numpy(np.asarray(arr, dtype=np.float32).copy())

    sd = {
        "tok_embeddings.weight": read(cfg.vocab_size * cfg.d_model),
        "final_norm": read(cfg.d_model, True),
    }
    for l in range(cfg.n_layers):
        p = f"layers.{l}."
        sd[p + "attn_norm"] = read(cfg.d_model, True)
        sd[p + "q_norm"] = read(cfg.head_dim, True)
        sd[p + "k_norm"] = read(cfg.head_dim, True)
        sd[p + "wq"] = read(cfg.d_model * cfg.d_model)
        if l % 2 == 0:
            sd[p + "wk"] = read(cfg.head_dim * cfg.d_model)
            sd[p + "wv"] = read(cfg.head_dim * cfg.d_model)
        sd[p + "wo"] = read(cfg.d_model * cfg.d_model)
        if use_gla and l % 4 == 2:
            sd[p + "w_alpha"] = read(cfg.head_dim * cfg.d_model)
            sd[p + "w_beta"] = read(cfg.head_dim * cfg.d_model)
        sd[p + "ffn_norm"] = read(cfg.d_model, True)
        sd[p + "w_gate"] = read(cfg.d_ff * cfg.d_model)
        sd[p + "w_up"] = read(cfg.d_ff * cfg.d_model)
        sd[p + "w_down"] = read(cfg.d_model * cfg.d_ff)
    if template is not None:  # restore the PyTorch parameter shapes
        for key, value in sd.items():
            if key in template:
                sd[key] = value.reshape(template[key].shape)
    return sd


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", default="model.bin")
    ap.add_argument("--dtype", choices=["fp16", "fp32"], default="fp16")
    ap.add_argument("--no-fp8-kv", action="store_true")
    args = ap.parse_args()

    from model import PicoHopModel
    model = PicoHopModel()
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state)
    n = export_weights(model, args.out, 1 if args.dtype == "fp16" else 0,
                       use_fp8_kv=not args.no_fp8_kv)
    print(f"wrote {args.out}: {n:,} bytes")
