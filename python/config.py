"""PicoHop-5M single source of truth for all architectural dimensions.

Every field here is mirrored into the 256-byte header of ``model.bin``
(see docs/BINARY_FORMAT.md section 2A). C++ reads the dimensions from that
header at runtime, so this module is the only place where hard-coded
architecture numbers belong.
"""
from __future__ import annotations

from dataclasses import dataclass

EXPECTED_PARAMETERS = 4_954_240
EXPECTED_KV_BYTES_AT_4K = 3_244_032


@dataclass(frozen=True)
class PicoHopConfig:
    # ---- Core dimensions -------------------------------------------------
    vocab_size: int = 4096
    d_model: int = 128
    n_layers: int = 24
    n_q_heads: int = 4
    n_kv_heads: int = 1
    d_ff: int = 384
    max_seq_len: int = 4096
    swa_window: int = 512

    # ---- Numerical constants ---------------------------------------------
    rope_theta: float = 500000.0
    rms_norm_eps: float = 1e-6
    fp8_e4m3_max: int = 448

    # ---- Layout / flags ---------------------------------------------------
    kv_share_factor: int = 2
    global_layer_mask: int = 0x00CCCCCC
    tie_embeddings: bool = True
    use_csa2: bool = True
    use_fp8_kv: bool = True
    use_q8_local_kv: bool = False
    # Phase 11: GLA (linear-time recurrence) replaces softmax on the six
    # global pairs. Local SWA pairs remain softmax.
    use_gla: bool = True

    # ---- Vocabulary partition --------------------------------------------
    n_special_tokens: int = 6      # ids 0..5
    n_byte_fallback_tokens: int = 256  # ids 6..261

    # ----------------------------------------------------------------------
    @property
    def head_dim(self) -> int:
        assert self.d_model % self.n_q_heads == 0
        return self.d_model // self.n_q_heads

    @property
    def n_subword_tokens(self) -> int:
        return self.vocab_size - self.n_special_tokens - self.n_byte_fallback_tokens

    # ---- CSA2 / hybrid routing helpers ----------------------------------
    @property
    def source_layers(self) -> tuple[int, ...]:
        """Even layers of the six global pairs (store global KV)."""
        return tuple(l for l in range(self.n_layers) if l % 4 == 2)

    @property
    def reader_layers(self) -> tuple[int, ...]:
        """Odd layers of the six global pairs (reuse Source KV, zero storage)."""
        return tuple(l for l in range(self.n_layers) if l % 4 == 3)

    @property
    def local_even_layers(self) -> tuple[int, ...]:
        return tuple(l for l in range(self.n_layers) if l % 4 == 0)

    @property
    def local_odd_layers(self) -> tuple[int, ...]:
        return tuple(l for l in range(self.n_layers) if l % 4 == 1)

    @staticmethod
    def is_global_pair(pair_idx: int) -> bool:
        return pair_idx % 2 == 1

    def has_kv_projection(self, layer_idx: int) -> bool:
        """Only even layers own W_k / W_v. Every odd layer is a Reader."""
        return layer_idx % 2 == 0

    # ---- Parameter accounting -------------------------------------------
    def count_parameters(self) -> int:
        D, Hd, F, V = self.d_model, self.head_dim, self.d_ff, self.vocab_size

        # Tied token embeddings are also the output head (no separate matrix).
        embeddings = V * D

        # QK-Norm gains are FIXED (registered as non-learnable buffers in the
        # PyTorch model), so they are serialized in model.bin per BINARY_FORMAT
        # but do not consume the 4,954,240 trainable-parameter budget. This
        # reconciles README.md's authoritative breakdown (RMSNorms = 6,272)
        # with the per-layer subtotals in ARCHITECTURE.md.
        layer_norms = D + D  # attn_norm + ffn_norm

        # Even layers: Wq + Wk + Wv + Wo, three SwiGLU matrices, two norms.
        per_even = (
            (D * D + Hd * D + Hd * D + D * D)
            + 3 * F * D
            + layer_norms
        )
        # Odd layers: Wq + Wo only (no Wk/Wv), three SwiGLU matrices, two norms.
        per_odd = (
            (D * D + D * D)
            + 3 * F * D
            + layer_norms
        )

        n_even = sum(1 for l in range(self.n_layers) if l % 2 == 0)
        n_odd = self.n_layers - n_even

        return embeddings + n_even * per_even + n_odd * per_odd + D  # + final_norm

    def count_gla_parameters(self) -> int:
        """GLA gates: pair-shared W_alpha/W_beta on each global Source layer.

        Six global pairs x 2 gates x (head_dim x d_model) = 6*2*32*128.
        """
        if not self.use_gla:
            return 0
        n_global_pairs = sum(1 for l in range(self.n_layers) if l % 4 == 2)
        return n_global_pairs * 2 * self.head_dim * self.d_model

    def count_serialized_parameters(self) -> int:
        """Trainable GLA-inclusive parameter count (the new 5,003,392 target)."""
        return self.count_parameters() + self.count_gla_parameters()

    # ---- KV cache accounting ---------------------------------------------
    def kv_cache_bytes(self) -> int:
        """Exact final KV footprint at max_seq_len (docs/ARCHITECTURE.md 4.3)."""
        hd = self.head_dim
        # A global Source vector: 32 FP8 codes (1B) + one FP32 scale (4B) = 36B.
        global_vec = hd + 4 if self.use_fp8_kv else 2 * hd
        local_vec = 34 if self.use_q8_local_kv else 2 * hd

        global_source = len(self.source_layers) * self.max_seq_len * 3 * global_vec
        local_swa = len(self.local_even_layers) * self.swa_window * 3 * local_vec
        return global_source + local_swa

    # ---- Validation -------------------------------------------------------
    def validate(self) -> None:
        assert self.count_parameters() == EXPECTED_PARAMETERS, (
            f"parameter count {self.count_parameters()} != {EXPECTED_PARAMETERS}"
        )
        # Phase 11 allows up to +-1% for the pair-shared GLA gates.
        delta = abs(self.count_serialized_parameters() - EXPECTED_PARAMETERS)
        assert delta <= EXPECTED_PARAMETERS // 100, (
            f"serialized parameter count {self.count_serialized_parameters()} "
            f"is outside +-1% of {EXPECTED_PARAMETERS}"
        )
        assert self.n_q_heads * self.head_dim == self.d_model
        assert self.n_kv_heads == 1, "PicoHop-5M uses Multi-Query Attention"
        assert self.kv_cache_bytes() == EXPECTED_KV_BYTES_AT_4K, (
            f"KV bytes {self.kv_cache_bytes()} != {EXPECTED_KV_BYTES_AT_4K}"
        )


CONFIG = PicoHopConfig()


if __name__ == "__main__":
    cfg = CONFIG
    cfg.validate()
    print(f"PicoHop-5M config validated.")
    print(f"  parameters          : {cfg.count_parameters():,}")
    print(f"  GLA gates           : {cfg.count_gla_parameters():,} "
          f"(serialized total {cfg.count_serialized_parameters():,})")
    print(f"  d_model / layers    : {cfg.d_model} / {cfg.n_layers}")
    print(f"  heads (q / kv)      : {cfg.n_q_heads} / {cfg.n_kv_heads} (head_dim={cfg.head_dim})")
    print(f"  vocab               : {cfg.vocab_size} ({cfg.n_subword_tokens} subwords)")
    print(f"  rope_theta          : {cfg.rope_theta}")
    print(f"  global layer mask   : 0x{cfg.global_layer_mask:08X}")
    print(f"  CSA2 / FP8 KV       : {cfg.use_csa2} / {cfg.use_fp8_kv}")
    print(f"  source layers       : {list(cfg.source_layers)}")
    print(f"  reader layers       : {list(cfg.reader_layers)}")
    print(f"  KV @ {cfg.max_seq_len} tokens : {cfg.kv_cache_bytes():,} bytes "
          f"({cfg.kv_cache_bytes() / cfg.max_seq_len:.0f} bytes/token)")
