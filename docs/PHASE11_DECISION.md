# Phase 11 Decision: Linear-Time Recurrence for the Global Pairs

## 1. Research summary

| Candidate | Complexity | Backward cost | CPU validation | Fit |
|---|---|---|---|---|
| **GLA** (Yang et al. 2023, arXiv:2312.06635) | O(S·d²) state update, O(S·d) readout | Elementwise `dS = diag(α)·dS`, rank-1 `dK`,`dV`; no S×S matrix | Recurrent form is pure elementwise + small matvec; `neural-api` reports 100% exact recall on the overwrite task | **Best** |
| DeltaNet / Gated DeltaNet | O(S·d²) | Adds a `(I − βkkᵀ)` inverse-style correction per step | ggml has a Gated DeltaNet kernel | Better recall, more backward complexity |
| RACE attention (ICLR 2026) | Linear via LSH | LSH buckets must be differentiated through | 75M tokens on Xeon | Best quality, most implementation risk |
| NoMAD-Attention (NeurIPS 2024) | Still O(S²) | Softmax backward retained | 2× on LLaMA-7B @16K | Kernel-level, not architectural |
| AFT | O(S²·D) elementwise | Simpler, but no matmul-free score | Less validated | Does not remove O(S²) |
| RWKV WKV | O(S·d) diagonal | Very cheap | Yes | State is a vector: too weak for multi-hop pointer tasks |

**Decision: GLA.** Criteria in order: (a) its backward is elementwise/rank-1 on AVX1 without FMA; (b) it is the linear-attention family with the strongest published recall results (length generalization and recall-intensive tasks); (c) parameter overhead is small and reconcilable; (d) it reuses the existing Q/K/V/O projections and the per-pair sharing already in CSA2.

References used: arXiv:2312.06635 (recurrent form §4.1, chunkwise algorithms 3 and 6), the GLA talk slides (diagonal transition matrix ⇒ O(Ld) cumulative product), and the BLIS/AVX1 notes used earlier for the GEMM.

## 2. Recurrence math

For a global layer `l`, per KV channel `d = 32`:

```
α_t = sigmoid(W_α x̂_t),  β_t = sigmoid(W_β x̂_t)
S_t = diag(α_t) S_{t−1} + (β_t ⊙ k_t) v_tᵀ        S ∈ R^{32×32}
y_t[h] = S_tᵀ q_t[h]                              h = 0..3
```

Backward (with `dS` accumulated from the readout `Σ_h q_t[h] ⊗ dy_t[h]`):

```
dS_{t−1} += diag(α_t) dS_t
dK_t  = β_t ⊙ (dS_t v_t)
dV_t  = (β_t ⊙ k_t)ᵀ dS_t
dα_t  = rowsum(dS_t ⊙ S_{t−1})
dβ_t  = k_t ⊙ (dS_t v_t)
```

All terms are elementwise or rank-1; no S×S tensor is ever materialized.

## 3. Parameter reconciliation

Current global pairs: 6 × (40,960 even + 32,768 odd) = **442,368**.

GLA keeps the CSA2 per-pair sharing of `W_k`/`W_v` and shares the gates within the pair:

- per pair: even `Wq+Wk+Wv+Wo` (40,960) + odd `Wq+Wo` (32,768) + `Wα+Wβ` (2 × 32×128 = 8,192) = 81,920
- 6 pairs = **491,520**
- added: 491,520 − 442,368 = **49,152**

49,152 / 4,954,240 = **0.992%** → total 5,003,392, inside the ±1% allowance. No `d_ff` trim is required; `d_ff` stays 384.

## 4. Implementation plan

1. `gla_forward` / `gla_backward` in `cpp/src/backward.cpp`, state `[32×32]` per layer, AVX1 for the elementwise update and the readout.
2. Gate weights in `LayerWeights` (`w_alpha`, `w_beta`) plus the binary-format extension (documented in `BINARY_FORMAT.md`).
3. PyTorch reference in `python/model.py` for parity.
4. Gates: finite-difference check on the recurrence, 32-token forward parity, 4K full-model parity.
5. Speed gate: Stage 1 ≥ 444 tok/s, Stage 2 ≥ 138 tok/s, else no tag.

## 5. Status

Implemented and verified in the working tree. See `RESULTS.md` §10 for the
measured gates and honest throughput numbers. Summary: all correctness and
parity gates pass; Stage 2 is 2.54× the PyTorch baseline (gate ✅), Stage 1 is
0.85× (gate ❌), so the GLA implementation is committed without a `v0.3.0` tag.
