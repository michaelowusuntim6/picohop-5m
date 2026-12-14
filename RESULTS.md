# PicoHop-5M — Verified Results (v0.1.0)

A 4.95M-parameter hybrid language model that trains in PyTorch and runs inference in pure C++17 with no GPU. This document records every verified number, measured benchmark, and reproduce command.

**Release date:** 2026-12-14
**Commit:** a8a6a50 (last pre-release verified commit; release tag `v0.1.0` points to the merge commit — see `git rev-parse v0.1.0`)
**Tag:** v0.1.0
**Hardware:** Intel Core i5-3210M (Ivy Bridge, 2012), AVX1 only (no AVX2, no FMA), 15.5 GB DDR3-1600

## 1. Model at a glance

| Property | Value |
|---|---|
| Trainable parameters | 4,954,240 |
| Serialized parameter-equivalents | 4,955,776 (trainable + 1,536 fixed QK-Norm buffers) |
| Layers | 24 (12 Source/Reader global pairs + 12 local SWA pairs) |
| Hidden size | 128 |
| Attention | MQA (4 query heads, 1 KV head, head_dim = 32) |
| Context length | 4,096 tokens |
| Vocabulary | 4,096 (trie longest-match + UTF-8 byte fallback) |
| Positional encoding | RoPE, theta = 500,000 |
| KV cache at 4,096 tokens | **3,244,032 bytes (3.24 MB, 792 B/token)** |
| Weight file size (FP16) | ~9.9 MB |

## 2. Verified correctness

All gates pass on this hardware. Reproduce with `bash scripts/run_pipeline.sh --smoke-test`.

| Test | Threshold | Measured | Pass |
|---|---|---|---|
| CMake build | zero warnings (`-Wall -Wextra`) | 0 warnings | ✅ |
| `test_tokenizer` | 23/23 cases | 23/23 | ✅ |
| `test_kv_cache` | all cases | 15/15, 3,244,032 B total, readers 0 B | ✅ |
| PyTorch↔C++ parity (FP16) | max_abs_diff < 1e-4 | **9.164e-6** | ✅ |
| PyTorch↔C++ parity (FP8) | max_abs_diff < 0.01 | **8.467e-5** | ✅ |
| Parameter assertion | 4,954,240 | 4,954,240 | ✅ |

## 3. Measured training throughput (this laptop)

Measured with `scripts/bench_train.py` on the i5-3210M. These are **real forward+backward step times**, not extrapolations from FLOPs.

### Stage 1 (1,024-token context, batch 4)

| Metric | Value |
|---|---|
| Steps measured | 200 (excl. 5 warmup) |
| Tokens processed | 819,200 |
| Wall time | 2763.943 s |
| **Throughput** | **296.39 tok/s** |
| Peak RSS | 1557.53 MB |
| Avg CPU utilization | 97.45% (of 4 logical cores) |

### Stage 2 (4,096-token context, batch 1)

| Metric | Value |
|---|---|
| Steps measured | 50 (excl. 5 warmup) |
| Tokens processed | 204,800 |
| Wall time | 2218.27 s |
| **Throughput** | **92.32 tok/s** |
| Peak RSS | 2539.13 MB |
| Avg CPU utilization | 92.23% |

### Extrapolated full-training time

The "full" training recipe in README §5 targets **20M Stage-1 tokens + 3.5M Stage-2 tokens**.

| Stage | Target tokens | Measured tok/s | **Extrapolated time** |
|---|---|---|---|
| Stage 1 (1K) | 20,000,000 | 296.39 | **18.74 hours** |
| Stage 2 (4K) | 3,500,000 | 92.32 | **10.53 hours** |
| **Total** | 23,500,000 | — | **29.28 hours (1.22 days)** |

*(Extrapolations are linear from the bounded benchmark above. Real training will differ slightly due to optimizer state, gradient accumulation, and dataloader overhead.)*

## 4. Measured inference throughput (this laptop, random weights)

Prefill and decode measured with `bin/infer` on the release build. Random weights are fine — this measures the **compute path**, not output quality.

| Context length | Prefill tok/s | Prefill time (s) |
|---|---|---|
| 512 | 93.40 | 5.4816 |
| 1,024 | 79.41 | 12.8947 |
| 2,048 | 60.64 | 33.7726 |
| 4,096 | 39.64 | 103.3267 |

**Decode:** 147.53 tok/s, 6.78 ms/token.

## 5. KV cache breakdown (verified by `test_kv_cache`)

| Component | Slots | Tokens/slot | Bytes/token | Total bytes |
|---|---|---|---|---|
| Global Source (FP8 E4M3, 6 even layers 2,6,10,14,18,22) | 6 | 4,096 | 108 | 2,654,208 |
| Global Reader (odd layers 3,7,11,15,19,23) | 6 | 4,096 | 0 | 0 |
| Local SWA (FP16, ring buffer, all 12 local layers) | 6 | 512 | 192 | 589,824 |
| **Total** | | | **792** | **3,244,032** |

**The three optimizations that produce this number:**
1. **MQA (1 KV head)** → 4× reduction over MHA at the same d_model
2. **Hybrid global/SWA** (1:1) → SWA caps local slots at 512 tokens (constant, not O(S))
3. **FP8 E4M3 on global KV** → 44% smaller than FP16 (36 B/vector vs 64 B/vector)

CSA2 Source/Reader routing is a **compute** optimization (reader layers skip K/V projections entirely) and produces **0 additional bytes** — the "readers reuse even-layer KV" pattern was already zero-allocation in the pre-CSA2 design.

## 6. What's in this release

- ✅ Complete Python + C++17 implementation of the architecture in `docs/ARCHITECTURE.md`
- ✅ PyTorch model with **strict parity** to C++ engine (9.16e-6 FP16, 8.47e-5 FP8)
- ✅ C++ inference engine: trie tokenizer, mmap shard loader, FP8/FP16 hybrid KV cache, CSA2 routing
- ✅ Two-stage training loop with sampled softmax and count-aware embedding LR
- ✅ Synthetic NIAH + multi-hop pointer chasing + variable tracking data generator
- ✅ 15 KV cache tests, 23 tokenizer tests, 1 parity test — all passing
- ✅ Documented spec (`README.md`, `ARCHITECTURE.md`, `BINARY_FORMAT.md`, `AGENT_TASKS.md`, `Project_layout.md`)

**Not included:** trained weights. This is a verified *implementation*, not a trained *model*. Training on this laptop takes 1.22 days; training on a rented cloud CPU takes roughly 1/5th of that.

## 7. Reproducing these results

```bash
git clone https://github.com/michaelowusuntim6/picohop-5m
cd picohop-5m
git checkout v0.1.0

# Build
bash scripts/build_cpp.sh

# Run tests
./bin/test_tokenizer
./bin/test_kv_cache
.venv/bin/python tests/test_parity.py

# Re-measure benchmarks (takes ~85 minutes on this laptop)
.venv/bin/python scripts/bench_train.py --mode both
```

## 8. License

Apache 2.0 — LICENSE file is not included in this release.

## 9. Bare-Metal C++ Training Engine (working tree, not released)

A hand-written C++17 training engine (`bin/train`) with an analytic backward pass,
AVX1-tuned GEMM, fused kernels and a persistent pthread pool. **The 1.5× training
speedup gate was NOT met**, so no `v0.2.0` tag exists; these numbers are honest
measurements on the i5-3210M.

### Verified correctness

| Check | Result |
|---|---|
| Finite-difference gradient check (double-precision reference) | max_rel 1.78e-5 / 1.88e-5 / 2.61e-5 (L=2 / L=4 / full model), threshold 1e-4 ✅ |
| GEMM correctness (16 shapes incl. 4096×128×128) | max_abs_diff < 2.1e-6 ✅ |
| Fused kernels vs unfused | RMSNorm 2.4e-7, SwiGLU 6.0e-8 (5.0× faster), softmax+CE 0.0, AdamW 9.3e-10 ✅ |
| PyTorch↔C++ parity (unchanged) | FP16 1.006e-5, FP8 8.607e-5 ✅ |

### Training throughput (batch 4 × 1024, measured with `bin/train`)

| Threads | tok/s | ms/step |
|---|---|---|
| 1 | 107.2 | 38,206 |
| 2 | 142.6 | 28,732 |
| 4 | **173.9** | 23,550 |
| PyTorch baseline | 296.39 | 13,800 |

4-thread scaling = 1.62× over 1 thread (thread-scaling target ≥1.6× ✅), but
Stage 1 is **0.59×** the PyTorch baseline (speedup gate ≥1.5× ❌). At the full
4,096-token context the engine measures **75.3 tok/s** vs the 92.32 PyTorch
baseline (**0.82×**, gate ❌).

### Parallel prefill (shipped and measured)

| Context | Baseline (per-token) | Parallel prefill | Speedup |
|---|---|---|---|
| 512 | 93.40 tok/s | 464.54 tok/s | 4.98× |
| 1,024 | 79.41 tok/s | 323.46 tok/s | 4.07× |
| 2,048 | 60.64 tok/s | 237.58 tok/s | 3.92× |
| 4,096 | 39.64 tok/s | 146.11 tok/s | **3.69×** ✅ |

### Why training is slower than PyTorch

The attention path in the training engine is still scalar (no SIMD dot products)
and the backward is O(S²) per head; the GEMMs are already faster than PyTorch's
AVX1 fallback (peak 25.4 GFLOP/s). Per-token throughput at batch 1 (172 tok/s) is
actually higher than PyTorch's per-microbatch rate (74 tok/s), but PyTorch's
batched 4×1024 step amortizes better. Reaching 444 tok/s would need a SIMD,
tile-parallel attention backward.

### What is in the tree

`cpp/src/train.cpp` (`bin/train`), `cpp/src/backward.cpp`, `cpp/src/gemm.cpp`,
`cpp/src/kernels.cpp`, `cpp/src/thread_pool.cpp`, `tests/test_gemm.cpp`,
`tests/test_kernels.cpp`, `tests/test_backward.cpp`, `docs/BASELINE_PROFILE.md`.
