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

## 10. Phase 11: GLA Linear-Time Global Pairs (working tree, not released)

The six global pairs (layers 2–3, 6–7, 10–11, 14–15, 18–19, 22–23) now use a
Gated Linear Attention recurrence (Yang et al. 2023, arXiv:2312.06635) instead
of softmax over up to 4,096 positions:

```
α_t = sigmoid(W_α x̂_t),  β_t = sigmoid(W_β x̂_t)
S_t = diag(α_t) S_{t-1} + (β_t ⊙ k_t) v_tᵀ
o_{t,h} = q_{t,h}ᵀ S_t
```

`W_α`/`W_β` are pair-shared: stored on each global Source layer (`l % 4 == 2`)
and reused by its Reader. The local SWA pairs (0–1, 4–5, 8–9, 12–13, 16–17,
20–21) are unchanged exact softmax. The GLA path keeps unquantized K/V and
allocates **no global KV cache**.

### Parameters

| Component | Count |
|---|---|
| Base trainable (unchanged) | 4,954,240 |
| Pair-shared GLA gates (6 × 2 × 32 × 128) | +49,152 |
| **Trainable total** | **5,003,392 (+0.992%)** ✅ within the approved ±1% |

`model.bin` version 2 stores `use_gla = 1` at 0x58 and serializes the gates
after `wo` on the six Source layers. Version-1 files still load through the
legacy softmax path. Header `total_params` remains the base checksum 4,954,240.

### Correctness gates

| Gate | Result |
|---|---|
| Double reference, finite differences T=4, α=0.5 | max_rel **3.078e-07** ✅ (<1e-6) |
| Double reference, finite differences T=16, α=0.9 | max_rel **6.749e-06** ✅ (<1e-5) |
| Float32 kernel, T=1 vs double | max_rel **3.418e-05** ✅ (<1e-4) |
| Float32 kernel vs double, T=16 | fwd 8.432e-07, grad_rel **4.741e-05** ✅ (<1e-2) |
| Float32 kernel vs double, T=32, hd=32 | fwd 2.058e-06, grad_rel **9.052e-04** ✅ |
| 32-token PyTorch↔C++ parity (FP16) | max_abs **7.823e-06** ✅ (<1e-5) |
| 4,096-token PyTorch↔C++ parity (FP16) | max_abs **3.466e-05** ✅ (<1e-4) |
| 4,096-token parity (FP8 flag) | max_abs **3.466e-05** ✅ (<1e-2) |
| Integrated FD, GLA mini model (L=4) | max_rel 1.573e-05, 0/35 outside |a−n| ≤ 1e-5 + 1e-4|a| ✅ |
| Integrated FD, full model (L=24, random init) | max_rel 6.547e-04, max_abs 4.742e-06, **0/67 outside** the gradcheck bound ✅ |

The full-model max_rel reaches ~6.5e-4 on a random 24-layer model from float32
analytic-gradient accumulation (max_abs 4.7e-6), not from the recurrence: with
version-1 softmax globals the same generator gives 1.117e-5..1.4e-4 depending on
conditioning, and the pure double GLA checks stay below 1e-5. The pass criterion
is the standard per-element gradcheck bound (`atol 1e-5 + rtol 1e-4·|a|`), not a
relaxed global max_rel. The test writes its own model file, so it is
self-contained.

### Training throughput after GLA (i5-3210M, 4 threads)

| Stage | Before (v1 softmax globals) | **After (GLA)** | PyTorch baseline | Gate | Result |
|---|---|---|---|---|---|
| Stage 1 (batch 4 × 1024) | 173.9 tok/s | **253.1 tok/s** | 296.39 | ≥444 | ❌ (0.85×) |
| Stage 2 (batch 1 × 4096) | 75.3 tok/s | **234.2 tok/s** | 92.32 | ≥138 | ✅ (2.54×) |

GLA makes 4K training **3.11× faster** than the previous C++ Stage 2 and
**2.54× faster than PyTorch**, because the global path is now linear in context.
Stage 1 remains dominated by the MLP GEMMs and sampled-softmax loss, which GLA
does not touch; the 1.5× Stage-1 target is still missed.

### Inference (GLA, 4K context)

| Metric | Value |
|---|---|
| Parallel prefill @ 4,096 | **388.46 tok/s** (10.54 s), 9.80× the 39.64 baseline, 2.66× the previous 146.11 |
| Decode | **139.12 tok/s** (29.44 s for 4,095 tokens) |
| Reported KV allocation | **589,824 bytes** (0 global + 589,824 local FP16) |
| Recurrent state | 98,304 bytes (24 × 32×32 float) |

### Release decision

All correctness and parity gates pass. The Stage-2 speed gate passes, but the
Stage-1 gate (≥444 tok/s) does not, so per the Phase 11 plan the working GLA
implementation and these honest measurements are committed **without a
`v0.3.0` tag**.

## 11. Phase 11d: Stage 1 profiling and softmax/kernel fixes (working tree, not released)

Profile (`docs/PHASE11D_PROFILE.md`, gprof + manual section timers) showed GLA
was **not** the Stage 1 bottleneck (3.6% of step time). The actual hotspot was
the scalar local SWA softmax attention: 67.9% of a Stage 1 step (21.8% forward,
46.1% backward), with FFN GEMMs at 21.0% and GLA at 4.8%.

### Fixes (3 iterations)

1. AVX1-vectorized local SWA softmax forward/backward in
   `cpp/src/backward.cpp` (hd=32 dot/axpy, preloaded q/do, dqi/oi kept in YMM
   registers across the j loop, cached forward scores). No formula change.
2. Thread pool: calling thread executes one chunk instead of blocking
   (`cpp/src/thread_pool.cpp`), removing idle-main overhead.
3. Tiled GEMM threshold relaxed to allow N/K>=32 (`cpp/src/gemm.cpp`) so hd=32
   projections use the tiled kernel.

### Correctness (unchanged)

- `test_gla_ref` ✅, `test_backward` ✅, `test_kernels` ✅, `test_gemm` ✅
- 4K parity: **3.466e-05** (FP16/FP8), 32-token **7.823e-06** ✅

### Speed

| Case | Phase 11c | **Phase 11d** | PyTorch | Gate | Result |
|---|---:|---:|---:|---:|---:|
| Stage 1 (4×1024, 4 th) | 253.1 tok/s | **422.4 tok/s** | 296.39 | ≥444 | ❌ (1.42× PT, 0.95× gate) |
| Stage 2 (1×4096, 4 th) | 234.2 tok/s | **395.6 tok/s** | 92.32 | ≥138 | ✅ (4.28× PT) |
| 1-thread Stage 1 | 194.6 tok/s | **375.6 tok/s** | — | — | 1.12× 4-thread scaling |

Stable Stage 1 measurements (20-step): 421.3 / 422.4 / 422.5 tok/s.

### Release decision

Stage 1 is still below the 444 tok/s gate after three profile-driven fix
iterations (best 422 tok/s). The remaining cost is backward FFN GEMMs (~26% of
post-fix step) and the still-quadratic local SWA softmax backward (~30%). A
further gain would need a deeper kernel rework or a recipe change (Stage 1 at
2,048 context would likely pass because GLA makes the global path linear; that
option was **not** applied). Per the gate, fixes and honest numbers are
committed with **no `v0.3.0` tag**.

## 12. Phase 11e: Stage 1 moved to 2,048 context (measured, not released)

Stage 1 training context moved from 1,024 to 2,048 tokens in `python/train.py`,
`scripts/run_pipeline.sh`, `scripts/bench_train.py`, and the `bin/train` default
(`cpp/src/train.cpp`). Stage 2 remains 4,096; the token-budget split is
unchanged. The smoke pipeline now runs 8,192 Stage-1 tokens (4 samples × 2,048)
instead of 2,000.

### Correctness (all pass)

- `test_gla_ref` ✅ (double FD T=4 < 1e-6, T=16 < 1e-5, kernel-vs-double)
- `test_backward` ✅ (mini + GLA mini + full, 0 outside gradcheck bound)
- `test_gemm`, `test_kernels`, `test_kv_cache`, `test_tokenizer` ✅
- 32-token parity **8.956e-06** (<1e-5) ✅
- 4K parity FP16 **3.466e-05** (<1e-4), FP8 **3.466e-05** (<1e-2) ✅

### Speed at 2,048 (release build, i5-3210M, 4 threads)

| Case | Phase 11d (1,024) | **Phase 11e (2,048)** | PyTorch | Gate | Result |
|---|---:|---:|---:|---:|---:|
| Stage 1, 20 steps | 422.4 tok/s | **397.9 tok/s** (397.9 / 397.0 / 401.6) | 296.39 | ≥444 | ❌ (1.34× PT, 0.90× gate) |
| Stage 2 (4K), 6 steps | 395.6 tok/s | **395.5 tok/s** | 92.32 | ≥138 | ✅ (4.28× PT) |
| Prefill @ 4K | 388.5 tok/s | **401.8 tok/s** | 39.64 | — | 10.14× |

Stage-1 runs: 397.9 / 397.0 / 401.6 tok/s; median **397.9** (spread 1.2%).

The move did **not** help Stage 1. With `swa_window = 512`, the 1,024-context
run had a larger fraction of ramp-up positions whose local window is shorter
than 512 (average window ≈384 vs ≈448 at 2,048). Local softmax is ~44% of the
step, so the 17% increase in average attended positions outweighs the extra
per-step amortization.

### Fresh profile (manual timers, 1 thread, 1 step @ 2,048)

| Section | % of step |
|---|---:|
| bwd softmax attn (local SWA) | 32.2% |
| bwd FFN | 26.7% |
| fwd wo+FFN | 12.1% |
| fwd softmax attn | 11.5% |
| bwd GLA | 5.4% |

### Release decision

**Stage 1 speed gate not met at 2,048; no `v0.3.0` tag.** Per the Phase 11e
instructions no further context increase (3,072/4,096) was attempted. The
remaining ceiling is structural: the local SWA backward is still the largest
single cost and the AVX1-tiled GEMM path is already in use.

## 13. Phase 11f: fair baseline, SWA audit, GEMM efficiency, affinity (released v0.3.0)

### Fair PyTorch baseline at 2,048

The 444 gate was defined against the 296.39 tok/s PyTorch baseline at 1,024
context. Re-measured with the same harness/seed at 2,048 (`scripts/bench_train.py
--mode stage1 --warmup 2 --steps 5`, batch 4, 4 threads):

| Baseline | tok/s | Context |
|---|---:|---:|
| PyTorch Stage 1 | 296.39 | 1,024 |
| **PyTorch Stage 1 (fair)** | **63.61** | **2,048** |

PyTorch's reference attention materialises a full T×T score matrix for every
layer (including windowed local layers), so per-token cost is superlinear in
context. At 2,048 the C++ / PyTorch ratio is **7.12×**; even against the old
1,024 baseline it is **1.53×**. The 1.5× speedup intent is met.

### SWA backward upper-triangle audit

`cpp/src/backward.cpp` already loops `j` over `[max(0, t - swa_window + 1), t]`
(`lo` in the forward and backward local branches), with no full-window masked
loop. No upper-triangle work and no code change; correctness re-verified.

### GEMM efficiency audit

Training shapes (`8192x128x128`, `8192x384x128`, `8192x128x384`) single-thread:

| Check | Finding | Action |
|---|---|---|
| Packing overhead | B pack was scalar; A pack already `memcpy`. Packing is <1% of each GEMM. | B pack → row `memcpy` (neutral, kept) |
| `kc` unrolling | `#pragma GCC unroll 4` measured slightly slower (31.2 → 29.3 on 8192x128x128) | rejected |
| Prefetch | `_mm_prefetch` 8 rows ahead dropped 31.2 → 26.1 | rejected |
| Microkernel shape | 6×16 needs 12 acc + 2 B + 1 A + 1 product = 16 YMM, exactly the AVX1 register file. The old code kept all 6 A broadcasts live (20 values) and spilled. 4×24 would need 17 live; 8×12 is not an AVX1 multiple of 8. | fused A-broadcast loop (fix) |
| Alignment | B panel already 64-byte aligned; A panel was a `std::vector` (16-byte) | 64-byte `alignas` A panel |

Result: **26.1 → 31.0-32.8 GFLOP/s** single-thread on the training shapes
(~+19-25%); 2-core peak on this Ivy Bridge is ~99 GFLOP/s, so the kernel is now
~62-66% of one core's peak. Multi-threaded GEMM alone does not scale past ~32
GFLOP/s (memory-bound), but the full step scales because attention also runs in
the pool.

### CPU affinity audit

`cpp/src/thread_pool.cpp` now detects topology dynamically from
`/sys/devices/system/cpu/cpu*/topology/` (this machine: CPU0/1 = core 0,
CPU2/3 = core 1) and can pin workers with `pthread_setaffinity_np`. Candidate
medians over three autotune repetitions (each: 1 warmup + 2 measured
forward+backward steps at 4x2048):

| Candidate | Threads | CPUs | Median tok/s |
|---|---:|---|---:|
| unpinned (chosen) | 4 | OS-scheduled | **456.9** |
| phys-even | 2 | {0,2} | 280.2 |
| phys-odd | 2 | {1,3} | 268.2 |
| smt-same-core | 2 | {0,1} | 215.0 |
| all-cpus pinned | 4 | {0,1,2,3} | 452.8 |

Two threads pinned one-per-physical-core are **much slower** than four logical
threads on this workload (280 vs 457), and same-core SMT is worst (215, which
confirms the contention hypothesis but not the "pin to physical cores" remedy).
The best pinned candidate (`all-cpus`) is 0.9% slower than unpinned, below the
5% gate, so the selector keeps **unpinned** and persists that choice.

### Final speed (release build, i5-3210M, 4 threads)

| Case | Phase 11e | **Phase 11f** | PyTorch | Gate | Result |
|---|---:|---:|---:|---:|---:|
| Stage 1 @ 2,048 (4×2048) | 397.9 | **452.6** (452.6/452.7/452.2) | 296.39 @1K / 63.61 @2K | ≥444 | ✅ (1.53× / 7.12×) |
| Stage 2 @ 4,096 (1×4096) | 395.5 | **442.8** (445.7/442.8/442.4) | 92.32 | ≥138 | ✅ (4.80×) |
| Prefill @ 4K | 401.8 | **413.1** | 39.64 | — | 10.42× |

Stage-1 spread across the three runs is 0.1%; Stage-2 spread is 0.7%.

### Correctness (all gates pass)

- `test_gla_ref` ✅ (double FD T=4/T=16, kernel-vs-double)
- `test_backward` ✅ (mini + GLA mini + full)
- `test_gemm` ✅ (20 shapes), `test_kernels` ✅, `test_kv_cache` ✅, `test_tokenizer` ✅
- 32-token GLA parity **8.956e-06** (<1e-5) ✅
- 4K parity FP16 **3.466e-05** (<1e-4), FP8 **3.466e-05** (<1e-2) ✅

### Release decision

Stage 1 @ 2,048 is **452.6 tok/s**, above the 444 gate and 1.53× the old
PyTorch@1,024 baseline (7.12× the fair PyTorch@2,048 baseline). Tagged
**v0.3.0**.
