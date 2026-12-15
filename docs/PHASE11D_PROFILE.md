# Phase 11d — Stage 1 Profile

## Method

`perf record` is unavailable in this environment:

```
$ cat /proc/sys/kernel/perf_event_paranoid
4
$ perf record -g ... ./bin/train ...
Error: Failure to open any events for recording.
```

(Settings ≥ 2 require root/CAP_PERFMON, and `sudo` needs interactive
authentication.) Instead the engine was rebuilt with `-pg -g` into a separate
build directory and profiled with gprof:

```bash
cmake -S . -B build-gprof -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CXX_FLAGS="-pg -g" -DCMAKE_EXE_LINKER_FLAGS="-pg"
cmake --build build-gprof --parallel 4
./bin/train --shards data/stage1.shard --init /tmp/opencode/train_gla.bin \
      --stage 1 --batch 4 --seq 1024 --steps 3 --threads 1 \
      --log-every 1 --checkpoint-every 0
gprof -b bin/train /tmp/opencode/gmon.*
```

Single-thread was used because gprof's call counters are not thread-safe. The
measured run was 194.6 tok/s (21.0 s/step); the release 4-thread number is
253.1 tok/s (16.1 s/step). Relative shares are what matter here.

## Top 5 by exclusive (self) time

| # | Function | Self time | % of total |
|---|---|---|---|
| 1 | `Trainer::forward_backward` (inline scalar loops: softmax attention, elementwise, copies) | 38.83 s | **69.84%** |
| 2 | `picohop::gemm` (tiled AVX1 path) | 12.41 s | **22.32%** |
| 3 | `picohop::gemm_naive` (M/N/K < 64 fallback) | 1.32 s | **2.37%** |
| 4 | `picohop::gla_backward` | 0.98 s | **1.76%** |
| 5 | `picohop::gla_forward` | 0.54 s | **0.97%** |
| — | `picohop::gla_forward_state` | 0.48 s | 0.86% |

Total profile run: 55.60 s, of which `forward_backward` inclusive time is 55.42 s
(99.7%).

## Full flat profile (representative)

| Function | Self % | Calls |
|---|---|---|
| `Trainer::forward_backward` | 69.84 | 12 |
| `gemm` | 22.32 | 6,072 |
| `gemm_naive` | 2.37 | 1,728 |
| `gla_backward` | 1.76 | 144 |
| `gla_forward` | 0.97 | 144 |
| `gla_forward_state` | 0.86 | 144 |
| `swiglu_act` | 0.43 | 288 |
| `swiglu_backward` | 0.31 | 288 |
| `Trainer::rms_forward` | 0.25 | 876 |
| `Trainer::rms_backward` | 0.18 | 588 |
| `rope_backward_heads` | 0.13 | 288 |
| `weight_grad` | 0.04 | 288 |

## Initial interpretation

- **The GLA recurrence is not the Stage 1 bottleneck.** All three GLA kernels
  together are **3.6%** of step time. Gate projections are two small GEMMs per
  global layer and land in the `gemm_naive` bucket, which is 2.4% in total.
- **GEMM (tiled + naive) is 24.7%.** The tiled path handles the large MLP and
  Q/O projections; the naive path handles the 6,072 − 1,728 = 4,344 calls with a
  dimension below 64 (W_k/W_v, GLA gates, gate/dβ weight grads).
- **~70% is inline scalar code in `Trainer::forward_backward`.** With `-O3`,
  gprof cannot separate the inlined blocks. The candidates are the 12 local SWA
  softmax forward/backward loops (scalar dot products and exp over up to 512
  keys × 4 heads), elementwise/RMS copies, and the sampled-softmax loss.
- The user-supplied hypotheses (gate concatenation, AVX1 outer product, decay
  fusion) target at most a few percent of this profile; optimizing them cannot
  move Stage 1 from 253 to 444 tok/s.

## Manual per-section breakdown

Manual timers (`-DPROFILE_TRAIN`) were added after the file above was created;
results are reported in the next section once measured. Sections: forward
QKV, forward global GLA vs local softmax, forward Wo+FFN, loss, backward FFN,
backward Wo, backward global GLA vs local softmax, backward Q/K/V + weight
grads.

_To be filled in after the instrumented run._

## Measured section breakdown (manual timers, `-DPROFILE_TRAIN`, 1 thread, 1 step)

Before SIMD softmax fix:

| Section | Time | % | Calls | ms/call |
|---|---:|---:|---:|---:|
| fwd qkv/norm/rope | 0.285 s | 1.4% | 96 | 2.973 |
| fwd GLA | 0.278 s | 1.3% | 48 | 5.783 |
| fwd softmax attn | 4.572 s | 21.8% | 48 | 95.249 |
| fwd wo+ffn | 1.490 s | 7.1% | 96 | 15.522 |
| fwd loss | 0.017 s | 0.1% | 4 | 4.309 |
| bwd ffn | 2.916 s | 13.9% | 96 | 30.371 |
| bwd wo | 0.339 s | 1.6% | 96 | 3.530 |
| bwd softmax attn | 9.678 s | 46.1% | 48 | 201.635 |
| bwd GLA | 0.744 s | 3.5% | 48 | 15.499 |
| bwd qkv/wgrad | 0.631 s | 3.0% | 96 | 6.572 |
| bwd loss | 0.034 s | 0.2% | 4 | 8.497 |
| **sum** | **20.984 s** | 100% | | |

After SIMD softmax fix (AVX1 dot/axpy, qi/doi/dqi/oi in registers, cached scores):

| Section | Time | % | Calls | ms/call |
|---|---:|---:|---:|---:|
| fwd qkv/norm/rope | 0.283 s | 2.5% | 96 | 2.944 |
| fwd GLA | 0.273 s | 2.4% | 48 | 5.678 |
| fwd softmax attn | 1.209 s | 10.7% | 48 | 25.177 |
| fwd wo+ffn | 1.494 s | 13.3% | 96 | 15.562 |
| fwd loss | 0.018 s | 0.2% | 4 | 4.438 |
| bwd ffn | 2.937 s | 26.1% | 96 | 30.592 |
| bwd wo | 0.334 s | 3.0% | 96 | 3.482 |
| bwd softmax attn | 3.340 s | 29.6% | 48 | 69.593 |
| bwd GLA | 0.731 s | 6.5% | 48 | 15.223 |
| bwd qkv/wgrad | 0.620 s | 5.5% | 96 | 6.455 |
| bwd loss | 0.030 s | 0.3% | 4 | 7.475 |
| **sum** | **11.267 s** | 100% | | |

Softmax attention dropped from 67.9% to 40.3% of step time (forward 4.57s→1.21s, backward 9.68s→3.34s). GLA remained small (4.8% → 8.9% as other work shrank).

## Fixes applied

1. **SIMD-vectorized local SWA softmax (forward + backward) in `cpp/src/backward.cpp`**. Replaced scalar hd=32 dot/axpy loops with AVX1 (`__m256`) loads/muls/adds; preloaded qi/doi and kept oi/dqi in registers across the j loop; cached forward scores in the existing `p` buffer to avoid a second dot pass. Correctness unchanged (test_backward, test_gla_ref, 4K parity all pass).
2. **Thread pool calling thread participates** (`cpp/src/thread_pool.cpp`). The main thread now executes one chunk instead of blocking on `done_cv_`, removing an idle core and reducing pool wait overhead.
3. **GEMM tiled threshold relaxed** (`cpp/src/gemm.cpp`) from `M/N/K < 64` to `< 32` so hd=32 projections (1024×32×128, 1024×128×32) take the tiled kernel.

The gate-projection/outer-product/decay hypotheses from the plan were not the bottleneck (GLA was 3.6% of the original profile); the profile-driven fix targeted the actual hotspot (scalar local softmax).

## Measured speed (release build, i5-3210M)

| Case | Before (this session baseline) | After fix 1 | After fixes 1-3 | Gate |
|---|---:|---:|---:|---:|
| Stage 1, 1 thread | 194.6 tok/s | 363 tok/s | 376 tok/s | - |
| Stage 1, 4 threads | 253.1 tok/s | 337.0 tok/s | **422.4 tok/s** (421.3/422.4/422.5) | ≥444 ❌ |
| Stage 2, 4 threads | 234.2 tok/s | 328.9 tok/s | **395.6 tok/s** | ≥138 ✅ |

## Outcome

Stage 1 remains below the 444 tok/s gate after three fix iterations (best stable: **422 tok/s**, 1.42× the 296.39 tok/s PyTorch baseline, 0.95× the gate). Stage 2 passes at 2.69× gate / 4.28× PyTorch.

The remaining Stage 1 cost is dominated by backward FFN GEMMs (~26%) and the still-quadratic local SWA softmax backward (~30%) plus qkv/weight-grad GEMMs. Further gains would require either a deeper GEMM/kernel rework or a training-recipe change (Stage 1 at 2048 context would pass the gate because GLA makes the global path linear, but this changes the recipe and was not applied).
