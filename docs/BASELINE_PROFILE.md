# Baseline Profile (Phase 10, Day 1)

Hardware: Intel Core i5-3210M (Ivy Bridge), 2 physical / 4 logical threads, AVX1 only (no AVX2/FMA), 3 MB L3, 15.5 GB DDR3. All numbers measured on this machine before any optimization.

## Throughput baseline

| Measurement | Value |
|---|---|
| Stage 1 training tok/s (PyTorch, 1024 ctx, batch 4) | 296.39 |
| Stage 2 training tok/s (PyTorch, 4096 ctx, batch 1) | 92.32 |
| Prefill tok/s @ 4096 (C++ infer) | 39.64 |
| Decode tok/s (C++ infer) | 147.53 |
| Top Python overhead source | `torch._C._EngineBase.run_backward`: 36.32 s / 74.60 s (48.7%) of the profiled 5-step Stage-1 run; forward `PicoHopModel.forward` 32.67 s (43.8%), of which `torch.einsum` 9.21 s and `torch.softmax` 7.14 s. py-spy `--native` sample showed the active C++ frame in `libtorch_cpu.so` under `_engine_run_backward`. |
| Top C++ prefill step (time %) | Attention (QK dot + softmax + AV weight): 44.894 s / 60.873 s = **73.75%**; second is SwiGLU 12.889 s (21.17%). |

## Reproduce

```bash
MKL_ENABLE_INSTRUCTIONS=AVX .venv/bin/python -m cProfile -s cumulative \
  scripts/bench_train.py --smoke --mode stage1
printf '%s\n' '<sudo password>' | sudo -S .venv/bin/py-spy dump --native --pid <pid>

cmake -S . -B build-profile -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS="-DPROFILE"
cmake --build build-profile --parallel 4
./bin/infer --model /tmp/rand_model.bin --vocab data/vocab.trie \
  --prompt-repeat 4096 --max-new-tokens 1 --measure
```

Notes:
- `cProfile` without `MKL_ENABLE_INSTRUCTIONS=AVX` crashes with SIGILL inside MKL's `mkl_vml_kernel_sSqrt` on this AVX1-only CPU; pinning MKL to AVX makes it work (MKL falls back to SSE4.2 and prints a deprecation warning).
- `py-spy` requires elevated permissions (`ptrace_scope=1`); without sudo it reports "Permission Denied".
- The `-DPROFILE` build adds `clock_gettime(CLOCK_MONOTONIC)` markers around the six forward stages; the per-stage percentages above are from 4,096 token-steps (the absolute wall time differs slightly from the uninstrumented baseline because of instrumentation overhead).

## Stage 1 baseline at 2,048 context (Phase 11f, fair comparison)

Phase 11e moved Stage 1 training from 1,024 to 2,048 tokens. The 296.39 tok/s
number above was measured at 1,024, so it is not a fair reference at the new
context. Re-measured on the same machine with the same harness and seed:

| Measurement | Value |
|---|---|
| Stage 1 training tok/s (PyTorch, **2048 ctx, batch 4**) | **63.61** |
| Steps | 2 warmup + 5 measured |
| Tokens measured | 40,960 |
| Wall time | 643.971 s |
| Peak RSS | 2044.04 MB |
| Avg CPU utilization | 92.20% |

Reproduce:

```bash
MKL_ENABLE_INSTRUCTIONS=AVX .venv/bin/python scripts/bench_train.py \
  --mode stage1 --warmup 2 --steps 5
```

Why the large drop from 296.39 → 63.61: `python/model.py` computes a full
`T x T` score matrix (`torch.einsum("thd,jd->thj", q, K)`) and softmax for
**every** layer, including the windowed local-SWA layers, and autograd saves
that matrix for the backward pass. Attention is therefore O(T²) per layer, so
doubling the context roughly quadruples its work and memory traffic. The C++
engine keeps local attention windowed (W = 512) and GLA linear, so its
per-token cost is nearly flat in context. The fair C++ / PyTorch@2048 ratio is
therefore much larger than the ratio against the old 1,024 baseline (see
RESULTS.md §13).
