# PicoHop-5M Autonomous Agent Execution Plan (AGENT_TASKS.md)

This document defines the exact implementation roadmap, verification gates, hardware-adaptation rules, and Git recovery protocol for building PicoHop-5M (picohop-5m), a 4.95M-parameter ultra-deep hybrid Small Language Model.

## 0. Mandatory Onboarding & Environment Calibration (Execute First)

1. **Read All Project Documentation**:
   - Read `README.md`, `docs/Project_layout.md`, `docs/ARCHITECTURE.md`, and `docs/BINARY_FORMAT.md` completely.

2. **Benchmark & Profile the Host Machine**:
   - Run non-destructive system probes (`lscpu`, `free -h`, `g++ --version`, `cmake --version`, `python3 --version`, and check PyTorch/CUDA availability).
   - **Adapt Build & Training Defaults to Real Hardware**:
     - If the host CPU supports AVX1 only (e.g., Ivy Bridge), ensure `CMakeLists.txt` and `scripts/build_cpp.sh` compile with `-O3 -march=native` and provide scalar/AVX1 fallback paths alongside any AVX2 intrinsics.
     - At 5M parameters (~10 MB FP16 weights, ~60 MB FP32 optimizer state), RAM is not a bottleneck on any machine with ≥2 GB free.

3. **Use Online Research When Needed**: Look up authoritative documentation for C++17/SIMD intrinsics, PyTorch APIs, or Linux mmap flags rather than guessing.

## 1. Engineering Rules & Git Recovery Protocol

- **Languages Strictly Limited to Python and C++17**: No Rust, Go, JavaScript, or external C++ tensor frameworks (no LibTorch, Eigen, or OpenBLAS). C++ links only stdlib + `pthread`.

- **Exact Parameter Budget**: the base architecture is **4,954,240** parameters. Phase 11's pair-shared GLA gates add 49,152 (+0.992%, within the approved ±1%), for a verified total of **5,003,392**.

- **Self-Healing Workflow**: After implementing each milestone, compile and execute its verification test immediately. Fix any build warning, segmentation fault, or numerical mismatch before advancing.

- **Git Checkpointing & Safe Rewind Protocol**:
  - Before Milestone 1, verify `git status` is clean and create branch `feat/picohop-implementation`.
  - **Commit Immediately on Every Passing Gate**. Never start a new milestone with uncommitted changes.
  - **Rewind on Broken State**: If an edit breaks passing tests or introduces errors taking >2 attempts to resolve, run `git reset --hard HEAD` (and `git clean -fd`) to rewind to the last passing commit.

## 2. Ordered Implementation Milestones

### Milestone 1: Repository Scaffold & Single Source of Truth

- **Files to Create**: `CMakeLists.txt`, `requirements.txt`, `.gitignore`, `python/config.py`, `scripts/build_cpp.sh`.
- **Requirements**:
  - `python/config.py` defines dataclass `PicoHopConfig` with all architecture, RoPE (θ=500000.0), hybrid mask (0x00CCCCCC), CSA2 flags (`use_csa2=True`, `use_fp8_kv=True`), and `count_parameters()` asserting total == 4,954,240.
  - `CMakeLists.txt` builds all libraries, binaries (`prep_data`, `infer`), and tests (`test_tokenizer`, `test_kv_cache`) into `bin/` with `-std=c++17 -O3 -march=native -Wall -Wextra -pthread`.
- **Gate**: `bash scripts/build_cpp.sh` configures cleanly with zero errors, and `python3 python/config.py` passes the parameter assertion.
- **Checkpoint**: `git commit -m "milestone-1: scaffold build system and PicoHop-5M config"`

### Milestone 2: Case-Folded Trie Tokenizer & mmap Streaming Loader (C++17)

- **Files to Create**: `cpp/include/tokenizer.hpp`, `cpp/src/tokenizer.cpp`, `cpp/include/mmap_loader.hpp`, `cpp/src/mmap_loader.cpp`, `cpp/src/prep_data.cpp`, `tests/test_tokenizer.cpp`.
- **Requirements**:
  - Implement flat 16-byte TrieNode longest-match tokenizer (BINARY_FORMAT.md §4), ASCII case-folding, 256 UTF-8 byte-fallback tokens (IDs 6..261), plus `<|assistant|>` at ID 5.
  - Implement `MMapShardLoader` with POSIX mmap, fixed 64 MB sliding window, `memmove` boundary alignment.
  - `prep_data` CLI converts raw UTF-8 `.txt` into 64-byte aligned `.shard` files (magic = "SHRD").
- **Gate**: Pass `./bin/test_tokenizer` (ASCII, uppercase proper nouns, multi-byte UTF-8, all 6 special tokens).
- **Checkpoint**: `git commit -m "milestone-2: implement trie tokenizer and mmap shard pipeline"`

### Milestone 3: Hybrid CSA2 KV Cache & C++17 Inference Engine

- **Files to Create**: `cpp/include/kv_cache.hpp`, `cpp/src/kv_cache.cpp`, `cpp/include/model.hpp`, `cpp/src/model.cpp`, `cpp/src/infer.cpp`, `tests/test_kv_cache.cpp`.
- **Requirements**:
  - Implement `HybridKVCache` with **CSA2 routing**: 6 global Source slots (FP8 E4M3, 4,096 tokens each) + 6 local SWA slots (FP16, 512-token ring buffers). Reader layers store **zero** additional KV.
  - Global Source slots: each token stores 2 finalized K vectors (one per layer in pair) + 1 shared V vector, all in FP8: **108 bytes/token/slot**. Local SWA slots: 3 vectors in FP16, **192 bytes/token/slot**.
  - Total KV at 4K: **3,244,032 bytes = 3.24 MB = 792 bytes/token** (FP8 global + FP16 local).
  - Implement 24-layer forward pass in `cpp/src/model.cpp`: Pre-RMSNorm, MQA projections, dual K-Norm (per-layer γ_k), RoPE (θ=500000), causal sliding-window/global attention, SwiGLU MLP. **Follow ARCHITECTURE.md §3 caching policy exactly** — Reader layers must not recompute K or V.
  - `infer` CLI loads `model.bin` and `vocab.trie`, runs generation with temperature/top-p, prints prefill tok/s, decode tok/s, and exact KV bytes.
- **Gate**: Pass `./bin/test_kv_cache` (circular wrap at token 513 in local layers; Source and Reader layers read distinct per-layer K vectors from the same slot while sharing V; FP8 round-trip error < 0.01 relative).
- **Checkpoint**: `git commit -m "milestone-3: implement hybrid CSA2 KV cache and C++17 forward engine"`

### Milestone 4: PyTorch Model, Custom Losses & Numerical Parity Gate

- **Files to Create**: `python/model.py`, `python/losses.py`, `python/dataset_loader.py`, `python/export_weights.py`, `tests/test_parity.py`.
- **Requirements**:
  - `python/model.py` implements the exact 24-layer architecture in PyTorch, verifying the 4,954,240-parameter base plus 49,152 GLA gates (5,003,392 total).
  - `python/losses.py` implements **Sampled Candidate Softmax** (≤96 candidates) and **Count-Aware Embedding LR Hook** (`1.0 / (1.0 + alpha * log1p(token_count))`, counts from `data/vocab_counts.npy`).
  - `python/dataset_loader.py` memory-maps `.shard` via `numpy.memmap` (zero-copy disk→RAM; batch assembly may copy once into tensors).
  - `python/export_weights.py` serializes checkpoint to 64-byte aligned `model.bin` (magic = "SLM5"), including FP8 scale metadata.
- **Gate**: Run `python3 tests/test_parity.py`. Random weights, export to `temp_model.bin`, run a **4,096-token sequence** through both PyTorch and C++ infer. Assert `max_abs_diff(logits_py, logits_cpp) < 1e-4` (FP16 mode) and `< 0.01` (FP8 KV mode).
- **Checkpoint**: `git commit -m "milestone-4: add PyTorch model, custom losses, and C++ parity gate"`

### Milestone 5: Synthetic 4K Multi-Hop Data Generator & Two-Stage Training

- **Files to Create**: `python/gen_multihop_data.py`, `python/train.py`, `python/eval_recall.py`, `scripts/prepare_corpus.sh`, `scripts/run_pipeline.sh`.
- **Requirements**:
  - `python/gen_multihop_data.py` generates: NIAH (4,096 tokens), 2-Hop and 3-Hop Pointer Chasing, Variable State Tracking, Short-context CoT.
  - `python/train.py` executes Stage 1 (2,048 ctx, 85–90% tokens) then Stage 2 (4,096 ctx, 10–15% tokens). **Do NOT enable gradient checkpointing** — at 5M parameters, RAM is never the constraint.
  - `python/eval_recall.py` evaluates accuracy across needle depths (0%, 25%, 50%, 75%, 100% of 4K) and logs CPU tokens/sec.
- **Gate**: `bash scripts/run_pipeline.sh --smoke-test` runs Stage 1 for **8,192 total tokens (4 samples @ 2,048 context)** and Stage 2 for **20 samples @ 4,096 context**. Verify: (i) finite decreasing loss over 5 steps, (ii) successful weight export, (iii) C++ inference on checkpoint, (iv) printed CPU tok/s. **Full training is explicitly out of scope for automated execution.**
- **Checkpoint**: `git commit -m "milestone-5: complete synthetic recall generator, training loop, and benchmarks"`

### Milestone 6: CSA2 + FP8 Integration Verification

- **Files to Modify**: All previous files as needed.
- **Requirements**:
  - Verify `use_csa2` and `use_fp8_kv` flags in `model.bin` header.
  - Run `test_kv_cache` with **both flags enabled**: confirm Reader layers allocate 0 bytes for global KV; confirm FP8 Source slots total 2,654,208 bytes; confirm local SWA slots total 589,824 bytes.
  - Run `test_parity` in **FP8 mode**: assert `max_abs_diff < 0.01` at 4K.
- **Gate**: All tests pass with FP8 KV and CSA2 routing active. Printed KV bytes match **3,244,032**.
- **Checkpoint**: `git commit -m "milestone-6: verify CSA2 + FP8 KV integration"`
