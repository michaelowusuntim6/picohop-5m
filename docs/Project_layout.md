# Repository Layout & Module Contracts (Project_layout.md)

This repository is organized into a strict two-layer architecture using Python (for data synthesis, autograd training, and evaluation) and C++17 (for zero-dependency tokenization, mmap streaming, and CPU inference).

## 1. Directory Tree

picohop-5m/
├── LICENSE                     # Apache 2.0 License
├── README.md                   # High-level architecture, KV cache math & training curriculum
├── CMakeLists.txt              # C++17 build configuration (GCC/Clang, -O3 -march=native)
├── requirements.txt            # Minimal Python packages (torch, numpy, tqdm)
├── .gitignore                  # Excludes build/, bin/, data/, checkpoints/, __pycache__/
│
├── docs/                       # Engineering specifications & agent onboarding contracts
│   ├── Project_layout.md       # This file: directory structure & module ownership
│   ├── ARCHITECTURE.md         # Tensor shapes, forward pass order, QK-Norm, RoPE & CSA2 KV routing
│   ├── BINARY_FORMAT.md        # 64-byte aligned layouts for model.bin, *.shard, vocab.trie, FP8 metadata
│   └── AGENT_TASKS.md          # Hardware calibration gate & 6 ordered build milestones
│
├── cpp/                        # Self-contained C++17 engine (links only stdlib + pthread)
│   ├── include/
│   │   ├── tokenizer.hpp       # Flat 16-byte TrieNode struct & encode/decode declarations
│   │   ├── mmap_loader.hpp     # 64 MB sliding-window POSIX mmap shard reader
│   │   ├── kv_cache.hpp        # CSA2 hybrid KV cache: 6 FP8 global Source + 6 FP16 local SWA slots
│   │   ├── fp8_kv.hpp          # FP8 E4M3 encode/decode helpers (scale, round, reconstruct)
│   │   └── model.hpp           # 24-layer FP16/FP32 forward pass, CSA2 routing & FP8 KV support
│   └── src/
│       ├── tokenizer.cpp       # Case-folded longest-match trie + 256 UTF-8 byte fallback
│       ├── mmap_loader.cpp     # Zero-OOM mmap windowing + boundary memmove carry
│       ├── kv_cache.cpp        # CSA2 Source/Reader routing, circular ring-buffer SWA
│       ├── fp8_kv.cpp          # FP8 E4M3 quantization kernel (scale = amax/448)
│       ├── model.cpp           # Matrix ops, Pre-RMSNorm, dual K-Norm, RoPE, MQA & SwiGLU
│       ├── prep_data.cpp       # CLI: raw UTF-8 text -> uint16 .shard binary files
│       └── infer.cpp           # CLI: interactive chat, greedy/top-p sampling & tok/s bench
│
├── python/                     # Training, synthetic recall generation & weight export
│   ├── config.py               # PicoHopConfig dataclass (single source of truth, 4,954,240 base + 49,152 GLA gates)
│   ├── model.py                # PyTorch model matching cpp/src/model.cpp bit-for-bit
│   ├── losses.py               # Sampled Candidate Softmax + Count-Aware Embedding LR hook
│   ├── dataset_loader.py       # Zero-copy numpy.memmap reader for .shard files
│   ├── gen_multihop_data.py    # Synthetic generator: NIAH, pointer chasing, variable state
│   ├── train.py                # Two-stage curriculum (Stage 1: 1K ctx -> Stage 2: 4K ctx)
│   ├── eval_recall.py          # Automated needle-in-a-haystack & multi-hop depth benchmark
│   ├── export_weights.py       # Serializes PyTorch checkpoint -> 64B-aligned model.bin (incl. FP8 flags)
│   └── csa2_router.py          # Defines Source/Reader layer assignment and validates routing table
│
├── scripts/                    # Automation entrypoints
│   ├── build_cpp.sh            # Configures CMake and builds all C++ binaries into bin/
│   ├── prepare_corpus.sh       # Builds vocab.trie & tokenizes raw corpora into data/shards/
│   └── run_pipeline.sh         # End-to-end Stage 1 -> Stage 2 -> Export -> C++ Benchmark
│
└── tests/                      # Automated verification gates
    ├── test_tokenizer.cpp      # Tests ASCII, case-folding, UTF-8 byte fallback & specials
    ├── test_kv_cache.cpp       # Tests CSA2 routing, FP8 round-trip & SWA ring wrap
    └── test_parity.py          # Asserts max_abs_diff < 1e-4 (FP16) or < 0.01 (FP8) at 4K

## 2. Boundary & Ownership Rules

1. **No External C++ ML Dependencies**: Everything under `cpp/` must compile with standard C++17 and `-pthread`. No LibTorch, Eigen, OpenBLAS, or Hugging Face tokenizers in C++.

2. **Single Source of Truth**: All architectural dimensions (d_model=128, n_layers=24, n_q_heads=4, n_kv_heads=1, d_ff=384, vocab_size=4096, max_seq_len=4096, swa_window=512, rope_theta=500000.0) live in `python/config.py` (`PicoHopConfig`) and are written directly into the 256-byte header of `model.bin`. C++ reads dimensions dynamically from `model.bin`.

3. **Strict Numerical Parity**: Every operation in `cpp/src/model.cpp`—including epsilon placement in RMSNorm, QK-Norm ordering relative to RoPE, FP8 reconstruction (scale = amax/448), and CSA2 Source/Reader routing—must match `python/model.py` within 1e-4 (FP16 mode) or 0.01 (FP8 KV mode).

4. **Artifact Isolation**: Generated datasets (`data/`), model weights (`checkpoints/`, `*.bin`), compiled objects (`build/`), and executables (`bin/`) are excluded from Git tracking via `.gitignore`.

