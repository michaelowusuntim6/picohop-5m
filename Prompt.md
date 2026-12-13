You are building PicoHop-5M, a production-grade 4.95M-parameter dense Small Language Model in Python and C++17.

Before writing any code, follow these mandatory steps:

1. Read `README.md`, `docs/Project_layout.md`, `docs/ARCHITECTURE.md`, `docs/BINARY_FORMAT.md`, and `docs/AGENT_TASKS.md` completely. Pay special attention to:
   - The **CSA2 Source/Reader routing** (ARCHITECTURE.md §2.1) — only 6 Source layers compute and store global KV; 6 Reader layers reuse it with zero allocation.
   - The **FP8 E4M3 quantization** (ARCHITECTURE.md §4.1, BINARY_FORMAT.md §2C) — global Source slots store K and V as 1-byte codes + FP32 scales (36 bytes/vector), not FP16.
   - The **final KV cache target**: 3,244,032 bytes (3.24 MB / 792 bytes per token) at 4,096 context.

2. Probe this laptop's real hardware (`lscpu`, `free -h`, `g++ --version`, `cmake --version`, and Python/PyTorch environment) so compiler flags, SIMD paths, batch sizes, and memory buffers match this exact machine. Use your internet access whenever you need to verify C++17/SIMD intrinsics, Linux `mmap` flags, or PyTorch APIs.

3. Ensure Git is initialized and check out a feature branch (`git checkout -b feat/picohop-implementation`).

4. Execute **Milestones 1 through 6** in `docs/AGENT_TASKS.md` strictly in order. After EVERY milestone passes its test gate, create a clean Git commit (`git add -A && git commit -m "milestone-X: ..."`). If you ever break working code or hit a bug you cannot cleanly fix in 2 tries, rewind immediately to the last clean commit using `git reset --hard HEAD` and rebuild cleanly from there.

5. **Verification expectations**:
   - Milestone 3 (`test_kv_cache`) must print **3,244,032 bytes** for the final FP8 + CSA2 configuration.
   - Milestone 4 (`test_parity`) must pass two thresholds: `< 1e-4` for FP16 mode, `< 0.01` for FP8 KV mode.
   - Milestone 6 is the final integration check — Reader layers must allocate **exactly 0 bytes** for global KV.

Begin now with Step 1 and Step 2. Report what you find on this machine, then execute Milestone 1.
