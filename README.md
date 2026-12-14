# PicoHop-5M: Ultra-Deep Hybrid SLM (4K Context & Multi-Step Recall)

A 4.95M-parameter dense Small Language Model (SLM) designed for multi-step reasoning, exact long-context recall (4,096 tokens), and low memory overhead on standard consumer CPUs. By combining a 24-layer narrow transformer with **CSA2-inspired layer sharing**, **FP8 KV cache quantization**, **hybrid sliding-window/global attention**, and CPU-native systems optimizations (trie tokenization, mmap streaming, sampled softmax, and frequency-scaled embedding updates), the model achieves a per-token KV cache footprint of **792 bytes/token** while keeping training and inference lightweight without requiring a GPU.

## 1. Architecture Specifications

| Hyperparameter | Value | Notes |
|---|---|---|
| Total Parameters (trainable) | 4,954,240 (~4.95M) | Matches `model.bin` header checksum |
| Total Serialized Parameter-Equivalents | 4,955,776 | Trainable + 1,536 fixed QK-Norm buffers |
| Architecture Type | Causal Decoder (LLaMA-style) | Pre-RMSNorm, zero linear biases |
| Layers (num_hidden_layers) | 24 | Ultra-deep residual stream |
| Hidden Size (d_model) | 128 | Narrow width maximizes depth within 5M budget |
| Attention Mechanism | MQA (4 Query / 1 KV head) | head_dim = 32 |
| KV Cache Optimization | CSA2 Source/Reader + Hybrid SWA/Global + FP8 | 6 Source slots store global KV (FP8); 6 Reader layers reuse it (0 bytes); 6 local SWA slots (FP16) |
| Sliding Window Size | 512 tokens | Applied to local layer pairs |
| Context Window | 4,096 tokens | Full causal attention on global Source layers |
| MLP Type & Size | SwiGLU (intermediate_size = 384) | 3.0× expansion ratio |
| Vocabulary Size | 4,096 (Case-Folded Trie + Byte Fallback) | Tied input/output embeddings (524,288 params) |
| Positional Encoding | RoPE (rope_theta = 500,000) | High base prevents long-distance decay |
| Stability | QK-Norm (fixed γ=1) + Pre-RMSNorm | QK-Norm applied as plain RMSNorm (no learnable gain), matching LLaMA 3 |

### Exact Parameter Breakdown

**Trainable parameters (4,954,240):**

- **Tied Token Embeddings** (4,096 × 128): **524,288** (10.58%)
- **Attention Projections** (24 layers; W_q and W_o on all 24, W_k and W_v on 12 even layers only): **884,736** (17.86%)
  - 12 KV-Generating (even) Layers: 12 × [(128×128) + 2×(128×32) + (128×128)] = 491,520
  - 12 KV-Sharing (odd) Layers: 12 × [(128×128) + (128×128)] = 393,216
- **SwiGLU MLPs** (24 × [3 × 128 × 384]): **3,538,944** (71.43%)
- **Learnable RMSNorms** (attn_norm + ffn_norm on 24 layers, plus final_norm): **6,272** (0.13%)
  - 24 × 128 (attn_norm) + 24 × 128 (ffn_norm) + 128 (final_norm) = 6,272

**Fixed non-trainable buffers (1,536) — serialized in `model.bin` but excluded from the trainable count:**

- **QK-Norms** (q_norm + k_norm, γ=1 fixed, matching LLaMA 3's QK-Norm design): **1,536**
  - 24 × 32 (q_norm) + 24 × 32 (k_norm) = 1,536

**Verification:** 524,288 + 884,736 + 3,538,944 + 6,272 = **4,954,240** (trainable)  
Serialized total: 4,954,240 + 1,536 = **4,955,776**

### A Note on QK-Norm

The `q_norm` and `k_norm` tensors are applied as plain RMSNorm (γ=1) without learnable gains, matching the LLaMA 3 design. They are serialized in `model.bin` for forward-compatibility (a future fine-tune could convert them to trainable), but they are not updated during pretraining. This keeps the **trainable parameter count at exactly 4,954,240**, matching the header checksum.

## 2. Design Rationale: Why These Choices?

### A. Deep-and-Thin (24L × 128d) Over Wide-and-Shallow

At the sub-10M parameter scale, wide-and-shallow models memorize surface n-grams quickly but struggle with multi-step logic because tokens pass through too few sequential transformations. Stacking 24 thin layers gives every token 24 iterative refinement steps—allowing early layers to parse syntax, middle layers to resolve pointers, and upper layers to execute multi-hop deduction.

### B. Compact 4,096 Case-Folded Trie Vocabulary with Byte Fallback

- **Parameter Efficiency**: A standard 32K vocabulary at d_model = 128 consumes 4.10M parameters—over 80% of the entire model budget. Capping the vocabulary at 4,096 tokens (3,834 core words/subwords + 256 raw UTF-8 byte tokens + 6 special tokens) with tied input/output embeddings keeps embedding overhead at 10.6% while avoiding the severe sequence-length bloat of pure 256-byte tokenization.
- **Trie Lookup & Case-Folding**: Instead of running regex-based BPE merges during inference, tokenization uses a deterministic longest-match trie walk with input case-folding. Case-folding prevents capitalized words and proper nouns from fragmenting into inefficient byte sequences, while the trie runs cleanly in C without dynamic memory allocation.

### C. Why MQA Instead of GQA or MLA?

- **Multi-Query Attention (MQA)**: Uses 1 KV head (head_dim = 32), requiring only 8,192 KV parameters per generating layer.
- **Why not GQA?** Doubling to 2 KV heads costs ~196K extra parameters (~1 full transformer layer) and doubles KV cache size for minimal gain at d_model = 128.
- **Why not MLA?** Multi-Head Latent Attention requires extra up-projection matrices (W_UK, W_UV) and decoupled RoPE keys that consume parameter budget better used for MLP capacity and depth.

### D. Low KV Cache Footprint via FP8 Quantization (with CSA2 Compute Routing)

The KV cache is reduced through **two independent optimizations**, but only one of them reduces memory:

1. **CSA2 Source/Reader routing** — a **compute** optimization. Only the 6 Source layers (even layers within global pairs at 0-indexed layers 2, 6, 10, 14, 18, 22) compute K and V projections. The 6 Reader layers (odd layers 3, 7, 11, 15, 19, 23) skip K/V projection entirely and reuse the Source layer's cached K and V. This saves ~24,576 MACs per Reader layer per token during prefill and decode.
2. **FP8 E4M3 quantization** — the **memory** optimization. The 6 global Source slots store K and V as 1-byte FP8 codes plus one FP32 scale per (token, head) row: **36 bytes/vector** instead of 64 bytes/vector in FP16.

**Important:** CSA2 does **not** reduce memory. The "even layer computes, odd layer reuses" pattern was already present in the pre-CSA2 design, and readers always allocated 0 bytes. CSA2's contribution is strictly compute (fewer projections during prefill). The full memory reduction is from FP8.

| Configuration | Global KV (bytes) | Local KV (bytes) | Total (bytes) | Bytes/token @ 4K |
|---|---|---|---|---|
| FP16 KV (no FP8) | 4,718,592 | 589,824 | 5,308,416 | 1,296 |
| **FP8 global + FP16 local (final)** | **2,654,208** | **589,824** | **3,244,032** | **792** |

- **Global KV at FP8**: 6 Source slots × 4,096 tokens × 108 bytes/token/slot = 2,654,208 bytes
- **Local SWA at FP16**: 6 slots × 512 tokens × 192 bytes/token/slot = 589,824 bytes
- **Bytes/token amortized at 4K**: 3,244,032 / 4,096 = 792 exactly

CSA2's compute savings are additive on top of the FP8 memory savings — you get both — but they operate on different metrics. The memory number (792 B/token) is entirely attributable to FP8. The compute number (~147K MACs/token saved during decode) is entirely attributable to CSA2.

*(All sizes reported as decimal MB, 1 MB = 10⁶ bytes. Exact final total = 3,244,032 bytes = 3.24 MB = 792 bytes/token amortized at 4K.)*

## 3. Systems & Training Optimizations (CPU-First Design)

To train and run a 24-layer neural model on standard multi-core CPUs without running out of RAM or bottlenecking on vocabulary projections, the pipeline incorporates four systems-level design choices:

1. **Sampled Candidate Softmax (Training Speedup)**: Computing a full 128 × 4,096 output projection and softmax over all 4,096 classes at every token position is expensive on CPU. During pretraining, the output layer computes logits and cross-entropy loss over a compact candidate union consisting of the ground-truth target token, top frequent unigrams, and sampled negative tokens (≤ 96 candidates per step), switching to full-vocabulary evaluation only during validation and inference.

2. **Count-Aware Embedding Learning Rate Scaling**: Standard optimizers update frequent stop-words thousands of times more often than rare logic or variable tokens, causing rare token embeddings to drift or underfit. Embedding row updates use a frequency-dampened step size:

   η_embed(w) = η_0 / (1 + α · ln(1 + count(w)))

   where `count(w)` is precomputed once from the training corpus during shard preparation and persisted to `data/vocab_counts.npy`. This stabilizes high-frequency function words while allowing rare reasoning tokens to converge cleanly.

3. **Zero-Copy Disk-to-Memory Streaming Data Loader**: Training shards are stored as flat pre-tokenized binary files and streamed via a fixed 64 MB mmap sliding window with boundary-aligned buffer shifting (`memmove`). This eliminates Python dataloader worker overhead and guarantees constant memory usage regardless of dataset size. Note: `numpy.memmap` is zero-copy from disk into the process address space, but assembling a training mini-batch still performs one unavoidable copy into PyTorch tensors.

4. **Minimal Runtime Dependencies**: Inference and data preprocessing run directly against the C standard library (`libc`, `libm`, `pthread`) without requiring external GPU runtimes or heavy BLAS libraries.

A native C++17 training engine (`bin/train`, AVX1-tuned GEMM, fused kernels, flash-attention-style backward, no external ML libraries) is included alongside the PyTorch reference (`python/train.py`). Measured on the i5-3210M it reaches 174 tok/s at Stage 1 (0.59× the PyTorch baseline) and 146 tok/s parallel prefill at 4K (3.69× the per-token baseline); the training speedup is not yet competitive, so the engine is provided but not released as the default path.

## 4. How the Model Performs Long-Context Multi-Step Recall

1. **Hierarchical Information Routing**: The 6 local sliding-window pairs act as local syntax and induction heads, binding adjacent tokens (such as variable names and their assigned values) into dense representations within a 512-token radius.

2. **Uncompressed Global Retrieval**: The 6 Source layers (even layers within global pairs) attend over all 4,096 causal positions without token eviction. Because a 5M model has a narrow representational bottleneck (d_model = 128), keeping exact, uncompressed KV states across all 6 Source layers ensures no key facts are dropped.

3. **Multi-Hop State Passing**: The 6 interleaved global pairs allow the model to execute multi-step retrieval sequentially. Source layers are at 0-indexed layers 2, 6, 10, 14, 18, 22. Reader layers (3, 7, 11, 15, 19, 23) reuse the preceding Source layer's KV:
   - **Layers 2–3 (Global 1 of 6)**: Locate the query entity and retrieve its first-hop reference pointer.
   - **Layers 6–7 (Global 2 of 6)**: Use the retrieved pointer as a new query key to fetch the second-hop fact elsewhere in the window.
   - **Layers 10–11 (Global 3 of 6)**: Continue pointer chasing for 3-hop scenarios.
   - **Layers 14–15 (Global 4 of 6)**: Begin verification passes.
   - **Layers 18–19 (Global 5 of 6)**: Cross-check the retrieved facts.
   - **Layers 22–23 (Global 6 of 6)**: Format the final output.

4. **Positional Resolution**: With `rope_theta = 500,000`, rotary frequency decay is slow enough that the highest-frequency dimensions (indices 0–7 of 16 pairs) encode fine-grained local position up to ~2K tokens, while lower-frequency dimensions act as coarse positional anchors across the full 4,096-token window.

## 5. Training Recipe: Teaching 4K Multi-Step Recall

A 5M model will not learn 4K multi-step recall from short-context next-token prediction alone. Training is split into two sequential stages with the **same rope_theta = 500,000** throughout.

### Stage 1: Short-Context Foundation (85–90% of Training Tokens)

- **Context Length**: 512 or 1,024 tokens.
- **Data Focus**: High-density, clean synthetic data (reasoning traces, step-by-step Chain-of-Thought, structured logic, and domain syntax). Noisy web scrapes are excluded because a 5M parameter budget lacks capacity for broad trivia memorization.
- **Goal**: Stabilize all 24 layers, form induction heads in the local layers, and lock in step-by-step reasoning patterns.

### Stage 2: 4K Context Extension & Multi-Hop Recall (10–15% of Training Tokens)

- **Context Length**: 4,096 tokens.
- **Required Synthetic Recall Mixtures**:
  1. **Single- & Multi-Needle Retrieval (NIAH)**: Embed 1 to 5 key-value facts at random depths across 4,096 tokens of distractor text and query them at the end.
  2. **Multi-Hop Pointer Chasing**: Place Fact A→B at token 325, Fact B→C at token 2,450, Fact C→Answer at token 3,550, and query Answer given A at token 4,050.
  3. **Variable Tracking / State Updates**: Repeatedly assign and overwrite variables across 4K tokens (x = 4 … x = x + 3 … y = x * 2) so the Source layers learn to attend to the most recent valid state rather than stale occurrences.
  4. **Explicit Scratchpad / CoT Targets**: Require target outputs to write out intermediate hops (Step 1: Found A→B. Step 2: Found B→C. Answer: C) before producing the final answer.

## 6. Inference Guidelines

- **Keep Model Weights in FP16 / BF16 (~9.9 MB)**: Avoid 4-bit weight quantization; at 5M parameters, weight rounding noise degrades multi-layer attention routing.
- **FP8 KV Cache (Default)**: Source layers use FP8 E4M3 with per-(token, head) FP32 scales. Local SWA layers remain FP16. Total KV at 4K: **3.24 MB (792 bytes/token)**.
- **Q8_0 Option**: When running multiple concurrent 4K sessions in extremely tight RAM, quantize the FP16 local SWA slots to INT8, reducing total KV to **~2.13 MB** while preserving recall accuracy. (Source layers remain FP8.)
