# Model Architecture & Forward Pass Specification (ARCHITECTURE.md)

This document specifies the exact mathematical operations, tensor shapes, attention masking rules, and KV cache memory layout required for both python/model.py and cpp/src/model.cpp.

## 1. Core Dimensions & Parameter Count

| Symbol | Name | Value | Notes |
|---|---|---|---|
| V | vocab_size | 4096 | 0..5 special, 6..261 UTF-8 bytes, 262..4095 subwords |
| D | d_model | 128 | Residual stream hidden dimension |
| L | n_layers | 24 | Indexed l ∈ {0, 1, …, 23} |
| H_q | n_q_heads | 4 | Query attention heads |
| H_kv | n_kv_heads | 1 | Multi-Query Attention (MQA) |
| d_h | head_dim | 32 | D / H_q = 128 / 4 |
| D_ff | d_ff | 384 | SwiGLU hidden dimension (3 × D) |
| T_max | max_seq_len | 4096 | Maximum sequence length |
| W | swa_window | 512 | Local sliding window radius |
| Θ | rope_theta | 500000.0 | Rotary Position Embedding base frequency |
| ε | rms_norm_eps | 1e-6 | Numerical stability constant |

### Exact Parameter Verification

**Trainable parameters: 5,003,392** (4,954,240 base + 49,152 GLA gates; header `total_params` stays 4,954,240 for the base checksum)  
**Serialized parameter-equivalents: 5,004,928** (trainable + 1,536 fixed QK-Norm buffers)

- **Token Embeddings (Tied with LM Head)**: 4096 × 128 = **524,288**
- **Even Layers** (l ∈ {0, 2, …, 22}, 12 layers):
  - Attention (W_q, W_k, W_v, W_o): (128×128) + (32×128) + (32×128) + (128×128) = 40,960
  - SwiGLU (W_gate, W_up, W_down): 3 × (384 × 128) = 147,456
  - Learnable norms (attn_norm, ffn_norm): 128 + 128 = 256
  - Fixed QK-Norm buffers (q_norm, k_norm, γ=1): 32 + 32 = 64
  - Subtotal: 12 × (40,960 + 147,456 + 256) = 12 × 188,672 = **2,264,064** trainable
  - Fixed buffer subtotal: 12 × 64 = **768** serialized-only
- **Odd Layers** (l ∈ {1, 3, …, 23}, 12 layers — no W_k, W_v):
  - Attention (W_q, W_o): (128×128) + (128×128) = 32,768
  - SwiGLU: 147,456
  - Learnable norms: 256
  - Fixed QK-Norm buffers: 64
  - Subtotal: 12 × (32,768 + 147,456 + 256) = 12 × 180,480 = **2,165,760** trainable
  - Fixed buffer subtotal: 12 × 64 = **768** serialized-only
- **Final RMSNorm** (final_norm, learnable): **128**
- **GLA Gates** (version 2, six global Source layers 2,6,10,14,18,22; pair-shared with their Readers):
  - W_alpha [32 × 128] + W_beta [32 × 128] per pair = 8,192
  - 6 × 8,192 = **49,152**

**Base trainable total:** 524,288 + 2,264,064 + 2,165,760 + 128 = **4,954,240** ✓  
**GLA-inclusive trainable total:** 4,954,240 + 49,152 = **5,003,392** (+0.992%, within the approved ±1%) ✓  
**Serialized total:** 5,003,392 + 768 + 768 = **5,004,928** ✓

### QK-Norm Semantics

`q_norm` and `k_norm` are applied as plain RMSNorm with γ=1 (no learnable gain), matching LLaMA 3's QK-Norm design. In `model.bin`, all 1,536 values are stored as `1.0` (float32) for forward-compatibility, but they remain fixed during pretraining. The binary format allows a future fine-tune to unfreeze them without any schema change.

## 2. Layer-by-Layer Hybrid Layout & CSA2 Routing

The 24 layers are grouped into 12 consecutive pairs p = ⌊l / 2⌋ ∈ {0, 1, …, 11}.

### 2.1 CSA2 Source / Reader Routing

Inspired by DeepSeek-V4.1-Flash's CSA2 layer sharing, only a subset of layers compute the global K/V. The rest reuse it. In version-2 files (`use_gla = 1`) the global pairs run the linear-time GLA recurrence and keep **no global KV cache**; the Source/Reader sharing below applies to the per-layer K/V tensors used by that recurrence. Version-1 files retain the cached softmax behaviour.

**Source layers (6 total):** even layers inside each global pair:

Source(l) is a Source layer for l ∈ {2, 6, 10, 14, 18, 22}

These layers compute K_raw and V, apply k_norm + RoPE to produce two finalized keys, and (version 1) store K_final^(2p), K_final^(2p+1), and V in slot p. With GLA the keys/values stay unquantized in registers and drive the recurrence.

**Reader layers (6 total):** odd layers inside each global pair:

Reader(l) reuses the KV from Source(l − 1) for l ∈ {3, 7, 11, 15, 19, 23}

Reader layers apply their own q_norm to queries, but they do **not** compute or store K or V. They read the Source layer's finalized keys and shared V directly.

**Local SWA layers (12 total):** all layers inside local pairs (p ∈ {0, 2, 4, 6, 8, 10}) continue to maintain their own fixed 512-token SWA KV ring buffers in FP16, computed by the even layer of each local pair.

### 2.2 Attention Span (global_layer_mask = 0x00CCCCCC)

- **Global Pairs** (p ∈ {1, 3, 5, 7, 9, 11}; layers 2–3, 6–7, 10–11, 14–15, 18–19, 22–23): GLA recurrence over all causal positions j ∈ [0, t]. Compute and state are O(T · d_h²) instead of O(T²).
- **Local SWA Pairs** (p ∈ {0, 2, 4, 6, 8, 10}; layers 0–1, 4–5, 8–9, 12–13, 16–17, 20–21): exact softmax attention over causal positions j ∈ [max(0, t − 511), t], unchanged.

## 3. Exact Forward Pass Order (Per Token t at Layer l)

Given input residual state x_t ∈ ℝ¹²⁸:

### Step 1: Pre-Attention RMSNorm

x̂_t = RMSNorm(x_t, γ_attn^(l)) = x_t / √(mean(x_t²) + ε) ⊙ γ_attn^(l)

### Step 2: Projections & CSA2 KV Routing

- **Query projection** (all layers): Q_t = W_q^(l) · x̂_t ∈ ℝ^(4×32)
- **Value projection**:
  - If l is a **Source layer** (even layer in global pair) or **local even layer**: compute V_t = W_v^(l) · x̂_t ∈ ℝ^(1×32) and store in cache slot p = l / 2. With GLA (`use_gla = 1`), global pairs keep V unquantized and shared with the Reader instead of caching it.
  - If l is a **Reader layer** (odd layer in global pair): fetch V_t from Source slot p = (l − 1) / 2. **Do not compute V.**
- **Raw key** (only computed on Source layers and local even layers): K_t^raw = W_k^(l) · x̂_t ∈ ℝ^(1×32).

### Step 3: Dual K-Norm, RoPE, and Per-Layer Key Caching (Source Layers Only)

Each global slot p owns **two finalized key streams**, K_final^(2p) and K_final^(2p+1), produced by the Source layer 2p and cached for use by both the Source layer and its Reader layer.

- **Key-Norm** (per-layer, applied to the shared K_raw):
  - Source layer: K_norm^(2p) = RMSNorm(K_t^raw, γ_k^(2p))
  - Reader layer (computed at Source time): K_norm^(2p+1) = RMSNorm(K_t^raw, γ_k^(2p+1))
- **RoPE** (per-layer, same θ = 500,000 and position t for both): For adjacent pairs (2i, 2i+1), i ∈ {0, …, 15}:
  θ_i = Θ^(−2i/32), and [u'_{2i}, u'_{2i+1}] = [[cos(t θ_i), −sin(t θ_i)], [sin(t θ_i), cos(t θ_i)]] · [u_{2i}, u_{2i+1}]
  - K_final^(2p)_t = RoPE(K_norm^(2p), t)
  - K_final^(2p+1)_t = RoPE(K_norm^(2p+1), t)
- **Cache write (FP8)**: Store K_final^(2p)_t, K_final^(2p+1)_t, and V_t in slot p using **FP8 E4M3** format (see §6). Per token per slot: **108 bytes** (3 vectors × (32 FP8 bytes + 4 FP32 scale bytes) = 108 bytes).
- **Cache read**: Source layer 2p attends using its own K_final^(2p); Reader layer 2p + 1 attends using the cached K_final^(2p+1). Both read the shared V from slot p.

**Caching policy rationale.** Storing both finalized keys costs 1.5× the memory of storing only K_raw, but eliminates per-step k_norm + RoPE recomputation. At 4K context, recomputation would add ≈100 MFLOP per decode step—comparable to the attention computation itself, and roughly 20 ms per step on Ivy Bridge. With FP8 quantization, the memory cost is 108 bytes/token/slot instead of 192 bytes/token/slot (FP16), a **44% reduction**. **Version 2 with GLA skips this cache entirely**: the six global pairs keep a 32×32 recurrent state per layer (24 × 4 KB = 96 KB) and read the unquantized shared K/V directly.

### Step 4: Causal Attention (global GLA / local softmax)

Determine valid key range W(t, l):
- **Global Source/Reader** (p ∈ {1, 3, 5, 7, 9, 11}): W(t, l) = {0, 1, …, t}
- **Local SWA** (p ∈ {0, 2, 4, 6, 8, 10}): W(t, l) = {max(0, t − 511), …, t}

**Global pairs — GLA recurrence (version 2).** With x̂_t the pre-attention normed state of the pair's Source layer, and gate weights stored on the Source and shared with the Reader:

α_t = σ(W_α · x̂_t) ∈ ℝ³² (forget gate)
β_t = σ(W_β · x̂_t) ∈ ℝ³² (write gate)
S_t = diag(α_t) · S_{t−1} + (β_t ⊙ K_final^(l)_t) · (V_t)^T ∈ ℝ³²ˣ³², S_{−1} = 0
o_{t,h} = (Q̃_{t,h})^T · S_t ∈ ℝ³², for h ∈ {0, 1, 2, 3}

The state S is maintained per layer (96 KB total for the 24 layers) and the layer costs O(T · d_h²) instead of O(T²). K_final^(l) and V are the pair-shared, unquantized Source tensors; K_final^(l) for the Reader uses the Reader's own k_norm and RoPE. The residual update is unchanged: x'_t = x_t + W_o^(l) · [o_{t,0} ‖ … ‖ o_{t,3}].

**Local SWA pairs — softmax attention (unchanged).** For each query head h ∈ {0, 1, 2, 3} attending to the shared KV head:
- s_{h,j} = ⟨Q̃_{t,h}, K_final^(l)_j⟩ / √32   for all j ∈ W(t, l)
- α_{h,j} = softmax_{j∈W} (s_{h,j})
- o_{t,h} = Σ_{j∈W} α_{h,j} · V_j

Concatenate o_t = [o_{t,0} ‖ o_{t,1} ‖ o_{t,2} ‖ o_{t,3}] ∈ ℝ¹²⁸ and update residual:
x'_t = x_t + W_o^(l) · o_t

**FP8 reconstruction**: For Source layers, K_final and V are stored as FP8 E4M3 codes plus an FP32 scale per (token, head). At attention time:

reconstructed_value = code · scale

where `scale = max(amax(row) / 448, ε)` and `448` is the maximum finite value in E4M3.

Note: Q̃_{t,h} = RoPE(RMSNorm(Q_{t,h}, γ_q^(l)), t). QK-Norm ordering is fixed: RMSNorm first, then RoPE.

### Step 5: Pre-FFN RMSNorm & SwiGLU MLP

x̂'_t = RMSNorm(x'_t, γ_ffn^(l))
SwiGLU(x̂'_t) = W_down^(l) · (SiLU(W_gate^(l) · x̂'_t) ⊙ (W_up^(l) · x̂'_t)),  SiLU(z) = z / (1 + e^(−z))
x_t^out = x'_t + SwiGLU(x̂'_t)

### Step 6: Final Output Head

After layer l = 23:
y_t = RMSNorm(x_t^out, γ_final),  logits_t = W_embed · y_t ∈ ℝ^4096

## 4. KV Cache Memory Budget at T = 4,096 (Final Configuration)

### 4.1 FP8 E4M3 Format

Each 32-dim key or value vector is stored as:
- 32 × FP8 E4M3 codes (1 byte each) = 32 bytes
- 1 × FP32 scale = 4 bytes
- **Total per vector = 36 bytes** (vs. 64 bytes in FP16)

### 4.2 Per-Slot Token Size

| Layer type | Vectors per token | Format | Bytes/token/slot |
|---|---|---|---|
| Global Source (FP8) | 2 finalized K + 1 shared V | 3 × 36 B | **108 B** |
| Global Reader (FP8) | 0 (reuse Source) | — | **0 B** |
| Local even (FP16) | 2 finalized K + 1 shared V | 3 × 64 B | **192 B** |
| Local odd (FP16) | 0 (reuse local even) | — | **0 B** |

### 4.3 Total KV Cache

Version 1 (softmax globals):

| Component | Count | Tokens | Bytes/token | Total bytes |
|---|---|---|---|---|
| Global Source (FP8) | 6 slots | 4,096 | 108 | 2,654,208 |
| Global Reader (FP8) | 6 slots | — | 0 | 0 |
| Local SWA (FP16) | 6 slots | 512 | 192 | 589,824 |
| **Total** | | | | **3,244,032** |

**Total = 3,244,032 bytes = 3.24 MB = 792 bytes/token amortized at 4K.**

Version 2 with GLA (`use_gla = 1`) removes the global cache:

| Component | Count | Tokens | Bytes/token | Total bytes |
|---|---|---|---|---|
| Global GLA state | 24 layers | — | 32×32×4 B | 98,304 |
| Global Source/Reader KV | — | — | 0 | 0 |
| Local SWA (FP16) | 6 slots | 512 | 192 | 589,824 |
| **Total** | | | | **688,128** |

**Total = 688,128 bytes ≈ 0.69 MB**, of which the reported KV allocation is 589,824 bytes (168 bytes/token amortized at 4K) plus the transient 96 KB recurrent state.

### 4.4 Optional Q8_0 for Local SWA

If local SWA slots are also quantized to INT8 (Q8_0):

Each 32-dim vector = 32 × int8 + 1 × FP16 scale = 34 bytes; 3 vectors per slot = 102 bytes.
Local: 6 × 512 × 102 = 313,344 bytes.
**Total (Q8 local + FP8 global) = 2,654,208 + 313,344 = 2,967,552 bytes ≈ 2.97 MB (724 bytes/token).**
With GLA the global term is zero: 313,344 + 98,304 = 411,648 bytes. Note that GLA itself keeps K/V in FP16/FP32 registers; `use_fp8_kv` affects only the legacy softmax path and the local SWA cache in version 2.
