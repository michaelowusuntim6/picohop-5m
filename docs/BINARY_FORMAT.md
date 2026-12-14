# PicoHop-5M Binary Serialization Formats (BINARY_FORMAT.md)

All binary artifacts shared between the Python training pipeline and the C++17 inference/data engine follow the strict little-endian layouts below. Every tensor block and file section is padded to 64-byte boundaries so C++ mmap pointers can be cast directly to AVX/AVX2/AVX-512 or NEON SIMD vectors without unaligned memory faults or heap copies.

## 1. General Conventions

- **Endianness**: Little-endian (`<` in Python struct, native x86_64/ARM64 in C++).
- **Alignment**: All data payloads start at a byte offset divisible by 64 (offset % 64 == 0). Unused header/padding bytes must be zero-filled (0x00).
- **String Encoding**: UTF-8 without null terminators inside binary tables; explicit uint16_t or uint32_t byte lengths precede every string.
- **Weight Precision**: Model weights are exported in IEEE 754 float32 (dtype = 0) or IEEE 754 float16 (dtype = 1). All RMSNorm weights (attn_norm, ffn_norm, q_norm, k_norm, final_norm) are always stored in float32 regardless of global weight precision.
- **KV Cache Precision**: Global Source slots use **FP8 E4M3** (1 byte/element + FP32 scale per (token, head)). Local SWA slots use **FP16** by default, or **INT8 (Q8_0)** when optional local quantization is enabled. In version-2 `use_gla = 1` files the six global pairs keep an O(head_dim²) recurrent state instead of a KV cache, so the global allocation is skipped entirely and only the six local SWA ring slots remain (589,824 bytes at 4K context).

## 2. Model Weights File (model.bin)

### A. Fixed 256-Byte Header (Bytes 0x00 – 0xFF)

| Offset | Size | C++ Type | Field Name | Expected Value / Description |
|---|---|---|---|---|
| 0x00 | 4 | uint32_t | magic | 0x354D4C53 ("SLM5" in ASCII) |
| 0x04 | 4 | uint32_t | version | 2 (1 = legacy softmax globals) |
| 0x08 | 4 | uint32_t | dtype | 0 = float32, 1 = float16 (for non-norm matrices) |
| 0x0C | 4 | uint32_t | vocab_size | 4096 |
| 0x10 | 4 | uint32_t | d_model | 128 |
| 0x14 | 4 | uint32_t | n_layers | 24 |
| 0x18 | 4 | uint32_t | n_q_heads | 4 |
| 0x1C | 4 | uint32_t | n_kv_heads | 1 (head_dim = d_model / n_q_heads = 32) |
| 0x20 | 4 | uint32_t | d_ff | 384 |
| 0x24 | 4 | uint32_t | max_seq_len | 4096 |
| 0x28 | 4 | uint32_t | swa_window | 512 |
| 0x2C | 4 | uint32_t | kv_share_factor | 2 |
| 0x30 | 4 | float | rope_theta | 500000.0f |
| 0x34 | 4 | float | rms_norm_eps | 1e-6f |
| 0x38 | 4 | uint32_t | global_layer_mask | 0x00CCCCCC |
| 0x3C | 4 | uint32_t | tie_embeddings | 1 |
| 0x40 | 4 | uint32_t | use_csa2 | 1 (enable CSA2 Source/Reader routing) |
| 0x44 | 4 | uint32_t | use_fp8_kv | 1 (global Source KV in FP8 E4M3) |
| 0x48 | 4 | uint32_t | use_q8_local_kv | 0 (1 = quantize local SWA to INT8) |
| 0x4C | 4 | uint32_t | fp8_e4m3_max | 448 (max finite E4M3 code) |
| 0x50 | 8 | uint64_t | total_params | 4954240 (base trainable count; GLA gates add 49152) |
| 0x58 | 4 | uint32_t | use_gla | 1 = GLA recurrence on the six global pairs (version 2+) |
| 0x5C | 164 | uint8_t[164] | reserved | Zero-padded to byte 256 (0x100) |

### B. Contiguous Tensor Payload (Byte 0x100 Onward)

Tensors are written in row-major (C-contiguous) order. Each individual tensor is padded with 0x00 bytes so the next tensor starts on a 64-byte aligned offset.

1. **Global Embeddings & Final Norm**
   - `tok_embeddings`: [vocab_size, d_model] (4096 × 128, dtype)
   - `final_norm`: [d_model] (128, always float32)

2. **Per-Layer Weights** (for layer_idx = 0 … n_layers − 1)
   - `attn_norm`: [d_model] (128, always float32)
   - `q_norm`: [head_dim] (32, always float32)
   - `k_norm`: [head_dim] (32, always float32) — present on all 24 layers
   - `wq`: [n_q_heads * head_dim, d_model] (128 × 128, dtype)
   - **Conditional KV Projections** (ONLY when layer_idx is a Source layer or local even layer):
     - `wk`: [n_kv_heads * head_dim, d_model] (32 × 128, dtype)
     - `wv`: [n_kv_heads * head_dim, d_model] (32 × 128, dtype)
     - (When layer_idx is a Reader layer, `wk` and `wv` are omitted entirely.)
   - `wo`: [d_model, n_q_heads * head_dim] (128 × 128, dtype)
   - **Conditional GLA Gates** (version 2, `use_gla = 1`, and `layer_idx % 4 == 2`, i.e. the six global Source layers 2,6,10,14,18,22):
     - `w_alpha`: [head_dim, d_model] (32 × 128, dtype) — forget gate
     - `w_beta`: [head_dim, d_model] (32 × 128, dtype) — write gate
     - The Reader of each pair (`layer_idx % 4 == 3`) reuses these weights; no gate tensors are serialized for it.
   - `ffn_norm`: [d_model] (128, always float32)
   - `w_gate` (w1): [d_ff, d_model] (384 × 128, dtype)
   - `w_up` (w3): [d_ff, d_model] (384 × 128, dtype)
   - `w_down` (w2): [d_model, d_ff] (128 × 384, dtype)

> **Note on QK-Norm serialization:** `q_norm` and `k_norm` are serialized as float32 tensors of length 32 per layer, initialized to all 1.0. They are stored in `model.bin` for forward-compatibility but are **excluded from the trainable-parameter count**. The header checksum `total_params = 4954240` counts only base trainable parameters; version-2 files add 49,152 pair-shared GLA gate parameters for a trainable total of **5,003,392** (the 1,536 QK-Norm buffers are serialized but not trained). Files with version 1 load through the legacy softmax path and read no gate tensors.

### C. FP8 KV Scale Layout (Runtime, Not in model.bin)

The FP8 KV cache stores, for each (token, head) row:
- 32 × uint8 E4M3 codes (32 bytes)
- 1 × float32 scale (4 bytes)
- **Total = 36 bytes per vector**

The scale is computed at write time:
scale = max(amax(row) / 448.0f, 1e-12f)
code = round_e4m3(clamp(row / scale))
read = code_to_f32(code) * scale
where `448` is the maximum finite value representable in E4M3. All-zero rows use `scale = 1.0` and round-trip exactly.

## 3. Pre-Tokenized Training Shard File (*.shard)

### A. 64-Byte Header (Bytes 0x00 – 0x3F)

| Offset | Size | C++ Type | Field Name | Description |
|---|---|---|---|---|
| 0x00 | 4 | uint32_t | magic | 0x44524853 ("SHRD" in ASCII) |
| 0x04 | 4 | uint32_t | version | 1 |
| 0x08 | 4 | uint32_t | vocab_size | 4096 |
| 0x0C | 4 | uint32_t | eos_token_id | 2 (`<|endoftext|>`) |
| 0x10 | 8 | uint64_t | num_tokens | Total uint16_t token IDs stored in payload |
| 0x18 | 8 | uint64_t | num_docs | Total documents separated by eos_token_id |
| 0x20 | 32 | uint8_t[32] | reserved | Zero-padded to byte 64 (0x40) |

### B. Token Payload (Byte 0x40 Onward)

- Flat contiguous array of `uint16_t[num_tokens]`.
- Every token ID must satisfy 0 ≤ token_id < 4096.
- Documents are concatenated back-to-back, each terminated by a single `eos_token_id` (2).
- **No BOS token is emitted**. Documents begin immediately after the previous `eos`.

## 4. Serialized Trie Vocabulary File (vocab.trie)

### A. Special Token ID Reservations

- 0: `<|pad|>`
- 1: `<|unk|>` (reserved; never emitted due to byte fallback)
- 2: `<|endoftext|>`
- 3: `<|system|>`
- 4: `<|user|>`
- 5: `<|assistant|>`
- 6 – 261: Raw UTF-8 byte fallback tokens (0x00 through 0xFF, mapped as token_id = 6 + byte_val)
- 262 – 4095: 3,834 lowercase subword/word entries

### B. Binary Layout

1. **64-Byte Header**:
   - `magic` (uint32_t): 0x45495254 ("TRIE")
   - `version` (uint32_t): 1
   - `vocab_size` (uint32_t): 4096
   - `num_nodes` (uint32_t): Total trie nodes
   - `case_fold` (uint32_t): 1 (ASCII uppercase 'A'-'Z' folded to 'a'-'z')
   - `reserved` (uint8_t[44]): Zero-padded to 64 bytes

2. **Flat Node Array** (`TrieNode[num_nodes]`): each node is a fixed 16-byte struct:

   ```cpp
   struct alignas(16) TrieNode {
       int32_t token_id;      // >= 0 if valid word end, -1 otherwise
       uint16_t first_child;  // Index into node array (0 = none)
       uint16_t next_sibling; // Index into node array (0 = none)
       uint8_t byte_val;      // Edge byte (0x00 - 0xFF)
       uint8_t pad[7];        // Explicit zero padding to 16 bytes
   };
   

3. **64-Byte Aligned Decode Table** (Byte 64 + num_nodes * 16 padded to 64B):

uint16_t offsets[4097]: Byte offsets into the string blob for decoding token_id → UTF-8 string.

char string_blob[...]: Concatenated UTF-8 strings for all 4,096 tokens.
