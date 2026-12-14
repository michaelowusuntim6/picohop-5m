#pragma once

namespace picohop {

class ThreadPool;

// C[M,N] = A[M,K] * B[K,N] + beta * C[M,N], all row-major float32.
// AVX1-only (Ivy Bridge has no FMA or AVX2); packing follows the Goto/BLIS
// 5-loop design (jc/pc/ic/jr/ir) with a 6x16 register microkernel:
//   https://deepwiki.com/amd/blis/5.1-gemm-implementation
//   https://arxiv.org/html/2302.08417v2  (Goto's algorithm / BLIS loops)
// AVX1 vmulps runs 0.5 cyc, vaddps 1 cyc on Ivy Bridge (uops.info), so every
// accumulator update is one mul + one add (no FMA), with 12 YMM accumulators
// for the 6x16 tile leaving 4 registers for A broadcast / B loads.
void gemm(float* C, const float* A, const float* B,
          int M, int N, int K, float beta = 0.0f);

// Naive reference (also used as the small-shape dispatch path).
void gemm_naive(float* C, const float* A, const float* B,
                int M, int N, int K, float beta);

// Set a persistent pool for row-parallel GEMM (nullptr = single-threaded).
void gemm_set_thread_pool(ThreadPool* pool);

}  // namespace picohop
