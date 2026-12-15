#include "gemm.hpp"

#include "thread_pool.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace picohop {
namespace {

ThreadPool* g_pool = nullptr;

constexpr int MR = 6;
constexpr int NR = 16;
constexpr int KC = 128;  // L1: 128*(6+16)*4 = 11,264 B
constexpr int MC = 192;  // L2: 192*128*4 = 98,304 B
constexpr int NC = 768;  // L3: 192*768*4 = 589,824 B

void* aligned(size_t bytes) {
    void* p = nullptr;
    if (::posix_memalign(&p, 64, bytes) != 0) return nullptr;
    return p;
}

// 6x16 register microkernel. A panel is k-major (row stride ld_a), B panel is
// k-major (row stride ld_b). Accumulation uses vmulps+vaddps pairs because
// Ivy Bridge has AVX1 but no FMA (uops.info: VMULPS 0.5 cyc, VADDPS 1 cyc).
inline void micro_6x16(const float* Ap, int ld_a, const float* Bp, int ld_b,
                       int mr, int nr, int kc, float* tmp) {
    __m256 acc[6][2];
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 2; ++j) acc[i][j] = _mm256_setzero_ps();
    }
    // AVX1 has 16 YMM registers. Keeping all six A broadcasts live alongside
    // the 12 accumulators and 2 B vectors (20 live values) spills. Broadcast
    // one A value at a time instead: 12 acc + 2 B + 1 A + 1 product = 16.
    for (int k = 0; k < kc; ++k) {
        const __m256 bv0 = _mm256_loadu_ps(Bp + k * ld_b);
        const __m256 bv1 = _mm256_loadu_ps(Bp + k * ld_b + 8);
        #pragma GCC unroll 6
        for (int i = 0; i < 6; ++i) {
            const __m256 av = _mm256_broadcast_ss(Ap + i * ld_a + k);
            acc[i][0] = _mm256_add_ps(acc[i][0], _mm256_mul_ps(av, bv0));
            acc[i][1] = _mm256_add_ps(acc[i][1], _mm256_mul_ps(av, bv1));
        }
    }
    float* out = tmp;
    for (int i = 0; i < 6; ++i) {
        _mm256_storeu_ps(out + i * 16, acc[i][0]);
        _mm256_storeu_ps(out + i * 16 + 8, acc[i][1]);
    }
    (void)mr;
    (void)nr;
}

}  // namespace

void gemm_naive(float* C, const float* A, const float* B,
                int M, int N, int K, float beta) {
    for (int i = 0; i < M; ++i) {
        int j = 0;
        for (; j + 8 <= N; j += 8) {
            __m256 acc = beta != 0.0f
                ? _mm256_loadu_ps(C + static_cast<size_t>(i) * N + j)
                : _mm256_setzero_ps();
            for (int k = 0; k < K; ++k) {
                const __m256 av = _mm256_set1_ps(A[static_cast<size_t>(i) * K + k]);
                const __m256 bv = _mm256_loadu_ps(B + static_cast<size_t>(k) * N + j);
                acc = _mm256_add_ps(acc, _mm256_mul_ps(av, bv));
            }
            _mm256_storeu_ps(C + static_cast<size_t>(i) * N + j, acc);
        }
        for (; j < N; ++j) {
            float s = beta != 0.0f ? C[static_cast<size_t>(i) * N + j] : 0.0f;
            for (int k = 0; k < K; ++k) {
                s += A[static_cast<size_t>(i) * K + k] * B[static_cast<size_t>(k) * N + j];
            }
            C[static_cast<size_t>(i) * N + j] = s;
        }
    }
}

void gemm_set_thread_pool(ThreadPool* pool) { g_pool = pool; }

void gemm(float* C, const float* A, const float* B,
          int M, int N, int K, float beta) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    // Small shapes use the naive AVX path; tiled packing pays off for the
    // main SxDxD and SxFxD GEMMs. Allow N/K>=32 so hd=32 projections/gate
    // GEMMs (1024x32x128, 1024x128x32) use the tiled kernel.
    if (M < 32 || N < 32 || K < 32) {
        gemm_naive(C, A, B, M, N, K, beta);
        return;
    }

    const int NCp = ((N + NR - 1) / NR) * NR;
    float* Bp = static_cast<float*>(aligned(static_cast<size_t>(KC) * NCp * sizeof(float)));
    if (!Bp) {
        std::free(Bp);
        gemm_naive(C, A, B, M, N, K, beta);
        return;
    }

    for (int jc = 0; jc < N; jc += NC) {
        const int jb = std::min(NC, N - jc);
        const int nrp = ((jb + NR - 1) / NR) * NR;
        for (int pc = 0; pc < K; pc += KC) {
            const int kb = std::min(KC, K - pc);
            // Accumulate across pc blocks: only the first block folds in the
            // caller's beta; later blocks add to the partial C tile.
            const float block_beta = (pc == 0) ? beta : 1.0f;
            // Pack B block into k-major micropanels with zero padding. Each
            // source row is contiguous, so the inner copy is a memcpy.
            std::memset(Bp, 0, static_cast<size_t>(kb) * nrp * sizeof(float));
            for (int k = 0; k < kb; ++k) {
                std::memcpy(Bp + static_cast<size_t>(k) * nrp,
                            B + static_cast<size_t>(pc + k) * N + jc,
                            static_cast<size_t>(jb) * sizeof(float));
            }
            // Shrink the row block when the pool is available so that small-M
            // GEMMs (e.g. 128-row weight gradients) still split across threads.
            int bs = MC;
            if (g_pool) {
                const int want = g_pool->size();
                while ((M + bs - 1) / bs < want && bs > 2 * MR) bs = (bs + 1) / 2;
            }
            const int blocks = (M + bs - 1) / bs;
            auto do_ic = [&](int b_begin, int b_end) {
                thread_local float tmp[MR * NR];
                // 64-byte aligned so each KC-stride A row starts on a cache line.
                alignas(64) thread_local float Ap[MC * KC];
                for (int b = b_begin; b < b_end; ++b) {
                    const int ic = b * bs;
                    const int ib = std::min(bs, M - ic);
                    // Pack A block: contiguous rows of length kb (k-major within row).
                    for (int i = 0; i < ib; ++i) {
                        std::memcpy(Ap + static_cast<size_t>(i) * KC,
                                    A + static_cast<size_t>(ic + i) * K + pc,
                                    static_cast<size_t>(kb) * sizeof(float));
                    }
                    for (int jr = 0; jr < jb; jr += NR) {
                        const int nr = std::min(NR, jb - jr);
                        for (int ir = 0; ir < ib; ir += MR) {
                            const int mr = std::min(MR, ib - ir);
                            micro_6x16(Ap + static_cast<size_t>(ir) * KC, KC,
                                       Bp + jr, nrp, mr, nr, kb, tmp);
                            for (int i = 0; i < mr; ++i) {
                                float* crow = C + static_cast<size_t>(ic + ir + i) * N + jc + jr;
                                const float* trow = tmp + static_cast<size_t>(i) * 16;
                                for (int j = 0; j < nr; ++j) {
                                    crow[j] = trow[j] + (block_beta != 0.0f ? block_beta * crow[j] : 0.0f);
                                }
                            }
                        }
                    }
                }
            };
            if (g_pool && blocks > 1) g_pool->parallel_for(blocks, do_ic);
            else do_ic(0, blocks);
        }
    }
    std::free(Bp);
}

}  // namespace picohop
