#include "kernels.hpp"

#include <immintrin.h>

#include <cmath>
#include <cstring>

namespace picohop {

void rmsnorm_add(const float* x, const float* residual, const float* gamma,
                 float* y, float* inv, int n, float eps) {
    // One pass for the sum of squares (log-sum-exp style fused reductions are
    // standard practice; see https://unseel.com/cs/softmax-cross-entropy).
    __m256 sum = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 a = _mm256_loadu_ps(x + i);
        const __m256 b = _mm256_loadu_ps(residual + i);
        const __m256 s = _mm256_add_ps(a, b);
        sum = _mm256_add_ps(sum, _mm256_mul_ps(s, s));
        _mm256_storeu_ps(y + i, s);  // keep x+residual in y for the second pass
    }
    float ss = 0.0f;
    float lanes[8];
    _mm256_storeu_ps(lanes, sum);
    for (int k = 0; k < 8; ++k) ss += lanes[k];
    for (; i < n; ++i) {
        const float s = x[i] + residual[i];
        y[i] = s;
        ss += s * s;
    }
    const float invv = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
    if (inv) *inv = invv;
    for (int j = 0; j < n; ++j) y[j] *= invv * gamma[j];
}

// AVX1 has no vector exp. Range-reduce to r in [-ln2/2, ln2/2] and use a
// degree-7 Taylor polynomial (relative error ~4e-9 on that interval), then
// rebuild 2^k from the exponent bits. This avoids eight scalar libm calls.
inline __m256 exp256(__m256 x) {
    const __m256 inv_ln2 = _mm256_set1_ps(1.4426950408889634f);
    const __m256 ln2 = _mm256_set1_ps(0.6931471805599453f);
    const __m256i k = _mm256_cvtps_epi32(_mm256_mul_ps(x, inv_ln2));
    const __m256 kf = _mm256_cvtepi32_ps(k);
    const __m256 r = _mm256_sub_ps(x, _mm256_mul_ps(kf, ln2));
    __m256 p = _mm256_set1_ps(1.0f / 5040.0f);
    p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(1.0f / 720.0f));
    p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(1.0f / 120.0f));
    p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(1.0f / 24.0f));
    p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(1.0f / 6.0f));
    p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(0.5f));
    p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(1.0f));
    p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(1.0f));
    // AVX1 has only 128-bit integer ALU ops: build 2^k in two SSE2 halves.
    const __m128i bias = _mm_set1_epi32(127);
    const __m128i elo = _mm_slli_epi32(
        _mm_add_epi32(_mm256_castsi256_si128(k), bias), 23);
    const __m128i ehi = _mm_slli_epi32(
        _mm_add_epi32(_mm256_extractf128_si256(k, 1), bias), 23);
    const __m256 pow2 = _mm256_castsi256_ps(_mm256_set_m128i(ehi, elo));
    return _mm256_mul_ps(p, pow2);
}

void swiglu_act(const float* gate, const float* up, float* out, int n) {
    // SiLU(z) = z/(1+exp(-z)); fuse with the multiply into a single pass.
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 g = _mm256_loadu_ps(gate + i);
        const __m256 u = _mm256_loadu_ps(up + i);
        const __m256 e = exp256(g);  // SiLU(z) = z*exp(z)/(1+exp(z))
        const __m256 den = _mm256_add_ps(_mm256_set1_ps(1.0f), e);
        const __m256 silu = _mm256_div_ps(_mm256_mul_ps(g, e), den);
        _mm256_storeu_ps(out + i, _mm256_mul_ps(silu, u));
    }
    for (; i < n; ++i) {
        const float g = gate[i];
        out[i] = (g / (1.0f + std::exp(-g))) * up[i];
    }
}

void swiglu_backward(const float* gate, const float* up, const float* dh,
                     float* dg, float* du, int n) {
    // sigma(z) = e/(1+e) with e = exp(z); SiLU'(z) = sigma*(1 + z*(1-sigma)).
    int i = 0;
    const __m256 one = _mm256_set1_ps(1.0f);
    for (; i + 8 <= n; i += 8) {
        const __m256 g = _mm256_loadu_ps(gate + i);
        const __m256 u = _mm256_loadu_ps(up + i);
        const __m256 d = _mm256_loadu_ps(dh + i);
        const __m256 e = exp256(g);
        const __m256 den = _mm256_add_ps(one, e);
        const __m256 sig = _mm256_div_ps(e, den);
        const __m256 one_minus = _mm256_sub_ps(one, sig);
        const __m256 silu_p = _mm256_mul_ps(sig,
            _mm256_add_ps(one, _mm256_mul_ps(g, one_minus)));
        _mm256_storeu_ps(dg + i, _mm256_mul_ps(_mm256_mul_ps(d, u), silu_p));
        _mm256_storeu_ps(du + i, _mm256_mul_ps(d, _mm256_mul_ps(g, sig)));
    }
    for (; i < n; ++i) {
        const float sig = 1.0f / (1.0f + std::exp(-gate[i]));
        dg[i] = dh[i] * up[i] * sig * (1.0f + gate[i] * (1.0f - sig));
        du[i] = dh[i] * gate[i] * sig;
    }
}

float softmax_ce(const float* logits, int n, int target) {
    // Stable fused log-softmax: log p_i = z_i - m - log sum_j exp(z_j - m).
    float mx = logits[0];
    for (int i = 1; i < n; ++i) mx = logits[i] > mx ? logits[i] : mx;
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) sum += std::exp(logits[i] - mx);
    return mx + std::log(sum) - logits[target];
}

void adamw_step(float* theta, float* m, float* v, const float* g, size_t n,
                float lr, float beta1, float beta2, float eps,
                float weight_decay, int step) {
    const float bc1 = 1.0f / (1.0f - std::pow(beta1, static_cast<float>(step)));
    const float bc2 = 1.0f / (1.0f - std::pow(beta2, static_cast<float>(step)));
    const float one_m_b1 = 1.0f - beta1;
    const float one_m_b2 = 1.0f - beta2;
    const float decay = 1.0f - lr * weight_decay;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 th = _mm256_loadu_ps(theta + i);
        __m256 mm = _mm256_loadu_ps(m + i);
        __m256 vv = _mm256_loadu_ps(v + i);
        const __m256 gg = _mm256_loadu_ps(g + i);
        mm = _mm256_add_ps(_mm256_mul_ps(_mm256_set1_ps(beta1), mm),
                           _mm256_mul_ps(_mm256_set1_ps(one_m_b1), gg));
        const __m256 g2 = _mm256_mul_ps(gg, gg);
        vv = _mm256_add_ps(_mm256_mul_ps(_mm256_set1_ps(beta2), vv),
                           _mm256_mul_ps(_mm256_set1_ps(one_m_b2), g2));
        const __m256 mhat = _mm256_mul_ps(mm, _mm256_set1_ps(bc1));
        const __m256 vhat = _mm256_mul_ps(vv, _mm256_set1_ps(bc2));
        const __m256 den = _mm256_add_ps(_mm256_sqrt_ps(vhat), _mm256_set1_ps(eps));
        const __m256 upd = _mm256_div_ps(mhat, den);
        th = _mm256_sub_ps(_mm256_mul_ps(th, _mm256_set1_ps(decay)),
                           _mm256_mul_ps(_mm256_set1_ps(lr), upd));
        _mm256_storeu_ps(theta + i, th);
        _mm256_storeu_ps(m + i, mm);
        _mm256_storeu_ps(v + i, vv);
    }
    for (; i < n; ++i) {
        m[i] = beta1 * m[i] + one_m_b1 * g[i];
        v[i] = beta2 * v[i] + one_m_b2 * g[i] * g[i];
        const float mh = m[i] * bc1;
        const float vh = v[i] * bc2;
        theta[i] = theta[i] * decay - lr * mh / (std::sqrt(vh) + eps);
    }
}

}  // namespace picohop
