// GLA gradient-check environment (Phase 11c, Part 1).
//
// The recurrence
//     S_t = diag(alpha_t) S_{t-1} + (beta_t * k_t) v_t^T,  S in R^{hd x hd}
//     y_t[h] = S_t^T q_t[h]
// propagates dS backwards as diag(alpha_t) dS_t, which amplifies float32
// rounding by roughly alpha^{-T}. At T=16, alpha=0.9 that turns 1e-7 forward
// noise into ~1e-1 in the backward, so a float32 central difference cannot
// validate the formulas. This file therefore contains an *independent*
// double-precision forward and backward (plain scalar loops, no SIMD, no
// shared code with cpp/src/kernels.cpp) and checks it against central
// differences. Only after that passes do we compare the production float32
// kernel against the double oracle (a precision check, not a gradient check).
#include "kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace {

using vec = std::vector<double>;

struct Cfg {
    int T;
    int Hq = 4;
    int hd = 8;  // small on purpose: exhaustive central differences stay cheap
    double alpha0;
    double tol;
    const char* label;
    int stride = 1;  // sample every k-th element for the production-size check
};

// Deterministic, well-scaled inputs.
void fill_inputs(const Cfg& c, vec& q, vec& k, vec& v, vec& a, vec& b) {
    q.assign(static_cast<size_t>(c.T) * c.Hq * c.hd, 0.0);
    k.assign(static_cast<size_t>(c.T) * c.hd, 0.0);
    v.assign(static_cast<size_t>(c.T) * c.hd, 0.0);
    a.assign(static_cast<size_t>(c.T) * c.hd, 0.0);
    b.assign(static_cast<size_t>(c.T) * c.hd, 0.0);
    for (size_t i = 0; i < q.size(); ++i) q[i] = std::sin(0.3 * static_cast<double>(i));
    for (size_t i = 0; i < k.size(); ++i) {
        k[i] = std::cos(0.2 * static_cast<double>(i));
        v[i] = std::sin(0.11 * static_cast<double>(i) + 1.0);
        a[i] = c.alpha0 + 0.05 * std::sin(0.07 * static_cast<double>(i));
        b[i] = 0.5 + 0.3 * std::cos(0.05 * static_cast<double>(i));
    }
}

// Independent double-precision reference.
struct DoubleGLA {
    int T, Hq, hd;
    vec Sprev;  // [T, hd, hd] S_{t-1}
    vec y;      // [T, Hq, hd]

    void forward(const vec& q, const vec& k, const vec& v, const vec& a,
                 const vec& b) {
        const int hd2 = hd * hd;
        vec S(static_cast<size_t>(hd2), 0.0);
        Sprev.assign(static_cast<size_t>(T) * hd2, 0.0);
        y.assign(static_cast<size_t>(T) * Hq * hd, 0.0);
        for (int t = 0; t < T; ++t) {
            for (int i = 0; i < hd2; ++i) Sprev[static_cast<size_t>(t) * hd2 + i] = S[i];
            for (int i = 0; i < hd; ++i) {
                for (int j = 0; j < hd; ++j) S[i * hd + j] *= a[t * hd + i];
            }
            for (int i = 0; i < hd; ++i) {
                const double kb = b[t * hd + i] * k[t * hd + i];
                for (int j = 0; j < hd; ++j) S[i * hd + j] += kb * v[t * hd + j];
            }
            for (int h = 0; h < Hq; ++h) {
                for (int j = 0; j < hd; ++j) {
                    double s = 0.0;
                    for (int i = 0; i < hd; ++i) {
                        s += S[i * hd + j] * q[(t * Hq + h) * hd + i];
                    }
                    y[(t * Hq + h) * hd + j] = s;
                }
            }
        }
    }

    void backward(const vec& q, const vec& k, const vec& v, const vec& a,
                  const vec& b, const vec& dy, vec& dq, vec& dk, vec& dv,
                  vec& da, vec& db) const {
        const int hd2 = hd * hd;
        dq.assign(q.size(), 0.0);
        dk.assign(k.size(), 0.0);
        dv.assign(v.size(), 0.0);
        da.assign(a.size(), 0.0);
        db.assign(b.size(), 0.0);
        vec dS(static_cast<size_t>(hd2), 0.0);
        vec St(static_cast<size_t>(hd2));
        for (int t = T - 1; t >= 0; --t) {
            for (int i = 0; i < hd; ++i) {
                for (int j = 0; j < hd; ++j) {
                    St[i * hd + j] = a[t * hd + i] * Sprev[static_cast<size_t>(t) * hd2 + i * hd + j] +
                                     (b[t * hd + i] * k[t * hd + i]) * v[t * hd + j];
                }
            }
            // Readout: y = S^T q, dS += q dy^T, dq = S dy.
            for (int h = 0; h < Hq; ++h) {
                for (int i = 0; i < hd; ++i) {
                    double s = 0.0;
                    for (int j = 0; j < hd; ++j) {
                        s += St[i * hd + j] * dy[(t * Hq + h) * hd + j];
                    }
                    dq[(t * Hq + h) * hd + i] += s;
                }
                for (int i = 0; i < hd; ++i) {
                    for (int j = 0; j < hd; ++j) {
                        dS[i * hd + j] += q[(t * Hq + h) * hd + i] * dy[(t * Hq + h) * hd + j];
                    }
                }
            }
            // Rank-1 update gradients.
            for (int j = 0; j < hd; ++j) {
                double s = 0.0;
                for (int i = 0; i < hd; ++i) {
                    s += dS[i * hd + j] * b[t * hd + i] * k[t * hd + i];
                }
                dv[t * hd + j] += s;
            }
            for (int i = 0; i < hd; ++i) {
                double dkb = 0.0;
                for (int j = 0; j < hd; ++j) dkb += dS[i * hd + j] * v[t * hd + j];
                dk[t * hd + i] += b[t * hd + i] * dkb;
                db[t * hd + i] += k[t * hd + i] * dkb;
            }
            // dalpha = rowsum(dS * S_{t-1}), then dS <- diag(alpha) dS.
            for (int i = 0; i < hd; ++i) {
                double s = 0.0;
                for (int j = 0; j < hd; ++j) {
                    s += dS[i * hd + j] * Sprev[static_cast<size_t>(t) * hd2 + i * hd + j];
                }
                da[t * hd + i] += s;
                for (int j = 0; j < hd; ++j) dS[i * hd + j] *= a[t * hd + i];
            }
        }
    }
};

double loss_of(const vec& y) {
    double s = 0.0;
    for (double x : y) s += 0.5 * x * x;
    return s;
}


struct CheckResult {
    double max_abs = 0.0;
    double max_rel = 0.0;  // over |numeric| > rel_floor
    int bad = 0;
    int n = 0;
};

// Central differences over every element of one input vector.
CheckResult fd_check(const vec& analytic, const Cfg& c, const vec& q,
                     const vec& k, const vec& v, const vec& a, const vec& b,
                     int which, double eps, double abs_tol, double rel_floor) {
    CheckResult res;
    vec qq = q, kk = k, vv = v, aa = a, bb = b;
    vec& target = which == 0 ? qq : which == 1 ? kk : which == 2 ? vv : which == 3 ? aa : bb;
    DoubleGLA work;
    work.T = c.T;
    work.Hq = c.Hq;
    work.hd = c.hd;
    for (size_t i = 0; i < target.size(); i += static_cast<size_t>(c.stride)) {
        const double orig = target[i];
        target[i] = orig + eps;
        work.forward(qq, kk, vv, aa, bb);
        const double lp = loss_of(work.y);
        target[i] = orig - eps;
        work.forward(qq, kk, vv, aa, bb);
        const double lm = loss_of(work.y);
        target[i] = orig;
        const double numeric = (lp - lm) / (2.0 * eps);
        const double err = std::fabs(analytic[i] - numeric);
        res.max_abs = std::max(res.max_abs, err);
        if (std::fabs(numeric) > rel_floor) {
            res.max_rel = std::max(res.max_rel, err / (std::fabs(numeric) + 1e-12));
        }
        if (err > abs_tol + 1e-6 * std::fabs(numeric)) ++res.bad;
        ++res.n;
    }
    return res;
}

bool check_double(const Cfg& c) {
    vec q, k, v, a, b;
    fill_inputs(c, q, k, v, a, b);
    DoubleGLA ref;
    ref.T = c.T;
    ref.Hq = c.Hq;
    ref.hd = c.hd;
    ref.forward(q, k, v, a, b);
    // L = 0.5*sum(y^2)  =>  dL/dy = y.
    vec dq, dk, dv, da, db;
    ref.backward(q, k, v, a, b, ref.y, dq, dk, dv, da, db);

    const double eps = 1e-6;
    // Gradient entries whose true value is below rel_floor are compared in
    // absolute terms only: a pure relative metric on a near-zero derivative
    // reports noise (this was the old probe's 8e11 artifact).
    const double rel_floor = 1e-8;
    CheckResult tot;
    for (int w = 0; w < 5; ++w) {
        const vec& an = w == 0 ? dq : w == 1 ? dk : w == 2 ? dv : w == 3 ? da : db;
        CheckResult res = fd_check(an, c, q, k, v, a, b, w, eps, 1e-6, rel_floor);
        tot.max_abs = std::max(tot.max_abs, res.max_abs);
        tot.max_rel = std::max(tot.max_rel, res.max_rel);
        tot.bad += res.bad;
        tot.n += res.n;
    }
    const bool ok = tot.bad == 0 && tot.max_rel < c.tol;
    std::printf("[%s] double ref %s: max_rel %.3e max_abs %.3e (%d/%d over tol)\n",
                ok ? "PASS" : "FAIL", c.label, tot.max_rel, tot.max_abs, tot.bad, tot.n);
    return ok;
}

// ---------------------------------------------------------------------------
// Production float32 kernel checks
// ---------------------------------------------------------------------------
struct KernelIO {
    std::vector<float> q, k, v, a, b, y, sp, dq, dk, dv, da, db;
};

void kernel_forward(const Cfg& c, KernelIO& io) {
    io.y.assign(static_cast<size_t>(c.T) * c.Hq * c.hd, 0.0f);
    io.sp.assign(static_cast<size_t>(c.T) * c.hd * c.hd, 0.0f);
    picohop::gla_forward(io.q.data(), io.k.data(), io.v.data(), io.a.data(),
                         io.b.data(), c.T, c.Hq, c.hd, io.y.data(), io.sp.data());
}

double loss32(const std::vector<float>& y) {
    double s = 0.0;
    for (float x : y) s += 0.5 * static_cast<double>(x) * static_cast<double>(x);
    return s;
}

bool check_t1_float32() {
    const int T = 1, Hq = 4, hd = 8;
    KernelIO io;
    io.q.resize(T * Hq * hd);
    io.k.resize(T * hd);
    io.v.resize(T * hd);
    io.a.resize(T * hd);
    io.b.resize(T * hd);
    for (size_t i = 0; i < io.q.size(); ++i) io.q[i] = std::sin(0.3f * static_cast<float>(i));
    for (size_t i = 0; i < io.k.size(); ++i) {
        io.k[i] = std::cos(0.2f * static_cast<float>(i));
        io.v[i] = std::sin(0.11f * static_cast<float>(i) + 1.0f);
        io.a[i] = 0.5f;
        io.b[i] = 0.5f + 0.3f * std::cos(0.05f * static_cast<float>(i));
    }
    kernel_forward(Cfg{T, Hq, hd, 0.5, 1e-4, "T=1"}, io);
    io.dq.assign(io.q.size(), 0.0f);
    io.dk.assign(io.k.size(), 0.0f);
    io.dv.assign(io.v.size(), 0.0f);
    io.da.assign(io.a.size(), 0.0f);
    io.db.assign(io.b.size(), 0.0f);
    // dL/dy = y for L = 0.5 sum y^2.
    picohop::gla_backward(io.q.data(), io.k.data(), io.v.data(), io.a.data(),
                          io.b.data(), io.y.data(), io.sp.data(), T, Hq, hd,
                          io.dq.data(), io.dk.data(), io.dv.data(), io.da.data(),
                          io.db.data());
    const float eps = 1e-2f;
    double max_rel = 0.0, max_abs = 0.0;
    auto probe = [&](std::vector<float>& p, const std::vector<float>& g) {
        for (size_t i = 0; i < p.size(); ++i) {
            const float orig = p[i];
            p[i] = orig + eps;
            kernel_forward(Cfg{T, Hq, hd, 0.5, 1e-4, "T=1"}, io);
            const double lp = loss32(io.y);
            p[i] = orig - eps;
            kernel_forward(Cfg{T, Hq, hd, 0.5, 1e-4, "T=1"}, io);
            const double lm = loss32(io.y);
            p[i] = orig;
            const double numeric = (lp - lm) / (2.0 * eps);
            const double err = std::fabs(static_cast<double>(g[i]) - numeric);
            max_abs = std::max(max_abs, err);
            if (std::fabs(numeric) > 1e-6) {
                max_rel = std::max(max_rel, err / (std::fabs(numeric) + 1e-12));
            }
        }
    };
    probe(io.q, io.dq);
    probe(io.k, io.dk);
    probe(io.v, io.dv);
    probe(io.a, io.da);
    probe(io.b, io.db);
    const bool ok = max_rel < 1e-4 && max_abs < 1e-3;
    std::printf("[%s] float32 kernel T=1: max_rel %.3e max_abs %.3e\n",
                ok ? "PASS" : "FAIL", max_rel, max_abs);
    return ok;
}

bool check_kernel_vs_double(const Cfg& c) {
    vec q, k, v, a, b;
    fill_inputs(c, q, k, v, a, b);
    DoubleGLA ref;
    ref.T = c.T;
    ref.Hq = c.Hq;
    ref.hd = c.hd;
    ref.forward(q, k, v, a, b);
    vec dq, dk, dv, da, db;
    ref.backward(q, k, v, a, b, ref.y, dq, dk, dv, da, db);

    KernelIO io;
    io.q.assign(q.begin(), q.end());
    io.k.assign(k.begin(), k.end());
    io.v.assign(v.begin(), v.end());
    io.a.assign(a.begin(), a.end());
    io.b.assign(b.begin(), b.end());
    kernel_forward(c, io);
    io.dq.assign(io.q.size(), 0.0f);
    io.dk.assign(io.k.size(), 0.0f);
    io.dv.assign(io.v.size(), 0.0f);
    io.da.assign(io.a.size(), 0.0f);
    io.db.assign(io.b.size(), 0.0f);
    picohop::gla_backward(io.q.data(), io.k.data(), io.v.data(), io.a.data(),
                          io.b.data(), io.y.data(), io.sp.data(), c.T, c.Hq, c.hd,
                          io.dq.data(), io.dk.data(), io.dv.data(), io.da.data(),
                          io.db.data());

    double fwd_abs = 0.0;
    for (size_t i = 0; i < io.y.size(); ++i) {
        fwd_abs = std::max(fwd_abs, std::fabs(static_cast<double>(io.y[i]) - ref.y[i]));
    }
    double max_rel = 0.0, max_abs = 0.0;
    auto cmp = [&](const std::vector<float>& got, const vec& want) {
        for (size_t i = 0; i < got.size(); ++i) {
            const double err = std::fabs(static_cast<double>(got[i]) - want[i]);
            max_abs = std::max(max_abs, err);
            if (std::fabs(want[i]) > 1e-5) {
                max_rel = std::max(max_rel, err / (std::fabs(want[i]) + 1e-12));
            }
        }
    };
    cmp(io.dq, dq);
    cmp(io.dk, dk);
    cmp(io.dv, dv);
    cmp(io.da, da);
    cmp(io.db, db);
    const bool ok = max_rel < 1e-2 && fwd_abs < 1e-4;
    std::printf("[%s] float32 kernel vs double %s: fwd_abs %.3e grad_rel %.3e grad_abs %.3e\n",
                ok ? "PASS" : "FAIL", c.label, fwd_abs, max_rel, max_abs);
    return ok;
}

}  // namespace

int main() {
    bool ok = true;
    const Cfg short_cfg{4, 4, 8, 0.5, 1e-6, "T=4 alpha=0.5"};
    const Cfg long_cfg{16, 4, 8, 0.9, 1e-5, "T=16 alpha=0.9"};
    ok = check_double(short_cfg) && ok;
    ok = check_double(long_cfg) && ok;
    ok = check_t1_float32() && ok;
    ok = check_kernel_vs_double(long_cfg) && ok;
    // Production dimensions: 4 query heads, head_dim 32, 32 tokens.
    const Cfg prod_cfg{32, 4, 32, 0.5, 1e-5, "T=32 hd=32 alpha=0.5", 97};
    ok = check_kernel_vs_double(prod_cfg) && ok;
    std::printf("%s\n", ok ? "ALL GLA REFERENCE CHECKS PASSED" : "GLA REFERENCE CHECKS FAILED");
    return ok ? 0 : 1;
}
