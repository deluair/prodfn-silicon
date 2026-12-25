/*
 * Matched NEON-Intrinsics C baseline (<arm_neon.h>) for OP (1996), LP (2003) & ACF (2015)
 * Production Function Estimation + Firm-Clustered SplitMix64 Bootstrap.
 *
 * Compiled with: clang -O3 -mcpu=native -Wall -Wextra -Werror baselines/c/prodfn_c_simd.c -lm -o build/prodfn_c_simd
 * Identical binary ABI, identical algorithm, single contiguous 64B-aligned mmap workspace arena
 * (eliminating macOS libmalloc 16 KiB page-boundary L1D cache-set-0 aliasing), explicit 128-bit
 * float64x2_t NEON intrinsics with restrict pointers across Stage 1 (per-firm Gram AXPY, dot,
 * vmul, phi) and fused 3-pass Stage 2 (4-wide NEON preserving exact 2-wide FP64 reduction order,
 * 10-accumulator Hankel cubic moments, inline 4x4 GEPP, Horner + moment accumulation), and
 * identical CNTVCT_EL0 compute-only timer boundaries as dist/prodfn_arm64.
 */

#include <arm_neon.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define MAGIC_IN  0x31304E46444F5250ULL
#define MAGIC_OUT 0x313054554F445250ULL
#define FLAG_EVAL_ONLY 1ULL

static inline uint64_t read_cntvct(void) {
    uint64_t v;
    __asm__ volatile("isb\n\tmrs %0, CNTVCT_EL0" : "=r"(v));
    return v;
}

static inline uint64_t read_cntfrq(void) {
    uint64_t v;
    __asm__ volatile("mrs %0, CNTFRQ_EL0" : "=r"(v));
    return v;
}

static inline uint64_t splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline double dot_f64_neon(const double *a, const double *b, uint64_t n) {
    float64x2_t acc0 = vdupq_n_f64(0.0);
    float64x2_t acc1 = vdupq_n_f64(0.0);
    float64x2_t acc2 = vdupq_n_f64(0.0);
    float64x2_t acc3 = vdupq_n_f64(0.0);
    uint64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        acc0 = vfmaq_f64(acc0, vld1q_f64(a + i),     vld1q_f64(b + i));
        acc1 = vfmaq_f64(acc1, vld1q_f64(a + i + 2), vld1q_f64(b + i + 2));
        acc2 = vfmaq_f64(acc2, vld1q_f64(a + i + 4), vld1q_f64(b + i + 4));
        acc3 = vfmaq_f64(acc3, vld1q_f64(a + i + 6), vld1q_f64(b + i + 6));
    }
    for (; i + 2 <= n; i += 2) {
        acc0 = vfmaq_f64(acc0, vld1q_f64(a + i), vld1q_f64(b + i));
    }
    float64x2_t s = vaddq_f64(vaddq_f64(acc0, acc1), vaddq_f64(acc2, acc3));
    double out = vaddvq_f64(s);
    if (i < n) out += a[i] * b[i];
    return out;
}

static inline void axpy_f64_neon(double * restrict dst, const double * restrict src, uint64_t n, double alpha) {
    float64x2_t va = vdupq_n_f64(alpha);
    const uint64_t n8 = n & ~(uint64_t)7;
    const uint64_t n2 = n & ~(uint64_t)1;
    uint64_t i = 0;
    for (; i < n8; i += 8) {
        vst1q_f64(dst + i,     vfmaq_f64(vld1q_f64(dst + i),     vld1q_f64(src + i),     va));
        vst1q_f64(dst + i + 2, vfmaq_f64(vld1q_f64(dst + i + 2), vld1q_f64(src + i + 2), va));
        vst1q_f64(dst + i + 4, vfmaq_f64(vld1q_f64(dst + i + 4), vld1q_f64(src + i + 4), va));
        vst1q_f64(dst + i + 6, vfmaq_f64(vld1q_f64(dst + i + 6), vld1q_f64(src + i + 6), va));
    }
    for (; i < n2; i += 2) {
        vst1q_f64(dst + i, vfmaq_f64(vld1q_f64(dst + i), vld1q_f64(src + i), va));
    }
    if (i < n) dst[i] += alpha * src[i];
}

static inline void vmul_f64_neon(double * restrict dst, const double * restrict a, const double * restrict b, uint64_t n) {
    const uint64_t n4 = n & ~(uint64_t)3;
    const uint64_t n2 = n & ~(uint64_t)1;
    uint64_t i = 0;
    for (; i < n4; i += 4) {
        vst1q_f64(dst + i,     vmulq_f64(vld1q_f64(a + i),     vld1q_f64(b + i)));
        vst1q_f64(dst + i + 2, vmulq_f64(vld1q_f64(a + i + 2), vld1q_f64(b + i + 2)));
    }
    for (; i < n2; i += 2) {
        vst1q_f64(dst + i, vmulq_f64(vld1q_f64(a + i), vld1q_f64(b + i)));
    }
    if (i < n) dst[i] = a[i] * b[i];
}

static int solve_gepp(double *A, double *b, uint64_t n) {
    double max_a = 0.0;
    for (uint64_t idx = 0; idx < n * n; ++idx) {
        double v = A[idx];
        if (!isfinite(v)) return 1;
        double av = fabs(v);
        if (av > max_a) max_a = av;
    }
    for (uint64_t idx = 0; idx < n; ++idx) {
        if (!isfinite(b[idx])) return 1;
    }
    if (!(max_a > 0.0)) return 1;
    double piv_thresh = max_a * 1e-14;

    for (uint64_t k = 0; k < n; ++k) {
        uint64_t best = k;
        double a_kk = A[k * n + k];
        if (!isfinite(a_kk)) return 1;
        double best_abs = fabs(a_kk);
        for (uint64_t r = k + 1; r < n; ++r) {
            double a_rk = A[r * n + k];
            if (!isfinite(a_rk)) return 1;
            double v = fabs(a_rk);
            if (v > best_abs) {
                best_abs = v;
                best = r;
            }
        }
        if (!(best_abs > piv_thresh)) return 1;
        if (best != k) {
            for (uint64_t j = k; j < n; ++j) {
                double t = A[k * n + j];
                A[k * n + j] = A[best * n + j];
                A[best * n + j] = t;
            }
            double tb = b[k];
            b[k] = b[best];
            b[best] = tb;
        }
        double piv = A[k * n + k];
        double bk = b[k];
        for (uint64_t i = k + 1; i < n; ++i) {
            double factor = A[i * n + k] / piv;
            if (!isfinite(factor)) return 1;
            b[i] -= factor * bk;
            float64x2_t vf = vdupq_n_f64(factor);
            double *row_i = &A[i * n];
            const double *row_k = &A[k * n];
            uint64_t j = k + 1;
            for (; j + 2 <= n; j += 2) {
                vst1q_f64(row_i + j, vfmsq_f64(vld1q_f64(row_i + j), vld1q_f64(row_k + j), vf));
            }
            if (j < n) row_i[j] -= factor * row_k[j];
        }
    }
    for (uint64_t ii = n; ii > 0; --ii) {
        uint64_t i = ii - 1;
        double s = b[i];
        const double *row_i = &A[i * n];
        for (uint64_t j = i + 1; j < n; ++j) {
            s -= row_i[j] * b[j];
        }
        double val = s / row_i[i];
        if (!isfinite(val)) return 1;
        b[i] = val;
    }
    return 0;
}

static inline __attribute__((always_inline)) int solve_gepp4(double * restrict A, double * restrict b) {
    double max_a = 0.0;
    for (int idx = 0; idx < 16; ++idx) {
        double v = A[idx];
        if (!isfinite(v)) return 1;
        double av = fabs(v);
        if (av > max_a) max_a = av;
    }
    for (int idx = 0; idx < 4; ++idx) {
        if (!isfinite(b[idx])) return 1;
    }
    if (!(max_a > 0.0)) return 1;
    double piv_thresh = max_a * 1e-14;

    for (int k = 0; k < 4; ++k) {
        int best = k;
        double a_kk = A[k * 4 + k];
        if (!isfinite(a_kk)) return 1;
        double best_abs = fabs(a_kk);
        for (int r = k + 1; r < 4; ++r) {
            double a_rk = A[r * 4 + k];
            if (!isfinite(a_rk)) return 1;
            double v = fabs(a_rk);
            if (v > best_abs) {
                best_abs = v;
                best = r;
            }
        }
        if (!(best_abs > piv_thresh)) return 1;
        if (best != k) {
            for (int j = k; j < 4; ++j) {
                double t = A[k * 4 + j];
                A[k * 4 + j] = A[best * 4 + j];
                A[best * 4 + j] = t;
            }
            double tb = b[k];
            b[k] = b[best];
            b[best] = tb;
        }
        double piv = A[k * 4 + k];
        double bk = b[k];
        for (int i = k + 1; i < 4; ++i) {
            double factor = A[i * 4 + k] / piv;
            if (!isfinite(factor)) return 1;
            b[i] -= factor * bk;
            for (int j = k + 1; j < 4; ++j) {
                A[i * 4 + j] -= factor * A[k * 4 + j];
            }
        }
    }
    for (int i = 3; i >= 0; --i) {
        double s = b[i];
        for (int j = i + 1; j < 4; ++j) {
            s -= A[i * 4 + j] * b[j];
        }
        double val = s / A[i * 4 + i];
        if (!isfinite(val)) return 1;
        b[i] = val;
    }
    return 0;
}

typedef struct {
    uint64_t method, N, G, N_lag, K1, n_free, n_state, D, B, max_iter, flags;
    double step, xtol, ftol;
    const double *theta0, *Y, *X1, *X_prod, *Z;
    const uint64_t *obs_firm, *lag_cur, *lag_prev;

    double *X_cur, *X_prev, *Y_cur;
    uint64_t *lag_firm;
    double *act_X_cur, *act_X_prev, *act_Y_cur, *act_Z, *act_w_lag;
    uint64_t *act_lag_cur, *act_lag_prev;

    const double *cur_X_cur, *cur_X_prev, *cur_Y_cur, *cur_Z, *cur_w_lag;
    const uint64_t *cur_lag_cur, *cur_lag_prev;
    uint64_t cur_n_lag, cur_dim, cur_n_iter;
    double w_tot, cur_q_obj;
    double markov_c[4];

    double *firm_mult, *w_obs, *w_lag, *tmp_N;
    double *XtWX, *XtWY, *gamma, *phi;
    double *phi_cur, *phi_prev, *y_clean_cur, *omega, *omega_lag;
    double W_acf[36];
    double beta_tmp[6];

    int use_firm_gram;
    uint64_t gram_stride;
    double *firm_gram, *tri_buf;
} Ctx;

static int eval_stage2_acf3_fast(
    uint64_t n,
    double w_tot,
    double b0,
    double b1,
    double b2,
    double * restrict om,
    double * restrict oml,
    const double * restrict pc,
    const double * restrict pp,
    const double * restrict x0c,
    const double * restrict x1c,
    const double * restrict x2c,
    const double * restrict x0p,
    const double * restrict x1p,
    const double * restrict x2p,
    const double * restrict w,
    const double * restrict z0,
    const double * restrict z1,
    const double * restrict z2,
    const double * restrict W_acf,
    double * restrict markov_c_out,
    double * restrict q_out
) {
    /* Pass 1: Fused 4-wide NEON omega, omega_lag, and sum(w * omega_lag)
     * (preserves exact 2-wide vsum reduction order for Class-A bit-parity). */
    float64x2_t vb0 = vdupq_n_f64(b0);
    float64x2_t vb1 = vdupq_n_f64(b1);
    float64x2_t vb2 = vdupq_n_f64(b2);
    float64x2_t vsum = vdupq_n_f64(0.0);
    const uint64_t n4 = n & ~(uint64_t)3;
    const uint64_t n2 = n & ~(uint64_t)1;
    uint64_t r = 0;
    for (; r < n4; r += 4) {
        float64x2_t vo0 = vld1q_f64(pc + r);
        float64x2_t vo1 = vld1q_f64(pc + r + 2);
        vo0 = vfmsq_f64(vo0, vld1q_f64(x0c + r),     vb0);
        vo1 = vfmsq_f64(vo1, vld1q_f64(x0c + r + 2), vb0);
        vo0 = vfmsq_f64(vo0, vld1q_f64(x1c + r),     vb1);
        vo1 = vfmsq_f64(vo1, vld1q_f64(x1c + r + 2), vb1);
        vo0 = vfmsq_f64(vo0, vld1q_f64(x2c + r),     vb2);
        vo1 = vfmsq_f64(vo1, vld1q_f64(x2c + r + 2), vb2);
        vst1q_f64(om + r,     vo0);
        vst1q_f64(om + r + 2, vo1);

        float64x2_t vl0 = vld1q_f64(pp + r);
        float64x2_t vl1 = vld1q_f64(pp + r + 2);
        vl0 = vfmsq_f64(vl0, vld1q_f64(x0p + r),     vb0);
        vl1 = vfmsq_f64(vl1, vld1q_f64(x0p + r + 2), vb0);
        vl0 = vfmsq_f64(vl0, vld1q_f64(x1p + r),     vb1);
        vl1 = vfmsq_f64(vl1, vld1q_f64(x1p + r + 2), vb1);
        vl0 = vfmsq_f64(vl0, vld1q_f64(x2p + r),     vb2);
        vl1 = vfmsq_f64(vl1, vld1q_f64(x2p + r + 2), vb2);
        vst1q_f64(oml + r,     vl0);
        vst1q_f64(oml + r + 2, vl1);

        vsum = vfmaq_f64(vsum, vld1q_f64(w + r),     vl0);
        vsum = vfmaq_f64(vsum, vld1q_f64(w + r + 2), vl1);
    }
    for (; r < n2; r += 2) {
        float64x2_t vo = vld1q_f64(pc + r);
        vo = vfmsq_f64(vo, vld1q_f64(x0c + r), vb0);
        vo = vfmsq_f64(vo, vld1q_f64(x1c + r), vb1);
        vo = vfmsq_f64(vo, vld1q_f64(x2c + r), vb2);
        vst1q_f64(om + r, vo);
        float64x2_t vl = vld1q_f64(pp + r);
        vl = vfmsq_f64(vl, vld1q_f64(x0p + r), vb0);
        vl = vfmsq_f64(vl, vld1q_f64(x1p + r), vb1);
        vl = vfmsq_f64(vl, vld1q_f64(x2p + r), vb2);
        vst1q_f64(oml + r, vl);
        vsum = vfmaq_f64(vsum, vld1q_f64(w + r), vl);
    }
    double sum_wl = vaddvq_f64(vsum);
    if (r < n) {
        om[r] = pc[r] - b0 * x0c[r] - b1 * x1c[r] - b2 * x2c[r];
        double vl = pp[r] - b0 * x0p[r] - b1 * x1p[r] - b2 * x2p[r];
        oml[r] = vl;
        sum_wl += w[r] * vl;
    }
    double mu = sum_wl / w_tot;

    /* Pass 2: Fused 4-wide 10-accumulator NEON Hankel cubic moments
     * (preserves exact 2-wide accumulation order). */
    float64x2_t vmu = vdupq_n_f64(mu);
    float64x2_t vM1 = vdupq_n_f64(0.0), vM2 = vdupq_n_f64(0.0), vM3 = vdupq_n_f64(0.0);
    float64x2_t vM4 = vdupq_n_f64(0.0), vM5 = vdupq_n_f64(0.0), vM6 = vdupq_n_f64(0.0);
    float64x2_t vR0 = vdupq_n_f64(0.0), vR1 = vdupq_n_f64(0.0), vR2 = vdupq_n_f64(0.0), vR3 = vdupq_n_f64(0.0);
    r = 0;
    for (; r < n4; r += 4) {
        float64x2_t vw0 = vld1q_f64(w + r);
        float64x2_t vw1 = vld1q_f64(w + r + 2);
        float64x2_t vu0 = vsubq_f64(vld1q_f64(oml + r),     vmu);
        float64x2_t vu1 = vsubq_f64(vld1q_f64(oml + r + 2), vmu);
        float64x2_t vwo0 = vmulq_f64(vld1q_f64(om + r),     vw0);
        float64x2_t vwo1 = vmulq_f64(vld1q_f64(om + r + 2), vw1);

        vM1 = vfmaq_f64(vM1, vw0, vu0);
        vR0 = vaddq_f64(vR0, vwo0);
        vR1 = vfmaq_f64(vR1, vwo0, vu0);
        float64x2_t vu2_0 = vmulq_f64(vu0, vu0);
        float64x2_t vu2_1 = vmulq_f64(vu1, vu1);
        vM2 = vfmaq_f64(vM2, vw0, vu2_0);
        vR2 = vfmaq_f64(vR2, vwo0, vu2_0);
        float64x2_t vu3_0 = vmulq_f64(vu2_0, vu0);
        float64x2_t vu3_1 = vmulq_f64(vu2_1, vu1);
        vM3 = vfmaq_f64(vM3, vw0, vu3_0);
        vR3 = vfmaq_f64(vR3, vwo0, vu3_0);
        float64x2_t vu4_0 = vmulq_f64(vu2_0, vu2_0);
        float64x2_t vu4_1 = vmulq_f64(vu2_1, vu2_1);
        vM4 = vfmaq_f64(vM4, vw0, vu4_0);
        float64x2_t vu5_0 = vmulq_f64(vu4_0, vu0);
        float64x2_t vu5_1 = vmulq_f64(vu4_1, vu1);
        vM5 = vfmaq_f64(vM5, vw0, vu5_0);
        float64x2_t vu6_0 = vmulq_f64(vu3_0, vu3_0);
        float64x2_t vu6_1 = vmulq_f64(vu3_1, vu3_1);
        vM6 = vfmaq_f64(vM6, vw0, vu6_0);

        vM1 = vfmaq_f64(vM1, vw1, vu1);
        vR0 = vaddq_f64(vR0, vwo1);
        vR1 = vfmaq_f64(vR1, vwo1, vu1);
        vM2 = vfmaq_f64(vM2, vw1, vu2_1);
        vR2 = vfmaq_f64(vR2, vwo1, vu2_1);
        vM3 = vfmaq_f64(vM3, vw1, vu3_1);
        vR3 = vfmaq_f64(vR3, vwo1, vu3_1);
        vM4 = vfmaq_f64(vM4, vw1, vu4_1);
        vM5 = vfmaq_f64(vM5, vw1, vu5_1);
        vM6 = vfmaq_f64(vM6, vw1, vu6_1);
    }
    for (; r < n2; r += 2) {
        float64x2_t vw = vld1q_f64(w + r);
        float64x2_t vu = vsubq_f64(vld1q_f64(oml + r), vmu);
        float64x2_t vwo = vmulq_f64(vld1q_f64(om + r), vw);
        vM1 = vfmaq_f64(vM1, vw, vu);
        vR0 = vaddq_f64(vR0, vwo);
        vR1 = vfmaq_f64(vR1, vwo, vu);
        float64x2_t vu2 = vmulq_f64(vu, vu);
        vM2 = vfmaq_f64(vM2, vw, vu2);
        vR2 = vfmaq_f64(vR2, vwo, vu2);
        float64x2_t vu3 = vmulq_f64(vu2, vu);
        vM3 = vfmaq_f64(vM3, vw, vu3);
        vR3 = vfmaq_f64(vR3, vwo, vu3);
        float64x2_t vu4 = vmulq_f64(vu2, vu2);
        vM4 = vfmaq_f64(vM4, vw, vu4);
        float64x2_t vu5 = vmulq_f64(vu4, vu);
        vM5 = vfmaq_f64(vM5, vw, vu5);
        float64x2_t vu6 = vmulq_f64(vu3, vu3);
        vM6 = vfmaq_f64(vM6, vw, vu6);
    }
    double M1 = vaddvq_f64(vM1), M2 = vaddvq_f64(vM2), M3 = vaddvq_f64(vM3);
    double M4 = vaddvq_f64(vM4), M5 = vaddvq_f64(vM5), M6 = vaddvq_f64(vM6);
    double R0 = vaddvq_f64(vR0), R1 = vaddvq_f64(vR1), R2 = vaddvq_f64(vR2), R3 = vaddvq_f64(vR3);
    if (r < n) {
        double wr = w[r], u = oml[r] - mu, wo = wr * om[r];
        double u2 = u * u, u3 = u2 * u, u4 = u2 * u2, u5 = u4 * u, u6 = u3 * u3;
        M1 += wr * u; M2 += wr * u2; M3 += wr * u3;
        M4 += wr * u4; M5 += wr * u5; M6 += wr * u6;
        R0 += wo; R1 += wo * u; R2 += wo * u2; R3 += wo * u3;
    }

    double A4[16] = {
        w_tot, M1, M2, M3,
        M1, M2, M3, M4,
        M2, M3, M4, M5,
        M3, M4, M5, M6
    };
    double c[4] = {R0, R1, R2, R3};
    if (solve_gepp4(A4, c) != 0) return 1;
    markov_c_out[0] = c[0];
    markov_c_out[1] = c[1];
    markov_c_out[2] = c[2];
    markov_c_out[3] = c[3];

    /* Pass 3: Fused 4-wide NEON Horner + ACF moments
     * (preserves exact 2-wide accumulation order). */
    float64x2_t vc0 = vdupq_n_f64(c[0]);
    float64x2_t vc1 = vdupq_n_f64(c[1]);
    float64x2_t vc2 = vdupq_n_f64(c[2]);
    float64x2_t vc3 = vdupq_n_f64(c[3]);
    float64x2_t vm0 = vdupq_n_f64(0.0), vm1 = vdupq_n_f64(0.0), vm2 = vdupq_n_f64(0.0);
    r = 0;
    for (; r < n4; r += 4) {
        float64x2_t vw0 = vld1q_f64(w + r);
        float64x2_t vw1 = vld1q_f64(w + r + 2);
        float64x2_t vu0 = vsubq_f64(vld1q_f64(oml + r),     vmu);
        float64x2_t vu1 = vsubq_f64(vld1q_f64(oml + r + 2), vmu);
        float64x2_t vg0 = vfmaq_f64(vc0, vfmaq_f64(vc1, vfmaq_f64(vc2, vc3, vu0), vu0), vu0);
        float64x2_t vg1 = vfmaq_f64(vc0, vfmaq_f64(vc1, vfmaq_f64(vc2, vc3, vu1), vu1), vu1);
        float64x2_t vwxi0 = vmulq_f64(vw0, vsubq_f64(vld1q_f64(om + r),     vg0));
        float64x2_t vwxi1 = vmulq_f64(vw1, vsubq_f64(vld1q_f64(om + r + 2), vg1));
        vm0 = vfmaq_f64(vm0, vwxi0, vld1q_f64(z0 + r));
        vm1 = vfmaq_f64(vm1, vwxi0, vld1q_f64(z1 + r));
        vm2 = vfmaq_f64(vm2, vwxi0, vld1q_f64(z2 + r));
        vm0 = vfmaq_f64(vm0, vwxi1, vld1q_f64(z0 + r + 2));
        vm1 = vfmaq_f64(vm1, vwxi1, vld1q_f64(z1 + r + 2));
        vm2 = vfmaq_f64(vm2, vwxi1, vld1q_f64(z2 + r + 2));
    }
    for (; r < n2; r += 2) {
        float64x2_t vw = vld1q_f64(w + r);
        float64x2_t vu = vsubq_f64(vld1q_f64(oml + r), vmu);
        float64x2_t vg = vfmaq_f64(vc0, vfmaq_f64(vc1, vfmaq_f64(vc2, vc3, vu), vu), vu);
        float64x2_t vwxi = vmulq_f64(vw, vsubq_f64(vld1q_f64(om + r), vg));
        vm0 = vfmaq_f64(vm0, vwxi, vld1q_f64(z0 + r));
        vm1 = vfmaq_f64(vm1, vwxi, vld1q_f64(z1 + r));
        vm2 = vfmaq_f64(vm2, vwxi, vld1q_f64(z2 + r));
    }
    double m0 = vaddvq_f64(vm0);
    double m1 = vaddvq_f64(vm1);
    double m2 = vaddvq_f64(vm2);
    if (r < n) {
        double u = oml[r] - mu;
        double g = ((c[3] * u + c[2]) * u + c[1]) * u + c[0];
        double wxi = w[r] * (om[r] - g);
        m0 += wxi * z0[r];
        m1 += wxi * z1[r];
        m2 += wxi * z2[r];
    }
    double q = m0 * (W_acf[0] * m0 + W_acf[1] * m1 + W_acf[2] * m2)
             + m1 * (W_acf[3] * m0 + W_acf[4] * m1 + W_acf[5] * m2)
             + m2 * (W_acf[6] * m0 + W_acf[7] * m1 + W_acf[8] * m2);
    if (!isfinite(q)) return 1;
    *q_out = q;
    return 0;
}

static int eval_stage2_oplp1_fast(
    uint64_t n,
    double w_tot,
    double b0,
    double * restrict om,
    double * restrict oml,
    const double * restrict pc,
    const double * restrict pp,
    const double * restrict yc,
    const double * restrict x0c,
    const double * restrict x0p,
    const double * restrict w,
    double * restrict markov_c_out,
    double * restrict q_out
) {
    float64x2_t vb0 = vdupq_n_f64(b0);
    float64x2_t vsum = vdupq_n_f64(0.0);
    const uint64_t n4 = n & ~(uint64_t)3;
    const uint64_t n2 = n & ~(uint64_t)1;
    uint64_t r = 0;
    for (; r < n4; r += 4) {
        float64x2_t vo0 = vfmsq_f64(vld1q_f64(pc + r),     vld1q_f64(x0c + r),     vb0);
        float64x2_t vo1 = vfmsq_f64(vld1q_f64(pc + r + 2), vld1q_f64(x0c + r + 2), vb0);
        vst1q_f64(om + r,     vo0);
        vst1q_f64(om + r + 2, vo1);
        float64x2_t vl0 = vfmsq_f64(vld1q_f64(pp + r),     vld1q_f64(x0p + r),     vb0);
        float64x2_t vl1 = vfmsq_f64(vld1q_f64(pp + r + 2), vld1q_f64(x0p + r + 2), vb0);
        vst1q_f64(oml + r,     vl0);
        vst1q_f64(oml + r + 2, vl1);
        vsum = vfmaq_f64(vsum, vld1q_f64(w + r),     vl0);
        vsum = vfmaq_f64(vsum, vld1q_f64(w + r + 2), vl1);
    }
    for (; r < n2; r += 2) {
        float64x2_t vo = vfmsq_f64(vld1q_f64(pc + r), vld1q_f64(x0c + r), vb0);
        vst1q_f64(om + r, vo);
        float64x2_t vl = vfmsq_f64(vld1q_f64(pp + r), vld1q_f64(x0p + r), vb0);
        vst1q_f64(oml + r, vl);
        vsum = vfmaq_f64(vsum, vld1q_f64(w + r), vl);
    }
    double sum_wl = vaddvq_f64(vsum);
    if (r < n) {
        om[r] = pc[r] - b0 * x0c[r];
        double vl = pp[r] - b0 * x0p[r];
        oml[r] = vl;
        sum_wl += w[r] * vl;
    }
    double mu = sum_wl / w_tot;

    float64x2_t vmu = vdupq_n_f64(mu);
    float64x2_t vM1 = vdupq_n_f64(0.0), vM2 = vdupq_n_f64(0.0), vM3 = vdupq_n_f64(0.0);
    float64x2_t vM4 = vdupq_n_f64(0.0), vM5 = vdupq_n_f64(0.0), vM6 = vdupq_n_f64(0.0);
    float64x2_t vR0 = vdupq_n_f64(0.0), vR1 = vdupq_n_f64(0.0), vR2 = vdupq_n_f64(0.0), vR3 = vdupq_n_f64(0.0);
    r = 0;
    for (; r < n4; r += 4) {
        float64x2_t vw0 = vld1q_f64(w + r);
        float64x2_t vw1 = vld1q_f64(w + r + 2);
        float64x2_t vu0 = vsubq_f64(vld1q_f64(oml + r),     vmu);
        float64x2_t vu1 = vsubq_f64(vld1q_f64(oml + r + 2), vmu);
        float64x2_t vwo0 = vmulq_f64(vld1q_f64(om + r),     vw0);
        float64x2_t vwo1 = vmulq_f64(vld1q_f64(om + r + 2), vw1);
        vM1 = vfmaq_f64(vM1, vw0, vu0);
        vR0 = vaddq_f64(vR0, vwo0);
        vR1 = vfmaq_f64(vR1, vwo0, vu0);
        float64x2_t vu2_0 = vmulq_f64(vu0, vu0);
        float64x2_t vu2_1 = vmulq_f64(vu1, vu1);
        vM2 = vfmaq_f64(vM2, vw0, vu2_0);
        vR2 = vfmaq_f64(vR2, vwo0, vu2_0);
        float64x2_t vu3_0 = vmulq_f64(vu2_0, vu0);
        float64x2_t vu3_1 = vmulq_f64(vu2_1, vu1);
        vM3 = vfmaq_f64(vM3, vw0, vu3_0);
        vR3 = vfmaq_f64(vR3, vwo0, vu3_0);
        float64x2_t vu4_0 = vmulq_f64(vu2_0, vu2_0);
        float64x2_t vu4_1 = vmulq_f64(vu2_1, vu2_1);
        vM4 = vfmaq_f64(vM4, vw0, vu4_0);
        float64x2_t vu5_0 = vmulq_f64(vu4_0, vu0);
        float64x2_t vu5_1 = vmulq_f64(vu4_1, vu1);
        vM5 = vfmaq_f64(vM5, vw0, vu5_0);
        float64x2_t vu6_0 = vmulq_f64(vu3_0, vu3_0);
        float64x2_t vu6_1 = vmulq_f64(vu3_1, vu3_1);
        vM6 = vfmaq_f64(vM6, vw0, vu6_0);

        vM1 = vfmaq_f64(vM1, vw1, vu1);
        vR0 = vaddq_f64(vR0, vwo1);
        vR1 = vfmaq_f64(vR1, vwo1, vu1);
        vM2 = vfmaq_f64(vM2, vw1, vu2_1);
        vR2 = vfmaq_f64(vR2, vwo1, vu2_1);
        vM3 = vfmaq_f64(vM3, vw1, vu3_1);
        vR3 = vfmaq_f64(vR3, vwo1, vu3_1);
        vM4 = vfmaq_f64(vM4, vw1, vu4_1);
        vM5 = vfmaq_f64(vM5, vw1, vu5_1);
        vM6 = vfmaq_f64(vM6, vw1, vu6_1);
    }
    for (; r < n2; r += 2) {
        float64x2_t vw = vld1q_f64(w + r);
        float64x2_t vu = vsubq_f64(vld1q_f64(oml + r), vmu);
        float64x2_t vwo = vmulq_f64(vld1q_f64(om + r), vw);
        vM1 = vfmaq_f64(vM1, vw, vu);
        vR0 = vaddq_f64(vR0, vwo);
        vR1 = vfmaq_f64(vR1, vwo, vu);
        float64x2_t vu2 = vmulq_f64(vu, vu);
        vM2 = vfmaq_f64(vM2, vw, vu2);
        vR2 = vfmaq_f64(vR2, vwo, vu2);
        float64x2_t vu3 = vmulq_f64(vu2, vu);
        vM3 = vfmaq_f64(vM3, vw, vu3);
        vR3 = vfmaq_f64(vR3, vwo, vu3);
        float64x2_t vu4 = vmulq_f64(vu2, vu2);
        vM4 = vfmaq_f64(vM4, vw, vu4);
        float64x2_t vu5 = vmulq_f64(vu4, vu);
        vM5 = vfmaq_f64(vM5, vw, vu5);
        float64x2_t vu6 = vmulq_f64(vu3, vu3);
        vM6 = vfmaq_f64(vM6, vw, vu6);
    }
    double M1 = vaddvq_f64(vM1), M2 = vaddvq_f64(vM2), M3 = vaddvq_f64(vM3);
    double M4 = vaddvq_f64(vM4), M5 = vaddvq_f64(vM5), M6 = vaddvq_f64(vM6);
    double R0 = vaddvq_f64(vR0), R1 = vaddvq_f64(vR1), R2 = vaddvq_f64(vR2), R3 = vaddvq_f64(vR3);
    if (r < n) {
        double wr = w[r], u = oml[r] - mu, wo = wr * om[r];
        double u2 = u * u, u3 = u2 * u, u4 = u2 * u2, u5 = u4 * u, u6 = u3 * u3;
        M1 += wr * u; M2 += wr * u2; M3 += wr * u3;
        M4 += wr * u4; M5 += wr * u5; M6 += wr * u6;
        R0 += wo; R1 += wo * u; R2 += wo * u2; R3 += wo * u3;
    }

    double A4[16] = {
        w_tot, M1, M2, M3,
        M1, M2, M3, M4,
        M2, M3, M4, M5,
        M3, M4, M5, M6
    };
    double c[4] = {R0, R1, R2, R3};
    if (solve_gepp4(A4, c) != 0) return 1;
    markov_c_out[0] = c[0];
    markov_c_out[1] = c[1];
    markov_c_out[2] = c[2];
    markov_c_out[3] = c[3];

    float64x2_t vc0 = vdupq_n_f64(c[0]);
    float64x2_t vc1 = vdupq_n_f64(c[1]);
    float64x2_t vc2 = vdupq_n_f64(c[2]);
    float64x2_t vc3 = vdupq_n_f64(c[3]);
    float64x2_t vacc = vdupq_n_f64(0.0);
    r = 0;
    for (; r < n4; r += 4) {
        float64x2_t vw0 = vld1q_f64(w + r);
        float64x2_t vw1 = vld1q_f64(w + r + 2);
        float64x2_t vu0 = vsubq_f64(vld1q_f64(oml + r),     vmu);
        float64x2_t vu1 = vsubq_f64(vld1q_f64(oml + r + 2), vmu);
        float64x2_t vt0 = vfmsq_f64(vld1q_f64(yc + r),     vld1q_f64(x0c + r),     vb0);
        float64x2_t vt1 = vfmsq_f64(vld1q_f64(yc + r + 2), vld1q_f64(x0c + r + 2), vb0);
        float64x2_t vg0 = vfmaq_f64(vc0, vfmaq_f64(vc1, vfmaq_f64(vc2, vc3, vu0), vu0), vu0);
        float64x2_t vg1 = vfmaq_f64(vc0, vfmaq_f64(vc1, vfmaq_f64(vc2, vc3, vu1), vu1), vu1);
        float64x2_t vxi0 = vsubq_f64(vt0, vg0);
        float64x2_t vxi1 = vsubq_f64(vt1, vg1);
        vacc = vfmaq_f64(vacc, vmulq_f64(vw0, vxi0), vxi0);
        vacc = vfmaq_f64(vacc, vmulq_f64(vw1, vxi1), vxi1);
    }
    for (; r < n2; r += 2) {
        float64x2_t vw = vld1q_f64(w + r);
        float64x2_t vu = vsubq_f64(vld1q_f64(oml + r), vmu);
        float64x2_t vt = vfmsq_f64(vld1q_f64(yc + r), vld1q_f64(x0c + r), vb0);
        float64x2_t vg = vfmaq_f64(vc0, vfmaq_f64(vc1, vfmaq_f64(vc2, vc3, vu), vu), vu);
        float64x2_t vxi = vsubq_f64(vt, vg);
        vacc = vfmaq_f64(vacc, vmulq_f64(vw, vxi), vxi);
    }
    double q = vaddvq_f64(vacc);
    if (r < n) {
        double u = oml[r] - mu;
        double g = ((c[3] * u + c[2]) * u + c[1]) * u + c[0];
        double xi = (yc[r] - b0 * x0c[r]) - g;
        q += w[r] * xi * xi;
    }
    if (!isfinite(q)) return 1;
    *q_out = q;
    return 0;
}

static int eval_stage2_obj(Ctx *ctx, const double *theta, double *q_out) {
    const uint64_t n = ctx->cur_n_lag;
    const uint64_t stride = ctx->N_lag;
    const uint64_t dim = ctx->cur_dim;

    if (dim == 3 && ctx->method == 1) {
        double q = 0.0;
        if (eval_stage2_acf3_fast(
                n, ctx->w_tot, theta[0], theta[1], theta[2],
                ctx->omega, ctx->omega_lag, ctx->phi_cur, ctx->phi_prev,
                ctx->cur_X_cur, ctx->cur_X_cur + stride, ctx->cur_X_cur + 2 * stride,
                ctx->cur_X_prev, ctx->cur_X_prev + stride, ctx->cur_X_prev + 2 * stride,
                ctx->cur_w_lag,
                ctx->cur_Z, ctx->cur_Z + stride, ctx->cur_Z + 2 * stride,
                ctx->W_acf, ctx->markov_c, &q) != 0) {
            return 1;
        }
        ctx->cur_q_obj = q;
        *q_out = q;
        return 0;
    }
    if (dim == 1 && ctx->method == 0) {
        const uint64_t col_off = ctx->n_free;
        double q = 0.0;
        if (eval_stage2_oplp1_fast(
                n, ctx->w_tot, theta[0],
                ctx->omega, ctx->omega_lag, ctx->phi_cur, ctx->phi_prev,
                ctx->y_clean_cur,
                ctx->cur_X_cur + col_off * stride,
                ctx->cur_X_prev + col_off * stride,
                ctx->cur_w_lag, ctx->markov_c, &q) != 0) {
            return 1;
        }
        ctx->cur_q_obj = q;
        *q_out = q;
        return 0;
    }

    const uint64_t col_off = (ctx->method == 0) ? ctx->n_free : 0;

    double *om = ctx->omega;
    double *oml = ctx->omega_lag;
    const double *pc = ctx->phi_cur;
    const double *pp = ctx->phi_prev;
    const double *w = ctx->cur_w_lag;

    /* Pass 1: Fused NEON omega, omega_lag, and sum(w * omega_lag) */
    double sum_wl = 0.0;
    if (dim == 1) {
        double b0 = theta[0];
        float64x2_t vb0 = vdupq_n_f64(b0);
        float64x2_t vsum = vdupq_n_f64(0.0);
        const double *x0c = ctx->cur_X_cur + col_off * stride;
        const double *x0p = ctx->cur_X_prev + col_off * stride;
        uint64_t r = 0;
        for (; r + 2 <= n; r += 2) {
            float64x2_t vo = vfmsq_f64(vld1q_f64(pc + r), vld1q_f64(x0c + r), vb0);
            vst1q_f64(om + r, vo);
            float64x2_t vl = vfmsq_f64(vld1q_f64(pp + r), vld1q_f64(x0p + r), vb0);
            vst1q_f64(oml + r, vl);
            vsum = vfmaq_f64(vsum, vld1q_f64(w + r), vl);
        }
        sum_wl = vaddvq_f64(vsum);
        if (r < n) {
            om[r] = pc[r] - b0 * x0c[r];
            double vl = pp[r] - b0 * x0p[r];
            oml[r] = vl;
            sum_wl += w[r] * vl;
        }
    } else if (dim == 3 && ctx->method == 1) {
        double b0 = theta[0], b1 = theta[1], b2 = theta[2];
        float64x2_t vb0 = vdupq_n_f64(b0);
        float64x2_t vb1 = vdupq_n_f64(b1);
        float64x2_t vb2 = vdupq_n_f64(b2);
        float64x2_t vsum = vdupq_n_f64(0.0);
        const double *x0c = ctx->cur_X_cur;
        const double *x1c = ctx->cur_X_cur + stride;
        const double *x2c = ctx->cur_X_cur + 2 * stride;
        const double *x0p = ctx->cur_X_prev;
        const double *x1p = ctx->cur_X_prev + stride;
        const double *x2p = ctx->cur_X_prev + 2 * stride;
        uint64_t r = 0;
        for (; r + 2 <= n; r += 2) {
            float64x2_t vo = vld1q_f64(pc + r);
            vo = vfmsq_f64(vo, vld1q_f64(x0c + r), vb0);
            vo = vfmsq_f64(vo, vld1q_f64(x1c + r), vb1);
            vo = vfmsq_f64(vo, vld1q_f64(x2c + r), vb2);
            vst1q_f64(om + r, vo);
            float64x2_t vl = vld1q_f64(pp + r);
            vl = vfmsq_f64(vl, vld1q_f64(x0p + r), vb0);
            vl = vfmsq_f64(vl, vld1q_f64(x1p + r), vb1);
            vl = vfmsq_f64(vl, vld1q_f64(x2p + r), vb2);
            vst1q_f64(oml + r, vl);
            vsum = vfmaq_f64(vsum, vld1q_f64(w + r), vl);
        }
        sum_wl = vaddvq_f64(vsum);
        if (r < n) {
            om[r] = pc[r] - b0 * x0c[r] - b1 * x1c[r] - b2 * x2c[r];
            double vl = pp[r] - b0 * x0p[r] - b1 * x1p[r] - b2 * x2p[r];
            oml[r] = vl;
            sum_wl += w[r] * vl;
        }
    } else {
        memcpy(om, pc, n * sizeof(double));
        memcpy(oml, pp, n * sizeof(double));
        for (uint64_t j = 0; j < dim; ++j) {
            axpy_f64_neon(om, ctx->cur_X_cur + (col_off + j) * stride, n, -theta[j]);
            axpy_f64_neon(oml, ctx->cur_X_prev + (col_off + j) * stride, n, -theta[j]);
        }
        sum_wl = dot_f64_neon(w, oml, n);
    }
    double mu = sum_wl / ctx->w_tot;

    /* Pass 2: Fused 10-accumulator NEON Hankel cubic moments */
    float64x2_t vmu = vdupq_n_f64(mu);
    float64x2_t vM1 = vdupq_n_f64(0.0), vM2 = vdupq_n_f64(0.0), vM3 = vdupq_n_f64(0.0);
    float64x2_t vM4 = vdupq_n_f64(0.0), vM5 = vdupq_n_f64(0.0), vM6 = vdupq_n_f64(0.0);
    float64x2_t vR0 = vdupq_n_f64(0.0), vR1 = vdupq_n_f64(0.0), vR2 = vdupq_n_f64(0.0), vR3 = vdupq_n_f64(0.0);
    uint64_t r = 0;
    for (; r + 2 <= n; r += 2) {
        float64x2_t vw = vld1q_f64(w + r);
        float64x2_t vu = vsubq_f64(vld1q_f64(oml + r), vmu);
        float64x2_t vwo = vmulq_f64(vld1q_f64(om + r), vw);
        vM1 = vfmaq_f64(vM1, vw, vu);
        vR0 = vaddq_f64(vR0, vwo);
        vR1 = vfmaq_f64(vR1, vwo, vu);
        float64x2_t vu2 = vmulq_f64(vu, vu);
        vM2 = vfmaq_f64(vM2, vw, vu2);
        vR2 = vfmaq_f64(vR2, vwo, vu2);
        float64x2_t vu3 = vmulq_f64(vu2, vu);
        vM3 = vfmaq_f64(vM3, vw, vu3);
        vR3 = vfmaq_f64(vR3, vwo, vu3);
        float64x2_t vu4 = vmulq_f64(vu2, vu2);
        vM4 = vfmaq_f64(vM4, vw, vu4);
        float64x2_t vu5 = vmulq_f64(vu4, vu);
        vM5 = vfmaq_f64(vM5, vw, vu5);
        float64x2_t vu6 = vmulq_f64(vu3, vu3);
        vM6 = vfmaq_f64(vM6, vw, vu6);
    }
    double M1 = vaddvq_f64(vM1), M2 = vaddvq_f64(vM2), M3 = vaddvq_f64(vM3);
    double M4 = vaddvq_f64(vM4), M5 = vaddvq_f64(vM5), M6 = vaddvq_f64(vM6);
    double R0 = vaddvq_f64(vR0), R1 = vaddvq_f64(vR1), R2 = vaddvq_f64(vR2), R3 = vaddvq_f64(vR3);
    if (r < n) {
        double wr = w[r], u = oml[r] - mu, wo = wr * om[r];
        double u2 = u * u, u3 = u2 * u, u4 = u2 * u2, u5 = u4 * u, u6 = u3 * u3;
        M1 += wr * u; M2 += wr * u2; M3 += wr * u3;
        M4 += wr * u4; M5 += wr * u5; M6 += wr * u6;
        R0 += wo; R1 += wo * u; R2 += wo * u2; R3 += wo * u3;
    }

    double A4[16] = {
        ctx->w_tot, M1, M2, M3,
        M1, M2, M3, M4,
        M2, M3, M4, M5,
        M3, M4, M5, M6
    };
    double c[4] = {R0, R1, R2, R3};
    if (solve_gepp(A4, c, 4) != 0) return 1;
    memcpy(ctx->markov_c, c, sizeof(c));

    /* Pass 3: Fused NEON Horner + objective */
    float64x2_t vc0 = vdupq_n_f64(c[0]);
    float64x2_t vc1 = vdupq_n_f64(c[1]);
    float64x2_t vc2 = vdupq_n_f64(c[2]);
    float64x2_t vc3 = vdupq_n_f64(c[3]);
    double q = 0.0;
    if (ctx->method == 0) {
        const double *yc = ctx->y_clean_cur;
        if (dim == 1) {
            double b0 = theta[0];
            float64x2_t vb0 = vdupq_n_f64(b0);
            float64x2_t vacc = vdupq_n_f64(0.0);
            const double *x0c = ctx->cur_X_cur + col_off * stride;
            r = 0;
            for (; r + 2 <= n; r += 2) {
                float64x2_t vw = vld1q_f64(w + r);
                float64x2_t vu = vsubq_f64(vld1q_f64(oml + r), vmu);
                float64x2_t vt = vfmsq_f64(vld1q_f64(yc + r), vld1q_f64(x0c + r), vb0);
                float64x2_t vg = vfmaq_f64(vc0, vfmaq_f64(vc1, vfmaq_f64(vc2, vc3, vu), vu), vu);
                float64x2_t vxi = vsubq_f64(vt, vg);
                vacc = vfmaq_f64(vacc, vmulq_f64(vw, vxi), vxi);
            }
            q = vaddvq_f64(vacc);
            if (r < n) {
                double u = oml[r] - mu;
                double g = ((c[3] * u + c[2]) * u + c[1]) * u + c[0];
                double xi = (yc[r] - b0 * x0c[r]) - g;
                q += w[r] * xi * xi;
            }
        } else {
            memcpy(om, yc, n * sizeof(double));
            for (uint64_t j = 0; j < dim; ++j) {
                axpy_f64_neon(om, ctx->cur_X_cur + (col_off + j) * stride, n, -theta[j]);
            }
            float64x2_t vacc = vdupq_n_f64(0.0);
            r = 0;
            for (; r + 2 <= n; r += 2) {
                float64x2_t vw = vld1q_f64(w + r);
                float64x2_t vu = vsubq_f64(vld1q_f64(oml + r), vmu);
                float64x2_t vg = vfmaq_f64(vc0, vfmaq_f64(vc1, vfmaq_f64(vc2, vc3, vu), vu), vu);
                float64x2_t vxi = vsubq_f64(vld1q_f64(om + r), vg);
                vacc = vfmaq_f64(vacc, vmulq_f64(vw, vxi), vxi);
            }
            q = vaddvq_f64(vacc);
            if (r < n) {
                double u = oml[r] - mu;
                double g = ((c[3] * u + c[2]) * u + c[1]) * u + c[0];
                double xi = om[r] - g;
                q += w[r] * xi * xi;
            }
        }
    } else {
        double mom[6] = {0, 0, 0, 0, 0, 0};
        if (dim == 3) {
            const double *z0 = ctx->cur_Z;
            const double *z1 = ctx->cur_Z + stride;
            const double *z2 = ctx->cur_Z + 2 * stride;
            float64x2_t vm0 = vdupq_n_f64(0.0), vm1 = vdupq_n_f64(0.0), vm2 = vdupq_n_f64(0.0);
            r = 0;
            for (; r + 2 <= n; r += 2) {
                float64x2_t vw = vld1q_f64(w + r);
                float64x2_t vu = vsubq_f64(vld1q_f64(oml + r), vmu);
                float64x2_t vg = vfmaq_f64(vc0, vfmaq_f64(vc1, vfmaq_f64(vc2, vc3, vu), vu), vu);
                float64x2_t vwxi = vmulq_f64(vw, vsubq_f64(vld1q_f64(om + r), vg));
                vm0 = vfmaq_f64(vm0, vwxi, vld1q_f64(z0 + r));
                vm1 = vfmaq_f64(vm1, vwxi, vld1q_f64(z1 + r));
                vm2 = vfmaq_f64(vm2, vwxi, vld1q_f64(z2 + r));
            }
            mom[0] = vaddvq_f64(vm0);
            mom[1] = vaddvq_f64(vm1);
            mom[2] = vaddvq_f64(vm2);
            if (r < n) {
                double u = oml[r] - mu;
                double g = ((c[3] * u + c[2]) * u + c[1]) * u + c[0];
                double wxi = w[r] * (om[r] - g);
                mom[0] += wxi * z0[r];
                mom[1] += wxi * z1[r];
                mom[2] += wxi * z2[r];
            }
        } else {
            r = 0;
            for (; r + 2 <= n; r += 2) {
                float64x2_t vw = vld1q_f64(w + r);
                float64x2_t vu = vsubq_f64(vld1q_f64(oml + r), vmu);
                float64x2_t vg = vfmaq_f64(vc0, vfmaq_f64(vc1, vfmaq_f64(vc2, vc3, vu), vu), vu);
                vst1q_f64(om + r, vmulq_f64(vw, vsubq_f64(vld1q_f64(om + r), vg)));
            }
            if (r < n) {
                double u = oml[r] - mu;
                double g = ((c[3] * u + c[2]) * u + c[1]) * u + c[0];
                om[r] = w[r] * (om[r] - g);
            }
            for (uint64_t j = 0; j < dim; ++j) {
                mom[j] = dot_f64_neon(ctx->cur_Z + j * stride, om, n);
            }
        }
        for (uint64_t a = 0; a < dim; ++a) {
            double row = 0.0;
            for (uint64_t b = 0; b < dim; ++b) {
                row += ctx->W_acf[a * dim + b] * mom[b];
            }
            q += mom[a] * row;
        }
    }
    if (!isfinite(q)) return 1;
    ctx->cur_q_obj = q;
    *q_out = q;
    return 0;
}

static int nelder_mead(Ctx *ctx, const double *x0, double *best_out) {
    const uint64_t dim = ctx->cur_dim;
    const uint64_t nv = dim + 1;
    double simplex[7][6];
    double fvals[7];
    double centroid[6], xr[6], xe[6], xc[6];

    for (uint64_t j = 0; j < dim; ++j) simplex[0][j] = x0[j];
    if (eval_stage2_obj(ctx, simplex[0], &fvals[0]) != 0) return 1;
    for (uint64_t i = 0; i < dim; ++i) {
        for (uint64_t j = 0; j < dim; ++j) simplex[i + 1][j] = x0[j];
        simplex[i + 1][i] += ctx->step;
        if (eval_stage2_obj(ctx, simplex[i + 1], &fvals[i + 1]) != 0) return 1;
    }

    for (uint64_t it = 0; it <= ctx->max_iter; ++it) {
        for (uint64_t i = 1; i < nv; ++i) {
            uint64_t k = i;
            while (k > 0) {
                if (isnan(fvals[k]) || isnan(fvals[k - 1])) return 1;
                if (fvals[k] >= fvals[k - 1]) break;
                double tf = fvals[k]; fvals[k] = fvals[k - 1]; fvals[k - 1] = tf;
                for (uint64_t j = 0; j < dim; ++j) {
                    double tx = simplex[k][j];
                    simplex[k][j] = simplex[k - 1][j];
                    simplex[k - 1][j] = tx;
                }
                --k;
            }
        }

        double f_span = 0.0, x_span = 0.0;
        for (uint64_t i = 1; i < nv; ++i) {
            double df = fabs(fvals[i] - fvals[0]);
            if (isnan(df)) return 1;
            if (df > f_span) f_span = df;
            for (uint64_t j = 0; j < dim; ++j) {
                double dx = fabs(simplex[i][j] - simplex[0][j]);
                if (isnan(dx)) return 1;
                if (dx > x_span) x_span = dx;
            }
        }
        double f_thresh = ctx->ftol * (1.0 + fabs(fvals[0]));
        if (f_span <= f_thresh && x_span <= ctx->xtol) {
            ctx->cur_n_iter = it;
            double qf;
            if (eval_stage2_obj(ctx, simplex[0], &qf) != 0) return 1;
            for (uint64_t j = 0; j < dim; ++j) best_out[j] = simplex[0][j];
            return 0;
        }
        if (it == ctx->max_iter) return 1;

        for (uint64_t j = 0; j < dim; ++j) {
            double s = 0.0;
            for (uint64_t i = 0; i < dim; ++i) s += simplex[i][j];
            centroid[j] = s / (double)dim;
        }
        for (uint64_t j = 0; j < dim; ++j) xr[j] = centroid[j] + (centroid[j] - simplex[dim][j]);
        double fr;
        if (eval_stage2_obj(ctx, xr, &fr) != 0) return 1;

        if (fr < fvals[0]) {
            for (uint64_t j = 0; j < dim; ++j) xe[j] = centroid[j] + 2.0 * (xr[j] - centroid[j]);
            double fe;
            if (eval_stage2_obj(ctx, xe, &fe) != 0) return 1;
            if (fe < fr) {
                for (uint64_t j = 0; j < dim; ++j) simplex[dim][j] = xe[j];
                fvals[dim] = fe;
            } else {
                for (uint64_t j = 0; j < dim; ++j) simplex[dim][j] = xr[j];
                fvals[dim] = fr;
            }
        } else if (fr < fvals[dim - 1]) {
            for (uint64_t j = 0; j < dim; ++j) simplex[dim][j] = xr[j];
            fvals[dim] = fr;
        } else {
            int accepted = 0;
            if (fr < fvals[dim]) {
                for (uint64_t j = 0; j < dim; ++j) xc[j] = centroid[j] + 0.5 * (xr[j] - centroid[j]);
                double fc;
                if (eval_stage2_obj(ctx, xc, &fc) != 0) return 1;
                if (fc <= fr) {
                    for (uint64_t j = 0; j < dim; ++j) simplex[dim][j] = xc[j];
                    fvals[dim] = fc;
                    accepted = 1;
                }
            } else {
                for (uint64_t j = 0; j < dim; ++j) xc[j] = centroid[j] + 0.5 * (simplex[dim][j] - centroid[j]);
                double fc;
                if (eval_stage2_obj(ctx, xc, &fc) != 0) return 1;
                if (fc < fvals[dim]) {
                    for (uint64_t j = 0; j < dim; ++j) simplex[dim][j] = xc[j];
                    fvals[dim] = fc;
                    accepted = 1;
                }
            }
            if (!accepted) {
                for (uint64_t i = 1; i < nv; ++i) {
                    for (uint64_t j = 0; j < dim; ++j) {
                        simplex[i][j] = simplex[0][j] + 0.5 * (simplex[i][j] - simplex[0][j]);
                    }
                    if (eval_stage2_obj(ctx, simplex[i], &fvals[i]) != 0) return 1;
                }
            }
        }
    }
    return 1;
}

static void run_single_estimation(Ctx *ctx) {
    const uint64_t N = ctx->N;
    const uint64_t K1 = ctx->K1;

    if (ctx->use_firm_gram) {
        const uint64_t stride = ctx->gram_stride;
        memset(ctx->tri_buf, 0, stride * sizeof(double));
        for (uint64_t g = 0; g < ctx->G; ++g) {
            double wg = ctx->firm_mult[g];
            if (wg == 0.0) continue;
            axpy_f64_neon(ctx->tri_buf, ctx->firm_gram + g * stride, stride, wg);
        }
        uint64_t idx = 0;
        for (uint64_t a = 0; a < K1; ++a) {
            for (uint64_t b = a; b < K1; ++b) {
                double v = ctx->tri_buf[idx++];
                ctx->XtWX[a * K1 + b] = v;
                ctx->XtWX[b * K1 + a] = v;
            }
        }
        memcpy(ctx->XtWY, ctx->tri_buf + idx, K1 * sizeof(double));
    } else {
        for (uint64_t a = 0; a < K1; ++a) {
            vmul_f64_neon(ctx->tmp_N, ctx->w_obs, ctx->X1 + a * N, N);
            ctx->XtWY[a] = dot_f64_neon(ctx->tmp_N, ctx->Y, N);
            for (uint64_t b = a; b < K1; ++b) {
                double s = dot_f64_neon(ctx->tmp_N, ctx->X1 + b * N, N);
                ctx->XtWX[a * K1 + b] = s;
                ctx->XtWX[b * K1 + a] = s;
            }
        }
    }

    if (solve_gepp(ctx->XtWX, ctx->XtWY, K1) != 0) exit(13);
    memcpy(ctx->gamma, ctx->XtWY, K1 * sizeof(double));

    memset(ctx->phi, 0, N * sizeof(double));
    for (uint64_t a = 0; a < K1; ++a) {
        axpy_f64_neon(ctx->phi, ctx->X1 + a * N, N, ctx->gamma[a]);
    }
    for (uint64_t i = 0; i < N; ++i) {
        if (!isfinite(ctx->phi[i])) exit(13);
    }

    const uint64_t n = ctx->cur_n_lag;
    for (uint64_t r = 0; r < n; ++r) {
        ctx->phi_cur[r] = ctx->phi[ctx->cur_lag_cur[r]];
        ctx->phi_prev[r] = ctx->phi[ctx->cur_lag_prev[r]];
    }

    if (ctx->method == 0) {
        ctx->cur_dim = ctx->n_state;
        memcpy(ctx->y_clean_cur, ctx->cur_Y_cur, n * sizeof(double));
        for (uint64_t j = 0; j < ctx->n_free; ++j) {
            double bf = ctx->gamma[1 + j];
            ctx->beta_tmp[j] = bf;
            axpy_f64_neon(ctx->phi_cur, ctx->cur_X_cur + j * ctx->N_lag, n, -bf);
            axpy_f64_neon(ctx->phi_prev, ctx->cur_X_prev + j * ctx->N_lag, n, -bf);
            axpy_f64_neon(ctx->y_clean_cur, ctx->cur_X_cur + j * ctx->N_lag, n, -bf);
        }
        const double *th_s = ctx->theta0 + ctx->n_free;
        if (ctx->flags & FLAG_EVAL_ONLY) {
            double q;
            if (eval_stage2_obj(ctx, th_s, &q) != 0) exit(14);
            ctx->cur_n_iter = 0;
            for (uint64_t j = 0; j < ctx->n_state; ++j) ctx->beta_tmp[ctx->n_free + j] = th_s[j];
        } else {
            if (nelder_mead(ctx, th_s, ctx->beta_tmp + ctx->n_free) != 0) exit(14);
        }
    } else {
        const uint64_t D = ctx->D;
        ctx->cur_dim = D;
        double ZWZ[36];
        for (uint64_t a = 0; a < D; ++a) {
            vmul_f64_neon(ctx->tmp_N, ctx->cur_w_lag, ctx->cur_Z + a * ctx->N_lag, n);
            for (uint64_t b = a; b < D; ++b) {
                double s = dot_f64_neon(ctx->tmp_N, ctx->cur_Z + b * ctx->N_lag, n);
                ZWZ[a * D + b] = s;
                ZWZ[b * D + a] = s;
            }
        }
        for (uint64_t c = 0; c < D; ++c) {
            double A[36], rhs[6];
            memcpy(A, ZWZ, D * D * sizeof(double));
            for (uint64_t r = 0; r < D; ++r) rhs[r] = (r == c) ? 1.0 : 0.0;
            if (solve_gepp(A, rhs, D) != 0) exit(13);
            for (uint64_t r = 0; r < D; ++r) ctx->W_acf[r * D + c] = rhs[r] / ctx->w_tot;
        }
        if (ctx->flags & FLAG_EVAL_ONLY) {
            double q;
            if (eval_stage2_obj(ctx, ctx->theta0, &q) != 0) exit(14);
            ctx->cur_n_iter = 0;
            memcpy(ctx->beta_tmp, ctx->theta0, D * sizeof(double));
        } else {
            if (nelder_mead(ctx, ctx->theta0, ctx->beta_tmp) != 0) exit(14);
        }
    }
}

int main(int argc, char **argv) {
    if (argc < 3) return 1;
    int fd = open(argv[1], O_RDONLY);
    if (fd < 0) return 2;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 128) { close(fd); return 2; }
    size_t in_size = (size_t)st.st_size;
    const uint8_t *raw = mmap(NULL, in_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (raw == MAP_FAILED) return 2;

    const uint64_t *hdr = (const uint64_t *)raw;
    if (hdr[0] != MAGIC_IN) return 10;
    Ctx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.method = hdr[1];
    ctx.N = hdr[2];
    ctx.G = hdr[3];
    ctx.N_lag = hdr[4];
    ctx.K1 = hdr[5];
    ctx.n_free = hdr[6];
    ctx.n_state = hdr[7];
    ctx.D = ctx.n_free + ctx.n_state;
    ctx.B = hdr[8];
    uint64_t seed = hdr[9];
    ctx.max_iter = hdr[10];
    ctx.flags = hdr[11];
    memcpy(&ctx.step, &hdr[12], 8);
    memcpy(&ctx.xtol, &hdr[13], 8);
    memcpy(&ctx.ftol, &hdr[14], 8);
    if (hdr[15] != 0) return 10;

    if (ctx.method > 1 || ctx.N < 4 || ctx.N > 1000000 || ctx.G < 2 || ctx.G > ctx.N ||
        ctx.N_lag < 4 || ctx.N_lag >= ctx.N || ctx.n_free < 1 || ctx.n_free > 4 ||
        ctx.n_state < 1 || ctx.n_state > 4 || ctx.D > 6 || ctx.K1 < 1 + ctx.D ||
        ctx.K1 > 64 || ctx.B > 100000 || ctx.max_iter < 1 || ctx.max_iter > 10000 ||
        (ctx.flags & ~FLAG_EVAL_ONLY) != 0) {
        return 10;
    }
    if (!isfinite(ctx.step) || !(ctx.step > 0.0) || !isfinite(ctx.xtol) || !(ctx.xtol >= 0.0) ||
        !isfinite(ctx.ftol) || !(ctx.ftol >= 0.0)) {
        return 10;
    }

    uint64_t elems = ctx.D + ctx.N + 2 * ctx.N_lag + ctx.N + ctx.K1 * ctx.N + ctx.D * ctx.N + ctx.D * ctx.N_lag;
    if (in_size != 128 + elems * 8) return 10;

    const uint8_t *p = raw + 128;
    ctx.theta0 = (const double *)p; p += ctx.D * 8;
    ctx.obs_firm = (const uint64_t *)p; p += ctx.N * 8;
    ctx.lag_cur = (const uint64_t *)p; p += ctx.N_lag * 8;
    ctx.lag_prev = (const uint64_t *)p; p += ctx.N_lag * 8;
    ctx.Y = (const double *)p; p += ctx.N * 8;
    ctx.X1 = (const double *)p; p += ctx.K1 * ctx.N * 8;
    ctx.X_prod = (const double *)p; p += ctx.D * ctx.N * 8;
    ctx.Z = (const double *)p;

    for (uint64_t i = 0; i < ctx.N; ++i) {
        if (ctx.obs_firm[i] >= ctx.G) return 11;
    }
    for (uint64_t r = 0; r < ctx.N_lag; ++r) {
        uint64_t c = ctx.lag_cur[r], pr = ctx.lag_prev[r];
        if (c >= ctx.N || pr >= ctx.N || ctx.obs_firm[c] != ctx.obs_firm[pr]) return 11;
    }
    for (uint64_t j = 0; j < ctx.D; ++j) if (!isfinite(ctx.theta0[j])) return 12;
    uint64_t n_fp = ctx.N + ctx.K1 * ctx.N + ctx.D * ctx.N + ctx.D * ctx.N_lag;
    for (uint64_t i = 0; i < n_fp; ++i) if (!isfinite(ctx.Y[i])) return 12;

    /* Allocate workspace & output buffer OUTSIDE timer in ONE contiguous 64B-aligned mmap
     * arena (matching dist/prodfn_arm64's _emit_alloc_from_cursor). Using 26 separate malloc()
     * calls on macOS causes >15 KiB allocations (N_lag*8 = 15,552 B) to land on 16,384 B
     * page boundaries, aliasing all active bootstrap arrays identically to L1D cache set 0. */
    ctx.gram_stride = (ctx.K1 * (ctx.K1 + 1)) / 2 + ctx.K1;
    ctx.use_firm_gram = (ctx.B > 0 && ctx.G * ctx.gram_stride <= 4000000) ? 1 : 0;

    size_t sz_dnlag = ((size_t)(ctx.D * ctx.N_lag) * sizeof(double) + 63u) & ~(size_t)63u;
    size_t sz_nlag  = ((size_t)ctx.N_lag * sizeof(double) + 63u) & ~(size_t)63u;
    size_t sz_g     = ((size_t)ctx.G * sizeof(double) + 63u) & ~(size_t)63u;
    size_t sz_n     = ((size_t)ctx.N * sizeof(double) + 63u) & ~(size_t)63u;
    size_t sz_k1k1  = ((size_t)(ctx.K1 * ctx.K1) * sizeof(double) + 63u) & ~(size_t)63u;
    size_t sz_k1    = ((size_t)ctx.K1 * sizeof(double) + 63u) & ~(size_t)63u;
    size_t sz_tri   = ((size_t)ctx.gram_stride * sizeof(double) + 63u) & ~(size_t)63u;
    size_t sz_fg    = ctx.use_firm_gram
                        ? (((size_t)(ctx.G * ctx.gram_stride) * sizeof(double) + 63u) & ~(size_t)63u)
                        : 0u;
    size_t out_len  = 72u + (size_t)(2 * ctx.D + 3 * ctx.N + ctx.B * ctx.D) * 8u;
    size_t sz_out   = (out_len + 63u) & ~(size_t)63u;

    size_t arena_bytes = 5u * sz_dnlag + 12u * sz_nlag + sz_g + 3u * sz_n
                       + sz_k1k1 + 2u * sz_k1 + sz_tri + sz_fg + sz_out;
    uint8_t *arena = mmap(NULL, arena_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (arena == MAP_FAILED) return 6;
    uint8_t *cur = arena;

    ctx.X_cur        = (double *)cur;   cur += sz_dnlag;
    ctx.X_prev       = (double *)cur;   cur += sz_dnlag;
    ctx.act_X_cur    = (double *)cur;   cur += sz_dnlag;
    ctx.act_X_prev   = (double *)cur;   cur += sz_dnlag;
    ctx.act_Z        = (double *)cur;   cur += sz_dnlag;

    ctx.Y_cur        = (double *)cur;   cur += sz_nlag;
    ctx.lag_firm     = (uint64_t *)cur; cur += sz_nlag;
    ctx.w_lag        = (double *)cur;   cur += sz_nlag;
    ctx.phi_cur      = (double *)cur;   cur += sz_nlag;
    ctx.phi_prev     = (double *)cur;   cur += sz_nlag;
    ctx.y_clean_cur  = (double *)cur;   cur += sz_nlag;
    ctx.omega        = (double *)cur;   cur += sz_nlag;
    ctx.omega_lag    = (double *)cur;   cur += sz_nlag;
    ctx.act_Y_cur    = (double *)cur;   cur += sz_nlag;
    ctx.act_w_lag    = (double *)cur;   cur += sz_nlag;
    ctx.act_lag_cur  = (uint64_t *)cur; cur += sz_nlag;
    ctx.act_lag_prev = (uint64_t *)cur; cur += sz_nlag;

    ctx.firm_mult    = (double *)cur;   cur += sz_g;
    ctx.w_obs        = (double *)cur;   cur += sz_n;
    ctx.tmp_N        = (double *)cur;   cur += sz_n;
    ctx.phi          = (double *)cur;   cur += sz_n;

    ctx.XtWX         = (double *)cur;   cur += sz_k1k1;
    ctx.XtWY         = (double *)cur;   cur += sz_k1;
    ctx.gamma        = (double *)cur;   cur += sz_k1;
    ctx.tri_buf      = (double *)cur;   cur += sz_tri;
    ctx.firm_gram    = ctx.use_firm_gram ? (double *)cur : NULL;
    cur += sz_fg;

    uint8_t *out_buf = cur;

    /* START COMPUTE-ONLY TIMER */
    uint64_t t_start = read_cntvct();
    uint64_t cntfrq = read_cntfrq();

    for (uint64_t r = 0; r < ctx.N_lag; ++r) {
        uint64_t c = ctx.lag_cur[r];
        ctx.Y_cur[r] = ctx.Y[c];
        ctx.lag_firm[r] = ctx.obs_firm[c];
    }
    for (uint64_t j = 0; j < ctx.D; ++j) {
        const double *xp = ctx.X_prod + j * ctx.N;
        double *xc = ctx.X_cur + j * ctx.N_lag;
        double *xl = ctx.X_prev + j * ctx.N_lag;
        for (uint64_t r = 0; r < ctx.N_lag; ++r) {
            xc[r] = xp[ctx.lag_cur[r]];
            xl[r] = xp[ctx.lag_prev[r]];
        }
    }

    if (ctx.use_firm_gram) {
        memset(ctx.firm_gram, 0, ctx.G * ctx.gram_stride * sizeof(double));
        uint64_t n_tri = ctx.gram_stride - ctx.K1;
        for (uint64_t i = 0; i < ctx.N; ++i) {
            uint64_t g = ctx.obs_firm[i];
            double *fg = ctx.firm_gram + g * ctx.gram_stride;
            double *fy = fg + n_tri;
            double yi = ctx.Y[i];
            uint64_t idx = 0;
            for (uint64_t a = 0; a < ctx.K1; ++a) {
                double xa = ctx.X1[a * ctx.N + i];
                fy[a] += xa * yi;
                for (uint64_t b = a; b < ctx.K1; ++b) {
                    fg[idx++] += xa * ctx.X1[b * ctx.N + i];
                }
            }
        }
    }

    for (uint64_t g = 0; g < ctx.G; ++g) ctx.firm_mult[g] = 1.0;
    for (uint64_t i = 0; i < ctx.N; ++i) ctx.w_obs[i] = 1.0;
    for (uint64_t r = 0; r < ctx.N_lag; ++r) ctx.w_lag[r] = 1.0;
    ctx.cur_n_lag = ctx.N_lag;
    ctx.cur_X_cur = ctx.X_cur;
    ctx.cur_X_prev = ctx.X_prev;
    ctx.cur_Y_cur = ctx.Y_cur;
    ctx.cur_Z = ctx.Z;
    ctx.cur_w_lag = ctx.w_lag;
    ctx.cur_lag_cur = ctx.lag_cur;
    ctx.cur_lag_prev = ctx.lag_prev;
    ctx.w_tot = (double)ctx.N_lag;

    run_single_estimation(&ctx);
    double full_q_obj = ctx.cur_q_obj;

    uint64_t *oh = (uint64_t *)out_buf;
    oh[0] = MAGIC_OUT;
    oh[3] = ctx.cur_n_iter;
    memcpy(out_buf + 32, &full_q_obj, 8);
    memcpy(out_buf + 40, ctx.markov_c, 32);
    double *out_beta = (double *)(out_buf + 72);
    double *out_se = out_beta + ctx.D;
    double *out_phi = out_se + ctx.D;
    double *out_eps = out_phi + ctx.N;
    double *out_omega = out_eps + ctx.N;
    double *out_boot = out_omega + ctx.N;

    for (uint64_t j = 0; j < ctx.D; ++j) out_se[j] = NAN;

    memcpy(out_beta, ctx.beta_tmp, ctx.D * sizeof(double));
    memcpy(out_phi, ctx.phi, ctx.N * sizeof(double));
    for (uint64_t i = 0; i < ctx.N; ++i) out_eps[i] = ctx.Y[i] - out_phi[i];
    memcpy(out_omega, out_phi, ctx.N * sizeof(double));
    for (uint64_t j = 0; j < ctx.D; ++j) {
        axpy_f64_neon(out_omega, ctx.X_prod + j * ctx.N, ctx.N, -out_beta[j]);
    }

    ctx.cur_X_cur = ctx.act_X_cur;
    ctx.cur_X_prev = ctx.act_X_prev;
    ctx.cur_Y_cur = ctx.act_Y_cur;
    ctx.cur_Z = ctx.act_Z;
    ctx.cur_w_lag = ctx.act_w_lag;
    ctx.cur_lag_cur = ctx.act_lag_cur;
    ctx.cur_lag_prev = ctx.act_lag_prev;

    for (uint64_t b = 0; b < ctx.B; ++b) {
        memset(ctx.firm_mult, 0, ctx.G * sizeof(double));
        for (uint64_t g = 0; g < ctx.G; ++g) {
            uint64_t r = splitmix64_next(&seed);
            ctx.firm_mult[r % ctx.G] += 1.0;
        }
        if (!ctx.use_firm_gram) {
            for (uint64_t i = 0; i < ctx.N; ++i) ctx.w_obs[i] = ctx.firm_mult[ctx.obs_firm[i]];
        }
        double w_tot = 0.0;
        uint64_t n_act = 0;
        for (uint64_t r = 0; r < ctx.N_lag; ++r) {
            double wr = ctx.firm_mult[ctx.lag_firm[r]];
            if (wr == 0.0) continue;
            ctx.act_w_lag[n_act] = wr;
            w_tot += wr;
            ctx.act_Y_cur[n_act] = ctx.Y_cur[r];
            ctx.act_lag_cur[n_act] = ctx.lag_cur[r];
            ctx.act_lag_prev[n_act] = ctx.lag_prev[r];
            for (uint64_t j = 0; j < ctx.D; ++j) {
                uint64_t s = j * ctx.N_lag + r;
                uint64_t d = j * ctx.N_lag + n_act;
                ctx.act_X_cur[d] = ctx.X_cur[s];
                ctx.act_X_prev[d] = ctx.X_prev[s];
                ctx.act_Z[d] = ctx.Z[s];
            }
            ++n_act;
        }
        if (n_act < 4 || !(w_tot >= 4.0)) return 15;
        ctx.cur_n_lag = n_act;
        ctx.w_tot = w_tot;
        run_single_estimation(&ctx);
        memcpy(out_boot + b * ctx.D, ctx.beta_tmp, ctx.D * sizeof(double));
    }

    if (ctx.B >= 2) {
        for (uint64_t j = 0; j < ctx.D; ++j) {
            double s = 0.0;
            for (uint64_t b = 0; b < ctx.B; ++b) s += out_boot[b * ctx.D + j];
            double m = s / (double)ctx.B;
            double ss = 0.0;
            for (uint64_t b = 0; b < ctx.B; ++b) {
                double d = out_boot[b * ctx.D + j] - m;
                ss += d * d;
            }
            out_se[j] = sqrt(ss / (double)(ctx.B - 1));
        }
    }

    /* STOP COMPUTE-ONLY TIMER */
    uint64_t t_end = read_cntvct();
    oh[1] = t_end - t_start;
    oh[2] = cntfrq;

    int ofd = open(argv[2], O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (ofd < 0) return 4;
    size_t rem = out_len;
    const uint8_t *wp = out_buf;
    while (rem > 0) {
        ssize_t nw = write(ofd, wp, rem);
        if (nw <= 0) { close(ofd); return 5; }
        wp += nw;
        rem -= (size_t)nw;
    }
    close(ofd);

    printf("PRODFN_C_NEON Q_OBJ=%.9f TICKS=%llu FREQ=%llu\n",
           full_q_obj, (unsigned long long)oh[1], (unsigned long long)cntfrq);
    for (uint64_t j = 0; j < ctx.D; ++j) {
        printf("BETA_%llu=%.9f SE=%.9f\n", (unsigned long long)j, out_beta[j], out_se[j]);
    }
    return 0;
}
