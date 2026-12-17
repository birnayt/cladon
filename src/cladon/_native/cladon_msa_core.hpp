#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>
#include <numeric>
#include <limits>
#include <tuple>
#include <array>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace cladon {

// Portable IEEE-754 binary16 -> float32 helper (shared for memory-mapped FP16 embeddings)
static inline float msa_fp16_to_fp32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            f = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(float));
    return out;
}

static inline void read_unit_emb_row(
    const float* zp_f32, const uint16_t* zp_f16, int64_t row_idx, int D_emb, float* dst
) {
    float zn = 0.0f;
    if (zp_f32) {
        const float* z = zp_f32 + (size_t)row_idx * D_emb;
        for (int m = 0; m < D_emb; ++m) { float v = z[m]; dst[m] = v; zn += v * v; }
    } else {
        const uint16_t* z = zp_f16 + (size_t)row_idx * D_emb;
        for (int m = 0; m < D_emb; ++m) { float v = msa_fp16_to_fp32(z[m]); dst[m] = v; zn += v * v; }
    }
    float izn = 1.0f / std::sqrt(std::max(zn, 1e-8f));
    for (int m = 0; m < D_emb; ++m) dst[m] *= izn;
}

static inline float fast_logaddexp(float a, float b) {
    if (a < -1e20f) return b;
    if (b < -1e20f) return a;
    float mx = a > b ? a : b;
    float diff = std::fabs(a - b);
    if (diff > 20.0f) return mx;
    return mx + std::log1pf(std::exp(-diff));
}

static inline float logaddexp3(float a, float b, float c) {
    return fast_logaddexp(fast_logaddexp(a, b), c);
}

static inline float logaddexp5(float a, float b, float c, float d, float e) {
    return fast_logaddexp(logaddexp3(a, b, c), fast_logaddexp(d, e));
}

struct SparsePost {
    int L1 = 0, L2 = 0;
    std::vector<int> row_ptr;   // size L1 + 1
    std::vector<int> col_idx;
    std::vector<float> vals;
    float logZ = 0.0f;
    float mean_max_p = 0.0f;
    float exp_score_per_res = 0.0f;
    float boundary_mass = 0.0f;
};

struct PairHMMParams {
    // 2-component bi-affine gap probabilities (short micro-indels + long domain/loop insertions)
    float delta1 = 0.030f;
    float eps1   = 0.68f;
    float delta2 = 0.006f;
    float eps2   = 0.94f;
};

static inline PairHMMParams default_pair_hmm_params(bool is_dna) {
    return is_dna ? PairHMMParams{0.012f, 0.86f, 0.0020f, 0.96f}
                  : PairHMMParams{0.030f, 0.68f, 0.0060f, 0.94f};
}

// Continuous, strictly monotone, zero-tail-trim Karlin-Altschul Bayes-null scale solver
// over arbitrary off-diagonal sample vector vals (works identically for dense & banded scoring!).
static inline float solve_ka_beta_from_sample(const std::vector<double>& vals) {
    constexpr double BETA_LO = 0.15;
    constexpr double BETA_HI = 4.50;
    int n = (int)vals.size();
    if (n < 4) return 1.0f;

    double mx = vals[0];
    for (int k = 1; k < n; ++k) if (vals[k] > mx) mx = vals[k];

    auto eval_cgf = [&](double b) -> double {
        double shift = b * mx;
        double s0 = 0.0;
        for (int k = 0; k < n; ++k) s0 += std::exp(b * vals[k] - shift);
        return std::log(s0 / n) + shift;
    };

    if (eval_cgf(BETA_LO) >= 0.0) return (float)BETA_LO;
    if (eval_cgf(BETA_HI) <= 0.0) return (float)BETA_HI;

    double lo = BETA_LO, hi = BETA_HI;
    for (int it = 0; it < 36; ++it) {
        double mid = 0.5 * (lo + hi);
        if (eval_cgf(mid) < 0.0) lo = mid;
        else                     hi = mid;
        if (hi - lo < 1e-5) break;
    }
    return (float)(0.5 * (lo + hi));
}

// Exact empirical cumulant-generating function psi_0 = log((1/n) sum exp(vals[k]))
static inline double compute_psi0_from_sample(const std::vector<double>& vals) {
    int n = (int)vals.size();
    if (n <= 0) return 0.0;
    double mx = vals[0];
    for (int k = 1; k < n; ++k) if (vals[k] > mx) mx = vals[k];
    double s0 = 0.0;
    for (int k = 0; k < n; ++k) s0 += std::exp(vals[k] - mx);
    return mx + std::log(s0 / (double)n);
}

// Remove smooth non-constant 2D positional outer-product trends sum_{a,b=1..deg} c_{ab} P_a(i) P_b(j)
// from a full L1 x L2 score matrix S (preserving the matrix mean and sharp local diagonal matches).
static inline void legendre_detrend_score_matrix(float* S, int L1, int L2, int deg = 3) {
    if (L1 <= deg + 2 || L2 <= deg + 2) return;
    auto build_q = [](int L, int d, std::vector<double>& Q) {
        int K = d + 1;
        Q.resize((size_t)K * L);
        double inv = 2.0 / (double)(L - 1);
        for (int i = 0; i < L; ++i) {
            double x = (double)i * inv - 1.0;
            double xp = 1.0;
            for (int k = 0; k < K; ++k) { Q[(size_t)k * L + i] = xp; xp *= x; }
        }
        for (int k = 0; k < K; ++k) {
            for (int p = 0; p < k; ++p) {
                double dot = 0.0;
                for (int i = 0; i < L; ++i) dot += Q[(size_t)p * L + i] * Q[(size_t)k * L + i];
                for (int i = 0; i < L; ++i) Q[(size_t)k * L + i] -= dot * Q[(size_t)p * L + i];
            }
            double nrm = 0.0;
            for (int i = 0; i < L; ++i) nrm += Q[(size_t)k * L + i] * Q[(size_t)k * L + i];
            double inv_n = (nrm > 1e-12) ? (1.0 / std::sqrt(nrm)) : 0.0;
            for (int i = 0; i < L; ++i) Q[(size_t)k * L + i] *= inv_n;
        }
    };
    std::vector<double> Ql, Qr;
    build_q(L1, deg, Ql);
    build_q(L2, deg, Qr);
    // T[a, j] = sum_i Ql[a, i] * S[i, j] for a = 1..deg
    std::vector<double> T((size_t)deg * L2, 0.0);
    for (int i = 0; i < L1; ++i) {
        const float* srow = S + (size_t)i * L2;
        for (int a = 0; a < deg; ++a) {
            double qa = Ql[(size_t)(a + 1) * L1 + i];
            double* trow = T.data() + (size_t)a * L2;
            for (int j = 0; j < L2; ++j) trow[j] += qa * (double)srow[j];
        }
    }
    // C[a, b] = sum_j T[a, j] * Qr[b, j] for a, b = 1..deg
    double C[8][8] = {{0}};
    for (int a = 0; a < deg; ++a) {
        const double* trow = T.data() + (size_t)a * L2;
        for (int b = 0; b < deg; ++b) {
            double s = 0.0;
            const double* qbr = Qr.data() + (size_t)(b + 1) * L2;
            for (int j = 0; j < L2; ++j) s += trow[j] * qbr[j];
            C[a][b] = s;
        }
    }
    // R[a, j] = sum_b C[a, b] * Qr[b, j]
    std::vector<double> R((size_t)deg * L2, 0.0);
    for (int a = 0; a < deg; ++a) {
        double* rrow = R.data() + (size_t)a * L2;
        for (int b = 0; b < deg; ++b) {
            double cab = C[a][b];
            const double* qbr = Qr.data() + (size_t)(b + 1) * L2;
            for (int j = 0; j < L2; ++j) rrow[j] += cab * qbr[j];
        }
    }
    for (int i = 0; i < L1; ++i) {
        float* srow = S + (size_t)i * L2;
        for (int a = 0; a < deg; ++a) {
            double qa = Ql[(size_t)(a + 1) * L1 + i];
            const double* rrow = R.data() + (size_t)a * L2;
            for (int j = 0; j < L2; ++j) srow[j] -= (float)(qa * rrow[j]);
        }
    }
}

// Divergence-independent cached channel matrices (unshifted EBA and PSSM) for full pairs (L1*L2 <= 4M).
struct SharedEdgeChannels {
    int L1 = 0, L2 = 0;
    std::vector<float> s_emb;   // [L1 * L2] unshifted 0.5*(z_row + z_col), or empty
    std::vector<float> s_pssm;  // [L1 * L2] log Soding co-emission, or empty
};

// LG stationary frequencies for Soding (2005) PSSM co-emission kernel
static constexpr float INV_PI_LG[20] = {
    1.0f/0.079066f, 1.0f/0.012937f, 1.0f/0.053052f, 1.0f/0.071586f, 1.0f/0.042302f,
    1.0f/0.057337f, 1.0f/0.022355f, 1.0f/0.062157f, 1.0f/0.064600f, 1.0f/0.099081f,
    1.0f/0.022951f, 1.0f/0.041977f, 1.0f/0.044040f, 1.0f/0.040767f, 1.0f/0.055941f,
    1.0f/0.061197f, 1.0f/0.053287f, 1.0f/0.069147f, 1.0f/0.012066f, 1.0f/0.034155f
};

// Compact banded score matrix: for each row i in 0..L1-1, stores scores for j in [jlo[i], jhi[i]] (inclusive, 0-based!)
struct BandedScores {
    int L1 = 0, L2 = 0;
    bool is_full = true;
    std::vector<int> jlo;       // size L1
    std::vector<int> jhi;       // size L1
    std::vector<size_t> row_off;// size L1 + 1
    std::vector<float> vals;
    float beta_ka = 1.0f;
    float psi0 = 0.0f;

    inline const float* row_ptr(int i) const { return vals.data() + row_off[i]; }
    inline float get(int i, int j) const {
        return vals[row_off[i] + (size_t)(j - jlo[i])];
    }
};

// Fast O(L) deterministic diagonal-envelope estimator via exact k-mer voting (step=1, k=11 DNA / k=5 AA).
// Returns [min_shift, max_shift] covering all supported anchor diagonals (handles prefixes, suffixes, AND large internal indels on Attempt #1!).
static std::pair<int, int> estimate_long_diag_envelope(const uint8_t* aa1, int L1, const uint8_t* aa2, int L2, int A_dim, bool rev_seq2 = false) {
    int k = (A_dim == 4) ? 11 : 5;
    if (L1 < k || L2 < k) return {0, L2 - L1};
    const int HSIZE = 65536;
    std::vector<int> first_pos(HSIZE, -1);
    std::vector<uint8_t> count_h(HSIZE, 0);
    auto hash_k = [&](const uint8_t* p) -> uint32_t {
        uint32_t h = 2166136261u;
        for (int d = 0; d < k; ++d) {
            if (p[d] >= A_dim) return UINT32_MAX;
            h = (h ^ (uint32_t)p[d]) * 16777619u;
        }
        return h & (HSIZE - 1);
    };
    int step1 = (L1 > 65536) ? (L1 / 32768) : 1;
    for (int i = 0; i + k <= L1; i += step1) {
        uint32_t h = hash_k(aa1 + i);
        if (h == UINT32_MAX) continue;
        if (count_h[h] < 2) count_h[h]++;
        if (count_h[h] == 1) first_pos[h] = i;
        else first_pos[h] = -2;
    }
    int max_span = L1 + L2 + 128;
    int n_bins = (max_span / 64) + 2;
    std::vector<int> votes(n_bins, 0);
    int step2 = (L2 > 65536) ? (L2 / 32768) : 1;
    int best_v = 0, best_b = -1;
    for (int j = 0; j + k <= L2; j += step2) {
        uint32_t h;
        if (!rev_seq2) {
            h = hash_k(aa2 + j);
        } else {
            uint8_t kbuf[16];
            for (int d = 0; d < k; ++d) kbuf[d] = aa2[L2 - 1 - (j + d)];
            h = hash_k(kbuf);
        }
        if (h == UINT32_MAX) continue;
        int i = first_pos[h];
        if (i >= 0) {
            int shift = (j - i) + L1;
            int b = std::clamp(shift / 64, 0, n_bins - 1);
            if (++votes[b] > best_v) { best_v = votes[b]; best_b = b; }
        }
    }
    if (best_v < 3) {
        int a = std::min(0, L2 - L1), b = std::max(0, L2 - L1);
        return {a, b};
    }
    // Include all diagonal bins with strong anchor support (>= max(4, best_v / 6)) so multi-segment indels
    // (e.g. a 2,000-nt internal deletion creating two strong diagonals) are BOTH inside the band immediately!
    int thresh = std::max(4, best_v / 6);
    int b_lo = best_b, b_hi = best_b;
    for (int b = 0; b < n_bins; ++b) {
        if (votes[b] >= thresh) {
            if (b < b_lo) b_lo = b;
            if (b > b_hi) b_hi = b;
        }
    }
    int s_lo = b_lo * 64 - L1;
    int s_hi = b_hi * 64 - L1 + 64;
    return {s_lo, s_hi};
}

// Precompute divergence-independent unshifted EBA embedding and PSSM channels once for full pairs (L1*L2 <= 4M).
static void build_shared_edge_channels(
    int L1, int L2,
    const float* zp_f32_1, const float* zp_f32_2,
    const uint16_t* zp_f16_1, const uint16_t* zp_f16_2,
    const float* qp_1, const float* qp_2,
    int A_dim, int D_emb,
    bool want_emb, bool want_pssm,
    bool rev_seq2,
    SharedEdgeChannels& out
) {
    out.L1 = L1; out.L2 = L2;
    out.s_emb.clear(); out.s_pssm.clear();
    if (L1 <= 0 || L2 <= 0) return;
    auto idx2 = [&](int j) -> int { return rev_seq2 ? (L2 - 1 - j) : j; };

    bool has_emb = (want_emb && D_emb > 0 && ((zp_f32_1 && zp_f32_2) || (zp_f16_1 && zp_f16_2)));
    if (has_emb) {
        std::vector<float> E1((size_t)L1 * D_emb), E2((size_t)L2 * D_emb);
        for (int i = 0; i < L1; ++i) read_unit_emb_row(zp_f32_1, zp_f16_1, i, D_emb, E1.data() + (size_t)i * D_emb);
        for (int j = 0; j < L2; ++j) read_unit_emb_row(zp_f32_2, zp_f16_2, idx2(j), D_emb, E2.data() + (size_t)j * D_emb);
        out.s_emb.resize((size_t)L1 * L2);
        std::vector<float> rmu(L1), rinv(L1), cmu(L2), cinv(L2);
        std::vector<double> csum(L2, 0.0), csum2(L2, 0.0);
        int i = 0;
        for (; i + 3 < L1; i += 4) {
            const float* a0 = E1.data() + (size_t)(i + 0) * D_emb;
            const float* a1 = E1.data() + (size_t)(i + 1) * D_emb;
            const float* a2 = E1.data() + (size_t)(i + 2) * D_emb;
            const float* a3 = E1.data() + (size_t)(i + 3) * D_emb;
            float* c0 = out.s_emb.data() + (size_t)(i + 0) * L2;
            float* c1 = out.s_emb.data() + (size_t)(i + 1) * L2;
            float* c2 = out.s_emb.data() + (size_t)(i + 2) * L2;
            float* c3 = out.s_emb.data() + (size_t)(i + 3) * L2;
            double rs0=0, r20=0, rs1=0, r21=0, rs2=0, r22=0, rs3=0, r23=0;
            for (int j = 0; j < L2; ++j) {
                const float* b = E2.data() + (size_t)j * D_emb;
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                #pragma omp simd reduction(+:d0,d1,d2,d3)
                for (int d = 0; d < D_emb; ++d) {
                    float bv = b[d];
                    d0 += a0[d] * bv; d1 += a1[d] * bv; d2 += a2[d] * bv; d3 += a3[d] * bv;
                }
                c0[j] = d0; c1[j] = d1; c2[j] = d2; c3[j] = d3;
                double v0=d0, v1=d1, v2=d2, v3=d3;
                rs0 += v0; r20 += v0 * v0; rs1 += v1; r21 += v1 * v1;
                rs2 += v2; r22 += v2 * v2; rs3 += v3; r23 += v3 * v3;
                csum[j] += v0 + v1 + v2 + v3;
                csum2[j] += v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
            }
            double m0 = rs0 / L2; rmu[i+0] = (float)m0; rinv[i+0] = (float)(1.0 / std::sqrt(std::max(1e-6, r20 / L2 - m0 * m0)));
            double m1 = rs1 / L2; rmu[i+1] = (float)m1; rinv[i+1] = (float)(1.0 / std::sqrt(std::max(1e-6, r21 / L2 - m1 * m1)));
            double m2 = rs2 / L2; rmu[i+2] = (float)m2; rinv[i+2] = (float)(1.0 / std::sqrt(std::max(1e-6, r22 / L2 - m2 * m2)));
            double m3 = rs3 / L2; rmu[i+3] = (float)m3; rinv[i+3] = (float)(1.0 / std::sqrt(std::max(1e-6, r23 / L2 - m3 * m3)));
        }
        for (; i < L1; ++i) {
            const float* e1 = E1.data() + (size_t)i * D_emb;
            float* crow = out.s_emb.data() + (size_t)i * L2;
            double rs = 0.0, rs2 = 0.0;
            for (int j = 0; j < L2; ++j) {
                const float* e2 = E2.data() + (size_t)j * D_emb;
                float dot = 0.0f;
                #pragma omp simd reduction(+:dot)
                for (int d = 0; d < D_emb; ++d) dot += e1[d] * e2[d];
                crow[j] = dot;
                double v = (double)dot;
                rs += v; rs2 += v * v;
                csum[j] += v; csum2[j] += v * v;
            }
            double m = rs / L2;
            rmu[i] = (float)m; rinv[i] = (float)(1.0 / std::sqrt(std::max(1e-6, rs2 / L2 - m * m)));
        }
        for (int j = 0; j < L2; ++j) {
            double m = csum[j] / L1;
            cmu[j] = (float)m; cinv[j] = (float)(1.0 / std::sqrt(std::max(1e-6, csum2[j] / L1 - m * m)));
        }
        for (int r = 0; r < L1; ++r) {
            float* crow = out.s_emb.data() + (size_t)r * L2;
            float m1 = rmu[r], iv1 = rinv[r];
            for (int j = 0; j < L2; ++j) {
                float c = crow[j];
                crow[j] = 0.5f * ((c - m1) * iv1 + (c - cmu[j]) * cinv[j]);
            }
        }
    }

    if (want_pssm && qp_1 && qp_2 && A_dim == 20) {
        std::vector<float> Vp((size_t)L2 * 20);
        for (int j = 0; j < L2; ++j) {
            const float* qj = qp_2 + (size_t)idx2(j) * 20;
            float* vj = Vp.data() + (size_t)j * 20;
            for (int a = 0; a < 20; ++a) vj[a] = qj[a] * INV_PI_LG[a];
        }
        out.s_pssm.resize((size_t)L1 * L2);
        for (int i = 0; i < L1; ++i) {
            const float* qpi = qp_1 + (size_t)i * 20;
            float* prow = out.s_pssm.data() + (size_t)i * L2;
            for (int j = 0; j < L2; ++j) {
                const float* vj = Vp.data() + (size_t)j * 20;
                float d = 0.0f;
                #pragma omp simd reduction(+:d)
                for (int a = 0; a < 20; ++a) d += qpi[a] * vj[a];
                prow[j] = std::log(std::max(d, 1e-12f));
            }
        }
    }
}

// Compute multi-channel log-odds strictly inside [jlo[i], jhi[i]] (or full matrix when band_half_w <= 0).
// Supports BOTH FP32 and FP16 memory-mapped embeddings AND zero-copy reversed seq2 feature rows!
static void compute_multichannel_scores_banded(
    int L1, int L2,
    const uint8_t* aa1, const uint8_t* aa2,
    const float* q3_1, const float* q3_2,
    const float* zp_f32_1, const float* zp_f32_2,
    const uint16_t* zp_f16_1, const uint16_t* zp_f16_2,
    const float* qp_1, const float* qp_2,
    const float* M_seq, int A_dim,
    const float* M_3di,
    int D_emb,
    float w_seq, float w_3di, float w_emb, float w_pssm,
    bool calibrate_ka,
    bool rev_seq2,
    int band_half_w, // <= 0 => full exact L1*L2; > 0 => banded around optimal diagonal!
    int diag_lo, int diag_hi,
    BandedScores& out,
    const SharedEdgeChannels* shared = nullptr,
    bool use_exp_tilt = true
) {
    out.L1 = L1; out.L2 = L2;
    out.jlo.resize(L1); out.jhi.resize(L1); out.row_off.assign(L1 + 1, 0);
    out.beta_ka = 1.0f;
    out.psi0 = 0.0f;
    if (L1 <= 0 || L2 <= 0) { out.vals.clear(); out.is_full = true; return; }

    bool full = (band_half_w <= 0 || band_half_w >= std::max(L1, L2));
    out.is_full = full;
    for (int i = 0; i < L1; ++i) {
        if (full) {
            out.jlo[i] = 0; out.jhi[i] = L2 - 1;
        } else {
            int c_lo = std::clamp(i + diag_lo, 0, L2 - 1);
            int c_hi = std::clamp(i + diag_hi, 0, L2 - 1);
            int lo = std::min(c_lo, c_hi) - band_half_w;
            int hi = std::max(c_lo, c_hi) + band_half_w;
            out.jlo[i] = std::clamp(lo, 0, L2 - 1);
            out.jhi[i] = std::clamp(hi, out.jlo[i], L2 - 1);
        }
        out.row_off[i + 1] = out.row_off[i] + (size_t)(out.jhi[i] - out.jlo[i] + 1);
    }
    // Ensure (0,0) and (L1-1, L2-1) are reachable
    if (!full) {
        out.jlo[0] = 0;
        out.jhi[L1 - 1] = L2 - 1;
        out.row_off[0] = 0;
        for (int i = 0; i < L1; ++i) {
            out.row_off[i + 1] = out.row_off[i] + (size_t)(out.jhi[i] - out.jlo[i] + 1);
        }
    }
    out.vals.assign(out.row_off[L1], 0.0f);

    std::vector<float> logM_seq((size_t)A_dim * A_dim);
    for (int i = 0; i < A_dim * A_dim; ++i) logM_seq[i] = std::log(std::max(M_seq[i], 1e-12f));

    auto idx2 = [&](int j) -> int { return rev_seq2 ? (L2 - 1 - j) : j; };

    std::vector<float> V3;
    if (w_3di > 0.0f && q3_1 && q3_2 && M_3di) {
        V3.resize((size_t)L2 * 20);
        for (int j = 0; j < L2; ++j) {
            const float* qj = q3_2 + (size_t)idx2(j) * 20;
            float* vj = V3.data() + (size_t)j * 20;
            for (int s = 0; s < 20; ++s) {
                const float* mr = M_3di + (size_t)s * 20;
                float acc = 0.0f;
                for (int k = 0; k < 20; ++k) acc += mr[k] * qj[k];
                vj[s] = acc;
            }
        }
    }

    bool use_shared_emb = (shared != nullptr && full && !shared->s_emb.empty() && shared->L1 == L1 && shared->L2 == L2);
    bool use_shared_pssm = (shared != nullptr && full && !shared->s_pssm.empty() && shared->L1 == L1 && shared->L2 == L2);
    const float emb_shift = use_exp_tilt ? 0.0f : -0.5f;

    std::vector<float> Vp;
    if (w_pssm > 0.0f && !use_shared_pssm && qp_1 && qp_2 && A_dim == 20) {
        Vp.resize((size_t)L2 * 20);
        for (int j = 0; j < L2; ++j) {
            const float* qj = qp_2 + (size_t)idx2(j) * 20;
            float* vj = Vp.data() + (size_t)j * 20;
            for (int a = 0; a < 20; ++a) vj[a] = qj[a] * INV_PI_LG[a];
        }
    }

    bool has_emb = (w_emb > 0.0f && D_emb > 0 && (use_shared_emb || (zp_f32_1 && zp_f32_2) || (zp_f16_1 && zp_f16_2)));
    std::vector<float> E1, E2, rmu, rinv, cmu, cinv;
    if (use_shared_emb) {
        for (size_t idx = 0; idx < (size_t)L1 * L2; ++idx) {
            out.vals[idx] = w_emb * (shared->s_emb[idx] + emb_shift);
        }
    } else if (has_emb) {
        E1.resize((size_t)L1 * D_emb);
        E2.resize((size_t)L2 * D_emb);
        for (int i = 0; i < L1; ++i) read_unit_emb_row(zp_f32_1, zp_f16_1, i, D_emb, E1.data() + (size_t)i * D_emb);
        for (int j = 0; j < L2; ++j) read_unit_emb_row(zp_f32_2, zp_f16_2, idx2(j), D_emb, E2.data() + (size_t)j * D_emb);

        rmu.resize(L1); rinv.resize(L1); cmu.resize(L2); cinv.resize(L2);
        if (full) {
            // Exact bidirectional row/column Z-score over full matrix
            std::vector<float> C_tmp((size_t)L1 * L2);
            std::vector<double> csum(L2, 0.0), csum2(L2, 0.0);
            int i = 0;
            for (; i + 3 < L1; i += 4) {
                const float* a0 = E1.data() + (size_t)(i + 0) * D_emb;
                const float* a1 = E1.data() + (size_t)(i + 1) * D_emb;
                const float* a2 = E1.data() + (size_t)(i + 2) * D_emb;
                const float* a3 = E1.data() + (size_t)(i + 3) * D_emb;
                float* c0 = C_tmp.data() + (size_t)(i + 0) * L2;
                float* c1 = C_tmp.data() + (size_t)(i + 1) * L2;
                float* c2 = C_tmp.data() + (size_t)(i + 2) * L2;
                float* c3 = C_tmp.data() + (size_t)(i + 3) * L2;
                double rs0=0, r20=0, rs1=0, r21=0, rs2=0, r22=0, rs3=0, r23=0;
                for (int j = 0; j < L2; ++j) {
                    const float* b = E2.data() + (size_t)j * D_emb;
                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                    #pragma omp simd reduction(+:d0,d1,d2,d3)
                    for (int d = 0; d < D_emb; ++d) {
                        float bv = b[d];
                        d0 += a0[d] * bv; d1 += a1[d] * bv; d2 += a2[d] * bv; d3 += a3[d] * bv;
                    }
                    c0[j] = d0; c1[j] = d1; c2[j] = d2; c3[j] = d3;
                    double v0=d0, v1=d1, v2=d2, v3=d3;
                    rs0 += v0; r20 += v0 * v0; rs1 += v1; r21 += v1 * v1;
                    rs2 += v2; r22 += v2 * v2; rs3 += v3; r23 += v3 * v3;
                    csum[j] += v0 + v1 + v2 + v3;
                    csum2[j] += v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
                }
                double m0 = rs0 / L2; rmu[i+0] = (float)m0; rinv[i+0] = (float)(1.0 / std::sqrt(std::max(1e-6, r20 / L2 - m0 * m0)));
                double m1 = rs1 / L2; rmu[i+1] = (float)m1; rinv[i+1] = (float)(1.0 / std::sqrt(std::max(1e-6, r21 / L2 - m1 * m1)));
                double m2 = rs2 / L2; rmu[i+2] = (float)m2; rinv[i+2] = (float)(1.0 / std::sqrt(std::max(1e-6, r22 / L2 - m2 * m2)));
                double m3 = rs3 / L2; rmu[i+3] = (float)m3; rinv[i+3] = (float)(1.0 / std::sqrt(std::max(1e-6, r23 / L2 - m3 * m3)));
            }
            for (; i < L1; ++i) {
                const float* e1 = E1.data() + (size_t)i * D_emb;
                float* crow = C_tmp.data() + (size_t)i * L2;
                double rs = 0.0, rs2 = 0.0;
                for (int j = 0; j < L2; ++j) {
                    const float* e2 = E2.data() + (size_t)j * D_emb;
                    float dot = 0.0f;
                    #pragma omp simd reduction(+:dot)
                    for (int d = 0; d < D_emb; ++d) dot += e1[d] * e2[d];
                    crow[j] = dot;
                    double v = (double)dot;
                    rs += v; rs2 += v * v;
                    csum[j] += v; csum2[j] += v * v;
                }
                double m = rs / L2;
                double var = std::max(1e-6, rs2 / L2 - m * m);
                rmu[i] = (float)m; rinv[i] = (float)(1.0 / std::sqrt(var));
            }
            for (int j = 0; j < L2; ++j) {
                double m = csum[j] / L1;
                double var = std::max(1e-6, csum2[j] / L1 - m * m);
                cmu[j] = (float)m; cinv[j] = (float)(1.0 / std::sqrt(var));
            }
            for (int i = 0; i < L1; ++i) {
                float* srow = out.vals.data() + out.row_off[i];
                const float* crow = C_tmp.data() + (size_t)i * L2;
                float m1 = rmu[i], iv1 = rinv[i];
                for (int j = 0; j < L2; ++j) {
                    float c = crow[j];
                    srow[j] = w_emb * (0.5f * ((c - m1) * iv1 + (c - cmu[j]) * cinv[j]) + emb_shift);
                }
            }
        } else {
            // O(L * 64) background row/col mean & std via deterministic strided 64-point reference sample!
            // Zero L1*L2 memory allocation even for 35k aa proteins!
            int s2 = std::max(1, L2 / 64), s1 = std::max(1, L1 / 64);
            std::vector<int> jsamp, isamp;
            for (int j = 0; j < L2; j += s2) jsamp.push_back(j);
            for (int i = 0; i < L1; i += s1) isamp.push_back(i);
            for (int i = 0; i < L1; ++i) {
                const float* e1 = E1.data() + (size_t)i * D_emb;
                double rs = 0.0, rs2 = 0.0;
                for (int j : jsamp) {
                    const float* e2 = E2.data() + (size_t)j * D_emb;
                    float dot = 0.0f;
                    #pragma omp simd reduction(+:dot)
                    for (int d = 0; d < D_emb; ++d) dot += e1[d] * e2[d];
                    rs += dot; rs2 += (double)dot * dot;
                }
                double m = rs / jsamp.size();
                rmu[i] = (float)m; rinv[i] = (float)(1.0 / std::sqrt(std::max(1e-6, rs2 / jsamp.size() - m * m)));
            }
            for (int j = 0; j < L2; ++j) {
                const float* e2 = E2.data() + (size_t)j * D_emb;
                double cs = 0.0, cs2 = 0.0;
                for (int i : isamp) {
                    const float* e1 = E1.data() + (size_t)i * D_emb;
                    float dot = 0.0f;
                    #pragma omp simd reduction(+:dot)
                    for (int d = 0; d < D_emb; ++d) dot += e1[d] * e2[d];
                    cs += dot; cs2 += (double)dot * dot;
                }
                double m = cs / isamp.size();
                cmu[j] = (float)m; cinv[j] = (float)(1.0 / std::sqrt(std::max(1e-6, cs2 / isamp.size() - m * m)));
            }
            // Populate EBA strictly inside band [jlo[i], jhi[i]]
            for (int i = 0; i < L1; ++i) {
                const float* e1 = E1.data() + (size_t)i * D_emb;
                float* srow = out.vals.data() + out.row_off[i];
                float m1 = rmu[i], iv1 = rinv[i];
                int lo = out.jlo[i], hi = out.jhi[i];
                for (int j = lo; j <= hi; ++j) {
                    const float* e2 = E2.data() + (size_t)j * D_emb;
                    float dot = 0.0f;
                    #pragma omp simd reduction(+:dot)
                    for (int d = 0; d < D_emb; ++d) dot += e1[d] * e2[d];
                    srow[j - lo] = w_emb * (0.5f * ((dot - m1) * iv1 + (dot - cmu[j]) * cinv[j]) + emb_shift);
                }
            }
        }
    }

    // Add discrete sequence + 3Di + PSSM log-odds inside [jlo[i], jhi[i]]
    auto score_pair_channels = [&](int i, int j) -> float {
        float sc = 0.0f;
        int a1 = aa1[i], a2 = aa2[idx2(j)];
        if (w_seq > 0.0f && a1 < A_dim && a2 < A_dim) sc += w_seq * logM_seq[(size_t)a1 * A_dim + a2];
        if (!V3.empty()) {
            const float* q3i = q3_1 + (size_t)i * 20;
            const float* vj = V3.data() + (size_t)j * 20;
            float d = 0.0f;
            #pragma omp simd reduction(+:d)
            for (int s = 0; s < 20; ++s) d += q3i[s] * vj[s];
            sc += w_3di * std::log(std::max(d, 1e-12f));
        }
        if (use_shared_pssm) {
            sc += w_pssm * shared->s_pssm[(size_t)i * L2 + j];
        } else if (!Vp.empty()) {
            const float* qpi = qp_1 + (size_t)i * 20;
            const float* vj = Vp.data() + (size_t)j * 20;
            float d = 0.0f;
            #pragma omp simd reduction(+:d)
            for (int a = 0; a < 20; ++a) d += qpi[a] * vj[a];
            sc += w_pssm * std::log(std::max(d, 1e-12f));
        }
        return sc;
    };

    for (int i = 0; i < L1; ++i) {
        float* srow = out.vals.data() + out.row_off[i];
        int lo = out.jlo[i], hi = out.jhi[i];
        for (int j = lo; j <= hi; ++j) {
            srow[j - lo] += score_pair_channels(i, j);
        }
    }

    if (calibrate_ka) {
        int step1 = std::max(1, L1 / 64), step2 = std::max(1, L2 / 64);
        std::vector<double> ka_samp;
        ka_samp.reserve(4096);
        for (int i = 0; i < L1; i += step1) {
            for (int j = 0; j < L2; j += step2) {
                if (L1 > 20 && L2 > 20 && std::fabs((double)i / L1 - (double)j / L2) < 0.08) continue;
                if (full) {
                    ka_samp.push_back((double)out.vals[(size_t)i * L2 + j]);
                } else {
                    float sc = score_pair_channels(i, j);
                    if (has_emb) {
                        const float* e1 = E1.data() + (size_t)i * D_emb;
                        const float* e2 = E2.data() + (size_t)j * D_emb;
                        float dot = 0.0f;
                        #pragma omp simd reduction(+:dot)
                        for (int d = 0; d < D_emb; ++d) dot += e1[d] * e2[d];
                        sc += w_emb * (0.5f * ((dot - rmu[i]) * rinv[i] + (dot - cmu[j]) * cinv[j]) + emb_shift);
                    }
                    ka_samp.push_back((double)sc);
                }
            }
        }
        if (calibrate_ka) {
            if (use_exp_tilt) {
                // Exact exponential-tilted log-likelihood ratio: ell = w^T s - psi_0(w, t) => E_off[exp(ell)] == 1 identically.
                double psi0 = compute_psi0_from_sample(ka_samp);
                out.beta_ka = 1.0f;
                out.psi0 = (float)psi0;
                float p0f = (float)psi0;
                for (size_t idx = 0; idx < out.vals.size(); ++idx) out.vals[idx] -= p0f;
            } else {
                float beta = solve_ka_beta_from_sample(ka_samp);
                out.beta_ka = beta;
                for (size_t idx = 0; idx < out.vals.size(); ++idx) out.vals[idx] *= beta;
            }
        }
    }
}

struct PairEMCounts {
    double m_to_m = 0.0;
    double m_to_g1 = 0.0;
    double g1_to_g1 = 0.0;
    double g1_to_m = 0.0;
    double m_to_g2 = 0.0;
    double g2_to_g2 = 0.0;
    double g2_to_m = 0.0;
};

// Checkpointed Linear-Memory Banded 5-State Bi-Affine Pair-HMM Forward-Backward!
// - Stores only ceil(L1 / strip) checkpoint rows of width (jhi - jlo + 2) => O(sqrt(L1) * W) RAM!
// - Even for L = 30,000 nt, uses < 15 MB per thread (vs 21.6 GB previously — >1,400x reduction!)
// - Exact bit-equivalent posteriors to dense Forward-Backward when S.is_full == true!
// - Measures exact max interior band boundary posterior mass (`sp.boundary_mass`) for real adaptive band doubling!
static SparsePost run_biaffine_pair_hmm_checkpointed(
    const BandedScores& S,
    const PairHMMParams& prm,
    float prune_eta = 1e-3f,
    PairEMCounts* em_out = nullptr
) {
    SparsePost sp;
    const int L1 = S.L1, L2 = S.L2;
    sp.L1 = L1; sp.L2 = L2;
    sp.row_ptr.assign(L1 + 1, 0);
    if (L1 <= 0 || L2 <= 0) return sp;

    static constexpr float NEG_INF = -1e30f;
    float d1 = std::clamp(prm.delta1, 1e-5f, 0.24f);
    float d2 = std::clamp(prm.delta2, 1e-6f, 0.12f);
    float e1 = std::clamp(prm.eps1, 0.02f, 0.985f);
    float e2 = std::clamp(prm.eps2, 0.50f, 0.995f);

    float ld1 = std::log(d1);
    float ld2 = std::log(d2);
    float log_e1 = std::log(e1);
    float log_1me1 = std::log(1.0f - e1);
    float log_e2 = std::log(e2);
    float log_1me2 = std::log(1.0f - e2);
    float log_mm = std::log(std::max(0.05f, 1.0f - 2.0f * (d1 + d2)));

    // Helper: row i in [1..L1] covers 1-based columns j in [jlo_1(i), jhi_1(i)]
    auto jlo1 = [&](int i) -> int { return S.jlo[i - 1] + 1; };
    auto jhi1 = [&](int i) -> int { return S.jhi[i - 1] + 1; };

    struct FwdRow {
        int j0 = 0; // 1-based start column stored (includes jlo1(i) - 1 sentinel!)
        int len = 0;
        std::vector<float> M, I1, D1, I2, D2;
        void init(int start_j, int end_j) {
            j0 = start_j;
            len = std::max(0, end_j - start_j + 1);
            M.assign(len, NEG_INF); I1.assign(len, NEG_INF); D1.assign(len, NEG_INF);
            I2.assign(len, NEG_INF); D2.assign(len, NEG_INF);
        }
        inline float getM(int j) const { int k = j - j0; return (k >= 0 && k < len) ? M[k] : NEG_INF; }
        inline float getI1(int j) const { int k = j - j0; return (k >= 0 && k < len) ? I1[k] : NEG_INF; }
        inline float getD1(int j) const { int k = j - j0; return (k >= 0 && k < len) ? D1[k] : NEG_INF; }
        inline float getI2(int j) const { int k = j - j0; return (k >= 0 && k < len) ? I2[k] : NEG_INF; }
        inline float getD2(int j) const { int k = j - j0; return (k >= 0 && k < len) ? D2[k] : NEG_INF; }
    };

    auto make_row0 = [&]() -> FwdRow {
        FwdRow r0;
        int end0 = S.is_full ? L2 : std::min(L2, jhi1(1));
        r0.init(0, end0);
        r0.M[0] = 0.0f;
        for (int j = 1; j <= end0; ++j) {
            r0.D1[j] = ld1 + log_e1 * (j - 1);
            r0.D2[j] = ld2 + log_e2 * (j - 1);
        }
        return r0;
    };

    auto step_fwd = [&](int i, const FwdRow& prev, FwdRow& cur) {
        int lo = jlo1(i), hi = jhi1(i);
        int start_c = (lo == 1) ? 0 : lo;
        cur.init(start_c, hi);
        if (start_c == 0) {
            cur.I1[0] = ld1 + log_e1 * (i - 1);
            cur.I2[0] = ld2 + log_e2 * (i - 1);
        }
        const float* srow = S.row_ptr(i - 1);
        int s_base = S.jlo[i - 1];
        for (int j = lo; j <= hi; ++j) {
            int k = j - cur.j0;
            float from_m  = prev.getM(j - 1)  + log_mm;
            float from_i1 = prev.getI1(j - 1) + log_1me1;
            float from_d1 = prev.getD1(j - 1) + log_1me1;
            float from_i2 = prev.getI2(j - 1) + log_1me2;
            float from_d2 = prev.getD2(j - 1) + log_1me2;
            cur.M[k] = srow[(j - 1) - s_base] + logaddexp5(from_m, from_i1, from_d1, from_i2, from_d2);

            cur.I1[k] = fast_logaddexp(prev.getM(j) + ld1, prev.getI1(j) + log_e1);
            cur.I2[k] = fast_logaddexp(prev.getM(j) + ld2, prev.getI2(j) + log_e2);

            float leftM = (k > 0) ? cur.M[k - 1] : NEG_INF;
            float leftD1 = (k > 0) ? cur.D1[k - 1] : NEG_INF;
            float leftD2 = (k > 0) ? cur.D2[k - 1] : NEG_INF;
            cur.D1[k] = fast_logaddexp(leftM + ld1, leftD1 + log_e1);
            cur.D2[k] = fast_logaddexp(leftM + ld2, leftD2 + log_e2);
        }
    };

    // Strip size = ceil(sqrt(L1)) => total stored forward rows <= 2 * sqrt(L1)!
    const int strip = std::max(1, (int)std::ceil(std::sqrt((double)L1)));
    const int n_ckpts = (L1 / strip) + 1;
    std::vector<FwdRow> ckpts(n_ckpts);

    // Pass 1: Forward pass saving only checkpoint rows (0, strip, 2*strip, ...)
    FwdRow prev = make_row0();
    ckpts[0] = prev;
    FwdRow cur;
    for (int i = 1; i <= L1; ++i) {
        step_fwd(i, prev, cur);
        if (i % strip == 0) ckpts[i / strip] = cur;
        std::swap(prev, cur);
    }
    // `prev` now holds exact row i = L1!
    float logZ = logaddexp5(prev.getM(L2), prev.getI1(L2), prev.getD1(L2), prev.getI2(L2), prev.getD2(L2));

    // Pass 2: Backward pass strip-by-strip (recomputing forward within each strip of <= sqrt(L1) rows!)
    const int W = L2 + 1;
    std::vector<float> bM_nxt(W, NEG_INF), bI1_nxt(W, NEG_INF), bD1_nxt(W, NEG_INF), bI2_nxt(W, NEG_INF), bD2_nxt(W, NEG_INF);
    std::vector<float> bM_cur(W, NEG_INF), bI1_cur(W, NEG_INF), bD1_cur(W, NEG_INF), bI2_cur(W, NEG_INF), bD2_cur(W, NEG_INF);

    bM_nxt[L2] = bI1_nxt[L2] = bD1_nxt[L2] = bI2_nxt[L2] = bD2_nxt[L2] = 0.0f;
    for (int j = L2 - 1; j >= jlo1(L1) - 1; --j) {
        bM_nxt[j]  = fast_logaddexp(ld1 + bD1_nxt[j + 1], ld2 + bD2_nxt[j + 1]);
        bD1_nxt[j] = log_e1 + bD1_nxt[j + 1];
        bD2_nxt[j] = log_e2 + bD2_nxt[j + 1];
    }

    std::vector<std::vector<std::pair<int, float>>> row_entries(L1);
    double sum_max_p = 0.0, sum_exp_s = 0.0;
    float max_bdy_mass = 0.0f;
    double c_mm = 0, c_mg1 = 0, c_g1g1 = 0, c_g1m = 0, c_mg2 = 0, c_g2g2 = 0, c_g2m = 0;

    std::vector<FwdRow> strip_rows;
    int last_strip_start = ((L1 - 1) / strip) * strip;
    for (int st = last_strip_start; st >= 0; st -= strip) {
        int en = std::min(L1, st + strip);
        int cnt = en - st; // rows st+1 .. en
        strip_rows.resize(cnt);
        const FwdRow* p_row = &ckpts[st / strip];
        for (int k = 0; k < cnt; ++k) {
            step_fwd(st + 1 + k, *p_row, strip_rows[k]);
            p_row = &strip_rows[k];
        }

        for (int i = en; i >= st + 1; --i) {
            const FwdRow& frow = strip_rows[i - (st + 1)];
            int lo = jlo1(i), hi = jhi1(i);

            if (i < L1) {
                int lo_nxt = jlo1(i + 1), hi_nxt = jhi1(i + 1);
                int clr_lo = std::max(0, lo - 1), clr_hi = std::min(L2, hi + 1);
                for (int j = clr_lo; j <= clr_hi; ++j) {
                    bM_cur[j] = bI1_cur[j] = bD1_cur[j] = bI2_cur[j] = bD2_cur[j] = NEG_INF;
                }
                const float* s_nxt = S.row_ptr(i);
                int s_nxt_base = S.jlo[i];

                if (hi == L2) {
                    bM_cur[L2]  = fast_logaddexp(ld1 + bI1_nxt[L2], ld2 + bI2_nxt[L2]);
                    bI1_cur[L2] = log_e1 + bI1_nxt[L2];
                    bI2_cur[L2] = log_e2 + bI2_nxt[L2];
                }
                for (int j = std::min(hi, L2 - 1); j >= lo; --j) {
                    float m_diag = (j + 1 >= lo_nxt && j + 1 <= hi_nxt) ? (s_nxt[j - s_nxt_base] + bM_nxt[j + 1]) : NEG_INF;
                    float up_i1 = (j >= lo_nxt && j <= hi_nxt) ? bI1_nxt[j] : NEG_INF;
                    float up_i2 = (j >= lo_nxt && j <= hi_nxt) ? bI2_nxt[j] : NEG_INF;
                    bM_cur[j]  = logaddexp5(log_mm + m_diag, ld1 + up_i1, ld1 + bD1_cur[j + 1], ld2 + up_i2, ld2 + bD2_cur[j + 1]);
                    bI1_cur[j] = fast_logaddexp(log_1me1 + m_diag, log_e1 + up_i1);
                    bD1_cur[j] = fast_logaddexp(log_1me1 + m_diag, log_e1 + bD1_cur[j + 1]);
                    bI2_cur[j] = fast_logaddexp(log_1me2 + m_diag, log_e2 + up_i2);
                    bD2_cur[j] = fast_logaddexp(log_1me2 + m_diag, log_e2 + bD2_cur[j + 1]);

                    if (em_out) {
                        float fm = frow.getM(j);
                        if (fm > NEG_INF * 0.5f) {
                            c_mm  += std::exp(std::min(0.0f, fm + log_mm + m_diag - logZ));
                            c_mg1 += std::exp(std::min(0.0f, fm + ld1 + up_i1 - logZ))
                                   + std::exp(std::min(0.0f, fm + ld1 + bD1_cur[j + 1] - logZ));
                            c_mg2 += std::exp(std::min(0.0f, fm + ld2 + up_i2 - logZ))
                                   + std::exp(std::min(0.0f, fm + ld2 + bD2_cur[j + 1] - logZ));
                        }
                        float fi1 = frow.getI1(j), fd1 = frow.getD1(j), fi2 = frow.getI2(j), fd2 = frow.getD2(j);
                        if (fi1 > NEG_INF * 0.5f) {
                            c_g1g1 += std::exp(std::min(0.0f, fi1 + log_e1 + up_i1 - logZ));
                            c_g1m  += std::exp(std::min(0.0f, fi1 + log_1me1 + m_diag - logZ));
                        }
                        if (fd1 > NEG_INF * 0.5f) {
                            c_g1g1 += std::exp(std::min(0.0f, fd1 + log_e1 + bD1_cur[j + 1] - logZ));
                            c_g1m  += std::exp(std::min(0.0f, fd1 + log_1me1 + m_diag - logZ));
                        }
                        if (fi2 > NEG_INF * 0.5f) {
                            c_g2g2 += std::exp(std::min(0.0f, fi2 + log_e2 + up_i2 - logZ));
                            c_g2m  += std::exp(std::min(0.0f, fi2 + log_1me2 + m_diag - logZ));
                        }
                        if (fd2 > NEG_INF * 0.5f) {
                            c_g2g2 += std::exp(std::min(0.0f, fd2 + log_e2 + bD2_cur[j + 1] - logZ));
                            c_g2m  += std::exp(std::min(0.0f, fd2 + log_1me2 + m_diag - logZ));
                        }
                    }
                }
                std::swap(bM_nxt, bM_cur);
                std::swap(bI1_nxt, bI1_cur);
                std::swap(bD1_nxt, bD1_cur);
                std::swap(bI2_nxt, bI2_cur);
                std::swap(bD2_nxt, bD2_cur);
            }

            // Extract match posteriors on row i (using bM_nxt which holds exact backward for row i!)
            float rmax = 0.0f;
            std::vector<std::pair<int, float>> tmp;
            const float* srow = S.row_ptr(i - 1);
            int s_base = S.jlo[i - 1];
            for (int j = lo; j <= hi; ++j) {
                float lp = frow.getM(j) + bM_nxt[j] - logZ;
                if (lp > -14.0f) {
                    float p = std::exp(lp);
                    if (p > 1e-5f) {
                        tmp.push_back({j - 1, p});
                        sum_exp_s += (double)p * (double)srow[(j - 1) - s_base];
                        if (p > rmax) rmax = p;
                        if (!S.is_full && ((j == lo && lo > 1) || (j == hi && hi < L2))) {
                            if (p > max_bdy_mass) max_bdy_mass = p;
                        }
                    }
                }
            }
            sum_max_p += rmax;
            row_entries[i - 1] = std::move(tmp);
        }
    }

    if (em_out) {
        em_out->m_to_m  += c_mm;
        em_out->m_to_g1 += c_mg1;
        em_out->g1_to_g1 += c_g1g1;
        em_out->g1_to_m += c_g1m;
        em_out->m_to_g2 += c_mg2;
        em_out->g2_to_g2 += c_g2g2;
        em_out->g2_to_m += c_g2m;
    }

    sp.logZ = logZ;
    sp.mean_max_p = (float)(sum_max_p / L1);
    sp.exp_score_per_res = (float)(sum_exp_s / (double)std::max(1, std::min(L1, L2)));
    sp.boundary_mass = max_bdy_mass;

    for (int i = 0; i < L1; ++i) {
        auto& vec = row_entries[i];
        if (!vec.empty()) {
            float tot = 0.0f;
            for (auto& kv : vec) tot += kv.second;
            if (vec.size() > 16) {
                std::sort(vec.begin(), vec.end(), [](const auto& a, const auto& b){ return a.second > b.second; });
                float acc = 0.0f;
                size_t keep = 0;
                float target = tot * (1.0f - prune_eta);
                while (keep < vec.size() && (acc < target || keep < 4) && vec[keep].second >= 5e-4f) {
                    acc += vec[keep].second;
                    ++keep;
                }
                vec.resize(keep);
                std::sort(vec.begin(), vec.end(), [](const auto& a, const auto& b){ return a.first < b.first; });
            } else {
                vec.erase(std::remove_if(vec.begin(), vec.end(), [](const auto& kv){ return kv.second < 1e-3f; }), vec.end());
            }
            for (auto& kv : vec) {
                sp.col_idx.push_back(kv.first);
                sp.vals.push_back(kv.second);
            }
        }
        sp.row_ptr[i + 1] = (int)sp.col_idx.size();
    }
    return sp;
}

// Zero-malloc contiguous flat 5-state Bi-Affine Forward-Backward for standard pairs (L1*L2 <= 250,000 => <= 6 MB/thread):
// Mathematically identical to checkpointed Forward-Backward, 5-10x faster by avoiding per-row heap allocations!
static SparsePost run_biaffine_pair_hmm_flat(
    const BandedScores& S,
    const PairHMMParams& prm,
    float prune_eta = 1e-3f,
    PairEMCounts* em_out = nullptr
) {
    SparsePost sp;
    const int L1 = S.L1, L2 = S.L2;
    sp.L1 = L1; sp.L2 = L2;
    sp.row_ptr.assign(L1 + 1, 0);
    if (L1 <= 0 || L2 <= 0) return sp;

    static constexpr float NEG_INF = -1e30f;
    const int W = L2 + 1;
    const size_t SZ = (size_t)(L1 + 1) * W;

    float d1 = std::clamp(prm.delta1, 1e-5f, 0.24f);
    float d2 = std::clamp(prm.delta2, 1e-6f, 0.12f);
    float e1 = std::clamp(prm.eps1, 0.02f, 0.985f);
    float e2 = std::clamp(prm.eps2, 0.50f, 0.995f);

    float ld1 = std::log(d1), ld2 = std::log(d2);
    float log_e1 = std::log(e1), log_1me1 = std::log(1.0f - e1);
    float log_e2 = std::log(e2), log_1me2 = std::log(1.0f - e2);
    float log_mm = std::log(std::max(0.05f, 1.0f - 2.0f * (d1 + d2)));

    std::vector<float> fM(SZ, NEG_INF), fI1(SZ, NEG_INF), fD1(SZ, NEG_INF), fI2(SZ, NEG_INF), fD2(SZ, NEG_INF);
    fM[0] = 0.0f;
    for (int i = 1; i <= L1; ++i) {
        fI1[(size_t)i * W] = ld1 + log_e1 * (i - 1);
        fI2[(size_t)i * W] = ld2 + log_e2 * (i - 1);
    }
    for (int j = 1; j <= L2; ++j) {
        fD1[j] = ld1 + log_e1 * (j - 1);
        fD2[j] = ld2 + log_e2 * (j - 1);
    }

    for (int i = 1; i <= L1; ++i) {
        size_t rc = (size_t)i * W, rp = (size_t)(i - 1) * W;
        const float* srow = S.row_ptr(i - 1);
        for (int j = 1; j <= L2; ++j) {
            size_t idx = rc + j, diag = rp + (j - 1), up = rp + j, lf = rc + (j - 1);
            fM[idx] = srow[j - 1] + logaddexp5(
                fM[diag] + log_mm, fI1[diag] + log_1me1, fD1[diag] + log_1me1,
                fI2[diag] + log_1me2, fD2[diag] + log_1me2
            );
            fI1[idx] = fast_logaddexp(fM[up] + ld1, fI1[up] + log_e1);
            fI2[idx] = fast_logaddexp(fM[up] + ld2, fI2[up] + log_e2);
            fD1[idx] = fast_logaddexp(fM[lf] + ld1, fD1[lf] + log_e1);
            fD2[idx] = fast_logaddexp(fM[lf] + ld2, fD2[lf] + log_e2);
        }
    }

    float logZ = logaddexp5(fM[SZ - 1], fI1[SZ - 1], fD1[SZ - 1], fI2[SZ - 1], fD2[SZ - 1]);
    std::vector<float> bM_nxt(W, NEG_INF), bI1_nxt(W, NEG_INF), bD1_nxt(W, NEG_INF), bI2_nxt(W, NEG_INF), bD2_nxt(W, NEG_INF);
    std::vector<float> bM_cur(W, NEG_INF), bI1_cur(W, NEG_INF), bD1_cur(W, NEG_INF), bI2_cur(W, NEG_INF), bD2_cur(W, NEG_INF);

    bM_nxt[L2] = bI1_nxt[L2] = bD1_nxt[L2] = bI2_nxt[L2] = bD2_nxt[L2] = 0.0f;
    for (int j = L2 - 1; j >= 0; --j) {
        bM_nxt[j]  = fast_logaddexp(ld1 + bD1_nxt[j + 1], ld2 + bD2_nxt[j + 1]);
        bD1_nxt[j] = log_e1 + bD1_nxt[j + 1];
        bD2_nxt[j] = log_e2 + bD2_nxt[j + 1];
    }

    std::vector<std::vector<std::pair<int, float>>> row_entries(L1);
    double sum_max_p = 0.0, sum_exp_s = 0.0;
    double c_mm = 0, c_mg1 = 0, c_g1g1 = 0, c_g1m = 0, c_mg2 = 0, c_g2g2 = 0, c_g2m = 0;

    // Row i = L1
    {
        size_t rc = (size_t)L1 * W;
        const float* srow = S.row_ptr(L1 - 1);
        float rmax = 0.0f;
        std::vector<std::pair<int, float>> tmp;
        for (int j = 1; j <= L2; ++j) {
            float lp = fM[rc + j] + bM_nxt[j] - logZ;
            if (lp > -14.0f) {
                float p = std::exp(lp);
                if (p > 1e-5f) {
                    tmp.push_back({j - 1, p});
                    sum_exp_s += (double)p * (double)srow[j - 1];
                    if (p > rmax) rmax = p;
                }
            }
        }
        sum_max_p += rmax;
        row_entries[L1 - 1] = std::move(tmp);
    }

    for (int i = L1 - 1; i >= 1; --i) {
        std::fill(bM_cur.begin(), bM_cur.end(), NEG_INF);
        std::fill(bI1_cur.begin(), bI1_cur.end(), NEG_INF);
        std::fill(bD1_cur.begin(), bD1_cur.end(), NEG_INF);
        std::fill(bI2_cur.begin(), bI2_cur.end(), NEG_INF);
        std::fill(bD2_cur.begin(), bD2_cur.end(), NEG_INF);

        const float* s_nxt = S.row_ptr(i);
        bM_cur[L2]  = fast_logaddexp(ld1 + bI1_nxt[L2], ld2 + bI2_nxt[L2]);
        bI1_cur[L2] = log_e1 + bI1_nxt[L2];
        bI2_cur[L2] = log_e2 + bI2_nxt[L2];

        size_t rc = (size_t)i * W;
        for (int j = L2 - 1; j >= 1; --j) {
            float m_diag = s_nxt[j] + bM_nxt[j + 1];
            bM_cur[j]  = logaddexp5(log_mm + m_diag, ld1 + bI1_nxt[j], ld1 + bD1_cur[j + 1], ld2 + bI2_nxt[j], ld2 + bD2_cur[j + 1]);
            bI1_cur[j] = fast_logaddexp(log_1me1 + m_diag, log_e1 + bI1_nxt[j]);
            bD1_cur[j] = fast_logaddexp(log_1me1 + m_diag, log_e1 + bD1_cur[j + 1]);
            bI2_cur[j] = fast_logaddexp(log_1me2 + m_diag, log_e2 + bI2_nxt[j]);
            bD2_cur[j] = fast_logaddexp(log_1me2 + m_diag, log_e2 + bD2_cur[j + 1]);

            if (em_out) {
                size_t idx = rc + j;
                float fm = fM[idx];
                if (fm > NEG_INF * 0.5f) {
                    c_mm  += std::exp(std::min(0.0f, fm + log_mm + m_diag - logZ));
                    c_mg1 += std::exp(std::min(0.0f, fm + ld1 + bI1_nxt[j] - logZ)) + std::exp(std::min(0.0f, fm + ld1 + bD1_cur[j + 1] - logZ));
                    c_mg2 += std::exp(std::min(0.0f, fm + ld2 + bI2_nxt[j] - logZ)) + std::exp(std::min(0.0f, fm + ld2 + bD2_cur[j + 1] - logZ));
                }
                if (fI1[idx] > NEG_INF * 0.5f) { c_g1g1 += std::exp(std::min(0.0f, fI1[idx] + log_e1 + bI1_nxt[j] - logZ)); c_g1m += std::exp(std::min(0.0f, fI1[idx] + log_1me1 + m_diag - logZ)); }
                if (fD1[idx] > NEG_INF * 0.5f) { c_g1g1 += std::exp(std::min(0.0f, fD1[idx] + log_e1 + bD1_cur[j + 1] - logZ)); c_g1m += std::exp(std::min(0.0f, fD1[idx] + log_1me1 + m_diag - logZ)); }
                if (fI2[idx] > NEG_INF * 0.5f) { c_g2g2 += std::exp(std::min(0.0f, fI2[idx] + log_e2 + bI2_nxt[j] - logZ)); c_g2m += std::exp(std::min(0.0f, fI2[idx] + log_1me2 + m_diag - logZ)); }
                if (fD2[idx] > NEG_INF * 0.5f) { c_g2g2 += std::exp(std::min(0.0f, fD2[idx] + log_e2 + bD2_cur[j + 1] - logZ)); c_g2m += std::exp(std::min(0.0f, fD2[idx] + log_1me2 + m_diag - logZ)); }
            }
        }

        const float* srow = S.row_ptr(i - 1);
        float rmax = 0.0f;
        std::vector<std::pair<int, float>> tmp;
        for (int j = 1; j <= L2; ++j) {
            float lp = fM[rc + j] + bM_cur[j] - logZ;
            if (lp > -14.0f) {
                float p = std::exp(lp);
                if (p > 1e-5f) {
                    tmp.push_back({j - 1, p});
                    sum_exp_s += (double)p * (double)srow[j - 1];
                    if (p > rmax) rmax = p;
                }
            }
        }
        sum_max_p += rmax;
        row_entries[i - 1] = std::move(tmp);
        std::swap(bM_nxt, bM_cur); std::swap(bI1_nxt, bI1_cur); std::swap(bD1_nxt, bD1_cur);
        std::swap(bI2_nxt, bI2_cur); std::swap(bD2_nxt, bD2_cur);
    }

    if (em_out) {
        em_out->m_to_m += c_mm; em_out->m_to_g1 += c_mg1; em_out->g1_to_g1 += c_g1g1; em_out->g1_to_m += c_g1m;
        em_out->m_to_g2 += c_mg2; em_out->g2_to_g2 += c_g2g2; em_out->g2_to_m += c_g2m;
    }

    sp.logZ = logZ;
    sp.mean_max_p = (float)(sum_max_p / L1);
    sp.exp_score_per_res = (float)(sum_exp_s / (double)std::max(1, std::min(L1, L2)));
    for (int i = 0; i < L1; ++i) {
        auto& vec = row_entries[i];
        if (!vec.empty()) {
            float tot = 0.0f;
            for (auto& kv : vec) tot += kv.second;
            if (vec.size() > 16) {
                std::sort(vec.begin(), vec.end(), [](const auto& a, const auto& b){ return a.second > b.second; });
                float acc = 0.0f; size_t keep = 0; float target = tot * (1.0f - prune_eta);
                while (keep < vec.size() && (acc < target || keep < 4) && vec[keep].second >= 5e-4f) { acc += vec[keep].second; ++keep; }
                vec.resize(keep);
                std::sort(vec.begin(), vec.end(), [](const auto& a, const auto& b){ return a.first < b.first; });
            } else {
                vec.erase(std::remove_if(vec.begin(), vec.end(), [](const auto& kv){ return kv.second < 1e-3f; }), vec.end());
            }
            for (auto& kv : vec) { sp.col_idx.push_back(kv.first); sp.vals.push_back(kv.second); }
        }
        sp.row_ptr[i + 1] = (int)sp.col_idx.size();
    }
    return sp;
}

// Ultra-fast O(L2)-RAM forward-only 5-state Bi-Affine Pair-HMM logZ on a full score matrix
// with columns reordered into contiguous blocks specified by (b_start[0..B-1], b_len[0..B-1]).
static float forward_logz_block_perm(
    const BandedScores& S,
    const int* b_start, const int* b_len, int B,
    const PairHMMParams& prm
) {
    const int L1 = S.L1, L2 = S.L2;
    if (L1 <= 0 || L2 <= 0) return 0.0f;
    static constexpr float NEG_INF = -1e30f;
    float d1 = std::clamp(prm.delta1, 1e-5f, 0.24f);
    float d2 = std::clamp(prm.delta2, 1e-6f, 0.12f);
    float e1 = std::clamp(prm.eps1, 0.02f, 0.985f);
    float e2 = std::clamp(prm.eps2, 0.50f, 0.995f);
    float ld1 = std::log(d1), ld2 = std::log(d2);
    float log_e1 = std::log(e1), log_1me1 = std::log(1.0f - e1);
    float log_e2 = std::log(e2), log_1me2 = std::log(1.0f - e2);
    float log_mm = std::log(std::max(0.05f, 1.0f - 2.0f * (d1 + d2)));

    const int W = L2 + 1;
    std::vector<float> pM(W, NEG_INF), pI1(W, NEG_INF), pD1(W, NEG_INF), pI2(W, NEG_INF), pD2(W, NEG_INF);
    std::vector<float> cM(W, NEG_INF), cI1(W, NEG_INF), cD1(W, NEG_INF), cI2(W, NEG_INF), cD2(W, NEG_INF);
    pM[0] = 0.0f;
    for (int j = 1; j <= L2; ++j) {
        pD1[j] = ld1 + log_e1 * (j - 1);
        pD2[j] = ld2 + log_e2 * (j - 1);
    }
    for (int i = 1; i <= L1; ++i) {
        cM[0] = NEG_INF; cD1[0] = NEG_INF; cD2[0] = NEG_INF;
        cI1[0] = ld1 + log_e1 * (i - 1);
        cI2[0] = ld2 + log_e2 * (i - 1);
        const float* srow = S.row_ptr(i - 1);
        int j = 1;
        for (int b = 0; b < B; ++b) {
            const float* sb = srow + b_start[b];
            int bl = b_len[b];
            for (int off = 0; off < bl; ++off, ++j) {
                float m_prev = logaddexp5(
                    pM[j - 1] + log_mm, pI1[j - 1] + log_1me1, pD1[j - 1] + log_1me1,
                    pI2[j - 1] + log_1me2, pD2[j - 1] + log_1me2
                );
                cM[j] = sb[off] + m_prev;
                cI1[j] = fast_logaddexp(pM[j] + ld1, pI1[j] + log_e1);
                cI2[j] = fast_logaddexp(pM[j] + ld2, pI2[j] + log_e2);
                cD1[j] = fast_logaddexp(cM[j - 1] + ld1, cD1[j - 1] + log_e1);
                cD2[j] = fast_logaddexp(cM[j - 1] + ld2, cD2[j - 1] + log_e2);
            }
        }
        std::swap(pM, cM); std::swap(pI1, cI1); std::swap(pD1, cD1);
        std::swap(pI2, cI2); std::swap(pD2, cD2);
    }
    return logaddexp5(pM[L2], pI1[L2], pD1[L2], pI2[L2], pD2[L2]);
}

// High-level adaptive-band Pair-HMM driver:
//   - For standard pairs (L1*L2 <= 4,000,000): exact unbanded checkpointed Forward-Backward!
//   - For long pairs (L1*L2 > 4,000,000, e.g. 5k+ aa proteins or 30 kb viral genomes):
//     starts with anchor-guided band W = max(128, min(512, |L1-L2| + 128)) and automatically
//     doubles W whenever interior boundary posterior mass exceeds 1e-3!
static SparsePost run_adaptive_pair_hmm(
    int L1, int L2,
    const uint8_t* aa1, const uint8_t* aa2,
    const float* q3_1, const float* q3_2,
    const float* zp_f32_1, const float* zp_f32_2,
    const uint16_t* zp_f16_1, const uint16_t* zp_f16_2,
    const float* qp_1, const float* qp_2,
    const float* M_seq, int A_dim,
    const float* M_3di, int D_emb,
    float w_seq, float w_3di, float w_emb, float w_pssm,
    const PairHMMParams& prm,
    float prune_eta,
    bool rev_seq2,
    PairEMCounts* em_out = nullptr,
    float* out_beta = nullptr,
    float* out_preka_logz = nullptr,
    const SharedEdgeChannels* shared = nullptr,
    bool use_exp_tilt = true,
    const std::pair<int, int>* pre_anchor = nullptr
) {
    if (L1 <= 0 || L2 <= 0) {
        if (out_beta) *out_beta = 1.0f;
        if (out_preka_logz) *out_preka_logz = 0.0f;
        return SparsePost{L1, L2, std::vector<int>(L1 + 1, 0), {}, {}, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    bool need_band = ((size_t)L1 * (size_t)L2 > 4000000ULL);
    auto [diag_lo, diag_hi] = need_band
        ? (pre_anchor ? *pre_anchor : estimate_long_diag_envelope(aa1, L1, aa2, L2, A_dim, rev_seq2))
        : std::pair<int,int>{0, 0};
    int max_dim = std::max(L1, L2);
    int half_w = need_band ? 256 : 0;

    BandedScores S;
    SparsePost sp;
    PairEMCounts tmp_em;
    for (;;) {
        int use_hw = need_band ? half_w : 0;
        compute_multichannel_scores_banded(
            L1, L2, aa1, aa2, q3_1, q3_2, zp_f32_1, zp_f32_2, zp_f16_1, zp_f16_2, qp_1, qp_2,
            M_seq, A_dim, M_3di, D_emb, w_seq, w_3di, w_emb, w_pssm,
            true, rev_seq2, use_hw, diag_lo, diag_hi, S,
            shared, use_exp_tilt
        );
        if (em_out) tmp_em = PairEMCounts{};
        sp = (S.is_full && (size_t)L1 * (size_t)L2 <= 2500000ULL)
            ? run_biaffine_pair_hmm_flat(S, prm, prune_eta, em_out ? &tmp_em : nullptr)
            : run_biaffine_pair_hmm_checkpointed(S, prm, prune_eta, em_out ? &tmp_em : nullptr);
        if (!need_band || S.is_full || sp.boundary_mass <= 1e-3f) {
            break;
        }
        // Double band width until posterior boundary mass <= 1e-3 or full checkpointed O(L sqrt(L)) DP!
        if (half_w >= max_dim / 2) {
            need_band = false;
        } else {
            half_w = std::min(max_dim, half_w * 2);
        }
    }
    if (em_out) {
        em_out->m_to_m += tmp_em.m_to_m;
        em_out->m_to_g1 += tmp_em.m_to_g1;
        em_out->g1_to_g1 += tmp_em.g1_to_g1;
        em_out->g1_to_m += tmp_em.g1_to_m;
        em_out->m_to_g2 += tmp_em.m_to_g2;
        em_out->g2_to_g2 += tmp_em.g2_to_g2;
        em_out->g2_to_m += tmp_em.g2_to_m;
    }
    if (out_beta) *out_beta = S.beta_ka;
    // Exact marginal log Bayes factor under the calibrated Pair-HMM (retaining O(L) evidence, gap terms, and entropy).
    if (out_preka_logz) {
        *out_preka_logz = sp.logZ;
    }
    return sp;
}

static SparsePost transpose_sparse(const SparsePost& A) {
    SparsePost T;
    T.L1 = A.L2; T.L2 = A.L1;
    T.logZ = A.logZ; T.mean_max_p = A.mean_max_p;
    T.exp_score_per_res = A.exp_score_per_res;
    T.row_ptr.assign(T.L1 + 1, 0);
    for (int c : A.col_idx) T.row_ptr[c + 1]++;
    for (int r = 0; r < T.L1; ++r) T.row_ptr[r + 1] += T.row_ptr[r];
    T.col_idx.resize(A.col_idx.size());
    T.vals.resize(A.vals.size());
    std::vector<int> cur = T.row_ptr;
    for (int r = 0; r < A.L1; ++r) {
        for (int p = A.row_ptr[r]; p < A.row_ptr[r + 1]; ++p) {
            int c = A.col_idx[p];
            int dst = cur[c]++;
            T.col_idx[dst] = r;
            T.vals[dst] = A.vals[p];
        }
    }
    return T;
}

static void pava_monotone_unit_step(const double* target, const double* weight, double* phi_out, int L) {
    if (L <= 0) return;
    struct Block { double w_sum; double wy_sum; int start; int end; };
    std::vector<Block> stk;
    stk.reserve(L);
    for (int i = 0; i < L; ++i) {
        double w = std::max(weight[i], 1e-12);
        double y = target[i] - (double)i;
        stk.push_back({w, w * y, i, i});
        while (stk.size() >= 2) {
            auto& b2 = stk[stk.size() - 1];
            auto& b1 = stk[stk.size() - 2];
            if (b1.wy_sum / b1.w_sum > b2.wy_sum / b2.w_sum) {
                b1.w_sum += b2.w_sum; b1.wy_sum += b2.wy_sum; b1.end = b2.end;
                stk.pop_back();
            } else break;
        }
    }
    for (const auto& b : stk) {
        double val = b.wy_sum / b.w_sum;
        for (int i = b.start; i <= b.end; ++i) phi_out[i] = val + (double)i;
    }
}

struct SeriationResult {
    std::vector<std::vector<double>> phi;
    double mad_residual = 1.0;
    double rejected_weight_frac = 0.0;
};

static SeriationResult run_isotonic_seriation(
    int N,
    const std::vector<int>& lens,
    const std::vector<std::pair<int,int>>& edges,
    const std::vector<SparsePost>& posts,
    const std::vector<float>& edge_weights
) {
    SeriationResult res;
    res.phi.resize(N);
    for (int u = 0; u < N; ++u) {
        res.phi[u].resize(lens[u]);
        double mid = 0.5 * std::max(0, lens[u] - 1);
        for (int i = 0; i < lens[u]; ++i) res.phi[u][i] = (double)i - mid;
    }
    if (edges.empty()) return res;

    struct ResEdge { int other_seq; int other_pos; float base_w; };
    std::vector<std::vector<std::vector<ResEdge>>> adj(N);
    for (int u = 0; u < N; ++u) adj[u].resize(lens[u]);

    for (size_t e = 0; e < edges.size(); ++e) {
        int u = edges[e].first, v = edges[e].second;
        float we = edge_weights[e];
        if (we <= 1e-4f || lens[u] <= 0 || lens[v] <= 0) continue;
        const auto& P = posts[e];
        for (int i = 0; i < P.L1; ++i) {
            for (int p = P.row_ptr[i]; p < P.row_ptr[i + 1]; ++p) {
                int j = P.col_idx[p];
                float w = we * P.vals[p];
                if (w > 1e-4f) {
                    adj[u][i].push_back({v, j, w});
                    adj[v][j].push_back({u, i, w});
                }
            }
        }
    }

    auto compute_mad = [&]() -> double {
        std::vector<double> rabs;
        rabs.reserve(4096);
        for (int u = 0; u < N; ++u) {
            if (lens[u] <= 0) continue;
            int step = std::max(1, lens[u] / 32);
            for (int i = 0; i < lens[u]; i += step) {
                double pu = res.phi[u][i];
                for (const auto& ed : adj[u][i]) {
                    if (ed.other_seq > u) rabs.push_back(std::fabs(pu - res.phi[ed.other_seq][ed.other_pos]));
                }
            }
        }
        if (rabs.empty()) return 1.0;
        std::nth_element(rabs.begin(), rabs.begin() + rabs.size()/2, rabs.end());
        return std::max(0.5, 1.4826 * rabs[rabs.size()/2]);
    };

    constexpr double EPS_TENSION = 1e-6;
    constexpr double HUBER_C = 1.345;
    constexpr double WELSCH_C = 2.9846;

    std::vector<std::vector<double>> phi_new(N);
    for (int u = 0; u < N; ++u) phi_new[u].resize(lens[u]);

    double sigma_mad = 1.0;
    for (int it = 0; it < 14; ++it) {
        if (it >= 2) sigma_mad = compute_mad();
        double delta_h = HUBER_C * sigma_mad;
        double max_diff = 0.0;

        #pragma omp parallel for schedule(dynamic) reduction(max:max_diff)
        for (int u = 0; u < N; ++u) {
            int L = lens[u];
            if (L <= 0) continue;
            std::vector<double> tgt(L, 0.0), wgt(L, 0.0);
            for (int i = 0; i < L; ++i) {
                double pu = res.phi[u][i];
                double sw = EPS_TENSION, sy = EPS_TENSION * pu;
                if (i > 0) { sw += EPS_TENSION; sy += EPS_TENSION * (res.phi[u][i - 1] + 1.0); }
                if (i + 1 < L) { sw += EPS_TENSION; sy += EPS_TENSION * (res.phi[u][i + 1] - 1.0); }
                for (const auto& ed : adj[u][i]) {
                    double pv = res.phi[ed.other_seq][ed.other_pos];
                    double r = std::fabs(pu - pv);
                    double hw = (it < 2 || r <= delta_h) ? 1.0 : (delta_h / r);
                    double w = (double)ed.base_w * hw;
                    sw += w; sy += w * pv;
                }
                wgt[i] = sw; tgt[i] = sy / sw;
            }
            pava_monotone_unit_step(tgt.data(), wgt.data(), phi_new[u].data(), L);
            for (int i = 0; i < L; ++i) {
                double updated = 0.3 * res.phi[u][i] + 0.7 * phi_new[u][i];
                double d = std::fabs(updated - res.phi[u][i]);
                if (d > max_diff) max_diff = d;
                phi_new[u][i] = updated;
            }
        }
        double gsum = 0.0; size_t gcnt = 0;
        for (int u = 0; u < N; ++u) {
            for (int i = 1; i < lens[u]; ++i) {
                if (phi_new[u][i] < phi_new[u][i - 1] + 1.0) phi_new[u][i] = phi_new[u][i - 1] + 1.0;
            }
            for (double v : phi_new[u]) gsum += v;
            gcnt += lens[u];
        }
        double gmean = gsum / std::max<size_t>(1, gcnt);
        for (int u = 0; u < N; ++u) {
            for (int i = 0; i < lens[u]; ++i) res.phi[u][i] = phi_new[u][i] - gmean;
        }
        if (it >= 4 && max_diff < 0.05) break;
    }

    sigma_mad = compute_mad();
    double inv_2c2s2 = 1.0 / (2.0 * WELSCH_C * WELSCH_C * sigma_mad * sigma_mad);
    double tot_w = 0.0, rej_w = 0.0;
    for (int it = 0; it < 2; ++it) {
        tot_w = 0.0; rej_w = 0.0;
        #pragma omp parallel for schedule(dynamic) reduction(+:tot_w,rej_w)
        for (int u = 0; u < N; ++u) {
            int L = lens[u];
            if (L <= 0) continue;
            std::vector<double> tgt(L, 0.0), wgt(L, 0.0);
            for (int i = 0; i < L; ++i) {
                double pu = res.phi[u][i];
                double sw = EPS_TENSION, sy = EPS_TENSION * pu;
                for (const auto& ed : adj[u][i]) {
                    double pv = res.phi[ed.other_seq][ed.other_pos];
                    double r = pu - pv;
                    double mult = std::exp(-r * r * inv_2c2s2);
                    if (it == 1 && ed.other_seq > u) {
                        tot_w += ed.base_w;
                        if (mult < 0.05) rej_w += ed.base_w;
                    }
                    double w = (double)ed.base_w * mult;
                    sw += w; sy += w * pv;
                }
                wgt[i] = sw; tgt[i] = sy / sw;
            }
            pava_monotone_unit_step(tgt.data(), wgt.data(), phi_new[u].data(), L);
        }
        res.phi = phi_new;
    }
    res.mad_residual = sigma_mad;
    res.rejected_weight_frac = (tot_w > 0.0) ? (rej_w / tot_w) : 0.0;
    return res;
}

static std::vector<SparsePost> run_sparse_consistency(
    int N,
    const std::vector<std::pair<int,int>>& edges,
    const std::vector<SparsePost>& posts,
    const std::vector<float>& edge_weights,
    float prune_eta = 1e-3f
) {
    int E = (int)edges.size();
    std::vector<SparsePost> posts_T(E);
    #pragma omp parallel for schedule(dynamic)
    for (int e = 0; e < E; ++e) posts_T[e] = transpose_sparse(posts[e]);

    struct AdjEntry { int nbr; int edge_id; bool reversed; float w; };
    std::vector<std::vector<AdjEntry>> nbrs(N);
    for (int e = 0; e < E; ++e) {
        int u = edges[e].first, v = edges[e].second;
        float w = edge_weights[e];
        if (w <= 1e-4f || posts[e].L1 <= 0 || posts[e].L2 <= 0) continue;
        nbrs[u].push_back({v, e, false, w});
        nbrs[v].push_back({u, e, true,  w});
    }
    for (int u = 0; u < N; ++u) {
        std::sort(nbrs[u].begin(), nbrs[u].end(), [](const AdjEntry& a, const AdjEntry& b){ return a.nbr < b.nbr; });
    }

    std::vector<SparsePost> out(E);
    #pragma omp parallel for schedule(dynamic)
    for (int e = 0; e < E; ++e) {
        int u = edges[e].first, v = edges[e].second;
        const auto& Puv = posts[e];
        float w_direct = edge_weights[e];
        if (w_direct <= 1e-4f || Puv.L1 <= 0 || Puv.L2 <= 0) { out[e] = Puv; continue; }

        std::vector<std::tuple<int, const SparsePost*, const SparsePost*, float>> tris;
        const auto& Nu = nbrs[u]; const auto& Nv = nbrs[v];
        size_t pu = 0, pv = 0;
        while (pu < Nu.size() && pv < Nv.size()) {
            if (Nu[pu].nbr == Nv[pv].nbr) {
                int x = Nu[pu].nbr;
                if (x != u && x != v) {
                    const SparsePost* Pux = Nu[pu].reversed ? &posts_T[Nu[pu].edge_id] : &posts[Nu[pu].edge_id];
                    const SparsePost* Pxv = Nv[pv].reversed ? &posts[Nv[pv].edge_id]   : &posts_T[Nv[pv].edge_id];
                    tris.push_back({x, Pux, Pxv, std::sqrt(Nu[pu].w * Nv[pv].w)});
                }
                ++pu; ++pv;
            } else if (Nu[pu].nbr < Nv[pv].nbr) ++pu;
            else ++pv;
        }
        if (tris.empty()) { out[e] = Puv; continue; }

        float w_self = 2.0f * w_direct;
        float denom = w_self;
        for (const auto& t : tris) denom += std::get<3>(t);
        float inv_denom = 1.0f / denom;

        SparsePost res;
        res.L1 = Puv.L1; res.L2 = Puv.L2; res.logZ = Puv.logZ;
        res.exp_score_per_res = Puv.exp_score_per_res;
        res.row_ptr.resize(res.L1 + 1, 0);

        std::vector<float> acc(res.L2, 0.0f);
        std::vector<int> touched;
        touched.reserve(64);
        double sum_mx = 0.0;

        for (int i = 0; i < res.L1; ++i) {
            touched.clear();
            for (int p = Puv.row_ptr[i]; p < Puv.row_ptr[i + 1]; ++p) {
                int j = Puv.col_idx[p];
                if (acc[j] == 0.0f) touched.push_back(j);
                acc[j] += w_self * Puv.vals[p];
            }
            for (const auto& t : tris) {
                const SparsePost* Pux = std::get<1>(t);
                const SparsePost* Pxv = std::get<2>(t);
                float wt = std::get<3>(t);
                for (int p1 = Pux->row_ptr[i]; p1 < Pux->row_ptr[i + 1]; ++p1) {
                    int k = Pux->col_idx[p1];
                    float v1 = wt * Pux->vals[p1];
                    for (int p2 = Pxv->row_ptr[k]; p2 < Pxv->row_ptr[k + 1]; ++p2) {
                        int j = Pxv->col_idx[p2];
                        if (acc[j] == 0.0f) touched.push_back(j);
                        acc[j] += v1 * Pxv->vals[p2];
                    }
                }
            }
            std::vector<std::pair<int, float>> rowv;
            rowv.reserve(touched.size());
            float rtot = 0.0f, rmx = 0.0f;
            for (int j : touched) {
                float val = acc[j] * inv_denom;
                acc[j] = 0.0f;
                if (val >= 5e-4f) {
                    rowv.push_back({j, val});
                    rtot += val;
                    if (val > rmx) rmx = val;
                }
            }
            sum_mx += rmx;
            if (rowv.size() > 16) {
                std::sort(rowv.begin(), rowv.end(), [](const auto& a, const auto& b){ return a.second > b.second; });
                float csum = 0.0f; size_t keep = 0;
                float tgt = rtot * (1.0f - prune_eta);
                while (keep < rowv.size() && (csum < tgt || keep < 4)) { csum += rowv[keep].second; ++keep; }
                rowv.resize(keep);
            }
            std::sort(rowv.begin(), rowv.end(), [](const auto& a, const auto& b){ return a.first < b.first; });
            for (const auto& kv : rowv) { res.col_idx.push_back(kv.first); res.vals.push_back(kv.second); }
            res.row_ptr[i + 1] = (int)res.col_idx.size();
        }
        res.mean_max_p = (res.L1 > 0) ? (float)(sum_mx / res.L1) : 0.0f;
        out[e] = std::move(res);
    }
    return out;
}

struct MEAAlignResult {
    std::vector<int> col_a;
    std::vector<int> col_b;
    double score = 0.0;
    bool touched_band = false;
};

// Strictly banded O(M1 * W) MEA DP (never allocates dense 9*M1*M2 when banded!)
// Reports `touched_band == true` whenever traceback hits an interior band boundary so caller can double width!
static MEAAlignResult mea_dp_align_banded(
    const BandedScores& C_band,
    float tie_gap_open = -1e-4f
) {
    MEAAlignResult out;
    const int M1 = C_band.L1, M2 = C_band.L2;
    if (M1 == 0 && M2 == 0) return out;
    if (M1 == 0) {
        out.col_a.assign(M2, -1); out.col_b.resize(M2);
        std::iota(out.col_b.begin(), out.col_b.end(), 0);
        return out;
    }
    if (M2 == 0) {
        out.col_a.resize(M1); std::iota(out.col_a.begin(), out.col_a.end(), 0);
        out.col_b.assign(M1, -1);
        return out;
    }

    static constexpr float NEG_INF = -1e30f;
    // Row 0 covers 1-based cols 0..r0_hi; row i in 1..M1 covers [r_lo[i], r_hi[i]] where r_lo[i] = max(0, jlo[i-1])
    std::vector<int> r_lo(M1 + 1, 0), r_hi(M1 + 1, 0);
    std::vector<size_t> off(M1 + 2, 0);
    r_lo[0] = 0; r_hi[0] = C_band.is_full ? M2 : std::min(M2, C_band.jhi[0] + 1);
    off[1] = (size_t)(r_hi[0] - r_lo[0] + 1);
    for (int i = 1; i <= M1; ++i) {
        int lo1 = C_band.jlo[i - 1] + 1;
        int hi1 = C_band.jhi[i - 1] + 1;
        r_lo[i] = (lo1 == 1) ? 0 : lo1;
        r_hi[i] = hi1;
        off[i + 1] = off[i] + (size_t)(r_hi[i] - r_lo[i] + 1);
    }

    std::vector<float> dp(off[M1 + 1], NEG_INF);
    std::vector<uint8_t> tb(off[M1 + 1], 0);

    auto get_dp = [&](int i, int j) -> float {
        if (j < r_lo[i] || j > r_hi[i]) return NEG_INF;
        return dp[off[i] + (size_t)(j - r_lo[i])];
    };
    auto get_tb = [&](int i, int j) -> uint8_t {
        if (j < r_lo[i] || j > r_hi[i]) return 0;
        return tb[off[i] + (size_t)(j - r_lo[i])];
    };

    dp[0] = 0.0f;
    for (int j = 1; j <= r_hi[0]; ++j) { dp[j] = tie_gap_open; tb[j] = 3; }

    for (int i = 1; i <= M1; ++i) {
        if (r_lo[i] == 0) {
            dp[off[i]] = tie_gap_open;
            tb[off[i]] = 2;
        }
        int lo1 = C_band.jlo[i - 1] + 1;
        int hi1 = C_band.jhi[i - 1] + 1;
        const float* crow = C_band.row_ptr(i - 1);
        int c_base = C_band.jlo[i - 1];
        for (int j = lo1; j <= hi1; ++j) {
            float v_diag = get_dp(i - 1, j - 1) + crow[(j - 1) - c_base];
            float up_p = get_dp(i - 1, j);
            float v_up = (up_p > NEG_INF * 0.5f) ? (up_p + (get_tb(i - 1, j) == 2 ? 0.0f : tie_gap_open)) : NEG_INF;
            float lf_p = get_dp(i, j - 1);
            float v_left = (lf_p > NEG_INF * 0.5f) ? (lf_p + (get_tb(i, j - 1) == 3 ? 0.0f : tie_gap_open)) : NEG_INF;

            float best = v_diag;
            uint8_t dir = 1;
            if (v_up > best) { best = v_up; dir = 2; }
            if (v_left > best) { best = v_left; dir = 3; }
            size_t idx = off[i] + (size_t)(j - r_lo[i]);
            dp[idx] = best;
            tb[idx] = dir;
        }
    }

    out.score = (double)get_dp(M1, M2);
    int i = M1, j = M2;
    while (i > 0 || j > 0) {
        if (!C_band.is_full && i > 1 && i < M1) {
            int lo1 = C_band.jlo[i - 1] + 1, hi1 = C_band.jhi[i - 1] + 1;
            if ((j == lo1 && lo1 > 1) || (j == hi1 && hi1 < M2)) out.touched_band = true;
        }
        uint8_t d = get_tb(i, j);
        if (d == 1 && i > 0 && j > 0) {
            out.col_a.push_back(i - 1); out.col_b.push_back(j - 1); --i; --j;
        } else if (d == 2 && i > 0) {
            out.col_a.push_back(i - 1); out.col_b.push_back(-1); --i;
        } else if (j > 0) {
            out.col_a.push_back(-1); out.col_b.push_back(j - 1); --j;
        } else {
            out.col_a.push_back(i - 1); out.col_b.push_back(-1); --i;
        }
    }
    std::reverse(out.col_a.begin(), out.col_a.end());
    std::reverse(out.col_b.begin(), out.col_b.end());
    return out;
}

} // namespace cladon
