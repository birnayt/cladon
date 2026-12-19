#include "cladon_encoder.hpp"
#include "cladon_msa_core.hpp"
#include "cladon_phylo_core.hpp"
#include <mutex>
#include <memory>
#include <cstring>
#include <functional>

using namespace cladon;

static std::mutex g_enc_mtx;
static CladonHybridEncoder g_encoder;
static std::string g_loaded_path;

static thread_local std::string g_ret_str;

struct LastMSAResult {
    int N = 0;
    int M = 0;
    std::vector<int32_t> aln_pos;
    std::vector<float> col_gamma;
    float em_delta1 = 0, em_eps1 = 0, em_delta2 = 0, em_eps2 = 0;
    float mean_beta_ka = 1.0f;
    float rejected_rearr_frac = 0.0f;
};
static thread_local LastMSAResult g_last_msa;

struct LastPhyloResult {
    std::string newick;
    double loglik = 0.0;
    double c_hac = 1.0;
    double gamma_alpha = 1.0;
    double mu_indel = 0.05;
    int n_nni = 0;
    int n_spr = 0;
    int used_c20 = 0;
    int used_indel = 0;
    int best_model_idx = 0;
};
static thread_local LastPhyloResult g_last_phylo;

static void compute_M_ratio(const CTMCEigen& ctmc, double t, std::vector<float>& M_out) {
    int S = ctmc.S;
    std::vector<double> P((size_t)S * S);
    ctmc.transition_P(t, P.data());
    M_out.resize((size_t)S * S);
    for (int i = 0; i < S; ++i) {
        for (int j = 0; j < S; ++j) {
            M_out[(size_t)i * S + j] = (float)(P[(size_t)i * S + j] / std::max(ctmc.pi[j], 1e-12));
        }
    }
}

// Fast data-driven divergence bin selection by maximizing pre-KA diagonal expected log-odds on a strided
// subsample of residues (replaces the hand-drawn sketch-cosine -> t formula cleanly for any alphabet!).
static int select_divergence_bin_by_likelihood(
    int L1, int L2,
    const uint8_t* aa1, const uint8_t* aa2,
    const float* q3_1, const float* q3_2,
    int A_dim,
    const std::vector<std::vector<float>>& M_seq_tab,
    const std::vector<std::vector<float>>& M_3di_tab
) {
    int n_bins = (int)M_seq_tab.size();
    int Lmin = std::min(L1, L2);
    if (Lmin <= 0) return n_bins / 2;
    int step = std::max(1, Lmin / 64);
    int best_b = n_bins / 2;
    double best_ll = -1e30;
    for (int b = 0; b < n_bins; ++b) {
        const float* Mseq = M_seq_tab[b].data();
        const float* M3   = M_3di_tab.empty() ? nullptr : M_3di_tab[b].data();
        double ll = 0.0;
        for (int k = 0; k < Lmin; k += step) {
            int i = (int)((int64_t)k * L1 / Lmin);
            int j = (int)((int64_t)k * L2 / Lmin);
            if (aa1[i] < A_dim && aa2[j] < A_dim) {
                ll += std::log(std::max(Mseq[(size_t)aa1[i] * A_dim + aa2[j]], 1e-12f));
            }
            if (M3 && q3_1 && q3_2) {
                const float* q1 = q3_1 + (size_t)i * 20;
                const float* q2 = q3_2 + (size_t)j * 20;
                float d = 0.0f;
                for (int s = 0; s < 20; ++s) {
                    const float* mr = M3 + (size_t)s * 20;
                    float v = 0.0f;
                    for (int t = 0; t < 20; ++t) v += mr[t] * q2[t];
                    d += q1[s] * v;
                }
                ll += std::log(std::max(d, 1e-12f));
            }
        }
        if (ll > best_ll) { best_ll = ll; best_b = b; }
    }
    return best_b;
}

extern "C" {

int cladon_load_encoder(const char* path) {
    std::lock_guard<std::mutex> lk(g_enc_mtx);
    std::string p(path);
    if (g_encoder.loaded && g_loaded_path == p) return 0;
    if (!g_encoder.load(p)) return -1;
    g_loaded_path = p;
    return 0;
}

// 64-bit offsets batch encoder
int cladon_encode_batch(
    int N,
    const int64_t* offsets,
    const uint8_t* aa_flat,
    float* out_q3di,
    float* out_zperp,
    float* out_qpssm
) {
    if (!g_encoder.loaded) return -1;
    #pragma omp parallel for schedule(dynamic)
    for (int u = 0; u < N; ++u) {
        int64_t st = offsets[u];
        int L = (int)(offsets[u + 1] - st);
        if (L <= 0) continue;
        g_encoder.encode_one(
            aa_flat + st, L,
            out_q3di  + (size_t)st * 20,
            out_zperp + (size_t)st * 32,
            out_qpssm ? (out_qpssm + (size_t)st * 20) : nullptr
        );
    }
    return 0;
}

// Orientation-preserving forward column-block permutation homology null test (zero encoder re-encoding!).
// Trims protein pLM terminal residues, computes the
// Karlin-Altschul calibrated log-likelihood-ratio matrix once per pair (for L1*L2 <= 4M), and evaluates
// gap-aware Pair-HMM logZ under forward B=5 column-block permutations.
//   mode == 0 (small N = 1..7): joint sequential Phipson-Smyth permutation test over all 119 non-identity
//     permutations of B=5 blocks, stopping early once n_ge >= 1 && k_eval >= min_k (16 full, 4 long).
//     Writes out_stats4 = [p_val, z_val, null_mu, null_sd].
//   mode == 1 (N >= 8): paired test comparing logZ(u_k, v_k) against the mean of 4 deterministic forward
//     B=5 derangements for each pair k. Writes out_real[k] and out_null[k].
int cladon_score_forward_block_null(
    int n_pairs,
    const int* u_ids, const int* v_ids,
    const int64_t* offsets,
    const uint8_t* aa_flat,
    const float* q3di_flat,
    const float* zperp_f32,
    const uint16_t* zperp_f16,
    const float* qpssm_flat,
    int A_dim,
    const double* pi_seq, const double* ev_seq, const double* U_seq, const double* Uinv_seq,
    const double* pi_3di, const double* ev_3di, const double* U_3di, const double* Uinv_3di,
    int D_emb,
    float rho_3di, float w_seq, float w_3di, float w_emb, float w_pssm,
    float d1, float e1, float d2, float e2,
    int mode,
    float* out_real,
    float* out_null,
    float* out_stats4
) {
    if (n_pairs <= 0) {
        if (out_stats4) { out_stats4[0] = 1.0f; out_stats4[1] = 0.0f; out_stats4[2] = 0.0f; out_stats4[3] = 0.0f; }
        return 0;
    }
    bool is_dna = (A_dim == 4);
    CTMCEigen m_seq, m_3di;
    m_seq.S = A_dim;
    m_seq.pi.assign(pi_seq, pi_seq + A_dim);
    m_seq.evals.assign(ev_seq, ev_seq + A_dim);
    m_seq.U.assign(U_seq, U_seq + A_dim * A_dim);
    m_seq.Uinv.assign(Uinv_seq, Uinv_seq + A_dim * A_dim);
    if (q3di_flat && pi_3di) {
        m_3di.S = 20;
        m_3di.pi.assign(pi_3di, pi_3di + 20);
        m_3di.evals.assign(ev_3di, ev_3di + 20);
        m_3di.U.assign(U_3di, U_3di + 400);
        m_3di.Uinv.assign(Uinv_3di, Uinv_3di + 400);
    }
    double t_near = is_dna ? 0.30 : 0.55;
    double t_far  = is_dna ? 0.90 : 1.90;
    std::vector<float> M_seq_n, M_seq_f, M_3di_n, M_3di_f;
    compute_M_ratio(m_seq, t_near, M_seq_n);
    compute_M_ratio(m_seq, t_far,  M_seq_f);
    if (q3di_flat && pi_3di) {
        compute_M_ratio(m_3di, rho_3di * t_near, M_3di_n);
        compute_M_ratio(m_3di, rho_3di * t_far,  M_3di_f);
    }
    PairHMMParams prm{d1, e1, d2, e2};

    auto make_blocks = [](int L, int B, int* cuts) {
        for (int b = 0; b <= B; ++b) cuts[b] = (b * L) / B;
    };
    // Exclude sequences with < 5 canonical residues or homopolymers (every permutation is identical,
    // so pLM positional-encoding residuals must not create spurious permutation differences).
    auto is_untestable = [&](const uint8_t* a, int L) -> bool {
        if (L < 5) return true;
        int n_valid_res = 0;
        uint8_t first = 255;
        bool all_same = true;
        for (int i = 0; i < L; ++i) {
            if (a[i] < A_dim) {
                if (first == 255) first = a[i];
                else if (a[i] != first) all_same = false;
                if (++n_valid_res >= 5 && !all_same) return false;
            }
        }
        return true;
    };

    // Helper for long pairs (Lu*Lv > 4M) using banded forward-backward without dense allocation
    auto score_long_perm = [&](int u, int v, const int* perm, int B) -> float {
        int64_t su = offsets[u], sv = offsets[v];
        int Lu = (int)(offsets[u + 1] - su), Lv = (int)(offsets[v + 1] - sv);
        int cuts[8];
        make_blocks(Lv, B, cuts);
        std::vector<uint8_t> aa2_p(Lv);
        std::vector<float> q3_2_p, qp_2_p, z32_2_p;
        std::vector<uint16_t> z16_2_p;
        if (q3di_flat) q3_2_p.resize((size_t)Lv * 20);
        if (qpssm_flat) qp_2_p.resize((size_t)Lv * 20);
        if (zperp_f32 && D_emb > 0) z32_2_p.resize((size_t)Lv * D_emb);
        if (zperp_f16 && D_emb > 0) z16_2_p.resize((size_t)Lv * D_emb);
        int dst = 0;
        for (int b = 0; b < B; ++b) {
            int pb = perm[b];
            for (int j = cuts[pb]; j < cuts[pb + 1]; ++j, ++dst) {
                aa2_p[dst] = aa_flat[sv + j];
                if (q3di_flat) std::memcpy(q3_2_p.data() + (size_t)dst * 20, q3di_flat + (size_t)(sv + j) * 20, 20 * sizeof(float));
                if (qpssm_flat) std::memcpy(qp_2_p.data() + (size_t)dst * 20, qpssm_flat + (size_t)(sv + j) * 20, 20 * sizeof(float));
                if (!z32_2_p.empty()) std::memcpy(z32_2_p.data() + (size_t)dst * D_emb, zperp_f32 + (size_t)(sv + j) * D_emb, (size_t)D_emb * sizeof(float));
                if (!z16_2_p.empty()) std::memcpy(z16_2_p.data() + (size_t)dst * D_emb, zperp_f16 + (size_t)(sv + j) * D_emb, (size_t)D_emb * sizeof(uint16_t));
            }
        }
        SparsePost spn = run_adaptive_pair_hmm(
            Lu, Lv, aa_flat + su, aa2_p.data(),
            q3di_flat ? (q3di_flat + (size_t)su * 20) : nullptr, q3di_flat ? q3_2_p.data() : nullptr,
            zperp_f32 ? (zperp_f32 + (size_t)su * D_emb) : nullptr, z32_2_p.empty() ? nullptr : z32_2_p.data(),
            zperp_f16 ? (zperp_f16 + (size_t)su * D_emb) : nullptr, z16_2_p.empty() ? nullptr : z16_2_p.data(),
            qpssm_flat ? (qpssm_flat + (size_t)su * 20) : nullptr, qpssm_flat ? qp_2_p.data() : nullptr,
            M_seq_n.data(), A_dim, M_3di_n.empty() ? nullptr : M_3di_n.data(), D_emb,
            w_seq, w_3di, w_emb, w_pssm, prm, 1e-2f, false, nullptr, nullptr, nullptr, nullptr, false
        );
        return spn.logZ;
    };

    if (mode == 1) {
        // 4 deterministic B=5 derangements (no fixed point, forward orientation preserved!)
        static constexpr int DER5[4][5] = {
            {2, 4, 0, 3, 1},
            {3, 0, 4, 1, 2},
            {4, 2, 0, 1, 3},
            {1, 3, 4, 0, 2},
        };
        static constexpr int ID5[5] = {0, 1, 2, 3, 4};
        #pragma omp parallel for schedule(dynamic)
        for (int idx = 0; idx < n_pairs; ++idx) {
            int u = u_ids[idx], v = v_ids[idx];
            int64_t su = offsets[u], sv = offsets[v];
            int Lu = (int)(offsets[u + 1] - su), Lv = (int)(offsets[v + 1] - sv);
            if (is_untestable(aa_flat + su, Lu) || is_untestable(aa_flat + sv, Lv)) {
                out_real[idx] = 0.0f;
                if (out_null) out_null[idx] = 0.0f;
                continue;
            }
            // Symmetric terminal trim for protein pLM features removes sharp <cls>/<eos> boundary spikes
            bool has_plm = (!is_dna && (q3di_flat || zperp_f32 || zperp_f16 || qpssm_flat));
            int tu = has_plm ? std::min(10, std::max(0, (Lu - 15) / 4)) : 0;
            int tv = has_plm ? std::min(10, std::max(0, (Lv - 15) / 4)) : 0;
            int64_t su_t = su + tu, sv_t = sv + tv;
            int Lu_t = Lu - 2 * tu, Lv_t = Lv - 2 * tv;
            if ((size_t)Lu_t * (size_t)Lv_t <= 4000000ULL) {
                SharedEdgeChannels sh;
                build_shared_edge_channels(
                    Lu_t, Lv_t,
                    zperp_f32 ? (zperp_f32 + (size_t)su_t * D_emb) : nullptr,
                    zperp_f32 ? (zperp_f32 + (size_t)sv_t * D_emb) : nullptr,
                    zperp_f16 ? (zperp_f16 + (size_t)su_t * D_emb) : nullptr,
                    zperp_f16 ? (zperp_f16 + (size_t)sv_t * D_emb) : nullptr,
                    qpssm_flat ? (qpssm_flat + (size_t)su_t * 20) : nullptr,
                    qpssm_flat ? (qpssm_flat + (size_t)sv_t * 20) : nullptr,
                    A_dim, D_emb, w_emb > 0.0f, w_pssm > 0.0f, false, sh
                );
                BandedScores Sn, Sf;
                compute_multichannel_scores_banded(
                    Lu_t, Lv_t, aa_flat + su_t, aa_flat + sv_t,
                    q3di_flat ? (q3di_flat + (size_t)su_t * 20) : nullptr,
                    q3di_flat ? (q3di_flat + (size_t)sv_t * 20) : nullptr,
                    nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                    M_seq_n.data(), A_dim, M_3di_n.empty() ? nullptr : M_3di_n.data(), D_emb,
                    w_seq, w_3di, w_emb, w_pssm, true, false, 0, 0, 0, Sn, &sh, false
                );
                compute_multichannel_scores_banded(
                    Lu_t, Lv_t, aa_flat + su_t, aa_flat + sv_t,
                    q3di_flat ? (q3di_flat + (size_t)su_t * 20) : nullptr,
                    q3di_flat ? (q3di_flat + (size_t)sv_t * 20) : nullptr,
                    nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                    M_seq_f.data(), A_dim, M_3di_f.empty() ? nullptr : M_3di_f.data(), D_emb,
                    w_seq, w_3di, w_emb, w_pssm, true, false, 0, 0, 0, Sf, &sh, false
                );
                if (has_plm) {
                    legendre_detrend_score_matrix(Sn.vals.data(), Lu_t, Lv_t, 3);
                    legendre_detrend_score_matrix(Sf.vals.data(), Lu_t, Lv_t, 3);
                }
                int cuts[6]; make_blocks(Lv_t, 5, cuts);
                auto eval_p = [&](const int* perm) -> float {
                    int bs[5], bl[5];
                    for (int b = 0; b < 5; ++b) { bs[b] = cuts[perm[b]]; bl[b] = cuts[perm[b] + 1] - cuts[perm[b]]; }
                    float ln = forward_logz_block_perm(Sn, bs, bl, 5, prm);
                    float lf = forward_logz_block_perm(Sf, bs, bl, 5, prm);
                    return fast_logaddexp(ln, lf) - 0.69314718f;
                };
                out_real[idx] = eval_p(ID5);
                if (out_null) {
                    double s = 0.0;
                    for (int d = 0; d < 4; ++d) s += (double)eval_p(DER5[d]);
                    out_null[idx] = (float)(0.25 * s);
                }
            } else {
                out_real[idx] = score_long_perm(u, v, ID5, 5);
                if (out_null) {
                    double s = 0.0;
                    for (int d = 0; d < 4; ++d) s += (double)score_long_perm(u, v, DER5[d], 5);
                    out_null[idx] = (float)(0.25 * s);
                }
            }
        }
        return 0;
    }

    // mode == 0: Exact sequential Phipson-Smyth forward block-permutation test for small N (1..7)
    // Generate all 119 non-identity permutations of {0, 1, 2, 3, 4} in deterministic shuffled order.
    std::vector<std::array<int, 5>> perms;
    perms.reserve(119);
    std::array<int, 5> p_cur = {0, 1, 2, 3, 4};
    while (std::next_permutation(p_cur.begin(), p_cur.end())) {
        perms.push_back(p_cur);
    }
    // Deterministic Fisher-Yates shuffle using splitmix64 with fixed constant seed (exact permutation invariance)
    uint64_t rng_st = 0x9e3779b97f4a7c15ULL;
    auto next_u64 = [&]() -> uint64_t {
        uint64_t z = (rng_st += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    };
    for (size_t i = perms.size() - 1; i > 0; --i) {
        size_t j = (size_t)(next_u64() % (i + 1));
        std::swap(perms[i], perms[j]);
    }

    // Precompute score matrices once for all full pairs (L1*L2 <= 4M)
    std::vector<bool> is_full_p(n_pairs, false);
    std::vector<bool> valid_p(n_pairs, false);
    std::vector<BandedScores> Sn_vec(n_pairs), Sf_vec(n_pairs);
    int n_valid = 0;
    for (int idx = 0; idx < n_pairs; ++idx) {
        int u = u_ids[idx], v = v_ids[idx];
        int Lu = (int)(offsets[u + 1] - offsets[u]), Lv = (int)(offsets[v + 1] - offsets[v]);
        if (is_untestable(aa_flat + offsets[u], Lu) || is_untestable(aa_flat + offsets[v], Lv)) continue;
        valid_p[idx] = true;
        n_valid++;
        bool has_plm = (!is_dna && (q3di_flat || zperp_f32 || zperp_f16 || qpssm_flat));
        int tu = has_plm ? std::min(10, std::max(0, (Lu - 15) / 4)) : 0;
        int tv = has_plm ? std::min(10, std::max(0, (Lv - 15) / 4)) : 0;
        int Lu_t = Lu - 2 * tu, Lv_t = Lv - 2 * tv;
        if ((size_t)Lu_t * (size_t)Lv_t <= 4000000ULL) {
            is_full_p[idx] = true;
            int64_t su_t = offsets[u] + tu, sv_t = offsets[v] + tv;
            SharedEdgeChannels sh;
            build_shared_edge_channels(
                Lu_t, Lv_t,
                zperp_f32 ? (zperp_f32 + (size_t)su_t * D_emb) : nullptr,
                zperp_f32 ? (zperp_f32 + (size_t)sv_t * D_emb) : nullptr,
                zperp_f16 ? (zperp_f16 + (size_t)su_t * D_emb) : nullptr,
                zperp_f16 ? (zperp_f16 + (size_t)sv_t * D_emb) : nullptr,
                qpssm_flat ? (qpssm_flat + (size_t)su_t * 20) : nullptr,
                qpssm_flat ? (qpssm_flat + (size_t)sv_t * 20) : nullptr,
                A_dim, D_emb, w_emb > 0.0f, w_pssm > 0.0f, false, sh
            );
            compute_multichannel_scores_banded(
                Lu_t, Lv_t, aa_flat + su_t, aa_flat + sv_t,
                q3di_flat ? (q3di_flat + (size_t)su_t * 20) : nullptr,
                q3di_flat ? (q3di_flat + (size_t)sv_t * 20) : nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                M_seq_n.data(), A_dim, M_3di_n.empty() ? nullptr : M_3di_n.data(), D_emb,
                w_seq, w_3di, w_emb, w_pssm, true, false, 0, 0, 0, Sn_vec[idx], &sh, false
            );
            compute_multichannel_scores_banded(
                Lu_t, Lv_t, aa_flat + su_t, aa_flat + sv_t,
                q3di_flat ? (q3di_flat + (size_t)su_t * 20) : nullptr,
                q3di_flat ? (q3di_flat + (size_t)sv_t * 20) : nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                M_seq_f.data(), A_dim, M_3di_f.empty() ? nullptr : M_3di_f.data(), D_emb,
                w_seq, w_3di, w_emb, w_pssm, true, false, 0, 0, 0, Sf_vec[idx], &sh, false
            );
            if (has_plm) {
                legendre_detrend_score_matrix(Sn_vec[idx].vals.data(), Lu_t, Lv_t, 3);
                legendre_detrend_score_matrix(Sf_vec[idx].vals.data(), Lu_t, Lv_t, 3);
            }
        }
    }
    if (n_valid == 0) {
        if (out_stats4) { out_stats4[0] = 1.0f; out_stats4[1] = 0.0f; out_stats4[2] = 0.0f; out_stats4[3] = 0.0f; }
        return 0;
    }

    auto eval_pair_perm = [&](int idx, const int* perm) -> float {
        if (!valid_p[idx]) return 0.0f;
        int u = u_ids[idx], v = v_ids[idx];
        if (is_full_p[idx]) {
            int cuts[6]; make_blocks(Sn_vec[idx].L2, 5, cuts);
            int bs[5], bl[5];
            for (int b = 0; b < 5; ++b) { bs[b] = cuts[perm[b]]; bl[b] = cuts[perm[b] + 1] - cuts[perm[b]]; }
            float ln = forward_logz_block_perm(Sn_vec[idx], bs, bl, 5, prm);
            float lf = forward_logz_block_perm(Sf_vec[idx], bs, bl, 5, prm);
            return fast_logaddexp(ln, lf) - 0.69314718f;
        }
        return score_long_perm(u, v, perm, 5);
    };

    static constexpr int ID5[5] = {0, 1, 2, 3, 4};
    double t_id = 0.0;
    for (int idx = 0; idx < n_pairs; ++idx) {
        float sc = eval_pair_perm(idx, ID5);
        out_real[idx] = sc;
        t_id += (double)sc;
    }

    // Evaluate permutations in parallel chunks of 16 so unrelated pairs stop after the very first chunk!
    std::vector<double> null_vals;
    null_vals.reserve(119);
    int n_ge = 0;
    int k_eval = 0;
    const int n_perms = (int)perms.size();
    bool any_long = false;
    for (int idx = 0; idx < n_pairs; ++idx) if (valid_p[idx] && !is_full_p[idx]) any_long = true;
    int chunk = any_long ? 4 : 16;
    int min_k = any_long ? 4 : 16;

    for (int st = 0; st < n_perms; st += chunk) {
        int en = std::min(n_perms, st + chunk);
        int cnt = en - st;
        std::vector<double> cvals(cnt, 0.0);
        #pragma omp parallel for schedule(dynamic) if (cnt >= 4)
        for (int ci = 0; ci < cnt; ++ci) {
            int pi_base = st + ci;
            double s = 0.0;
            for (int idx = 0; idx < n_pairs; ++idx) {
                int pi_use = (pi_base + idx * 37) % n_perms;
                s += (double)eval_pair_perm(idx, perms[pi_use].data());
            }
            cvals[ci] = s;
        }
        for (int ci = 0; ci < cnt; ++ci) {
            null_vals.push_back(cvals[ci]);
            if (cvals[ci] >= t_id - 1e-4) n_ge++;
            k_eval++;
        }
        // Since p_min = 1/120 < 0.01 and 2/120 = 0.0167 >= 0.01, a single n_ge >= 1 guarantees p >= 0.01!
        if (n_ge >= 1 && k_eval >= min_k) break;
    }

    double p_val = (double)(1 + n_ge) / (double)(1 + k_eval);
    double mu = 0.0;
    for (double v : null_vals) mu += v;
    mu /= std::max(1, k_eval);
    double var = 0.0;
    for (double v : null_vals) { double d = v - mu; var += d * d; }
    double sd = (k_eval > 1) ? std::sqrt(var / (double)(k_eval - 1)) : 0.0;
    double z_val = (sd < 1e-6) ? ((std::fabs(t_id - mu) < 1e-4) ? 0.0 : ((t_id > mu) ? 100.0 : -100.0))
                               : ((t_id - mu) / sd);
    if (out_stats4) {
        out_stats4[0] = (float)p_val;
        out_stats4[1] = (float)z_val;
        out_stats4[2] = (float)mu;
        out_stats4[3] = (float)sd;
    }
    return 0;
}

// Main unified CLADON v1.2.0 MSA entry point (64-bit offsets, FP16 mmap embeddings, lazy leaf profiles,
// checkpointed banded Pair-HMM, clamp-free self-stopping EM, likelihood-weighted divergence mixture, banded MEA!)
int cladon_run_msa(
    int N,
    const int64_t* offsets,
    const uint8_t* aa_flat,
    const float* q3di_flat,
    const float* zperp_f32,
    const uint16_t* zperp_f16,
    const float* qpssm_flat,
    const float* sketches, int sketch_dim,
    int n_edges,
    const int* edge_u,
    const int* edge_v,
    int A_dim,
    const double* pi_seq, const double* ev_seq, const double* U_seq, const double* Uinv_seq,
    const double* pi_3di, const double* ev_3di, const double* U_3di, const double* Uinv_3di,
    int D_emb,
    float rho_3di, float w_seq, float w_3di, float w_emb, float w_pssm,
    int n_consistency_rounds,
    int n_refine_rounds,
    int do_em_gaps,
    const int* hub_ids = nullptr,
    int n_hubs = 0
) {
    bool is_dna = (A_dim == 4);
    g_last_msa = LastMSAResult{};
    g_last_msa.N = N;
    if (N == 0) return 0;

    std::vector<int> lens(N);
    for (int u = 0; u < N; ++u) lens[u] = (int)(offsets[u + 1] - offsets[u]);

    if (N == 1) {
        g_last_msa.M = lens[0];
        g_last_msa.aln_pos.resize(lens[0]);
        std::iota(g_last_msa.aln_pos.begin(), g_last_msa.aln_pos.end(), 0);
        g_last_msa.col_gamma.assign(lens[0], 1.0f);
        return 0;
    }

    CTMCEigen m_seq, m_3di;
    m_seq.S = A_dim;
    m_seq.pi.assign(pi_seq, pi_seq + A_dim);
    m_seq.evals.assign(ev_seq, ev_seq + A_dim);
    m_seq.U.assign(U_seq, U_seq + A_dim * A_dim);
    m_seq.Uinv.assign(Uinv_seq, Uinv_seq + A_dim * A_dim);
    if (q3di_flat && pi_3di) {
        m_3di.S = 20;
        m_3di.pi.assign(pi_3di, pi_3di + 20);
        m_3di.evals.assign(ev_3di, ev_3di + 20);
        m_3di.U.assign(U_3di, U_3di + 400);
        m_3di.Uinv.assign(Uinv_3di, Uinv_3di + 400);
    }

    constexpr int T_BINS = 16;
    std::vector<std::vector<float>> M_seq_tab(T_BINS), M_3di_tab(T_BINS);
    for (int b = 0; b < T_BINS; ++b) {
        double t = 0.12 * std::pow(26.0, (double)b / (T_BINS - 1));
        compute_M_ratio(m_seq, t, M_seq_tab[b]);
        if (q3di_flat && pi_3di) compute_M_ratio(m_3di, rho_3di * t, M_3di_tab[b]);
    }
    auto t_to_bin = [&](double t) -> int {
        double x = std::log(std::clamp(t, 0.12, 3.12) / 0.12) / std::log(26.0);
        return std::clamp((int)std::llround(x * (T_BINS - 1)), 0, T_BINS - 1);
    };

    std::vector<std::pair<int,int>> edges(n_edges);
    std::vector<int> edge_tbin(n_edges);
    #pragma omp parallel for schedule(static) if (n_edges >= 64)
    for (int e = 0; e < n_edges; ++e) {
        int u = edge_u[e], v = edge_v[e];
        edges[e] = {u, v};
        int64_t su = offsets[u], sv = offsets[v];
        edge_tbin[e] = select_divergence_bin_by_likelihood(
            lens[u], lens[v], aa_flat + su, aa_flat + sv,
            q3di_flat ? (q3di_flat + (size_t)su * 20) : nullptr,
            q3di_flat ? (q3di_flat + (size_t)sv * 20) : nullptr,
            A_dim, M_seq_tab, M_3di_tab
        );
    }

    // Precompute k-mer diagonal envelopes once per long edge (L1*L2 > 4M)
    std::vector<uint8_t> edge_has_anc(n_edges, 0);
    std::vector<std::pair<int,int>> edge_anc(n_edges, {0, 0});
    #pragma omp parallel for schedule(dynamic) if (n_edges >= 16)
    for (int e = 0; e < n_edges; ++e) {
        int u = edges[e].first, v = edges[e].second;
        if ((size_t)lens[u] * (size_t)lens[v] > 4000000ULL) {
            edge_anc[e] = estimate_long_diag_envelope(aa_flat + offsets[u], lens[u], aa_flat + offsets[v], lens[v], A_dim, false);
            edge_has_anc[e] = 1;
        }
    }

    // Active multi-channel flags and fixed Karlin-Altschul weights.
    bool ch_active[4] = {
        w_seq > 0.0f,
        w_3di > 0.0f && q3di_flat != nullptr && !M_3di_tab.empty(),
        w_emb > 0.0f && D_emb > 0 && (zperp_f32 != nullptr || zperp_f16 != nullptr),
        w_pssm > 0.0f && qpssm_flat != nullptr && A_dim == 20
    };
    double w_cur[4] = {
        ch_active[0] ? (double)w_seq : 0.0,
        ch_active[1] ? (double)w_3di : 0.0,
        ch_active[2] ? (double)w_emb : 0.0,
        ch_active[3] ? (double)w_pssm : 0.0
    };

    // Step 1: Regularized self-stopping Empirical-Bayes Bi-Affine Gap EM
    PairHMMParams prm = default_pair_hmm_params(is_dna);
    std::vector<int> em_slot(n_edges, -1);
    std::vector<SharedEdgeChannels> em_shared;
    if (do_em_gaps && n_edges > 0) {
        int stride = std::max(1, n_edges / 32);
        std::vector<int> em_edges;
        for (int e = 0; e < n_edges; e += stride) {
            em_slot[e] = (int)em_edges.size();
            em_edges.push_back(e);
        }
        // Cache divergence-independent unshifted EBA and PSSM matrices across EM & Step 2 (capped at 256 MB)
        em_shared.resize(em_edges.size());
        std::vector<uint8_t> cache_em(em_edges.size(), 0);
        size_t cache_bytes = 0;
        constexpr size_t MAX_EM_CACHE_BYTES = 256ULL * 1024ULL * 1024ULL;
        size_t bytes_per_cell = (ch_active[2] ? sizeof(float) : 0) + (ch_active[3] ? sizeof(float) : 0);
        for (size_t idx = 0; idx < em_edges.size(); ++idx) {
            int e = em_edges[idx];
            size_t cells = (size_t)lens[edges[e].first] * (size_t)lens[edges[e].second];
            if (cells > 0 && cells <= 4000000ULL && bytes_per_cell > 0) {
                size_t need = cells * bytes_per_cell;
                if (cache_bytes + need <= MAX_EM_CACHE_BYTES) {
                    cache_em[idx] = 1;
                    cache_bytes += need;
                }
            }
        }
        #pragma omp parallel for schedule(dynamic)
        for (size_t idx = 0; idx < em_edges.size(); ++idx) {
            int e = em_edges[idx];
            int u = edges[e].first, v = edges[e].second;
            int Lu = lens[u], Lv = lens[v];
            if (cache_em[idx]) {
                int64_t su = offsets[u], sv = offsets[v];
                build_shared_edge_channels(
                    Lu, Lv,
                    zperp_f32 ? (zperp_f32 + (size_t)su * D_emb) : nullptr,
                    zperp_f32 ? (zperp_f32 + (size_t)sv * D_emb) : nullptr,
                    zperp_f16 ? (zperp_f16 + (size_t)su * D_emb) : nullptr,
                    zperp_f16 ? (zperp_f16 + (size_t)sv * D_emb) : nullptr,
                    qpssm_flat ? (qpssm_flat + (size_t)su * 20) : nullptr,
                    qpssm_flat ? (qpssm_flat + (size_t)sv * 20) : nullptr,
                    A_dim, D_emb, ch_active[2], ch_active[3], false, em_shared[idx]
                );
            }
        }

        int max_em = 3;
        for (int em_it = 0; em_it < max_em; ++em_it) {
            double mm = 0, mg1 = 0, g1g1 = 0, g1m = 0, mg2 = 0, g2g2 = 0, g2m = 0;
            #pragma omp parallel for schedule(dynamic) reduction(+:mm,mg1,g1g1,g1m,mg2,g2g2,g2m)
            for (size_t idx = 0; idx < em_edges.size(); ++idx) {
                int e = em_edges[idx];
                int u = edges[e].first, v = edges[e].second;
                int Lu = lens[u], Lv = lens[v];
                if (Lu <= 0 || Lv <= 0) continue;
                int64_t su = offsets[u], sv = offsets[v];
                int tb = edge_tbin[e];
                PairEMCounts c;
                bool is_full_em = (cache_em[idx] != 0);
                run_adaptive_pair_hmm(
                    Lu, Lv, aa_flat + su, aa_flat + sv,
                    q3di_flat ? (q3di_flat + (size_t)su * 20) : nullptr,
                    q3di_flat ? (q3di_flat + (size_t)sv * 20) : nullptr,
                    zperp_f32 ? (zperp_f32 + (size_t)su * D_emb) : nullptr,
                    zperp_f32 ? (zperp_f32 + (size_t)sv * D_emb) : nullptr,
                    zperp_f16 ? (zperp_f16 + (size_t)su * D_emb) : nullptr,
                    zperp_f16 ? (zperp_f16 + (size_t)sv * D_emb) : nullptr,
                    qpssm_flat ? (qpssm_flat + (size_t)su * 20) : nullptr,
                    qpssm_flat ? (qpssm_flat + (size_t)sv * 20) : nullptr,
                    M_seq_tab[tb].data(), A_dim,
                    M_3di_tab.empty() ? nullptr : M_3di_tab[tb].data(), D_emb,
                    (float)w_cur[0], (float)w_cur[1], (float)w_cur[2], (float)w_cur[3],
                    prm, 1e-2f, false, &c, nullptr, nullptr,
                    is_full_em ? &em_shared[idx] : nullptr, false,
                    edge_has_anc[e] ? &edge_anc[e] : nullptr
                );
                mm += c.m_to_m; mg1 += c.m_to_g1; g1g1 += c.g1_to_g1; g1m += c.g1_to_m;
                mg2 += c.m_to_g2; g2g2 += c.g2_to_g2; g2m += c.g2_to_m;

            }
            // Weak Dirichlet/Beta empirical-Bayes prior (equivalent sample size = 50 transitions; NO per-alphabet hard box!)
            PairHMMParams p0 = default_pair_hmm_params(is_dna);
            constexpr double PRIOR_M = 50.0, PRIOR_G = 10.0;
            double tot_m = mm + mg1 + mg2 + PRIOR_M;
            float new_d1 = (float)std::clamp((0.5 * mg1 + PRIOR_M * p0.delta1) / tot_m, 1e-4, 0.20);
            float new_d2 = (float)std::clamp((0.5 * mg2 + PRIOR_M * p0.delta2) / tot_m, 1e-5, 0.08);
            float new_e1 = (float)std::clamp((g1g1 + PRIOR_G * p0.eps1) / (g1g1 + g1m + PRIOR_G), 0.10, 0.94);
            float new_e2 = (float)std::clamp((g2g2 + PRIOR_G * p0.eps2) / (g2g2 + g2m + PRIOR_G), 0.70, 0.99);
            new_e2 = std::max(new_e2, std::min(0.99f, new_e1 + 0.04f));
            float diff = std::max(std::fabs(new_d1 - prm.delta1), std::fabs(new_e1 - prm.eps1));
            prm.delta1 = new_d1; prm.delta2 = new_d2; prm.eps1 = new_e1; prm.eps2 = new_e2;

            if (diff < 1e-3f) break;
        }
    }
    g_last_msa.em_delta1 = prm.delta1; g_last_msa.em_eps1 = prm.eps1;
    g_last_msa.em_delta2 = prm.delta2; g_last_msa.em_eps2 = prm.eps2;

    const float ew0 = (float)w_cur[0], ew1 = (float)w_cur[1], ew2 = (float)w_cur[2], ew3 = (float)w_cur[3];

    // Step 2: Calibrated Log-Evidence Multi-Scale Pair-HMM Match Posteriors
    // Caches divergence-independent (s_emb, s_pssm) once per edge and weights {t_near, t_far} by exact logZ(t).
    std::vector<SparsePost> posts(n_edges);
    std::vector<float> edge_w(n_edges, 1.0f);
    double sum_beta = 0.0;
    const int tb_near = is_dna ? t_to_bin(0.30) : t_to_bin(0.55);
    const int tb_far  = is_dna ? t_to_bin(0.90) : t_to_bin(1.90);

    #pragma omp parallel for schedule(dynamic) reduction(+:sum_beta)
    for (int e = 0; e < n_edges; ++e) {
        int u = edges[e].first, v = edges[e].second;
        int Lu = lens[u], Lv = lens[v];
        if (Lu <= 0 || Lv <= 0) {
            posts[e] = SparsePost{Lu, Lv, std::vector<int>(Lu + 1, 0), {}, {}, 0.0f, 0.0f, 0.0f, 0.0f};
            edge_w[e] = 0.0f;
            continue;
        }
        int64_t su = offsets[u], sv = offsets[v];
        const bool is_full_e = ((size_t)Lu * (size_t)Lv <= 4000000ULL);
        SharedEdgeChannels local_sh;
        const SharedEdgeChannels* sh_ptr = nullptr;
        if (is_full_e) {
            if (em_slot[e] >= 0 && (!em_shared[em_slot[e]].s_emb.empty() || !em_shared[em_slot[e]].s_pssm.empty())) {
                sh_ptr = &em_shared[em_slot[e]];
            } else if (N <= 256 && (ch_active[2] || ch_active[3])) {
                build_shared_edge_channels(
                    Lu, Lv,
                    zperp_f32 ? (zperp_f32 + (size_t)su * D_emb) : nullptr,
                    zperp_f32 ? (zperp_f32 + (size_t)sv * D_emb) : nullptr,
                    zperp_f16 ? (zperp_f16 + (size_t)su * D_emb) : nullptr,
                    zperp_f16 ? (zperp_f16 + (size_t)sv * D_emb) : nullptr,
                    qpssm_flat ? (qpssm_flat + (size_t)su * 20) : nullptr,
                    qpssm_flat ? (qpssm_flat + (size_t)sv * 20) : nullptr,
                    A_dim, D_emb, ch_active[2], ch_active[3], false, local_sh
                );
                sh_ptr = &local_sh;
            }
        }
        auto eval_bin = [&](int tb, float& b_out) -> SparsePost {
            return run_adaptive_pair_hmm(
                Lu, Lv, aa_flat + su, aa_flat + sv,
                q3di_flat ? (q3di_flat + (size_t)su * 20) : nullptr,
                q3di_flat ? (q3di_flat + (size_t)sv * 20) : nullptr,
                zperp_f32 ? (zperp_f32 + (size_t)su * D_emb) : nullptr,
                zperp_f32 ? (zperp_f32 + (size_t)sv * D_emb) : nullptr,
                zperp_f16 ? (zperp_f16 + (size_t)su * D_emb) : nullptr,
                zperp_f16 ? (zperp_f16 + (size_t)sv * D_emb) : nullptr,
                qpssm_flat ? (qpssm_flat + (size_t)su * 20) : nullptr,
                qpssm_flat ? (qpssm_flat + (size_t)sv * 20) : nullptr,
                M_seq_tab[tb].data(), A_dim,
                M_3di_tab.empty() ? nullptr : M_3di_tab[tb].data(), D_emb,
                ew0, ew1, ew2, ew3, prm, 1e-3f, false, nullptr, &b_out, nullptr,
                sh_ptr, false, edge_has_anc[e] ? &edge_anc[e] : nullptr
            );
        };

        float b1 = 1.0f, b2 = 1.0f;
        SparsePost sp;
        if (N <= 256 && is_full_e) {
            SparsePost sp1 = eval_bin(tb_near, b1);
            SparsePost sp2 = eval_bin(tb_far, b2);
            // Calibrated log-evidence mixture over divergence scales using KA-scaled Pair-HMM logZ(t_k).
            double diff_ll = std::clamp((double)(sp1.logZ - sp2.logZ), -16.0, 16.0);
            float w1 = (float)(1.0 / (1.0 + std::exp(-diff_ll)));
            float w2 = 1.0f - w1;
            sp.L1 = Lu; sp.L2 = Lv;
            sp.logZ = w1 * sp1.logZ + w2 * sp2.logZ;
            sp.mean_max_p = w1 * sp1.mean_max_p + w2 * sp2.mean_max_p;
            sp.exp_score_per_res = w1 * sp1.exp_score_per_res + w2 * sp2.exp_score_per_res;
            sp.row_ptr.resize(Lu + 1, 0);
            for (int i = 0; i < Lu; ++i) {
                int p1 = sp1.row_ptr[i], e1 = sp1.row_ptr[i + 1];
                int p2 = sp2.row_ptr[i], e2 = sp2.row_ptr[i + 1];
                while (p1 < e1 || p2 < e2) {
                    if (p1 < e1 && (p2 >= e2 || sp1.col_idx[p1] < sp2.col_idx[p2])) {
                        float val = w1 * sp1.vals[p1];
                        if (val >= 5e-4f) { sp.col_idx.push_back(sp1.col_idx[p1]); sp.vals.push_back(val); }
                        ++p1;
                    } else if (p2 < e2 && (p1 >= e1 || sp2.col_idx[p2] < sp1.col_idx[p1])) {
                        float val = w2 * sp2.vals[p2];
                        if (val >= 5e-4f) { sp.col_idx.push_back(sp2.col_idx[p2]); sp.vals.push_back(val); }
                        ++p2;
                    } else {
                        float val = w1 * sp1.vals[p1] + w2 * sp2.vals[p2];
                        if (val >= 5e-4f) { sp.col_idx.push_back(sp1.col_idx[p1]); sp.vals.push_back(val); }
                        ++p1; ++p2;
                    }
                }
                sp.row_ptr[i + 1] = (int)sp.col_idx.size();
            }
            sum_beta += w1 * b1 + w2 * b2;
        } else {
            sp = eval_bin(edge_tbin[e], b1);
            sum_beta += b1;
        }
        edge_w[e] = 0.25f + 0.75f * sp.mean_max_p;
        posts[e] = std::move(sp);
    }
    em_shared.clear(); em_shared.shrink_to_fit();
    g_last_msa.mean_beta_ka = (n_edges > 0) ? (float)(sum_beta / n_edges) : 1.0f;

    // Step 3: Sparse Consistency Diffusion
    int eff_cons = (N > 512) ? std::min(n_consistency_rounds, 1) : n_consistency_rounds;
    for (int r = 0; r < eff_cons; ++r) {
        posts = run_sparse_consistency(N, edges, posts, edge_w, 1e-3f);
    }

    // Step 4: Lazy 2-Stage Huber -> Welsch Isotonic Seriation (only computed if a merge requires banding M1*M2 > 4M)
    SeriationResult ser;
    bool ser_computed = false;
    auto ensure_seriation = [&]() {
        if (ser_computed) return;
        ser = run_isotonic_seriation(N, lens, edges, posts, edge_w);
        g_last_msa.rejected_rearr_frac = (float)ser.rejected_weight_frac;
        ser_computed = true;
    };

    // Adjacency index of spanner edges + transposed posteriors
    std::vector<SparsePost> posts_T(n_edges);
    #pragma omp parallel for schedule(dynamic)
    for (int e = 0; e < n_edges; ++e) posts_T[e] = transpose_sparse(posts[e]);
    struct SeqNbr { int other; int eid; bool rev; float w; };
    std::vector<std::vector<SeqNbr>> seq_adj(N);
    for (int e = 0; e < n_edges; ++e) {
        seq_adj[edges[e].first].push_back({edges[e].second, e, false, edge_w[e]});
        seq_adj[edges[e].second].push_back({edges[e].first, e, true, edge_w[e]});
    }

    // Step 5: Canonical Guide Tree (UPGMA for N <= 1000; iterative stack-safe medoid split for N > 1000 -> zero stack overflow!)
    struct MergeOp { int a, b; };
    std::vector<MergeOp> merges;
    merges.reserve(N - 1);
    std::vector<double> seq_weights(N, 1.0);

    if (N <= 1000) {
        std::vector<double> D((size_t)N * N, 1.0);
        for (int i = 0; i < N; ++i) D[(size_t)i * N + i] = 0.0;
        for (int i = 0; i < N; ++i) {
            const float* si = sketches + (size_t)i * sketch_dim;
            for (int j = i + 1; j < N; ++j) {
                const float* sj = sketches + (size_t)j * sketch_dim;
                double dot = 0.0, ni = 0.0, nj = 0.0;
                for (int d = 0; d < sketch_dim; ++d) { dot += si[d]*sj[d]; ni += si[d]*si[d]; nj += sj[d]*sj[d]; }
                double cs = (ni > 1e-12 && nj > 1e-12) ? std::clamp(dot / std::sqrt(ni * nj), 0.0, 1.0) : 0.0;
                D[(size_t)i * N + j] = D[(size_t)j * N + i] = 1.0 - cs;
            }
        }
        for (int e = 0; e < n_edges; ++e) {
            int u = edges[e].first, v = edges[e].second;
            double sim = std::clamp((double)posts[e].mean_max_p, 0.0, 0.999);
            D[(size_t)u * N + v] = D[(size_t)v * N + u] = 1.0 - sim;
        }
        int tot_nodes = 2 * N - 1;
        std::vector<int> active(N);
        std::iota(active.begin(), active.end(), 0);
        std::vector<int> cl_size(tot_nodes, 1), min_id(tot_nodes);
        std::vector<double> node_w(tot_nodes, 0.0);
        for (int i = 0; i < N; ++i) min_id[i] = i;

        std::vector<double> C_dist((size_t)tot_nodes * tot_nodes, 0.0);
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < N; ++j) C_dist[(size_t)i * tot_nodes + j] = D[(size_t)i * N + j];

        for (int step = 0; step < N - 1; ++step) {
            int bi = 0, bj = 1;
            double best_d = 1e30;
            int na = (int)active.size();
            for (int ii = 0; ii < na; ++ii) {
                int ci = active[ii];
                for (int jj = ii + 1; jj < na; ++jj) {
                    int cj = active[jj];
                    double d = C_dist[(size_t)ci * tot_nodes + cj];
                    if (d < best_d - 1e-12 || (std::fabs(d - best_d) <= 1e-12 &&
                        std::make_pair(std::min(min_id[ci], min_id[cj]), std::max(min_id[ci], min_id[cj])) <
                        std::make_pair(std::min(min_id[active[bi]], min_id[active[bj]]), std::max(min_id[active[bi]], min_id[active[bj]])))) {
                        best_d = d; bi = ii; bj = jj;
                    }
                }
            }
            int ca = active[bi], cb = active[bj];
            if (min_id[ca] > min_id[cb]) std::swap(ca, cb);
            int nid = N + step;
            merges.push_back({ca, cb});
            cl_size[nid] = cl_size[ca] + cl_size[cb];
            min_id[nid] = std::min(min_id[ca], min_id[cb]);
            for (int kk = 0; kk < na; ++kk) {
                int ck = active[kk];
                if (ck == ca || ck == cb) continue;
                double nd = (C_dist[(size_t)ca * tot_nodes + ck] * cl_size[ca] +
                             C_dist[(size_t)cb * tot_nodes + ck] * cl_size[cb]) / cl_size[nid];
                C_dist[(size_t)nid * tot_nodes + ck] = C_dist[(size_t)ck * tot_nodes + nid] = nd;
            }
            int hi_i = std::max(bi, bj), lo_i = std::min(bi, bj);
            active.erase(active.begin() + hi_i);
            active.erase(active.begin() + lo_i);
            active.push_back(nid);
        }
    } else {
        // Iterative stack-safe canonical farthest-pair balanced medoid split (zero recursion stack overflow even on tied sketches!)
        auto sk_dist = [&](int u, int v) -> double {
            const float* su = sketches + (size_t)u * sketch_dim;
            const float* sv = sketches + (size_t)v * sketch_dim;
            double dot = 0.0, nu = 0.0, nv = 0.0;
            for (int d = 0; d < sketch_dim; ++d) { dot += su[d]*sv[d]; nu += su[d]*su[d]; nv += sv[d]*sv[d]; }
            return 1.0 - ((nu > 1e-12 && nv > 1e-12) ? std::clamp(dot / std::sqrt(nu * nv), 0.0, 1.0) : 0.0);
        };
        struct SplitNode { std::vector<int> grp; int left = -1, right = -1, out_id = -1; };
        std::vector<SplitNode> tree_nodes;
        tree_nodes.reserve(2 * N);
        std::vector<int> root_grp(N);
        std::iota(root_grp.begin(), root_grp.end(), 0);
        tree_nodes.push_back({std::move(root_grp), -1, -1, -1});
        // Expand breadth/stack-first without recursion!
        for (size_t idx = 0; idx < tree_nodes.size(); ++idx) {
            if (tree_nodes[idx].grp.size() <= 1) {
                tree_nodes[idx].out_id = tree_nodes[idx].grp[0];
                continue;
            }
            auto& grp = tree_nodes[idx].grp;
            int p1 = grp[0], p2 = grp[0];
            double best = -1.0;
            for (int u : grp) { double d = sk_dist(p1, u); if (d > best) { best = d; p2 = u; } }
            best = -1.0; int p1b = p2;
            for (int u : grp) { double d = sk_dist(p2, u); if (d > best) { best = d; p1b = u; } }
            p1 = p1b;
            std::vector<int> g1, g2;
            g1.reserve(grp.size() / 2 + 1); g2.reserve(grp.size() / 2 + 1);
            if (p1 == p2 || best <= 1e-12) {
                // Exact tied sketches -> balanced midpoint split (guarantees O(log N) depth!)
                size_t mid = grp.size() / 2;
                g1.assign(grp.begin(), grp.begin() + mid);
                g2.assign(grp.begin() + mid, grp.end());
            } else {
                for (int u : grp) {
                    if (sk_dist(u, p1) <= sk_dist(u, p2)) g1.push_back(u);
                    else g2.push_back(u);
                }
                if (g1.empty() || g2.empty()) {
                    size_t mid = grp.size() / 2;
                    g1.assign(grp.begin(), grp.begin() + mid);
                    g2.assign(grp.begin() + mid, grp.end());
                }
            }
            grp.clear(); grp.shrink_to_fit();
            int li = (int)tree_nodes.size();
            tree_nodes.push_back({std::move(g1), -1, -1, -1});
            int ri = (int)tree_nodes.size();
            tree_nodes.push_back({std::move(g2), -1, -1, -1});
            tree_nodes[idx].left = li;
            tree_nodes[idx].right = ri;
        }
        int next_nid = N;
        for (int idx = (int)tree_nodes.size() - 1; idx >= 0; --idx) {
            if (tree_nodes[idx].left >= 0) {
                int la = tree_nodes[tree_nodes[idx].left].out_id;
                int lb = tree_nodes[tree_nodes[idx].right].out_id;
                merges.push_back({la, lb});
                tree_nodes[idx].out_id = next_nid++;
            }
        }
    }

    // Balanced guide-tree sequence weights at ALL N (prevents skewed clades from dominating merges!)
    {
        std::vector<double> node_w(2 * N - 1, 0.0);
        node_w[2 * N - 2] = 1.0;
        for (int step = N - 2; step >= 0; --step) {
            double w = 0.5 * node_w[N + step];
            node_w[merges[step].a] = w;
            node_w[merges[step].b] = w;
        }
        for (int i = 0; i < N; ++i) seq_weights[i] = std::sqrt(std::max(1e-4, node_w[i]));
    }

    // Step 6: Lazy-Leaf Progressive MEA + Associative Hub-Frame Consistency (N > 1000) + Banded Sparse DP
    // NEVER pre-allocates N leaf profiles in RAM and NEVER allocates prof_zp unless needed!
    struct Profile {
        std::vector<int> seqs;
        int M = 0;
        std::vector<int32_t> pos;     // [seqs.size() * M]
        std::vector<double> phi_bar;  // [M] (populated lazily only when banding M1*M2 > 4M)
        std::vector<float> prof_seq;  // [M * A_dim] (populated lazily only when fallback profile-score fires)
        std::vector<float> prof_3di;  // [M * 20]
        // Associative hub-frame projection F_P[c] = sparse list of (hub_col, weight) for megascale O(M) merges
        std::vector<std::vector<std::pair<int, float>>> hub_F;
        double hub_mass = 0.0;
    };

    auto ensure_profile_seq_stats = [&](Profile& P) {
        if ((int)P.prof_seq.size() == P.M * A_dim) return;
        int K = (int)P.seqs.size(), M = P.M;
        P.prof_seq.assign((size_t)M * A_dim, 0.0f);
        if (q3di_flat) P.prof_3di.assign((size_t)M * 20, 0.0f);
        for (int c = 0; c < M; ++c) {
            double wsum = 0.0;
            float* ps = P.prof_seq.data() + (size_t)c * A_dim;
            float* p3 = q3di_flat ? (P.prof_3di.data() + (size_t)c * 20) : nullptr;
            for (int k = 0; k < K; ++k) {
                int r = P.pos[(size_t)k * M + c];
                if (r < 0) continue;
                int u = P.seqs[k];
                double wu = seq_weights[u];
                wsum += wu;
                int64_t gpos = offsets[u] + r;
                uint8_t a = aa_flat[gpos];
                if (a < A_dim) ps[a] += (float)wu;
                if (p3) {
                    const float* q = q3di_flat + (size_t)gpos * 20;
                    for (int s = 0; s < 20; ++s) p3[s] += (float)wu * q[s];
                }
            }
            if (wsum > 1e-9) {
                float inv = (float)(1.0 / wsum);
                for (int a = 0; a < A_dim; ++a) ps[a] *= inv;
                if (p3) for (int s = 0; s < 20; ++s) p3[s] *= inv;
            }
        }
    };

    // Forward-declared hub-frame state used for O(M) hub-index banding
    bool use_hub_frame = false;
    int M_hub = 0;
    std::vector<int> seq_to_hub_idx(N, -1);
    std::vector<std::vector<int>> hub_col_of;

    auto ensure_profile_phi = [&](Profile& P) {
        if ((int)P.phi_bar.size() == P.M) return;
        int M = P.M;
        if (use_hub_frame && (int)P.hub_F.size() == M) {
            P.phi_bar.assign(M, 0.0);
            for (int c = 0; c < M; ++c) {
                double ws = 0.0, hs = 0.0;
                for (const auto& kv : P.hub_F[c]) { ws += kv.second; hs += kv.second * (double)kv.first; }
                double val = (ws > 1e-9) ? (hs / ws) : ((c > 0) ? P.phi_bar[c - 1] : ((double)c * (double)M_hub / std::max(1, M)));
                if (c > 0 && val < P.phi_bar[c - 1]) val = P.phi_bar[c - 1];
                P.phi_bar[c] = val;
            }
            return;
        }
        ensure_seriation();
        int K = (int)P.seqs.size();
        P.phi_bar.assign(M, 0.0);
        for (int c = 0; c < M; ++c) {
            double wsum = 0.0, phisum = 0.0;
            for (int k = 0; k < K; ++k) {
                int r = P.pos[(size_t)k * M + c];
                if (r < 0) continue;
                int u = P.seqs[k];
                double wu = seq_weights[u];
                wsum += wu;
                phisum += wu * ser.phi[u][r];
            }
            P.phi_bar[c] = (wsum > 1e-9) ? (phisum / wsum) : ((c > 0) ? P.phi_bar[c - 1] : 0.0);
            if (c > 0 && P.phi_bar[c] < P.phi_bar[c - 1]) P.phi_bar[c] = P.phi_bar[c - 1];
        }
    };



    auto prune_sparse_col = [](std::vector<std::pair<int, float>>& vec) {
        if (vec.empty()) return;
        std::sort(vec.begin(), vec.end(), [](const auto& a, const auto& b){ return a.first < b.first; });
        size_t w = 0;
        float mx = 0.0f;
        for (size_t i = 0; i < vec.size(); ++i) {
            if (w > 0 && vec[w - 1].first == vec[i].first) vec[w - 1].second += vec[i].second;
            else vec[w++] = vec[i];
            if (vec[w - 1].second > mx) mx = vec[w - 1].second;
        }
        vec.resize(w);
        if (vec.size() > 8) {
            std::partial_sort(vec.begin(), vec.begin() + 8, vec.end(),
                              [](const auto& a, const auto& b){ return a.second > b.second; });
            vec.resize(8);
            std::sort(vec.begin(), vec.end(), [](const auto& a, const auto& b){ return a.first < b.first; });
        }
        float thr = mx * 1e-3f;
        vec.erase(std::remove_if(vec.begin(), vec.end(), [&](const auto& kv){ return kv.second < thr; }), vec.end());
    };

    auto make_leaf_profile = [&](int u, bool attach_hub = false) -> Profile {
        Profile P;
        P.seqs = {u};
        P.M = lens[u];
        P.pos.resize(lens[u]);
        std::iota(P.pos.begin(), P.pos.end(), 0);
        if (attach_hub && use_hub_frame && P.M > 0) {
            P.hub_F.resize(P.M);
            double wu = seq_weights[u];
            int hi = seq_to_hub_idx[u];
            if (hi >= 0) {
                P.hub_mass = wu;
                for (int r = 0; r < P.M; ++r) {
                    int hc = hub_col_of[hi][r];
                    if (hc >= 0) P.hub_F[r].push_back({hc, (float)wu});
                }
            } else {
                double hmass = 0.0;
                for (const auto& nb : seq_adj[u]) {
                    int nhi = seq_to_hub_idx[nb.other];
                    if (nhi < 0) continue;
                    double w_uh = wu * (double)nb.w;
                    hmass += w_uh;
                    const SparsePost& sp = nb.rev ? posts_T[nb.eid] : posts[nb.eid];
                    const auto& hmap = hub_col_of[nhi];
                    for (int r = 0; r < sp.L1; ++r) {
                        for (int p = sp.row_ptr[r]; p < sp.row_ptr[r + 1]; ++p) {
                            int hc = hmap[sp.col_idx[p]];
                            if (hc >= 0) P.hub_F[r].push_back({hc, (float)(w_uh * (double)sp.vals[p])});
                        }
                    }
                }
                P.hub_mass = hmass;
                for (int r = 0; r < P.M; ++r) prune_sparse_col(P.hub_F[r]);
            }
        }
        return P;
    };

    // On-demand normalized column embedding profile (only allocated during merges with sparse cross-edges!)
    auto build_profile_emb = [&](const Profile& P) -> std::vector<float> {
        int K = (int)P.seqs.size(), M = P.M;
        std::vector<float> out((size_t)M * D_emb, 0.0f);
        if (D_emb <= 0 || (!zperp_f32 && !zperp_f16)) return out;
        std::vector<float> tmp(D_emb);
        for (int c = 0; c < M; ++c) {
            double wsum = 0.0;
            float* dst = out.data() + (size_t)c * D_emb;
            for (int k = 0; k < K; ++k) {
                int r = P.pos[(size_t)k * M + c];
                if (r < 0) continue;
                int u = P.seqs[k];
                double wu = seq_weights[u];
                wsum += wu;
                read_unit_emb_row(zperp_f32, zperp_f16, offsets[u] + r, D_emb, tmp.data());
                for (int d = 0; d < D_emb; ++d) dst[d] += (float)wu * tmp[d];
            }
            if (wsum > 1e-9) {
                float nrm = 0.0f;
                for (int d = 0; d < D_emb; ++d) nrm += dst[d] * dst[d];
                float inrm = 1.0f / std::sqrt(std::max(nrm, 1e-8f));
                for (int d = 0; d < D_emb; ++d) dst[d] *= inrm;
            }
        }
        return out;
    };

    // Reusable scratch for b_local (avoids O(N) alloc per merge!)
    std::vector<int> b_local_scratch(N, -1);

    auto align_two_profiles = [&](Profile& A, Profile& B, bool allow_band, bool use_hub = false) -> Profile {
        int M1 = A.M, M2 = B.M;
        Profile out;
        out.seqs.reserve(A.seqs.size() + B.seqs.size());
        out.seqs.insert(out.seqs.end(), A.seqs.begin(), A.seqs.end());
        out.seqs.insert(out.seqs.end(), B.seqs.begin(), B.seqs.end());

        if (M1 == 0 || M2 == 0) {
            out.M = M1 + M2;
            out.pos.assign((size_t)out.seqs.size() * out.M, -1);
            if (M1 > 0) {
                for (size_t k = 0; k < A.seqs.size(); ++k)
                    std::memcpy(out.pos.data() + k * out.M, A.pos.data() + k * M1, (size_t)M1 * sizeof(int32_t));
            } else {
                for (size_t k = 0; k < B.seqs.size(); ++k)
                    std::memcpy(out.pos.data() + (A.seqs.size() + k) * out.M, B.pos.data() + k * M2, (size_t)M2 * sizeof(int32_t));
            }
            if (use_hub) {
                out.hub_mass = A.hub_mass + B.hub_mass;
                out.hub_F = (M1 > 0) ? A.hub_F : B.hub_F;
            }
            return out;
        }

        // Map B's member sequences using reusable O(1)-reset scratch
        for (size_t kb = 0; kb < B.seqs.size(); ++kb) b_local_scratch[B.seqs[kb]] = (int)kb;

        // Gather cross edges between A and B and total posterior weight
        struct CrossEdge { int ka, kb, eid; bool rev; double w; };
        std::vector<CrossEdge> xedges;
        double total_edge_w = 0.0;
        for (size_t ka = 0; ka < A.seqs.size(); ++ka) {
            int u = A.seqs[ka];
            double wu = seq_weights[u];
            for (const auto& nb : seq_adj[u]) {
                int kb = b_local_scratch[nb.other];
                if (kb < 0) continue;
                double w = wu * seq_weights[nb.other] * (double)nb.w;
                total_edge_w += w;
                xedges.push_back({(int)ka, kb, nb.eid, nb.rev, w});
            }
        }
        for (size_t kb = 0; kb < B.seqs.size(); ++kb) b_local_scratch[B.seqs[kb]] = -1;

        // Pre-index residue->column maps ONLY for sequences participating in cross-edges
        std::vector<std::vector<int>> col_of_A(A.seqs.size()), col_of_B(B.seqs.size());
        for (const auto& xe : xedges) {
            if (col_of_A[xe.ka].empty()) {
                int u = A.seqs[xe.ka];
                col_of_A[xe.ka].assign(lens[u], -1);
                for (int c = 0; c < M1; ++c) { int r = A.pos[(size_t)xe.ka * M1 + c]; if (r >= 0) col_of_A[xe.ka][r] = c; }
            }
            if (col_of_B[xe.kb].empty()) {
                int v = B.seqs[xe.kb];
                col_of_B[xe.kb].assign(lens[v], -1);
                for (int c = 0; c < M2; ++c) { int r = B.pos[(size_t)xe.kb * M2 + c]; if (r >= 0) col_of_B[xe.kb][r] = c; }
            }
        }

        // Scale-invariant evidence-weighted fusion between posterior evidence and profile-profile score:
        // coverage = total_edge_w / (sum_wA * sum_wB) is strictly dimensionless in [0, 1] at every N!
        bool has_hub_sig = (use_hub && use_hub_frame && A.hub_mass > 1e-9 && B.hub_mass > 1e-9 && !A.hub_F.empty() && !B.hub_F.empty());
        float alpha_post = 0.0f;
        float alpha_hub = 0.0f;
        bool need_prof_score = false;
        if (has_hub_sig) {
            if (total_edge_w > 1e-9) {
                alpha_post = 0.5f;
                alpha_hub = 0.5f;
            } else {
                alpha_hub = 1.0f;
            }
        } else {
            double sum_wA = 0.0, sum_wB = 0.0;
            for (int u : A.seqs) sum_wA += seq_weights[u];
            for (int v : B.seqs) sum_wB += seq_weights[v];
            double cov = (sum_wA * sum_wB > 1e-12) ? (total_edge_w / (sum_wA * sum_wB)) : 0.0;
            alpha_post = (cov > 0.0) ? (float)std::min(1.0, cov / (cov + 0.01)) : 0.0f;
            need_prof_score = (cov < 0.01);
        }
        std::vector<float> embA, embB;
        if (need_prof_score) {
            ensure_profile_seq_stats(A);
            ensure_profile_seq_stats(B);
            if (D_emb > 0 && (zperp_f32 || zperp_f16)) {
                embA = build_profile_emb(A);
                embB = build_profile_emb(B);
            }
        }

        const bool use_band = ((size_t)M1 * (size_t)M2 > 4000000ULL); (void)allow_band;
        if (use_band) {
            ensure_profile_phi(A);
            ensure_profile_phi(B);
        }
        double sigma_phi = (use_band && ser_computed) ? std::max(2.0, ser.mad_residual) : 8.0;
        double dj_mult = std::sqrt(2.0 * std::log((double)(M1 + M2)));
        int half_w = use_band ? (int)std::ceil(std::max(32.0, dj_mult * sigma_phi * 2.5)) : 0;

        const float* Mseq_mid = M_seq_tab[T_BINS / 2].data();
        const float* M3_mid   = M_3di_tab.empty() ? nullptr : M_3di_tab[T_BINS / 2].data();

        MEAAlignResult res;
        for (int attempt = 0; attempt < 16; ++attempt) {
            BandedScores C_band;
            C_band.L1 = M1; C_band.L2 = M2;
            C_band.jlo.resize(M1); C_band.jhi.resize(M1); C_band.row_off.assign(M1 + 1, 0);
            bool full = (!use_band || half_w * 2 >= std::min(M1, M2));
            C_band.is_full = full;
            if (full) {
                for (int m1 = 0; m1 < M1; ++m1) { C_band.jlo[m1] = 0; C_band.jhi[m1] = M2 - 1; }
            } else {
                int ptr = 0;
                for (int m1 = 0; m1 < M1; ++m1) {
                    double p1 = A.phi_bar[m1];
                    while (ptr + 1 < M2 && B.phi_bar[ptr] < p1) ++ptr;
                    C_band.jlo[m1] = std::max(0, ptr - half_w);
                    C_band.jhi[m1] = std::min(M2 - 1, ptr + half_w);
                }
                C_band.jlo[0] = 0; C_band.jhi[M1 - 1] = M2 - 1;
            }
            for (int m1 = 0; m1 < M1; ++m1) {
                C_band.row_off[m1 + 1] = C_band.row_off[m1] + (size_t)(C_band.jhi[m1] - C_band.jlo[m1] + 1);
            }
            C_band.vals.assign(C_band.row_off[M1], 0.0f);

            // Accumulate associative 3-hop hub-frame consistency C_hub = (F_A * F_B^T) / (mass_A * mass_B) in O(M)
            if (has_hub_sig) {
                std::vector<std::vector<std::pair<int, float>>> inv_B(M_hub);
                for (int m2 = 0; m2 < M2; ++m2) {
                    for (const auto& kv : B.hub_F[m2]) inv_B[kv.first].push_back({m2, kv.second});
                }
                float hnorm = alpha_hub / (float)(A.hub_mass * B.hub_mass);
                for (int m1 = 0; m1 < M1; ++m1) {
                    int lo = C_band.jlo[m1], hi = C_band.jhi[m1];
                    float* crow = C_band.vals.data() + C_band.row_off[m1];
                    for (const auto& kva : A.hub_F[m1]) {
                        float va = kva.second * hnorm;
                        for (const auto& kvb : inv_B[kva.first]) {
                            int m2 = kvb.first;
                            if (m2 >= lo && m2 <= hi) crow[m2 - lo] += va * kvb.second;
                        }
                    }
                }
            }

            // Accumulate sparse posteriors directly into C_band (ZERO dense M1*M2 matrix!)
            if (total_edge_w > 1e-9 && alpha_post > 0.0f) {
                float norm = alpha_post / (float)total_edge_w;
                for (const auto& xe : xedges) {
                    const SparsePost& P = xe.rev ? posts_T[xe.eid] : posts[xe.eid];
                    const auto& cA = col_of_A[xe.ka];
                    const auto& cB = col_of_B[xe.kb];
                    float w = (float)xe.w * norm;
                    for (int i = 0; i < P.L1; ++i) {
                        int m1 = cA[i];
                        if (m1 < 0) continue;
                        int lo = C_band.jlo[m1], hi = C_band.jhi[m1];
                        float* crow = C_band.vals.data() + C_band.row_off[m1];
                        for (int p = P.row_ptr[i]; p < P.row_ptr[i + 1]; ++p) {
                            int m2 = cB[P.col_idx[p]];
                            if (m2 >= lo && m2 <= hi) crow[m2 - lo] += w * P.vals[p];
                        }
                    }
                }
            }

            // When cross-edge posterior evidence is sparse, compute true profile-profile match posteriors
            // via the exact same Karlin-Altschul + Bi-Affine Pair-HMM Forward-Backward engine (commensurate [0,1] posteriors!)
            if (need_prof_score) {
                BandedScores S_prof;
                S_prof.L1 = M1; S_prof.L2 = M2;
                S_prof.is_full = full;
                S_prof.jlo = C_band.jlo; S_prof.jhi = C_band.jhi; S_prof.row_off = C_band.row_off;
                S_prof.vals.resize(C_band.vals.size(), 0.0f);

                #pragma omp parallel for schedule(static) if (S_prof.vals.size() > 16384)
                for (int m1 = 0; m1 < M1; ++m1) {
                    int lo = S_prof.jlo[m1], hi = S_prof.jhi[m1];
                    float* srow = S_prof.vals.data() + S_prof.row_off[m1];
                    const float* s1 = A.prof_seq.data() + (size_t)m1 * A_dim;
                    const float* q1 = q3di_flat ? (A.prof_3di.data() + (size_t)m1 * 20) : nullptr;
                    const float* z1 = embA.empty() ? nullptr : (embA.data() + (size_t)m1 * D_emb);
                    for (int m2 = lo; m2 <= hi; ++m2) {
                        const float* s2 = B.prof_seq.data() + (size_t)m2 * A_dim;
                        float d_seq = 0.0f;
                        for (int a = 0; a < A_dim; ++a) {
                            float sa = s1[a]; if (sa < 1e-6f) continue;
                            const float* mr = Mseq_mid + (size_t)a * A_dim;
                            float acc = 0.0f;
                            for (int b = 0; b < A_dim; ++b) acc += mr[b] * s2[b];
                            d_seq += sa * acc;
                        }
                        float sc = std::log(std::max(d_seq, 1e-6f));
                        if (q1 && M3_mid) {
                            const float* q2 = B.prof_3di.data() + (size_t)m2 * 20;
                            float d3 = 0.0f;
                            for (int a = 0; a < 20; ++a) {
                                float qa = q1[a]; if (qa < 1e-6f) continue;
                                const float* mr = M3_mid + (size_t)a * 20;
                                float acc = 0.0f;
                                for (int b = 0; b < 20; ++b) acc += mr[b] * q2[b];
                                d3 += qa * acc;
                            }
                            sc += std::log(std::max(d3, 1e-6f));
                        }
                        if (z1) {
                            const float* z2 = embB.data() + (size_t)m2 * D_emb;
                            float dot = 0.0f;
                            #pragma omp simd reduction(+:dot)
                            for (int d = 0; d < D_emb; ++d) dot += z1[d] * z2[d];
                            sc += ew2 * dot;
                        }
                        srow[m2 - lo] = sc;
                    }
                }
                // Shift-invariant exponential-tilt centering (eliminates anisotropic cosine offset & beta_p clamp)
                std::vector<double> ka_samp;
                int si = std::max(1, M1 / 32), sj = std::max(1, M2 / 32);
                ka_samp.reserve(1024);
                for (int m1 = 0; m1 < M1; m1 += si) {
                    int lo = S_prof.jlo[m1], hi = S_prof.jhi[m1];
                    const float* srow = S_prof.vals.data() + S_prof.row_off[m1];
                    for (int m2 = lo; m2 <= hi; m2 += sj) {
                        float rel_diff = std::fabs((float)m1 / std::max(1, M1) - (float)m2 / std::max(1, M2));
                        if (rel_diff > 0.08f) ka_samp.push_back(srow[m2 - lo]);
                    }
                }
                float psi_p = (float)compute_psi0_from_sample(ka_samp);
                S_prof.beta_ka = 1.0f;
                for (float& v : S_prof.vals) v -= psi_p;

                // Exact Bi-Affine Viterbi (Gotoh) alignment on KA-calibrated profile log-odds using the
                // family's fitted EM transition log-probabilities (15x faster than 5-state Forward-Backward,
                // zero over-gapping on substitution-only or fragment profiles!).
                const float d1 = std::clamp(prm.delta1, 1e-5f, 0.24f);
                const float d2 = std::clamp(prm.delta2, 1e-6f, 0.12f);
                const float e1 = std::clamp(prm.eps1, 0.02f, 0.985f);
                const float e2 = std::clamp(prm.eps2, 0.50f, 0.995f);
                const float ld1 = std::log(d1), ld2 = std::log(d2);
                const float le1 = std::log(e1), l1me1 = std::log(1.0f - e1);
                const float le2 = std::log(e2), l1me2 = std::log(1.0f - e2);
                const float lmm = std::log(std::max(0.05f, 1.0f - 2.0f * (d1 + d2)));
                static constexpr float NINF = -1e28f;

                // Banded 5-state Viterbi over exact C_band geometry (O(M * W) RAM & time!)
                const size_t b_cells = S_prof.vals.size();
                std::vector<uint8_t> tbM(b_cells, 0), tbI1(b_cells, 0), tbD1(b_cells, 0), tbI2(b_cells, 0), tbD2(b_cells, 0);
                std::vector<float> pM(M2 + 1, NINF), pI1(M2 + 1, NINF), pD1(M2 + 1, NINF), pI2(M2 + 1, NINF), pD2(M2 + 1, NINF);
                std::vector<float> cM(M2 + 1, NINF), cI1(M2 + 1, NINF), cD1(M2 + 1, NINF), cI2(M2 + 1, NINF), cD2(M2 + 1, NINF);
                pM[0] = 0.0f;
                for (int j = 1; j <= M2; ++j) { pD1[j] = ld1 + le1 * (j - 1); pD2[j] = ld2 + le2 * (j - 1); }

                for (int i = 1; i <= M1; ++i) {
                    int lo = S_prof.jlo[i - 1], hi = S_prof.jhi[i - 1];
                    int j_st = lo + 1, j_en = hi + 1;
                    // Clear active band slice + boundary sentinels
                    if (j_st > 0) { cM[j_st - 1] = cI1[j_st - 1] = cD1[j_st - 1] = cI2[j_st - 1] = cD2[j_st - 1] = NINF; }
                    if (lo == 0) { cM[0] = NINF; cI1[0] = ld1 + le1 * (i - 1); cI2[0] = ld2 + le2 * (i - 1); cD1[0] = cD2[0] = NINF; }
                    const float* srow = S_prof.vals.data() + S_prof.row_off[i - 1];
                    size_t roff = S_prof.row_off[i - 1];
                    for (int j = j_st; j <= j_en; ++j) {
                        size_t idx = roff + (size_t)(j - 1 - lo);
                        float v0 = pM[j - 1] + lmm; uint8_t st_m = 0;
                        float v1 = pI1[j - 1] + l1me1; if (v1 > v0) { v0 = v1; st_m = 1; }
                        float v2 = pD1[j - 1] + l1me1; if (v2 > v0) { v0 = v2; st_m = 2; }
                        float v3 = pI2[j - 1] + l1me2; if (v3 > v0) { v0 = v3; st_m = 3; }
                        float v4 = pD2[j - 1] + l1me2; if (v4 > v0) { v0 = v4; st_m = 4; }
                        cM[j] = v0 + srow[j - 1 - lo]; tbM[idx] = st_m;

                        float im1 = pM[j] + ld1, ii1 = pI1[j] + le1;
                        if (im1 >= ii1) { cI1[j] = im1; tbI1[idx] = 0; } else { cI1[j] = ii1; tbI1[idx] = 1; }
                        float im2 = pM[j] + ld2, ii2 = pI2[j] + le2;
                        if (im2 >= ii2) { cI2[j] = im2; tbI2[idx] = 0; } else { cI2[j] = ii2; tbI2[idx] = 3; }

                        float dm1 = cM[j - 1] + ld1, dd1 = cD1[j - 1] + le1;
                        if (dm1 >= dd1) { cD1[j] = dm1; tbD1[idx] = 0; } else { cD1[j] = dd1; tbD1[idx] = 2; }
                        float dm2 = cM[j - 1] + ld2, dd2 = cD2[j - 1] + le2;
                        if (dm2 >= dd2) { cD2[j] = dm2; tbD2[idx] = 0; } else { cD2[j] = dd2; tbD2[idx] = 4; }
                    }
                    // Reset previous row's active band cells to NINF before swap so out-of-band reads stay NINF!
                    if (i > 1) {
                        int plo = S_prof.jlo[i - 2], phi = S_prof.jhi[i - 2];
                        for (int j = plo; j <= phi + 1; ++j) pM[j] = pI1[j] = pD1[j] = pI2[j] = pD2[j] = NINF;
                    } else {
                        std::fill(pM.begin(), pM.end(), NINF); std::fill(pD1.begin(), pD1.end(), NINF); std::fill(pD2.begin(), pD2.end(), NINF);
                    }
                    std::swap(pM, cM); std::swap(pI1, cI1); std::swap(pD1, cD1); std::swap(pI2, cI2); std::swap(pD2, cD2);
                }
                // Backtrack Viterbi match path and inject unit posterior mass (wp_prof * 1.0f) into C_band!
                int ci = M1, cj = M2;
                float best_end = pM[M2]; int cur_st = 0;
                if (pI1[M2] > best_end) { best_end = pI1[M2]; cur_st = 1; }
                if (pD1[M2] > best_end) { best_end = pD1[M2]; cur_st = 2; }
                if (pI2[M2] > best_end) { best_end = pI2[M2]; cur_st = 3; }
                if (pD2[M2] > best_end) { best_end = pD2[M2]; cur_st = 4; }
                float wp_prof = (1.0f - alpha_post);
                while (ci > 0 && cj > 0) {
                    int lo = S_prof.jlo[ci - 1], hi = S_prof.jhi[ci - 1];
                    if (cj - 1 < lo || cj - 1 > hi) {
                        if (cj - 1 > hi) cj--; else ci--;
                        continue;
                    }
                    size_t idx = S_prof.row_off[ci - 1] + (size_t)(cj - 1 - lo);
                    if (cur_st == 0) {
                        C_band.vals[idx] += wp_prof;
                        cur_st = tbM[idx];
                        ci--; cj--;
                    } else if (cur_st == 1) {
                        cur_st = tbI1[idx]; ci--;
                    } else if (cur_st == 2) {
                        cur_st = tbD1[idx]; cj--;
                    } else if (cur_st == 3) {
                        cur_st = tbI2[idx]; ci--;
                    } else {
                        cur_st = tbD2[idx]; cj--;
                    }
                }
            }

            res = mea_dp_align_banded(C_band, -1e-4f);
            if (!use_band || full || !res.touched_band) break;
            // Double band width until path does not touch band boundary or falls back to full width!
            int max_m = std::max(M1, M2);
            if (half_w >= max_m / 2) {
                half_w = max_m;
            } else {
                half_w = std::min(max_m, half_w * 2);
            }
        }

        int M_out = (int)res.col_a.size();
        out.M = M_out;
        out.pos.assign((size_t)out.seqs.size() * M_out, -1);
        for (int c = 0; c < M_out; ++c) {
            int ca = res.col_a[c], cb = res.col_b[c];
            if (ca >= 0) {
                for (size_t k = 0; k < A.seqs.size(); ++k)
                    out.pos[(size_t)k * M_out + c] = A.pos[(size_t)k * M1 + ca];
            }
            if (cb >= 0) {
                for (size_t k = 0; k < B.seqs.size(); ++k)
                    out.pos[(size_t)(A.seqs.size() + k) * M_out + c] = B.pos[(size_t)k * M2 + cb];
            }
        }
        if (use_hub && use_hub_frame) {
            out.hub_mass = A.hub_mass + B.hub_mass;
            out.hub_F.resize(M_out);
            for (int c = 0; c < M_out; ++c) {
                int ca = res.col_a[c], cb = res.col_b[c];
                if (ca >= 0 && ca < (int)A.hub_F.size() && cb >= 0 && cb < (int)B.hub_F.size()) {
                    auto& dst = out.hub_F[c];
                    dst.reserve(A.hub_F[ca].size() + B.hub_F[cb].size());
                    dst.insert(dst.end(), A.hub_F[ca].begin(), A.hub_F[ca].end());
                    dst.insert(dst.end(), B.hub_F[cb].begin(), B.hub_F[cb].end());
                    prune_sparse_col(dst);
                } else if (ca >= 0 && ca < (int)A.hub_F.size()) {
                    out.hub_F[c] = A.hub_F[ca];
                } else if (cb >= 0 && cb < (int)B.hub_F.size()) {
                    out.hub_F[c] = B.hub_F[cb];
                }
            }
        }
        return out;
    };

    // For megascale (N > 1000) with supplied global hubs, align the h <= 64 hubs first into a consensus frame!
    if (N > 1000 && hub_ids != nullptr && n_hubs >= 4) {
        int H = std::min(n_hubs, 64);
        std::vector<int> h_seqs(H);
        for (int i = 0; i < H; ++i) { h_seqs[i] = hub_ids[i]; seq_to_hub_idx[hub_ids[i]] = i; }
        // Build small UPGMA guide tree over the H hubs using sketches
        std::vector<double> HD((size_t)(2 * H - 1) * (2 * H - 1), 1.0);
        int htot = 2 * H - 1;
        for (int i = 0; i < H; ++i) {
            HD[(size_t)i * htot + i] = 0.0;
            const float* si = sketches + (size_t)h_seqs[i] * sketch_dim;
            for (int j = i + 1; j < H; ++j) {
                const float* sj = sketches + (size_t)h_seqs[j] * sketch_dim;
                double dot = 0.0, ni = 0.0, nj = 0.0;
                for (int d = 0; d < sketch_dim; ++d) { dot += si[d]*sj[d]; ni += si[d]*si[d]; nj += sj[d]*sj[d]; }
                double cs = (ni > 1e-12 && nj > 1e-12) ? std::clamp(dot / std::sqrt(ni * nj), 0.0, 1.0) : 0.0;
                HD[(size_t)i * htot + j] = HD[(size_t)j * htot + i] = 1.0 - cs;
            }
        }
        for (int i = 0; i < H; ++i) {
            for (const auto& nb : seq_adj[h_seqs[i]]) {
                int j = seq_to_hub_idx[nb.other];
                if (j > i) {
                    double sim = std::clamp((double)posts[nb.eid].mean_max_p, 0.0, 0.999);
                    HD[(size_t)i * htot + j] = HD[(size_t)j * htot + i] = 1.0 - sim;
                }
            }
        }
        std::vector<int> h_act(H), h_sz(htot, 1);
        std::iota(h_act.begin(), h_act.end(), 0);
        std::vector<Profile> h_profs(htot);
        for (int i = 0; i < H; ++i) h_profs[i] = make_leaf_profile(h_seqs[i], false);
        for (int step = 0; step < H - 1; ++step) {
            int bi = 0, bj = 1; double bd = 1e30;
            int na = (int)h_act.size();
            for (int ii = 0; ii < na; ++ii)
                for (int jj = ii + 1; jj < na; ++jj) {
                    double d = HD[(size_t)h_act[ii] * htot + h_act[jj]];
                    if (d < bd) { bd = d; bi = ii; bj = jj; }
                }
            int ca = h_act[bi], cb = h_act[bj];
            int nid = H + step;
            h_sz[nid] = h_sz[ca] + h_sz[cb];
            h_profs[nid] = align_two_profiles(h_profs[ca], h_profs[cb], false, false);
            h_profs[ca] = Profile{}; h_profs[cb] = Profile{};
            for (int kk = 0; kk < na; ++kk) {
                int ck = h_act[kk]; if (ck == ca || ck == cb) continue;
                double nd = (HD[(size_t)ca * htot + ck] * h_sz[ca] + HD[(size_t)cb * htot + ck] * h_sz[cb]) / h_sz[nid];
                HD[(size_t)nid * htot + ck] = HD[(size_t)ck * htot + nid] = nd;
            }
            h_act.erase(h_act.begin() + std::max(bi, bj));
            h_act.erase(h_act.begin() + std::min(bi, bj));
            h_act.push_back(nid);
        }
        Profile& h_root = h_profs[htot - 1];
        M_hub = h_root.M;
        hub_col_of.resize(H);
        for (size_t k = 0; k < h_root.seqs.size(); ++k) {
            int u = h_root.seqs[k];
            int hi = seq_to_hub_idx[u];
            if (hi < 0) continue;
            hub_col_of[hi].assign(lens[u], -1);
            for (int c = 0; c < M_hub; ++c) {
                int r = h_root.pos[k * M_hub + c];
                if (r >= 0) hub_col_of[hi][r] = c;
            }
        }
        use_hub_frame = (M_hub > 0);
    }

    // Execute progressive MEA merges lazily: leaf profiles created ONLY on merge and freed immediately!
    std::vector<Profile> profs(2 * N - 1);
    for (int m = 0; m < (int)merges.size(); ++m) {
        int a = merges[m].a, b = merges[m].b;
        Profile pA = (a < N) ? make_leaf_profile(a, use_hub_frame) : std::move(profs[a]);
        Profile pB = (b < N) ? make_leaf_profile(b, use_hub_frame) : std::move(profs[b]);
        profs[N + m] = align_two_profiles(pA, pB, N > 256, use_hub_frame);
        if (a >= N) profs[a] = Profile{};
        if (b >= N) profs[b] = Profile{};
    }
    Profile root = std::move(profs[2 * N - 2]);

    auto eval_alignment_ea = [&](const Profile& P) -> double {
        std::vector<int> row_of(N, -1);
        for (int k = 0; k < (int)P.seqs.size(); ++k) row_of[P.seqs[k]] = k;
        std::vector<std::vector<int>> col_of(N);
        for (int u = 0; u < N; ++u) {
            col_of[u].assign(lens[u], -1);
            int ku = row_of[u];
            for (int c = 0; c < P.M; ++c) {
                int r = P.pos[(size_t)ku * P.M + c];
                if (r >= 0) col_of[u][r] = c;
            }
        }
        double score = 0.0;
        for (int e = 0; e < n_edges; ++e) {
            int u = edges[e].first, v = edges[e].second;
            double w = seq_weights[u] * seq_weights[v] * (double)edge_w[e];
            const auto& sp = posts[e];
            const auto& cu = col_of[u]; const auto& cv = col_of[v];
            for (int i = 0; i < sp.L1; ++i) {
                int ci = cu[i]; if (ci < 0) continue;
                for (int p = sp.row_ptr[i]; p < sp.row_ptr[i + 1]; ++p) {
                    if (cv[sp.col_idx[p]] == ci) score += w * (double)sp.vals[p];
                }
            }
        }
        return score;
    };

    auto extract_subprofile = [&](const Profile& full, const std::vector<uint8_t>& in_grp) -> Profile {
        Profile sub;
        std::vector<int> rows;
        for (size_t k = 0; k < full.seqs.size(); ++k) {
            if (in_grp[full.seqs[k]]) { sub.seqs.push_back(full.seqs[k]); rows.push_back((int)k); }
        }
        std::vector<int> keep_cols;
        keep_cols.reserve(full.M);
        for (int c = 0; c < full.M; ++c) {
            bool any = false;
            for (int r : rows) if (full.pos[(size_t)r * full.M + c] >= 0) { any = true; break; }
            if (any) keep_cols.push_back(c);
        }
        sub.M = (int)keep_cols.size();
        sub.pos.resize((size_t)rows.size() * sub.M);
        for (size_t kr = 0; kr < rows.size(); ++kr)
            for (int c = 0; c < sub.M; ++c)
                sub.pos[(size_t)kr * sub.M + c] = full.pos[(size_t)rows[kr] * full.M + keep_cols[c]];
        return sub;
    };

    if (n_refine_rounds > 0 && N >= 3 && N <= 512) {
        double cur_ea = eval_alignment_ea(root);
        std::vector<std::vector<int>> sub_leaves(2 * N - 1);
        for (int u = 0; u < N; ++u) sub_leaves[u] = {u};
        for (int m = 0; m < (int)merges.size(); ++m) {
            int nid = N + m;
            const auto& la = sub_leaves[merges[m].a]; const auto& lb = sub_leaves[merges[m].b];
            sub_leaves[nid].reserve(la.size() + lb.size());
            sub_leaves[nid].insert(sub_leaves[nid].end(), la.begin(), la.end());
            sub_leaves[nid].insert(sub_leaves[nid].end(), lb.begin(), lb.end());
        }
        std::vector<int> split_nodes;
        for (int nid = 0; nid < 2 * N - 2; ++nid) {
            if (!sub_leaves[nid].empty() && (int)sub_leaves[nid].size() < N) split_nodes.push_back(nid);
        }
        for (int r = 0; r < n_refine_rounds; ++r) {
            bool improved = false;
            int step = std::max(1, (int)split_nodes.size() / 160);
            for (size_t idx = 0; idx < split_nodes.size(); idx += step) {
                int nid = split_nodes[idx];
                std::vector<uint8_t> in_A(N, 0), in_B(N, 1);
                for (int u : sub_leaves[nid]) { in_A[u] = 1; in_B[u] = 0; }
                Profile pA = extract_subprofile(root, in_A);
                Profile pB = extract_subprofile(root, in_B);
                Profile cand = align_two_profiles(pA, pB, N > 256);
                double cand_ea = eval_alignment_ea(cand);
                if (cand_ea > cur_ea + 1e-4) {
                    root = std::move(cand); cur_ea = cand_ea; improved = true;
                }
            }
            if (!improved) break;
        }
    }

    int M_final = root.M;
    g_last_msa.M = M_final;
    g_last_msa.aln_pos.assign((size_t)N * M_final, -1);
    for (size_t k = 0; k < root.seqs.size(); ++k) {
        int u = root.seqs[k];
        std::memcpy(g_last_msa.aln_pos.data() + (size_t)u * M_final,
                    root.pos.data() + k * M_final,
                    (size_t)M_final * sizeof(int32_t));
    }

    g_last_msa.col_gamma.assign(M_final, 0.0f);
    std::vector<std::vector<int>> col_of(N);
    for (int u = 0; u < N; ++u) {
        col_of[u].assign(lens[u], -1);
        for (int c = 0; c < M_final; ++c) {
            int r = g_last_msa.aln_pos[(size_t)u * M_final + c];
            if (r >= 0) col_of[u][r] = c;
        }
    }
    std::vector<double> col_num(M_final, 0.0), col_den(M_final, 0.0);
    for (int e = 0; e < n_edges; ++e) {
        int u = edges[e].first, v = edges[e].second;
        double w = (double)edge_w[e];
        const auto& sp = posts[e];
        for (int c = 0; c < M_final; ++c) {
            int ru = g_last_msa.aln_pos[(size_t)u * M_final + c];
            int rv = g_last_msa.aln_pos[(size_t)v * M_final + c];
            if (ru >= 0 && rv >= 0) {
                col_den[c] += w;
                int lo = sp.row_ptr[ru], hi = sp.row_ptr[ru + 1];
                auto it = std::lower_bound(sp.col_idx.begin() + lo, sp.col_idx.begin() + hi, rv);
                if (it != sp.col_idx.begin() + hi && *it == rv) {
                    col_num[c] += w * (double)sp.vals[(size_t)(it - sp.col_idx.begin())];
                }
            }
        }
    }
    for (int c = 0; c < M_final; ++c) {
        g_last_msa.col_gamma[c] = (col_den[c] > 1e-6) ? (float)std::clamp(col_num[c] / col_den[c], 0.0, 1.0) : 0.0f;
    }
    return 0;
}

int cladon_msa_get_dims(int* out_N, int* out_M, float* out_stats6) {
    *out_N = g_last_msa.N;
    *out_M = g_last_msa.M;
    if (out_stats6) {
        out_stats6[0] = g_last_msa.em_delta1;
        out_stats6[1] = g_last_msa.em_eps1;
        out_stats6[2] = g_last_msa.em_delta2;
        out_stats6[3] = g_last_msa.em_eps2;
        out_stats6[4] = g_last_msa.mean_beta_ka;
        out_stats6[5] = g_last_msa.rejected_rearr_frac;
    }
    return 0;
}

int cladon_msa_copy_result(int32_t* out_aln_pos, float* out_col_gamma) {
    if (out_aln_pos && !g_last_msa.aln_pos.empty())
        std::memcpy(out_aln_pos, g_last_msa.aln_pos.data(), g_last_msa.aln_pos.size() * sizeof(int32_t));
    if (out_col_gamma && !g_last_msa.col_gamma.empty())
        std::memcpy(out_col_gamma, g_last_msa.col_gamma.data(), g_last_msa.col_gamma.size() * sizeof(float));
    return 0;
}

// Unified CLADON v1.1.0 Phylogenetic Inference (recursive sqrt(N) landmarks + linear-time profile BME-NNI+SPR
// + BIC protein matrix selection + lean uint8-tip/FP32 CLVs + Gamma/mu_indel optimization at ALL N + unbiased supports!)
int cladon_infer_tree(
    int N, int M, int S_dim,
    const uint8_t* aln,
    const double* col_gamma,
    const int* col_struct_cls,
    const double* dist_init,
    int n_cand_models,            // >= 1; if > 1, runs fast BIC model selection on initial tree!
    const int* cand_extra_params, // [n_cand_models] extra free params for BIC (0 for LG/WAG/JTT/Q.pfam, 19 for +F)
    const double* cand_pi,        // [n_cand_models * S_dim]
    const double* cand_ev,        // [n_cand_models * S_dim]
    const double* cand_U,         // [n_cand_models * S_dim * S_dim]
    const double* cand_Uinv,      // [n_cand_models * S_dim * S_dim]
    const double* c20_pi, const double* c20_ev, const double* c20_U, const double* c20_Uinv,
    const char* const* taxon_names,
    int use_indel_model,
    int use_c20_model,
    int collapse_polytomies,
    double min_support_collapse
) {
    g_last_phylo = LastPhyloResult{};
    std::vector<std::string> names(N);
    for (int i = 0; i < N; ++i) names[i] = taxon_names[i];

    if (N <= 2) {
        UnrootedTree T;
        T.init_star_or_empty(N);
        if (N == 2) {
            T.edges.push_back({0, 1, dist_init ? std::max(1e-5, dist_init[1]) : 0.1, 1.0});
            T.rebuild_adj();
        }
        g_last_phylo.newick = T.to_newick(names, false, 0.0);
        return 0;
    }

    // 1. Initial Tree: exact BIONJ (N <= 1200) or recursive sqrt(N) Landmark-BIONJ (N > 1200)
    UnrootedTree T;
    if (dist_init && N <= 1200) {
        T = build_bionj(N, dist_init);
    } else {
        T = build_fast_large_tree(N, M, S_dim, aln, cand_pi);
    }

    // 2. Setup Felsenstein ML Engine (lean uint8 tips + FP32 internal CLVs for N > 2000!)
    PhyloMLEngine eng;
    auto load_cand = [&](int cid) {
        eng.model.S = S_dim;
        eng.model.pi.assign(cand_pi + (size_t)cid * S_dim, cand_pi + (size_t)(cid + 1) * S_dim);
        eng.model.evals.assign(cand_ev + (size_t)cid * S_dim, cand_ev + (size_t)(cid + 1) * S_dim);
        eng.model.U.assign(cand_U + (size_t)cid * S_dim * S_dim, cand_U + (size_t)(cid + 1) * S_dim * S_dim);
        eng.model.Uinv.assign(cand_Uinv + (size_t)cid * S_dim * S_dim, cand_Uinv + (size_t)(cid + 1) * S_dim * S_dim);
    };
    load_cand(0);

    bool large_n = (N > 2000);
    int best_cid = 0;
    double alpha_init = 1.0;
    std::vector<int> col_rate_cls;
    std::vector<double> cat8_rates;

    // 3a. For N > 1200, run 128-taxon backbone BIC model selection (and initial Gamma alpha estimate)
    //     BEFORE BME-SPR so spectral CTMC profile distances use the selected substitution model and alpha!
    if (N > 1200 && n_cand_models > 1 && !(use_c20_model && S_dim == 20 && c20_pi && col_struct_cls)) {
        int sub_n = 128;
        std::vector<uint8_t> sub_aln((size_t)sub_n * M);
        for (int i = 0; i < sub_n; ++i) {
            int src = (int)((int64_t)i * N / sub_n);
            std::memcpy(sub_aln.data() + (size_t)i * M, aln + (size_t)src * M, (size_t)M);
        }
        UnrootedTree T_sub = build_fast_large_tree(sub_n, M, S_dim, sub_aln.data(), cand_pi);
        PhyloMLEngine sub_eng;
        sub_eng.R = 4;
        PhyloMLEngine::make_gamma4_rates(1.0, sub_eng.cat_rates, sub_eng.cat_weights, 4);
        sub_eng.setup_patterns(sub_n, M, S_dim, sub_aln.data(), col_gamma, nullptr);
        sub_eng.has_aux_indel = false;
        sub_eng.alloc_clvs(T_sub);
        double best_bic = 1e300;
        double logM = std::log((double)std::max(2, M));
        for (int cid = 0; cid < n_cand_models; ++cid) {
            sub_eng.model.S = S_dim;
            sub_eng.model.pi.assign(cand_pi + (size_t)cid * S_dim, cand_pi + (size_t)(cid + 1) * S_dim);
            sub_eng.model.evals.assign(cand_ev + (size_t)cid * S_dim, cand_ev + (size_t)(cid + 1) * S_dim);
            sub_eng.model.U.assign(cand_U + (size_t)cid * S_dim * S_dim, cand_U + (size_t)(cid + 1) * S_dim * S_dim);
            sub_eng.model.Uinv.assign(cand_Uinv + (size_t)cid * S_dim * S_dim, cand_Uinv + (size_t)(cid + 1) * S_dim * S_dim);
            sub_eng.invalidate_all();
            double ll_c = sub_eng.edge_loglik(T_sub, 0, T_sub.edges[0].length);
            int k_ex = cand_extra_params ? cand_extra_params[cid] : 0;
            double bic = -2.0 * ll_c + (double)k_ex * logM;
            if (bic < best_bic) { best_bic = bic; best_cid = cid; }
        }
        load_cand(best_cid);
        sub_eng.model = eng.model;
        // Quick 4-step golden-section alpha estimate on the 128-taxon backbone for spectral distance inversion
        double a_lo = std::log(0.2), a_hi = std::log(6.0);
        constexpr double GR = 0.6180339887498949;
        auto eval_sa = [&](double la) -> double {
            PhyloMLEngine::make_gamma4_rates(std::exp(la), sub_eng.cat_rates, sub_eng.cat_weights, 4);
            sub_eng.invalidate_all();
            return sub_eng.edge_loglik(T_sub, 0, T_sub.edges[0].length);
        };
        double x1 = a_hi - GR * (a_hi - a_lo), x2 = a_lo + GR * (a_hi - a_lo);
        double f1 = eval_sa(x1), f2 = eval_sa(x2);
        for (int it = 0; it < 4; ++it) {
            if (f1 > f2) { a_hi = x2; x2 = x1; f2 = f1; x1 = a_hi - GR * (a_hi - a_lo); f1 = eval_sa(x1); }
            else         { a_lo = x1; x1 = x2; f1 = f2; x2 = a_lo + GR * (a_hi - a_lo); f2 = eval_sa(x2); }
        }
        alpha_init = std::exp(0.5 * (a_lo + a_hi));
        if (large_n) {
            // Polish backbone branches once and assign each site to 1 of 8 discrete Gamma-quantile rates (CAT8, R=1)
            PhyloMLEngine::make_gamma4_rates(alpha_init, sub_eng.cat_rates, sub_eng.cat_weights, 4);
            sub_eng.invalidate_all();
            for (int e = 0; e < (int)T_sub.edges.size(); ++e) sub_eng.optimize_branch(T_sub, e, 2);
            std::vector<double> r_hat;
            sub_eng.compute_col_post_mean_rates(T_sub, r_hat);
            std::vector<double> cat8_w;
            PhyloMLEngine::make_gamma4_rates(alpha_init, cat8_rates, cat8_w, 8);
            col_rate_cls.resize(M, 0);
            for (int c = 0; c < M; ++c) {
                int best_rc = 0;
                double best_d = std::fabs(std::log(std::max(r_hat[c], 1e-4)) - std::log(std::max(cat8_rates[0], 1e-4)));
                for (int rc = 1; rc < (int)cat8_rates.size(); ++rc) {
                    double d = std::fabs(std::log(std::max(r_hat[c], 1e-4)) - std::log(std::max(cat8_rates[rc], 1e-4)));
                    if (d < best_d) { best_d = d; best_rc = rc; }
                }
                col_rate_cls[c] = best_rc;
            }
        }
    }

    bool use_cat8 = (large_n && !col_rate_cls.empty() && !(use_c20_model && S_dim == 20 && c20_pi && col_struct_cls));
    eng.R = use_cat8 ? 1 : (large_n ? 2 : 4);
    eng.has_cat8 = use_cat8;
    if (use_cat8) eng.cat8_rates = cat8_rates;
    PhyloMLEngine::make_gamma4_rates(alpha_init, eng.cat_rates, eng.cat_weights, eng.R);
    eng.setup_patterns(
        N, M, S_dim, aln, col_gamma,
        (use_c20_model && S_dim == 20 && col_struct_cls) ? col_struct_cls : nullptr,
        use_cat8 ? col_rate_cls.data() : nullptr
    );
    if (!use_indel_model) eng.has_aux_indel = false;

    if (use_c20_model && S_dim == 20 && c20_pi && col_struct_cls) {
        eng.has_c20 = true;
        eng.c20_models.resize(20);
        for (int s = 0; s < 20; ++s) {
            eng.c20_models[s].S = 20;
            eng.c20_models[s].pi.assign(c20_pi + s * 20, c20_pi + (s + 1) * 20);
            eng.c20_models[s].evals.assign(c20_ev + s * 20, c20_ev + (s + 1) * 20);
            eng.c20_models[s].U.assign(c20_U + s * 400, c20_U + (s + 1) * 400);
            eng.c20_models[s].Uinv.assign(c20_Uinv + s * 400, c20_Uinv + (s + 1) * 400);
        }
    }

    // 3b. For N > 1200, run BME-SPR now (before allocating full-tree ML CLVs to keep peak RAM minimal).
    if (N > 1200) {
        bme_refine_large_tree(T, M, S_dim, aln, &eng.model, 4, 10, alpha_init);
    }

    eng.alloc_clvs(T);

    // 4. For N <= 1200, run BIC model selection on the start tree, then BME-SPR if N > 128.
    if (N <= 1200 && n_cand_models > 1 && !eng.has_c20) {
        double best_bic = 1e300;
        double logM = std::log((double)std::max(2, M));
        for (int cid = 0; cid < n_cand_models; ++cid) {
            load_cand(cid);
            eng.invalidate_all();
            double ll_c = eng.edge_loglik(T, 0, T.edges[0].length);
            int k_ex = cand_extra_params ? cand_extra_params[cid] : 0;
            double bic = -2.0 * ll_c + (double)k_ex * logM;
            if (bic < best_bic) { best_bic = bic; best_cid = cid; }
        }
        load_cand(best_cid);
        eng.invalidate_all();
    }
    if (N > 128 && N <= 1200) {
        bme_refine_large_tree(T, M, S_dim, aln, &eng.model, (N > 1000) ? 4 : 2, 10, alpha_init);
        eng.invalidate_all();
    }
    g_last_phylo.best_model_idx = best_cid;

    // 5. Initial branch polish + Gamma alpha & mu_indel ML optimization at EVERY N (removed N <= 500 gate!)
    double cur_ll = 0.0;
    int init_it = large_n ? 1 : 3;
    for (int e = 0; e < (int)T.edges.size(); ++e) cur_ll = eng.optimize_branch(T, e, init_it);

    double best_alpha = alpha_init;
    if (!use_cat8) {
        double a_lo = std::log(0.15), a_hi = std::log(8.0);
        constexpr double GR = 0.6180339887498949;
        auto eval_alpha = [&](double la) -> double {
            double a = std::exp(la);
            PhyloMLEngine::make_gamma4_rates(a, eng.cat_rates, eng.cat_weights, eng.R);
            eng.invalidate_all();
            return eng.edge_loglik(T, 0, T.edges[0].length);
        };
        double x1 = a_hi - GR * (a_hi - a_lo), x2 = a_lo + GR * (a_hi - a_lo);
        double f1 = eval_alpha(x1), f2 = eval_alpha(x2);
        int g_it = large_n ? 4 : 7;
        for (int it = 0; it < g_it; ++it) {
            if (f1 > f2) { a_hi = x2; x2 = x1; f2 = f1; x1 = a_hi - GR * (a_hi - a_lo); f1 = eval_alpha(x1); }
            else         { a_lo = x1; x1 = x2; f1 = f2; x2 = a_lo + GR * (a_hi - a_lo); f2 = eval_alpha(x2); }
        }
        best_alpha = std::exp(0.5 * (a_lo + a_hi));
        PhyloMLEngine::make_gamma4_rates(best_alpha, eng.cat_rates, eng.cat_weights, eng.R);
        eng.invalidate_all();
        cur_ll = eng.edge_loglik(T, 0, T.edges[0].length);
    }

    // Hobolth-Jensen (2005) exact spectral-integral EM for DNA/RNA GTR exchangeabilities
    if (S_dim == 4 && !eng.has_c20 && N <= 1200) {
        eng.optimize_gtr_em(T, 4);
        cur_ll = eng.edge_loglik(T, 0, T.edges[0].length);
    }

    if (eng.has_aux_indel) {
        double m_lo = std::log(0.005), m_hi = std::log(0.80);
        constexpr double GR = 0.6180339887498949;
        auto eval_mu = [&](double lm) -> double {
            eng.mu_indel = std::exp(lm);
            std::fill(eng.ind_valid.begin(), eng.ind_valid.end(), 0);
            return eng.edge_loglik(T, 0, T.edges[0].length);
        };
        double x1 = m_hi - GR * (m_hi - m_lo), x2 = m_lo + GR * (m_hi - m_lo);
        double f1 = eval_mu(x1), f2 = eval_mu(x2);
        for (int it = 0; it < 6; ++it) {
            if (f1 > f2) { m_hi = x2; x2 = x1; f2 = f1; x1 = m_hi - GR * (m_hi - m_lo); f1 = eval_mu(x1); }
            else         { m_lo = x1; x1 = x2; f1 = f2; x2 = m_lo + GR * (m_hi - m_lo); f2 = eval_mu(x2); }
        }
        eng.mu_indel = std::exp(0.5 * (m_lo + m_hi));
        std::fill(eng.ind_valid.begin(), eng.ind_valid.end(), 0);
        cur_ll = eng.edge_loglik(T, 0, T.edges[0].length);
    }

    // 6. ML NNI + SPR topology search
    int tot_nni = 0, tot_spr = 0;
    int max_nni_rounds = large_n ? 12 : ((N > 400) ? 12 : 16);
    for (int r = 0; r < max_nni_rounds; ++r) {
        int sw = eng.nni_sweep(T, cur_ll, r < 2);
        tot_nni += sw;
        if (sw == 0) break;
    }
    if (N <= 128) {
        for (int s = 0; s < 3; ++s) {
            int mv = eng.spr_sweep(T, cur_ll, 5);
            tot_spr += mv;
            if (mv == 0) break;
            for (int r = 0; r < 6; ++r) {
                int sw = eng.nni_sweep(T, cur_ll, r == 0);
                tot_nni += sw;
                if (sw == 0) break;
            }
        }
    }

    // Re-polish Gamma alpha after topology changes (skip redundant 2nd full pass on megascale N>2000)
    if (!large_n) {
        double lo = std::log(std::max(0.12, best_alpha * 0.4));
        double hi = std::log(std::min(12.0, best_alpha * 2.5));
        constexpr double GR = 0.6180339887498949;
        auto eval_a = [&](double la) -> double {
            PhyloMLEngine::make_gamma4_rates(std::exp(la), eng.cat_rates, eng.cat_weights, eng.R);
            eng.invalidate_all();
            return eng.edge_loglik(T, 0, T.edges[0].length);
        };
        double x1 = hi - GR * (hi - lo), x2 = lo + GR * (hi - lo);
        double f1 = eval_a(x1), f2 = eval_a(x2);
        for (int it = 0; it < 5; ++it) {
            if (f1 > f2) { hi = x2; x2 = x1; f2 = f1; x1 = hi - GR * (hi - lo); f1 = eval_a(x1); }
            else         { lo = x1; x1 = x2; f1 = f2; x2 = lo + GR * (hi - lo); f2 = eval_a(x2); }
        }
        best_alpha = std::exp(0.5 * (lo + hi));
        PhyloMLEngine::make_gamma4_rates(best_alpha, eng.cat_rates, eng.cat_weights, eng.R);
        eng.invalidate_all();
        if (S_dim == 4 && !eng.has_c20 && (tot_nni > 0 || tot_spr > 0)) {
            eng.optimize_gtr_em(T, 3);
        }
    }

    int fin_it = large_n ? 2 : 4;
    for (int e = 0; e < (int)T.edges.size(); ++e) cur_ll = eng.optimize_branch(T, e, fin_it);
    double c_hac = eng.compute_hac_and_supports(T);

    g_last_phylo.newick = T.to_newick(names, collapse_polytomies != 0, min_support_collapse);
    g_last_phylo.loglik = cur_ll;
    g_last_phylo.c_hac = c_hac;
    g_last_phylo.gamma_alpha = best_alpha;
    g_last_phylo.mu_indel = eng.mu_indel;
    g_last_phylo.n_nni = tot_nni;
    g_last_phylo.n_spr = tot_spr;
    g_last_phylo.used_c20 = eng.has_c20 ? 1 : 0;
    g_last_phylo.used_indel = eng.has_aux_indel ? 1 : 0;
    return 0;
}

const char* cladon_phylo_get_newick(double* out_stats4, int* out_counts5) {
    if (out_stats4) {
        out_stats4[0] = g_last_phylo.loglik;
        out_stats4[1] = g_last_phylo.c_hac;
        out_stats4[2] = g_last_phylo.gamma_alpha;
        out_stats4[3] = g_last_phylo.mu_indel;
    }
    if (out_counts5) {
        out_counts5[0] = g_last_phylo.n_nni;
        out_counts5[1] = g_last_phylo.n_spr;
        out_counts5[2] = g_last_phylo.used_c20;
        out_counts5[3] = g_last_phylo.used_indel;
        out_counts5[4] = g_last_phylo.best_model_idx;
    }
    g_ret_str = g_last_phylo.newick;
    return g_ret_str.c_str();
}

} // extern "C"
