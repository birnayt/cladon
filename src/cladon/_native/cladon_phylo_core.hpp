#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <string>
#include <algorithm>
#include <numeric>
#include <limits>
#include <sstream>
#include <iomanip>
#include <functional>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace cladon {

// Reversible CTMC eigensystem for S states (S = 4 for DNA, S = 20 for AA / 3Di, S = 2 for Indel)
struct CTMCEigen {
    int S = 0;
    std::vector<double> pi;    // [S]
    std::vector<double> evals; // [S] (<= 0)
    std::vector<double> U;     // [S * S] row-major
    std::vector<double> Uinv;  // [S * S] row-major

    // Compute P(t) = U diag(exp(t * evals)) Uinv (row-major [S x S])
    inline void transition_P(double t, double* P) const {
        double ex[20];
        for (int k = 0; k < S; ++k) ex[k] = std::exp(t * evals[k]);
        for (int i = 0; i < S; ++i) {
            const double* ui = U.data() + i * S;
            double* pi_row = P + i * S;
            for (int j = 0; j < S; ++j) pi_row[j] = 0.0;
            for (int k = 0; k < S; ++k) {
                double c = ui[k] * ex[k];
                const double* uik = Uinv.data() + k * S;
                for (int j = 0; j < S; ++j) pi_row[j] += c * uik[j];
            }
            for (int j = 0; j < S; ++j) if (pi_row[j] < 1e-15) pi_row[j] = 1e-15;
        }
    }

    // Compute P(t), dP/dt, d2P/dt2 simultaneously for analytical Newton branch-length optimization
    inline void transition_P_d1_d2(double t, double* P, double* dP, double* d2P) const {
        double e0[20], e1[20], e2[20];
        for (int k = 0; k < S; ++k) {
            double l = evals[k];
            double e = std::exp(t * l);
            e0[k] = e;
            e1[k] = l * e;
            e2[k] = l * l * e;
        }
        for (int i = 0; i < S; ++i) {
            const double* ui = U.data() + i * S;
            double* r0 = P   + i * S;
            double* r1 = dP  + i * S;
            double* r2 = d2P + i * S;
            for (int j = 0; j < S; ++j) r0[j] = r1[j] = r2[j] = 0.0;
            for (int k = 0; k < S; ++k) {
                double c0 = ui[k] * e0[k];
                double c1 = ui[k] * e1[k];
                double c2 = ui[k] * e2[k];
                const double* uik = Uinv.data() + k * S;
                for (int j = 0; j < S; ++j) {
                    double v = uik[j];
                    r0[j] += c0 * v;
                    r1[j] += c1 * v;
                    r2[j] += c2 * v;
                }
            }
            for (int j = 0; j < S; ++j) if (r0[j] < 1e-15) r0[j] = 1e-15;
        }
    }
};

// Symmetric Jacobi eigendecomposition for small matrices (S <= 20).
// Outputs eigenvalues in evals[S] and column-major eigenvectors in V_out[i*S + k] (row i, eigenvector k).
static inline void sym_eigen_jacobi(int S, const double* M_in, double* evals, double* V_out) {
    double A[20][20], V[20][20];
    for (int i = 0; i < S; ++i) {
        for (int j = 0; j < S; ++j) {
            A[i][j] = 0.5 * (M_in[i * S + j] + M_in[j * S + i]);
            V[i][j] = (i == j) ? 1.0 : 0.0;
        }
    }
    for (int sw = 0; sw < 20; ++sw) {
        double off = 0.0;
        for (int p = 0; p < S; ++p) {
            for (int q = p + 1; q < S; ++q) {
                double apq = A[p][q];
                off += apq * apq;
                if (std::fabs(apq) < 1e-14) continue;
                double tau = (A[q][q] - A[p][p]) / (2.0 * apq);
                double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                        : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                double c = 1.0 / std::sqrt(1.0 + t * t), s = t * c;
                double app = A[p][p], aqq = A[q][q];
                A[p][p] = app - t * apq;
                A[q][q] = aqq + t * apq;
                A[p][q] = A[q][p] = 0.0;
                for (int r = 0; r < S; ++r) {
                    if (r == p || r == q) continue;
                    double arp = A[r][p], arq = A[r][q];
                    A[r][p] = A[p][r] = c * arp - s * arq;
                    A[r][q] = A[q][r] = s * arp + c * arq;
                }
                for (int r = 0; r < S; ++r) {
                    double vrp = V[r][p], vrq = V[r][q];
                    V[r][p] = c * vrp - s * vrq;
                    V[r][q] = s * vrp + c * vrq;
                }
            }
        }
        if (off < 1e-26) break;
    }
    for (int i = 0; i < S; ++i) {
        evals[i] = A[i][i];
        for (int k = 0; k < S; ++k) V_out[i * S + k] = V[i][k];
    }
}

// Build unit-rate reversible CTMC eigensystem Q = R * diag(pi) (S <= 20)
static inline void build_reversible_from_R_pi(int S, const double* R_in, const double* pi_in, CTMCEigen& out, double* out_rate = nullptr) {
    out.S = S;
    out.pi.resize(S);
    double psum = 0.0;
    for (int i = 0; i < S; ++i) { out.pi[i] = std::max(pi_in[i], 1e-8); psum += out.pi[i]; }
    for (int i = 0; i < S; ++i) out.pi[i] /= psum;

    double Q[400];
    double rate = 0.0;
    for (int i = 0; i < S; ++i) {
        double rsum = 0.0;
        for (int j = 0; j < S; ++j) {
            if (i == j) continue;
            double r_sym = std::max(0.0, 0.5 * (R_in[i * S + j] + R_in[j * S + i]));
            Q[i * S + j] = r_sym * out.pi[j];
            rsum += Q[i * S + j];
        }
        Q[i * S + i] = -rsum;
        rate += out.pi[i] * rsum;
    }
    if (out_rate) *out_rate = rate;
    double inv_rate = 1.0 / std::max(rate, 1e-12);
    for (int i = 0; i < S * S; ++i) Q[i] *= inv_rate;

    double sq[20], isq[20], A[400], ev[20], V[400];
    for (int i = 0; i < S; ++i) { sq[i] = std::sqrt(out.pi[i]); isq[i] = 1.0 / sq[i]; }
    for (int i = 0; i < S; ++i)
        for (int j = 0; j < S; ++j)
            A[i * S + j] = sq[i] * Q[i * S + j] * isq[j];
    sym_eigen_jacobi(S, A, ev, V);
    int max_k = 0;
    for (int k = 1; k < S; ++k) if (ev[k] > ev[max_k]) max_k = k;
    out.evals.resize(S);
    for (int k = 0; k < S; ++k) out.evals[k] = (k == max_k) ? 0.0 : std::min(ev[k], 0.0);
    out.U.resize(S * S);
    out.Uinv.resize(S * S);
    for (int i = 0; i < S; ++i) {
        for (int k = 0; k < S; ++k) {
            out.U[i * S + k] = isq[i] * V[i * S + k];
            out.Uinv[k * S + i] = V[i * S + k] * sq[i];
        }
    }
}

// Exact Unrooted Binary Tree (N leaves: 0..N-1, N-2 internal nodes: N..2N-3, 2N-3 undirected edges)
struct PhyloEdge {
    int u = -1, v = -1;
    double length = 0.05;
    double support = 1.0; // calibrated SH-aLRT / aBayes support in [0, 1]
};

struct UnrootedTree {
    int N = 0; // number of leaves
    std::vector<PhyloEdge> edges; // size 2N-3 (or 0 if N<3)
    // Adjacency: for node u in [0, 2N-2), deg = (u < N ? 1 : 3)
    std::vector<int> adj_node; // size (2N-2) * 3
    std::vector<int> adj_edge; // size (2N-2) * 3

    void init_star_or_empty(int n_leaves) {
        N = n_leaves;
        edges.clear();
        adj_node.assign((size_t)std::max(1, 2 * N - 2) * 3, -1);
        adj_edge.assign((size_t)std::max(1, 2 * N - 2) * 3, -1);
    }

    inline int deg(int u) const { return (u < N) ? 1 : 3; }

    void rebuild_adj() {
        int n_nodes = std::max(1, 2 * N - 2);
        adj_node.assign((size_t)n_nodes * 3, -1);
        adj_edge.assign((size_t)n_nodes * 3, -1);
        std::vector<int> cnt(n_nodes, 0);
        for (int e = 0; e < (int)edges.size(); ++e) {
            int u = edges[e].u, v = edges[e].v;
            int du = cnt[u]++, dv = cnt[v]++;
            adj_node[(size_t)u * 3 + du] = v;
            adj_edge[(size_t)u * 3 + du] = e;
            adj_node[(size_t)v * 3 + dv] = u;
            adj_edge[(size_t)v * 3 + dv] = e;
        }
    }

    // Find slot index k in [0, deg(u)) such that adj_node[u*3 + k] == v
    inline int find_slot(int u, int v) const {
        int d = deg(u);
        for (int k = 0; k < d; ++k) if (adj_node[(size_t)u * 3 + k] == v) return k;
        return -1;
    }

    // Directed edge index: 2*e for u->v, 2*e+1 for v->u
    inline int dir_edge_idx(int u, int v, int e) const {
        return (edges[e].u == u && edges[e].v == v) ? (2 * e) : (2 * e + 1);
    }

    static std::string quote_newick_name(const std::string& s) {
        bool need = s.empty();
        for (char c : s) {
            if (c <= ' ' || c == '(' || c == ')' || c == ':' || c == ',' || c == ';' || c == '[' || c == ']' || c == '\'' || c == '"') {
                need = true; break;
            }
        }
        if (!need) return s;
        std::string out = "'";
        for (char c : s) {
            if (c == '\'') out += "''";
            else out += c;
        }
        out += "'";
        return out;
    }

    // Canonical deterministic Newick string (rooted canonically at leaf 0's incident edge,
    // children sorted by minimum canonical leaf id -> 100% bit-exact permutation invariance!)
    std::string to_newick(const std::vector<std::string>& names, bool collapse_zero = false, double min_support = 0.0) const {
        if (N == 0) return "();";
        if (N == 1) return quote_newick_name(names[0]) + ";";
        if (N == 2) {
            std::ostringstream os;
            os << std::fixed << std::setprecision(6)
               << "(" << quote_newick_name(names[0]) << ":" << (edges.empty() ? 0.05 : edges[0].length * 0.5)
               << "," << quote_newick_name(names[1]) << ":" << (edges.empty() ? 0.05 : edges[0].length * 0.5) << ");";
            return os.str();
        }
        // Compute min leaf id in each directed subtree rooted away from leaf 0
        int root_int = adj_node[0]; // leaf 0's unique neighbor
        int root_e   = adj_edge[0];

        std::function<std::pair<int, std::string>(int, int, int)> dfs = [&](int u, int parent, int inc_edge) -> std::pair<int, std::string> {
            double bl = std::max(1e-6, edges[inc_edge].length);
            if (u < N) {
                std::ostringstream os;
                os << quote_newick_name(names[u]) << ":" << std::fixed << std::setprecision(6) << bl;
                return {u, os.str()};
            }
            std::vector<std::pair<int, std::string>> ch;
            for (int k = 0; k < 3; ++k) {
                int nxt = adj_node[(size_t)u * 3 + k];
                int ne  = adj_edge[(size_t)u * 3 + k];
                if (nxt == parent) continue;
                ch.push_back(dfs(nxt, u, ne));
            }
            std::sort(ch.begin(), ch.end(), [](const auto& a, const auto& b){ return a.first < b.first; });
            int min_leaf = ch[0].first;
            std::ostringstream os;
            bool is_collapsed = collapse_zero && (edges[inc_edge].support < min_support || bl <= 1.5e-5);
            if (is_collapsed) {
                for (size_t i = 0; i < ch.size(); ++i) {
                    if (i > 0) os << ",";
                    os << ch[i].second;
                }
            } else {
                os << "(";
                for (size_t i = 0; i < ch.size(); ++i) {
                    if (i > 0) os << ",";
                    os << ch[i].second;
                }
                os << ")" << std::fixed << std::setprecision(3) << edges[inc_edge].support
                   << ":" << std::setprecision(6) << bl;
            }
            return {min_leaf, os.str()};
        };

        std::vector<std::pair<int, std::string>> top;
        {
            std::ostringstream os;
            os << quote_newick_name(names[0]) << ":" << std::fixed << std::setprecision(6) << std::max(1e-6, edges[root_e].length);
            top.push_back({0, os.str()});
        }
        for (int k = 0; k < 3; ++k) {
            int nxt = adj_node[(size_t)root_int * 3 + k];
            int ne  = adj_edge[(size_t)root_int * 3 + k];
            if (nxt == 0) continue;
            top.push_back(dfs(nxt, root_int, ne));
        }
        std::sort(top.begin(), top.end(), [](const auto& a, const auto& b){ return a.first < b.first; });
        std::ostringstream out;
        out << "(";
        for (size_t i = 0; i < top.size(); ++i) {
            if (i > 0) out << ",";
            out << top[i].second;
        }
        out << ");";
        return out.str();
    }
};

// Exact BIONJ (Gascuel 1997) from symmetric distance matrix D[N x N] (deterministic canonical tie-breaking!)
static UnrootedTree build_bionj(int N, const double* D_in) {
    UnrootedTree T;
    T.init_star_or_empty(N);
    if (N == 2) {
        T.edges.push_back({0, 1, std::max(1e-5, D_in[1]), 1.0});
        T.rebuild_adj();
        return T;
    }
    if (N < 2) return T;

    std::vector<double> D((size_t)N * N), V((size_t)N * N);
    for (size_t i = 0; i < (size_t)N * (size_t)N; ++i) { D[i] = V[i] = std::max(0.0, D_in[i]); }
    std::vector<int> active(N);
    std::iota(active.begin(), active.end(), 0); // maps active slot -> node id
    std::vector<int> min_leaf(2 * N - 2);
    for (int i = 0; i < N; ++i) min_leaf[i] = i;

    int next_node = N;
    int r = N;
    std::vector<double> row_sum(N);

    while (r > 3) {
        for (int a = 0; a < r; ++a) {
            double s = 0.0;
            const double* da = D.data() + (size_t)a * N;
            for (int b = 0; b < r; ++b) if (b != a) s += da[b];
            row_sum[a] = s;
        }
        double best_q = 1e30;
        int best_a = 0, best_b = 1;
        for (int a = 0; a < r; ++a) {
            const double* da = D.data() + (size_t)a * N;
            for (int b = a + 1; b < r; ++b) {
                double q = (r - 2) * da[b] - row_sum[a] - row_sum[b];
                if (q < best_q - 1e-12 || (std::fabs(q - best_q) <= 1e-12 &&
                    std::make_pair(min_leaf[active[a]], min_leaf[active[b]]) <
                    std::make_pair(min_leaf[active[best_a]], min_leaf[active[best_b]]))) {
                    best_q = q;
                    best_a = a;
                    best_b = b;
                }
            }
        }
        int u = active[best_a], v = active[best_b];
        double dab = D[(size_t)best_a * N + best_b];
        double vab = V[(size_t)best_a * N + best_b];
        double lu = 0.5 * dab + (row_sum[best_a] - row_sum[best_b]) / (2.0 * (r - 2));
        double lv = dab - lu;
        lu = std::max(1e-5, lu);
        lv = std::max(1e-5, lv);

        int w = next_node++;
        min_leaf[w] = std::min(min_leaf[u], min_leaf[v]);
        T.edges.push_back({u, w, lu, 1.0});
        T.edges.push_back({v, w, lv, 1.0});

        // Gascuel BIONJ optimal variance weight lambda in [0, 1]
        double lam = 0.5;
        if (vab > 1e-12) {
            double num = 0.0;
            for (int k = 0; k < r; ++k) {
                if (k == best_a || k == best_b) continue;
                num += V[(size_t)best_b * N + k] - V[(size_t)best_a * N + k];
            }
            lam = 0.5 + num / (2.0 * (r - 2) * vab);
            lam = std::clamp(lam, 0.0, 1.0);
        }

        // Replace best_a with w, move last active (r-1) into best_b
        for (int k = 0; k < r; ++k) {
            if (k == best_a || k == best_b) continue;
            double dnew = lam * (D[(size_t)best_a * N + k] - lu) + (1.0 - lam) * (D[(size_t)best_b * N + k] - lv);
            double vnew = lam * V[(size_t)best_a * N + k] + (1.0 - lam) * V[(size_t)best_b * N + k] - lam * (1.0 - lam) * vab;
            dnew = std::max(0.0, dnew);
            vnew = std::max(0.0, vnew);
            D[(size_t)best_a * N + k] = D[(size_t)k * N + best_a] = dnew;
            V[(size_t)best_a * N + k] = V[(size_t)k * N + best_a] = vnew;
        }
        active[best_a] = w;
        if (best_b != r - 1) {
            active[best_b] = active[r - 1];
            for (int k = 0; k < r - 1; ++k) {
                if (k == best_b) continue;
                D[(size_t)best_b * N + k] = D[(size_t)k * N + best_b] = D[(size_t)(r - 1) * N + k];
                V[(size_t)best_b * N + k] = V[(size_t)k * N + best_b] = V[(size_t)(r - 1) * N + k];
            }
        }
        --r;
    }

    // Final 3 nodes meet at last internal node w = next_node
    int a = active[0], b = active[1], c = active[2];
    double dab = D[1], dac = D[2], dbc = D[N + 2];
    double la = std::max(1e-5, 0.5 * (dab + dac - dbc));
    double lb = std::max(1e-5, 0.5 * (dab + dbc - dac));
    double lc = std::max(1e-5, 0.5 * (dac + dbc - dab));
    int w = next_node++;
    T.edges.push_back({a, w, la, 1.0});
    T.edges.push_back({b, w, lb, 1.0});
    T.edges.push_back({c, w, lc, 1.0});
    T.rebuild_adj();
    return T;
}

// Fast O(N * sqrt(N)) / O(N log N) Landmark-BIONJ + Incremental Distance-Insertion Starting Tree for large N (>800)
// Recursive O(N sqrt(N)) Landmark-BIONJ (scales landmarks as ceil(2*sqrt(N)) and recurses cleanly
// into buckets > 180 — ZERO greedy chain insertion at 10k-100k taxa!)
static UnrootedTree build_fast_large_tree_rec(
    const std::vector<int>& subset,
    int M, int S_dim,
    const uint8_t* aln
) {
    int N = (int)subset.size();
    auto jukes_dist = [&](int u_global, int v_global) -> double {
        const uint8_t* su = aln + (size_t)u_global * M;
        const uint8_t* sv = aln + (size_t)v_global * M;
        int match = 0, valid = 0;
        for (int c = 0; c < M; ++c) {
            uint8_t a = su[c], b = sv[c];
            if (a < S_dim && b < S_dim) {
                valid++;
                if (a == b) match++;
            }
        }
        if (valid == 0) return 3.0;
        double p = 1.0 - (double)match / valid;
        double b_fac = (S_dim == 4) ? 0.75 : 0.95;
        if (p >= b_fac - 0.01) return 4.0;
        return -b_fac * std::log(1.0 - p / b_fac);
    };

    if (N <= 180) {
        std::vector<double> D((size_t)N * N, 0.0);
        #pragma omp parallel for schedule(dynamic) if (N >= 32)
        for (int i = 0; i < N; ++i) {
            for (int j = i + 1; j < N; ++j) {
                double d = jukes_dist(subset[i], subset[j]);
                D[(size_t)i * N + j] = D[(size_t)j * N + i] = d;
            }
        }
        return build_bionj(N, D.data());
    }

    // Scale landmarks cleanly with N: K = min(N, clamp(ceil(2 * sqrt(N)), 64, 512))
    int K = std::min(N, std::clamp((int)std::ceil(2.0 * std::sqrt((double)N)), 64, 512));
    std::vector<int> seeds;
    seeds.reserve(K);
    std::vector<uint8_t> in_seed(N, 0);
    std::vector<double> min_d(N, 1e30);
    std::vector<int> nearest_seed(N, 0); // local index in 0..N-1
    seeds.push_back(0);
    in_seed[0] = 1;
    for (int k = 1; k < K; ++k) {
        int last = seeds.back();
        #pragma omp parallel for schedule(static) if (N >= 256)
        for (int i = 0; i < N; ++i) {
            if (in_seed[i]) continue;
            double d = jukes_dist(subset[i], subset[last]);
            if (d < min_d[i]) { min_d[i] = d; nearest_seed[i] = last; }
        }
        int best = -1; double best_d = -1.0;
        for (int i = 0; i < N; ++i) {
            if (!in_seed[i] && min_d[i] > best_d) { best_d = min_d[i]; best = i; }
        }
        if (best < 0 || best_d <= 1e-12) break;
        seeds.push_back(best);
        in_seed[best] = 1;
    }
    K = (int)seeds.size();
    {
        int last = seeds.back();
        #pragma omp parallel for schedule(static) if (N >= 256)
        for (int i = 0; i < N; ++i) {
            if (in_seed[i]) continue;
            double d = jukes_dist(subset[i], subset[last]);
            if (d < min_d[i]) { min_d[i] = d; nearest_seed[i] = last; }
        }
    }
    if (K < 3) {
        // Degenerate all-identical subset: balanced binary star
        std::vector<double> D((size_t)N * N, 1e-5);
        for (int i = 0; i < N; ++i) D[(size_t)i * N + i] = 0.0;
        if (N <= 1200) return build_bionj(N, D.data());
        UnrootedTree T; T.init_star_or_empty(N);
        T.edges.push_back({0, N, 1e-5, 1.0});
        T.edges.push_back({1, N, 1e-5, 1.0});
        for (int i = 2; i < N - 1; ++i) {
            T.edges.push_back({N + i - 2, N + i - 1, 1e-5, 1.0});
            T.edges.push_back({i, N + i - 1, 1e-5, 1.0});
        }
        T.edges.push_back({N - 1, 2 * N - 3, 1e-5, 1.0});
        T.rebuild_adj();
        return T;
    }

    std::vector<double> Dk((size_t)K * K, 0.0);
    #pragma omp parallel for schedule(dynamic)
    for (int i = 0; i < K; ++i) {
        for (int j = i + 1; j < K; ++j) {
            double d = jukes_dist(subset[seeds[i]], subset[seeds[j]]);
            Dk[(size_t)i * K + j] = Dk[(size_t)j * K + i] = d;
        }
    }
    UnrootedTree T_seed = build_bionj(K, Dk.data());

    UnrootedTree T;
    T.init_star_or_empty(N);
    auto map_node = [&](int x) -> int { return (x < K) ? seeds[x] : (N + (x - K)); };
    for (const auto& e : T_seed.edges) {
        T.edges.push_back({map_node(e.u), map_node(e.v), e.length, 1.0});
    }
    int next_int = N + (K - 2);

    std::vector<std::vector<int>> buckets(N);
    for (int i = 0; i < N; ++i) {
        if (!in_seed[i]) buckets[nearest_seed[i]].push_back(i);
    }

    T.rebuild_adj();
    for (int si = 0; si < K; ++si) {
        int s = seeds[si];
        auto& bkt = buckets[s];
        if (bkt.empty()) continue;
        int cur_edge_idx = T.adj_edge[(size_t)s * 3 + 0];
        double orig_len  = T.edges[cur_edge_idx].length;

        std::vector<int> grp_local;
        grp_local.reserve(bkt.size() + 1);
        grp_local.push_back(s);
        for (int x : bkt) grp_local.push_back(x);
        int G = (int)grp_local.size();

        if (G == 2) {
            int w = next_int++;
            double d01 = std::max(1e-5, jukes_dist(subset[s], subset[bkt[0]]));
            if (T.edges[cur_edge_idx].u == s) T.edges[cur_edge_idx].u = w;
            else T.edges[cur_edge_idx].v = w;
            T.edges[cur_edge_idx].length = std::max(1e-5, orig_len - 0.25 * d01);
            T.edges.push_back({w, s, 0.5 * d01, 1.0});
            T.edges.push_back({w, bkt[0], 0.5 * d01, 1.0});
        } else {
            // Recursive landmark-BIONJ for ANY bucket size (zero greedy chain insertion!)
            std::vector<int> grp_global(G);
            for (int i = 0; i < G; ++i) grp_global[i] = subset[grp_local[i]];
            UnrootedTree Tg = build_fast_large_tree_rec(grp_global, M, S_dim, aln);
            int se = Tg.adj_edge[0];
            int sn = Tg.adj_node[0];
            int base_int = next_int;
            next_int += (G - 2);
            int w_attach = next_int++;
            auto map_g = [&](int x) -> int { return (x < G) ? grp_local[x] : (base_int + (x - G)); };
            if (T.edges[cur_edge_idx].u == s) T.edges[cur_edge_idx].u = w_attach;
            else T.edges[cur_edge_idx].v = w_attach;
            T.edges[cur_edge_idx].length = std::max(1e-5, orig_len * 0.5);
            for (int e = 0; e < (int)Tg.edges.size(); ++e) {
                int gu = map_g(Tg.edges[e].u);
                int gv = map_g(Tg.edges[e].v);
                if (e == se) {
                    double half = std::max(1e-5, Tg.edges[e].length * 0.5);
                    T.edges.push_back({w_attach, s, half, 1.0});
                    T.edges.push_back({w_attach, map_g(sn), half, 1.0});
                } else {
                    T.edges.push_back({gu, gv, Tg.edges[e].length, 1.0});
                }
            }
        }
    }
    T.rebuild_adj();
    return T;
}

static UnrootedTree build_fast_large_tree(
    int N, int M, int S_dim,
    const uint8_t* aln,
    const double* /*pi_bg*/
) {
    if (N <= 1200) {
        auto jukes_dist = [&](int u, int v) -> double {
            const uint8_t* su = aln + (size_t)u * M;
            const uint8_t* sv = aln + (size_t)v * M;
            int match = 0, valid = 0;
            for (int c = 0; c < M; ++c) {
                uint8_t a = su[c], b = sv[c];
                if (a < S_dim && b < S_dim) { valid++; if (a == b) match++; }
            }
            if (valid == 0) return 3.0;
            double p = 1.0 - (double)match / valid;
            double b_fac = (S_dim == 4) ? 0.75 : 0.95;
            if (p >= b_fac - 0.01) return 4.0;
            return -b_fac * std::log(1.0 - p / b_fac);
        };
        std::vector<double> D((size_t)N * N, 0.0);
        #pragma omp parallel for schedule(dynamic)
        for (int i = 0; i < N; ++i) {
            for (int j = i + 1; j < N; ++j) {
                double d = jukes_dist(i, j);
                D[(size_t)i * N + j] = D[(size_t)j * N + i] = d;
            }
        }
        return build_bionj(N, D.data());
    }
    std::vector<int> all_ids(N);
    std::iota(all_ids.begin(), all_ids.end(), 0);
    return build_fast_large_tree_rec(all_ids, M, S_dim, aln);
}

// Profile-distance telescoping BME-NNI + BME-SPR with 0.05 pruning window
// Uses exact CTMC evolutionary substitution similarity S_ij = P(0.5)_ij / sqrt(P(0.5)_ii * P(0.5)_jj) (derived directly
// from the active reversible CTMC model — zero extra empirical constants!) for protein evolutionary chemistry!
static void bme_refine_large_tree(
    UnrootedTree& T, int M, int S_dim, const uint8_t* aln,
    const CTMCEigen* model_opt = nullptr, int n_spr_rounds = 4, int spr_radius = 10,
    double gamma_alpha = 1.0
) {
    int N = T.N;
    if (N < 5 || M <= 0) return;

    // Build symmetric positive evolutionary similarity matrix S_mat[S_dim x S_dim] in [0, 1] from CTMC P(t=0.5)!
    double S_mat[20][20];
    for (int i = 0; i < S_dim; ++i)
        for (int j = 0; j < S_dim; ++j) S_mat[i][j] = (i == j) ? 1.0 : 0.0;
    bool use_ctmc_sim = (model_opt != nullptr && S_dim == 20 && model_opt->S == 20);
    if (use_ctmc_sim) {
        double P05[400];
        model_opt->transition_P(0.5, P05);
        for (int i = 0; i < 20; ++i) {
            for (int j = 0; j < 20; ++j) {
                double pij = 0.5 * (P05[i * 20 + j] / std::max(model_opt->pi[j], 1e-12) +
                                    P05[j * 20 + i] / std::max(model_opt->pi[i], 1e-12));
                double pii = P05[i * 20 + i] / std::max(model_opt->pi[i], 1e-12);
                double pjj = P05[j * 20 + j] / std::max(model_opt->pi[j], 1e-12);
                S_mat[i][j] = std::clamp(pij / std::sqrt(std::max(1e-12, pii * pjj)), 0.0, 1.0);
            }
        }
    }

    int P = std::min(M, (N > 20000) ? 128 : 256);
    std::vector<int> cols(P);
    if (M <= P) {
        std::iota(cols.begin(), cols.end(), 0);
    } else {
        // Prefer parsimony-informative columns (>=2 states with count >= 2), stratified across Gini impurity
        // quantiles so both slow/conserved (deep-split) and faster (shallow-split) sites are represented.
        std::vector<std::pair<double,int>> cv_info, cv_var;
        cv_info.reserve(M); cv_var.reserve(M);
        int step_u = std::max(1, N / 256);
        for (int c = 0; c < M; ++c) {
            int cnt[20] = {0}, tot = 0;
            for (int u = 0; u < N; u += step_u) { uint8_t st = aln[(size_t)u * M + c]; if (st < S_dim) { cnt[st]++; tot++; } }
            if (tot < 4) continue;
            double h = 1.0;
            int n_ge2 = 0;
            for (int s = 0; s < S_dim; ++s) {
                double f = (double)cnt[s] / tot;
                h -= f * f;
                if (cnt[s] >= 2) n_ge2++;
            }
            if (n_ge2 >= 2) cv_info.push_back({h, c});
            else if (h > 1e-4) cv_var.push_back({h, c});
        }
        auto& cv = cv_info.empty() ? cv_var : cv_info;
        if ((int)cv.size() < P && &cv == &cv_info && !cv_var.empty()) {
            cv.insert(cv.end(), cv_var.begin(), cv_var.end());
        }
        if (cv.empty()) return;
        std::sort(cv.begin(), cv.end(),
                  [](auto& a, auto& b){ return (a.first != b.first) ? (a.first < b.first) : (a.second < b.second); });
        int n_avail = (int)cv.size();
        P = std::min(n_avail, P);
        cols.resize(P);
        if (P == n_avail) {
            for (int p = 0; p < P; ++p) cols[p] = cv[p].second;
        } else {
            for (int p = 0; p < P; ++p) {
                size_t idx = (size_t)std::llround((double)p * (n_avail - 1) / std::max(1, P - 1));
                cols[p] = cv[idx].second;
            }
        }
    }

    const size_t PSZ = (size_t)P * S_dim;
    std::vector<uint8_t> leaf_st((size_t)N * P);
    #pragma omp parallel for schedule(static)
    for (int u = 0; u < N; ++u) {
        const uint8_t* src = aln + (size_t)u * M;
        uint8_t* dst = leaf_st.data() + (size_t)u * P;
        for (int p = 0; p < P; ++p) dst[p] = src[cols[p]];
    }

    // Factor S_mat = L * L^T via Cholesky/spectral? Even simpler & faster: pre-project every 20-state profile p -> q = S_half * p?
    // Or directly evaluate <p1, S_mat * p2> in 20x20 (or precompute S_half = V diag(sqrt(lam)) V^T so <S_half p1, S_half p2> == p1^T S_mat p2 in ONLY 20 MACs!!).
    float S_half[20][20];
    for (int i = 0; i < S_dim; ++i)
        for (int j = 0; j < S_dim; ++j) S_half[i][j] = (i == j) ? 1.0f : 0.0f;
    if (use_ctmc_sim) {
        double S_flat[400], ev[20], V[400];
        for (int i = 0; i < 20; ++i)
            for (int j = 0; j < 20; ++j) S_flat[i * 20 + j] = S_mat[i][j];
        sym_eigen_jacobi(20, S_flat, ev, V);
        for (int k = 0; k < 20; ++k) {
            double sl = std::sqrt(std::max(0.0, ev[k]));
            for (int s = 0; s < 20; ++s) S_half[s][k] = (float)(sl * V[s * 20 + k]);
        }
    }

    // Exact continuous-Gamma spectral CTMC expected distance curve:
    // f(t; alpha) = 1 - sum_k c_k * (1 - t * lambda_k / alpha)^(-alpha),
    // where c_k = (U^{-1} S Pi U)_{kk} >= 0. Tabulated once and inverted via binary search.
    constexpr int F_TAB_N = 1024;
    std::vector<double> t_tab(F_TAB_N), f_tab(F_TAB_N);
    bool use_spectral_inv = (model_opt != nullptr && model_opt->S == S_dim);
    if (use_spectral_inv) {
        double ck[20];
        for (int k = 0; k < S_dim; ++k) {
            double sum = 0.0;
            for (int i = 0; i < S_dim; ++i) {
                double uki = model_opt->Uinv[k * S_dim + i];
                for (int j = 0; j < S_dim; ++j) {
                    sum += uki * S_mat[i][j] * model_opt->pi[j] * model_opt->U[j * S_dim + k];
                }
            }
            ck[k] = std::max(0.0, sum);
        }
        double a_eff = std::clamp(gamma_alpha, 0.1, 100.0);
        constexpr double T_MIN = 1e-4, T_MAX = 15.0;
        double log_ratio = std::log(T_MAX / T_MIN);
        t_tab[0] = 0.0; f_tab[0] = 0.0;
        for (int idx = 1; idx < F_TAB_N; ++idx) {
            double t = T_MIN * std::exp(log_ratio * (double)(idx - 1) / (F_TAB_N - 2));
            double es = 0.0;
            for (int k = 0; k < S_dim; ++k) {
                double lk = model_opt->evals[k];
                double mgf = (a_eff >= 99.0) ? std::exp(t * lk) : std::pow(1.0 - t * lk / a_eff, -a_eff);
                es += ck[k] * mgf;
            }
            t_tab[idx] = t;
            f_tab[idx] = std::max(f_tab[idx - 1], 1.0 - es);
        }
    }

    int E = (int)T.edges.size(), n_dir = 2 * E;
    // Store projected evolutionary profiles [P * S_dim] directly in `prof` so inner dot product is STILL O(S_dim) = 20 MACs!
    std::vector<std::vector<float>> prof(n_dir);
    std::vector<uint8_t> pvalid(n_dir, 0);

    auto combine_two = [&](int u0, const float* p0, int u1, const float* p1, float* dst) {
        const uint8_t* ls0 = (u0 >= 0 && u0 < N) ? (leaf_st.data() + (size_t)u0 * P) : nullptr;
        const uint8_t* ls1 = (u1 >= 0 && u1 < N) ? (leaf_st.data() + (size_t)u1 * P) : nullptr;
        for (int p = 0; p < P; ++p) {
            float* dp = dst + (size_t)p * S_dim;
            bool g0 = ls0 ? (ls0[p] >= S_dim) : (p0[(size_t)p * S_dim] < -1e8f);
            bool g1 = ls1 ? (ls1[p] >= S_dim) : (p1[(size_t)p * S_dim] < -1e8f);
            if (g0 && g1) { dp[0] = -1e9f; continue; }
            const float* row0 = ls0 ? (g0 ? nullptr : S_half[ls0[p]]) : (g0 ? nullptr : (p0 + (size_t)p * S_dim));
            const float* row1 = ls1 ? (g1 ? nullptr : S_half[ls1[p]]) : (g1 ? nullptr : (p1 + (size_t)p * S_dim));
            if (!row0) {
                for (int s = 0; s < S_dim; ++s) dp[s] = row1[s];
            } else if (!row1) {
                for (int s = 0; s < S_dim; ++s) dp[s] = row0[s];
            } else {
                for (int s = 0; s < S_dim; ++s) dp[s] = 0.5f * (row0[s] + row1[s]);
            }
        }
    };

    auto ensure_prof = [&](int u, int v, int e) {
        int de = T.dir_edge_idx(u, v, e);
        if (u < N || pvalid[de]) return;
        struct Fr { int u, v, e, de; bool exp; };
        std::vector<Fr> stk = {{u, v, e, de, false}};
        while (!stk.empty()) {
            Fr f = stk.back(); stk.pop_back();
            if (f.u < N || pvalid[f.de]) continue;
            int cn[2], ce[2], cde[2], cnt = 0;
            for (int k = 0; k < 3; ++k) {
                int nxt = T.adj_node[(size_t)f.u * 3 + k], ne = T.adj_edge[(size_t)f.u * 3 + k];
                if (nxt == f.v) continue;
                cn[cnt] = nxt; ce[cnt] = ne; cde[cnt] = T.dir_edge_idx(nxt, f.u, ne); cnt++;
            }
            bool r0 = (cn[0] < N) || pvalid[cde[0]], r1 = (cn[1] < N) || pvalid[cde[1]];
            if (!f.exp && (!r0 || !r1)) {
                f.exp = true; stk.push_back(f);
                if (!r0) stk.push_back({cn[0], f.u, ce[0], cde[0], false});
                if (!r1) stk.push_back({cn[1], f.u, ce[1], cde[1], false});
                continue;
            }
            if (prof[f.de].size() != PSZ) prof[f.de].resize(PSZ);
            combine_two(
                cn[0], (cn[0] < N) ? nullptr : prof[cde[0]].data(),
                cn[1], (cn[1] < N) ? nullptr : prof[cde[1]].data(),
                prof[f.de].data()
            );
            pvalid[f.de] = 1;
        }
    };

    auto inv_from = [&](int start_node, int excl = -1) {
        std::vector<std::pair<int,int>> stk;
        int d0 = T.deg(start_node);
        for (int k = 0; k < d0; ++k) {
            int nxt = T.adj_node[(size_t)start_node * 3 + k], ne = T.adj_edge[(size_t)start_node * 3 + k];
            if (nxt == excl) continue;
            int de = T.dir_edge_idx(start_node, nxt, ne);
            if (pvalid[de]) { pvalid[de] = 0; stk.push_back({nxt, start_node}); }
        }
        while (!stk.empty()) {
            auto [u, par] = stk.back(); stk.pop_back();
            int du = T.deg(u);
            for (int k = 0; k < du; ++k) {
                int nxt = T.adj_node[(size_t)u * 3 + k], ne = T.adj_edge[(size_t)u * 3 + k];
                if (nxt == par) continue;
                int de = T.dir_edge_idx(u, nxt, ne);
                if (pvalid[de]) { pvalid[de] = 0; stk.push_back({nxt, u}); }
            }
        }
    };

    const double b_fac = (S_dim == 4) ? 0.75 : 0.95;
    // Exact site-wise Euclidean profile distance: 0.5 * ||q1 - q2||^2 averaged over shared non-gap sites.
    // Eliminates mismatched gap-mask variance subtraction and guarantees corr_p >= 0 identically.
    auto pdist = [&](int u1, const float* p1, int u2, const float* p2) -> double {
        const uint8_t* ls1 = (u1 >= 0 && u1 < N) ? (leaf_st.data() + (size_t)u1 * P) : nullptr;
        const uint8_t* ls2 = (u2 >= 0 && u2 < N) ? (leaf_st.data() + (size_t)u2 * P) : nullptr;
        double sum_d = 0.0; int nv = 0;
        if (ls1 && ls2) {
            for (int p = 0; p < P; ++p) {
                uint8_t a = ls1[p], b = ls2[p];
                if (a < S_dim && b < S_dim) { nv++; sum_d += 1.0 - S_mat[a][b]; }
            }
        } else if (ls1) {
            for (int p = 0; p < P; ++p) {
                uint8_t a = ls1[p]; const float* q2 = p2 + (size_t)p * S_dim;
                if (a < S_dim && q2[0] > -1e8f) {
                    nv++;
                    const float* r1 = S_half[a];
                    float acc = 0.0f;
                    for (int s = 0; s < S_dim; ++s) { float d = r1[s] - q2[s]; acc += d * d; }
                    sum_d += 0.5 * (double)acc;
                }
            }
        } else if (ls2) {
            for (int p = 0; p < P; ++p) {
                uint8_t b = ls2[p]; const float* q1 = p1 + (size_t)p * S_dim;
                if (b < S_dim && q1[0] > -1e8f) {
                    nv++;
                    const float* r2 = S_half[b];
                    float acc = 0.0f;
                    for (int s = 0; s < S_dim; ++s) { float d = q1[s] - r2[s]; acc += d * d; }
                    sum_d += 0.5 * (double)acc;
                }
            }
        } else {
            for (int p = 0; p < P; ++p) {
                const float* q1 = p1 + (size_t)p * S_dim; const float* q2 = p2 + (size_t)p * S_dim;
                if (q1[0] < -1e8f || q2[0] < -1e8f) continue;
                nv++;
                float acc = 0.0f;
                for (int s = 0; s < S_dim; ++s) { float d = q1[s] - q2[s]; acc += d * d; }
                sum_d += 0.5 * (double)acc;
            }
        }
        if (nv < 2) return 2.5;
        double corr_p = std::max(0.0, sum_d / nv);
        if (use_spectral_inv) {
            if (corr_p <= 0.0) return 0.0;
            if (corr_p >= f_tab.back()) return t_tab.back();
            auto it = std::lower_bound(f_tab.begin(), f_tab.end(), corr_p);
            int idx = (int)(it - f_tab.begin());
            if (idx <= 0) return 0.0;
            double f0 = f_tab[idx - 1], f1 = f_tab[idx];
            double frac = (f1 > f0 + 1e-15) ? ((corr_p - f0) / (f1 - f0)) : 0.0;
            return t_tab[idx - 1] + frac * (t_tab[idx] - t_tab[idx - 1]);
        }
        double cp = std::clamp(corr_p, 0.0, b_fac - 0.01);
        return -b_fac * std::log(1.0 - cp / b_fac);
    };

    auto apply_nni = [&](int e, int u, int v, int b_slot_u, int c_slot_v) {
        int b_node = T.adj_node[(size_t)u * 3 + b_slot_u], b_edge = T.adj_edge[(size_t)u * 3 + b_slot_u];
        int c_node = T.adj_node[(size_t)v * 3 + c_slot_v], c_edge = T.adj_edge[(size_t)v * 3 + c_slot_v];
        if (T.edges[b_edge].u == u) T.edges[b_edge].u = v; else T.edges[b_edge].v = v;
        if (T.edges[c_edge].u == v) T.edges[c_edge].u = u; else T.edges[c_edge].v = u;
        int bs = T.find_slot(b_node, u), cs = T.find_slot(c_node, v);
        T.adj_node[(size_t)u * 3 + b_slot_u] = c_node; T.adj_edge[(size_t)u * 3 + b_slot_u] = c_edge;
        T.adj_node[(size_t)v * 3 + c_slot_v] = b_node; T.adj_edge[(size_t)v * 3 + c_slot_v] = b_edge;
        if (bs >= 0) T.adj_node[(size_t)b_node * 3 + bs] = v;
        if (cs >= 0) T.adj_node[(size_t)c_node * 3 + cs] = u;
        inv_from(u, v); inv_from(v, u);
        pvalid[2*e] = 0; pvalid[2*e+1] = 0;
    };

    auto run_nni = [&](int mr) {
        for (int r = 0; r < mr; ++r) {
            int sw = 0;
            for (int e = 0; e < E; ++e) {
                int u = T.edges[e].u, v = T.edges[e].v;
                if (u < N || v < N) continue;
                int un[2], ue[2], ude[2], us[2], cu = 0, vn[2], ve[2], vde[2], vs[2], cv = 0;
                for (int k = 0; k < 3; ++k) { int n = T.adj_node[(size_t)u*3+k], ne = T.adj_edge[(size_t)u*3+k]; if (n != v) { un[cu]=n; ue[cu]=ne; ude[cu]=T.dir_edge_idx(n,u,ne); us[cu]=k; cu++; } }
                for (int k = 0; k < 3; ++k) { int n = T.adj_node[(size_t)v*3+k], ne = T.adj_edge[(size_t)v*3+k]; if (n != u) { vn[cv]=n; ve[cv]=ne; vde[cv]=T.dir_edge_idx(n,v,ne); vs[cv]=k; cv++; } }
                ensure_prof(un[0],u,ue[0]); ensure_prof(un[1],u,ue[1]); ensure_prof(vn[0],v,ve[0]); ensure_prof(vn[1],v,ve[1]);
                auto dpair = [&](int a, int da, int b, int db) {
                    return pdist(a, (a<N)?nullptr:prof[da].data(),
                                 b, (b<N)?nullptr:prof[db].data());
                };
                double s0 = dpair(un[0],ude[0], un[1],ude[1]) + dpair(vn[0],vde[0], vn[1],vde[1]);
                double s1 = dpair(un[0],ude[0], vn[0],vde[0]) + dpair(un[1],ude[1], vn[1],vde[1]);
                double s2 = dpair(un[0],ude[0], vn[1],vde[1]) + dpair(un[1],ude[1], vn[0],vde[0]);
                if (s1 < s0 - 1e-4 && s1 <= s2) { apply_nni(e, u, v, us[1], vs[0]); sw++; }
                else if (s2 < s0 - 1e-4 && s2 < s1) { apply_nni(e, u, v, us[1], vs[1]); sw++; }
            }
            if (sw == 0) break;
        }
    };

    run_nni(8);

    for (int sr = 0; sr < n_spr_rounds; ++sr) {
        int moves = 0;
        for (int pe = 0; pe < E; ++pe) {
            for (int side = 0; side < 2; ++side) {
                int pnode = (side == 0) ? T.edges[pe].u : T.edges[pe].v;
                int sub   = (side == 0) ? T.edges[pe].v : T.edges[pe].u;
                if (pnode < N) continue;
                int na = -1, ea = -1, nb = -1, eb = -1;
                for (int k = 0; k < 3; ++k) {
                    int n = T.adj_node[(size_t)pnode*3+k], ne = T.adj_edge[(size_t)pnode*3+k];
                    if (n == sub) continue;
                    if (na < 0) { na = n; ea = ne; } else { nb = n; eb = ne; }
                }
                int de_sub = T.dir_edge_idx(sub, pnode, pe);
                int de_na  = T.dir_edge_idx(na, pnode, ea);
                int de_nb  = T.dir_edge_idx(nb, pnode, eb);
                ensure_prof(sub, pnode, pe); ensure_prof(na, pnode, ea); ensure_prof(nb, pnode, eb);
                const float* p_sub = (sub < N) ? nullptr : prof[de_sub].data();
                const float* p_na  = (na  < N) ? nullptr : prof[de_na].data();
                const float* p_nb  = (nb  < N) ? nullptr : prof[de_nb].data();

                struct BfsNode { int node; int par; int depth; double cum_gain; int inc_leaf; std::vector<float> inc_prof; };
                std::vector<BfsNode> q;
                q.reserve(64);
                auto push_root = [&](int nd, int inc_u, const float* inc_p) {
                    if (nd < N) return;
                    BfsNode bn{nd, pnode, 1, 0.0, (inc_u < N) ? inc_u : -1, {}};
                    if (inc_u >= N) bn.inc_prof.assign(inc_p, inc_p + PSZ);
                    q.push_back(std::move(bn));
                };
                push_root(na, nb, p_nb);
                push_root(nb, na, p_na);

                int best_re = -1;
                double best_gain = 1e-4;
                for (size_t qi = 0; qi < q.size(); ++qi) {
                    int cur = q[qi].node, par = q[qi].par, depth = q[qi].depth;
                    int cn[2], ce[2], cnt = 0;
                    for (int k = 0; k < 3; ++k) {
                        int n = T.adj_node[(size_t)cur*3+k], ne = T.adj_edge[(size_t)cur*3+k];
                        if (n == par) continue;
                        cn[cnt] = n; ce[cnt] = ne; cnt++;
                    }
                    if (cnt != 2) continue;
                    int inc_l = q[qi].inc_leaf;
                    const float* inc_p = q[qi].inc_prof.empty() ? nullptr : q[qi].inc_prof.data();
                    double d_sub_inc = pdist(sub, p_sub, inc_l, inc_p);
                    int de0 = T.dir_edge_idx(cn[0], cur, ce[0]), de1 = T.dir_edge_idx(cn[1], cur, ce[1]);
                    ensure_prof(cn[0], cur, ce[0]); ensure_prof(cn[1], cur, ce[1]);
                    const float* p0 = (cn[0] < N) ? nullptr : prof[de0].data();
                    const float* p1 = (cn[1] < N) ? nullptr : prof[de1].data();
                    double d_01 = pdist(cn[0], p0, cn[1], p1);

                    for (int i = 0; i < 2; ++i) {
                        int nxt = cn[i], re = ce[i], oth = cn[1 - i];
                        const float* pnxt = (i == 0) ? p0 : p1;
                        const float* poth = (i == 0) ? p1 : p0;
                        double d_sub_nxt = pdist(sub, p_sub, nxt, pnxt);
                        double d_inc_oth = pdist(inc_l, inc_p, oth, poth);
                        double step_gain = 0.25 * ((d_sub_inc + d_01) - (d_sub_nxt + d_inc_oth));
                        double new_gain = q[qi].cum_gain + step_gain;
                        if (new_gain > best_gain) { best_gain = new_gain; best_re = re; }
                        if (depth < spr_radius && nxt >= N && new_gain > best_gain - 0.05) {
                            std::vector<float> comb(PSZ);
                            combine_two(inc_l, inc_p, oth, poth, comb.data());
                            q.push_back({nxt, cur, depth + 1, new_gain, -1, std::move(comb)});
                        }
                    }
                }
                if (best_re >= 0 && best_re != pe && best_re != ea && best_re != eb) {
                    int rx = T.edges[best_re].u, ry = T.edges[best_re].v;
                    double bl_a = T.edges[ea].length, bl_b = T.edges[eb].length, bl_r = T.edges[best_re].length;
                    if (T.edges[ea].u == pnode) T.edges[ea].u = nb; else T.edges[ea].v = nb;
                    T.edges[ea].length = std::min(5.0, bl_a + bl_b);
                    int sb_nb = T.find_slot(nb, pnode); if (sb_nb >= 0) { T.adj_node[(size_t)nb*3+sb_nb] = na; T.adj_edge[(size_t)nb*3+sb_nb] = ea; }
                    int sa_na = T.find_slot(na, pnode); if (sa_na >= 0) { T.adj_node[(size_t)na*3+sa_na] = nb; }
                    T.edges[best_re].u = rx; T.edges[best_re].v = pnode; T.edges[best_re].length = std::max(1e-5, 0.5 * bl_r);
                    T.edges[eb].u = pnode; T.edges[eb].v = ry; T.edges[eb].length = std::max(1e-5, 0.5 * bl_r);
                    int s_rx = T.find_slot(rx, ry); if (s_rx >= 0) { T.adj_node[(size_t)rx*3+s_rx] = pnode; T.adj_edge[(size_t)rx*3+s_rx] = best_re; }
                    int s_ry = T.find_slot(ry, rx); if (s_ry >= 0) { T.adj_node[(size_t)ry*3+s_ry] = pnode; T.adj_edge[(size_t)ry*3+s_ry] = eb; }
                    T.adj_node[(size_t)pnode*3+0] = sub; T.adj_edge[(size_t)pnode*3+0] = pe;
                    T.adj_node[(size_t)pnode*3+1] = rx;  T.adj_edge[(size_t)pnode*3+1] = best_re;
                    T.adj_node[(size_t)pnode*3+2] = ry;  T.adj_edge[(size_t)pnode*3+2] = eb;
                    inv_from(na, nb); inv_from(nb, na); inv_from(pnode, sub); pvalid[T.dir_edge_idx(pnode, sub, pe)] = 0;
                    pvalid[2*ea]=pvalid[2*ea+1]=pvalid[2*eb]=pvalid[2*eb+1]=pvalid[2*best_re]=pvalid[2*best_re+1]=0;
                    moves++;
                    break;
                }
            }
        }
        run_nni(4);
        if (moves == 0) break;
    }
}

// Felsenstein Maximum-Likelihood Engine (DNA GTR / Protein LG / Observed-Structure C20 + Internal-Indel + Discrete Gamma + Bartlett HAC)
struct PhyloMLEngine {
    int N = 0;       // taxa
    int M = 0;       // original alignment columns
    int S = 20;      // primary discrete states (4 DNA or 20 AA)
    int P = 0;       // compressed unique site patterns
    int R = 4;       // rate categories (Gamma4 / FreeRate)
    bool is_dna = false;

    CTMCEigen model;
    std::vector<double> cat_rates;   // [R]
    std::vector<double> cat_weights; // [R]

    // Compressed patterns: pat_data[leaf * P + p] in 0..S-1 or S for gap/missing
    std::vector<uint8_t> pat_data;
    std::vector<double> pat_w;       // [P] total weight of pattern (sum of gamma_c)
    std::vector<int> col_to_pat;     // [M] maps original alignment column -> pattern p (for HAC!)
    std::vector<double> col_gamma;   // [M] per-column homology weight

    // Optional structural / auxiliary channels (for protein real-structure likelihood & HAC!)
    bool has_aux_indel = false;
    CTMCEigen indel_model;           // 2-state F81 binary indel model
    std::vector<uint8_t> indel_data; // [N * M_ind] (0=present, 1=internal-gap, 2=terminal-missing '?')
    std::vector<double> indel_w;     // [M_ind] run-length conserved weights omega_c
    int M_ind = 0;
    double mu_indel = 0.05; // self-calibrated ML indel-to-substitution clock ratio!

    // Optional Observed-Structure C20 conditional AA models (20 pre-eigendecomposed Q^{AA|s})
    bool has_c20 = false;
    std::vector<CTMCEigen> c20_models; // [20]
    std::vector<int> pat_struct_class; // [P] dominant structural state s in 0..19 for each pattern

    // Optional CAT8 per-site rate classes (R=1 CLV with 8 discrete Gamma-quantile rates for N > 2,000)
    bool has_cat8 = false;
    std::vector<double> cat8_rates;   // [8]
    std::vector<int> pat_rate_cls;     // [P] rate class in 0..7 for each pattern

    // Lean Directed CLVs: ONLY allocated for internal-node-sourced directed edges (src >= N)!
    // Leaf tips (src < N) read compact uint8 state codes directly (-50% RAM & 20x faster leaf matvec!).
    // For megascale trees (N > 2000), internal CLVs are stored in FP32 with FP64 log-scaling exponents (-75% total RAM!).
    bool use_f32_clv = false;
    std::vector<std::vector<double>> clv;
    std::vector<std::vector<float>>  clv_f32;
    std::vector<std::vector<double>> clv_scale;
    std::vector<uint8_t> clv_valid;

    // Optional indel directed CLVs (internal-node-sourced only): [M_ind * 2] + [M_ind] scale
    std::vector<std::vector<double>> ind_clv;
    std::vector<std::vector<double>> ind_scale;
    std::vector<uint8_t> ind_valid;

    static void make_gamma4_rates(double alpha, std::vector<double>& rates, std::vector<double>& weights, int R_cats = 4) {
        rates.resize(R_cats);
        weights.assign(R_cats, 1.0 / R_cats);
        if (R_cats == 1) { rates[0] = 1.0; return; }
        // Discrete Gamma median-of-quantile rates (Yang 1994) via exact bisection on regularized incomplete gamma
        // Fast exact bisection on regularized incomplete gamma P(a, x)
        auto log_gamma_p = [](double a, double x) -> double {
            if (x <= 0.0) return 0.0;
            if (x < a + 1.0) {
                double ap = a, sum = 1.0 / a, del = sum;
                for (int n = 1; n <= 200; ++n) {
                    ap += 1.0; del *= x / ap; sum += del;
                    if (std::fabs(del) < std::fabs(sum) * 1e-12) break;
                }
                return sum * std::exp(-x + a * std::log(x) - std::lgamma(a));
            } else {
                double b = x + 1.0 - a, c = 1e30, d = 1.0 / b, h = d;
                for (int i = 1; i <= 200; ++i) {
                    double an = -i * (i - a); b += 2.0;
                    d = an * d + b; if (std::fabs(d) < 1e-30) d = 1e-30;
                    c = b + an / c; if (std::fabs(c) < 1e-30) c = 1e-30;
                    d = 1.0 / d; double del = d * c; h *= del;
                    if (std::fabs(del - 1.0) < 1e-12) break;
                }
                return 1.0 - std::exp(-x + a * std::log(x) - std::lgamma(a)) * h;
            }
        };
        auto inv_gamma = [&](double p) -> double {
            double lo = 0.0, hi = std::max(20.0, a_hi(alpha));
            while (log_gamma_p(alpha, hi) < p && hi < 1e6) hi *= 2.0;
            for (int it = 0; it < 64; ++it) {
                double mid = 0.5 * (lo + hi);
                if (log_gamma_p(alpha, mid) < p) lo = mid; else hi = mid;
            }
            return 0.5 * (lo + hi);
        };
        // Exact Yang (1994) mean-of-quantile discrete Gamma rates: r_k = R * [P(alpha+1, b_k) - P(alpha+1, a_k)]
        double sum = 0.0;
        double prev_p = 0.0;
        for (int k = 0; k < R_cats; ++k) {
            double cur_p = (k + 1 == R_cats) ? 1.0 : log_gamma_p(alpha + 1.0, inv_gamma((double)(k + 1) / R_cats));
            rates[k] = std::max(1e-4, (double)R_cats * (cur_p - prev_p));
            prev_p = cur_p;
            sum += rates[k];
        }
        for (int k = 0; k < R_cats; ++k) rates[k] *= (R_cats / sum);
    }

    static double a_hi(double alpha) { return alpha + 12.0 * std::sqrt(alpha) + 20.0; }

    void setup_patterns(
        int n_taxa, int n_cols, int n_states,
        const uint8_t* aln,           // [N * M]
        const double* gamma_col,      // [M] or nullptr
        const int* col_struct_cls = nullptr, // optional [M] dominant 3Di state for C20
        const int* col_rate_cls = nullptr    // optional [M] CAT8 rate class in 0..7
    ) {
        N = n_taxa; M = n_cols; S = n_states;
        is_dna = (S == 4);
        col_gamma.resize(M, 1.0);
        if (gamma_col) for (int c = 0; c < M; ++c) col_gamma[c] = gamma_col[c];

        // Compress identical columns (including optional structural class) into unique patterns
        std::vector<int> order(M);
        std::iota(order.begin(), order.end(), 0);
        auto norm_st = [&](uint8_t v) -> uint8_t { return (v < S) ? v : (uint8_t)S; };
        auto col_less = [&](int c1, int c2) -> bool {
            if (col_struct_cls && col_struct_cls[c1] != col_struct_cls[c2])
                return col_struct_cls[c1] < col_struct_cls[c2];
            if (col_rate_cls && col_rate_cls[c1] != col_rate_cls[c2])
                return col_rate_cls[c1] < col_rate_cls[c2];
            for (int u = 0; u < N; ++u) {
                uint8_t a = norm_st(aln[(size_t)u * M + c1]);
                uint8_t b = norm_st(aln[(size_t)u * M + c2]);
                if (a != b) return a < b;
            }
            return false;
        };
        auto col_eq = [&](int c1, int c2) -> bool {
            if (col_struct_cls && col_struct_cls[c1] != col_struct_cls[c2]) return false;
            if (col_rate_cls && col_rate_cls[c1] != col_rate_cls[c2]) return false;
            for (int u = 0; u < N; ++u) {
                if (norm_st(aln[(size_t)u * M + c1]) != norm_st(aln[(size_t)u * M + c2])) return false;
            }
            return true;
        };
        std::sort(order.begin(), order.end(), col_less);

        col_to_pat.assign(M, 0);
        std::vector<int> rep_cols;
        pat_w.clear();
        for (int idx = 0; idx < M; ++idx) {
            int c = order[idx];
            if (col_gamma[c] <= 1e-6) { col_to_pat[c] = -1; continue; }
            if (rep_cols.empty() || !col_eq(rep_cols.back(), c)) {
                int pid = (int)rep_cols.size();
                rep_cols.push_back(c);
                pat_w.push_back(col_gamma[c]);
                col_to_pat[c] = pid;
            } else {
                int pid = (int)rep_cols.size() - 1;
                pat_w[pid] += col_gamma[c];
                col_to_pat[c] = pid;
            }
        }
        P = (int)rep_cols.size();
        pat_data.resize((size_t)N * P);
        pat_struct_class.assign(P, -1);
        pat_rate_cls.assign(P, -1);
        for (int p = 0; p < P; ++p) {
            int c = rep_cols[p];
            if (col_struct_cls) pat_struct_class[p] = col_struct_cls[c];
            if (col_rate_cls) pat_rate_cls[p] = col_rate_cls[c];
            for (int u = 0; u < N; ++u) {
                pat_data[(size_t)u * P + p] = norm_st(aln[(size_t)u * M + c]);
            }
        }

        // Build internal-only run-length-conserved indel patterns (terminal overhangs strictly coded as '?' = 2!)
        setup_internal_indels(aln);
    }

    void setup_internal_indels(const uint8_t* aln) {
        // Streaming O(M) gap run-length accumulation (eliminates O(N*M) run_len matrix).
        std::vector<int> first_res(N, M), last_res(N, -1);
        std::vector<int> n_int_gap(M, 0), n_pres(M, 0);
        std::vector<double> inv_r_sum(M, 0.0);
        int64_t all_int_gaps = 0, all_int_cells = 0;

        for (int u = 0; u < N; ++u) {
            const uint8_t* row = aln + (size_t)u * M;
            int fr = M, lr = -1;
            for (int c = 0; c < M; ++c) {
                if (row[c] < S) {
                    if (fr == M) fr = c;
                    lr = c;
                }
            }
            first_res[u] = fr;
            last_res[u] = lr;
            int c = fr;
            while (c <= lr) {
                if (row[c] == S) {
                    int st = c;
                    while (c <= lr && row[c] == S) ++c;
                    double inv_rl = 1.0 / (double)(c - st);
                    for (int k = st; k < c; ++k) {
                        n_int_gap[k]++;
                        inv_r_sum[k] += inv_rl;
                    }
                    all_int_gaps += (c - st);
                    all_int_cells += (c - st);
                } else if (row[c] < S) {
                    n_pres[c]++;
                    all_int_cells++;
                    ++c;
                } else {
                    // Ambiguous/missing non-gap character (> S, e.g. N, X, B, Z, ?, IUPAC): coded as '?' (state 2)
                    ++c;
                }
            }
        }

        // Collect all-present and internally-gapped columns (including all-0 columns removes ascertainment bias
        // on p1 and mu_indel, and compressing identical columns collapses all-0 sites into a single pattern!).
        bool any_gap_col = false;
        std::vector<int> raw_cols;
        std::vector<double> raw_w;
        raw_cols.reserve(M); raw_w.reserve(M);
        for (int c = 0; c < M; ++c) {
            if (col_gamma[c] <= 1e-6 || n_pres[c] < 2) continue;
            if (n_int_gap[c] >= 1) {
                any_gap_col = true;
                raw_cols.push_back(c);
                raw_w.push_back((inv_r_sum[c] / n_int_gap[c]) * col_gamma[c]);
            } else {
                raw_cols.push_back(c);
                raw_w.push_back(col_gamma[c]);
            }
        }
        has_aux_indel = any_gap_col;
        M_ind = 0;
        indel_w.clear();
        indel_data.clear();
        if (!has_aux_indel) return;

        auto ind_state = [&](int u, int c) -> uint8_t {
            if (c < first_res[u] || c > last_res[u]) return 2;
            uint8_t st = aln[(size_t)u * M + c];
            if (st == S) return 1;
            return (st < S) ? 0 : 2;
        };
        int n_raw = (int)raw_cols.size();
        std::vector<int> ord(n_raw);
        std::iota(ord.begin(), ord.end(), 0);
        auto iless = [&](int i1, int i2) -> bool {
            int c1 = raw_cols[i1], c2 = raw_cols[i2];
            if (n_int_gap[c1] != n_int_gap[c2]) return n_int_gap[c1] < n_int_gap[c2];
            for (int u = 0; u < N; ++u) {
                uint8_t a = ind_state(u, c1), b = ind_state(u, c2);
                if (a != b) return a < b;
            }
            return false;
        };
        auto ieq = [&](int c1, int c2) -> bool {
            if (n_int_gap[c1] != n_int_gap[c2]) return false;
            for (int u = 0; u < N; ++u) {
                if (ind_state(u, c1) != ind_state(u, c2)) return false;
            }
            return true;
        };
        std::sort(ord.begin(), ord.end(), iless);

        std::vector<int> rep_cols;
        rep_cols.reserve(n_raw);
        for (int idx = 0; idx < n_raw; ++idx) {
            int c = raw_cols[ord[idx]];
            double w = raw_w[ord[idx]];
            if (rep_cols.empty() || !ieq(rep_cols.back(), c)) {
                rep_cols.push_back(c);
                indel_w.push_back(w);
            } else {
                indel_w.back() += w;
            }
        }
        M_ind = (int)rep_cols.size();
        indel_data.resize((size_t)N * M_ind);
        for (int ic = 0; ic < M_ind; ++ic) {
            int c = rep_cols[ic];
            for (int u = 0; u < N; ++u) {
                indel_data[(size_t)u * M_ind + ic] = ind_state(u, c);
            }
        }
        // Build exact 2-state F81 binary indel CTMC using unbiased full-alignment internal gap fraction
        double p1 = std::clamp((all_int_cells > 0) ? ((double)all_int_gaps / (double)all_int_cells) : 0.05, 0.005, 0.50);
        double p0 = 1.0 - p1;
        indel_model.S = 2;
        indel_model.pi = {p0, p1};
        double mu = 1.0 / (2.0 * p0 * p1);
        indel_model.evals = {0.0, -mu};
        indel_model.U    = {1.0,  p1, 1.0, -p0};
        indel_model.Uinv = {p0,   p1, 1.0, -1.0};
    }

    void alloc_clvs(const UnrootedTree& T) {
        int E = (int)T.edges.size();
        int n_dir = 2 * E;
        use_f32_clv = (N > 2000);
        clv.clear(); clv_f32.clear();
        if (use_f32_clv) clv_f32.resize(n_dir);
        else             clv.resize(n_dir);
        clv_scale.resize(n_dir);
        clv_valid.assign(n_dir, 0);
        if (has_aux_indel) {
            ind_clv.clear(); ind_scale.clear();
            ind_clv.resize(n_dir);
            ind_scale.resize(n_dir);
            ind_valid.assign(n_dir, 0);
        }
        size_t sz = (size_t)R * P * S;
        size_t sc_sz = (size_t)R * P;
        for (int e = 0; e < E; ++e) {
            for (int side = 0; side < 2; ++side) {
                int src = (side == 0) ? T.edges[e].u : T.edges[e].v;
                int de = 2 * e + side;
                if (src >= N) {
                    if (use_f32_clv) clv_f32[de].assign(sz, 1.0f);
                    else             clv[de].assign(sz, 1.0);
                    clv_scale[de].assign(sc_sz, 0.0);
                    if (has_aux_indel) {
                        ind_clv[de].assign((size_t)M_ind * 2, 1.0);
                        ind_scale[de].assign((size_t)M_ind, 0.0);
                    }
                } else {
                    clv_valid[de] = 1;
                    if (has_aux_indel) ind_valid[de] = 1;
                }
            }
        }
    }

    void invalidate_all() {
        std::fill(clv_valid.begin(), clv_valid.end(), 0);
        if (has_aux_indel) std::fill(ind_valid.begin(), ind_valid.end(), 0);
    }

    // Invalidate all directed edges pointing AWAY from node u (after a local move touching u)
    void invalidate_from(const UnrootedTree& T, int start_node, int exclude_nbr = -1) {
        std::vector<std::pair<int,int>> stk;
        int d0 = T.deg(start_node);
        for (int k = 0; k < d0; ++k) {
            int nxt = T.adj_node[(size_t)start_node * 3 + k];
            int e   = T.adj_edge[(size_t)start_node * 3 + k];
            if (nxt == exclude_nbr) continue;
            int de = T.dir_edge_idx(start_node, nxt, e);
            if (clv_valid[de]) {
                clv_valid[de] = 0;
                if (has_aux_indel) ind_valid[de] = 0;
                stk.push_back({nxt, start_node});
            }
        }
        while (!stk.empty()) {
            auto [u, par] = stk.back();
            stk.pop_back();
            int du = T.deg(u);
            for (int k = 0; k < du; ++k) {
                int nxt = T.adj_node[(size_t)u * 3 + k];
                int e   = T.adj_edge[(size_t)u * 3 + k];
                if (nxt == par) continue;
                int de = T.dir_edge_idx(u, nxt, e);
                if (clv_valid[de]) {
                    clv_valid[de] = 0;
                    if (has_aux_indel) ind_valid[de] = 0;
                    stk.push_back({nxt, u});
                }
            }
        }
    }

    // Compute directed CLV for edge e oriented u -> v (representing subtree on the u side, evaluated AT node u!)
    // Wait: standard convention — clv[u->v] holds likelihood of subtree behind u conditioned on state AT u!
    inline bool dir_valid(int de) const {
        return clv_valid[de] && (!has_aux_indel || ind_valid[de]);
    }

    void ensure_clv(const UnrootedTree& T, int u, int v, int e) {
        int de = T.dir_edge_idx(u, v, e);
        if (dir_valid(de)) return;

        // Iterative post-order stack so deep 10,000-taxon trees never overflow the C++ call stack
        struct Frame { int u, v, e, de; bool expanded; };
        std::vector<Frame> stk;
        stk.push_back({u, v, e, de, false});

        while (!stk.empty()) {
            Frame f = stk.back();
            stk.pop_back();
            if (dir_valid(f.de)) continue;

            if (f.u < N) {
                clv_valid[f.de] = 1;
                if (has_aux_indel) ind_valid[f.de] = 1;
                continue;
            }

            int c_node[2], c_edge[2], c_de[2], cnt = 0;
            for (int k = 0; k < 3; ++k) {
                int nxt = T.adj_node[(size_t)f.u * 3 + k];
                int ne  = T.adj_edge[(size_t)f.u * 3 + k];
                if (nxt == f.v) continue;
                c_node[cnt] = nxt;
                c_edge[cnt] = ne;
                c_de[cnt]   = T.dir_edge_idx(nxt, f.u, ne);
                cnt++;
            }

            bool r0 = (c_node[0] < N) || dir_valid(c_de[0]);
            bool r1 = (c_node[1] < N) || dir_valid(c_de[1]);
            if (!f.expanded && (!r0 || !r1)) {
                f.expanded = true;
                stk.push_back(f);
                if (!r0) stk.push_back({c_node[0], f.u, c_edge[0], c_de[0], false});
                if (!r1) stk.push_back({c_node[1], f.u, c_edge[1], c_de[1], false});
                continue;
            }

            size_t need_sz = (size_t)R * P * S;
            if (use_f32_clv) {
                if (clv_f32[f.de].size() != need_sz) clv_f32[f.de].resize(need_sz);
            } else {
                if (clv[f.de].size() != need_sz) clv[f.de].resize(need_sz);
            }
            if (clv_scale[f.de].size() != (size_t)R * P) clv_scale[f.de].resize((size_t)R * P);

            double t1 = std::max(1e-6, T.edges[c_edge[0]].length);
            double t2 = std::max(1e-6, T.edges[c_edge[1]].length);
            if (!clv_valid[f.de]) {
                double* sc  = clv_scale[f.de].data();
                const uint8_t* tip1 = (c_node[0] < N) ? (pat_data.data() + (size_t)c_node[0] * P) : nullptr;
                const uint8_t* tip2 = (c_node[1] < N) ? (pat_data.data() + (size_t)c_node[1] * P) : nullptr;
                const double* s1_64 = (!tip1 && !use_f32_clv) ? clv[c_de[0]].data() : nullptr;
                const double* s2_64 = (!tip2 && !use_f32_clv) ? clv[c_de[1]].data() : nullptr;
                const float*  s1_32 = (!tip1 &&  use_f32_clv) ? clv_f32[c_de[0]].data() : nullptr;
                const float*  s2_32 = (!tip2 &&  use_f32_clv) ? clv_f32[c_de[1]].data() : nullptr;
                const double* sc1 = tip1 ? nullptr : clv_scale[c_de[0]].data();
                const double* sc2 = tip2 ? nullptr : clv_scale[c_de[1]].data();
                double* dst64 = use_f32_clv ? nullptr : clv[f.de].data();
                float*  dst32 = use_f32_clv ? clv_f32[f.de].data() : nullptr;

                std::vector<double> P1((size_t)R * S * S), P2((size_t)R * S * S);
                for (int r = 0; r < R; ++r) {
                    model.transition_P(t1 * cat_rates[r], P1.data() + (size_t)r * S * S);
                    model.transition_P(t2 * cat_rates[r], P2.data() + (size_t)r * S * S);
                }
                double P1_cat[8 * 400], P2_cat[8 * 400];
                bool use_cat = (has_cat8 && !has_c20 && R == 1 && !cat8_rates.empty() && (int)cat8_rates.size() <= 8);
                if (use_cat) {
                    int ncat = (int)cat8_rates.size();
                    for (int rc = 0; rc < ncat; ++rc) {
                        model.transition_P(t1 * cat8_rates[rc], P1_cat + (size_t)rc * S * S);
                        model.transition_P(t2 * cat8_rates[rc], P2_cat + (size_t)rc * S * S);
                    }
                }
                std::vector<double> P1_c20, P2_c20;
                if (has_c20 && S == 20) {
                    P1_c20.resize((size_t)20 * R * 400);
                    P2_c20.resize((size_t)20 * R * 400);
                    for (int cs = 0; cs < 20; ++cs) {
                        for (int r = 0; r < R; ++r) {
                            c20_models[cs].transition_P(t1 * cat_rates[r], P1_c20.data() + ((size_t)cs * R + r) * 400);
                            c20_models[cs].transition_P(t2 * cat_rates[r], P2_c20.data() + ((size_t)cs * R + r) * 400);
                        }
                    }
                }

                for (int r = 0; r < R; ++r) {
                    const double* m1_base = P1.data() + (size_t)r * S * S;
                    const double* m2_base = P2.data() + (size_t)r * S * S;
                    const double* v1_64 = s1_64 ? (s1_64 + (size_t)r * P * S) : nullptr;
                    const double* v2_64 = s2_64 ? (s2_64 + (size_t)r * P * S) : nullptr;
                    const float*  v1_32 = s1_32 ? (s1_32 + (size_t)r * P * S) : nullptr;
                    const float*  v2_32 = s2_32 ? (s2_32 + (size_t)r * P * S) : nullptr;
                    double* d_64 = dst64 ? (dst64 + (size_t)r * P * S) : nullptr;
                    float*  d_32 = dst32 ? (dst32 + (size_t)r * P * S) : nullptr;
                    const double* lsc1 = sc1 ? (sc1 + (size_t)r * P) : nullptr;
                    const double* lsc2 = sc2 ? (sc2 + (size_t)r * P) : nullptr;
                    double* lsc = sc + (size_t)r * P;

                    #pragma omp parallel for schedule(static) if (P >= 96) num_threads(std::min(8, omp_get_max_threads()))
                    for (int p = 0; p < P; ++p) {
                        const double* m1 = (has_c20 && pat_struct_class[p] >= 0)
                            ? (P1_c20.data() + ((size_t)pat_struct_class[p] * R + r) * 400)
                            : ((use_cat && pat_rate_cls[p] >= 0) ? (P1_cat + (size_t)pat_rate_cls[p] * S * S) : m1_base);
                        const double* m2 = (has_c20 && pat_struct_class[p] >= 0)
                            ? (P2_c20.data() + ((size_t)pat_struct_class[p] * R + r) * 400)
                            : ((use_cat && pat_rate_cls[p] >= 0) ? (P2_cat + (size_t)pat_rate_cls[p] * S * S) : m2_base);
                        double tmp[20];
                        double mx = 0.0;
                        uint8_t st1 = tip1 ? tip1[p] : 255;
                        uint8_t st2 = tip2 ? tip2[p] : 255;
                        const double* u1_64 = v1_64 ? (v1_64 + (size_t)p * S) : nullptr;
                        const double* u2_64 = v2_64 ? (v2_64 + (size_t)p * S) : nullptr;
                        const float*  u1_32 = v1_32 ? (v1_32 + (size_t)p * S) : nullptr;
                        const float*  u2_32 = v2_32 ? (v2_32 + (size_t)p * S) : nullptr;

                        double b1[20], b2[20];
                        if (tip1) {
                            if (st1 < S) { for (int i = 0; i < S; ++i) b1[i] = m1[i * S + st1]; }
                            else         { for (int i = 0; i < S; ++i) b1[i] = 1.0; }
                        } else if (u1_64) {
                            for (int i = 0; i < S; ++i) {
                                const double* r1 = m1 + i * S; double a = 0.0;
                                #pragma omp simd reduction(+:a)
                                for (int j = 0; j < S; ++j) a += r1[j] * u1_64[j];
                                b1[i] = a;
                            }
                        } else {
                            for (int i = 0; i < S; ++i) {
                                const double* r1 = m1 + i * S; double a = 0.0;
                                #pragma omp simd reduction(+:a)
                                for (int j = 0; j < S; ++j) a += r1[j] * (double)u1_32[j];
                                b1[i] = a;
                            }
                        }
                        if (tip2) {
                            if (st2 < S) { for (int i = 0; i < S; ++i) b2[i] = m2[i * S + st2]; }
                            else         { for (int i = 0; i < S; ++i) b2[i] = 1.0; }
                        } else if (u2_64) {
                            for (int i = 0; i < S; ++i) {
                                const double* r2 = m2 + i * S; double a = 0.0;
                                #pragma omp simd reduction(+:a)
                                for (int j = 0; j < S; ++j) a += r2[j] * u2_64[j];
                                b2[i] = a;
                            }
                        } else {
                            for (int i = 0; i < S; ++i) {
                                const double* r2 = m2 + i * S; double a = 0.0;
                                #pragma omp simd reduction(+:a)
                                for (int j = 0; j < S; ++j) a += r2[j] * (double)u2_32[j];
                                b2[i] = a;
                            }
                        }
                        for (int i = 0; i < S; ++i) {
                            double prod = b1[i] * b2[i];
                            tmp[i] = prod;
                            if (prod > mx) mx = prod;
                        }
                        double add_sc = (lsc1 ? lsc1[p] : 0.0) + (lsc2 ? lsc2[p] : 0.0);
                        double thresh = use_f32_clv ? 1e-12 : 1e-25;
                        if (mx < thresh && mx > 0.0) {
                            double inv = 1.0 / mx;
                            for (int i = 0; i < S; ++i) tmp[i] *= inv;
                            add_sc += std::log(mx);
                        }
                        if (d_64) {
                            double* out = d_64 + (size_t)p * S;
                            for (int i = 0; i < S; ++i) out[i] = tmp[i];
                        } else {
                            float* out = d_32 + (size_t)p * S;
                            for (int i = 0; i < S; ++i) out[i] = (float)tmp[i];
                        }
                        lsc[p] = add_sc;
                    }
                }
                clv_valid[f.de] = 1;
            }
            if (has_aux_indel && !ind_valid[f.de]) {
                if (ind_clv[f.de].size() != (size_t)M_ind * 2) ind_clv[f.de].resize((size_t)M_ind * 2);
                if (ind_scale[f.de].size() != (size_t)M_ind) ind_scale[f.de].resize((size_t)M_ind);
                double Pi1[4], Pi2[4];
                indel_model.transition_P(t1 * mu_indel, Pi1);
                indel_model.transition_P(t2 * mu_indel, Pi2);
                const uint8_t* itip1 = (c_node[0] < N) ? (indel_data.data() + (size_t)c_node[0] * M_ind) : nullptr;
                const uint8_t* itip2 = (c_node[1] < N) ? (indel_data.data() + (size_t)c_node[1] * M_ind) : nullptr;
                const double* iv1 = itip1 ? nullptr : ind_clv[c_de[0]].data();
                const double* iv2 = itip2 ? nullptr : ind_clv[c_de[1]].data();
                const double* is1 = itip1 ? nullptr : ind_scale[c_de[0]].data();
                const double* is2 = itip2 ? nullptr : ind_scale[c_de[1]].data();
                double* idst = ind_clv[f.de].data();
                double* isc  = ind_scale[f.de].data();
                for (int p = 0; p < M_ind; ++p) {
                    double l10, l11, l20, l21;
                    if (itip1) {
                        uint8_t s = itip1[p];
                        l10 = (s == 0) ? Pi1[0] : (s == 1 ? Pi1[1] : 1.0);
                        l11 = (s == 0) ? Pi1[2] : (s == 1 ? Pi1[3] : 1.0);
                    } else {
                        l10 = Pi1[0]*iv1[2*p] + Pi1[1]*iv1[2*p+1];
                        l11 = Pi1[2]*iv1[2*p] + Pi1[3]*iv1[2*p+1];
                    }
                    if (itip2) {
                        uint8_t s = itip2[p];
                        l20 = (s == 0) ? Pi2[0] : (s == 1 ? Pi2[1] : 1.0);
                        l21 = (s == 0) ? Pi2[2] : (s == 1 ? Pi2[3] : 1.0);
                    } else {
                        l20 = Pi2[0]*iv2[2*p] + Pi2[1]*iv2[2*p+1];
                        l21 = Pi2[2]*iv2[2*p] + Pi2[3]*iv2[2*p+1];
                    }
                    double a0 = l10 * l20, a1 = l11 * l21;
                    double mx = std::max(a0, a1);
                    double add_sc = (is1 ? is1[p] : 0.0) + (is2 ? is2[p] : 0.0);
                    if (mx < 1e-25 && mx > 0.0) { a0 /= mx; a1 /= mx; add_sc += std::log(mx); }
                    idst[2*p] = a0; idst[2*p+1] = a1; isc[p] = add_sc;
                }
                ind_valid[f.de] = 1;
            }
            clv_valid[f.de] = 1;
        }
    }

    // Evaluate total log-likelihood (and optional d1, d2 wrt edge length t) across edge e = (u, v)
    double edge_loglik(const UnrootedTree& T, int e, double t, double* d1_out = nullptr, double* d2_out = nullptr, std::vector<double>* per_pat_ll = nullptr) {
        int u = T.edges[e].u, v = T.edges[e].v;
        if (u >= N) ensure_clv(T, u, v, e);
        if (v >= N) ensure_clv(T, v, u, e);
        int du = 2 * e;
        int dv = 2 * e + 1;
        const uint8_t* tipu = (u < N) ? (pat_data.data() + (size_t)u * P) : nullptr;
        const uint8_t* tipv = (v < N) ? (pat_data.data() + (size_t)v * P) : nullptr;
        const double* lu64 = (!tipu && !use_f32_clv) ? clv[du].data() : nullptr;
        const double* lv64 = (!tipv && !use_f32_clv) ? clv[dv].data() : nullptr;
        const float*  lu32 = (!tipu &&  use_f32_clv) ? clv_f32[du].data() : nullptr;
        const float*  lv32 = (!tipv &&  use_f32_clv) ? clv_f32[dv].data() : nullptr;
        const double* scu  = tipu ? nullptr : clv_scale[du].data();
        const double* scv  = tipv ? nullptr : clv_scale[dv].data();

        bool need_deriv = (d1_out != nullptr);
        std::vector<double> Pm((size_t)R * S * S), dPm, d2Pm;
        if (need_deriv) { dPm.resize((size_t)R * S * S); d2Pm.resize((size_t)R * S * S); }
        if (!(has_cat8 && !has_c20 && R == 1 && !cat8_rates.empty() && (int)cat8_rates.size() <= 8)) {
            for (int r = 0; r < R; ++r) {
                if (need_deriv) {
                    model.transition_P_d1_d2(t * cat_rates[r], Pm.data() + (size_t)r*S*S, dPm.data() + (size_t)r*S*S, d2Pm.data() + (size_t)r*S*S);
                } else {
                    model.transition_P(t * cat_rates[r], Pm.data() + (size_t)r*S*S);
                }
            }
        }

        double Pm_cat[8 * 400], dPm_cat[8 * 400], d2Pm_cat[8 * 400];
        bool use_cat = (has_cat8 && !has_c20 && R == 1 && !cat8_rates.empty() && (int)cat8_rates.size() <= 8);
        if (use_cat) {
            int ncat = (int)cat8_rates.size();
            for (int rc = 0; rc < ncat; ++rc) {
                size_t off = (size_t)rc * S * S;
                if (need_deriv) model.transition_P_d1_d2(t * cat8_rates[rc], Pm_cat + off, dPm_cat + off, d2Pm_cat + off);
                else            model.transition_P(t * cat8_rates[rc], Pm_cat + off);
            }
        }
        std::vector<double> Pm_c20, dPm_c20, d2Pm_c20;
        if (has_c20 && S == 20) {
            Pm_c20.resize((size_t)20 * R * 400);
            if (need_deriv) { dPm_c20.resize((size_t)20 * R * 400); d2Pm_c20.resize((size_t)20 * R * 400); }
            for (int cs = 0; cs < 20; ++cs) {
                for (int r = 0; r < R; ++r) {
                    size_t off = ((size_t)cs * R + r) * 400;
                    if (need_deriv) c20_models[cs].transition_P_d1_d2(t * cat_rates[r], Pm_c20.data()+off, dPm_c20.data()+off, d2Pm_c20.data()+off);
                    else            c20_models[cs].transition_P(t * cat_rates[r], Pm_c20.data()+off);
                }
            }
        }

        if (per_pat_ll) per_pat_ll->assign(P, 0.0);
        double tot_ll = 0.0, tot_d1 = 0.0, tot_d2 = 0.0;

        #pragma omp parallel for schedule(static) reduction(+:tot_ll,tot_d1,tot_d2) if (P >= 96) num_threads(std::min(8, omp_get_max_threads()))
        for (int p = 0; p < P; ++p) {
            double wp = pat_w[p];
            int cs = (has_c20 && S == 20) ? pat_struct_class[p] : -1;
            const double* pi_p = (cs >= 0) ? c20_models[cs].pi.data() : model.pi.data();

            double log_Lr[16], d1_over_L[16], d2_over_L[16];
            double mx_log = -1e300;
            uint8_t stu = tipu ? tipu[p] : 255;
            uint8_t stv = tipv ? tipv[p] : 255;

            int rc_p = (use_cat && pat_rate_cls[p] >= 0) ? pat_rate_cls[p] : -1;
            for (int r = 0; r < R; ++r) {
                const double* mat0 = (cs >= 0) ? (Pm_c20.data() + ((size_t)cs * R + r) * 400)
                    : ((rc_p >= 0) ? (Pm_cat + (size_t)rc_p * S * S) : (Pm.data() + (size_t)r * S * S));
                const double* mat1 = need_deriv ? ((cs >= 0) ? (dPm_c20.data() + ((size_t)cs * R + r) * 400)
                    : ((rc_p >= 0) ? (dPm_cat + (size_t)rc_p * S * S) : (dPm.data() + (size_t)r * S * S))) : nullptr;
                const double* mat2 = need_deriv ? ((cs >= 0) ? (d2Pm_c20.data() + ((size_t)cs * R + r) * 400)
                    : ((rc_p >= 0) ? (d2Pm_cat + (size_t)rc_p * S * S) : (d2Pm.data() + (size_t)r * S * S))) : nullptr;
                const double* pu64 = lu64 ? (lu64 + ((size_t)r * P + p) * S) : nullptr;
                const double* pv64 = lv64 ? (lv64 + ((size_t)r * P + p) * S) : nullptr;
                const float*  pu32 = lu32 ? (lu32 + ((size_t)r * P + p) * S) : nullptr;
                const float*  pv32 = lv32 ? (lv32 + ((size_t)r * P + p) * S) : nullptr;

                double L0 = 0.0, L1 = 0.0, L2 = 0.0;
                double rate = (rc_p >= 0) ? cat8_rates[rc_p] : cat_rates[r];
                for (int i = 0; i < S; ++i) {
                    double ui = tipu ? ((stu < S) ? (i == stu ? 1.0 : 0.0) : 1.0) : (pu64 ? pu64[i] : (double)pu32[i]);
                    if (ui == 0.0) continue;
                    double wui = pi_p[i] * ui;
                    const double* r0 = mat0 + i * S;
                    double a0 = 0.0;
                    if (tipv) a0 = (stv < S) ? r0[stv] : 1.0;
                    else if (pv64) { for (int j = 0; j < S; ++j) a0 += r0[j] * pv64[j]; }
                    else           { for (int j = 0; j < S; ++j) a0 += r0[j] * (double)pv32[j]; }
                    L0 += wui * a0;
                    if (need_deriv) {
                        const double* r1 = mat1 + i * S;
                        const double* r2 = mat2 + i * S;
                        double a1 = 0.0, a2 = 0.0;
                        if (tipv) {
                            a1 = (stv < S) ? r1[stv] : 0.0;
                            a2 = (stv < S) ? r2[stv] : 0.0;
                        } else if (pv64) {
                            for (int j = 0; j < S; ++j) { a1 += r1[j] * pv64[j]; a2 += r2[j] * pv64[j]; }
                        } else {
                            for (int j = 0; j < S; ++j) { double v = (double)pv32[j]; a1 += r1[j] * v; a2 += r2[j] * v; }
                        }
                        L1 += wui * a1;
                        L2 += wui * a2;
                    }
                }
                double sc_tot = (scu ? scu[(size_t)r * P + p] : 0.0) + (scv ? scv[(size_t)r * P + p] : 0.0);
                double lr = std::log(std::max(L0, 1e-300)) + sc_tot + std::log(cat_weights[r]);
                log_Lr[r] = lr;
                if (lr > mx_log) mx_log = lr;
                if (need_deriv) {
                    double invL = 1.0 / std::max(L0, 1e-300);
                    d1_over_L[r] = rate * L1 * invL;
                    d2_over_L[r] = rate * rate * L2 * invL;
                }
            }
            double wsum = 0.0, g1_num = 0.0, g2_num = 0.0;
            for (int r = 0; r < R; ++r) {
                double er = std::exp(log_Lr[r] - mx_log);
                wsum += er;
                if (need_deriv) { g1_num += er * d1_over_L[r]; g2_num += er * d2_over_L[r]; }
            }
            double ll_p = mx_log + std::log(std::max(wsum, 1e-300));
            tot_ll += wp * ll_p;
            if (per_pat_ll) (*per_pat_ll)[p] = ll_p;
            if (need_deriv) {
                double g1 = g1_num / std::max(wsum, 1e-300);
                double g2 = g2_num / std::max(wsum, 1e-300) - g1 * g1;
                tot_d1 += wp * g1;
                tot_d2 += wp * g2;
            }
        }

        if (has_aux_indel) {
            double Pi[4], dPi[4], d2Pi[4];
            if (need_deriv) indel_model.transition_P_d1_d2(t * mu_indel, Pi, dPi, d2Pi);
            else            indel_model.transition_P(t * mu_indel, Pi);
            const uint8_t* itipu = (u < N) ? (indel_data.data() + (size_t)u * M_ind) : nullptr;
            const uint8_t* itipv = (v < N) ? (indel_data.data() + (size_t)v * M_ind) : nullptr;
            const double* ilu = itipu ? nullptr : ind_clv[du].data();
            const double* ilv = itipv ? nullptr : ind_clv[dv].data();
            const double* iscu = itipu ? nullptr : ind_scale[du].data();
            const double* iscv = itipv ? nullptr : ind_scale[dv].data();
            for (int p = 0; p < M_ind; ++p) {
                double wp = indel_w[p];
                double u0 = itipu ? (itipu[p] == 1 ? 0.0 : 1.0) : ilu[2*p];
                double u1 = itipu ? (itipu[p] == 0 ? 0.0 : 1.0) : ilu[2*p+1];
                double v0 = itipv ? (itipv[p] == 1 ? 0.0 : 1.0) : ilv[2*p];
                double v1 = itipv ? (itipv[p] == 0 ? 0.0 : 1.0) : ilv[2*p+1];
                double L0 = indel_model.pi[0]*u0*(Pi[0]*v0 + Pi[1]*v1) + indel_model.pi[1]*u1*(Pi[2]*v0 + Pi[3]*v1);
                tot_ll += wp * (std::log(std::max(L0, 1e-300)) + (iscu ? iscu[p] : 0.0) + (iscv ? iscv[p] : 0.0));
                if (need_deriv) {
                    double L1 = mu_indel * (indel_model.pi[0]*u0*(dPi[0]*v0 + dPi[1]*v1) + indel_model.pi[1]*u1*(dPi[2]*v0 + dPi[3]*v1));
                    double L2 = mu_indel * mu_indel * (indel_model.pi[0]*u0*(d2Pi[0]*v0 + d2Pi[1]*v1) + indel_model.pi[1]*u1*(d2Pi[2]*v0 + d2Pi[3]*v1));
                    double g1 = L1 / std::max(L0, 1e-300);
                    double g2 = L2 / std::max(L0, 1e-300) - g1 * g1;
                    tot_d1 += wp * g1;
                    tot_d2 += wp * g2;
                }
            }
        }
        if (d1_out) *d1_out = tot_d1;
        if (d2_out) *d2_out = tot_d2;
        return tot_ll;
    }

    // Compute posterior-mean site rate r_hat[c] = sum_r P(r | x_c, T) * cat_rates[r] for CAT8 assignment.
    void compute_col_post_mean_rates(const UnrootedTree& T, std::vector<double>& out_col_rate) {
        out_col_rate.assign(M, 1.0);
        if (P == 0 || T.edges.empty() || use_f32_clv || has_cat8) return;
        int e = 0;
        int u = T.edges[e].u, v = T.edges[e].v;
        double t = std::max(1e-6, T.edges[e].length);
        if (u >= N) ensure_clv(T, u, v, e);
        if (v >= N) ensure_clv(T, v, u, e);
        int du = 2 * e, dv = 2 * e + 1;
        const uint8_t* tipu = (u < N) ? (pat_data.data() + (size_t)u * P) : nullptr;
        const uint8_t* tipv = (v < N) ? (pat_data.data() + (size_t)v * P) : nullptr;
        const double* lu64 = (!tipu && !use_f32_clv) ? clv[du].data() : nullptr;
        const double* lv64 = (!tipv && !use_f32_clv) ? clv[dv].data() : nullptr;
        const double* scu = tipu ? nullptr : clv_scale[du].data();
        const double* scv = tipv ? nullptr : clv_scale[dv].data();
        std::vector<double> Pm((size_t)R * S * S);
        for (int r = 0; r < R; ++r) model.transition_P(t * cat_rates[r], Pm.data() + (size_t)r * S * S);
        std::vector<double> pat_r(P, 1.0);
        for (int p = 0; p < P; ++p) {
            uint8_t stu = tipu ? tipu[p] : 255, stv = tipv ? tipv[p] : 255;
            double lrs[16], mx = -1e300;
            for (int r = 0; r < R; ++r) {
                const double* m0 = Pm.data() + (size_t)r * S * S;
                const double* pu = lu64 ? (lu64 + ((size_t)r * P + p) * S) : nullptr;
                const double* pv = lv64 ? (lv64 + ((size_t)r * P + p) * S) : nullptr;
                double L0 = 0.0;
                for (int i = 0; i < S; ++i) {
                    double ui = tipu ? ((stu < S) ? (i == stu ? 1.0 : 0.0) : 1.0) : pu[i];
                    if (ui == 0.0) continue;
                    double a0 = 0.0;
                    if (tipv) a0 = (stv < S) ? m0[i * S + stv] : 1.0;
                    else for (int j = 0; j < S; ++j) a0 += m0[i * S + j] * pv[j];
                    L0 += model.pi[i] * ui * a0;
                }
                double lr = std::log(std::max(L0, 1e-300)) + (scu ? scu[(size_t)r * P + p] : 0.0) + (scv ? scv[(size_t)r * P + p] : 0.0) + std::log(cat_weights[r]);
                lrs[r] = lr;
                if (lr > mx) mx = lr;
            }
            double ws = 0.0, rs = 0.0;
            for (int r = 0; r < R; ++r) { double er = std::exp(lrs[r] - mx); ws += er; rs += er * cat_rates[r]; }
            pat_r[p] = rs / std::max(ws, 1e-300);
        }
        for (int c = 0; c < M; ++c) {
            int p = col_to_pat[c];
            if (p >= 0) out_col_rate[c] = pat_r[p];
        }
    }

    // Hobolth-Jensen (2005) exact spectral-integral EM for reversible GTR exchangeabilities (S == 4).
    // Uses already-cached directed CLVs; eliminates Jensen matrix-log bias from pooled pairwise counts.
    void optimize_gtr_em(UnrootedTree& T, int n_iter = 4) {
        if (S != 4 || has_c20 || has_cat8 || P == 0 || T.edges.empty()) return;
        int E = (int)T.edges.size();
        for (int it = 0; it < n_iter; ++it) {
            // Ensure all directed CLVs are valid
            for (int e = 0; e < E; ++e) {
                if (T.edges[e].u >= N) ensure_clv(T, T.edges[e].u, T.edges[e].v, e);
                if (T.edges[e].v >= N) ensure_clv(T, T.edges[e].v, T.edges[e].u, e);
            }
            double B[4][4];
            for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) B[i][j] = 0.0;

            for (int e = 0; e < E; ++e) {
                int u = T.edges[e].u, v = T.edges[e].v;
                double t = std::max(1e-6, T.edges[e].length);
                int du = 2 * e, dv = 2 * e + 1;
                const uint8_t* tipu = (u < N) ? (pat_data.data() + (size_t)u * P) : nullptr;
                const uint8_t* tipv = (v < N) ? (pat_data.data() + (size_t)v * P) : nullptr;
                const double* lu64 = (!tipu && !use_f32_clv) ? clv[du].data() : nullptr;
                const double* lv64 = (!tipv && !use_f32_clv) ? clv[dv].data() : nullptr;
                const float*  lu32 = (!tipu &&  use_f32_clv) ? clv_f32[du].data() : nullptr;
                const float*  lv32 = (!tipv &&  use_f32_clv) ? clv_f32[dv].data() : nullptr;
                const double* scu  = tipu ? nullptr : clv_scale[du].data();
                const double* scv  = tipv ? nullptr : clv_scale[dv].data();

                double Pm[16][16], Dm[16][16];
                for (int r = 0; r < R; ++r) {
                    model.transition_P(t * cat_rates[r], Pm[r]);
                    for (int k = 0; k < 16; ++k) Dm[r][k] = 0.0;
                }
                for (int p = 0; p < P; ++p) {
                    double wp = pat_w[p];
                    uint8_t stu = tipu ? tipu[p] : 255;
                    uint8_t stv = tipv ? tipv[p] : 255;
                    double Lr[16], log_Lr[16], mx = -1e300;
                    for (int r = 0; r < R; ++r) {
                        double lu[4], lv[4];
                        if (tipu) { for (int a = 0; a < 4; ++a) lu[a] = (stu < 4) ? (a == stu ? 1.0 : 0.0) : 1.0; }
                        else if (lu64) { const double* q = lu64 + ((size_t)r * P + p) * 4; for (int a = 0; a < 4; ++a) lu[a] = q[a]; }
                        else { const float* q = lu32 + ((size_t)r * P + p) * 4; for (int a = 0; a < 4; ++a) lu[a] = q[a]; }
                        if (tipv) { for (int b = 0; b < 4; ++b) lv[b] = (stv < 4) ? (b == stv ? 1.0 : 0.0) : 1.0; }
                        else if (lv64) { const double* q = lv64 + ((size_t)r * P + p) * 4; for (int b = 0; b < 4; ++b) lv[b] = q[b]; }
                        else { const float* q = lv32 + ((size_t)r * P + p) * 4; for (int b = 0; b < 4; ++b) lv[b] = q[b]; }
                        double L0 = 0.0;
                        for (int a = 0; a < 4; ++a) {
                            double wua = model.pi[a] * lu[a];
                            if (wua == 0.0) continue;
                            for (int b = 0; b < 4; ++b) L0 += wua * Pm[r][a * 4 + b] * lv[b];
                        }
                        Lr[r] = std::max(L0, 1e-300);
                        double sc_tot = (scu ? scu[(size_t)r * P + p] : 0.0) + (scv ? scv[(size_t)r * P + p] : 0.0);
                        log_Lr[r] = std::log(Lr[r]) + sc_tot + std::log(cat_weights[r]);
                        if (log_Lr[r] > mx) mx = log_Lr[r];
                    }
                    double wsum = 0.0;
                    for (int r = 0; r < R; ++r) wsum += std::exp(log_Lr[r] - mx);
                    double inv_ws = wp / std::max(wsum, 1e-300);
                    for (int r = 0; r < R; ++r) {
                        double gam = std::exp(log_Lr[r] - mx) * inv_ws;
                        double coef = gam / Lr[r];
                        double lu[4], lv[4];
                        if (tipu) { for (int a = 0; a < 4; ++a) lu[a] = (stu < 4) ? (a == stu ? 1.0 : 0.0) : 1.0; }
                        else if (lu64) { const double* q = lu64 + ((size_t)r * P + p) * 4; for (int a = 0; a < 4; ++a) lu[a] = q[a]; }
                        else { const float* q = lu32 + ((size_t)r * P + p) * 4; for (int a = 0; a < 4; ++a) lu[a] = q[a]; }
                        if (tipv) { for (int b = 0; b < 4; ++b) lv[b] = (stv < 4) ? (b == stv ? 1.0 : 0.0) : 1.0; }
                        else if (lv64) { const double* q = lv64 + ((size_t)r * P + p) * 4; for (int b = 0; b < 4; ++b) lv[b] = q[b]; }
                        else { const float* q = lv32 + ((size_t)r * P + p) * 4; for (int b = 0; b < 4; ++b) lv[b] = q[b]; }
                        for (int a = 0; a < 4; ++a) {
                            double ca = coef * model.pi[a] * lu[a];
                            for (int b = 0; b < 4; ++b) Dm[r][a * 4 + b] += ca * lv[b];
                        }
                    }
                }
                for (int r = 0; r < R; ++r) {
                    double tau = t * cat_rates[r];
                    // T1 = Uinv * D^T
                    double T1[4][4] = {{0}}, T2[4][4] = {{0}}, H[4][4], T3[4][4] = {{0}};
                    for (int l = 0; l < 4; ++l)
                        for (int a = 0; a < 4; ++a) {
                            double s = 0.0;
                            for (int b = 0; b < 4; ++b) s += model.Uinv[l * 4 + b] * Dm[r][a * 4 + b];
                            T1[l][a] = s;
                        }
                    for (int l = 0; l < 4; ++l)
                        for (int k = 0; k < 4; ++k) {
                            double s = 0.0;
                            for (int a = 0; a < 4; ++a) s += T1[l][a] * model.U[a * 4 + k];
                            T2[l][k] = s;
                        }
                    for (int l = 0; l < 4; ++l) {
                        for (int k = 0; k < 4; ++k) {
                            double lk = model.evals[k], ll = model.evals[l];
                            double Jkl = (std::fabs(lk - ll) < 1e-8)
                                ? (tau * std::exp(0.5 * (lk + ll) * tau))
                                : ((std::exp(lk * tau) - std::exp(ll * tau)) / (lk - ll));
                            H[l][k] = Jkl * T2[l][k];
                        }
                    }
                    for (int i = 0; i < 4; ++i)
                        for (int k = 0; k < 4; ++k) {
                            double s = 0.0;
                            for (int l = 0; l < 4; ++l) s += model.U[i * 4 + l] * H[l][k];
                            T3[i][k] = s;
                        }
                    for (int i = 0; i < 4; ++i)
                        for (int j = 0; j < 4; ++j) {
                            double s = 0.0;
                            for (int k = 0; k < 4; ++k) s += T3[i][k] * model.Uinv[k * 4 + j];
                            B[i][j] += s;
                        }
                }
            }
            // Recover current Q = U diag(evals) Uinv
            double Q[4][4] = {{0}};
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j)
                    for (int k = 0; k < 4; ++k)
                        Q[i][j] += model.U[i * 4 + k] * model.evals[k] * model.Uinv[k * 4 + j];
            double R_new[16] = {0};
            double max_rel = 0.0;
            for (int i = 0; i < 4; ++i) {
                for (int j = i + 1; j < 4; ++j) {
                    double Nij = std::max(0.0, Q[i][j] * B[j][i]);
                    double Nji = std::max(0.0, Q[j][i] * B[i][j]);
                    double Wi = std::max(1e-12, B[i][i]);
                    double Wj = std::max(1e-12, B[j][j]);
                    double prior = 1e-2 * model.pi[i] * model.pi[j];
                    double rij = (Nij + Nji + prior) / std::max(1e-12, model.pi[j] * Wi + model.pi[i] * Wj);
                    R_new[i * 4 + j] = R_new[j * 4 + i] = std::clamp(rij, 1e-3, 100.0);
                    double old_rij = Q[i][j] / std::max(model.pi[j], 1e-12);
                    max_rel = std::max(max_rel, std::fabs(R_new[i * 4 + j] - old_rij) / std::max(0.1, old_rij));
                }
            }
            double q_rate = 1.0;
            build_reversible_from_R_pi(4, R_new, model.pi.data(), model, &q_rate);
            if (q_rate > 1e-12 && std::fabs(q_rate - 1.0) > 1e-12) {
                for (int e = 0; e < E; ++e) T.edges[e].length = std::clamp(T.edges[e].length * q_rate, 1e-5, 6.0);
            }
            invalidate_all();
            if (max_rel < 1e-3) break;
        }
    }

    // Read-only local 1D branch-length optimization (does NOT mutate T.edges[e].length or invalidate outward CLVs)
    double eval_edge_opt_bl(const UnrootedTree& T, int e, double t_init, int max_iter, double& t_out) {
        double t = std::clamp(t_init, 1e-5, 5.0);
        double best_ll = -1e30, best_t = t;
        for (int it = 0; it < max_iter; ++it) {
            double d1 = 0.0, d2 = 0.0;
            double ll = edge_loglik(T, e, t, &d1, &d2);
            if (ll > best_ll) { best_ll = ll; best_t = t; }
            if (std::fabs(d1) < 1e-4) break;
            double step;
            if (d2 < -1e-6) step = -d1 / d2;
            else step = (d1 > 0.0) ? std::min(0.25 * t + 0.02, 0.5) : -std::min(0.4 * t, 0.2);
            step = std::clamp(step, -0.75 * t, std::max(0.5 * t, 0.25));
            double t_new = std::clamp(t + step, 1e-5, 6.0);
            if (std::fabs(t_new - t) < std::min(1e-5, 0.05 * t)) break;
            t = t_new;
        }
        double ll_end = edge_loglik(T, e, t);
        if (ll_end > best_ll) { best_ll = ll_end; best_t = t; }
        t_out = best_t;
        return best_ll;
    }

    // Optimize single branch length t via safeguarded analytical Newton-Raphson (5 steps)
    double optimize_branch(UnrootedTree& T, int e, int max_iter = 5) {
        double t = std::clamp(T.edges[e].length, 1e-5, 5.0);
        double best_ll = -1e30, best_t = t;
        for (int it = 0; it < max_iter; ++it) {
            double d1 = 0.0, d2 = 0.0;
            double ll = edge_loglik(T, e, t, &d1, &d2);
            if (ll > best_ll) { best_ll = ll; best_t = t; }
            if (std::fabs(d1) < 1e-4) break;
            double step;
            if (d2 < -1e-6) {
                step = -d1 / d2;
            } else {
                step = (d1 > 0.0) ? std::min(0.25 * t + 0.02, 0.5) : -std::min(0.4 * t, 0.2);
            }
            step = std::clamp(step, -0.75 * t, std::max(0.5 * t, 0.25));
            double t_new = std::clamp(t + step, 1e-5, 6.0);
            if (std::fabs(t_new - t) < std::min(1e-5, 0.05 * t)) break;
            t = t_new;
        }
        // Final verify
        double ll_end = edge_loglik(T, e, t);
        if (ll_end > best_ll) { best_ll = ll_end; best_t = t; }
        if (std::fabs(best_t - T.edges[e].length) > 1e-6) {
            T.edges[e].length = best_t;
            invalidate_from(T, T.edges[e].u, T.edges[e].v);
            invalidate_from(T, T.edges[e].v, T.edges[e].u);
        }
        return best_ll;
    }

    // Perform exact NNI swap on internal edge e = (u, v): swap child B of u with child C of v!
    void apply_nni_swap_topo(UnrootedTree& T, int e, int u, int v, int b_slot_u, int c_slot_v) {
        int b_node = T.adj_node[(size_t)u * 3 + b_slot_u];
        int b_edge = T.adj_edge[(size_t)u * 3 + b_slot_u];
        int c_node = T.adj_node[(size_t)v * 3 + c_slot_v];
        int c_edge = T.adj_edge[(size_t)v * 3 + c_slot_v];
        if (T.edges[b_edge].u == u) T.edges[b_edge].u = v; else T.edges[b_edge].v = v;
        if (T.edges[c_edge].u == v) T.edges[c_edge].u = u; else T.edges[c_edge].v = u;
        int bs_at_b = T.find_slot(b_node, u);
        int cs_at_c = T.find_slot(c_node, v);
        T.adj_node[(size_t)u * 3 + b_slot_u] = c_node;
        T.adj_edge[(size_t)u * 3 + b_slot_u] = c_edge;
        T.adj_node[(size_t)v * 3 + c_slot_v] = b_node;
        T.adj_edge[(size_t)v * 3 + c_slot_v] = b_edge;
        if (bs_at_b >= 0) T.adj_node[(size_t)b_node * 3 + bs_at_b] = v;
        if (cs_at_c >= 0) T.adj_node[(size_t)c_node * 3 + cs_at_c] = u;
        int du = 2 * e, dv = 2 * e + 1;
        clv_valid[du] = clv_valid[dv] = 0;
        if (has_aux_indel) ind_valid[du] = ind_valid[dv] = 0;
    }

    void apply_nni_swap(UnrootedTree& T, int e, int u, int v, int b_slot_u, int c_slot_v) {
        int b_node = T.adj_node[(size_t)u * 3 + b_slot_u];
        int b_edge = T.adj_edge[(size_t)u * 3 + b_slot_u];
        int c_node = T.adj_node[(size_t)v * 3 + c_slot_v];
        int c_edge = T.adj_edge[(size_t)v * 3 + c_slot_v];

        // Detach b_edge from u, attach to v; detach c_edge from v, attach to u
        if (T.edges[b_edge].u == u) T.edges[b_edge].u = v; else T.edges[b_edge].v = v;
        if (T.edges[c_edge].u == v) T.edges[c_edge].u = u; else T.edges[c_edge].v = u;

        int bs_at_b = T.find_slot(b_node, u);
        int cs_at_c = T.find_slot(c_node, v);
        T.adj_node[(size_t)u * 3 + b_slot_u] = c_node;
        T.adj_edge[(size_t)u * 3 + b_slot_u] = c_edge;
        T.adj_node[(size_t)v * 3 + c_slot_v] = b_node;
        T.adj_edge[(size_t)v * 3 + c_slot_v] = b_edge;
        if (bs_at_b >= 0) T.adj_node[(size_t)b_node * 3 + bs_at_b] = v;
        if (cs_at_c >= 0) T.adj_node[(size_t)c_node * 3 + cs_at_c] = u;

        // Flip direction bit if needed? Wait: dir_edge_idx checks edges[edge].u == src!
        // Since b_edge changed endpoint u->v while keeping b_node, clv[b_node -> v] IS ALREADY VALID
        // in the same slot (2*b_edge or 2*b_edge+1)! Only clv[u->v], clv[v->u] and everything downstream of u & v changed!
        int du = 2 * e, dv = 2 * e + 1;
        clv_valid[du] = clv_valid[dv] = 0;
        if (has_aux_indel) ind_valid[du] = ind_valid[dv] = 0;
        invalidate_from(T, u, v);
        invalidate_from(T, v, u);
    }

    // One full pass of NNI optimization + local branch polish (canonical deterministic edge order!)
    // Returns number of accepted NNI swaps.
    int nni_sweep(UnrootedTree& T, double& cur_ll, bool optimize_all_bl = true) {
        int n_swaps = 0;
        int E = (int)T.edges.size();
        for (int e = 0; e < E; ++e) {
            int u = T.edges[e].u, v = T.edges[e].v;
            if (u < N || v < N) {
                if (optimize_all_bl) cur_ll = optimize_branch(T, e, 3);
                continue;
            }
            // Internal edge (u, v): optimize current length first
            double ll0 = optimize_branch(T, e, 3);
            cur_ll = ll0;
            double t0 = T.edges[e].length;

            // Identify the 2 non-v slots at u (a_slot, b_slot) and 2 non-u slots at v (c_slot, d_slot)
            int u_slots[2], v_slots[2], uc = 0, vc = 0;
            for (int k = 0; k < 3; ++k) if (T.adj_node[(size_t)u * 3 + k] != v) u_slots[uc++] = k;
            for (int k = 0; k < 3; ++k) if (T.adj_node[(size_t)v * 3 + k] != u) v_slots[vc++] = k;

            double best_ll = ll0;
            int best_swap = 0; // 0=keep, 1=swap(b,c), 2=swap(b,d)
            double best_t = t0;

            // Save only the 2 directed CLVs of edge e so rejected swaps never invalidate the rest of the tree.
            int du = 2 * e, dv = 2 * e + 1;
            uint8_t vu0 = clv_valid[du], vv0 = clv_valid[dv];
            std::vector<double> su64, sv64, scu0, scv0, iu0, iv0, iscu0, iscv0;
            std::vector<float> su32, sv32;
            uint8_t ivu0 = 0, ivv0 = 0;
            if (vu0) {
                if (use_f32_clv) su32 = clv_f32[du]; else su64 = clv[du];
                scu0 = clv_scale[du];
            }
            if (vv0) {
                if (use_f32_clv) sv32 = clv_f32[dv]; else sv64 = clv[dv];
                scv0 = clv_scale[dv];
            }
            if (has_aux_indel) {
                ivu0 = ind_valid[du]; ivv0 = ind_valid[dv];
                if (ivu0) { iu0 = ind_clv[du]; iscu0 = ind_scale[du]; }
                if (ivv0) { iv0 = ind_clv[dv]; iscv0 = ind_scale[dv]; }
            }

            // Test Swap 1: u_slots[1] <-> v_slots[0] (local only, zero outward invalidation)
            double t1 = t0, t2 = t0;
            apply_nni_swap_topo(T, e, u, v, u_slots[1], v_slots[0]);
            double ll1 = eval_edge_opt_bl(T, e, t0, 3, t1);
            apply_nni_swap_topo(T, e, u, v, u_slots[1], v_slots[0]);

            // Test Swap 2: u_slots[1] <-> v_slots[1] (local only, zero outward invalidation)
            apply_nni_swap_topo(T, e, u, v, u_slots[1], v_slots[1]);
            double ll2 = eval_edge_opt_bl(T, e, t0, 3, t2);
            apply_nni_swap_topo(T, e, u, v, u_slots[1], v_slots[1]);

            if (ll1 > best_ll + 1e-4) { best_ll = ll1; best_swap = 1; best_t = t1; }
            if (ll2 > best_ll + 1e-4) { best_ll = ll2; best_swap = 2; best_t = t2; }

            if (best_swap == 1) {
                apply_nni_swap(T, e, u, v, u_slots[1], v_slots[0]);
                T.edges[e].length = best_t;
                cur_ll = best_ll;
                n_swaps++;
            } else if (best_swap == 2) {
                apply_nni_swap(T, e, u, v, u_slots[1], v_slots[1]);
                T.edges[e].length = best_t;
                cur_ll = best_ll;
                n_swaps++;
            } else {
                // Restore original 2 directed CLVs cleanly
                if (vu0) { if (use_f32_clv) clv_f32[du] = std::move(su32); else clv[du] = std::move(su64); clv_scale[du] = std::move(scu0); }
                if (vv0) { if (use_f32_clv) clv_f32[dv] = std::move(sv32); else clv[dv] = std::move(sv64); clv_scale[dv] = std::move(scv0); }
                clv_valid[du] = vu0; clv_valid[dv] = vv0;
                if (has_aux_indel) {
                    if (ivu0) { ind_clv[du] = std::move(iu0); ind_scale[du] = std::move(iscu0); }
                    if (ivv0) { ind_clv[dv] = std::move(iv0); ind_scale[dv] = std::move(iscv0); }
                    ind_valid[du] = ivu0; ind_valid[dv] = ivv0;
                }
            }
        }
        return n_swaps;
    }

    // Fast Exact Local-Invalidation Bounded SPR (IQ-TREE/RAxML incremental CLV reuse!)
    // Preserves ALL untouched subtree CLVs outside the short prune->regraft path (50x-100x faster than invalidate_all!).
    int spr_sweep(UnrootedTree& T, double& cur_ll, int max_radius = 4) {
        if (N < 5) return 0;
        int n_moves = 0;
        int E = (int)T.edges.size();

        // Ensure all base CLVs are populated once before the sweep!
        for (int e = 0; e < E; ++e) {
            ensure_clv(T, T.edges[e].u, T.edges[e].v, e);
            ensure_clv(T, T.edges[e].v, T.edges[e].u, e);
        }

        // Prioritize short / uncertain branches (most likely to benefit from SPR) for blazing speed!
        std::vector<int> edge_ord(E);
        std::iota(edge_ord.begin(), edge_ord.end(), 0);
        std::stable_sort(edge_ord.begin(), edge_ord.end(), [&](int a, int b){ return T.edges[a].length < T.edges[b].length; });
        int n_try = E;
        for (int oi = 0; oi < n_try; ++oi) {
            int pe = edge_ord[oi];
            for (int dir = 0; dir < 2; ++dir) {
                int sub   = (dir == 0) ? T.edges[pe].u : T.edges[pe].v;
                int pnode = (dir == 0) ? T.edges[pe].v : T.edges[pe].u;
                if (pnode < N) continue;

                int sib_n[2], sib_e[2], sc = 0;
                for (int k = 0; k < 3; ++k) {
                    int nn = T.adj_node[(size_t)pnode * 3 + k];
                    int ee = T.adj_edge[(size_t)pnode * 3 + k];
                    if (ee == pe) continue;
                    sib_n[sc] = nn; sib_e[sc] = ee; sc++;
                }
                if (sc != 2) continue;

                // Ensure base CLVs around pe are valid
                ensure_clv(T, sub, pnode, pe);
                ensure_clv(T, pnode, sub, pe);

                // BFS outward from sib_n[0] and sib_n[1] up to max_radius hops; record path of edges from pnode!
                struct Cand { int re; int dist; };
                std::vector<Cand> cands;
                std::vector<std::tuple<int,int,int>> q;
                q.push_back({sib_n[0], pnode, 1});
                q.push_back({sib_n[1], pnode, 1});
                size_t head = 0;
                while (head < q.size()) {
                    auto [u, par, dep] = q[head++];
                    if (u < N || dep > max_radius) continue;
                    for (int k = 0; k < 3; ++k) {
                        int nxt = T.adj_node[(size_t)u * 3 + k];
                        int ne  = T.adj_edge[(size_t)u * 3 + k];
                        if (nxt == par) continue;
                        if (dep >= 2) cands.push_back({ne, dep}); // dep==1 is already NNI!
                        if (dep < max_radius) q.push_back({nxt, u, dep + 1});
                    }
                }
                if (cands.empty()) continue;

                double best_ll = cur_ll;
                int best_re = -1;
                double orig_a_len = T.edges[sib_e[0]].length;
                double orig_b_len = T.edges[sib_e[1]].length;
                int a = sib_n[0], b = sib_n[1];
                int ea = sib_e[0], eb = sib_e[1];

                // Save ONLY the valid bits and affected CLVs we might overwrite?
                // Even cleaner & exact: save T_orig + valid bitmap, and only recompute CLVs pointing away from {a, b, rx, ry, pnode}
                // Wait: because clv[sub->pnode] and every subtree NOT on the path (a--b ... rx--ry) stays 100% VALID!
                // Simply mark ONLY edges touching {a, b, pnode, rx, ry} and propagate away from them?
                // Even simpler: compute exact path from (a or b) to (rx or ry) — only those <= max_radius edges change!
                // For exactness with zero stale-CLV risk, save a lightweight copy of clv_valid and ONLY invalidate edges on the path!
                // Wait: in ensure_clv(T, pnode, sub, pe), it ONLY needs clv[rx->pnode] and clv[ry->pnode], which ONLY walk back
                // toward the bridge (a--b)! All other subtrees off the path stay 100% cached!
                // To avoid overwriting cached CLVs of T_orig during candidate testing, only copy the <= 8 path CLVs OR
                // invalidate only the path edges after restoring T_orig!
                UnrootedTree T_orig = T;
                std::vector<int> touched_de;
                std::vector<std::vector<double>> saved_clv;
                std::vector<std::vector<double>> saved_sc;
                std::vector<std::vector<double>> saved_iclv;
                std::vector<std::vector<double>> saved_isc;

                auto invalidate_and_save = [&](int de) {
                    if (clv_valid[de]) {
                        touched_de.push_back(de);
                        saved_clv.push_back(clv[de]);
                        saved_sc.push_back(clv_scale[de]);
                        if (has_aux_indel) {
                            saved_iclv.push_back(ind_clv[de]);
                            saved_isc.push_back(ind_scale[de]);
                        }
                        clv_valid[de] = 0;
                        if (has_aux_indel) ind_valid[de] = 0;
                    }
                };
                auto restore_saved = [&]() {
                    for (size_t i = 0; i < touched_de.size(); ++i) {
                        int de = touched_de[i];
                        clv[de] = std::move(saved_clv[i]);
                        clv_scale[de] = std::move(saved_sc[i]);
                        clv_valid[de] = 1;
                        if (has_aux_indel) {
                            ind_clv[de] = std::move(saved_iclv[i]);
                            ind_scale[de] = std::move(saved_isc[i]);
                            ind_valid[de] = 1;
                        }
                    }
                    touched_de.clear(); saved_clv.clear(); saved_sc.clear();
                    saved_iclv.clear(); saved_isc.clear();
                };

                // Helper: find node path from src to dst in T (excluding pnode)
                auto find_path_edges = [&](const UnrootedTree& Tc, int src, int dst) -> std::vector<int> {
                    std::vector<int> par_n(2 * N - 2, -1), par_e(2 * N - 2, -1);
                    std::vector<int> bfs = {src};
                    par_n[src] = src;
                    size_t h = 0;
                    while (h < bfs.size()) {
                        int u = bfs[h++];
                        if (u == dst) break;
                        int d = Tc.deg(u);
                        for (int k = 0; k < d; ++k) {
                            int nxt = Tc.adj_node[(size_t)u * 3 + k];
                            int ne  = Tc.adj_edge[(size_t)u * 3 + k];
                            if (par_n[nxt] == -1) { par_n[nxt] = u; par_e[nxt] = ne; bfs.push_back(nxt); }
                        }
                    }
                    std::vector<int> pe_list;
                    int cur = dst;
                    while (cur != src && cur >= 0 && par_e[cur] >= 0) {
                        pe_list.push_back(par_e[cur]);
                        cur = par_n[cur];
                    }
                    return pe_list;
                };

                auto do_regraft = [&](UnrootedTree& Tc, int re) {
                    int rx = Tc.edges[re].u, ry = Tc.edges[re].v;
                    double rlen = Tc.edges[re].length;
                    Tc.edges[ea].u = a; Tc.edges[ea].v = b;
                    Tc.edges[ea].length = std::min(5.0, orig_a_len + orig_b_len);
                    Tc.edges[re].u = rx; Tc.edges[re].v = pnode;
                    Tc.edges[re].length = std::max(1e-5, rlen * 0.5);
                    Tc.edges[eb].u = pnode; Tc.edges[eb].v = ry;
                    Tc.edges[eb].length = std::max(1e-5, rlen * 0.5);
                    Tc.rebuild_adj();
                };

                for (const auto& c : cands) {
                    int re = c.re;
                    if (re == pe || re == ea || re == eb) continue;

                    T = T_orig;
                    do_regraft(T, re);

                    // Only the edges on the path between bridge ea=(a,b) and regraft node pnode need recomputation!
                    // Specifically: both directions of ea, eb, re, plus pnode->sub, plus the edges along path(a, pnode) and path(b, pnode)!
                    std::vector<int> dirty_edges = {ea, eb, re};
                    auto p1 = find_path_edges(T, a, pnode);
                    auto p2 = find_path_edges(T, b, pnode);
                    dirty_edges.insert(dirty_edges.end(), p1.begin(), p1.end());
                    dirty_edges.insert(dirty_edges.end(), p2.begin(), p2.end());
                    std::sort(dirty_edges.begin(), dirty_edges.end());
                    dirty_edges.erase(std::unique(dirty_edges.begin(), dirty_edges.end()), dirty_edges.end());

                    for (int de_e : dirty_edges) {
                        invalidate_and_save(2 * de_e);
                        invalidate_and_save(2 * de_e + 1);
                    }
                    // Also invalidate pnode -> sub (NOT sub -> pnode, which is unchanged!)
                    invalidate_and_save(T.dir_edge_idx(pnode, sub, pe));

                    // Pure read-only 1D safeguarded Newton screen on pe (NEVER calls invalidate_from on unsaved CLVs!)
                    double t_cand = std::clamp(T.edges[pe].length, 1e-5, 5.0);
                    double ll = edge_loglik(T, pe, t_cand);
                    if (ll > best_ll - 15.0) {
                        for (int it = 0; it < 3; ++it) {
                            double d1 = 0.0, d2 = 0.0;
                            double lcur = edge_loglik(T, pe, t_cand, &d1, &d2);
                            if (lcur > ll) ll = lcur;
                            if (std::fabs(d1) < 1e-4) break;
                            double step = (d2 < -1e-6) ? (-d1 / d2) : ((d1 > 0.0) ? std::min(0.25 * t_cand + 0.02, 0.5) : -std::min(0.4 * t_cand, 0.2));
                            step = std::clamp(step, -0.75 * t_cand, std::max(0.5 * t_cand, 0.25));
                            double tn = std::clamp(t_cand + step, 1e-5, 6.0);
                            if (std::fabs(tn - t_cand) < std::min(1e-5, 0.05 * t_cand)) break;
                            t_cand = tn;
                        }
                        double lend = edge_loglik(T, pe, t_cand);
                        if (lend > ll) ll = lend;
                    }
                    if (ll > best_ll + 1e-3) {
                        best_ll = ll;
                        best_re = re;
                    }
                    // Restore exact saved CLVs for dirty_edges (zero untouched CLVs were ever corrupted!)
                    restore_saved();
                }

                if (best_re >= 0) {
                    // Exact fresh verification before accepting: mathematically guarantees strict monotonic LL ascent!
                    T = T_orig;
                    do_regraft(T, best_re);
                    invalidate_all();
                    optimize_branch(T, pe, 4);
                    optimize_branch(T, best_re, 3);
                    optimize_branch(T, eb, 3);
                    optimize_branch(T, ea, 3);
                    invalidate_all();
                    double verified_ll = edge_loglik(T, pe, T.edges[pe].length);
                    if (verified_ll > cur_ll + 1e-4) {
                        cur_ll = verified_ll;
                        for (int e = 0; e < E; ++e) {
                            ensure_clv(T, T.edges[e].u, T.edges[e].v, e);
                            ensure_clv(T, T.edges[e].v, T.edges[e].u, e);
                        }
                        n_moves++;
                        break;
                    } else {
                        // Reject candidate cleanly if exact fresh LL did not strictly improve
                        T = T_orig;
                        invalidate_all();
                        for (int e = 0; e < E; ++e) {
                            ensure_clv(T, T.edges[e].u, T.edges[e].v, e);
                            ensure_clv(T, T.edges[e].v, T.edges[e].u, e);
                        }
                    }
                } else {
                    T = T_orig;
                }
            }
        }
        return n_moves;
    }

    // Compute Newey-West / Bartlett HAC-Godambe scale factor c_HAC in (0, 1] using Andrews (1991) AR(1) plug-in bandwidth B,
    // plus HAC-calibrated local aBayes branch support for every internal edge!
    double compute_hac_and_supports(UnrootedTree& T) {
        if (T.edges.empty() || P == 0) return 1.0;
        // 1. Compute per-column site log-likelihoods & spatial lag-1 autocorrelation rho1 along alignment columns
        std::vector<double> pat_ll;
        edge_loglik(T, 0, T.edges[0].length, nullptr, nullptr, &pat_ll);
        std::vector<double> site_ll;
        site_ll.reserve(M);
        for (int c = 0; c < M; ++c) {
            int p = col_to_pat[c];
            if (p >= 0 && col_gamma[c] >= 0.1) site_ll.push_back(pat_ll[p]);
        }
        double c_hac = 1.0;
        int L_eff = (int)site_ll.size();
        if (L_eff >= 16) {
            double mean = std::accumulate(site_ll.begin(), site_ll.end(), 0.0) / L_eff;
            double var = 0.0, cov1 = 0.0;
            for (int i = 0; i < L_eff; ++i) {
                double d = site_ll[i] - mean;
                var += d * d;
                if (i + 1 < L_eff) cov1 += d * (site_ll[i + 1] - mean);
            }
            double rho1 = (var > 1e-12) ? std::clamp(cov1 / var, 0.0, 0.92) : 0.0;
            // Andrews (1991) optimal Bartlett kernel plug-in bandwidth B = floor(1.1447 * (a1 * L)^{1/3})
            double a1 = (4.0 * rho1 * rho1) / std::max(1e-4, (1.0 - rho1 * rho1) * (1.0 - rho1 * rho1));
            int B = (int)std::floor(1.1447 * std::cbrt(a1 * L_eff));
            B = std::clamp(B, 0, std::min(64, L_eff / 4));
            if (B > 0 && var > 1e-12) {
                double long_run = var;
                for (int lag = 1; lag <= B; ++lag) {
                    double w_b = 1.0 - (double)lag / (B + 1);
                    double cl = 0.0;
                    for (int i = 0; i + lag < L_eff; ++i) cl += (site_ll[i] - mean) * (site_ll[i + lag] - mean);
                    long_run += 2.0 * w_b * cl;
                }
                c_hac = std::clamp(var / std::max(var, long_run), 0.05, 1.0);
            }
        }

        // 2. Compute HAC-calibrated local aBayes support for every internal edge (exact 3-NNI Bayes posterior!)
        int E = (int)T.edges.size();
        for (int e = 0; e < E; ++e) {
            int u = T.edges[e].u, v = T.edges[e].v;
            if (u < N || v < N) { T.edges[e].support = 1.0; continue; }
            double t0 = T.edges[e].length;
            double ll0 = edge_loglik(T, e, t0);
            int u_slots[2], v_slots[2], uc = 0, vc = 0;
            for (int k = 0; k < 3; ++k) if (T.adj_node[(size_t)u * 3 + k] != v) u_slots[uc++] = k;
            for (int k = 0; k < 3; ++k) if (T.adj_node[(size_t)v * 3 + k] != u) v_slots[vc++] = k;

            int du = 2 * e, dv = 2 * e + 1;
            uint8_t vu0 = clv_valid[du], vv0 = clv_valid[dv];
            std::vector<double> su64, sv64, scu0, scv0, iu0, iv0, iscu0, iscv0;
            std::vector<float> su32, sv32;
            uint8_t ivu0 = 0, ivv0 = 0;
            if (vu0) { if (use_f32_clv) su32 = clv_f32[du]; else su64 = clv[du]; scu0 = clv_scale[du]; }
            if (vv0) { if (use_f32_clv) sv32 = clv_f32[dv]; else sv64 = clv[dv]; scv0 = clv_scale[dv]; }
            if (has_aux_indel) {
                ivu0 = ind_valid[du]; ivv0 = ind_valid[dv];
                if (ivu0) { iu0 = ind_clv[du]; iscu0 = ind_scale[du]; }
                if (ivv0) { iv0 = ind_clv[dv]; iscv0 = ind_scale[dv]; }
            }

            int sup_it = (N > 2000) ? 1 : 2;
            double t_tmp = t0;
            apply_nni_swap_topo(T, e, u, v, u_slots[1], v_slots[0]);
            double ll1 = eval_edge_opt_bl(T, e, t0, sup_it, t_tmp);
            apply_nni_swap_topo(T, e, u, v, u_slots[1], v_slots[0]);

            apply_nni_swap_topo(T, e, u, v, u_slots[1], v_slots[1]);
            double ll2 = eval_edge_opt_bl(T, e, t0, sup_it, t_tmp);
            apply_nni_swap_topo(T, e, u, v, u_slots[1], v_slots[1]);

            if (vu0) { if (use_f32_clv) clv_f32[du] = std::move(su32); else clv[du] = std::move(su64); clv_scale[du] = std::move(scu0); }
            if (vv0) { if (use_f32_clv) clv_f32[dv] = std::move(sv32); else clv[dv] = std::move(sv64); clv_scale[dv] = std::move(scv0); }
            clv_valid[du] = vu0; clv_valid[dv] = vv0;
            if (has_aux_indel) {
                if (ivu0) { ind_clv[du] = std::move(iu0); ind_scale[du] = std::move(iscu0); }
                if (ivv0) { ind_clv[dv] = std::move(iv0); ind_scale[dv] = std::move(iscv0); }
                ind_valid[du] = ivu0; ind_valid[dv] = ivv0;
            }

            // HAC-calibrated Bayesian posterior over the 3 local topologies (Anisimova et al. 2011 aBayes!)
            double d1 = c_hac * (ll1 - ll0);
            double d2 = c_hac * (ll2 - ll0);
            double mx = std::max({0.0, d1, d2});
            double p0 = std::exp(0.0 - mx);
            double p1 = std::exp(d1 - mx);
            double p2 = std::exp(d2 - mx);
            T.edges[e].support = p0 / (p0 + p1 + p2);
        }
        return c_hac;
    }
};

} // namespace cladon
