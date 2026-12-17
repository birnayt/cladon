"""Unified CLADON structure-aware MSA & phylogenetic tree engine (C++20/OpenMP + optional CUDA)."""
from __future__ import annotations
import ctypes
import hashlib
import math
import os
import platform
import time
import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from .io import (
    AA_ALPHABET, DNA_ALPHABET, CanonicalDataset,
    canonicalize_sequences, detect_alphabet, diresidue_euler_shuffle, encode_flat_uint8,
    parse_fasta, write_fasta,
)
from .evo import (
    DATA_DIR, build_reversible_dna_gtr, compute_ml_distance_matrix, load_ctmc_tables,
)

# Analytical uniform structural gap multiplier (mean = 1.0, zero benchmark calibration!)
UNIFORM_COIL_MULT = np.ones(20, dtype=np.float32)

_LIB = None

def _load_native():
    global _LIB
    if _LIB is not None:
        return _LIB
    ext = ".dylib" if platform.system() == "Darwin" else ".so"
    so_path = os.path.join(os.path.dirname(__file__), "_native", f"libcladon_native{ext}")
    if not os.path.exists(so_path):
        raise RuntimeError(f"CLADON native library not found at {so_path}. Run `cladon build-native`.")
    lib = ctypes.CDLL(so_path)
    c_f32_p = ctypes.POINTER(ctypes.c_float)
    c_f64_p = ctypes.POINTER(ctypes.c_double)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_u8_p  = ctypes.POINTER(ctypes.c_uint8)

    lib.cladon_load_encoder.argtypes = [ctypes.c_char_p]
    lib.cladon_load_encoder.restype = ctypes.c_int

    lib.cladon_encode_batch.argtypes = [ctypes.c_int, c_i32_p, c_u8_p, c_f32_p, c_f32_p, c_f32_p]
    lib.cladon_encode_batch.restype = ctypes.c_int

    lib.cladon_score_decoy_pairs.argtypes = [
        ctypes.c_int, c_i32_p, c_i32_p, c_i32_p, c_u8_p,
        c_f32_p, c_f32_p, c_f32_p, ctypes.c_int,
        c_f64_p, c_f64_p, c_f64_p, c_f64_p,
        c_f64_p, c_f64_p, c_f64_p, c_f64_p,
        ctypes.c_int, c_f32_p,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        c_f32_p,
    ]
    lib.cladon_score_decoy_pairs.restype = ctypes.c_int

    lib.cladon_run_msa.argtypes = [
        ctypes.c_int, c_i32_p, c_u8_p,
        c_f32_p, c_f32_p, c_f32_p,
        c_f32_p, ctypes.c_int,
        ctypes.c_int, c_i32_p, c_i32_p,
        ctypes.c_int,
        c_f64_p, c_f64_p, c_f64_p, c_f64_p,
        c_f64_p, c_f64_p, c_f64_p, c_f64_p,
        ctypes.c_int, c_f32_p,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.cladon_run_msa.restype = ctypes.c_int

    lib.cladon_msa_get_dims.argtypes = [c_i32_p, c_i32_p, c_f32_p]
    lib.cladon_msa_get_dims.restype = ctypes.c_int

    lib.cladon_msa_copy_result.argtypes = [c_i32_p, c_f32_p]
    lib.cladon_msa_copy_result.restype = ctypes.c_int

    lib.cladon_infer_tree.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_u8_p, c_f64_p, c_i32_p, c_f64_p,
        c_f64_p, c_f64_p, c_f64_p, c_f64_p,
        c_f64_p, c_f64_p, c_f64_p, c_f64_p,
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double,
    ]
    lib.cladon_infer_tree.restype = ctypes.c_int

    lib.cladon_phylo_get_newick.argtypes = [c_f64_p, c_i32_p]
    lib.cladon_phylo_get_newick.restype = ctypes.c_char_p

    cldn_path = os.path.join(DATA_DIR, "cladon_hybrid.cldn").encode("utf-8")
    if lib.cladon_load_encoder(cldn_path) != 0:
        raise RuntimeError(f"Failed to load CLADON fallback encoder weights from {cldn_path}")
    _LIB = lib
    return lib

# Safe ctypes pointer helpers: strictly verify contiguity & dtype so no unowned temporary is ever returned!
def _p_f32(arr: Optional[np.ndarray]):
    if arr is None:
        return ctypes.POINTER(ctypes.c_float)()
    if arr.dtype != np.float32 or not arr.flags["C_CONTIGUOUS"]:
        raise TypeError("Expected C-contiguous float32 array")
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

def _p_f64(arr: Optional[np.ndarray]):
    if arr is None:
        return ctypes.POINTER(ctypes.c_double)()
    if arr.dtype != np.float64 or not arr.flags["C_CONTIGUOUS"]:
        raise TypeError("Expected C-contiguous float64 array")
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

def _p_i32(arr: Optional[np.ndarray]):
    if arr is None:
        return ctypes.POINTER(ctypes.c_int32)()
    if arr.dtype != np.int32 or not arr.flags["C_CONTIGUOUS"]:
        raise TypeError("Expected C-contiguous int32 array")
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))

def _p_u8(arr: Optional[np.ndarray]):
    if arr is None:
        return ctypes.POINTER(ctypes.c_uint8)()
    if arr.dtype != np.uint8 or not arr.flags["C_CONTIGUOUS"]:
        raise TypeError("Expected C-contiguous uint8 array")
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

# Exact Student-t upper-tail survival probability P(T_df >= t_val) via regularized incomplete beta (zero scipy dependency!)
def _betacf(a: float, b: float, x: float) -> float:
    qab = a + b; qap = a + 1.0; qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < 1e-30: d = 1e-30
    d = 1.0 / d
    h = d
    for m in range(1, 200):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30: d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30: c = 1e-30
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30: d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30: c = 1e-30
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-12:
            break
    return h

def _reg_inc_beta(a: float, b: float, x: float) -> float:
    if x <= 0.0: return 0.0
    if x >= 1.0: return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b

def _student_t_sf(t_val: float, df: float) -> float:
    """Exact one-sided upper-tail survival probability P(T_df >= t_val)."""
    if df <= 0.0:
        return 1.0
    if t_val <= 0.0:
        return 1.0 - 0.5 * _reg_inc_beta(0.5 * df, 0.5, df / (df + t_val * t_val))
    x = df / (df + t_val * t_val)
    return 0.5 * _reg_inc_beta(0.5 * df, 0.5, x)

def _build_multiscale_sketches(
    N: int, offsets: np.ndarray, aa_flat: np.ndarray,
    q3di: Optional[np.ndarray], z_emb: Optional[np.ndarray], alphabet: str
) -> np.ndarray:
    """
    Multi-scale L2-normalized sequence sketches:
      - DNA: centered 3-mer (64-dim) composition vector.
      - Protein: global + 2-half AA composition (60) + global 3Di mean (20) + mean-pooled leading 32 pLM channels (32).
    """
    is_nuc = alphabet in ("dna", "rna")
    A_dim = 4 if is_nuc else 20
    if is_nuc:
        dim = 64
        sk = np.zeros((N, dim), dtype=np.float32)
        for u in range(N):
            st, en = int(offsets[u]), int(offsets[u + 1])
            if en - st < 3:
                continue
            a = aa_flat[st:en]
            valid = (a[:-2] < 4) & (a[1:-1] < 4) & (a[2:] < 4)
            if np.any(valid):
                k3 = a[:-2][valid].astype(np.int32) * 16 + a[1:-1][valid].astype(np.int32) * 4 + a[2:][valid].astype(np.int32)
                c3 = np.bincount(k3, minlength=64).astype(np.float32)
                c3 = c3 / max(1.0, c3.sum()) - (1.0 / 64.0)
                nrm = float(np.linalg.norm(c3))
                if nrm > 1e-8:
                    sk[u] = c3 / nrm
        return sk

    dim = (3 * A_dim) + (52 if (q3di is not None and z_emb is not None) else 0)
    sk = np.zeros((N, dim), dtype=np.float32)
    for u in range(N):
        st, en = int(offsets[u]), int(offsets[u + 1])
        L = en - st
        if L <= 0:
            continue
        mid = st + L // 2
        a_all = aa_flat[st:en]
        a_l = aa_flat[st:max(st + 1, mid)]
        a_r = aa_flat[min(mid, en - 1):en]
        c_all = np.bincount(a_all[a_all < A_dim], minlength=A_dim).astype(np.float32)
        c_l   = np.bincount(a_l[a_l < A_dim], minlength=A_dim).astype(np.float32)
        c_r   = np.bincount(a_r[a_r < A_dim], minlength=A_dim).astype(np.float32)
        sk[u, 0:A_dim] = c_all / max(1.0, c_all.sum())
        sk[u, A_dim:2*A_dim] = 0.5 * c_l / max(1.0, c_l.sum())
        sk[u, 2*A_dim:3*A_dim] = 0.5 * c_r / max(1.0, c_r.sum())
        if q3di is not None and z_emb is not None:
            off = 3 * A_dim
            sk[u, off:off+20] = q3di[st:en].mean(axis=0) * 1.5
            zm = z_emb[st:en, :min(32, z_emb.shape[1])].mean(axis=0)
            zn = float(np.linalg.norm(zm))
            if zn > 1e-6:
                sk[u, off+20:off+20+len(zm)] = (zm / zn) * 1.5
        nrm = float(np.linalg.norm(sk[u]))
        if nrm > 1e-8:
            sk[u] /= nrm
    return sk

def _build_canonical_spanner(sketches: np.ndarray) -> Tuple[np.ndarray, np.ndarray, str]:
    """
    Deterministic canonical sparse homology spanner with explicit runtime/memory scaling paths:
      - `complete` (N <= 36): exact complete graph K_N.
      - `sparse_exact` (36 < N <= 2500): k-NN (k = ceil(2 log2 N)) U Prim MST U farthest-point hubs (|H| = ceil(sqrt N)).
      - `megascale_voronoi` (N > 2500): O(N sqrt N) landmark-Voronoi spanner (hub MST + top-12 hub neighbors + 3 nearest hubs + 2 local bucket neighbors) avoiding any N x N matrix.
    100% deterministic and permutation-invariant given canonically sorted sequences.
    """
    N = sketches.shape[0]
    if N <= 1:
        return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32), "trivial"
    k = min(N - 1, max(2, int(math.ceil(2.0 * math.log2(max(2, N))))))
    n_hubs = min(N, int(math.ceil(math.sqrt(N))))

    if N <= 36 or 2 * k >= N - 1:
        u_idx, v_idx = np.triu_indices(N, k=1)
        return np.ascontiguousarray(u_idx, dtype=np.int32), np.ascontiguousarray(v_idx, dtype=np.int32), "complete"

    edges_set = set()
    if N <= 2500:
        mode = "sparse_exact"
        sim = sketches @ sketches.T
        np.fill_diagonal(sim, -2.0)
        top_k = np.argpartition(-sim, kth=min(k, N - 2), axis=1)[:, :k]
        for u in range(N):
            for v in top_k[u]:
                a, b = (u, int(v)) if u < v else (int(v), u)
                if a != b:
                    edges_set.add((a, b))
        # Deterministic Prim MST on (1 - sim)
        in_mst = np.zeros(N, dtype=bool)
        best_sim = np.full(N, -2.0, dtype=np.float32)
        best_par = np.zeros(N, dtype=np.int32)
        in_mst[0] = True
        best_sim[:] = sim[0]
        best_par[:] = 0
        for _ in range(N - 1):
            best_sim[in_mst] = -3.0
            nxt = int(np.argmax(best_sim))
            par = int(best_par[nxt])
            a, b = (par, nxt) if par < nxt else (nxt, par)
            edges_set.add((a, b))
            in_mst[nxt] = True
            upd = (~in_mst) & (sim[nxt] > best_sim)
            best_sim[upd] = sim[nxt, upd]
            best_par[upd] = nxt
        # Exact farthest-point hubs: pick point minimizing max similarity (= maximizing min distance) to existing hubs!
        hubs = [0]
        max_sim_to_hub = sim[0].copy()
        for _ in range(1, n_hubs):
            max_sim_to_hub[hubs] = 2.0
            h = int(np.argmin(max_sim_to_hub))
            hubs.append(h)
            max_sim_to_hub = np.maximum(max_sim_to_hub, sim[h])
        hubs_arr = np.array(hubs, dtype=np.int32)
        for i in range(len(hubs)):
            for j in range(i + 1, len(hubs)):
                a, b = (hubs[i], hubs[j]) if hubs[i] < hubs[j] else (hubs[j], hubs[i])
                edges_set.add((a, b))
        kh = min(len(hubs), max(2, int(math.ceil(math.log2(N)))))
        sim_h = sim[:, hubs_arr]
        top_h = np.argpartition(-sim_h, kth=min(kh - 1, len(hubs) - 1), axis=1)[:, :kh]
        for u in range(N):
            for hi in top_h[u]:
                v = int(hubs_arr[hi])
                if u != v:
                    a, b = (u, v) if u < v else (v, u)
                    edges_set.add((a, b))
    else:
        mode = "megascale_voronoi"
        hubs = [0]
        hub_sims = np.empty((n_hubs, N), dtype=np.float32)
        hub_sims[0] = sketches @ sketches[0]
        max_sim_to_hub = hub_sims[0].copy()
        for hi in range(1, n_hubs):
            max_sim_to_hub[hubs] = 2.0
            h = int(np.argmin(max_sim_to_hub))
            hubs.append(h)
            hub_sims[hi] = sketches @ sketches[h]
            max_sim_to_hub = np.maximum(max_sim_to_hub, hub_sims[hi])
        h_sk = sketches[np.array(hubs, dtype=np.int32)]
        h_sim = h_sk @ h_sk.T
        np.fill_diagonal(h_sim, -2.0)
        in_m = np.zeros(n_hubs, dtype=bool); in_m[0] = True
        bs = h_sim[0].copy(); bp = np.zeros(n_hubs, dtype=np.int32)
        for _ in range(n_hubs - 1):
            bs[in_m] = -3.0
            nxt = int(np.argmax(bs)); par = int(bp[nxt])
            a, b = (hubs[par], hubs[nxt]) if hubs[par] < hubs[nxt] else (hubs[nxt], hubs[par])
            edges_set.add((a, b))
            in_m[nxt] = True
            upd = (~in_m) & (h_sim[nxt] > bs)
            bs[upd] = h_sim[nxt, upd]; bp[upd] = nxt
        kh_hh = min(12, n_hubs - 1)
        thh = np.argpartition(-h_sim, kth=kh_hh - 1, axis=1)[:, :kh_hh]
        for i in range(n_hubs):
            for j in thh[i]:
                a, b = (hubs[i], hubs[int(j)]) if hubs[i] < hubs[int(j)] else (hubs[int(j)], hubs[i])
                if a != b: edges_set.add((a, b))
        kh = min(n_hubs, 3)
        hs_T = hub_sims.T
        top_h = np.argpartition(-hs_T, kth=kh - 1, axis=1)[:, :kh]
        nearest_h = np.argmax(hs_T, axis=1)
        for u in range(N):
            for hi in top_h[u]:
                v = hubs[int(hi)]
                if u != v:
                    a, b = (u, v) if u < v else (v, u)
                    edges_set.add((a, b))
        for hi in range(n_hubs):
            members = np.where(nearest_h == hi)[0]
            if len(members) <= 1:
                continue
            sub = sketches[members]
            lsim = sub @ sub.T
            np.fill_diagonal(lsim, -2.0)
            kl = min(2, len(members) - 1)
            tk = np.argpartition(-lsim, kth=kl - 1, axis=1)[:, :kl]
            for li, u in enumerate(members):
                for lj in tk[li]:
                    v = int(members[lj])
                    a, b = (int(u), v) if u < v else (v, int(u))
                    if a != b:
                        edges_set.add((a, b))

    elist = sorted(edges_set)
    eu = np.ascontiguousarray([e[0] for e in elist], dtype=np.int32)
    ev = np.ascontiguousarray([e[1] for e in elist], dtype=np.int32)
    return eu, ev, mode

@dataclass
class MSAResult:
    names: List[str]
    aligned_seqs: List[str]
    alphabet: str
    col_reliability: np.ndarray     # [M] posterior homology weight gamma_c in [0, 1]
    homologous: Optional[bool]      # True/False when null calibration ran, else None
    homology_z: float               # Student-t / Z statistic (NaN when null calibration skipped)
    homology_p: float               # Calibrated one-sided p-value (NaN when null calibration skipped)
    stats: Dict[str, object] = field(default_factory=dict)

    def to_fasta(self, path: str) -> None:
        write_fasta(path, list(zip(self.names, self.aligned_seqs)))

@dataclass
class PhyloResult:
    newick: str
    loglik: float
    c_hac: float
    gamma_alpha: float
    homologous: Optional[bool]
    stats: Dict[str, object] = field(default_factory=dict)

_CODON_TABLE = {
    "TTT":"F","TTC":"F","TTA":"L","TTG":"L","CTT":"L","CTC":"L","CTA":"L","CTG":"L",
    "ATT":"I","ATC":"I","ATA":"I","ATG":"M","GTT":"V","GTC":"V","GTA":"V","GTG":"V",
    "TCT":"S","TCC":"S","TCA":"S","TCG":"S","CCT":"P","CCC":"P","CCA":"P","CCG":"P",
    "ACT":"T","ACC":"T","ACA":"T","ACG":"T","GCT":"A","GCC":"A","GCA":"A","GCG":"A",
    "TAT":"Y","TAC":"Y","TAA":"X","TAG":"X","CAT":"H","CAC":"H","CAA":"Q","CAG":"Q",
    "AAT":"N","AAC":"N","AAA":"K","AAG":"K","GAT":"D","GAC":"D","GAA":"E","GAG":"E",
    "TGT":"C","TGC":"C","TGA":"X","TGG":"W","CGT":"R","CGC":"R","CGA":"R","CGG":"R",
    "AGT":"S","AGC":"S","AGA":"R","AGG":"R","GGT":"G","GGC":"G","GGA":"G","GGG":"G",
}

def _translate_codon_seq(dna: str) -> Tuple[str, List[str]]:
    s = dna.replace("-", "").replace(".", "").upper().replace("U", "T")
    n_cod = len(s) // 3
    codons = [s[3*i:3*i+3] for i in range(n_cod)]
    prot = "".join(_CODON_TABLE.get(c, "X") for c in codons)
    return prot, codons

class Cladon:
    """
    CLADON: Structure-Aware Multiple Sequence Alignment & Phylogenetic Tree Inference Engine
    with no dataset-specific tuning.
    """
    # Fixed dimensionless structural-evolutionary constants (documented openly in README):
    _W_SEQ = 1.0
    _W_3DI = 1.0
    _W_EMB = 2.0
    _W_PSSM = 1.0
    _RHO_3DI = 1.0
    _CONSISTENCY_ROUNDS = 2
    _REFINE_ROUNDS = 2
    _NULL_ALPHA = 0.01

    def __init__(self, device: str = "auto"):
        self.lib = _load_native()
        self.ctmc = load_ctmc_tables()
        self.device = device
        self._warned_fallback = False

    def _encode_proteins(self, offsets: np.ndarray, aa_flat: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str]:
        if self.device != "cpp_lite":
            from .encoder import encode_proteins_esm35

            res = encode_proteins_esm35(offsets, aa_flat, device=self.device)
            if res is not None:
                q3, h, qp = res
                return (
                    np.ascontiguousarray(q3, dtype=np.float32),
                    np.ascontiguousarray(h, dtype=np.float32),
                    np.ascontiguousarray(qp, dtype=np.float32),
                    "cladon_esm35",
                )
            if not self._warned_fallback:
                warnings.warn(
                    "CLADON-ESM35 encoder unavailable (install PyTorch or provide cladon_esm35.pt); "
                    "falling back to lightweight pure-C++ CladonHybrid encoder with lower remote-homology accuracy.",
                    UserWarning,
                    stacklevel=2,
                )
                self._warned_fallback = True

        N = len(offsets) - 1
        tot = int(offsets[-1])
        q3 = np.empty((tot, 20), dtype=np.float32)
        zp = np.empty((tot, 32), dtype=np.float32)
        qp = np.empty((tot, 20), dtype=np.float32)
        rc = self.lib.cladon_encode_batch(
            N, _p_i32(offsets), _p_u8(aa_flat), _p_f32(q3), _p_f32(zp), _p_f32(qp)
        )
        if rc != 0:
            raise RuntimeError("Native C++ fallback encoder failed")
        return q3, zp, qp, "cladon_hybrid_cpp"

    def _dual_decoy_null_calibration(
        self,
        ds: CanonicalDataset,
        pi_seq, ev_seq, U_seq, Uinv_seq,
        pi_3di, ev_3di, U_3di, Uinv_3di,
        d1: float, e1: float, d2: float, e2: float,
    ) -> Tuple[float, float, int]:
        """
        Dual Internal-Decoy Null Calibration using the exact same encoder + 2-scale Karlin-Altschul
        Bi-Affine Pair-HMM pipeline as real alignments:
          1. Deterministic SHA-256-salted Altschul-Erickson di-residue Eulerian shuffles (shuf_i vs shuf_j)
          2. Forward-vs-reversed cross-pairs (orig_i vs rev_j)
        For small families (N = 2..5), generates multiple deterministic salted shuffles so the
        empirical null distribution always has >= 12 pairs for well-calibrated Student-t inference.
        Returns conservative (null_mean, null_sd, null_df) of Pair-HMM mean_max_p.
        """
        N = len(ds.unique_seqs)
        if N < 2:
            return 0.0, 1.0, 1
        m = min(N, 8)
        step = max(1, N // m)
        nonempty = [i for i in range(N) if len(ds.unique_seqs[i]) > 0]
        if len(nonempty) < 2:
            return 0.0, 1.0, 1
        m = min(len(nonempty), 8)
        step = max(1, len(nonempty) // m)
        sample_idx = nonempty[::step][:m]

        # Ensure at least 12 decoy pairs per null family even when N = 2, 3, or 4!
        n_base_pairs = m * (m - 1) // 2
        n_salts = max(1, int(math.ceil(12.0 / max(1, n_base_pairs))))

        decoy_seqs: List[str] = []
        u_shuf, v_shuf = [], []
        for s_idx in range(n_salts):
            base = len(decoy_seqs)
            for idx in sample_idx:
                salt = hashlib.sha256(ds.unique_hashes[idx] + s_idx.to_bytes(4, "little")).digest()
                decoy_seqs.append(diresidue_euler_shuffle(ds.unique_seqs[idx], salt))
            for i in range(m):
                for j in range(i + 1, m):
                    u_shuf.append(base + i)
                    v_shuf.append(base + j)

        # Forward-vs-reversed cross-pairs (orig_i forward vs rev_j reversed, strictly breaking collinear homology!)
        orig_base = len(decoy_seqs)
        for idx in sample_idx:
            decoy_seqs.append(ds.unique_seqs[idx])
        rev_base = len(decoy_seqs)
        for idx in sample_idx:
            decoy_seqs.append(ds.unique_seqs[idx][::-1])

        u_rev, v_rev = [], []
        for i in range(m):
            for j in range(m):
                if i != j:
                    u_rev.append(orig_base + i)
                    v_rev.append(rev_base + j)

        n_shuf = len(u_shuf)
        u_arr = np.ascontiguousarray(u_shuf + u_rev, dtype=np.int32)
        v_arr = np.ascontiguousarray(v_shuf + v_rev, dtype=np.int32)
        d_off, d_flat = encode_flat_uint8(decoy_seqs, ds.alphabet)

        is_prot = (ds.alphabet == "protein")
        if is_prot:
            dq3, dzp, dqp, _ = self._encode_proteins(d_off, d_flat)
        else:
            dq3 = dzp = dqp = None

        out_mmp = np.zeros(len(u_arr), dtype=np.float32)
        A_dim = 20 if is_prot else 4
        D_emb = int(dzp.shape[1]) if (is_prot and dzp is not None) else 0
        self.lib.cladon_score_decoy_pairs(
            len(u_arr), _p_i32(u_arr), _p_i32(v_arr), _p_i32(d_off), _p_u8(d_flat),
            _p_f32(dq3), _p_f32(dzp), _p_f32(dqp), A_dim,
            _p_f64(pi_seq), _p_f64(ev_seq), _p_f64(U_seq), _p_f64(Uinv_seq),
            _p_f64(pi_3di), _p_f64(ev_3di), _p_f64(U_3di), _p_f64(Uinv_3di),
            D_emb, _p_f32(UNIFORM_COIL_MULT if is_prot else None),
            self._RHO_3DI, self._W_SEQ, self._W_3DI if is_prot else 0.0,
            self._W_EMB if is_prot else 0.0, self._W_PSSM if is_prot else 0.0,
            d1, e1, d2, e2, _p_f32(out_mmp),
        )
        s_vals = out_mmp[:n_shuf]
        r_vals = out_mmp[n_shuf:]
        if len(r_vals) >= 6:
            use_vals = s_vals if float(np.mean(s_vals)) >= float(np.mean(r_vals)) else r_vals
            mu0 = float(np.mean(use_vals))
            sd0 = max(0.015, float(np.std(use_vals, ddof=1)))
            df0 = len(use_vals) - 1
        else:
            # Small N (2 or 3 unique seqs): pool Eulerian shuffles + fwd-vs-rev so df >= 13 (avoids df=1 Cauchy!)
            all_v = np.concatenate([s_vals, r_vals])
            mu0 = float(np.mean(all_v))
            sd0 = max(0.015, float(np.std(all_v, ddof=1)))
            df0 = max(1, len(all_v) - 1)
        return mu0, sd0, df0

    def align(
        self,
        records: Sequence[Tuple[str, str]] | str,
        alphabet: str = "auto",
        run_null_calibration: bool = True,
    ) -> MSAResult:
        t0 = time.perf_counter()
        if isinstance(records, str):
            records = parse_fasta(records)
        if alphabet == "codon":
            prot_recs, codon_lists, tails = [], [], []
            n_u = sum(sq.upper().count("U") for _, sq in records)
            n_t = sum(sq.upper().count("T") for _, sq in records)
            out_alpha = "rna" if n_u > n_t else "dna"
            for nm, sq in records:
                raw_clean = sq.replace("-", "").replace(".", "").upper()
                raw_clean = raw_clean.replace("T", "U") if out_alpha == "rna" else raw_clean.replace("U", "T")
                prot, _ = _translate_codon_seq(raw_clean)
                n_cod = len(raw_clean) // 3
                codons = [raw_clean[3*i:3*i+3] for i in range(n_cod)]
                prot_recs.append((nm, prot))
                codon_lists.append(codons)
                tails.append(raw_clean[3 * n_cod:])
            p_res = self.align(prot_recs, alphabet="protein", run_null_calibration=run_null_calibration)
            max_tail = max((len(t) for t in tails), default=0)
            nuc_aligned = []
            for aln_p, codons, tail in zip(p_res.aligned_seqs, codon_lists, tails):
                out_c = []
                ci = 0
                for ch in aln_p:
                    if ch == "-":
                        out_c.append("---")
                    else:
                        out_c.append(codons[ci] if ci < len(codons) else "---")
                        ci += 1
                if max_tail > 0:
                    out_c.append(tail + "-" * (max_tail - len(tail)))
                nuc_aligned.append("".join(out_c))
            col_rel = np.repeat(p_res.col_reliability, 3)
            if max_tail > 0:
                col_rel = np.concatenate([col_rel, np.zeros(max_tail, dtype=np.float32)])
            return MSAResult(
                names=p_res.names, aligned_seqs=nuc_aligned, alphabet=out_alpha,
                col_reliability=col_rel, homologous=p_res.homologous,
                homology_z=p_res.homology_z, homology_p=p_res.homology_p,
                stats={**p_res.stats, "mode": "codon"},
            )

        ds = canonicalize_sequences(records, alphabet=alphabet)
        N = len(ds.unique_seqs)
        is_prot = (ds.alphabet == "protein")
        A_dim = 20 if is_prot else 4

        offsets, aa_flat = encode_flat_uint8(ds.unique_seqs, ds.alphabet)
        encoder_used = "nucleotide_gtr"
        if is_prot:
            q3, zp, qp, encoder_used = self._encode_proteins(offsets, aa_flat)
            pi_seq = np.ascontiguousarray(self.ctmc["pi_lg"], dtype=np.float64)
            ev_seq = np.ascontiguousarray(self.ctmc["ev_lg"], dtype=np.float64)
            U_seq  = np.ascontiguousarray(self.ctmc["U_lg"], dtype=np.float64)
            Uinv_seq = np.ascontiguousarray(self.ctmc["Uinv_lg"], dtype=np.float64)
            pi_3di = np.ascontiguousarray(self.ctmc["pi_3di"], dtype=np.float64)
            ev_3di = np.ascontiguousarray(self.ctmc["ev_3di"], dtype=np.float64)
            U_3di  = np.ascontiguousarray(self.ctmc["U_3di"], dtype=np.float64)
            Uinv_3di = np.ascontiguousarray(self.ctmc["Uinv_3di"], dtype=np.float64)
        else:
            q3 = zp = qp = None
            pi_seq, ev_seq, U_seq, Uinv_seq = build_reversible_dna_gtr(None, aa_flat)
            pi_seq = np.ascontiguousarray(pi_seq, dtype=np.float64)
            ev_seq = np.ascontiguousarray(ev_seq, dtype=np.float64)
            U_seq  = np.ascontiguousarray(U_seq, dtype=np.float64)
            Uinv_seq = np.ascontiguousarray(Uinv_seq, dtype=np.float64)
            pi_3di = ev_3di = U_3di = Uinv_3di = None

        sketches = np.ascontiguousarray(_build_multiscale_sketches(N, offsets, aa_flat, q3, zp, ds.alphabet), dtype=np.float32)
        eu, ev, spanner_mode = _build_canonical_spanner(sketches)

        D_emb = int(zp.shape[1]) if (is_prot and zp is not None) else 0
        rc = self.lib.cladon_run_msa(
            N, _p_i32(offsets), _p_u8(aa_flat),
            _p_f32(q3), _p_f32(zp), _p_f32(qp),
            _p_f32(sketches), int(sketches.shape[1]),
            len(eu), _p_i32(eu), _p_i32(ev),
            A_dim,
            _p_f64(pi_seq), _p_f64(ev_seq), _p_f64(U_seq), _p_f64(Uinv_seq),
            _p_f64(pi_3di), _p_f64(ev_3di), _p_f64(U_3di), _p_f64(Uinv_3di),
            D_emb, _p_f32(UNIFORM_COIL_MULT if is_prot else None),
            self._RHO_3DI, self._W_SEQ, self._W_3DI if is_prot else 0.0,
            self._W_EMB if is_prot else 0.0, self._W_PSSM if is_prot else 0.0,
            self._CONSISTENCY_ROUNDS, self._REFINE_ROUNDS, 1,
        )
        if rc != 0:
            raise RuntimeError("Native CLADON MSA failed")

        out_N = ctypes.c_int32(0)
        out_M = ctypes.c_int32(0)
        stats6 = np.zeros(6, dtype=np.float32)
        self.lib.cladon_msa_get_dims(ctypes.byref(out_N), ctypes.byref(out_M), _p_f32(stats6))
        M = int(out_M.value)
        aln_pos = np.empty((N, M), dtype=np.int32)
        col_gamma = np.empty(M, dtype=np.float32)
        if M > 0 and N > 0:
            self.lib.cladon_msa_copy_result(_p_i32(aln_pos), _p_f32(col_gamma))

        unique_aligned: List[str] = []
        for u in range(N):
            seq_u = ds.unique_seqs[u]
            row = aln_pos[u]
            aln_u = "".join(seq_u[r] if r >= 0 else "-" for r in row)
            if ds.alphabet == "rna":
                aln_u = aln_u.replace("T", "U")
            unique_aligned.append(aln_u)
        orig_aligned = [unique_aligned[ds.orig_to_unique[i]] for i in range(len(ds.orig_names))]

        mean_gamma = float(np.mean(col_gamma)) if M > 0 else 0.0
        # Exact Student-t Dual Internal-Decoy Null Calibration using the EXACT EM-fitted gap params from the alignment!
        homologous: Optional[bool] = None
        hom_z = float("nan")
        hom_p = float("nan")
        null_mu = float("nan")
        null_sigma = float("nan")

        lens_arr = offsets[1:] - offsets[:-1]
        nonempty_unique = [u for u in range(N) if int(lens_arr[u]) > 0]
        nonempty_orig_count = sum(len(ds.unique_to_origs[u]) for u in nonempty_unique)

        if run_null_calibration and nonempty_orig_count >= 2:
            em_d1 = float(stats6[0]) if stats6[0] > 0 else (0.030 if is_prot else 0.012)
            em_e1 = float(stats6[1]) if stats6[1] > 0 else (0.68 if is_prot else 0.86)
            em_d2 = float(stats6[2]) if stats6[2] > 0 else (0.006 if is_prot else 0.002)
            em_e2 = float(stats6[3]) if stats6[3] > 0 else (0.94 if is_prot else 0.96)

            if len(nonempty_unique) >= 2 and len(eu) > 0:
                null_mu, null_sigma, null_df = self._dual_decoy_null_calibration(
                    ds, pi_seq, ev_seq, U_seq, Uinv_seq, pi_3di, ev_3di, U_3di, Uinv_3di,
                    em_d1, em_e1, em_d2, em_e2,
                )
                valid_e = np.where((lens_arr[eu] > 0) & (lens_arr[ev] > 0))[0]
                if len(valid_e) == 0:
                    real_mean = null_mu
                    n_eff = 1.0
                else:
                    n_check = min(len(valid_e), 28)
                    stride = max(1, len(valid_e) // n_check)
                    sel = valid_e[::stride][:n_check]
                    cu = np.ascontiguousarray(eu[sel], dtype=np.int32)
                    cv = np.ascontiguousarray(ev[sel], dtype=np.int32)
                    real_mmp = np.zeros(len(cu), dtype=np.float32)
                    self.lib.cladon_score_decoy_pairs(
                        len(cu), _p_i32(cu), _p_i32(cv), _p_i32(offsets), _p_u8(aa_flat),
                        _p_f32(q3), _p_f32(zp), _p_f32(qp), A_dim,
                        _p_f64(pi_seq), _p_f64(ev_seq), _p_f64(U_seq), _p_f64(Uinv_seq),
                        _p_f64(pi_3di), _p_f64(ev_3di), _p_f64(U_3di), _p_f64(Uinv_3di),
                        D_emb, _p_f32(UNIFORM_COIL_MULT if is_prot else None),
                        self._RHO_3DI, self._W_SEQ, self._W_3DI if is_prot else 0.0,
                        self._W_EMB if is_prot else 0.0, self._W_PSSM if is_prot else 0.0,
                        em_d1, em_e1, em_d2, em_e2, _p_f32(real_mmp),
                    )
                    real_mean = float(np.mean(real_mmp))
                    n_eff = max(1.0, min(float(len(nonempty_unique)) / 2.0, float(len(cu))))
            else:
                # All non-empty input sequences are exact duplicates of one unique representative u0:
                # run the exact same dual internal-decoy Student-t test comparing self-pair (u0, u0)
                # against 12 deterministic salted di-residue Eulerian shuffles + (u0, u0[::-1])!
                u0 = nonempty_unique[0]
                seq0 = ds.unique_seqs[u0]
                h0 = ds.unique_hashes[u0]
                n_shuf = 12
                decoy_seqs = [seq0, seq0[::-1]]
                for s_idx in range(n_shuf):
                    salt_a = hashlib.sha256(h0 + (2 * s_idx).to_bytes(4, "little")).digest()
                    salt_b = hashlib.sha256(h0 + (2 * s_idx + 1).to_bytes(4, "little")).digest()
                    decoy_seqs.append(diresidue_euler_shuffle(seq0, salt_a))
                    decoy_seqs.append(diresidue_euler_shuffle(seq0, salt_b))
                # Pair 0: real self-pair (0, 0); Pair 1: fwd-vs-rev (0, 1); Pairs 2..13: shuf_a vs shuf_b
                u_list = [0, 0] + [2 + 2 * k for k in range(n_shuf)]
                v_list = [0, 1] + [3 + 2 * k for k in range(n_shuf)]
                u_arr = np.ascontiguousarray(u_list, dtype=np.int32)
                v_arr = np.ascontiguousarray(v_list, dtype=np.int32)
                d_off, d_flat = encode_flat_uint8(decoy_seqs, ds.alphabet)
                if is_prot:
                    dq3, dzp, dqp, _ = self._encode_proteins(d_off, d_flat)
                else:
                    dq3 = dzp = dqp = None
                out_scores = np.zeros(len(u_arr), dtype=np.float32)
                d_emb_d = int(dzp.shape[1]) if (is_prot and dzp is not None) else 0
                self.lib.cladon_score_decoy_pairs(
                    len(u_arr), _p_i32(u_arr), _p_i32(v_arr), _p_i32(d_off), _p_u8(d_flat),
                    _p_f32(dq3), _p_f32(dzp), _p_f32(dqp), A_dim,
                    _p_f64(pi_seq), _p_f64(ev_seq), _p_f64(U_seq), _p_f64(Uinv_seq),
                    _p_f64(pi_3di), _p_f64(ev_3di), _p_f64(U_3di), _p_f64(Uinv_3di),
                    d_emb_d, _p_f32(UNIFORM_COIL_MULT if is_prot else None),
                    self._RHO_3DI, self._W_SEQ, self._W_3DI if is_prot else 0.0,
                    self._W_EMB if is_prot else 0.0, self._W_PSSM if is_prot else 0.0,
                    em_d1, em_e1, em_d2, em_e2, _p_f32(out_scores),
                )
                real_mean = float(out_scores[0])
                decoy_vals = out_scores[1:]
                null_mu = float(np.mean(decoy_vals))
                null_sigma = max(0.015, float(np.std(decoy_vals, ddof=1)))
                null_df = max(1, len(decoy_vals) - 1)
                n_eff = 1.0

            se = max(0.010, null_sigma * math.sqrt(1.0 / n_eff + 1.0 / (null_df + 1.0)))
            hom_z = (real_mean - null_mu) / se
            hom_p = float(_student_t_sf(hom_z, float(null_df)))
            homologous = (hom_p < self._NULL_ALPHA)
            if not homologous:
                col_gamma[:] = 0.0

        dt = time.perf_counter() - t0
        return MSAResult(
            names=ds.orig_names,
            aligned_seqs=orig_aligned,
            alphabet=ds.alphabet,
            col_reliability=col_gamma,
            homologous=homologous,
            homology_z=float(hom_z),
            homology_p=float(hom_p),
            stats={
                "time_s": round(dt, 4),
                "encoder": encoder_used,
                "scaling_path": spanner_mode,
                "n_seqs": len(ds.orig_names),
                "n_unique": N,
                "n_cols": M,
                "n_spanner_edges": len(eu),
                "mean_col_reliability": round(mean_gamma, 4),
                "em_delta1": round(float(stats6[0]), 5),
                "em_eps1": round(float(stats6[1]), 4),
                "em_delta2": round(float(stats6[2]), 5),
                "em_eps2": round(float(stats6[3]), 4),
                "mean_beta_ka": round(float(stats6[4]), 4),
                "rejected_rearr_frac": round(float(stats6[5]), 4),
                "null_mu": round(null_mu, 4) if not math.isnan(null_mu) else None,
                "null_sigma": round(null_sigma, 4) if not math.isnan(null_sigma) else None,
            },
        )

    def infer_tree(
        self,
        aligned: MSAResult | Sequence[Tuple[str, str]] | str,
        alphabet: str = "auto",
        use_indel_model: bool = True,
        use_c20_model: bool = False,
        collapse_polytomies: bool = False,
        min_support_collapse: float = 0.50,
    ) -> PhyloResult:
        t0 = time.perf_counter()
        homologous: Optional[bool] = None
        col_gamma = None
        if isinstance(aligned, MSAResult):
            records = list(zip(aligned.names, aligned.aligned_seqs))
            alphabet = aligned.alphabet
            homologous = aligned.homologous
            col_gamma = aligned.col_reliability.astype(np.float64)
        elif isinstance(aligned, str):
            records = parse_fasta(aligned)
        else:
            records = list(aligned)

        names_raw = [r[0] for r in records]
        seqs_raw  = [r[1].upper() for r in records]
        if len(seqs_raw) > 0:
            lens_set = {len(s) for s in seqs_raw}
            if len(lens_set) != 1:
                raise ValueError(
                    f"Input sequences to infer_tree() must be aligned to equal length (found lengths {sorted(lens_set)[:5]}); run align() first."
                )

        if alphabet == "auto":
            alphabet = detect_alphabet(seqs_raw)

        # If alignment explicitly failed null homology test -> return collapsed zero-support star polytomy
        if homologous is False:
            def _q(nm: str) -> str:
                if not nm or any(c <= " " or c in "():,;[]'\"" for c in nm):
                    return "'" + nm.replace("'", "''") + "'"
                return nm
            star = "(" + ",".join(f"{_q(nm)}:0.000001" for nm in sorted(names_raw)) + ");"
            return PhyloResult(newick=star, loglik=0.0, c_hac=1.0, gamma_alpha=float("nan"), homologous=False,
                               stats={"time_s": round(time.perf_counter() - t0, 4), "collapsed_null_star": 1})

        items = []
        for idx, (nm, sq) in enumerate(zip(names_raw, seqs_raw)):
            ug = sq.replace("-", "").replace(".", "")
            ug_canon = ug.replace("U", "T") if alphabet in ("dna", "rna") else ug
            h = hashlib.sha256(ug_canon.encode("ascii", errors="replace")).digest()
            items.append((h, len(ug_canon), ug_canon, nm, sq))
        items.sort(key=lambda x: (x[0], x[1], x[2], x[3]))

        N = len(items)
        M = len(items[0][4]) if N > 0 else 0
        canon_names = [x[3] for x in items]
        canon_seqs  = [x[4] for x in items]

        is_prot = (alphabet == "protein")
        S_dim = 20 if is_prot else 4
        amap = {c: i for i, c in enumerate(AA_ALPHABET if is_prot else DNA_ALPHABET)}
        if not is_prot:
            amap["U"] = 3

        aln_u8 = np.full((N, M), S_dim, dtype=np.uint8)
        for u, sq in enumerate(canon_seqs):
            for c, ch in enumerate(sq):
                if ch in amap:
                    aln_u8[u, c] = amap[ch]

        if is_prot:
            pi_seq = np.ascontiguousarray(self.ctmc["pi_lg"], dtype=np.float64)
            ev_seq = np.ascontiguousarray(self.ctmc["ev_lg"], dtype=np.float64)
            U_seq  = np.ascontiguousarray(self.ctmc["U_lg"], dtype=np.float64)
            Uinv_seq = np.ascontiguousarray(self.ctmc["Uinv_lg"], dtype=np.float64)
            c20_pi = np.ascontiguousarray(self.ctmc["c20_pi"], dtype=np.float64)
            c20_ev = np.ascontiguousarray(self.ctmc["c20_ev"], dtype=np.float64)
            c20_U  = np.ascontiguousarray(self.ctmc["c20_U"], dtype=np.float64)
            c20_Uinv = np.ascontiguousarray(self.ctmc["c20_Uinv"], dtype=np.float64)
        else:
            pi_seq, ev_seq, U_seq, Uinv_seq = build_reversible_dna_gtr(aln_u8)
            pi_seq = np.ascontiguousarray(pi_seq, dtype=np.float64)
            ev_seq = np.ascontiguousarray(ev_seq, dtype=np.float64)
            U_seq  = np.ascontiguousarray(U_seq, dtype=np.float64)
            Uinv_seq = np.ascontiguousarray(Uinv_seq, dtype=np.float64)
            c20_pi = c20_ev = c20_U = c20_Uinv = None

        # Observed-structure C20 dominant structural state per column (properly advancing r on ambiguity letters!)
        col_struct_cls = None
        if is_prot and use_c20_model and N > 0 and M > 0:
            ug_seqs = [x[2] for x in items]
            off, flat = encode_flat_uint8(ug_seqs, "protein")
            q3, _, _, _ = self._encode_proteins(off, flat)
            col_q3 = np.zeros((M, 20), dtype=np.float64)
            for u in range(N):
                st = int(off[u])
                r = 0
                sq_u = canon_seqs[u]
                for c, ch in enumerate(sq_u):
                    if ch not in ("-", "."):
                        if st + r < len(q3):
                            col_q3[c] += q3[st + r]
                        r += 1
            col_struct_cls = np.ascontiguousarray(np.argmax(col_q3, axis=1), dtype=np.int32)

        dist_init = None
        if N <= 512 and M > 0:
            dist_init = np.ascontiguousarray(
                compute_ml_distance_matrix(aln_u8, S_dim, pi_seq, ev_seq, U_seq, Uinv_seq), dtype=np.float64
            )

        cg = None
        if col_gamma is not None and len(col_gamma) == M:
            cg = np.ascontiguousarray(np.clip(col_gamma, 0.1, 1.0), dtype=np.float64)

        c_names = (ctypes.c_char_p * N)(*[nm.encode("utf-8") for nm in canon_names])
        rc = self.lib.cladon_infer_tree(
            N, M, S_dim,
            _p_u8(aln_u8), _p_f64(cg), _p_i32(col_struct_cls), _p_f64(dist_init),
            _p_f64(pi_seq), _p_f64(ev_seq), _p_f64(U_seq), _p_f64(Uinv_seq),
            _p_f64(c20_pi), _p_f64(c20_ev), _p_f64(c20_U), _p_f64(c20_Uinv),
            c_names,
            1 if use_indel_model else 0,
            1 if (use_c20_model and col_struct_cls is not None) else 0,
            1 if collapse_polytomies else 0,
            float(min_support_collapse),
        )
        if rc != 0:
            raise RuntimeError("Native CLADON tree inference failed")

        stats4 = np.zeros(4, dtype=np.float64)
        counts4 = np.zeros(4, dtype=np.int32)
        nwk_b = self.lib.cladon_phylo_get_newick(_p_f64(stats4), _p_i32(counts4))
        nwk = nwk_b.decode("utf-8")

        return PhyloResult(
            newick=nwk,
            loglik=float(stats4[0]),
            c_hac=float(stats4[1]),
            gamma_alpha=float(stats4[2]),
            homologous=homologous,
            stats={
                "time_s": round(time.perf_counter() - t0, 4),
                "n_taxa": N,
                "n_cols": M,
                "n_nni_swaps": int(counts4[0]),
                "n_spr_moves": int(counts4[1]),
                "used_c20": int(counts4[2]),
                "used_indel": int(counts4[3]),
                "tree_scaling_path": "bionj_g4_spr" if N <= 128 else ("bionj_g4_nni" if N <= 1200 else ("landmark_g4_nni" if N <= 2000 else "landmark_g2_nni")),
            },
        )

    def align_and_tree(
        self,
        records: Sequence[Tuple[str, str]] | str,
        alphabet: str = "auto",
        run_null_calibration: bool = True,
        **tree_kwargs,
    ) -> Tuple[MSAResult, PhyloResult]:
        msa = self.align(records, alphabet=alphabet, run_null_calibration=run_null_calibration)
        tree = self.infer_tree(msa, alphabet=msa.alphabet, **tree_kwargs)
        return msa, tree

def align(
    records: Sequence[Tuple[str, str]] | str,
    *,
    alphabet: str = "auto",
    device: str = "auto",
    run_null_calibration: bool = True,
) -> MSAResult:
    return Cladon(device=device).align(records, alphabet=alphabet, run_null_calibration=run_null_calibration)

def infer_tree(
    aligned: MSAResult | Sequence[Tuple[str, str]] | str,
    *,
    alphabet: str = "auto",
    device: str = "auto",
    use_indel_model: bool = True,
    use_c20_model: bool = False,
    collapse_polytomies: bool = False,
    min_support_collapse: float = 0.50,
) -> PhyloResult:
    return Cladon(device=device).infer_tree(
        aligned,
        alphabet=alphabet,
        use_indel_model=use_indel_model,
        use_c20_model=use_c20_model,
        collapse_polytomies=collapse_polytomies,
        min_support_collapse=min_support_collapse,
    )

def align_and_tree(
    records: Sequence[Tuple[str, str]] | str,
    *,
    alphabet: str = "auto",
    device: str = "auto",
    run_null_calibration: bool = True,
    **tree_kwargs,
) -> Tuple[MSAResult, PhyloResult]:
    return Cladon(device=device).align_and_tree(
        records, alphabet=alphabet, run_null_calibration=run_null_calibration, **tree_kwargs
    )
