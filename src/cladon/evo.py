"""Reversible CTMC evolutionary models (LG/WAG/JTT/Q.pfam +F, 3Di, C20, empirical DNA/RNA GTR) & ML distances."""
from __future__ import annotations
import os
from typing import Dict, List, Optional, Tuple
import numpy as np

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
_CTMC_CACHE: Optional[Dict[str, np.ndarray]] = None


def load_ctmc_tables() -> Dict[str, np.ndarray]:
    global _CTMC_CACHE
    if _CTMC_CACHE is None:
        path = os.path.join(DATA_DIR, "ctmc_tables.npz")
        data = np.load(path)
        _CTMC_CACHE = {k: np.ascontiguousarray(data[k]) for k in data.files}
    return _CTMC_CACHE


def build_reversible_spectral(R: np.ndarray, pi: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build exact unit-rate reversible Q = R * diag(pi) and symmetric eigensystem (pi, ev, U, Uinv)."""
    pi = np.asarray(pi, dtype=np.float64).copy()
    pi = np.maximum(pi, 1e-8)
    pi /= pi.sum()
    R = 0.5 * (R + R.T)
    Q = R * pi[None, :]
    np.fill_diagonal(Q, 0.0)
    np.fill_diagonal(Q, -Q.sum(axis=1))
    rate = -np.sum(pi * np.diag(Q))
    Q /= max(rate, 1e-12)
    sq = np.sqrt(pi)
    isq = 1.0 / sq
    S = (sq[:, None] * Q) * isq[None, :]
    S = 0.5 * (S + S.T)
    ev, V = np.linalg.eigh(S)
    ev = np.minimum(ev, 0.0)
    ev[int(np.argmax(ev))] = 0.0
    U = isq[:, None] * V
    Uinv = V.T * sq[None, :]
    return (
        np.ascontiguousarray(pi, dtype=np.float64),
        np.ascontiguousarray(ev, dtype=np.float64),
        np.ascontiguousarray(U, dtype=np.float64),
        np.ascontiguousarray(Uinv, dtype=np.float64),
    )


def get_protein_model_candidates(
    ctmc: Dict[str, np.ndarray], aln_u8: np.ndarray
) -> List[Tuple[str, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """
    Build the canonical BIC candidate set of reversible protein models:
      LG, LG+F, WAG, WAG+F, JTT, JTT+F, Q.pfam, Q.pfam+F
    Each tuple is (name, n_extra_params, pi, ev, U, Uinv).
    Empirical +F frequencies add 19 free parameters in BIC.
    """
    valid = aln_u8[aln_u8 < 20]
    counts = np.bincount(valid, minlength=20).astype(np.float64) + 0.5
    pi_emp = counts / counts.sum()

    candidates = []
    for label, key in [("LG", "lg"), ("WAG", "wag"), ("JTT", "jtt"), ("Q.pfam", "qpfam")]:
        if f"pi_{key}" not in ctmc:
            continue
        candidates.append((
            label, 0,
            np.ascontiguousarray(ctmc[f"pi_{key}"], dtype=np.float64),
            np.ascontiguousarray(ctmc[f"ev_{key}"], dtype=np.float64),
            np.ascontiguousarray(ctmc[f"U_{key}"], dtype=np.float64),
            np.ascontiguousarray(ctmc[f"Uinv_{key}"], dtype=np.float64),
        ))
        pi_f, ev_f, U_f, Uinv_f = build_reversible_spectral(ctmc[f"R_{key}"], pi_emp)
        candidates.append((f"{label}+F", 19, pi_f, ev_f, U_f, Uinv_f))
    return candidates


def build_reversible_dna_gtr(
    aln_u8: Optional[np.ndarray] = None,
    flat_u8: Optional[np.ndarray] = None,
    rates6: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build an exact unit-rate reversible 4x4 DNA/RNA GTR CTMC eigensystem (pi, ev, U, Uinv)
    directly from empirical base frequencies and (when aligned) empirical pair counts or explicit 6 GTR rates.
    """
    if aln_u8 is not None and aln_u8.size > 0:
        valid = aln_u8[aln_u8 < 4]
        counts = np.bincount(valid, minlength=4).astype(np.float64) + 1.0
        pi = counts / counts.sum()
        if rates6 is not None:
            r = np.asarray(rates6, dtype=np.float64)
            R = np.zeros((4, 4), dtype=np.float64)
            pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
            for idx_p, (a, b) in enumerate(pairs):
                R[a, b] = R[b, a] = max(1e-3, float(r[idx_p]))
        else:
            N = aln_u8.shape[0]
            F = np.full((4, 4), 0.5, dtype=np.float64)
            step = max(1, N // 16)
            idx_list = list(range(0, N, step))
            for a_i in range(len(idx_list)):
                su = aln_u8[idx_list[a_i]]
                for b_i in range(a_i + 1, len(idx_list)):
                    sv = aln_u8[idx_list[b_i]]
                    mask = (su < 4) & (sv < 4)
                    if not np.any(mask):
                        continue
                    idx = su[mask].astype(np.int32) * 4 + sv[mask].astype(np.int32)
                    c16 = np.bincount(idx, minlength=16).reshape(4, 4)
                    F += c16 + c16.T
            F /= max(F.sum(), 1.0)
            p_marg = np.maximum(F.sum(axis=1), 1e-8)
            p_marg /= p_marg.sum()
            sq = np.sqrt(p_marg)
            isq = 1.0 / sq
            Ps = (isq[:, None] * F) * isq[None, :]
            Ps = 0.5 * (Ps + Ps.T)
            ev, V = np.linalg.eigh(Ps)
            ev = np.clip(ev, 0.05, 1.0)
            logPs = (V * np.log(ev)[None, :]) @ V.T
            Q_raw = (isq[:, None] * logPs) * sq[None, :]
            R = Q_raw / np.maximum(p_marg[None, :], 1e-8)
            R = 0.5 * (R + R.T)
            np.fill_diagonal(R, 0.0)
            R = np.maximum(R, 1e-3)
            mean_off = R[np.triu_indices(4, 1)].mean()
            R /= max(mean_off, 1e-8)
            R = np.clip(R, 0.05, 25.0)
    else:
        if flat_u8 is not None and flat_u8.size > 0:
            valid = flat_u8[flat_u8 < 4]
            counts = np.bincount(valid, minlength=4).astype(np.float64) + 1.0
            pi = counts / counts.sum()
        else:
            pi = np.full(4, 0.25, dtype=np.float64)
        R = np.array([
            [0.0, 1.0, 2.5, 1.0],
            [1.0, 0.0, 1.0, 2.5],
            [2.5, 1.0, 0.0, 1.0],
            [1.0, 2.5, 1.0, 0.0],
        ], dtype=np.float64)

    return build_reversible_spectral(R, pi)


def compute_ml_distance_matrix(
    aln_u8: np.ndarray, S_dim: int, pi: np.ndarray, ev: np.ndarray, U: np.ndarray, Uinv: np.ndarray
) -> np.ndarray:
    """
    Vectorized pairwise ML evolutionary distance matrix D[N x N] under the reversible CTMC
    for BIONJ initialization.
    """
    N, M = aln_u8.shape
    t_grid = np.geomspace(0.005, 4.5, 32)
    logP_grid = np.empty((len(t_grid), S_dim * S_dim), dtype=np.float64)
    for k, t in enumerate(t_grid):
        # Continuous-Gamma(alpha=1) marginal transition matrix prevents long-branch compression
        P = (U * (1.0 / (1.0 - t * ev))[None, :]) @ Uinv
        logP_grid[k] = np.log(np.maximum(P, 1e-12)).ravel()

    D = np.zeros((N, N), dtype=np.float64)
    valid_mask = (aln_u8 < S_dim)
    for i in range(N):
        ai = aln_u8[i]
        vi = valid_mask[i]
        for j in range(i + 1, N):
            mask = vi & valid_mask[j]
            n_v = int(mask.sum())
            if n_v == 0:
                D[i, j] = D[j, i] = 3.5
                continue
            a = ai[mask]
            b = aln_u8[j, mask]
            idx = a.astype(np.int32) * S_dim + b.astype(np.int32)
            cnt = np.bincount(idx, minlength=S_dim * S_dim).astype(np.float64)
            lls = logP_grid @ cnt
            best_k = int(np.argmax(lls))
            t_hat = t_grid[best_k]
            if 0 < best_k < len(t_grid) - 1:
                y0, y1, y2 = lls[best_k - 1], lls[best_k], lls[best_k + 1]
                denom = (y0 - 2.0 * y1 + y2)
                if denom < -1e-9:
                    delta = np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5)
                    lt = np.log(t_grid[best_k]) + delta * (np.log(t_grid[best_k + 1]) - np.log(t_grid[best_k]))
                    t_hat = float(np.exp(lt))
            D[i, j] = D[j, i] = max(1e-5, t_hat)
    return D
