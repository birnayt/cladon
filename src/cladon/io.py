"""Canonical sequence I/O, SHA-256 deduplication, 64-bit vectorized encoding, ORF detection, and Eulerian decoys."""
from __future__ import annotations
import hashlib
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {c: i for i, c in enumerate(AA_ALPHABET)}
DNA_ALPHABET = "ACGT"
DNA_TO_IDX = {"A": 0, "C": 1, "G": 2, "T": 3, "U": 3}

# Precomputed 256-entry ASCII lookup tables for vectorized C-speed sequence encoding (zero Python char loops!)
_AA_LUT = np.full(256, 20, dtype=np.uint8)
for _ch, _idx in AA_TO_IDX.items():
    _AA_LUT[ord(_ch)] = _idx
    _AA_LUT[ord(_ch.lower())] = _idx

_DNA_LUT = np.full(256, 4, dtype=np.uint8)
for _ch, _idx in DNA_TO_IDX.items():
    _DNA_LUT[ord(_ch)] = _idx
    _DNA_LUT[ord(_ch.lower())] = _idx

# Aligned-matrix lookup tables separating explicit gaps ('-', '.' -> S) from ambiguous/missing characters (-> S + 1)
_AA_ALN_LUT = _AA_LUT.copy()
_AA_ALN_LUT[_AA_ALN_LUT == 20] = 21
_AA_ALN_LUT[ord("-")] = 20
_AA_ALN_LUT[ord(".")] = 20

_DNA_ALN_LUT = _DNA_LUT.copy()
_DNA_ALN_LUT[_DNA_ALN_LUT == 4] = 5
_DNA_ALN_LUT[ord("-")] = 4
_DNA_ALN_LUT[ord(".")] = 4

# Standard 3Di alphabet (matches Foldseek alphabetical ACDEFGHIKLMNPQRSTVWY order)
_3DI_LUT = _AA_LUT


def parse_fasta(path: str) -> List[Tuple[str, str]]:
    records: List[Tuple[str, str]] = []
    cur_name = None
    buf: List[str] = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur_name is not None:
                    records.append((cur_name, "".join(buf)))
                parts = line[1:].strip().split()
                cur_name = parts[0] if parts else ""
                buf = []
            else:
                buf.append(line)
        if cur_name is not None:
            records.append((cur_name, "".join(buf)))
    return records


def write_fasta(path: str, records: Sequence[Tuple[str, str]], wrap: int = 80) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for name, seq in records:
            f.write(f">{name}\n")
            if wrap > 0:
                for i in range(0, len(seq), wrap):
                    f.write(seq[i : i + wrap] + "\n")
            else:
                f.write(seq + "\n")


def detect_alphabet(seqs: Sequence[str]) -> str:
    """Auto-detect 'rna', 'dna', or 'protein' strictly from ungapped sequence composition."""
    tot = 0
    nuc = 0
    n_u = 0
    n_t = 0
    for s in seqs:
        u = s.upper()
        n_skip = u.count("-") + u.count(".") + u.count(" ") + u.count("*") + u.count("?")
        L = len(u) - n_skip
        if L <= 0:
            continue
        tot += L
        ca = u.count("A")
        cc = u.count("C")
        cg = u.count("G")
        ct = u.count("T")
        cu = u.count("U")
        cn = u.count("N")
        nuc += ca + cc + cg + ct + cu + cn
        n_u += cu
        n_t += ct
    if tot == 0:
        return "protein"
    if (nuc / tot) >= 0.90:
        return "rna" if n_u > n_t else "dna"
    return "protein"


def detect_coding_orf(seqs: Sequence[str], alpha: float = 0.01) -> Tuple[bool, int, float]:
    """
    Exact single-sequence non-coding ORF null test across reading frames f in {0, 1, 2}:
    Under an i.i.d. nucleotide null with empirical base frequencies (pA, pC, pG, pT),
    the stop-codon probability per triplet is p_stop = pT*pA*pA + pT*pA*pG + pT*pG*pA.
    The exact probability that a non-coding sequence of m_med internal codons has zero internal
    stop codons in frame f is (1 - p_stop)^m_med; applying a union bound across all 3 frames gives
    p = min(1, 3 * (1 - p_stop)^m_med). Evaluated on a single median-length sequence (n_eff = 1,
    zero phylogenetic sample-size inflation) and requiring >= 90% of sequences to be stop-free in frame f.
    Returns (is_coding, best_frame, p_value).
    """
    cleaned = [s.replace("-", "").replace(".", "").upper().replace("U", "T") for s in seqs]
    uniq = sorted({s for s in cleaned if len(s) >= 60})
    if len(uniq) < 2:
        return False, 0, 1.0

    ca = sum(s.count("A") for s in uniq)
    cc = sum(s.count("C") for s in uniq)
    cg = sum(s.count("G") for s in uniq)
    ct = sum(s.count("T") for s in uniq)
    tot = ca + cc + cg + ct
    if tot < 120:
        return False, 0, 1.0
    pA, pC, pG, pT = ca / tot, cc / tot, cg / tot, ct / tot
    p_stop = pT * pA * pA + pT * pA * pG + pT * pG * pA
    if p_stop <= 1e-4 or p_stop >= 0.5:
        return False, 0, 1.0
    log_1mp = math.log(1.0 - p_stop)
    stops = {"TAA", "TAG", "TGA"}

    best_frame = 0
    best_p = 1.0
    best_frac = 0.0
    for f in (0, 1, 2):
        n_ok = 0
        lens_ok = []
        for s in uniq:
            sub = s[f:]
            nc = len(sub) // 3
            internal = max(0, nc - 1)
            if internal < 20:
                continue
            has_stop = False
            for i in range(internal):
                if sub[3 * i : 3 * i + 3] in stops:
                    has_stop = True
                    break
            if not has_stop:
                n_ok += 1
                lens_ok.append(internal)
        frac = n_ok / len(uniq)
        if frac < 0.90 or not lens_ok:
            continue
        lens_ok.sort()
        m_med = lens_ok[len(lens_ok) // 2]
        p_val = min(1.0, 3.0 * math.exp(m_med * log_1mp))
        if p_val < best_p or (p_val == best_p and frac > best_frac):
            best_p = p_val
            best_frame = f
            best_frac = frac

    return (best_p < alpha and best_frac >= 0.90), best_frame, best_p


@dataclass
class CanonicalDataset:
    alphabet: str                     # 'protein', 'dna', or 'rna'
    orig_names: List[str]
    orig_seqs: List[str]              # ungapped uppercase (canonicalized to T internally for dna/rna)
    unique_seqs: List[str]            # canonically sorted unique ungapped sequences
    unique_names: List[str]           # canonical representative name per unique seq
    unique_hashes: List[bytes]        # SHA-256 digest per unique seq
    orig_to_unique: List[int]         # maps original index -> unique index
    unique_to_origs: List[List[int]]  # maps unique index -> list of original indices (sorted by name)


def canonicalize_sequences(records: Sequence[Tuple[str, str]], alphabet: str = "auto") -> CanonicalDataset:
    orig_names = [r[0] for r in records]
    orig_seqs = [r[1].replace("-", "").replace(".", "").upper() for r in records]
    if alphabet == "auto":
        alphabet = detect_alphabet(orig_seqs)
    if alphabet in ("dna", "rna"):
        orig_seqs = [s.replace("U", "T") for s in orig_seqs]

    groups: Dict[str, List[int]] = {}
    for idx, s in enumerate(orig_seqs):
        groups.setdefault(s, []).append(idx)

    items = []
    for s, idxs in groups.items():
        h = hashlib.sha256(s.encode("ascii", errors="replace")).digest()
        idxs_sorted = sorted(idxs, key=lambda i: (orig_names[i], i))
        items.append((h, len(s), s, idxs_sorted))
    items.sort(key=lambda x: (x[0], x[1], x[2]))

    unique_seqs = [x[2] for x in items]
    unique_hashes = [x[0] for x in items]
    unique_to_origs = [x[3] for x in items]
    unique_names = [orig_names[idxs[0]] for idxs in unique_to_origs]

    orig_to_unique = [0] * len(orig_seqs)
    for uid, idxs in enumerate(unique_to_origs):
        for oi in idxs:
            orig_to_unique[oi] = uid

    return CanonicalDataset(
        alphabet=alphabet,
        orig_names=orig_names,
        orig_seqs=orig_seqs,
        unique_seqs=unique_seqs,
        unique_names=unique_names,
        unique_hashes=unique_hashes,
        orig_to_unique=orig_to_unique,
        unique_to_origs=unique_to_origs,
    )


def encode_flat_uint8(seqs: Sequence[str], alphabet: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Vectorized C-speed sequence encoding into contiguous uint8 array with 64-bit offsets
    (eliminating signed 32-bit overflow past 2.14B residues and O(N*L) Python loops).
    """
    is_nuc = alphabet in ("dna", "rna")
    lut = _DNA_LUT if is_nuc else _AA_LUT
    n = len(seqs)
    offsets = np.zeros(n + 1, dtype=np.int64)
    if n == 0:
        return offsets, np.zeros(0, dtype=np.uint8)
    lens = np.fromiter((len(s) for s in seqs), dtype=np.int64, count=n)
    np.cumsum(lens, out=offsets[1:])
    tot = int(offsets[-1])
    if tot == 0:
        return offsets, np.zeros(0, dtype=np.uint8)
    joined = "".join(seqs).encode("ascii", errors="replace")
    raw = np.frombuffer(joined, dtype=np.uint8)
    flat = np.ascontiguousarray(lut[raw], dtype=np.uint8)
    return offsets, flat


def encode_aligned_matrix_uint8(
    seqs: Sequence[str], alphabet: str, distinguish_ambiguous: bool = False
) -> np.ndarray:
    """Vectorized [N, M] aligned uint8 state encoding (0..S-1 canonical; S=gap; S+1=ambiguous if requested)."""
    N = len(seqs)
    M = len(seqs[0]) if N > 0 else 0
    if N == 0 or M == 0:
        return np.zeros((N, M), dtype=np.uint8)
    is_nuc = alphabet in ("dna", "rna")
    if distinguish_ambiguous:
        lut = _DNA_ALN_LUT if is_nuc else _AA_ALN_LUT
    else:
        lut = _DNA_LUT if is_nuc else _AA_LUT
    joined = "".join(seqs).encode("ascii", errors="replace")
    raw = np.frombuffer(joined, dtype=np.uint8).reshape(N, M)
    return np.ascontiguousarray(lut[raw], dtype=np.uint8)


def encode_struct_3di_flat(
    unique_names: Sequence[str],
    unique_seqs: Sequence[str],
    offsets: np.ndarray,
    struct_3di: Dict[str, str],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build sharp structural 3Di probability rows [tot, 20] + per-sequence mask [N] from
    user-supplied experimental/AlphaFold 3Di sequences (Foldseek 20-letter 3Di alphabet).
    Sequences present in `struct_3di` (matching length) receive sharp 0.99 one-hot rows;
    absent sequences are marked False so the encoder supplies predicted soft 3Di for them.
    """
    N = len(unique_seqs)
    tot = int(offsets[-1])
    q3_override = np.zeros((tot, 20), dtype=np.float32)
    has_override = np.zeros(N, dtype=bool)
    for u, (nm, sq) in enumerate(zip(unique_names, unique_seqs)):
        s3 = struct_3di.get(nm)
        if s3 is None:
            continue
        s3_clean = s3.replace("-", "").replace(".", "").upper()
        if len(s3_clean) != len(sq):
            raise ValueError(
                f"3Di sequence length mismatch for '{nm}': expected {len(sq)}, got {len(s3_clean)}."
            )
        st, en = int(offsets[u]), int(offsets[u + 1])
        idx = _3DI_LUT[np.frombuffer(s3_clean.encode("ascii", errors="replace"), dtype=np.uint8)]
        rows = np.full((en - st, 20), 0.01 / 20.0, dtype=np.float32)
        valid = idx < 20
        rows[valid, idx[valid]] += 0.99
        rows[~valid] = 0.05
        q3_override[st:en] = rows
        has_override[u] = True
    return q3_override, has_override


def diresidue_euler_shuffle(seq: str, seed_bytes: bytes) -> str:
    """
    Deterministic Altschul-Erickson (1985) exact di-residue / dinucleotide-preserving Eulerian shuffle,
    seeded strictly by SHA-256(seq).
    """
    n = len(seq)
    if n <= 3:
        return seq[::-1]
    seed = int.from_bytes(seed_bytes[:8], "little")
    rng = np.random.default_rng(seed)

    adj: Dict[str, List[str]] = {}
    for i in range(n - 1):
        adj.setdefault(seq[i], []).append(seq[i + 1])

    last_char = seq[-1]
    rev_adj: Dict[str, set] = {}
    for u, nbrs in adj.items():
        for v in nbrs:
            rev_adj.setdefault(v, set()).add(u)

    tree_edge: Dict[str, str] = {}
    visited = {last_char}
    queue = [last_char]
    while queue:
        v = queue.pop(0)
        preds = sorted(rev_adj.get(v, ()))
        rng.shuffle(preds)
        for u in preds:
            if u not in visited:
                visited.add(u)
                tree_edge[u] = v
                queue.append(u)

    ordered: Dict[str, List[str]] = {}
    for u, nbrs in adj.items():
        rem = list(nbrs)
        te = tree_edge.get(u)
        if te is not None and te in rem:
            rem.remove(te)
            rng.shuffle(rem)
            rem.append(te)
        else:
            rng.shuffle(rem)
        ordered[u] = rem

    out = [seq[0]]
    cur = seq[0]
    pos = {u: 0 for u in ordered}
    while cur in ordered and pos[cur] < len(ordered[cur]):
        nxt = ordered[cur][pos[cur]]
        pos[cur] += 1
        out.append(nxt)
        cur = nxt
    if len(out) == n:
        return "".join(out)

    rem_edges = {u: list(v) for u, v in adj.items()}
    for u in rem_edges:
        rng.shuffle(rem_edges[u])
    stk = [seq[0]]
    path: List[str] = []
    while stk:
        u = stk[-1]
        if rem_edges.get(u):
            stk.append(rem_edges[u].pop())
        else:
            path.append(stk.pop())
    path.reverse()
    return "".join(path)
