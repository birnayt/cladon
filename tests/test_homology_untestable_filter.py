"""Regression tests for untestable-sequence pre-filtering (<5 canonical residues or homopolymers) in the forward homology test."""
from __future__ import annotations

import numpy as np
import pytest

from cladon import Cladon
import cladon.engine as engine_mod
from cladon.engine import _is_homology_testable, _p_f32, _p_f64, _p_i32, _p_i64, _p_u8
from cladon.evo import build_reversible_dna_gtr
from cladon.io import canonicalize_sequences, encode_flat_uint8

PROT_GLOBINS = [
    ("g1", "VLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHGKKVADALTNAVAHVDDMPNALSALSDLHAHKLRVDPVNFKLLSHCLLVTLAAHLPAEFTPAVHASLDKFLASVSTVLTSKYR"),
    ("g2", "VHLTPEEKSAVTALWGKVNVDEVGGEALGRLLVVYPWTQRFFESFGDLSTPDAVMGNPKVKAHGKKVLGAFSDGLAHLDNLKGTFATLSELHCDKLHVDPENFRLLGNVLVCVLAHHFGKEFTPPVQAAYQKVVAGVANALAHKYH"),
    ("g3", "GLSDGEWQLVLNVWGKVEADIPGHGQEVLIRLFKGHPETLEKFDKFKHLKSEDEMKASEDLKKHGATVLTALGGILKKKGHHEAEIKPLAQSHATKHKIPVKYLEFISECIIQVLQSKHPGDFGADAQGAMNKALELFRKDMASNYKELGFQG"),
    ("g4", "SLFEQLGGQAAVQAVTAQFYANIQADATVATFFNGIDMPNQTNKTAAFLCAALGGPNAWTGRNLKEVHANMGVSNAQFTTVIGHLRSALTGAGVAAALVEQTVAVAETVRGDVVTV"),
]

# Human ubiquitin 76-aa repeat unit (testing genuine multi-copy repeat proteins stay homologous=True)
UBIQUITIN_76 = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"


def test_native_cladon_score_forward_block_null_filters_untestable_directly():
    """Direct ctypes test exercising C++ is_untestable (<5 valid residues or homopolymers) in mode=0 and mode=1."""
    cl = Cladon(device="cpu")
    seqs = [
        "A" * 50,                      # 0: homopolymer -> untestable
        "ANANANANANA",                 # 1: 6 valid A's interleaved with N -> untestable (all_same branch)
        "ACGT",                        # 2: L=4 < 5 -> untestable
        "ACGT" + "N" * 6,              # 3: L=10, n_valid=4 < 5 -> untestable
        "N" * 10,                      # 4: 0 valid residues -> untestable
        "ACGTA",                       # 5: n_valid=5, non-homopolymer -> TESTABLE
        "AAAAC",                       # 6: L=5, mismatch on final residue -> TESTABLE
        "AT" * 25 + "A",               # 7: periodic non-homopolymer -> TESTABLE
        "CAG" * 5,                     # 8: periodic non-homopolymer -> TESTABLE
        "ACGTACGTTGCATGCA",            # 9: normal DNA -> TESTABLE
        "ACGTACGTTGCATGCA",            # 10: normal DNA -> TESTABLE
    ]
    offsets, aa_flat = encode_flat_uint8(seqs, "dna")
    pi_seq, ev_seq, U_seq, Uinv_seq = build_reversible_dna_gtr()
    ctmc = cl.ctmc
    pairs = [
        (0, 9, True),
        (9, 1, True),
        (2, 9, True),
        (3, 9, True),
        (4, 9, True),
        (5, 5, False),
        (6, 6, False),
        (7, 7, False),
        (8, 8, False),
        (9, 10, False),
    ]
    K = len(pairs)
    u_arr = np.ascontiguousarray([p[0] for p in pairs], dtype=np.int32)
    v_arr = np.ascontiguousarray([p[1] for p in pairs], dtype=np.int32)

    # Mode 1: per-pair real vs mean-of-4-derangements
    r_sc = np.full(K, -999.0, dtype=np.float32)
    n_sc = np.full(K, -999.0, dtype=np.float32)
    rc = cl.lib.cladon_score_forward_block_null(
        K, _p_i32(u_arr), _p_i32(v_arr), _p_i64(offsets), _p_u8(aa_flat),
        None, None, None, None, 4,
        _p_f64(pi_seq), _p_f64(ev_seq), _p_f64(U_seq), _p_f64(Uinv_seq),
        _p_f64(ctmc["pi_3di"]), _p_f64(ctmc["ev_3di"]), _p_f64(ctmc["U_3di"]), _p_f64(ctmc["Uinv_3di"]),
        0, cl._RHO_3DI, 1.0, 0.0, 0.0, 0.0,
        0.05, 0.6, 0.01, 0.9, 1,
        _p_f32(r_sc), _p_f32(n_sc), None,
    )
    assert rc == 0
    for idx, (_, _, expect_untestable) in enumerate(pairs):
        if expect_untestable:
            assert r_sc[idx] == 0.0 and n_sc[idx] == 0.0, f"mode=1 pair={idx} expected 0.0, got {r_sc[idx]}, {n_sc[idx]}"
        else:
            assert r_sc[idx] != 0.0, f"mode=1 pair={idx} expected non-zero real score"

    # Mode 0 (all-untestable batch): must return stats4 = [1.0, 0.0, 0.0, 0.0]
    u_unt = np.ascontiguousarray([0, 1, 2, 3, 4], dtype=np.int32)
    v_unt = np.ascontiguousarray([9, 9, 9, 9, 9], dtype=np.int32)
    r_u = np.zeros(len(u_unt), dtype=np.float32)
    stats4 = np.full(4, -999.0, dtype=np.float32)
    rc0 = cl.lib.cladon_score_forward_block_null(
        len(u_unt), _p_i32(u_unt), _p_i32(v_unt), _p_i64(offsets), _p_u8(aa_flat),
        None, None, None, None, 4,
        _p_f64(pi_seq), _p_f64(ev_seq), _p_f64(U_seq), _p_f64(Uinv_seq),
        _p_f64(ctmc["pi_3di"]), _p_f64(ctmc["ev_3di"]), _p_f64(ctmc["U_3di"]), _p_f64(ctmc["Uinv_3di"]),
        0, cl._RHO_3DI, 1.0, 0.0, 0.0, 0.0,
        0.05, 0.6, 0.01, 0.9, 0,
        _p_f32(r_u), None, _p_f32(stats4),
    )
    assert rc0 == 0
    assert stats4.tolist() == [1.0, 0.0, 0.0, 0.0]

    # Mode 0 (mixed untestable + testable batch)
    r_m = np.full(K, -999.0, dtype=np.float32)
    stats_m = np.zeros(4, dtype=np.float32)
    rcm = cl.lib.cladon_score_forward_block_null(
        K, _p_i32(u_arr), _p_i32(v_arr), _p_i64(offsets), _p_u8(aa_flat),
        None, None, None, None, 4,
        _p_f64(pi_seq), _p_f64(ev_seq), _p_f64(U_seq), _p_f64(Uinv_seq),
        _p_f64(ctmc["pi_3di"]), _p_f64(ctmc["ev_3di"]), _p_f64(ctmc["U_3di"]), _p_f64(ctmc["Uinv_3di"]),
        0, cl._RHO_3DI, 1.0, 0.0, 0.0, 0.0,
        0.05, 0.6, 0.01, 0.9, 0,
        _p_f32(r_m), None, _p_f32(stats_m),
    )
    assert rcm == 0
    for idx, (_, _, expect_untestable) in enumerate(pairs):
        if expect_untestable:
            assert r_m[idx] == 0.0, f"mode=0 pair={idx} expected 0.0, got {r_m[idx]}"
        else:
            assert r_m[idx] != 0.0, f"mode=0 pair={idx} expected non-zero real score"


@pytest.mark.parametrize(
    "seq,expected_testable",
    [
        ("", False),
        ("A", False),
        ("AC", False),
        ("ACG", False),
        ("ACGT", False),
        ("ACGTA", True),
        ("ACGTAC", True),
        ("AAAA", False),
        ("AAAAA", False),
        ("AAAAC", True),
        ("ANANA", False),       # L=5, n_valid=3
        ("ACGTN", False),       # L=5, n_valid=4
        ("ACGTNA", True),       # L=6, n_valid=5, distinct
        ("ANANANANANA", False), # L=11, n_valid=6, all A
        ("NNNNNN", False),      # L=6, n_valid=0
        ("ACGTNN", False),      # L=6, n_valid=4
        ("NNNACGTA", True),     # leading ambiguous, n_valid=5, distinct
    ],
)
def test_python_and_cpp_testable_predicate_parity(seq, expected_testable):
    """Verify Python _is_homology_testable and C++ is_untestable agree on every boundary case."""
    cl = Cladon(device="cpu")
    anchor = "ACGTACGTTGCATGCA"
    offsets, aa_flat = encode_flat_uint8([seq, anchor], "dna")
    py_ok = _is_homology_testable(offsets, aa_flat, 0, 4)
    assert py_ok is expected_testable

    pi_seq, ev_seq, U_seq, Uinv_seq = build_reversible_dna_gtr()
    ctmc = cl.ctmc
    u_arr = np.array([0], dtype=np.int32)
    v_arr = np.array([1], dtype=np.int32)
    r_sc = np.full(1, -999.0, dtype=np.float32)
    n_sc = np.full(1, -999.0, dtype=np.float32)
    rc = cl.lib.cladon_score_forward_block_null(
        1, _p_i32(u_arr), _p_i32(v_arr), _p_i64(offsets), _p_u8(aa_flat),
        None, None, None, None, 4,
        _p_f64(pi_seq), _p_f64(ev_seq), _p_f64(U_seq), _p_f64(Uinv_seq),
        _p_f64(ctmc["pi_3di"]), _p_f64(ctmc["ev_3di"]), _p_f64(ctmc["U_3di"]), _p_f64(ctmc["Uinv_3di"]),
        0, cl._RHO_3DI, 1.0, 0.0, 0.0, 0.0,
        0.05, 0.6, 0.01, 0.9, 1,
        _p_f32(r_sc), _p_f32(n_sc), None,
    )
    assert rc == 0
    cpp_ok = bool(r_sc[0] != 0.0)
    assert cpp_ok is py_ok, f"seq={seq!r}: python={py_ok}, cpp={cpp_ok}"


def test_homologous_family_with_short_fragments_or_homopolymers_not_poisoned():
    """Mixing short (<5 valid aa/nt) fragments or homopolymers into a real homologous family must not collapse homology detection."""
    cl = Cladon(device="cpp_lite")

    # Case 1: 4 homologous globins + 4 short fragments (<5 aa) -> crosses k_pairs >= 4 Student-t threshold on main
    recs_frags = PROT_GLOBINS + [("f1", "M"), ("f2", "MK"), ("f3", "VLS"), ("f4", "AGKP")]
    res_frags = cl.align(recs_frags, alphabet="protein", run_null_calibration=True)
    assert res_frags.homologous is True, f"Short fragments poisoned homology test: z={res_frags.homology_z:.3f}, p={res_frags.homology_p:.4f}"

    # Case 2: 4 homologous globins + 4 masked fragments (L >= 5, n_valid < 5)
    recs_amb = PROT_GLOBINS + [("x1", "MKVLXXXXXX"), ("x2", "ACDXXXXX"), ("x3", "VLXXXXXXX"), ("x4", "AXXXXXXX")]
    res_amb = cl.align(recs_amb, alphabet="protein", run_null_calibration=True)
    assert res_amb.homologous is True, f"Masked <5-valid fragments poisoned homology test: z={res_amb.homology_z:.3f}, p={res_amb.homology_p:.4f}"

    # Case 3: 4 homologous globins + 4 homopolymers
    recs_hp = PROT_GLOBINS + [("h1", "A" * 30), ("h2", "G" * 35), ("h3", "L" * 40), ("h4", "S" * 45)]
    res_hp = cl.align(recs_hp, alphabet="protein", run_null_calibration=True)
    assert res_hp.homologous is True, f"Homopolymers poisoned homology test: z={res_hp.homology_z:.3f}, p={res_hp.homology_p:.4f}"

    # Case 4: Short fragment interleaved at index 0 shifts disjoint pairing on main
    recs_front = [("tiny", "M")] + PROT_GLOBINS
    res_front = cl.align(recs_front, alphabet="protein", run_null_calibration=True)
    assert res_front.homologous is True, f"Leading tiny fragment poisoned homology test: z={res_front.homology_z:.3f}, p={res_front.homology_p:.4f}"


def test_single_real_protein_plus_untestable_fragments_does_not_self_pair():
    """Symmetric negative control: a single non-duplicated real protein accompanied only by
    untestable fragments or homopolymers must NOT self-pair and report homologous=True."""
    cl = Cladon(device="cpp_lite")
    recs = [PROT_GLOBINS[0], ("f1", "M"), ("f2", "VLS"), ("x1", "MKVLXXXXXX"), ("h1", "A" * 40), ("h2", "AAAAXXXXXX")]
    res = cl.align(recs, alphabet="protein", run_null_calibration=True)
    assert res.homologous is False
    assert res.homology_p == 1.0
    assert res.homology_z == 0.0


def test_duplicated_real_protein_plus_untestable_fragments_still_homologous():
    """Positive singleton-duplicate control: two identical copies of a real protein plus untestable fragments
    still self-pair (len(testable)==1, len(unique_to_origs[u])>=2) and report homologous=True."""
    cl = Cladon(device="cpp_lite")
    recs = [PROT_GLOBINS[0], ("g1_dup", PROT_GLOBINS[0][1]), ("f1", "M"), ("x1", "MKVLXXXXXX"), ("h1", "A" * 40)]
    res = cl.align(recs, alphabet="protein", run_null_calibration=True)
    assert res.homologous is True
    assert res.homology_p < 0.01


def test_all_untestable_sequences_rejected_cleanly():
    """Families consisting solely of <5 valid-residue fragments or homopolymers return (False, 0.0, 1.0)."""
    cl = Cladon(device="cpp_lite")
    recs = [("f1", "M"), ("f2", "ACDE"), ("x1", "MKVLXXXX"), ("h1", "A" * 30), ("h2", "G" * 30)]
    res = cl.align(recs, alphabet="protein", run_null_calibration=True)
    assert res.homologous is False
    assert res.homology_p == 1.0
    assert res.homology_z == 0.0


def test_early_stop_at_64_testable_sequences_on_100k_input(monkeypatch):
    """_run_forward_homology_test must stop scanning once 64 testable sequences are collected."""
    N = 100_000
    cl = Cladon(device="cpp_lite")
    base_len = 20
    rng = np.random.default_rng(7)
    aa_all = rng.integers(0, 20, size=N * base_len, dtype=np.uint8)
    # Put 500 leading untestable entries (100 homopolymers + 400 masked <5-valid sequences)
    n_prefix_untestable = 500
    for i in range(100):
        aa_all[i * base_len : (i + 1) * base_len] = np.uint8(i % 20)
    for i in range(100, n_prefix_untestable):
        seg = aa_all[i * base_len : (i + 1) * base_len]
        seg[:] = 20  # ambiguous X
        seg[:4] = np.array([0, 1, 2, 3], dtype=np.uint8)
    # Guarantee every sequence after the prefix has at least two distinct residues
    for i in range(n_prefix_untestable, n_prefix_untestable + 100):
        aa_all[i * base_len] = 0
        aa_all[i * base_len + 1] = 1
    offsets = np.arange(N + 1, dtype=np.int64) * base_len
    nonempty_unique = list(range(N))
    ds = canonicalize_sequences([("s0", "ACDEF")], "protein")
    empty_e = np.zeros(0, dtype=np.int32)
    ctmc = cl.ctmc

    calls = 0
    orig_fn = engine_mod._is_homology_testable

    def counting_check(off, aa, u, a_dim):
        nonlocal calls
        calls += 1
        return orig_fn(off, aa, u, a_dim)

    monkeypatch.setattr(engine_mod, "_is_homology_testable", counting_check)

    common_kwargs = dict(
        ds=ds,
        eu=empty_e,
        ev=empty_e,
        offsets=offsets,
        aa_flat=aa_all,
        q3=None,
        zp_f32=None,
        zp_f16=None,
        qp=None,
        is_prot=True,
        A_dim=20,
        D_emb=0,
        pi_seq=ctmc["pi_lg"],
        ev_seq=ctmc["ev_lg"],
        U_seq=ctmc["U_lg"],
        Uinv_seq=ctmc["Uinv_lg"],
        pi_3di=ctmc["pi_3di"],
        ev_3di=ctmc["ev_3di"],
        U_3di=ctmc["U_3di"],
        Uinv_3di=ctmc["Uinv_3di"],
        em_d1=0.05,
        em_e1=0.6,
        em_d2=0.01,
        em_e2=0.9,
    )

    # Case 1: all-testable input -> stops after exactly 64 checks
    res1 = cl._run_forward_homology_test(nonempty_unique=nonempty_unique[n_prefix_untestable:], **common_kwargs)
    assert calls == 64, f"Expected early stop at 64 testable sequences, got {calls} checks"
    assert isinstance(res1[0], bool) and len(res1) == 5 and np.isfinite(res1[1]) and 0.0 <= res1[2] <= 1.0

    # Case 2: 500 untestable entries followed by 99,500 testable sequences -> stops at exactly 564 checks
    calls = 0
    res2 = cl._run_forward_homology_test(nonempty_unique=nonempty_unique, **common_kwargs)
    assert calls == n_prefix_untestable + 64, f"Expected {n_prefix_untestable + 64} checks, got {calls}"
    assert isinstance(res2[0], bool) and len(res2) == 5 and np.isfinite(res2[1]) and 0.0 <= res2[2] <= 1.0


@pytest.mark.parametrize("copies", [4, 5])
def test_genuine_multicopy_ubiquitin_repeat_family_stays_homologous(copies):
    """Distinct homologous multi-copy human ubiquitin chains (4x and 5x 76-aa units) remain homologous=True."""
    cl = Cladon(device="cpp_lite")
    aa = list("ACDEFGHIKLMNPQRSTVWY")
    base = list(UBIQUITIN_76 * copies)
    recs = [("ub0", "".join(base))]
    for i in range(1, 4):
        rng = np.random.default_rng(9100 + copies * 10 + i)
        mut = base.copy()
        for pos in rng.choice(len(mut), size=12, replace=False):
            choices = [c for c in aa if c != mut[int(pos)]]
            mut[int(pos)] = str(choices[int(rng.integers(0, len(choices)))])
        recs.append((f"ub{i}", "".join(mut)))
    res = cl.align(recs, alphabet="protein", run_null_calibration=True)
    assert res.homologous is True, f"{copies}x ubiquitin repeat rejected: z={res.homology_z:.3f}, p={res.homology_p:.5f}"
    assert res.homology_p < 0.01
    assert res.homology_z > 3.0


def test_iid_null_with_short_fragments_smoke():
    """Fixed-seed smoke check at alpha=0.01: random non-homologous sequences mixed with untestable entries remain rejected."""
    cl = Cladon(device="cpp_lite")
    aa = list("ACDEFGHIKLMNPQRSTVWY")
    fps = 0
    for s in range(15):
        rng = np.random.default_rng(8800 + s)
        recs = [(f"r{i}", "".join(rng.choice(aa, size=120))) for i in range(8)]
        recs += [("f1", "M"), ("f2", "AC"), ("x1", "MKVLXXXXXX"), ("h1", "A" * 30)]
        if cl.align(recs, alphabet="protein", run_null_calibration=True).homologous:
            fps += 1
    assert fps <= 1, f"Null FP inflation when mixed with untestable sequences: {fps}/15"
