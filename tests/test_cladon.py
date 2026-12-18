"""Comprehensive mathematical, structural, null-calibration, and CLI tests for CLADON."""
from __future__ import annotations
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np
import pytest

import cladon
from cladon import Cladon, align, infer_tree, align_and_tree, parse_fasta, write_fasta
from cladon.cli import main as cli_main
from cladon.evo import load_ctmc_tables, build_reversible_dna_gtr
from cladon.io import diresidue_euler_shuffle

# Real homologous twilight-zone protein mini-family (4 divergent globin-like sequences)
PROT_FAMILY = [
    ("seqA", "VLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHGKKVADALTNAVAHVDDMPNALSALSDLHAHKLRVDPVNFKLLSHCLLVTLAAHLPAEFTPAVHASLDKFLASVSTVLTSKYR"),
    ("seqB", "VHLTPEEKSAVTALWGKVNVDEVGGEALGRLLVVYPWTQRFFESFGDLSTPDAVMGNPKVKAHGKKVLGAFSDGLAHLDNLKGTFATLSELHCDKLHVDPENFRLLGNVLVCVLAHHFGKEFTPPVQAAYQKVVAGVANALAHKYH"),
    ("seqC", "GLSDGEWQLVLNVWGKVEADIPGHGQEVLIRLFKGHPETLEKFDKFKHLKSEDEMKASEDLKKHGATVLTALGGILKKKGHHEAEIKPLAQSHATKHKIPVKYLEFISECIIQVLQSKHPGDFGADAQGAMNKALELFRKDMASNYKELGFQG"),
    ("seqD", "SLFEQLGGQAAVQAVTAQFYANIQADATVATFFNGIDMPNQTNKTAAFLCAALGGPNAWTGRNLKEVHANMGVSNAQFTTVIGHLRSALTGAGVAAALVEQTVAVAETVRGDVVTV"),
]

# Synthetic coding DNA family (in-frame homologous)
DNA_FAMILY = [
    ("d1", "ATGGCCCTGCTGAAGTTCGGCGACACCTTCGTGGCCGACTTCCTGAAGATGAACGGCACCTTCGAGCTGCTGAAGGACGTGAAGTTCACCGTGGACGGCAAGACCTTCCTG"),
    ("d2", "ATGGCTCTGCTGAAGTTCGGAGATACCTTTGTAGCCGATTTCCTGAAGATGAACGGGACCTTCGAGCTACTGAAGGACGTCAAGTTCACCGTCGACGGGAAAACCTTCCTG"),
    ("d3", "ATGGCACTGCTCAAATTCGGCGACACGTTCGTGGCGGACTTTCTCAAGATGAACGGCTCCTTCGAGCTGCTGAAGGACGTGAAATTCACGGTGGACGGCAAAACGTTTCTG"),
    ("d4", "ATGGCCCTGCTGAAATTTGGTGATACCTTCGTCGCAGACTTCCTGAAAATGAACGGCACCTTCGAACTGCTGAAAGACGTGAAGTTCACTGTGGATGGCAAGACCTTTCTG"),
]

def test_ctmc_reversible_invariants():
    t = load_ctmc_tables()
    for name in ["lg", "3di"]:
        Q, pi, ev, U, Uinv = t[f"Q_{name}"], t[f"pi_{name}"], t[f"ev_{name}"], t[f"U_{name}"], t[f"Uinv_{name}"]
        assert abs(pi.sum() - 1.0) < 1e-12
        assert np.max(np.abs(Q.sum(axis=1))) < 1e-11
        assert np.max(np.abs(pi[:, None] * Q - (pi[:, None] * Q).T)) < 1e-11
        assert abs(-np.sum(pi * np.diag(Q)) - 1.0) < 1e-11
        # Chapman-Kolmogorov P(0.7) reconstruction via spectral decomposition
        P = (U * np.exp(0.7 * ev)[None, :]) @ Uinv
        assert np.max(np.abs(P.sum(axis=1) - 1.0)) < 1e-11
        assert np.min(P) >= -1e-12
    # All 20 observed-structure C20 matrices
    for s in range(20):
        Qs, pis = t["c20_Q"][s], t["c20_pi"][s]
        assert np.max(np.abs(Qs.sum(axis=1))) < 1e-11
        assert np.max(np.abs(pis[:, None] * Qs - (pis[:, None] * Qs).T)) < 1e-11
    # Empirical DNA GTR
    pi_d, ev_d, U_d, Uinv_d = build_reversible_dna_gtr()
    assert abs(pi_d.sum() - 1.0) < 1e-12
    P_d = (U_d * np.exp(0.5 * ev_d)[None, :]) @ Uinv_d
    assert np.max(np.abs(P_d.sum(axis=1) - 1.0)) < 1e-11

def test_diresidue_euler_shuffle_preserves_exact_composition():
    seq = PROT_FAMILY[0][1]
    shuf = diresidue_euler_shuffle(seq, b"\x01\x02\x03\x04\x05\x06\x07\x08" * 4)
    assert len(shuf) == len(seq)
    assert shuf != seq
    assert sorted(shuf) == sorted(seq)
    # Exact 2-mer composition preservation!
    d1 = sorted(seq[i:i+2] for i in range(len(seq) - 1))
    d2 = sorted(shuf[i:i+2] for i in range(len(shuf) - 1))
    assert d1 == d2

def test_exact_permutation_invariance_protein_and_dna():
    cl = Cladon()
    for fam, alpha in [(PROT_FAMILY, "protein"), (DNA_FAMILY, "dna"), (DNA_FAMILY, "codon")]:
        m1, t1 = cl.align_and_tree(fam, alphabet=alpha)
        fam_shuf = list(fam)
        random.Random(12345).shuffle(fam_shuf)
        m2, t2 = cl.align_and_tree(fam_shuf, alphabet=alpha)
        d1 = dict(zip(m1.names, m1.aligned_seqs))
        d2 = dict(zip(m2.names, m2.aligned_seqs))
        assert d1 == d2, f"MSA not permutation-invariant for {alpha}"
        assert t1.newick == t2.newick, f"Tree not byte-identical under permutation for {alpha}"
        assert m1.homologous is True

def test_duplicate_sequence_deduplication_and_reattachment():
    cl = Cladon()
    recs = PROT_FAMILY + [("seqA_copy", PROT_FAMILY[0][1])]
    msa = cl.align(recs, alphabet="protein", run_null_calibration=False)
    assert len(msa.aligned_seqs) == len(recs)
    d = dict(zip(msa.names, msa.aligned_seqs))
    assert d["seqA"] == d["seqA_copy"]
    assert d["seqA"].replace("-", "") == PROT_FAMILY[0][1]

def test_nonhomologous_null_rejection_and_star_polytomy():
    cl = Cladon()
    rng = np.random.default_rng(2026)
    aa = list("ACDEFGHIKLMNPQRSTVWY")
    null_prot = [(f"N{i}", "".join(rng.choice(aa, size=180))) for i in range(12)]
    msa, tree = cl.align_and_tree(null_prot, alphabet="protein")
    assert msa.homologous is False, f"False positive homology on random proteins (Z={msa.homology_z:.2f})"
    assert tree.homologous is False
    assert tree.newick.count("(") == 1, f"Expected collapsed star polytomy, got: {tree.newick}"

    null_dna = [(f"D{i}", "".join(rng.choice(list("ACGT"), size=300))) for i in range(12)]
    msa_d, tree_d = cl.align_and_tree(null_dna, alphabet="dna")
    assert msa_d.homologous is False, f"False positive homology on random DNA (Z={msa_d.homology_z:.2f})"
    assert tree_d.newick.count("(") == 1

def test_dna_and_cpp_lite_do_not_import_optional_encoder():
    # Other tests may already have loaded the encoder, so use a fresh interpreter.
    package_root = Path(cladon.__file__).resolve().parents[1]
    code = f"""
import sys
sys.path.insert(0, sys.argv[1])
import cladon

assert "cladon.encoder" not in sys.modules
cladon.infer_tree({DNA_FAMILY!r}, alphabet="dna")
cladon.align({PROT_FAMILY[:2]!r}, alphabet="protein", device="cpp_lite")
assert "cladon.encoder" not in sys.modules
assert "torch" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code, str(package_root)], check=True)


def test_pure_cpp_lite_cpu_backend_works_without_gpu():
    cl = Cladon(device="cpp_lite")
    msa, tree = cl.align_and_tree(PROT_FAMILY, alphabet="protein")
    assert msa.homologous is True
    assert len(msa.aligned_seqs) == len(PROT_FAMILY)
    assert len({len(s) for s in msa.aligned_seqs}) == 1
    assert tree.newick.endswith(";")

def test_cpu_vs_cuda_parity_when_available():
    try:
        import torch
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")
    except ImportError:
        pytest.skip("PyTorch not installed")
    m_cpu = Cladon(device="cpu").align(PROT_FAMILY, run_null_calibration=False)
    m_gpu = Cladon(device="cuda").align(PROT_FAMILY, run_null_calibration=False)
    assert m_cpu.aligned_seqs == m_gpu.aligned_seqs

def test_cli_end_to_end():
    with tempfile.TemporaryDirectory() as td:
        inp = os.path.join(td, "in.fa")
        aln_out = os.path.join(td, "aln.fa")
        tr_out = os.path.join(td, "tree.nwk")
        write_fasta(inp, PROT_FAMILY)
        assert cli_main(["run", inp, "--aln-out", aln_out, "--tree-out", tr_out]) == 0
        out_recs = parse_fasta(aln_out)
        assert len(out_recs) == len(PROT_FAMILY)
        assert len({len(s) for _, s in out_recs}) == 1
        assert open(tr_out).read().strip().endswith(";")


def test_empty_and_gap_only_sequences_no_crash():
    cl = Cladon(device="cpp_lite")
    r1 = cl.align([("a", ""), ("b", "ACDEFGHIKLMNVA")], alphabet="protein", run_null_calibration=False)
    assert len(r1.aligned_seqs) == 2
    assert r1.aligned_seqs[0] == "-" * len(r1.aligned_seqs[1])
    assert r1.aligned_seqs[1].replace("-", "") == "ACDEFGHIKLMNVA"
    r2 = cl.align([("a", "---"), ("b", "ACDEFGHIKLMNVA")], alphabet="protein", run_null_calibration=False)
    assert len(r2.aligned_seqs) == 2

def test_top_level_align_forwards_all_kwargs_and_rejects_unknown():
    r_cod = align(DNA_FAMILY, alphabet="codon", run_null_calibration=False)
    assert r_cod.stats.get("mode") == "codon"
    assert r_cod.homologous is None
    assert np.isnan(r_cod.homology_z) and np.isnan(r_cod.homology_p)
    with pytest.raises(TypeError):
        align(DNA_FAMILY, nonexistent_flag=True)

def test_infer_tree_rejects_unaligned_ragged_input():
    cl = Cladon()
    with pytest.raises(ValueError, match="equal length"):
        cl.infer_tree([("s1", "ACDEFGHIKLMNPQRSTVWY"), ("s2", "ACDE"), ("s3", "ACDEFGHIKLMN")])

def test_null_calibration_decoupled_from_alignment_columns():
    cl = Cladon()
    r_on  = cl.align(PROT_FAMILY, run_null_calibration=True)
    r_off = cl.align(PROT_FAMILY, run_null_calibration=False)
    assert r_on.aligned_seqs == r_off.aligned_seqs
    assert r_on.homologous is True
    assert r_off.homologous is None
    assert np.isnan(r_off.homology_z) and np.isnan(r_off.homology_p)

def test_small_n2_random_pair_rejected():
    cl = Cladon()
    rng = np.random.default_rng(777)
    aa = list("ACDEFGHIKLMNPQRSTVWY")
    pair = [("r1", "".join(rng.choice(aa, size=180))), ("r2", "".join(rng.choice(aa, size=180)))]
    r = cl.align(pair, alphabet="protein", run_null_calibration=True)
    assert r.homologous is False, f"False positive on N=2 random pair (Z={r.homology_z:.2f}, p={r.homology_p:.4f})"

def test_c20_model_with_ambiguity_letters_and_newick_special_chars():
    cl = Cladon()
    aln = [
        ("sp 1:a(b)", "ACDXFGHIK-LMNPQR"),
        ("sp 2:c,d",  "ACDEFGHIK-LMNPQR"),
        ("sp_3",      "ACDEFGHIKXLMNPQR"),
        ("sp_4",      "ACDEFGHIK-LMNPKR"),
    ]
    tr = cl.infer_tree(aln, alphabet="protein", use_c20_model=True)
    assert tr.stats["used_c20"] == 1
    assert "'sp 1:a(b)'" in tr.newick
    assert "'sp 2:c,d'" in tr.newick


def test_identical_sequences_finite_homology_and_homopolymer_rejected():
    cl = Cladon()
    seq = "MKTLLLTLVVVTIVCLDLGYTKAEKLFQSLDNGYTVQKLAAEDVKQVLN"
    res = cl.align([(f"dup_{i}", seq) for i in range(5)], run_null_calibration=True)
    assert res.homologous is True
    assert np.isfinite(res.homology_z) and res.homology_z > 3.0
    assert np.isfinite(res.homology_p) and res.homology_p < 0.01
    # Identical DNA & RNA duplicates also produce finite homology statistics
    rna_seq = DNA_FAMILY[0][1].replace("T", "U")
    res_rna = cl.align([("r1", rna_seq), ("r2", rna_seq)], run_null_calibration=True)
    assert res_rna.alphabet == "rna"
    assert res_rna.homologous is True
    assert np.isfinite(res_rna.homology_z) and np.isfinite(res_rna.homology_p)
    # Zero-complexity identical homopolymers must NOT trigger false positive homology!
    res_poly = cl.align([("p1", "A" * 40), ("p2", "A" * 40)], alphabet="protein", run_null_calibration=True)
    assert res_poly.homologous is False
    assert np.isfinite(res_poly.homology_z) and np.isfinite(res_poly.homology_p)

def test_rna_alphabet_preserved_without_u_to_t_mutation():
    cl = Cladon()
    rna_recs = [("r1", "AUGCGUAUGCUAUGCUAGCU"), ("r2", "AUGCGCAUGCUUUGCUAGCU"), ("r3", "AUGCGUAUGCUUUGCUAGCU")]
    msa, tree = cl.align_and_tree(rna_recs, alphabet="auto")
    assert msa.alphabet == "rna"
    for aln_s, (_, orig_s) in zip(msa.aligned_seqs, rna_recs):
        assert "U" in aln_s and "T" not in aln_s
        assert aln_s.replace("-", "") == orig_s
    assert tree.newick.endswith(";")
    # Codon mode on RNA coding input also preserves U cleanly
    rna_cod = cl.align([("c1", "AUGGCCCUGCUGAAGUUC"), ("c2", "AUGGCUCUGCUGAAGUUC")], alphabet="codon", run_null_calibration=False)
    assert rna_cod.alphabet == "rna"
    assert "U" in rna_cod.aligned_seqs[0] and "T" not in rna_cod.aligned_seqs[0]


def test_rna_and_dna_exact_equivalence_with_u_preserved():
    cl = Cladon()
    dna_recs = list(DNA_FAMILY)
    rna_recs = [(nm, sq.replace("T", "U")) for nm, sq in dna_recs]
    m_dna, t_dna = cl.align_and_tree(dna_recs, alphabet="auto")
    m_rna, t_rna = cl.align_and_tree(rna_recs, alphabet="auto")
    assert m_dna.alphabet == "dna" and m_rna.alphabet == "rna"
    assert m_rna.aligned_seqs == [s.replace("T", "U") for s in m_dna.aligned_seqs]
    assert m_rna.homologous == m_dna.homologous
    assert abs(m_rna.homology_z - m_dna.homology_z) < 1e-6
    assert t_rna.newick == t_dna.newick
    # Codon mode also exact equivalence
    mc_dna, tc_dna = cl.align_and_tree(dna_recs, alphabet="codon")
    mc_rna, tc_rna = cl.align_and_tree(rna_recs, alphabet="codon")
    assert mc_dna.alphabet == "dna" and mc_rna.alphabet == "rna"
    assert mc_rna.aligned_seqs == [s.replace("T", "U") for s in mc_dna.aligned_seqs]
    assert tc_rna.newick == tc_dna.newick


def test_int64_offsets_and_bounded_recursive_voronoi_spanner():
    from cladon.io import encode_flat_uint8
    from cladon.engine import _build_canonical_spanner
    off, flat = encode_flat_uint8(["ACDEFG", "GHIKLM"], "protein")
    assert off.dtype == np.int64 and int(off[-1]) == 12
    # Skewed N=3,200 (85% in one tight cluster): bounded recursive Voronoi stays fast & connected!
    rng = np.random.default_rng(123)
    base = rng.standard_normal(32).astype(np.float32); base /= np.linalg.norm(base)
    X = np.vstack([
        base + 0.05 * rng.standard_normal((2700, 32)).astype(np.float32),
        rng.standard_normal((500, 32)).astype(np.float32),
    ])
    X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
    eu, ev, mode = _build_canonical_spanner(X)
    assert mode == "megascale_voronoi" and len(eu) > 3200


def test_auto_orf_codon_detection_and_noncoding_rejection():
    from cladon.io import detect_coding_orf
    # Realistic 333-nt (111-codon) stop-free coding family triggers automatic codon alignment; random DNA does NOT!
    coding_fam = [(nm, sq * 6) for nm, sq in DNA_FAMILY]
    ok, fr, pv = detect_coding_orf([s for _, s in coding_fam])
    assert ok is True and fr == 0 and pv < 0.01
    cl = Cladon()
    r_auto = cl.align(coding_fam, alphabet="auto", run_null_calibration=False)
    assert r_auto.stats.get("mode") == "codon_auto"
    rng = np.random.default_rng(999)
    rand_dna = [(f"n{i}", "".join(rng.choice(list("ACGT"), size=300))) for i in range(6)]
    ok_r, _, _ = detect_coding_orf([s for _, s in rand_dna])
    assert ok_r is False


def test_direct_3di_structure_input_and_length_validation():
    cl = Cladon()
    # Provide valid 3Di strings matching PROT_FAMILY lengths
    s3_map = {nm: "D" * len(sq) for nm, sq in PROT_FAMILY}
    r = cl.align(PROT_FAMILY, alphabet="protein", struct_3di=s3_map, run_null_calibration=False)
    assert r.stats["used_direct_3di"] == len(PROT_FAMILY)
    assert len(r.aligned_seqs) == len(PROT_FAMILY)
    # Length mismatch must raise ValueError cleanly
    bad_map = {PROT_FAMILY[0][0]: "DDD"}
    with pytest.raises(ValueError, match="3Di sequence length mismatch"):
        cl.align(PROT_FAMILY, alphabet="protein", struct_3di=bad_map, run_null_calibration=False)


def test_incremental_add_to_alignment_and_cli_add():
    from cladon import add_to_alignment
    cl = Cladon()
    base = cl.align(PROT_FAMILY[:3], alphabet="protein", run_null_calibration=False)
    added = add_to_alignment(base, PROT_FAMILY[3:])
    assert len(added.names) == len(PROT_FAMILY)
    assert len({len(s) for s in added.aligned_seqs}) == 1
    assert added.stats["mode"] == "add" and added.stats["n_added"] == 1
    # Ungapped content of every sequence is preserved identically!
    for (nm, raw_s), aln_s in zip(PROT_FAMILY, added.aligned_seqs):
        assert aln_s.replace("-", "") == raw_s
    # CLI `cladon add` end-to-end
    with tempfile.TemporaryDirectory() as td:
        ex_p = os.path.join(td, "ex.fa"); base.to_fasta(ex_p)
        nw_p = os.path.join(td, "nw.fa"); write_fasta(nw_p, PROT_FAMILY[3:])
        out_p = os.path.join(td, "out.fa")
        assert cli_main(["add", ex_p, nw_p, "-o", out_p]) == 0
        recs_out = parse_fasta(out_p)
        assert len(recs_out) == len(PROT_FAMILY)


def test_bic_protein_model_selection_records_valid_model():
    cl = Cladon()
    msa = cl.align(PROT_FAMILY, alphabet="protein", run_null_calibration=False)
    tr = cl.infer_tree(msa)
    assert tr.stats["selected_model"] in {"LG", "LG+F", "WAG", "WAG+F", "JTT", "JTT+F", "Q.pfam", "Q.pfam+F"}
    assert tr.newick.endswith(";")


def test_spr_identical_leaves_no_clv_crash():
    # Regression test for leaf-sourced edge flip during SPR sweep (identical distant leaves)
    cl = Cladon()
    seqs = [
        ("t0", "ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT"),
        ("t1", "CGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTA"),
        ("t2", "GTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTAC"),
        ("t3", "TACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACG"),
        ("t4", "CCGTACGTCCGTACGTCCGTACGTCCGTACGTCCGTACGTCCGTACGTCCGTACGTCCGT"),
        ("t5", "ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT"),
    ]
    tr = cl.infer_tree(seqs, alphabet="dna")
    assert tr.newick.endswith(";") and np.isfinite(tr.loglik)


def test_long_unequal_length_banded_prefix_recall():
    # Regression test for banded Pair-HMM on long unequal-length DNA pairs (prefix 3,000 vs 6,000 nt)
    rng = np.random.default_rng(3)
    s = "".join(rng.choice(list("ACGT"), size=6000))
    m = Cladon(device="cpu").align([("full", s), ("frag", s[:3000])], alphabet="dna", run_null_calibration=False)
    d = dict(zip(m.names, m.aligned_seqs))
    i = j = ok = 0
    for x, y in zip(d["full"], d["frag"]):
        if x != "-" and y != "-" and i == j:
            ok += 1
        if x != "-": i += 1
        if y != "-": j += 1
    assert ok / 3000.0 > 0.99


def test_large_n_substitution_only_no_overgapping():
    # Regression test for megascale profile-profile merge (zero over-gapping on substitution-only families)
    rng = np.random.default_rng(5)
    A = np.array(list("ACGT"))
    anc = rng.choice(A, 120)
    recs = []
    for k in range(1050):
        a = anc.copy()
        mask = rng.random(a.size) < 0.08
        a[mask] = rng.choice(A, int(mask.sum()))
        recs.append((f"s{k}", "".join(a)))
    m = Cladon(device="cpu").align(recs, alphabet="dna", run_null_calibration=False)
    assert m.stats["scaling_path"] == "megascale_voronoi"
    assert m.stats["n_cols"] <= 125


def test_lazy_torch_import_for_dna_process():
    # Ensure importing cladon and running DNA alignment does not eagerly import PyTorch
    import subprocess, sys
    code = (
        "import sys, cladon; "
        "assert 'torch' not in sys.modules; "
        "r = cladon.Cladon(device='cpu').align([('a','ACGTACGTACGTACGT'),('b','ACGTACGTACGTACGT')], alphabet='dna', run_null_calibration=False); "
        "assert 'torch' not in sys.modules and len(r.aligned_seqs) == 2"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


def test_forward_block_null_homopolymers_and_multiseed_iid_calibration():
    cl_lite = Cladon(device="cpp_lite")
    # Zero-entropy homopolymers across protein, DNA, and RNA must all be rejected cleanly
    for recs, alpha in [
        ([("a", "C" * 50), ("b", "C" * 50)], "protein"),
        ([("a", "G" * 60), ("b", "G" * 60)], "dna"),
        ([("a", "U" * 60), ("b", "U" * 60)], "rna"),
    ]:
        r = cl_lite.align(recs, alphabet=alpha, run_null_calibration=True)
        assert r.homologous is False and np.isfinite(r.homology_p)

    # Multi-seed i.i.d. random protein null canary across N=6 (mode 0), N=16, and N=40 (past N=36 boundary)
    # on both the fallback C++ encoder and (when PyTorch is installed) the bundled pLM encoder.
    # Binomial bound: P(X >= 3 | n=15, p=0.01) = 4.2e-4.
    aa = list("ACDEFGHIKLMNPQRSTVWY")
    def _check_encoder(cl_obj, n_taxa, n_trials, seed_base, L=120):
        fps = 0
        for s in range(n_trials):
            rng = np.random.default_rng(seed_base + s)
            recs = [(f"r{i}", "".join(rng.choice(aa, size=L))) for i in range(n_taxa)]
            r = cl_obj.align(recs, alphabet="protein", run_null_calibration=True)
            if r.homologous:
                fps += 1
        assert fps <= 2, f"Null FP inflation at N={n_taxa}: {fps}/{n_trials} at alpha=0.01"

    _check_encoder(cl_lite, 6, 15, 5100)
    _check_encoder(cl_lite, 16, 15, 5200)
    _check_encoder(cl_lite, 40, 10, 5300)
    try:
        import torch  # noqa: F401
        cl_plm = Cladon(device="auto")
        assert cl_plm.align([("a", "C" * 50), ("b", "C" * 50)], alphabet="protein", run_null_calibration=True).homologous is False
        _check_encoder(cl_plm, 16, 10, 5400)
        _check_encoder(cl_plm, 40, 10, 5500)
    except ImportError:
        pass


def test_megascale_hub_frame_protein_preserves_sequences():
    cl = Cladon(device="cpp_lite")
    rng = np.random.default_rng(105)
    base = list("VLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHGKKVADALTNAVAH")
    aa = np.array(list("ACDEFGHIKLMNPQRSTVWY"))
    recs = []
    for k in range(1020):
        arr = np.array(base)
        mask = rng.random(len(arr)) < 0.12
        arr[mask] = rng.choice(aa, int(mask.sum()))
        recs.append((f"p{k}", "".join(arr)))
    m = cl.align(recs, alphabet="protein", run_null_calibration=False)
    assert m.stats["scaling_path"] == "megascale_voronoi"
    assert len(m.aligned_seqs) == 1020
    assert len({len(s) for s in m.aligned_seqs}) == 1
    assert m.aligned_seqs[0].replace("-", "") == recs[0][1]


def test_gtr_em_and_streaming_compressed_indels_phylo():
    cl = Cladon(device="cpu")
    # 8-taxon gapped DNA alignment exercises streaming O(M) run-length indel compression & Hobolth-Jensen GTR EM
    aln = [
        ("t0", "ATGGCCCTGCTGAAGTTCGG---ACCTTCGTGGCCGACTTCCTGAAGATGAACGGCACCTTCGAGCTGCTG"),
        ("t1", "ATGGCCCTGCTGAAGTTCGG---ACCTTCGTGGCCGATTTCCTGAAGATGAACGGCACCTTCGAGCTGCTG"),
        ("t2", "ATGGCTCTGCTGAAGTTCGGAGATACCTTTGTAGCCGATTTCCTGAAGATGAACGGGACCTTCGAGCTACT"),
        ("t3", "ATGGCTCTGCTGAAGTTCGGAGATACCTTTGTAGCCGATTTCCTGAAGATGAACGGGACCTTCGAGCTGCT"),
        ("t4", "ATGGCACTGCTCAAATTCGGCGACACGTTCGTGGCGG---TTTCTCAAGATGAACGGCTCCTTCGAGCTGC"),
        ("t5", "ATGGCACTGCTCAAATTCGGCGACACGTTCGTGGCGG---TTTCTCAAGATGAACGGCTCCTTCGAGCTGG"),
        ("t6", "ATGGCCCTGCTGAAATTTGGTGATACCTTCGTCGCAGACTTCCTGAAAATGAACGGCACCTTCGAACTGCT"),
        ("t7", "ATGGCCCTGCTGAAATTTGGTGATACCTTCGTCGCAGACTTCCTGAAAATGAACGGCACCTTCGAACTGCC"),
    ]
    tr = cl.infer_tree(aln, alphabet="dna", use_indel_model=True)
    assert tr.stats["selected_model"] == "GTR"
    assert tr.stats["used_indel"] == 1
    assert np.isfinite(tr.loglik) and tr.newick.endswith(";")


def test_short_ml_distances_resolved_below_0005():
    # Regression test for short evolutionary distances (< 0.005) before BIONJ (DNA JC & protein LG)
    from cladon.evo import build_reversible_spectral, compute_ml_distance_matrix, load_ctmc_tables
    R_jc = np.ones((4, 4), dtype=np.float64) - np.eye(4, dtype=np.float64)
    pi, ev, U, Uinv = build_reversible_spectral(R_jc, np.full(4, 0.25, dtype=np.float64))
    rng = np.random.default_rng(42)
    base = rng.integers(0, 4, size=10000, dtype=np.uint8)
    def mut_k(b, k, S):
        x = b.copy()
        if k > 0:
            pos = rng.choice(len(b), size=k, replace=False)
            x[pos] = (x[pos] + 1) % S
        return x
    aln = np.vstack([base, mut_k(base, 0, 4), mut_k(base, 1, 4), mut_k(base, 10, 4), mut_k(base, 30, 4)])
    D = compute_ml_distance_matrix(aln, 4, pi, ev, U, Uinv)
    assert D[0, 1] <= 2e-5
    assert 0.00008 < D[0, 2] < 0.00012
    assert 0.00090 < D[0, 3] < 0.00110
    assert 0.00280 < D[0, 4] < 0.00320
    assert D[0, 1] < D[0, 2] < D[0, 3] < D[0, 4]

    tab = load_ctmc_tables()
    base_p = rng.integers(0, 20, size=10000, dtype=np.uint8)
    aln_p = np.vstack([base_p, base_p.copy(), mut_k(base_p, 10, 20), mut_k(base_p, 30, 20)])
    Dp = compute_ml_distance_matrix(aln_p, 20, tab["pi_lg"], tab["ev_lg"], tab["U_lg"], tab["Uinv_lg"])
    assert Dp[0, 1] <= 2e-5
    assert Dp[0, 1] < Dp[0, 2] < Dp[0, 3] < 0.004


def test_closely_related_dna_tree_preserves_short_branches_and_topology():
    # Regression test: identical and closely related DNA alignments preserve short branch lengths and topology
    import re
    rng = np.random.default_rng(7)
    A = np.array(list("ACGT"))
    def evolve(seq, t):
        out = seq.copy()
        p = 0.75 * (1.0 - np.exp(-4.0 * t / 3.0))
        m = rng.random(len(out)) < p
        out[m] = (out[m] + rng.integers(1, 4, size=int(m.sum()))) % 4
        return out
    cl = Cladon(device="cpu")
    root = rng.integers(0, 4, size=10000, dtype=np.uint8)
    s0 = "".join(A[root])
    # N=2 identical pair must not inflate to 0.005 total branch length
    tr2 = cl.infer_tree([("a", s0), ("b", s0)], alphabet="dna")
    bls2 = [float(x) for x in re.findall(r":([0-9.]+)", tr2.newick)]
    assert sum(bls2) < 5e-5

    # N=4 with identical sisters (t0 == t1) and short terminals (0.0002)
    n1 = evolve(root, 0.0010)
    n2 = evolve(root, 0.0010)
    seqs4 = [
        ("t0", "".join(A[n1])),
        ("t1", "".join(A[n1])),
        ("t2", "".join(A[evolve(n2, 0.0002)])),
        ("t3", "".join(A[evolve(n2, 0.0002)])),
    ]
    tr4 = cl.infer_tree(seqs4, alphabet="dna")
    m_t0 = re.search(r"t0:([0-9.]+)", tr4.newick)
    m_t1 = re.search(r"t1:([0-9.]+)", tr4.newick)
    assert m_t0 and m_t1 and float(m_t0.group(1)) <= 2e-5 and float(m_t1.group(1)) <= 2e-5
