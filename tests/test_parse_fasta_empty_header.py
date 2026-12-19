"""Regression tests for bare '>' and whitespace-only FASTA headers in parse_fasta."""
from __future__ import annotations
from pathlib import Path

from cladon import Cladon, parse_fasta, write_fasta


def test_parse_fasta_bare_header(tmp_path: Path):
    fa = tmp_path / "bare.fa"
    fa.write_text(">\nACGTACGT\n", encoding="utf-8")
    assert parse_fasta(str(fa)) == [("", "ACGTACGT")]


def test_parse_fasta_whitespace_header(tmp_path: Path):
    fa = tmp_path / "ws.fa"
    fa.write_text(">   \t  \nACGT\nTGCA\n", encoding="utf-8")
    assert parse_fasta(str(fa)) == [("", "ACGTTGCA")]


def test_parse_fasta_mixed_bare_and_named_headers(tmp_path: Path):
    fa = tmp_path / "mixed.fa"
    fa.write_text(
        ">\nACGT\n>seq2 description here\nTGCA\n>   \n\n>seq3\nAAAA\n>\n",
        encoding="utf-8",
    )
    assert parse_fasta(str(fa)) == [
        ("", "ACGT"),
        ("seq2", "TGCA"),
        ("", ""),
        ("seq3", "AAAA"),
        ("", ""),
    ]


def test_parse_fasta_empty_header_roundtrip_and_align(tmp_path: Path):
    recs = [("", "ACGTACGTACGT"), ("s2", "ACGTACGAACGT")]
    fa_in = tmp_path / "in.fa"
    write_fasta(str(fa_in), recs)
    loaded = parse_fasta(str(fa_in))
    assert loaded == recs

    cl = Cladon(device="cpp_lite")
    res = cl.align(loaded, alphabet="dna", run_null_calibration=True)
    assert res.names == ["", "s2"]
    assert [s.replace("-", "") for s in res.aligned_seqs] == ["ACGTACGTACGT", "ACGTACGAACGT"]


def test_parse_fasta_multiple_bare_headers_align(tmp_path: Path):
    fa = tmp_path / "two_bare.fa"
    fa.write_text(">\nACGTACGTACGT\n>\nACGTTCGTACGT\n", encoding="utf-8")
    loaded = parse_fasta(str(fa))
    assert loaded == [("", "ACGTACGTACGT"), ("", "ACGTTCGTACGT")]
    cl = Cladon(device="cpp_lite")
    res = cl.align(loaded, alphabet="dna", run_null_calibration=True)
    assert res.names == ["", ""]
    assert [s.replace("-", "") for s in res.aligned_seqs] == ["ACGTACGTACGT", "ACGTTCGTACGT"]
