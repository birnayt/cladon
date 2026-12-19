# Changelog

All notable changes to CLADON. Benchmarks are in the [README](README.md).

## v1.2.2 — 2026-12-19

- Separated explicit alignment gaps (`-`, `.` -> `S`) from ambiguous/missing characters (`N`, `X`, `?`, IUPAC -> `S + 1`) so indel CTMC scoring treats sequencing-dropout masks as missing rather than biological deletions (#3, @birnayt).
- Filtered untestable sequences (`< 5` canonical residues or homopolymers) before disjoint homology pairing with a 64-sequence early stop and exact Python/C++ `is_untestable` parity (#4, @birnayt).

## v1.2.1 — 2026-12-18

- Extended `compute_ml_distance_matrix` log-grid to `geomspace(1e-5, 4.5, 64)` (and log guard `1e-12 -> 1e-15`) so distinct short DNA and protein distances below `0.005` are resolved before BIONJ (#2, @Ruheng-W).
- Replaced fixed `-0.01` downward trust bound and `1e-5` stop check in 1D branch optimization (`eval_edge_opt_bl`, `optimize_branch`, `spr_sweep`) with scale-relative `-0.75 * t` and `min(1e-5, 0.05 * t)` (#2).

## v1.2.0 — 2026-12-17

- **Calibrated divergence mixture and cached edge channels.** Cached divergence-independent bidirectional embedding (EBA) and PSSM matrices once per edge (capped at 256 MB across EM edges) and weighted two-scale Pair-HMM posteriors by Karlin-Altschul-scaled `logZ(t)` instead of per-residue `exp_score_per_res / beta_ka`. Cached long-pair k-mer anchor envelopes once per edge, fixed reversed-sequence anchoring, and prevented double-counting clipped EM transitions on band retries.
- **Associative hub-frame consistency and lazy seriation.** For alignments with N > 1,000 sequences, aligned up to 64 canonical farthest-point Voronoi hubs into a consensus frame and projected every sequence associatively into that frame with balanced guide-tree weights at all N and shift-invariant exponential-tilt centering on fallback merges. Made isotonic seriation lazy (and banded megascale merges on weighted hub-column indices), cutting 30,000-nt viral genome peak RAM from 0.949 GB to 0.172 GB and lifting synthetic large-N core SP/TC substantially.
- **Phylogeny upgrades.** Moved BIC protein model selection ahead of BME-SPR refinement, switched BME column selection from top-Gini (most saturated) to Gini-quantile-stratified parsimony-informative columns, replaced global variance subtraction with exact site-wise Euclidean profile distance and continuous-Gamma spectral CTMC distance inversion, replaced Yang-median with Yang-mean discrete Gamma rates, added continuous-Gamma(alpha=1) BIONJ distance initialization (raising 32-taxon dev LG recovery from 57/80 to 79/80), added Hobolth-Jensen (2005) spectral-integral EM with branch-length rescaling for DNA GTR, replaced the O(N·M) indel run-length table with streaming O(M) accumulation plus pattern compression (including all-present sites), saved/restored the two local edge CLVs on rejected NNI swaps, widened SPR screening to -15.0, fixed HAC column inclusion to >= 0.1, and added stack-allocated CAT8 (R = 1) for protein trees with N > 2,000 (10,000-taxon peak RAM 1.118 GB -> 0.583 GB, nRF 0.0915 -> 0.0892).
- **Orientation-preserving forward homology test.** Reused already-encoded forward features (zero extra encoder passes) on residue-level channels (sequence, 3Di, PSSM; omitting the contextual embedding channel whose local correlations break block-permutation exchangeability), with pLM terminal trimming, 2D non-constant degree-3 Legendre score-matrix detrending, canonical SHA-256-ordered disjoint pairing (removing k-NN selection bias past N = 36), and B = 5 forward block permutations.
- **Deferred optional encoder import.** Deferred `from .encoder import encode_proteins_esm35` inside `Cladon._encode_proteins()` so DNA and `cpp_lite` runs do not import `cladon.encoder` or `torch` (preserving PR #1).

## v1.1.0 — 2026-12-15

- **Production scaling.** Added 64-bit sequence offsets, memory-mapped FP16 embeddings for corpora over 500,000 residues, bounded recursive Voronoi spanner partitioning, lazy leaf profiles, adaptive banded checkpointed Pair-HMM DP, and lean uint8-tip / FP32 internal CLVs for large trees.
- **Direct 3Di input, incremental `--add`, and auto-ORF codon mode.** Added `struct_3di` support, `add_to_alignment()` / `cladon add`, and automatic non-coding ORF detection for `alphabet="auto"` nucleotide inputs.
- **Phylogeny model selection.** Added BIC selection over LG, WAG, JTT, and Q.pfam (with and without +F), plus telescoping CTMC-similarity BME-NNI/SPR for N > 128.

## v1.0.1 — 2026-12-15

- **Precompiled wheels.** Universal `py3-none` platform wheels for Linux (x86_64, aarch64) and macOS (arm64, x86_64) bundle the multi-core C++20 library, so `pip install cladon` needs no compiler.
- **Identical-sequence inputs.** Sets of identical sequences no longer produce a NaN homology result; they go through the same dual internal-decoy Student-t test (self-pair vs 12 salted shuffles plus reversal).
- **RNA alphabet.** `U` is preserved in RNA input and output, with results matching the equivalent DNA input.
- **Accuracy unchanged.** BAliBASE 3 RV11 stays bit-identical at 0.8037 SP / 0.5807 TC.

## v1.0.0

First release: structure-aware multiple sequence alignment and maximum-likelihood tree inference in one C++20/OpenMP engine with the `CladonESM35` encoder.

- +11.8 pp SP / +14.6 pp TC over MUSCLE 5.3 on BAliBASE 3 RV11, and +14.7 / +17.6 pp on held-out SABRE (+16.0 / +18.4 pp on its sequence-disjoint families).
- Trees 15–40× faster than single-threaded IQ-TREE 3.1.4 on protein data.
- 10,000-sequence protein MSA in 46.57s.
- Byte-identical output under any input sequence order.
