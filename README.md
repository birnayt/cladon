# CLADON

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/cladon/blob/main/paper/CLADON.pdf)

https://github.com/user-attachments/assets/2bd02964-117f-47a2-b043-2f38fe0b4f7a

**Structure-aware multiple sequence alignment and maximum-likelihood phylogenetic tree inference with no dataset-specific tuning.**

*Current release: v1.2.0 (tables below report v1.2.0 where re-measured; embedded figures and the paper PDF are unchanged from v1.0/v1.1.0).*

CLADON aligns protein, DNA, RNA and coding sequences and infers maximum-likelihood trees in one C++20/OpenMP engine, with optional PyTorch CUDA acceleration.

For proteins it combines amino-acid substitutions (LG), predicted 3Di structural states, evolutionary profiles and protein-language-model embeddings from a bundled 33.5M-parameter encoder (`CladonESM35`). A Pair-HMM, consistency diffusion and tree-guided refinement turn these signals into one alignment.

- **Twilight-zone alignment:** 0.8012 SP / 0.5804 TC on BAliBASE 3 RV11 (< 20% identity), 0.8588 / 0.7478 on HOMSTRAD, 0.7492 / 0.5769 on held-out SABRE, 0.9342 / 0.8657 on OXBench, and 0.9014 / 0.7683 on BAliBASE-DNA (`auto`).
- **Large-N scaling:** associative hub-frame consistency lifts synthetic N = 2,000 `BB11005` core SP from 0.2740 to 0.6814 (TC 0.2955) and N = 5,000 `BB11030` from 0.2890 to 0.8935 (TC 0.7536) at roughly 2× the speed; lazy seriation cuts 30,000-nt viral genome peak RAM from 0.949 GB to 0.172 GB (5.5× less).
- **Large trees:** spectral-inverse CTMC profile distances, BIC-before-BME selection, and stack-allocated CAT8 (R = 1) bring 10,000-taxon protein tree peak RAM from 1.118 GB to 0.583 GB (1.92× less) and nRF from 0.0915 to 0.0892 in 111.8 s.
- **Calibrated forward homology test:** reuses already-encoded forward residue-level features (zero extra encoder passes) with 2D Legendre positional detrending and canonical SHA-256-ordered pairing, yielding 1/100 (1.0%) false positives on out-of-sample i.i.d. random proteins with `cpp_lite` and 2/80 (2.5%) with `CladonESM35` at α = 0.01.
- **Direct 3Di input and incremental `--add`:** accepts experimental or AlphaFold Foldseek 3Di strings via `struct_3di` and adds new sequences onto existing alignments without altering existing column homology.
- **Order-invariant:** byte-identical alignments and Newick trees regardless of input FASTA order.

## Install and quick start

```bash
pip install "cladon[plm]"   # full CladonESM35 structural-pLM encoder (CPU or CUDA)
# or: pip install cladon    # minimal pure-CPU install (numpy only, uses cpp_lite fallback)
# Optional: rebuild with -march=native for this CPU (wheels bundle a precompiled multi-core library)
# cladon build-native
```

```python
from cladon import align, add_to_alignment, infer_tree, align_and_tree

# Joint structure-aware MSA + ML phylogenetic tree (protein, DNA, RNA, or auto-detected coding)
msa, tree = align_and_tree("family.fasta")
print(f"Homologous: {msa.homologous} (z={msa.homology_z:.2f}, p={msa.homology_p:.2e})")
msa.to_fasta("aligned.fasta")

# Optional direct 3Di structures or incremental alignment
msa_3di = align("family.fasta", struct_3di="family_3di.fasta")
expanded = add_to_alignment(msa, "new_seqs.fasta")

# Tree inference from an existing alignment
tree = infer_tree("aligned.fasta")
```

```bash
cladon align family.fasta -o aligned.fasta [--alphabet auto|protein|dna|rna|codon] [--struct-3di 3di.fasta]
cladon add aligned.fasta new_seqs.fasta -o combined.fasta
cladon tree aligned.fasta -o tree.nwk [--c20] [--collapse-polytomies] [--no-indel]
cladon run family.fasta --aln-out aligned.fasta --tree-out tree.nwk
```

CPU only is fine: weights ship in the package, and the optional encoder module and PyTorch are imported lazily only when `CladonESM35` runs, keeping DNA, RNA, tree, and `cpp_lite` processes free of PyTorch.

## What's new in v1.2.0

- **Calibrated divergence mixture and cached channels:** divergence-independent EBA embedding and PSSM matrices are cached once per edge (capped at 256 MB across EM edges), and two-scale Pair-HMM posteriors are weighted by Karlin-Altschul-scaled `logZ(t)`.
- **Associative hub-frame consistency:** for N > 1,000, up to 64 farthest-point Voronoi hubs are aligned into a consensus frame and every sequence projects associatively into it, with balanced guide-tree weights at all N and lazy isotonic seriation.
- **Phylogeny upgrades:** BIC selection now runs before BME-SPR, BME uses Gini-quantile-stratified informative columns with exact site-wise Euclidean distance and continuous-Gamma spectral CTMC inversion, Gamma uses Yang-mean rates, BIONJ initialization uses continuous-Gamma(α = 1) distances (dev LG recovery 57/80 → 79/80),
  DNA GTR uses Hobolth-Jensen spectral-integral EM with branch-length rescaling, indels use streaming O(M) run-length accumulation with pattern compression, rejected NNI swaps restore only the two local CLVs, and N > 2,000 protein trees use stack-allocated CAT8.
- **Orientation-preserving homology test:** evaluates gap-aware Pair-HMM `logZ` over B = 5 forward column-block permutations on residue-level channels (sequence, 3Di, PSSM; omitting the contextual embedding channel), using canonical SHA-256-ordered disjoint pairs.

Full release notes: [CHANGELOG.md](CHANGELOG.md).

## Benchmarks

Every CLADON number uses the default `Cladon().align()` / `Cladon().infer_tree()` call with zero subsampling. Comparators are sequence-only aligners (retained from v1.1.0); CLADON's protein mode uses `CladonESM35` (distilled on 29,772 UniRef/AlphaFold proteins sharing 0 exact sequences with HOMSTRAD, SABRE and OXBench, and 15/3,904 with BAliBASE 3).

### Structural protein and coding-DNA MSA

![CLADON structural MSA benchmarks](figures/fig1_structural_msa_benchmarks.png)

| Suite (zero subsampling) | Clustal Omega 1.2.4 | MAFFT L-INS-i | MUSCLE 5.3 | CLADON v1.1.0 | **CLADON v1.2.0** | v1.2.0 homology recall |
|---|---:|---:|---:|---:|---:|---:|
| BAliBASE 3 RV11 (< 20% ID, n = 38) | 0.5901 / 0.3622 | 0.6492 / 0.4143 | 0.6854 / 0.4343 | 0.8006 / 0.5794 | **0.8012 / 0.5804** | 30 / 38 (v1.1.0: 36) |
| BAliBASE 3 full (n = 218, v1.1.0 ref) | 0.8416 / 0.5586 | 0.8671 / 0.5863 | 0.8703 / 0.5783 | 0.9045 / 0.6396 | — (not re-run) | — |
| HOMSTRAD (≥ 3 seqs, n = 402) | 0.8085 / 0.6936 | 0.8059 / 0.6856 | 0.8197 / 0.7000 | 0.8583 / 0.7476 | **0.8588 / 0.7478** | 364 / 402 (v1.1.0: 395) |
| Held-out SABRE (n = 423) | 0.5502 / 0.3547 | 0.5754 / 0.3749 | 0.6004 / 0.3978 | 0.7477 / 0.5735 | **0.7492 / 0.5769** | 252 / 423 (v1.1.0: 369) |
| Held-out OXBench (n = 395) | 0.8891 / 0.7999 | 0.8858 / 0.7928 | 0.8978 / 0.8110 | 0.9334 / 0.8659 | **0.9342 / 0.8657** | 374 / 395 (v1.1.0: 382) |
| BAliBASE-DNA (n = 141, default `auto`) | 0.7105 / 0.4796 | 0.7631 / 0.5581 | 0.7838 / 0.5719 | 0.8986 / 0.7648 | **0.9014 / 0.7683** | 125 / 141 (105 auto-ORF) |
| *BAliBASE-DNA explicit codon (v1.0.0 ref)* | — | — | — | 0.9375 / 0.8276 | — (not re-run) | — |
| *Pure-C++ fallback (`cpp_lite`) RV11 (v1.0.0 ref)* | — | — | 0.6854 / 0.4343 | 0.6261 / 0.3441 | — (not re-run) | — |
| *Synthetic `BB11005` (N = 2,000, no-null)* | — | 0.1500 (`--auto`) | FAMSA: 0.2060 | 0.2740 / 0.0000 (113.1 s) | **0.6814 / 0.2955** (56.9 s) | — |
| *Synthetic `BB11030` (N = 5,000, no-null)* | — | 0.2240 (`--auto`) | FAMSA: 0.1140 | 0.2890 / 0.0000 (187.2 s) | **0.8935 / 0.7536** (98.2 s) | — |

Scores are SP / TC. The two synthetic large-N rows expand the 14-sequence structural cores with 15–45% uniform substitution and a 25% chance of a 3-aa deletion; note that v1.2.0 yields 7,561 and 19,362 total columns respectively (over-gapping that SP does not penalize; see Limitations).

### Phylogenetic trees

![CLADON phylogeny and nucleotide/codon benchmarks](figures/fig2_phylo_accuracy_speed.png)

| Regime (32 taxa unless noted) | IQ-TREE 3.1.4 (nRF / s) | FastTree 2.2.0 (nRF / s) | CLADON v1.1.0 (nRF / s) | **CLADON v1.2.0 (nRF / s / model)** |
|---|---:|---:|---:|---|
| Dev `short_aa` (n = 20) | 0.0966 / 22.7 s | 0.1034 / 0.5 s | 0.0966 / 1.00 s | **0.0948** / 1.40 s (LG 19, Q.pfam 1) |
| Dev `deep_aa` (n = 20) | 0.0569 / 48.0 s | 0.0552 / 0.6 s | **0.0517** / 1.50 s | 0.0586 / 2.74 s (LG 20/20) |
| Dev `heterotachy_aa` (n = 20) | **0.0345** / 48.5 s | 0.0362 / 0.5 s | 0.0414 / 1.43 s | 0.0397 / 2.51 s (LG 20/20) |
| Dev `gapped_aa` (n = 20) | 0.0448 / 82.5 s | 0.0466 / 0.5 s | 0.0431 / 2.13 s | **0.0345** / 3.17 s (LG 20/20) |
| Dev `dna_gtr` (n = 20) | **0.0517** / 7.9 s | 0.0621 / 0.3 s | 0.0638 / 0.57 s | 0.0586 / 2.07 s (GTR 20/20) |
| Held-out `blind_deep_qpfam` (n = 10) | **0.0414** / 46.9 s | 0.0483 / 0.6 s | 0.0552 / 1.63 s | 0.0621 / 2.90 s (Q.pfam 10/10) |
| Held-out `blind_hetero_jtt` (n = 10) | **0.0172** / 47.0 s | 0.0241 / 0.5 s | 0.0310 / 1.55 s | 0.0207 / 2.24 s (JTT 10/10) |
| Held-out `blind_gapped_wag` (n = 10) | 0.0276 / 79.0 s | **0.0241** / 0.5 s | 0.0310 / 2.06 s | 0.0345 / 2.98 s (WAG 10/10) |
| Held-out `blind_dna_hky` (n = 10) | 0.0517 / 7.7 s | 0.0552 / 0.3 s | 0.0517 / 0.61 s | 0.0552 / 1.89 s (GTR 10/10) |
| **9-regime mean nRF** | **0.0469** | 0.0506 | 0.0517 | 0.0510 |
| Scale 1,000-taxon protein | — | **0.0843** / 13.0 s | 0.0893 / 26.7 s (0.447 GB) | 0.0893 / 21.3 s (0.479 GB) |
| Scale 10,000-taxon protein | — | **0.0851** / 154.0 s | 0.0915 / 120.1 s (1.118 GB) | 0.0892 / 111.8 s (0.583 GB) |

Comparator 32-taxon timings were single-threaded on CPU (retained from v1.1.0); CLADON uses multi-core OpenMP CPU (capped at ≤ 8 threads per site-pattern loop). Lower nRF is better.

### Homology-test calibration and production scaling

![CLADON homology controls, encoder ablation and scaling](figures/fig3_nulls_ablation_scale.png)

All null tests below use α = 0.01 with zero encoder re-encoding.

- **Standard i.i.d. nulls (N = 16):** 0/20 (0.0%) protein and 0/10 (0.0%) DNA (v1.1.0: 0/20 protein, 1/10 DNA).
- **Out-of-sample i.i.d. proteins (`cpp_lite`, L = 80–200):** 1/40 at N = 6, 0/20 at N = 16, 0/20 at N = 40, and 0/20 at N = 64 (pooled 1/100 = 1.0%; mean t from -0.05 to +0.65).
- **Out-of-sample i.i.d. proteins (`CladonESM35`, L = 80–200):** 1/20 at N = 6, 1/20 at N = 16, 0/20 at N = 40 (mean t = -0.16), and 0/20 at N = 64 (mean t = -0.10) (pooled 2/80 = 2.5%).
- **Out-of-sample i.i.d. DNA (L = 120–240):** 2/40 at N = 2, 0/40 at N = 16, and 0/20 at N = 40 (pooled 2/100 = 2.0%).
- **Natural protein vs reversed natural protein (N = 2, HOMSTRAD):** 1/60 (1.7%) on seed 202601 and 1/60 (1.7%) on fresh seed 202602 (v1.1.0 on seed 202601: 6/60 = 10.0%; v1.1.0 README: 1/60).
- **Unrelated natural HOMSTRAD sets (seed 202601 / fresh seed 202602):** 5/60 (8.3%) / 3/60 (5.0%) at N = 2 (v1.1.0 seed 202601: 8/60 = 13.3%; v1.1.0 README: 11/60 = 18.3%), 0/40 / 0/40 at N = 8, 0/40 / 1/40 (2.5%) at N = 16, and 3/20 (15.0%) / 2/20 (10.0%) at N = 40.

| Stress workload (subprocess peak RSS, pairwise `no-null`) | CLADON v1.0.1 | CLADON v1.1.0 | **CLADON v1.2.0** |
|---|---:|---:|---:|
| DNA 12,000 nt pair (8% sub) | 3.42 GB / 210.0 s | 0.116–0.136 GB / 5.6–10.9 s | **0.142 GB** / 17.1 s (no PyTorch) |
| Viral genome 30,000 nt pair (8% sub) | 21.6 GB/thread | 0.949 GB / 17.0 s | **0.172 GB** / 45.1 s (5.5× less RAM) |
| Protein 5,000 aa pair (`cpp_lite`) | 0.64 GB/thread / 65.0 s | 0.119 GB / 4.5 s | **0.120 GB** / 9.6 s |
| Skewed N = 20,000 Voronoi spanner (64 hubs) | 4.66 GB | 0.233 GB / 0.40 s | **0.200 GB** / 0.71 s |
| 10,000-taxon protein tree | ~27 GB / nRF 0.2037 | 1.118 GB / nRF 0.0915 | **0.583 GB** / nRF 0.0892 (1.92× less RAM) |

## Limitations

- **Homology recall tradeoff on remote proteins:** omitting the contextual embedding channel from the homology test restored nominal i.i.d. calibration at N = 40–64 on both encoders, but lowered recall on divergent twilight families (RV11 30/38 vs 36/38, HOMSTRAD 364/402 vs 395/402, SABRE 252/423 vs 369/423, OXBench 374/395 vs 382/395).
  On natural HOMSTRAD sets at N = 40, false calls remain 3/20 (seed 202601) and 2/20 (seed 202602), reflecting real-protein structural/fold similarity and residual block-boundary effects rather than i.i.d. drift (0/40 at N = 40).
- **Where tree incumbents lead and held-out split:** IQ-TREE 3.1.4 leads CLADON v1.2.0 on 7 of 9 32-taxon regimes (all except `short_aa` and `gapped_aa`, mean 0.0469 vs 0.0510), and FastTree 2.2.0 also has a slightly lower 9-regime mean (0.0506) and lower 1,000/10,000-taxon nRF (0.0843 vs 0.0893; 0.0851 vs 0.0892).
  Relative to v1.1.0, the 5 dev tree regimes improved (mean 0.0593 → 0.0572) while the 4 held-out regimes shifted slightly higher (0.0422 → 0.0431; `blind_deep_qpfam`, `blind_gapped_wag`, `blind_dna_hky`, and dev `deep_aa` rose slightly while `blind_hetero_jtt` improved 0.0310 → 0.0207).
- **Runtime regressions on small trees and long pairs:** 32-taxon trees are 1.4–2× slower than v1.1.0 (from wider SPR screening and GTR EM), and the 12k/30k/5k pairwise benchmarks ran slower on this host (17.1 s, 45.1 s, and 9.6 s vs 5.6–10.9 s, 17.0 s, and 4.5 s in v1.1.0).
- **Large-N over-gapping:** on the synthetic N = 2,000 and N = 5,000 expansions (substitutions and deletions only), v1.2.0 achieves high core SP/TC (0.6814 / 0.2955 and 0.8935 / 0.7536) but produces 7,561 and 19,362 total columns — over-gapping that SP does not penalize. FAMSA and MAFFT `--auto` remain much faster at N ≥ 2,000.
- **Pure-nucleotide, short-sequence and non-coding RNA limits:** explicit `alphabet="dna"` trails MUSCLE 5.3 on coding DNA (use `alphabet="auto"` or `"codon"`).
  Homology recall drops on very short inputs (< 25–40 aa or < 30 nt), identical homopolymers and exact tandem repeats return `homologous=False` (p = 1.0), and long pairs (> 4M cells) skip terminal trim, detrending, and the far scale in the null test. Non-coding RNA base-pairing and domain rearrangements are not modeled.
- **Pretrained encoder and fallback:** `CladonESM35` uses a pretrained language model; the pure-C++ fallback (`cpp_lite`) scores below MUSCLE 5.3 and MAFFT.

<details><summary>Runtime scaling paths (logged in <code>result.stats</code>)</summary>

| Component | Regime transition | Behavior |
|---|---|---|
| Embedding storage | total residues > 500,000 | Stores 480-dim embeddings in an automatically unlinked float16 memory-mapped temp file (`used_fp16_mmap = 1`; `q3` and `qp` stay FP32 in RAM). |
| Homology spanner | N ≤ 36 / ≤ 1,000 / > 1,000 | `complete` / `sparse_exact` (k-NN ∪ MST ∪ hubs) / `megascale_voronoi` (recursive bounded-bucket Voronoi with cap max(64, ceil(sqrt(N))) and up to 64 top-level consensus hubs). |
| Pair-HMM DP | L1·L2 ≤ 2.5M / ≤ 4M / > 4M | Flat 5-state DP / checkpointed O(L·sqrt(L)) full DP / k-mer anchor-envelope banded checkpointed DP doubling width until `boundary_mass ≤ 1e-3`. |
| Divergence scoring | N ≤ 256 and L1·L2 ≤ 4M vs larger | Calibrated two-scale `logZ(t)` mixture with cached `(s_emb, s_pssm)` vs likelihood-selected single bin over the 16-bin CTMC grid. |
| Guide tree and consistency | N ≤ 1,000 vs > 1,000; N ≤ 512 | UPGMA + direct sparse consistency vs iterative medoid bisection + associative 3-hop hub-frame consistency (≤ 64 hubs), with balanced guide-tree weights at all N. Split refinement runs for N ≤ 512 (≤ 160 splits). |
| Profile-profile MEA | M1·M2 > 4,000,000 | Banded O(M·W) MEA DP doubling width on band touch. Megascale merges band on weighted hub-column indices; otherwise isotonic seriation runs lazily on the first banded merge. |
| Phylogeny engine | N ≤ 128 / ≤ 1,200 / ≤ 2,000 / > 2,000 | BIONJ + Gamma4 + NNI + SPR (≤ 128); BIONJ + BIC + spectral-inverse BME-SPR + Gamma4 + NNI (≤ 1,200); landmark BIONJ + 128-taxon BIC + spectral-inverse BME-SPR + Gamma4 (≤ 2,000) or CAT8 (R = 1, protein non-C20) / Gamma2 (DNA or C20) + FP32 internal CLVs (> 2,000). Initial GTR EM runs for N ≤ 1,200; post-search GTR EM runs for N ≤ 2,000. |

</details>

<details><summary>Audited fixed internal constants</summary>

| Module | Constants and ranges | Role |
|---|---|---|
| Scoring and calibration | `w_seq=1.0`, `w_3di=1.0`, `w_emb=2.0`, `w_pssm=1.0`, `rho_3di=1.0`; EBA shift -0.5, variance floor 1e-6; divergence scales (0.55, 1.90) protein / (0.30, 0.90) nucleotide; 16-bin grid 0.12–3.12; log-evidence clamp [-16, 16]; Karlin-Altschul bracket [0.15, 4.50], diagonal exclusion 0.08; posterior prune 1e-3 (floor 5e-4); edge weight 0.25 + 0.75·mean_max_p; direct 3Di one-hot 0.99; EM channel cache cap 256 MB | Multi-channel log-odds, Karlin-Altschul scaling, and caching |
| Bi-affine gap EM | Initial (d1, e1, d2, e2) = (0.030, 0.68, 0.006, 0.94) protein / (0.012, 0.86, 0.002, 0.96) nucleotide; priors `PRIOR_M=50`, `PRIOR_G=10`; bounds d1 in [1e-4, 0.20], e1 in [0.10, 0.94], d2 in [1e-5, 0.08], e2 in [0.70, 0.99] with e2 ≥ e1 + 0.04; stop < 1e-3 (max 3 passes) | Regularized empirical-Bayes gap adaptation |
| Consistency, hub frame and `--add` | Self-consistency weight 2.0; 2 rounds (1 for N > 512); max 64 hubs (≤ 8 hub columns/profile column, 1e-3·max prune); 0.5/0.5 hub-vs-direct blend; hub-band `sigma_phi=8.0`; Huber 1.345 / Welsch 2.9846 damping 0.7 (lazy); coverage blend `cov / (cov + 0.01)`; MEA gap penalty -1e-4; `--add` penalties (-2.5, -0.35) protein / (-2.0, -0.30) nucleotide at t = 1.0 / 0.5 | Sparse consistency, megascale merges, and incremental alignment |
| Homology and ORF tests | Nominal α = 0.01; null weights `(1, 1, 0, 1)` protein / `(1, 0, 0, 0)` nucleotide; protein pLM trim `min(10, max(0, (L - 15) / 4))`; 2D non-constant Legendre degree 3; B = 5 forward blocks (119 non-identity permutations, early stop `n_ge ≥ 1` after `min_k = 16` full / `4` long for N_unique < 8; up to 32 SHA-256-ordered disjoint pairs vs 4 fixed derangements for N_unique ≥ 8); exact zero-entropy homopolymer check; ORF test L ≥ 60 nt, ≥ 20 codons, ≥ 90% stop-free (0/1,200 false triggers verified in v1.1.0) | Orientation-preserving null calibration and automatic coding detection |
| Encoder and phylogeny | Window 1,022 aa, stride 768 aa; Gamma α in [0.15, 8.0] (7 steps; backbone [0.2, 6.0], 4 steps); CAT8 (8 Yang-mean rates, N > 2,000 protein non-C20); spectral α clamp [0.1, 100]; 1,024-point spectral table t in [1e-4, 15.0]; indel μ in [0.005, 0.8] (gap fraction [0.005, 0.50]); column weight floor 0.1 (HAC includes ≥ 0.1); GTR EM 4 initial + 3 post-search passes, prior `0.01·pi_i·pi_j`, exchangeability clamp [1e-3, 100]; BME-SPR 256/128 Gini-stratified columns, radius 10, prune 0.05; SPR screen -15.0; HAC AR(1) cap 0.92, lag 64, floor 0.05; `min_support_collapse=0.50` | Windowed encoding, rate heterogeneity, model fitting, and branch support |

</details>

## Citation

```bibtex
@software{tarashansky2026cladon,
  author  = {Tarashansky, Alexander},
  title   = {CLADON: Structure-Aware Multiple Sequence Alignment and Phylogenetic Tree Inference},
  year    = {2026},
  version = {1.2.0},
  url     = {https://github.com/openevidence/cladon},
  license = {MIT}
}
```

See also [CITATION.cff](CITATION.cff).

## License

MIT License — Copyright (c) 2026 Alexander Tarashansky, OpenEvidence. See [LICENSE](LICENSE).
