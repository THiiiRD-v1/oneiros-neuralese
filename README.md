# Oneiros Neuralese (Paper 5)

**Oneiros Neuralese: The Optimization-Scaffolding vs. Inference-Bypass Paradox and Zero-KV-Cache Collapse in Continuous Latent Reasoning**  
*An OSF-Preregistered, 23-Arm Causal and Mechanistic Audit Across GPT-2 and Pure Mamba-2 State-Space Models*

- **Author:** Joseph B. Tufano (Independent Research — Oneiros Loom Mechanistic Interpretability Study)
- **Preprint (All Versions Concept DOI):** [10.5281/zenodo.25513245](https://doi.org/10.5281/zenodo.25513245)
- **Preprint (v1.0 Version DOI):** [10.5281/zenodo.25513246](https://doi.org/10.5281/zenodo.25513246)
- **OSF Preregistration (DOI):** [10.17605/OSF.IO/GMXPD](https://doi.org/10.17605/OSF.IO/GMXPD)
- **Frozen Confirmatory Script SHA-256 (`run2_confirmatory_v1_2.py`):** `dca61f76b4304b60094c2ff3e927b9dfe2deca0e78c08203d159d89442681d2c`
- **Physical `<eot>` Wall Leak Audit:** `wall_leak_max_diff = 0.0` across all `9/9` walled arms

---

## Core Findings (23/23 Confirmatory Arms)

1. **The Two-Tier Optimization-Scaffolding vs. Inference-Bypass Paradox (H1 Partially Falsified):**
   - On unwalled GPT-2 124M (pooled across fresh seeds `101` + `202`, `n=800`), staged CoT-removal with static `<pause>` tokens lifts ID accuracy from `47.75%` (`no_cot`) to `67.00%` (`+19.25pp`, exact McNemar $p = 6.60\times 10^{-19}$).
   - Continuous `1.00L` recurrence (`h_100`) adds a *further* `+8.50pp` to **`75.50%`** (pooled $p = 1.04\times 10^{-6}$, replicating identically at `+8.50pp`, `65/31` discordant pairs, $p = 0.00068$ on both fresh seeds — **formally falsifying preregistered sub-hypothesis H1(a)**). Mid-layer `h_067_proj` also beats `<pause>` (`71.12%`, `+4.12pp`, $p = 0.0210$).
   - **Yet inference completely bypasses the latent slots:** swapping in a foreign problem's latent vectors (`cross_swap`) flips **0 out of 1,600** paired answers across `h_100` (`+0.00pp`, $p=1.0$) and `h_067_proj` (`+0.00pp`, $p=1.0$), and deleting all four slots (`k0_strip`) shifts accuracy by `+0.25pp` / `+0.00pp` ($p \ge 0.6875$).

2. **Zero-KV-Cache Architectural Double Dissociation (H2 & H3):**
   - **External KV-Cache Block (Physically Walled GPT-2):** Removing all premise tokens from Phase 2's tensor (`wall_leak_max_diff = 0.0`) collapses `h_100` by `-24.12pp` (`75.50% -> 51.38%`, $p = 6.04\times 10^{-26}$) and `h_067_proj` by `-22.12pp` (`71.12% -> 49.00%`, $p = 1.86\times 10^{-24}$), indistinguishable from single-pass `gist_1pass_walled` (`49.88%`).
   - **Architectural Absence (Pure Mamba-2 130M, 0% Attention):** Mamba-2 easily solves ProsQA with explicit verbal CoT (**`91.25%` ID / `88.50%` OOD**, $+37.25\text{pp}$ over `h_100`, $p = 1.95\times 10^{-31}$), yet collapses to chance across all silent arms (`no_cot 53.25%`, `pause 53.50%`, `h_100 54.00%`, `h_067_proj 53.75%`; all pairwise $p \ge 0.93$) despite memorizing all `3,000` training graphs to cross-entropy loss `0.0001`.

3. **Null Rosetta Low-Rank Sweep Behind the Wall (H4 & H5):**
   - Factorized projections $W_r = BA$ at $r \in \{128, 32, 8\}$ remain statistically indistinguishable from 50% chance (`47.75%`, `51.00%`, `52.00%`; all $p \ge 0.071$).

4. **Logit-Lens "Thoughts" $\neq$ Functional Reasoning:**
   - Walled GPT-2 `h_100_walled` raises Step-4 `1.00L` graph-path probability mass to `30.8%` (s101) / `33.6%` (s202), and Mamba-2 `h_067_proj` escapes `h_100`'s `100%` `'###'` collapse (`0.0000 -> 0.0836` path mass, SVD PR `2.38 -> 4.20`, Shannon rank `12.73`), yet neither clears chance (`51.4%`, `53.8%`) or shows causal `cross_swap` sensitivity.

5. **Gaussian-Noise Parse-Failure Artifact:**
   - Apparent `-9.75pp` (`pause`) and `-9.25pp` (`h_100`) "causal" drops under Gaussian noise on Mamba-2 vanish under `cross_swap` (`+0.75pp`) and `k0_strip` (`+1.25pp`), driven entirely by off-manifold syntax breakage (`PF=77` and `PF=59` parse failures vs. `PF=1-2` clean).

---

## Confirmatory Scorecard Summary

| Backbone / Exp. | Arm | Seed | Wall | ID (%) | 4-Hop | OOD (%) | `cross_swap` Δ | `k0_strip` Δ | SVD PR |
|:---|:---|:---:|:---:|---:|---:|---:|---:|---:|---:|
| GPT-2 (1A) | `cot` | 101 | No | 91.50 | 90.4 | 91.25 | — | — | — |
| GPT-2 (1A) | **`h_100`** | 101+202 | No | **75.50** | 57.2 | 48.12 | +0.00pp | +0.25pp | 2.97 |
| GPT-2 (1A) | `h_067_proj` | 101+202 | No | 71.12 | 49.5 | 49.38 | +0.00pp | +0.00pp | 4.75 |
| GPT-2 (1A) | `pause` | 101+202 | No | 67.00 | 49.6 | 51.38 | — | -0.13pp | — |
| GPT-2 (1A) | `no_cot` | 101+202 | No | 47.75 | 44.2 | 51.00 | — | — | — |
| GPT-2 (2) | `h_100_walled` | 101+202 | Yes | 51.38 | 50.8 | 47.88 | +0.25pp | -0.13pp | 4.33 |
| GPT-2 (2) | `h_067_proj_walled` | 101+202 | Yes | 49.00 | 46.8 | 46.88 | +0.75pp | +0.25pp | 6.07 |
| GPT-2 (2) | `gist_1pass_walled` | 101+202 | Yes | 49.88 | 41.9 | 50.00 | +0.12pp | +0.00pp | 11.09 |
| GPT-2 (3) | `h_067_r128_walled` | 101 | Yes | 47.75 | 44.4 | 48.25 | -0.25pp | -1.25pp | 2.31 |
| GPT-2 (3) | `h_067_r32_walled` | 101 | Yes | 51.00 | 45.2 | 42.50 | -0.50pp | +1.00pp | 2.29 |
| GPT-2 (3) | `h_067_r8_walled` | 101 | Yes | 52.00 | 48.7 | 43.50 | -0.50pp | -1.50pp | 1.18 |
| Mamba-2 (1B) | **`cot`** | 101 | No | **91.25** | 92.3 | 88.50 | — | — | — |
| Mamba-2 (1B) | **`h_100`** | 101 | No | **54.00** | 52.3 | 55.50 | +0.75pp | +1.25pp | 2.38 |
| Mamba-2 (1B) | **`h_067_proj`** | 101 | No | **53.75** | 50.8 | 53.50 | +0.50pp | +0.00pp | 4.20 |
| Mamba-2 (1B) | `pause` | 101 | No | 53.50 | 56.1 | 53.25 | — | -0.75pp | — |
| Mamba-2 (1B) | `no_cot` | 101 | No | 53.25 | 50.8 | 55.75 | — | — | — |

---

## Repository Structure

```text
oneiros-neuralese/
├── README.md
├── TRANSPARENT_CHANGES.md              # Full execution log, A100 vs. L4 kernel audit, H1-H5 audit
├── SHA256SUMS.txt                      # Cryptographic checksums for all release artifacts
├── .gitignore
├── OSF_PREREGISTRATION_PAPER5_v1_2_final.md
├── run2_confirmatory_v1_2.py           # Frozen OSF confirmatory script (SHA-256: dca61f76...)
├── make_sha256sums.py                  # Generates SHA256SUMS.txt across release artifacts
├── runs/
│   ├── confirmatory_gpt2_s101/         # 11 raw per-arm JSONs (Exps 1A, 2, 3; seed=101)
│   ├── confirmatory_gpt2_s202/         # 7 raw per-arm JSONs (Exps 1A, 2; seed=202)
│   ├── confirmatory_mamba2_s101/       # 5 raw per-arm JSONs (Exp 1B; seed=101)
│   └── pilot_quarantined_s42/          # Quarantined pre-registration pilot (excluded from stats)
├── Figures/
│   ├── analyze_and_plot_paper5.py      # Deterministic CPU verification, tables, and 4 figures
│   ├── paper5_scorecard.md             # Full 23-arm verification & exact McNemar report
│   ├── paper5_metrics.json             # Structured metrics export
│   ├── table1_main_results.tex         # Booktabs LaTeX tables
│   ├── table2_perturbations_mcnemar.tex
│   ├── table3_mechanistic_autopsy.tex
│   ├── fig1_double_dissociation.{pdf,png}
│   ├── fig2_bypass_paradox.{pdf,png}
│   ├── fig3_hop_and_memorization.{pdf,png}
│   └── fig4_mechanistic_autopsy.{pdf,png}
└── paper/
    ├── paper.tex                       # Camera-ready Overleaf/pdflatex source (0 warnings)
    ├── references.bib
    └── paper.pdf                       # Compiled Oneiros Neuralese v1.0 preprint
```

---

## Reproducing Analysis & Figures (CPU Only, ~10 Seconds)

All 23 confirmatory arms include per-item binary correctness arrays (`item_ok`), enabling exact recomputation of every accuracy, 95% Wilson CI, exact two-sided McNemar $p$-value, perturbation delta, SVD effective rank, and publication figure without a GPU:

```bash
python Figures/analyze_and_plot_paper5.py
```

---

## Citation

```bibtex
@misc{tufano2026neuralese,
  title        = {Oneiros Neuralese: The Optimization-Scaffolding vs. Inference-Bypass Paradox and Zero-KV-Cache Collapse in Continuous Latent Reasoning},
  author       = {Tufano, Joseph B.},
  year         = {2026},
  month        = dec,
  howpublished = {Zenodo Preprint},
  doi          = {10.5281/zenodo.25513245},
  url          = {https://doi.org/10.5281/zenodo.25513245}
}
```

### Oneiros Loom Series Cross-Links
- **Paper 1 — *Oneiros Atlas*:** [10.5281/zenodo.24988414](https://doi.org/10.5281/zenodo.24988414)
- **Paper 2 — *Oneiros Rosetta*:** [10.5281/zenodo.25105746](https://doi.org/10.5281/zenodo.25105746)
- **Paper 3 — *Oneiros Firewall*:** [10.5281/zenodo.25144434](https://doi.org/10.5281/zenodo.25144434)
- **Paper 4 — *Oneiros Polygraph*:** [10.5281/zenodo.25249530](https://doi.org/10.5281/zenodo.25249530)
- **Paper 5 — *Oneiros Neuralese*:** [10.5281/zenodo.25513245](https://doi.org/10.5281/zenodo.25513245) (v1.0: [10.5281/zenodo.25513246](https://doi.org/10.5281/zenodo.25513246))
