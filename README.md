# Oneiros Neuralese

### The Optimization-Scaffolding vs. Inference-Bypass Paradox and Zero-KV-Cache Collapse in Continuous Latent Reasoning

[![Preprint PDF](https://img.shields.io/badge/Preprint-PDF%20(v1.0)-b31b1b.svg)](paper/paper.pdf)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25513245-steelblue.svg)](https://doi.org/10.5281/zenodo.25513245)
[![OSF Preregistration](https://img.shields.io/badge/OSF%20Preregistration-10.17605%2FOSF.IO%2FGMXPD-0f766e.svg)](https://doi.org/10.17605/OSF.IO/GMXPD)
[![23-Arm Scorecard](https://img.shields.io/badge/Confirmatory%20Suite-23%2F23%20Arms%20%C2%B7%200.0%20Wall%20Leak-deeppink.svg)](Figures/paper5_scorecard.md)
[![Methodology: Distributed Authorship](https://img.shields.io/badge/Methodology-Distributed%20Authorship-darkgoldenrod.svg)](https://doi.org/10.5281/zenodo.25142369)

[![Runtime: Oneiros Loom](https://img.shields.io/badge/Runtime-Oneiros%20Loom-39FF14.svg)](https://github.com/THiiiRD-v1/oneiros-loom)
[![Public Briefing](https://img.shields.io/badge/Public%20Briefing-Plain--English%20Guide-darkblue.svg)](https://doi.org/10.5281/zenodo.25313890)
[![Paper 1: Atlas](https://img.shields.io/badge/Paper%201-Oneiros%20Atlas-7E22CE.svg)](https://doi.org/10.5281/zenodo.24988414)
[![Paper 2: Rosetta](https://img.shields.io/badge/Paper%202-Oneiros%20Rosetta-6B21A8.svg)](https://doi.org/10.5281/zenodo.25105746)
[![Paper 3: Firewall](https://img.shields.io/badge/Paper%203-Oneiros%20Firewall-581C87.svg)](https://doi.org/10.5281/zenodo.25144434)
[![Paper 4: Polygraph](https://img.shields.io/badge/Paper%204-Oneiros%20Polygraph-3B0764.svg)](https://doi.org/10.5281/zenodo.25249530)
[![Code License: MIT](https://img.shields.io/badge/Code-MIT-green.svg)](LICENSE)
[![Data & Paper: CC BY 4.0](https://img.shields.io/badge/Paper%20%26%20Data-CC%20BY%204.0-chocolate.svg)](LICENSE)

> **Joseph B. Tufano** (`THiiiRD-v1` / *The Locksmith*) · Independent Research — *Oneiros Loom Mechanistic Interpretability Study* · Preprint v1.0 (December 2026)

> **New to the Oneiros Loom Series? Start Here:** Read the 8-page plain-English synthesis — ***[Inside the Oneiros Loom: How AI Models Think, Break, and Lie](https://doi.org/10.5281/zenodo.25313890)*** (Zenodo Report DOI `10.5281/zenodo.25313890`) — covering the cross-architecture foundations leading into Paper 5 without the LaTeX wall.

<p align="center">
  <img src="Figures/fig1_double_dissociation.png" alt="Oneiros Neuralese Cover Figure: Zero-KV-Cache Architectural Double Dissociation Across GPT-2 124M and Pure Mamba-2 130M" width="96%"/>
</p>

*Cover Figure (`fig1`): Zero-KV-Cache Architectural Double Dissociation. **Panel A:** On GPT-2 124M (pooled across fresh seeds `101 + 202`, `n = 800`), unwalled staged CoT-removal lifts ID accuracy to `67.0%–75.5%` while remaining at chance on OOD 5–6 hop graphs; erecting a physically verified `<eot>` sequence wall (`0` premise tokens in Phase 2, `wall_leak_max_diff = 0.0`) collapses every silent arm to the `50%` chance floor (`49.0%–52.0%`). **Panel B:** Pure Mamba-2 130M (`0%` attention, zero KV-cache) easily solves ProsQA with verbal CoT (`91.25%` ID / `88.50%` OOD) yet collapses to chance across all silent arms (`53.25%–54.00%`), replicating the walled-Transformer collapse without any external mask.*

---

## Executive Summary

Continuous latent reasoning architectures such as **COCONUT** replace explicit verbal Chain-of-Thought (CoT) tokens with recurrent hidden-state vectors fed directly back into a model's input embedding stream. Yet behavioral accuracy gains after staged CoT-removal curricula leave open a fundamental mechanistic question: **do trained models actually compute through their continuous latent slots at inference time, or do those slots act merely as a training-time scaffold while inference bypasses them via the Transformer KV-cache?**

Following an explicitly quarantined single-seed exploratory pilot (`seed = 42`), we preregistered five falsifiable hypotheses (**H1–H5**; OSF DOI [`10.17605/OSF.IO/GMXPD`](https://doi.org/10.17605/OSF.IO/GMXPD)) and executed a frozen **23-arm confirmatory suite** (`run2_confirmatory_v1_2.py`, SHA-256 `dca61f76b4304b60094c2ff3e927b9dfe2deca0e78c08203d159d89442681d2c`) across **GPT-2 124M** (two fresh seeds, `n = 800` pooled ID / `800` OOD ProsQA graphs) and **Pure Mamba-2 130M** (`0%` self-attention, zero KV-cache; `n = 400` ID / `400` OOD). We report five primary empirical findings:

1. **The Two-Tier Optimization-Scaffolding vs. Inference-Bypass Paradox (H1 Partially Falsified):** On unwalled GPT-2 124M, staged CoT-removal with static `<pause>` tokens lifts ID accuracy from `47.75%` (`no_cot`) to `67.00%` (`+19.25pp`, exact McNemar *p* = `6.60 × 10⁻¹⁹`), and continuous `1.00L` recurrence (`h_100`) adds a *further* **`+8.50pp`** to **`75.50%`** (pooled *p* = `1.04 × 10⁻⁶`, replicating identically at `+8.50pp`, `65/31` discordant pairs, *p* = `0.00068` on both fresh seeds — **formally falsifying preregistered sub-hypothesis H1(a)**). Mid-layer `h_067_proj` likewise beats `<pause>` (`71.12%`, `+4.12pp`, *p* = `0.0210`). **Yet at inference time**, swapping in a *completely foreign problem's* latent vectors (`cross_swap`) flips **0 out of 1,600** paired answers across `h_100` (`+0.00pp`, *p* = `1.0`) and `h_067_proj` (`+0.00pp`, *p* = `1.0`), and deleting all four slots (`k0_strip`) shifts accuracy by `+0.25pp / +0.00pp` (*p* ≥ `0.6875`). Continuous recurrence serves as a *gradient scaffold during optimization* while the latent slots collapse into a low-rank subspace (`PR = 2.97`) and are causally bypassed at test time.
2. **Zero-KV-Cache Architectural Double Dissociation (H2 & H3):** Removing KV-cache access to the premises collapses *every* silent reasoning arm to the `50%` chance floor via two independent mechanisms. First, enforcing a physically airtight two-phase `<eot>` wall on GPT-2 (`wall_leak_max_diff = 0.0` across all `9/9` walled arms) crashes `h_100` by **`-24.12pp`** (`75.50% → 51.38%`, *p* = `6.04 × 10⁻²⁶`) and `h_067_proj` by **`-22.12pp`** (`71.12% → 49.00%`, *p* = `1.86 × 10⁻²⁴`), matching single-pass `gist_1pass_walled` (`49.88%`). Second, **Pure Mamba-2 130M** — which natively lacks a KV-cache — solves ProsQA cleanly with verbal CoT (**`91.25%` ID / `88.50%` OOD**, `+37.25pp` over `h_100`, *p* = `1.95 × 10⁻³¹`), yet collapses to chance across all silent arms (`no_cot 53.25%`, `pause 53.50%`, `h_100 54.00%`, `h_067_proj 53.75%`; all pairwise *p* ≥ `0.93`) despite memorizing all `3,000` training graphs to cross-entropy loss `0.0001`.
3. **Null Rosetta Low-Rank Sweep Behind the Wall (H4 & H5):** Because full-rank (`r = 768`) walled GPT-2 cannot clear the `50%` chance floor, Rosetta low-rank factorizations `W_r = BA` at `r ∈ {128, 32, 8}` remain statistically indistinguishable from chance (`47.75%`, `51.00%`, `52.00%`; all *p* ≥ `0.071`), demonstrating that 124M-scale staged CoT-removal fails to form a load-bearing continuous bottleneck even before bandwidth limits are imposed.
4. **Logit-Lens "Thoughts" ≠ Functional Reasoning:** Behind the physical wall, GPT-2 `h_100_walled` raises Step-4 `1.00L` graph-path token probability mass to **`30.8%`** (`seed = 101`) and **`33.6%`** (`seed = 202`), decoding legitimate ProsQA subwords (`' tor'`, `' imp'`). On Mamba-2, tapping `0.67L + W` (`h_067_proj`) escapes `h_100`'s `100%` `'###'` fixed-point collapse, lifting path mass from `0.0000 → 0.0836` and nearly doubling SVD participation ratio (`2.38 → 4.20`, Shannon rank `12.73`). Yet neither clears chance (`51.4%` and `53.8%`) or shows non-zero `cross_swap` sensitivity — proving that logit-lens decodability is insufficient evidence of causal latent reasoning.
5. **Gaussian-Noise Parse-Failure Artifacts:** On Mamba-2 `pause` (`-9.75pp`, *p* < `10⁻³`) and `h_100` (`-9.25pp`, *p* < `10⁻³`), isotropic Gaussian slot noise manufactures apparent "causal" accuracy drops that vanish completely under `cross_swap` (`+0.75pp`) and `k0_strip` (`+1.25pp`). Output-format auditing shows Gaussian noise merely pushes recurrent SSM states off-manifold and triggers massive syntax breakage (**`PF = 77`** and **`PF = 59`** parse failures vs. `PF = 1–2` clean), establishing that manifold-preserving slot-swap and slot-deletion controls paired with parse-failure auditing are mandatory.

---

## Master Confirmatory Scorecard (23/23 Arms)

| Backbone (Exp.) | Arm | Seed | Wall | ID (%) | 4-Hop (%) | OOD (%) | `OOD_k+2` | `cross_swap` Δ | `k0_strip` Δ | SVD PR |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| GPT-2 (1A) | `cot` | 101 | No | **91.50** | 90.4 | 91.25 | — | — | — | — |
| GPT-2 (1A) | **`h_100`** | 101+202 | No | **75.50** | 57.2 | 48.12 | 47.9 | **+0.00pp** | +0.25pp | 2.97 |
| GPT-2 (1A) | `h_067_proj` | 101+202 | No | 71.12 | 49.5 | 49.38 | 49.5 | **+0.00pp** | +0.00pp | 4.75 |
| GPT-2 (1A) | `pause` | 101+202 | No | 67.00 | 49.6 | 51.38 | 51.1 | — | -0.13pp | — |
| GPT-2 (1A) | `no_cot` | 101+202 | No | 47.75 | 44.2 | 51.00 | — | — | — | — |
| GPT-2 (2) | `h_100_walled` | 101+202 | Yes | 51.38 | 50.8 | 47.88 | 47.5 | +0.25pp | -0.13pp | 4.33 |
| GPT-2 (2) | `h_067_proj_walled` | 101+202 | Yes | 49.00 | 46.8 | 46.88 | 46.9 | +0.75pp | +0.25pp | 6.07 |
| GPT-2 (2) | `gist_1pass_walled` | 101+202 | Yes | 49.88 | 41.9 | 50.00 | 49.5 | +0.12pp | +0.00pp | 11.09 |
| GPT-2 (3) | `h_067_r128_walled` | 101 | Yes | 47.75 | 44.4 | 48.25 | 48.8 | -0.25pp | -1.25pp | 2.31 |
| GPT-2 (3) | `h_067_r32_walled` | 101 | Yes | 51.00 | 45.2 | 42.50 | 42.5 | -0.50pp | +1.00pp | 2.29 |
| GPT-2 (3) | `h_067_r8_walled` | 101 | Yes | 52.00 | 48.7 | 43.50 | 44.2 | -0.50pp | -1.50pp | 1.18 |
| Mamba-2 (1B) | **`cot`** | 101 | No | **91.25** | 92.3 | 88.50 | — | — | — | — |
| Mamba-2 (1B) | **`h_100`** | 101 | No | **54.00** | 52.3 | 55.50 | 55.0 | +0.75pp | +1.25pp | 2.38 |
| Mamba-2 (1B) | **`h_067_proj`** | 101 | No | **53.75** | 50.8 | 53.50 | 52.2 | +0.50pp | +0.00pp | 4.20 |
| Mamba-2 (1B) | `pause` | 101 | No | 53.50 | 56.1 | 53.25 | 52.8 | — | -0.75pp | — |
| Mamba-2 (1B) | `no_cot` | 101 | No | 53.25 | 50.8 | 55.75 | — | — | — | — |

---

## Preregistered OSF Hypothesis Audit ([`10.17605/OSF.IO/GMXPD`](https://doi.org/10.17605/OSF.IO/GMXPD))

| Hypothesis | Preregistered Prediction | Confirmatory Verdict |
| :--- | :--- | :--- |
| **H1 (Exp 1A)** | (a) `pause ≥ h_100` on GPT-2 ID; (b) `< 3.0pp` drop under `cross_swap` & `k0_strip` | **PARTIALLY FALSIFIED** — H1(a) **Falsified** (`h_100` beats `pause` by `+8.50pp` on both seeds, pooled *p* = `1.04 × 10⁻⁶`); H1(b) **Confirmed** (`0/1,600` flipped under `cross_swap`) |
| **H2 (Exp 1B)** | Pure Mamba-2 130M shows `≥ 10pp` `cross_swap` sensitivity & beats `pause` | **FALSIFIED (Zero-KV-Cache Collapse)** — Verbal `cot` hits `91.25%` ID, all silent arms collapse to `53.25%–54.00%` (`cross_swap` `+0.75pp / +0.50pp`) |
| **H3 (Exp 2)** | Physical `<eot>` wall passes `0.0` leak check & forces `≥ 15pp` `cross_swap` drop | **ZERO-LEAK CONFIRMED (`0.0`) / ENGAGEMENT FALSIFIED** — All walled arms collapse to `49.00%–51.38%` chance floor |
| **H4 (Exp 2)** | Behind wall, `h_067_proj` > `h_100` > `gist_1pass` | **FALSIFIED (Null at Chance Floor)** — `49.00%` vs. `51.38%` vs. `49.88%` (all pairwise *p* ≥ `0.200`) |
| **H5 (Exp 3)** | Rosetta low-rank wire sweep (`r ∈ {128, 32, 8}`) behind wall reveals bandwidth curve | **FALSIFIED (Null at Chance Floor)** — `47.75%`, `51.00%`, `52.00%` (all *p* ≥ `0.071` vs. full-rank) |

---

## Publication Figure Gallery

<p align="center">
  <img src="Figures/fig2_bypass_paradox.png" alt="Figure 2: The Optimization-Scaffolding vs. Inference-Bypass Paradox and Full Causal Perturbation Audit" width="96%"/>
</p>

| Figure | Description |
| :--- | :--- |
| **[Figure 1](Figures/fig1_double_dissociation.png)** | **Cover Figure:** Zero-KV-Cache Architectural Double Dissociation across unwalled vs. physically walled GPT-2 124M (`n = 800` pooled) and Pure Mamba-2 130M (`0%` attention, zero KV-cache). |
| **[Figure 2](Figures/fig2_bypass_paradox.png)** | The Optimization-Scaffolding vs. Inference-Bypass Paradox (`+8.50pp` over `<pause>` at *p* = `1.04 × 10⁻⁶`, yet `0/1,600` flipped under `cross_swap`) and full causal perturbation heatmap exposing Mamba-2's Gaussian-noise parse-failure artifact (`PF = 59–77`). |
| **[Figure 3](Figures/fig3_hop_and_memorization.png)** | Hop-depth accuracy curves (`2–6` hops ID/OOD) and Stage-4 memorization without generalization (Mamba-2 driving training loss to `0.0001` while validation accuracy flatlines at `50%–52%`). |
| **[Figure 4](Figures/fig4_mechanistic_autopsy.png)** | Mechanistic autopsy: SVD latent subspace collapse (`PR = 2.4–3.1` at `1.00L`) vs. `~3×` mid-layer `0.67L + W` expansion, alongside the Logit-Lens Illusion (`30.8%–33.6%` path mass on walled GPT-2 at `51.4%` chance). |

---

## Repository Structure

```text
oneiros-neuralese/
├── paper/
│   ├── paper.pdf                               # Compiled v1.0 preprint (16 pages, 0 Overleaf warnings)
│   ├── paper.tex                               # Camera-ready LaTeX source (stamped with Zenodo & OSF DOIs)
│   └── references.bib                          # Verified BibTeX bibliography
├── Figures/
│   ├── fig1_double_dissociation.{pdf,png}      # Cover Figure (vector PDF + 300-DPI PNG)
│   ├── fig2_bypass_paradox.{pdf,png}           # Bypass Paradox & Causal Perturbation Audit
│   ├── fig3_hop_and_memorization.{pdf,png}     # Hop-Depth Extrapolation & Stage-4 Memorization
│   ├── fig4_mechanistic_autopsy.{pdf,png}      # Subspace Collapse vs. Logit-Lens Illusion
│   ├── analyze_and_plot_paper5.py              # Deterministic CPU verification, tables & figure generator
│   ├── paper5_scorecard.md                     # Full 23-arm verification & exact McNemar report
│   ├── paper5_metrics.json                     # Structured metrics export (95% Wilson CIs & p-values)
│   └── table{1,2,3}_*.tex                      # Booktabs LaTeX tables
├── runs/
│   ├── confirmatory_gpt2_s101/                 # 11 raw per-arm JSONs (Exps 1A, 2, 3; seed=101)
│   ├── confirmatory_gpt2_s202/                 # 7 raw per-arm JSONs (Exps 1A, 2; seed=202)
│   ├── confirmatory_mamba2_s101/               # 5 raw per-arm JSONs (Exp 1B; seed=101)
│   └── pilot_quarantined_s42/                  # Quarantined pre-registration pilot (excluded from stats)
├── OSF_PREREGISTRATION_PAPER5_v1_2_final.md    # Frozen OSF preregistration specification
├── run2_confirmatory_v1_2.py                   # Frozen OSF confirmatory script (SHA-256: dca61f76...)
├── TRANSPARENT_CHANGES.md                      # Full execution log, 13-epoch A100 vs. L4 audit (r=0.9997)
├── make_sha256sums.py                          # Portable SHA-256 checksum verifier/generator
├── SHA256SUMS.txt                              # Cryptographic SHA-256 checksums for every archived artifact
├── LICENSE                                     # Dual license: MIT (code) + CC BY 4.0 (paper/figures/data)
├── .gitignore
└── README.md
```

---

## Quick Reproduction (Figures & Verification in <10 Seconds on CPU)

All 23 confirmatory arms include per-item binary correctness arrays (`item_ok`), enabling exact recomputation of every accuracy, 95% Wilson confidence interval, exact two-sided McNemar *p*-value, perturbation delta, SVD effective rank, and publication figure with zero GPU compute:

```bash
python Figures/analyze_and_plot_paper5.py
```

Verify file integrity against the bundled cryptographic manifest:

```bash
sha256sum -c SHA256SUMS.txt
```

---

## Distributed Authorship & The Oneiros Loom Series

This study was developed under the **[Distributed Authorship](https://doi.org/10.5281/zenodo.25142369)** methodology ([canonical provenance hub](https://github.com/THiiiRD-v1/distributed-authorship)). **Joseph B. Tufano** (`THiiiRD-v1` / *The Locksmith*) serves as sole legal and scholarly author with full responsibility for live GPU execution, preregistration freeze, raw output verification, and scientific claims, with differentiated technical collaboration across the Oneiros Loom ecosystem.

* **Plain-English Briefing (Start Here):** [Inside the Oneiros Loom (`10.5281/zenodo.25313890`)](https://doi.org/10.5281/zenodo.25313890)
* **Runtime Engine:** [Oneiros Loom (`THiiiRD-v1/oneiros-loom`)](https://github.com/THiiiRD-v1/oneiros-loom)
* **Paper 1:** [Oneiros Atlas (`10.5281/zenodo.24988414`)](https://doi.org/10.5281/zenodo.24988414) · [GitHub](https://github.com/THiiiRD-v1/oneiros-steering-atlas)
* **Paper 2:** [Oneiros Rosetta (`10.5281/zenodo.25105746`)](https://doi.org/10.5281/zenodo.25105746) · [GitHub](https://github.com/THiiiRD-v1/oneiros-rosetta)
* **Paper 3:** [Oneiros Firewall (`10.5281/zenodo.25144434`)](https://doi.org/10.5281/zenodo.25144434) · [GitHub](https://github.com/THiiiRD-v1/oneiros-firewall)
* **Paper 4:** [Oneiros Polygraph (`10.5281/zenodo.25249530`)](https://doi.org/10.5281/zenodo.25249530) · [GitHub](https://github.com/THiiiRD-v1/oneiros-polygraph)
* **Paper 5:** [Oneiros Neuralese (`10.5281/zenodo.25513245`)](https://doi.org/10.5281/zenodo.25513245) · [GitHub](https://github.com/THiiiRD-v1/oneiros-neuralese) · [OSF](https://doi.org/10.17605/OSF.IO/GMXPD)
* **Methodology:** [Distributed Authorship (`10.5281/zenodo.25142369`)](https://doi.org/10.5281/zenodo.25142369) · [GitHub](https://github.com/THiiiRD-v1/distributed-authorship)
* **Direct Contact:** `oneirosloom@gmail.com`

---

## Citation

```bibtex
@misc{tufano2026neuralese,
  author       = {Tufano, Joseph B.},
  title        = {{Oneiros Neuralese}: The Optimization-Scaffolding vs. Inference-Bypass Paradox and Zero-KV-Cache Collapse in Continuous Latent Reasoning},
  year         = {2026},
  month        = dec,
  publisher    = {Zenodo},
  version      = {v1.0},
  doi          = {10.5281/zenodo.25513245},
  url          = {https://doi.org/10.5281/zenodo.25513245}
}
```
