# Transparent Execution & Deviation Log — Oneiros Neuralese (Paper 5)

- **OSF Preregistration DOI:** `10.17605/OSF.IO/GMXPD`
- **Zenodo Preprint DOI:** `10.5281/zenodo.25513246`
- **Frozen Confirmatory Script:** `run2_confirmatory_v1_2.py`
- **Exact SHA-256 (verified across all 23/23 arm JSONs):** `dca61f76b4304b60094c2ff3e927b9dfe2deca0e78c08203d159d89442681d2c`

This document records every operational detail, runtime split, hardware/kernel backend transition, and preregistered hypothesis outcome in full transparency. **Zero lines of `run2_confirmatory_v1_2.py` were modified after OSF preregistration freeze, zero arms were dropped, and zero seeds were cherry-picked.**

---

## 1. Strict Quarantine of Exploratory Pilot (`seed=42`)
- The exploratory single-seed pilot (`run1_gpt2_v3` and `gate1_autopsy_results.json`, GPT-2 124M, `seed=42`) was completed prior to freezing the OSF preregistration and was used exclusively for hypothesis generation.
- Pilot results are reported separately in Section 2 of the manuscript and are **strictly excluded** from all confirmatory statistics, tables, and figures.

---

## 2. Complete 23/23 Confirmatory Execution Inventory
All 23 preregistered arms executed cleanly under the frozen script hash `dca61f76...`:
- **GPT-2 124M (`seed=101`, `N_train=5,000`, 11 arms):** `no_cot`, `cot`, `pause`, `h_100`, `h_067_proj`, `h_100_walled`, `h_067_proj_walled`, `gist_1pass_walled`, `h_067_r128_walled`, `h_067_r32_walled`, `h_067_r8_walled`.
- **GPT-2 124M (`seed=202`, `N_train=5,000`, 7 arms):** `no_cot`, `pause`, `h_100`, `h_067_proj`, `h_100_walled`, `h_067_proj_walled`, `gist_1pass_walled`.
- **Pure Mamba-2 130M (`AntonV/mamba2-130m-hf`, `seed=101`, `N_train=3,000`, 5 arms):** `no_cot`, `cot`, `pause`, `h_100`, `h_067_proj`.
- **Physical `<eot>` Wall Leak Check:** Automated invariance test passed with `wall_leak_max_diff = 0.0` across all `9/9` walled arms.

---

## 3. Operational Note: Mamba-2 Session Split & Kernel Backend Equivalence Audit
During Experiment 1B (`AntonV/mamba2-130m-hf`, `seed=101`, `N_train=3,000`):
1. **Session split:** `no_cot`, `cot`, and `pause` ran first on an NVIDIA L4 using PyTorch's reference SSD scan and saved the shared Stage-0 CoT checkpoint (`stage0_cot.pt`). The two 4-step recurrent arms (`h_100` and `h_067_proj`) resumed from that exact frozen Stage-0 checkpoint under the unmodified `run2_confirmatory_v1_2.py` (`dca61f76...`) and identical hyperparameters (`bs=2`, `accum=16`, effective batch size 32, `bfloat16`).
2. **Hardware/Kernel Acceleration (`mamba_ssm` + `causal_conv1d`):** An initial pure-PyTorch reference-scan attempt of Mamba-2 `h_100` on an NVIDIA A100 peaked at `20.72 GB` VRAM and hit Colab's session timeout at `17,746s` immediately after completing Stage 4, Epoch 7 (`loss = 0.0001`). Installing fused CUDA/Triton `mamba_ssm` / `causal_conv1d` kernels on an NVIDIA L4 reduced peak VRAM 5× (`4.14 GB`) and completed both `h_100` and `h_067_proj` cleanly.
3. **13-Epoch Equivalence Audit (Appendix A, Table 4):** Comparing all 13 matched epochs between the pure-PyTorch A100 run and the fused CUDA/Triton L4 run confirms virtually identical optimization trajectories:
   - **Training CE loss Pearson correlation:** $r = 0.9997$ (`MAE = 0.0033`, max $|\Delta| = 0.0118$).
   - **Convergence lock:** Both backends reached exact loss `0.0001` at Stage 4, Epoch 7.
   - **Validation ID accuracy:** `52.67% / 51.67% / 50.33%` (A100 pure PyTorch) vs. `52.00% / 51.00% / 52.33% / 52.00%` (L4 fused CUDA/Triton) — both strictly within the 50% chance band.

---

## 4. Honest OSF Preregistered Hypothesis Audit (H1–H5)
- **H1(a) (`pause >= h_100` on GPT-2 ID):** **FORMALLY FALSIFIED.** `h_100` beat `pause` by `+8.50pp` ($p=0.00068$, `65/31`) on both fresh seeds (`75.50%` vs. `67.00%` pooled, $p=1.04\times 10^{-6}$).
- **H1(b) (Causal bypass `< 3.0pp` under `cross_swap` & `k0_strip`):** **STRONGLY CONFIRMED.** `0/1,600` items flipped under `cross_swap` across `h_100` and `h_067_proj`; `k0_strip` shifted `+0.25pp` / `+0.00pp`. Together, H1(a)+H1(b) uncover the *Optimization-Scaffolding vs. Inference-Bypass Paradox*.
- **H2 (Pure Mamba-2 causal engagement `>= 10pp` under `cross_swap`):** **FALSIFIED (Zero-KV-Cache Collapse).** Verbal `cot` hit `91.25%` ID / `88.50%` OOD, while all silent arms collapsed to `53.25%–54.00%` (`cross_swap` `+0.75pp` / `+0.50pp`).
- **H3 (Walled GPT-2 causal engagement `>= 15pp`):** **ZERO-LEAKAGE CONFIRMED (`0.0`), CAUSAL ENGAGEMENT FALSIFIED AT CHANCE FLOOR** (`49.00%–51.38%`).
- **H4 (Walled `0.67L` > `1.00L` > `gist_1pass`):** **FALSIFIED (Null at Chance Floor)** (`p >= 0.200` pairwise).
- **H5 (Rosetta low-rank wire sweep `r in {128, 32, 8}` behind wall):** **FALSIFIED (Null at Chance Floor)** (`47.75%–52.00%`, all `p >= 0.071` vs. `r=768`).
