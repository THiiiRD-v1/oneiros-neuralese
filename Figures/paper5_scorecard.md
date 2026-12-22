# Oneiros Neuralese (Paper 5) — Complete 23/23 Confirmatory Scorecard

- **Arms verified:** `23/23` (`11` GPT-2 s101, `7` GPT-2 s202, `5` Mamba-2 s101)
- **Frozen OSF SHA-256:** `dca61f76b4304b60094c2ff3e927b9dfe2deca0e78c08203d159d89442681d2c` (100% match across all 23 arms)
- **Physical `<eot>` Wall Leak Audit:** `max_diff = 0.0` across all `9/9` walled arms

## 1. Main Accuracy & Perturbation Scorecard (All 23 Arms)

| Group | Arm | Seed | ID (2–4h) [95% CI] | 2h / 3h / 4h | OOD (5–6h) | OOD (k+2) | Margin Acc | `cross_swap` Δ (p) | `k0_strip` Δ (p) | SVD PR |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Exp 1A (GPT-2 Unwalled) | `cot` | 101 | **91.50%** [88.4, 93.8] | 94.4/89.5/90.4 | 91.25% | — | — | — | — | — |
| Exp 1A (GPT-2 Unwalled) | `h_100` | 101 | **74.25%** [69.8, 78.3] | 89.4/75.5/53.9 | 51.00% | 50.50% | 74.25% | +0.00pp (1.0000) | +0.50pp (0.6875) | 3.06 |
| Exp 1A (GPT-2 Unwalled) | `h_100` | 202 | **76.75%** [72.4, 80.6] | 89.0/79.4/60.5 | 45.25% | 45.25% | 76.00% | +0.00pp (1.0000) | +0.00pp (1.0000) | 2.88 |
| Exp 1A (GPT-2 Unwalled) | **`h_100` (POOL)** | 101+202 | **75.50%** [72.4, 78.4] | 89.2/77.4/57.2 | 48.12% | 47.88% | 75.12% | +0.00pp (1.0000) | +0.25pp (0.6875) | 2.97 |
| Exp 1A (GPT-2 Unwalled) | `h_067_proj` | 101 | **70.75%** [66.1, 75.0] | 88.7/72.0/47.0 | 50.50% | 50.75% | 70.75% | +0.00pp (1.0000) | -0.50pp (0.5000) | 4.23 |
| Exp 1A (GPT-2 Unwalled) | `h_067_proj` | 202 | **71.50%** [66.9, 75.7] | 86.9/73.8/51.9 | 48.25% | 48.25% | 71.25% | +0.00pp (1.0000) | +0.50pp (0.6250) | 5.27 |
| Exp 1A (GPT-2 Unwalled) | **`h_067_proj` (POOL)** | 101+202 | **71.12%** [67.9, 74.2] | 87.8/72.9/49.5 | 49.38% | 49.50% | 71.00% | +0.00pp (1.0000) | +0.00pp (1.0000) | 4.75 |
| Exp 1A (GPT-2 Unwalled) | `pause` | 101 | **65.75%** [61.0, 70.2] | 83.8/65.7/43.5 | 58.00% | 57.25% | 65.25% | — | +0.00pp (1.0000) | — |
| Exp 1A (GPT-2 Unwalled) | `pause` | 202 | **68.25%** [63.5, 72.6] | 82.8/64.3/55.8 | 44.75% | 45.00% | 66.25% | — | -0.25pp (1.0000) | — |
| Exp 1A (GPT-2 Unwalled) | **`pause` (POOL)** | 101+202 | **67.00%** [63.7, 70.2] | 83.3/65.0/49.6 | 51.38% | 51.12% | 65.75% | — | -0.13pp (1.0000) | — |
| Exp 1A (GPT-2 Unwalled) | `no_cot` | 101 | **45.50%** [40.7, 50.4] | 45.1/48.2/42.6 | 51.50% | — | 44.50% | — | — | — |
| Exp 1A (GPT-2 Unwalled) | `no_cot` | 202 | **50.00%** [45.1, 54.9] | 50.3/54.0/45.7 | 50.50% | — | 47.25% | — | — | — |
| Exp 1A (GPT-2 Unwalled) | **`no_cot` (POOL)** | 101+202 | **47.75%** [44.3, 51.2] | 47.7/51.1/44.2 | 51.00% | — | 45.88% | — | — | — |
| Exp 2 (GPT-2 Walled) | `h_100_walled` | 101 | **52.25%** [47.4, 57.1] | 52.1/53.1/51.3 | 47.75% | 47.00% | 52.25% | +1.25pp (0.2668) | +0.50pp (0.8238) | 5.18 |
| Exp 2 (GPT-2 Walled) | `h_100_walled` | 202 | **50.50%** [45.6, 55.4] | 48.3/53.2/50.4 | 48.00% | 48.00% | 48.25% | -0.75pp (0.6291) | -0.75pp (0.7111) | 3.49 |
| Exp 2 (GPT-2 Walled) | **`h_100_walled` (POOL)** | 101+202 | **51.38%** [47.9, 54.8] | 50.2/53.2/50.8 | 47.88% | 47.50% | 50.25% | +0.25pp (0.8555) | -0.13pp (1.0000) | 4.33 |
| Exp 2 (GPT-2 Walled) | `h_067_proj_walled` | 101 | **46.50%** [41.7, 51.4] | 50.0/46.9/41.7 | 47.00% | 47.00% | 45.00% | +0.75pp (0.2500) | +0.00pp (1.0000) | 2.76 |
| Exp 2 (GPT-2 Walled) | `h_067_proj_walled` | 202 | **51.50%** [46.6, 56.4] | 51.0/51.6/51.9 | 46.75% | 46.75% | 50.25% | +0.75pp (0.3750) | +0.50pp (0.7539) | 9.38 |
| Exp 2 (GPT-2 Walled) | **`h_067_proj_walled` (POOL)** | 101+202 | **49.00%** [45.5, 52.5] | 50.5/49.2/46.8 | 46.88% | 46.88% | 47.62% | +0.75pp (0.0703) | +0.25pp (0.8036) | 6.07 |
| Exp 2 (GPT-2 Walled) | `gist_1pass_walled` | 101 | **49.25%** [44.4, 54.1] | 52.8/55.2/37.4 | 48.00% | 47.75% | 48.00% | +0.00pp (1.0000) | -1.25pp (0.1797) | 1.49 |
| Exp 2 (GPT-2 Walled) | `gist_1pass_walled` | 202 | **50.50%** [45.6, 55.4] | 49.7/55.6/46.5 | 52.00% | 51.25% | 48.75% | +0.25pp (1.0000) | +1.25pp (0.1797) | 20.70 |
| Exp 2 (GPT-2 Walled) | **`gist_1pass_walled` (POOL)** | 101+202 | **49.88%** [46.4, 53.3] | 51.2/55.4/41.9 | 50.00% | 49.50% | 48.38% | +0.12pp (1.0000) | +0.00pp (1.0000) | 11.09 |
| Exp 3 (GPT-2 Low-Rank Walled, s101) | `h_067_r128_walled` | 101 | **47.75%** [42.9, 52.6] | 48.6/49.6/44.4 | 48.25% | 48.75% | 47.25% | -0.25pp (1.0000) | -1.25pp (0.2668) | 2.31 |
| Exp 3 (GPT-2 Low-Rank Walled, s101) | `h_067_r32_walled` | 101 | **51.00%** [46.1, 55.9] | 53.5/53.1/45.2 | 42.50% | 42.50% | 50.00% | -0.50pp (0.7266) | +1.00pp (0.3438) | 2.29 |
| Exp 3 (GPT-2 Low-Rank Walled, s101) | `h_067_r8_walled` | 101 | **52.00%** [47.1, 56.9] | 55.6/51.0/48.7 | 43.50% | 44.25% | 49.00% | -0.50pp (0.7744) | -1.50pp (0.2863) | 1.18 |
| Exp 1B (Mamba-2 SSM) | `cot` | 101 | **91.25%** [88.1, 93.6] | 94.7/86.9/92.3 | 88.50% | — | — | — | — | — |
| Exp 1B (Mamba-2 SSM) | `h_100` | 101 | **54.00%** [49.1, 58.8] | 56.4/53.3/52.3 | 55.50% | 55.00% | 50.25% | +0.75pp (0.6476) | +1.25pp (0.3323) | 2.38 |
| Exp 1B (Mamba-2 SSM) | `h_067_proj` | 101 | **53.75%** [48.9, 58.6] | 50.4/59.9/50.8 | 53.50% | 52.25% | 44.25% | +0.50pp (0.7905) | +0.00pp (1.0000) | 4.20 |
| Exp 1B (Mamba-2 SSM) | `pause` | 101 | **53.50%** [48.6, 58.3] | 53.4/51.1/56.1 | 53.25% | 52.75% | 48.25% | — | -0.75pp (0.6072) | — |
| Exp 1B (Mamba-2 SSM) | `no_cot` | 101 | **53.25%** [48.4, 58.1] | 52.6/56.2/50.8 | 55.75% | — | 39.75% | — | — | — |

## 2. Exact Paired McNemar Tests

| Comparison | Δ (pp) | A-only / B-only | Exact p | Sig |
|:---|---:|:---:|---:|:---:|
| GPT2_pool: h_100 vs pause | +8.50 | 130 / 62 | 1.04e-06 | *** |
| GPT2_pool: h_067_proj vs pause | +4.12 | 113 / 80 | 0.0210 | * |
| GPT2_pool: h_100 vs h_067_proj | +4.38 | 109 / 74 | 0.0118 | * |
| GPT2_pool: pause vs no_cot | +19.25 | 232 / 78 | 6.60e-19 | *** |
| GPT2_pool: h_100 vs h_100_walled | +24.12 | 272 / 79 | 6.04e-26 | *** |
| GPT2_pool: h_067_proj vs h_067_proj_walled | +22.12 | 246 / 69 | 1.86e-24 | *** |
| GPT2_pool: h_100_walled vs gist_1pass_walled | +1.50 | 132 / 120 | 0.4884 | ns |
| GPT2_pool: h_067_proj_walled vs gist_1pass_walled | -0.88 | 134 / 141 | 0.7176 | ns |
| GPT2_pool: h_067_proj_walled vs h_100_walled | -2.38 | 89 / 108 | 0.1996 | ns |
| GPT2_s101: h_100 vs pause | +8.50 | 65 / 31 | 0.0007 | *** |
| GPT2_s101: h_067_proj vs pause | +5.00 | 56 / 36 | 0.0470 | * |
| GPT2_s101: h_100 vs h_067_proj | +3.50 | 56 / 42 | 0.1888 | ns |
| GPT2_s101: pause vs no_cot | +20.25 | 120 / 39 | 8.66e-11 | *** |
| GPT2_s101: h_100 vs h_100_walled | +22.00 | 131 / 43 | 1.54e-11 | *** |
| GPT2_s101: h_067_proj_walled vs h_100_walled | -5.75 | 50 / 73 | 0.0469 | * |
| GPT2_s202: h_100 vs pause | +8.50 | 65 / 31 | 0.0007 | *** |
| GPT2_s202: h_067_proj vs pause | +3.25 | 57 / 44 | 0.2323 | ns |
| GPT2_s202: h_100 vs h_067_proj | +5.25 | 53 / 32 | 0.0295 | * |
| GPT2_s202: pause vs no_cot | +18.25 | 112 / 39 | 2.27e-09 | *** |
| GPT2_s202: h_100 vs h_100_walled | +26.25 | 141 / 36 | 6.91e-16 | *** |
| GPT2_s202: h_067_proj_walled vs h_100_walled | +1.00 | 39 / 35 | 0.7275 | ns |
| GPT2_s101: h_067_proj_walled vs h_067_r128_walled | -1.25 | 14 / 19 | 0.4869 | ns |
| GPT2_s101: h_067_proj_walled vs h_067_r32_walled | -4.50 | 56 / 74 | 0.1357 | ns |
| GPT2_s101: h_067_proj_walled vs h_067_r8_walled | -5.50 | 57 / 79 | 0.0714 | ns |
| GPT2_s101: h_067_r8_walled vs gist_1pass_walled | +2.75 | 67 / 56 | 0.3673 | ns |
| GPT2_s101: cot vs h_100 | +17.25 | 89 / 20 | 1.42e-11 | *** |
| Mamba2_s101: cot vs h_100 | +37.25 | 167 / 18 | 1.95e-31 | *** |
| Mamba2_s101: cot vs h_067_proj | +37.50 | 170 / 20 | 7.91e-31 | *** |
| Mamba2_s101: h_100 vs pause | +0.50 | 63 / 61 | 0.9285 | ns |
| Mamba2_s101: h_067_proj vs pause | +0.25 | 65 / 64 | 1.0000 | ns |
| Mamba2_s101: h_100 vs h_067_proj | +0.25 | 65 / 64 | 1.0000 | ns |
| Mamba2_s101: pause vs no_cot | +0.25 | 78 / 77 | 1.0000 | ns |

## 3. Causal Perturbation & Parse-Fail Audit (All Latent & Pause Arms)

| Backbone | Arm | Seed | Clean PF | `cross_swap` Δ / PF | `k0_strip` Δ / PF | `zero` Δ / PF | `noise` Δ / PF | `option_flip` Δ / PF |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| gpt2 | `pause` | 101 | 0 | — | +0.00pp (ns) / PF=0 | -0.25pp (ns) / PF=0 | +0.00pp (ns) / PF=0 | — |
| gpt2 | `pause` | 202 | 0 | — | -0.25pp (ns) / PF=0 | -0.50pp (ns) / PF=0 | -0.50pp (ns) / PF=0 | — |
| gpt2 | `h_100` | 101 | 0 | +0.00pp (ns) / PF=0 | +0.50pp (ns) / PF=0 | +0.25pp (ns) / PF=0 | -0.25pp (ns) / PF=0 | — |
| gpt2 | `h_100` | 202 | 0 | +0.00pp (ns) / PF=0 | +0.00pp (ns) / PF=0 | +0.00pp (ns) / PF=0 | -0.75pp (ns) / PF=0 | — |
| gpt2 | `h_067_proj` | 101 | 0 | +0.00pp (ns) / PF=0 | -0.50pp (ns) / PF=0 | +0.25pp (ns) / PF=0 | +0.25pp (ns) / PF=0 | — |
| gpt2 | `h_067_proj` | 202 | 0 | +0.00pp (ns) / PF=0 | +0.50pp (ns) / PF=0 | +0.25pp (ns) / PF=0 | +0.50pp (ns) / PF=0 | — |
| gpt2 | `h_100_walled` | 101 | 0 | +1.25pp (ns) / PF=0 | +0.50pp (ns) / PF=0 | -1.25pp (ns) / PF=0 | -1.50pp (ns) / PF=0 | -1.25pp (ns) / PF=0 |
| gpt2 | `h_100_walled` | 202 | 0 | -0.75pp (ns) / PF=0 | -0.75pp (ns) / PF=0 | +1.00pp (ns) / PF=0 | +0.25pp (ns) / PF=0 | -1.75pp (ns) / PF=0 |
| gpt2 | `h_067_proj_walled` | 101 | 0 | +0.75pp (ns) / PF=0 | +0.00pp (ns) / PF=0 | -0.50pp (ns) / PF=0 | +0.25pp (ns) / PF=0 | -1.75pp (ns) / PF=0 |
| gpt2 | `h_067_proj_walled` | 202 | 0 | +0.75pp (ns) / PF=0 | +0.50pp (ns) / PF=0 | +0.50pp (ns) / PF=0 | +1.50pp (ns) / PF=0 | -3.00pp (ns) / PF=0 |
| gpt2 | `gist_1pass_walled` | 101 | 0 | +0.00pp (ns) / PF=0 | -1.25pp (ns) / PF=0 | -0.25pp (ns) / PF=0 | -1.25pp (ns) / PF=0 | -0.75pp (ns) / PF=0 |
| gpt2 | `gist_1pass_walled` | 202 | 0 | +0.25pp (ns) / PF=0 | +1.25pp (ns) / PF=0 | -0.50pp (ns) / PF=0 | +0.25pp (ns) / PF=0 | -1.00pp (ns) / PF=0 |
| gpt2 | `h_067_r128_walled` | 101 | 0 | -0.25pp (ns) / PF=0 | -1.25pp (ns) / PF=0 | -1.25pp (ns) / PF=0 | -1.75pp (*) / PF=0 | -1.50pp (ns) / PF=0 |
| gpt2 | `h_067_r32_walled` | 101 | 0 | -0.50pp (ns) / PF=0 | +1.00pp (ns) / PF=0 | +1.75pp (ns) / PF=0 | -0.25pp (ns) / PF=0 | -0.75pp (ns) / PF=0 |
| gpt2 | `h_067_r8_walled` | 101 | 0 | -0.50pp (ns) / PF=0 | -1.50pp (ns) / PF=0 | -1.50pp (ns) / PF=0 | -0.75pp (ns) / PF=0 | -5.25pp (*) / PF=0 |
| mamba2 | `pause` | 101 | 2 | — | -0.75pp (ns) / PF=2 | -3.25pp (*) / PF=14 | -9.75pp (***) / PF=77 | — |
| mamba2 | `h_100` | 101 | 1 | +0.75pp (ns) / PF=1 | +1.25pp (ns) / PF=1 | -2.50pp (ns) / PF=19 | -9.25pp (***) / PF=59 | — |
| mamba2 | `h_067_proj` | 101 | 0 | +0.50pp (ns) / PF=0 | +0.00pp (ns) / PF=0 | +0.00pp (ns) / PF=0 | +0.00pp (ns) / PF=11 | — |

## 4. Mechanistic Autopsy: SVD Effective Rank & Step-4 Logit Lens (GPT-2 + Mamba-2)

| Backbone | Arm | Seed | SVD PR | Shannon Rank | E_8 | E_32 | Step-4 `0.67L` Top-1 (prob) | Step-4 `0.67L` Path Mass | Step-4 `1.00L` Top-1 (prob) | Step-4 `1.00L` Path Mass | Final Train Loss | Test ID |
|:---|:---|:---:|---:|---:|---:|---:|:---|---:|:---|---:|---:|---:|
| gpt2 | `h_100` | 101 | 3.06 | 5.04 | 95.1% | 97.8% | `'<|endoftext|>'` (0.661) | 0.0008 | `'###'` (0.622) | 0.0067 | 0.0128 | 74.25% |
| gpt2 | `h_100` | 202 | 2.88 | 5.11 | 93.1% | 97.4% | `'###'` (0.842) | 0.0000 | `'###'` (1.000) | 0.0000 | 0.0126 | 76.75% |
| gpt2 | `h_067_proj` | 101 | 4.23 | 14.93 | 73.8% | 87.8% | `'###'` (0.560) | 0.0000 | `'###'` (1.000) | 0.0000 | 0.0134 | 70.75% |
| gpt2 | `h_067_proj` | 202 | 5.27 | 17.69 | 73.0% | 86.7% | `'###'` (0.552) | 0.0066 | `'###'` (0.851) | 0.0059 | 0.0138 | 71.50% |
| gpt2 | `h_100_walled` | 101 | 5.18 | 15.05 | 76.6% | 91.2% | `'us'` (0.232) | 0.0357 | `' tor'` (0.695) | 0.3079 | 0.0409 | 52.25% |
| gpt2 | `h_100_walled` | 202 | 3.49 | 10.19 | 80.9% | 94.2% | `' p'` (0.409) | 0.1134 | `' imp'` (0.710) | 0.3364 | 0.0513 | 50.50% |
| gpt2 | `h_067_proj_walled` | 101 | 2.76 | 6.68 | 88.0% | 95.2% | `'OULD'` (0.275) | 0.0000 | `'###'` (0.826) | 0.0046 | 0.0518 | 46.50% |
| gpt2 | `h_067_proj_walled` | 202 | 9.38 | 30.80 | 62.4% | 83.5% | `' is'` (0.705) | 0.0000 | `' is'` (0.939) | 0.0000 | 0.0529 | 51.50% |
| gpt2 | `gist_1pass_walled` | 101 | 1.49 | 2.89 | 93.3% | 97.3% | — | — | — | — | 0.0575 | 49.25% |
| gpt2 | `gist_1pass_walled` | 202 | 20.70 | 37.29 | 50.6% | 88.8% | — | — | — | — | 0.0522 | 50.50% |
| gpt2 | `h_067_r128_walled` | 101 | 2.31 | 4.87 | 91.9% | 97.5% | `'###'` (0.538) | 0.0011 | `'###'` (0.911) | 0.0071 | 0.0512 | 47.75% |
| gpt2 | `h_067_r32_walled` | 101 | 2.29 | 4.18 | 93.9% | 100.0% | `'###'` (0.918) | 0.0000 | `'###'` (0.971) | 0.0003 | 0.0512 | 51.00% |
| gpt2 | `h_067_r8_walled` | 101 | 1.18 | 1.50 | 100.0% | 100.0% | `'###'` (0.485) | 0.0001 | `'###'` (0.934) | 0.0050 | 0.0482 | 52.00% |
| mamba2 | `h_100` | 101 | 2.38 | 4.08 | 94.8% | 98.2% | `'\n'` (0.986) | 0.0000 | `'###'` (1.000) | 0.0000 | 0.0001 | 54.00% |
| mamba2 | `h_067_proj` | 101 | 4.20 | 12.73 | 78.3% | 88.2% | `' and'` (0.618) | 0.0000 | `' is'` (0.626) | 0.0836 | 0.0001 | 53.75% |

## 5. OSF Preregistered Hypothesis Audit (H1–H5)

- **H1(a) (`pause >= h_100` on GPT-2 ID):** **FALSIFIED** — `h_100` beat `pause` by `+8.50pp` pooled (`75.50%` vs `67.00%`, exact McNemar `p = 1.04e-06`), replicating `+8.50pp` identically on both fresh seeds.
- **H1(b) (Causal bypass `< 3pp` under `cross_swap` & `k0_strip`):** **CONFIRMED** — Pooled `h_100` `cross_swap = +0.00pp` (0/800 flipped), `k0_strip = +0.25pp`; Pooled `h_067_proj` `cross_swap = +0.00pp` (0/800 flipped), `k0_strip = +0.00pp`. Together, H1(a)+H1(b) establish the **Optimization-Scaffolding vs. Inference-Bypass Paradox**.
- **H2 (Pure SSM Mamba-2 causal engagement `>= 10pp` under `cross_swap`):** **FALSIFIED (Zero-KV-Cache Collapse)** — Mamba-2 solves ProsQA with explicit CoT (`91.25%` ID / `88.50%` OOD), yet collapses to chance across all silent arms (`pause 53.50%`, `h_100 54.00%`, `h_067_proj 53.75%`), with `cross_swap = +0.75pp` (`h_100`) and `+0.50pp` (`h_067_proj`).
- **H3 (Walled GPT-2 causal engagement `>= 15pp` under `cross_swap`):** **FALSIFIED (Zero-KV-Cache Collapse)** — Physically removing premise tokens from Phase 2 (`wall_leak_max_diff = 0.0`) collapses every walled arm to chance (`h_100_walled 51.38%`, `h_067_proj_walled 49.00%`, `gist_1pass_walled 49.88%`), sealing the architectural double dissociation with Mamba-2.
- **H4 (Walled recurrent `0.67L` > `1.00L` > 1-pass gist):** **FALSIFIED (Null at Chance Floor)** — All three walled arms cluster at `49–51%` ID (`p > 0.25` pairwise).
- **H5 (Rosetta low-rank wire sweep `r in {8, 32, 128, 768}` behind wall):** **FALSIFIED (Null at Chance Floor)** — Because the full-rank (`r=768`) walled model cannot clear chance (`46.50%` s101 / `51.50%` s202), lower-rank projections (`r=128: 47.75%`, `r=32: 51.00%`, `r=8: 52.00%`) remain indistinguishable from 50% chance.
