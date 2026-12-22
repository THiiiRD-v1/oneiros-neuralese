# OSF Preregistration Protocol — Oneiros Neuralese (Paper 5, Confirmatory Phase)

**Working Title:** Causal Bypass, Architectural Sequence Mixing, and Linear Bandwidth Limits in Continuous Latent Reasoning (*Oneiros Neuralese*)
**Author:** Joseph B. Tufano (Independent Researcher; Oneiros Loom Mechanistic Interpretability Study)
**Date Drafted:** December 19–20, 2026
**Registration Type:** Confirmatory study following an explicitly disclosed single-seed exploratory pilot
**Frozen Confirmatory Script:** `run2_confirmatory_v1_2.py`
**Frozen Script SHA-256:** `dca61f76b4304b60094c2ff3e927b9dfe2deca0e78c08203d159d89442681d2c`

---

## 1. Pilot Disclosure (Exploratory vs. Confirmatory Boundary)

An exploratory pilot (`run1_gpt2_v3`, GPT-2 124M, `seed=42`, $N_{\text{train}}=5{,}000$, $N_{\text{val}}=300$, $N_{\text{test\_id}}=400$ [2–4 hops], $N_{\text{test\_ood}}=400$ [5–6 hops]) was conducted prior to this registration and will be reported strictly as exploratory pilot data, never as confirmatory evidence:

- Explicit CoT (`cot`): `92.25%` ID / `90.75%` OOD.
- Direct-answer floor (`no_cot`): `50.25%` ID / `51.00%` OOD (chance = `50.0%`).
- Staged CoT-removal static `<pause>` control (`pause`, $k=4$, zero recurrence): `82.50%` ID / `52.75%` OOD.
- Staged latent recurrence arms ($k=4$): `h_067_proj` (`82.00%` ID / `50.00%` OOD), `h_100` (`78.00%` ID / `51.75%` OOD), `h_100_sphere` (`76.50%` ID / `50.75%` OOD).
- Causal slot-perturbation autopsy (`gate1_autopsy_results.json`, $n=400$ ID): across all three latent arms, cross-prompt latent vector swapping (`cross_swap`), zeroing (`zero`), and deleting all 4 latent slots (`k0_strip`) produced negligible accuracy changes (`-1.00pp` to `+0.25pp`, all exact McNemar $p \ge 0.125$), whereas logit-lens inspection showed `h_100_sphere` collapsing to a `'###'` fixed point (`p=1.000`, 60/60 items) while `h_067_proj` preserved a vertical `0.67L (h1) -> 1.00L (target)` circuit.

**Zero confirmatory data exist at registration time.** Confirmatory seeds (`101`, `202`), all Mamba-2 130M runs, all physically walled (`<eot>` two-phase) runs, and all low-rank bottleneck runs have not been executed on confirmatory seeds. (Only synthetic engineering checks on throwaway `seed=9999`, $N_{\text{train}}=160$, were executed to verify VRAM envelopes, hardware throughput, and zero-leakage assertions prior to locking `run2_confirmatory_v1_2.py`.)

---

## 2. Primary Confirmatory Hypotheses & Explicit Falsification Criteria

All primary evaluations use strictly disjoint ProsQA DAG splits generated per confirmatory seed (`seed=101` and `seed=202`):
- **Training splits:** $N_{\text{train}}=5{,}000$ (2–4 hops) for all GPT-2 experiments (Exp 1A, Exp 2, Exp 3); $N_{\text{train}}=3{,}000$ (2–4 hops) for Mamba-2 130M (Exp 1B) due to pure-PyTorch reference SSD scan throughput on L4 without custom CUDA kernels.
- **Held-out splits (identical across all arms, backbones, and experiments):** $N_{\text{val}}=300$ (2–4 hops, checkpoint selection only), $N_{\text{test\_id}}=400$ (2–4 hops), $N_{\text{test\_ood}}=400$ (5–6 hops).
- Every curriculum arm within a `(backbone, seed)` branches from an identical shared Stage-0 CoT checkpoint, with checkpoint selection strictly on `val_id` and exact two-sided McNemar tests + 95% Wilson confidence intervals on `test_id` ($n=400$ per seed).

### H1 — Transformer Latent-Bypass Replication (Exp 1A: GPT-2 124M, seeds `101`, `202`, $N_{\text{train}}=5{,}000$)
- **Prediction:** On fresh GPT-2 seeds, staged CoT-removal training (`pause`, `h_100`, `h_067_proj`) outperforms direct `no_cot` by `> 15pp` on `test_id`, yet unconstrained recurrence provides **no causal horizontal slot reliance**: (a) static `pause` matches or exceeds `h_100` (i.e., `h_100 - pause <= +2.0pp`), and (b) `cross_swap` and `k0_strip` perturbations on `h_100` and `h_067_proj` reduce `test_id` accuracy by `< 3.0pp` (mean across seeds).
- **Falsification:** H1 is falsified if unconstrained `h_100` or `h_067_proj` shows a statistically significant (`p < 0.01`, McNemar) causal `cross_swap` drop `>= 5.0pp` on fresh seeds, or beats `pause` by `>= 5.0pp` (`p < 0.01`) on both fresh seeds.

### H2 — Pure SSM (Zero KV-Cache) Causal Test (Exp 1B: `AntonV/mamba2-130m-hf`, seed `101`, $N_{\text{train}}=3{,}000$)
- **Question / Two-Sided Competing Predictions:** Unlike a Transformer, a pure Mamba-2 SSM (24L, $d=768$, 130M, 0% attention) has no KV-cache to directly attend backward over prompt tokens past the $k=4$ latent slots.
  - **H2a (Recurrent-State Engagement):** `h_100` and/or `h_067_proj` on Mamba-2 130M exhibits a significant causal drop (`>= 10.0pp`, McNemar $p < 0.01$) under `cross_swap` or `zero`, and outperforms static `pause` on `test_id` or `test_ood`.
  - **H2b (SSM State-Coasting Bypass):** Mamba-2 130M also exhibits `< 5.0pp` drop under `cross_swap`/`zero` (coasting its recurrent state across the 4 slots) and fails to beat `pause`.
- **Outcome Rule:** Both H2a and H2b are clean, reportable outcomes; we commit to reporting the exact observed drop and `pause` comparison regardless of direction.

### H3 — Physical `<eot>` Wall Enforces Genuine Causal Latent Channel (Exp 2: GPT-2 124M, seeds `101`, `202`, $N_{\text{train}}=5{,}000$)
- **Mechanism (Exact Phase-1 & Phase-2 Inputs):** Two-phase physical sequence split:
  - **Phase 1 (Encoder)** receives `[Premises + Full Query with Options A/B + \n + <bot> + slot_1..slot_k]` and emits differentiable latent vectors $Z = [Z_1, \dots, Z_k] \in \mathbb{R}^{B \times k \times d}$.
  - **Phase 2 (Decoder)** receives ONLY `[<bot>, Z_1..Z_k, <eot>, Bare Query + \n, Target]` with **zero premise tokens** anywhere in Phase 2's tensor (mathematically verified `wall_leak_max_diff == 0.0`). Because Phase 1 observes the original option order (`opt_a` vs. `opt_b`), it could in principle encode either semantic concept identity or a 1-bit positional pointer—making the Phase-2 `option_flip` test (H5.2) an active diagnostic of what $Z$ encodes.
- **Prediction:**
  1. Zero-leakage empirical verification: `k0_strip` behind the wall lands within chance (`45.0%–55.0%` on `test_id`).
  2. For every walled arm achieving `test_id >= 65.0%`, `cross_swap` causes a severe causal drop (`>= 15.0pp`, exact McNemar $p < 10^{-4}$), proving that task-relevant graph information is genuinely transmitted through $Z$.
- **Falsification:** H3 is falsified if `k0_strip` exceeds `56.0%` (indicating leakage) or if any walled arm achieves `>= 65.0%` ID accuracy with `< 10.0pp` drop under `cross_swap`.

### H4 — Recurrent Depth vs. Single-Pass Gist Compression Behind the Wall (Exp 2: GPT-2 124M, seeds `101`, `202`, $N_{\text{train}}=5{,}000$)
- **Comparison:** `h_067_proj_walled` (4 recurrent steps from `0.67L` + $W$) vs. `h_100_walled` (4 recurrent steps from raw `1.00L`) vs. `gist_1pass_walled` (1 single non-recurrent pass extracting 4 `<pause>` vectors at `0.67L` + $W$).
- **Primary Prediction:** Under the physical wall, `h_067_proj_walled` outperforms `h_100_walled` on `test_id` (especially 4-hop accuracy) by avoiding `1.00L`'s `'###'` fixed-point attractor.
- **Secondary Competing Test (Recurrence vs. 1-Pass Gist):** If `h_067_proj_walled` beats `gist_1pass_walled` by `>= 4.0pp` on `test_id` (McNemar $p < 0.05$ on both seeds) OR exceeds `60.0%` on 5–6 hop `test_ood` (beating `gist_1pass_walled` by `>= 5.0pp`), that supports genuine multi-step horizontal recurrence. If `gist_1pass_walled` matches or beats `h_067_proj_walled`, we explicitly report that 4-step recurrence behind the wall does not exceed 1-pass gist compression on this scale/dataset.

### H5 — Low-Rank Linear Bandwidth Limits Behind the Wall (Exp 3: GPT-2 124M, seed `101` [+ seed `202` if compute budget permits], $N_{\text{train}}=5{,}000$)
- **Design:** Factorize $W_{0.67L \to 0} = B A$ (semi-orthogonal initialization, exact rank $r$) across $r \in \{8, 32, 128, 768\}$ (`h_067_r8_walled`, `h_067_r32_walled`, `h_067_r128_walled`, vs. full-rank `h_067_proj_walled` from Exp 2).
- **Primary Measurement & Falsifiable Test:**
  1. Measure `test_id`, 4-hop ID, and `test_ood` accuracy as a function of rank $r$, plus empirical effective SVD rank (participation ratio) of full-rank $Z$.
  2. **Semantic vs. 1-Bit Pointer Diagnostic (`option_flip`):** Because Phase 1 observes `[Premises + Full Query with Options A/B]` (including the original `opt_a`/`opt_b` order), we hold Phase 1's $Z$ fixed and swap option order (`opt_a <-> opt_b`) solely in Phase 2's bare query (`Is <Entity> a <opt_b> or <opt_a>?`). If `option_flip` accuracy stays near `clean` ID accuracy, $Z$ encodes semantic concept identity; if it drops near `1 - clean_acc`, $Z$ encodes a 1-bit positional pointer ("first vs. second option").
  3. **Bandwidth Regularization Test:** We test whether an intermediate rank ($r \in \{32, 128\}$) improves `test_ood` or 4-hop `test_id` over $r=768$ (noise-filtering hypothesis), OR whether accuracy degrades monotonically with decreasing $r$ (null/monotonic-compression hypothesis).

---

## 3. Exact Experimental Protocol & Hyperparameters

- **Backbones:** `gpt2` (12L, $d=768$, 124M) and `AntonV/mamba2-130m-hf` (24L, $d=768$, 130M pure SSM).
- **Training Sizes:** $N_{\text{train}}=5{,}000$ for GPT-2 (Exp 1A, Exp 2, Exp 3); $N_{\text{train}}=3{,}000$ for Mamba-2 130M (Exp 1B, passed via `--n-train 3000` without altering the frozen script).
- **Training Schedule:** Effective batch size `32` (`bs=16 x accum=2` for 1-pass GPT-2 arms; `bs=8 x accum=4` for 4-step recurrent GPT-2 arms; `bs=8 x accum=4` [1-pass] / `bs=2 x accum=16` [4-step recurrent] for Mamba-2 130M on 24GB L4), AdamW (`lr=1e-4`, `weight_decay=0.01`), cosine LR schedule with 10% warmup, gradient clipping `1.0`, `bf16` AMP + TF32 on Ada Lovelace L4.
- **Stage Schedule:** Shared Stage 0 (`5` ep CoT with `<bot><eot>`), Stages 1–3 (`2` ep each, progressive CoT-step removal with $n_{\text{lat}} = 1, 2, 3$), Stage 4 (`8` ep, $k=4$, answer-only loss; best checkpoint selected on `val_id` evaluated every 2 epochs). `no_cot` and `cot` train for matched single-stage `13` epochs (`5 + 8`).
- **Evaluation & Statistical Reporting:**
  - All `test_id` ($n=400$) and `test_ood` ($n=400$) evaluations are strictly held out and executed once on the `val_id`-selected checkpoint.
  - Every arm reports: `test_id` accuracy + 95% Wilson CI + per-hop breakdown (2/3/4h), `test_ood` accuracy + 95% Wilson CI + per-hop breakdown (5/6h), `test_ood_kplus2` ($k=6$), forced-answer logit margin, full perturbation suite (`cross_swap`, `noise`, `zero`, `k0_strip`, and `option_flip` for walled arms) with exact two-sided McNemar $p$-values, SVD participation ratio of $Z$, and 60-item logit-lens summaries.
  - No post-hoc arm dropping, seed filtering, or cherry-picking: every executed arm and seed will be published in full alongside raw JSON outputs and per-item correctness arrays.

---

## 4. Exploratory / Secondary Analyses (Clearly Labeled as Non-Confirmatory)

Any follow-up diagnostics beyond H1–H5—such as training a linear probe on $Z$ for intermediate hop concepts, testing $k=6$ equal-FLOP walled recurrence, or probing walled latent vectors with the frozen Paper 4 polygraph—will be explicitly labeled **Exploratory** in the manuscript. Any deviation required by hardware/compute constraints will be recorded in a dated **Transparent Changes** addendum prior to executing the affected confirmatory arm.
