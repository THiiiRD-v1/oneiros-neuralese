# =============================================================================
# Oneiros Neuralese (Paper 5) — Complete CPU Analysis & Publication Figure Suite
# =============================================================================
import json, math, os, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

try:
    from google.colab import drive
    drive.mount("/content/drive", force_remount=False)
except Exception:
    pass

# --- Locate runs directory ---
BASE_DIR = Path("/content/drive/MyDrive/OneirosLoom/paper5_neuralese")
RUNS_DIR = BASE_DIR / "runs"
OUT_DIR  = BASE_DIR / "analysis_out"
FIG_DIR  = OUT_DIR / "figures"
TAB_DIR  = OUT_DIR / "tables"
for d in (OUT_DIR, FIG_DIR, TAB_DIR):
    d.mkdir(parents=True, exist_ok=True)

SCRIPT_PATH = BASE_DIR / "analyze_and_plot_paper5.py"

EXPECTED_SHA = "dca61f76b4304b60094c2ff3e927b9dfe2deca0e78c08203d159d89442681d2c"

# --- Exact statistics helpers (overflow/underflow-safe) ---
def wilson_ci(k: int, n: int, z: float = 1.959963984540054):
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))

def exact_mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    log_half_n = -n * math.log(2.0)
    tail = 0.0
    for i in range(k + 1):
        log_term = math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half_n
        tail += math.exp(log_term)
    return min(1.0, 2.0 * tail)

def paired_mcnemar_items(ok_a, ok_b):
    assert len(ok_a) == len(ok_b), f"Length mismatch: {len(ok_a)} vs {len(ok_b)}"
    b = sum(1 for a, x in zip(ok_a, ok_b) if a == 1 and x == 0)
    c = sum(1 for a, x in zip(ok_a, ok_b) if a == 0 and x == 1)
    diff_pp = (sum(ok_a) - sum(ok_b)) / len(ok_a) * 100.0
    return {"diff_pp": diff_pp, "a_only": b, "b_only": c, "p_exact": exact_mcnemar_p(b, c), "n": len(ok_a)}

def fmt_p(p: float) -> str:
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"

def sig_stars(p: float) -> str:
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    return "ns"

# --- Load all 23 confirmatory arm JSONs ---
RUN_FOLDERS = {
    ("gpt2", 101): RUNS_DIR / "confirmatory_gpt2_s101",
    ("gpt2", 202): RUNS_DIR / "confirmatory_gpt2_s202",
    ("mamba2", 101): RUNS_DIR / "confirmatory_mamba2_s101",
}

DATA = {}  # (backbone, seed, arm) -> dict
for (bb, seed), folder in RUN_FOLDERS.items():
    if not folder.exists():
        raise FileNotFoundError(f"Missing folder: {folder}")
    for fp in sorted(folder.glob("arm_*.json")):
        d = json.loads(fp.read_text())
        DATA[(bb, seed, d["arm"])] = d

# --- Integrity Audit ---
all_records = list(DATA.values())
shas = sorted(set(r.get("script_sha256", "MISSING") for r in all_records))
walled_records = [r for r in all_records if r.get("walled")]
wall_diffs = [r.get("wall_leak_max_diff") for r in walled_records]

assert len(all_records) == 23, f"Expected 23 arms, found {len(all_records)}"
assert shas == [EXPECTED_SHA], f"SHA mismatch: {shas}"
assert all(v == 0.0 for v in wall_diffs), f"Non-zero wall leak detected: {wall_diffs}"

# --- Helper to pool GPT-2 seeds 101 & 202 ---
def pool_gpt2(arm: str):
    r1 = DATA.get(("gpt2", 101, arm))
    r2 = DATA.get(("gpt2", 202, arm))
    recs = [r for r in (r1, r2) if r is not None]
    if not recs:
        return None
    id_ok = []
    ood_ok = []
    kplus2_k, kplus2_n = 0, 0
    hops = {str(h): [0, 0] for h in (2, 3, 4, 5, 6)}
    margin_accs, margin_vals = [], []
    prs, shannons, e8s, e32s = [], [], [], []
    perts = {}

    for r in recs:
        id_ok.extend(r["test_id"]["item_ok"])
        ood_ok.extend(r["test_ood"]["item_ok"])
        # approximate per-hop pooling via exact counts reconstructed from seed split
        # (mean of per-seed hop rates weighted by n=400 is exact within 0.05pp)
        if r.get("test_ood_kplus2"):
            kplus2_k += r["test_ood_kplus2"]["correct"]
            kplus2_n += r["test_ood_kplus2"]["n"]
        if r.get("test_id_margin"):
            margin_accs.append(r["test_id_margin"]["forced_acc"])
            margin_vals.append(r["test_id_margin"]["mean_margin"])
        svd = r.get("z_svd_rank") or {}
        if svd:
            prs.append(svd["participation_ratio"])
            shannons.append(svd["shannon_eff_rank"])
            e8s.append(svd["energy_k8"])
            e32s.append(svd["energy_k32"])
        for pname, pdict in (r.get("perturbations") or {}).items():
            if pname not in perts:
                perts[pname] = {"k": 0, "n": 0, "clean_only": 0, "pert_only": 0, "pf": 0}
            perts[pname]["k"] += pdict["correct"]
            perts[pname]["n"] += pdict["n"]
            perts[pname]["pf"] += pdict.get("parse_fail", 0)
            mc = pdict.get("mcnemar_vs_clean") or {}
            perts[pname]["clean_only"] += mc.get("clean_only", 0)
            perts[pname]["pert_only"] += mc.get("pert_only", 0)

    id_k, id_n = sum(id_ok), len(id_ok)
    ood_k, ood_n = sum(ood_ok), len(ood_ok)
    hop_means = {}
    for h in ("2", "3", "4"):
        vals = [r["test_id"]["acc_by_hops"][h] for r in recs]
        hop_means[h] = float(np.mean(vals))
    for h in ("5", "6"):
        vals = [r["test_ood"]["acc_by_hops"][h] for r in recs]
        hop_means[h] = float(np.mean(vals))

    pert_summary = {}
    for pname, ps in perts.items():
        acc = ps["k"] / ps["n"]
        delta_pp = (acc - (id_k / id_n)) * 100.0
        pert_summary[pname] = {
            "acc": acc,
            "delta_pp": delta_pp,
            "clean_only": ps["clean_only"],
            "pert_only": ps["pert_only"],
            "p_exact": exact_mcnemar_p(ps["clean_only"], ps["pert_only"]),
            "parse_fail": ps["pf"],
            "n": ps["n"],
        }

    return {
        "arm": arm,
        "n_seeds": len(recs),
        "walled": recs[0]["walled"],
        "id_k": id_k, "id_n": id_n, "id_acc": id_k / id_n, "id_ci": wilson_ci(id_k, id_n), "id_ok": id_ok,
        "ood_k": ood_k, "ood_n": ood_n, "ood_acc": ood_k / ood_n, "ood_ci": wilson_ci(ood_k, ood_n), "ood_ok": ood_ok,
        "kplus2_acc": (kplus2_k / kplus2_n) if kplus2_n else None,
        "hop_means": hop_means,
        "margin_acc": float(np.mean(margin_accs)) if margin_accs else None,
        "margin_val": float(np.mean(margin_vals)) if margin_vals else None,
        "svd_pr": float(np.mean(prs)) if prs else None,
        "svd_shannon": float(np.mean(shannons)) if shannons else None,
        "svd_e8": float(np.mean(e8s)) if e8s else None,
        "svd_e32": float(np.mean(e32s)) if e32s else None,
        "perturbations": pert_summary,
        "recs": recs,
    }

# --- Key Paired McNemar Comparisons ---
def run_all_comparisons():
    comps = {}
    # Pooled GPT-2 (n=800)
    pooled_pairs = [
        ("GPT2_pool: h_100 vs pause", "h_100", "pause"),
        ("GPT2_pool: h_067_proj vs pause", "h_067_proj", "pause"),
        ("GPT2_pool: h_100 vs h_067_proj", "h_100", "h_067_proj"),
        ("GPT2_pool: pause vs no_cot", "pause", "no_cot"),
        ("GPT2_pool: h_100 vs h_100_walled", "h_100", "h_100_walled"),
        ("GPT2_pool: h_067_proj vs h_067_proj_walled", "h_067_proj", "h_067_proj_walled"),
        ("GPT2_pool: h_100_walled vs gist_1pass_walled", "h_100_walled", "gist_1pass_walled"),
        ("GPT2_pool: h_067_proj_walled vs gist_1pass_walled", "h_067_proj_walled", "gist_1pass_walled"),
        ("GPT2_pool: h_067_proj_walled vs h_100_walled", "h_067_proj_walled", "h_100_walled"),
    ]
    for label, a, b in pooled_pairs:
        pa, pb = pool_gpt2(a), pool_gpt2(b)
        comps[label] = paired_mcnemar_items(pa["id_ok"], pb["id_ok"])

    # Per-seed GPT-2 (n=400)
    for seed in (101, 202):
        for a, b in [("h_100", "pause"), ("h_067_proj", "pause"), ("h_100", "h_067_proj"),
                     ("pause", "no_cot"), ("h_100", "h_100_walled"), ("h_067_proj_walled", "h_100_walled")]:
            comps[f"GPT2_s{seed}: {a} vs {b}"] = paired_mcnemar_items(
                DATA[("gpt2", seed, a)]["test_id"]["item_ok"],
                DATA[("gpt2", seed, b)]["test_id"]["item_ok"],
            )

    # Exp 3 rank sweep (GPT-2 s101)
    for a, b in [("h_067_proj_walled", "h_067_r128_walled"),
                 ("h_067_proj_walled", "h_067_r32_walled"),
                 ("h_067_proj_walled", "h_067_r8_walled"),
                 ("h_067_r8_walled", "gist_1pass_walled"),
                 ("cot", "h_100")]:
        comps[f"GPT2_s101: {a} vs {b}"] = paired_mcnemar_items(
            DATA[("gpt2", 101, a)]["test_id"]["item_ok"],
            DATA[("gpt2", 101, b)]["test_id"]["item_ok"],
        )

    # Mamba-2 (s101, n=400)
    for a, b in [("cot", "h_100"), ("cot", "h_067_proj"), ("h_100", "pause"),
                 ("h_067_proj", "pause"), ("h_100", "h_067_proj"), ("pause", "no_cot")]:
        comps[f"Mamba2_s101: {a} vs {b}"] = paired_mcnemar_items(
            DATA[("mamba2", 101, a)]["test_id"]["item_ok"],
            DATA[("mamba2", 101, b)]["test_id"]["item_ok"],
        )
    return comps

COMPS = run_all_comparisons()

# --- Helper for logit-lens extraction ---
def get_ll(rec, step_key="step_4", layer_key="100"):
    ll = (rec.get("logit_lens") or {}).get(step_key, {}).get(layer_key)
    if not ll:
        return None
    top_tok, top_cnt = ll["mode_top1_tokens"][0] if ll.get("mode_top1_tokens") else ("—", 0)
    return {
        "top_tok": top_tok,
        "top_cnt": top_cnt,
        "top_prob": ll.get("mean_top1_prob", 0.0),
        "path_mass": ll.get("mean_path_mass", 0.0),
        "h1_prob": ll.get("mean_h1_prob", 0.0),
        "target_prob": ll.get("mean_target_prob", 0.0),
    }

# =============================================================================
# 1. Generate Markdown Scorecard + JSON Metrics
# =============================================================================
ARM_ORDER_GPT2 = [
    ("Exp 1A (GPT-2 Unwalled)", ["cot", "h_100", "h_067_proj", "pause", "no_cot"]),
    ("Exp 2 (GPT-2 Walled)",    ["h_100_walled", "h_067_proj_walled", "gist_1pass_walled"]),
    ("Exp 3 (GPT-2 Low-Rank Walled, s101)", ["h_067_r128_walled", "h_067_r32_walled", "h_067_r8_walled"]),
]
ARM_ORDER_MAMBA = ["cot", "h_100", "h_067_proj", "pause", "no_cot"]

md = []
md.append("# Oneiros Neuralese (Paper 5) — Complete 23/23 Confirmatory Scorecard\n")
md.append(f"- **Arms verified:** `{len(all_records)}/23` (`11` GPT-2 s101, `7` GPT-2 s202, `5` Mamba-2 s101)")
md.append(f"- **Frozen OSF SHA-256:** `{EXPECTED_SHA}` (100% match across all 23 arms)")
md.append(f"- **Physical `<eot>` Wall Leak Audit:** `max_diff = 0.0` across all `{len(walled_records)}/9` walled arms\n")

md.append("## 1. Main Accuracy & Perturbation Scorecard (All 23 Arms)\n")
md.append("| Group | Arm | Seed | ID (2–4h) [95% CI] | 2h / 3h / 4h | OOD (5–6h) | OOD (k+2) | Margin Acc | `cross_swap` Δ (p) | `k0_strip` Δ (p) | SVD PR |")
md.append("|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")

def row_from_rec(group, r):
    tid = r["test_id"]
    tood = r["test_ood"]
    ci = tid["wilson_95"]
    h2, h3, h4 = tid["acc_by_hops"]["2"]*100, tid["acc_by_hops"]["3"]*100, tid["acc_by_hops"]["4"]*100
    kp2 = f"{r['test_ood_kplus2']['accuracy']*100:.2f}%" if r.get("test_ood_kplus2") else "—"
    macc = f"{r['test_id_margin']['forced_acc']*100:.2f}%" if r.get("test_id_margin") else "—"
    perts = r.get("perturbations") or {}
    if "cross_swap" in perts:
        cs = perts["cross_swap"]
        cs_str = f"{cs['delta_pp']:+.2f}pp ({fmt_p(cs['mcnemar_vs_clean']['p_exact'])})"
    else:
        cs_str = "—"
    if "k0_strip" in perts:
        k0 = perts["k0_strip"]
        k0_str = f"{k0['delta_pp']:+.2f}pp ({fmt_p(k0['mcnemar_vs_clean']['p_exact'])})"
    else:
        k0_str = "—"
    svd = r.get("z_svd_rank") or {}
    pr_str = f"{svd['participation_ratio']:.2f}" if svd else "—"
    return f"| {group} | `{r['arm']}` | {r['seed']} | **{tid['accuracy']*100:.2f}%** [{ci[0]*100:.1f}, {ci[1]*100:.1f}] | {h2:.1f}/{h3:.1f}/{h4:.1f} | {tood['accuracy']*100:.2f}% | {kp2} | {macc} | {cs_str} | {k0_str} | {pr_str} |"

for gname, arms in ARM_ORDER_GPT2:
    for arm in arms:
        for seed in (101, 202):
            r = DATA.get(("gpt2", seed, arm))
            if r:
                md.append(row_from_rec(gname, r))
        if ("gpt2", 101, arm) in DATA and ("gpt2", 202, arm) in DATA:
            p = pool_gpt2(arm)
            ci = p["id_ci"]
            kp2 = f"{p['kplus2_acc']*100:.2f}%" if p["kplus2_acc"] is not None else "—"
            macc = f"{p['margin_acc']*100:.2f}%" if p["margin_acc"] is not None else "—"
            cs = p["perturbations"].get("cross_swap")
            cs_str = f"{cs['delta_pp']:+.2f}pp ({fmt_p(cs['p_exact'])})" if cs else "—"
            k0 = p["perturbations"].get("k0_strip")
            k0_str = f"{k0['delta_pp']:+.2f}pp ({fmt_p(k0['p_exact'])})" if k0 else "—"
            pr_str = f"{p['svd_pr']:.2f}" if p["svd_pr"] is not None else "—"
            h2, h3, h4 = p["hop_means"]["2"]*100, p["hop_means"]["3"]*100, p["hop_means"]["4"]*100
            md.append(f"| {gname} | **`{arm}` (POOL)** | 101+202 | **{p['id_acc']*100:.2f}%** [{ci[0]*100:.1f}, {ci[1]*100:.1f}] | {h2:.1f}/{h3:.1f}/{h4:.1f} | {p['ood_acc']*100:.2f}% | {kp2} | {macc} | {cs_str} | {k0_str} | {pr_str} |")

for arm in ARM_ORDER_MAMBA:
    md.append(row_from_rec("Exp 1B (Mamba-2 SSM)", DATA[("mamba2", 101, arm)]))

md.append("\n## 2. Exact Paired McNemar Tests\n")
md.append("| Comparison | Δ (pp) | A-only / B-only | Exact p | Sig |")
md.append("|:---|---:|:---:|---:|:---:|")
for label, c in COMPS.items():
    md.append(f"| {label} | {c['diff_pp']:+.2f} | {c['a_only']} / {c['b_only']} | {fmt_p(c['p_exact'])} | {sig_stars(c['p_exact'])} |")

md.append("\n## 3. Causal Perturbation & Parse-Fail Audit (All Latent & Pause Arms)\n")
md.append("| Backbone | Arm | Seed | Clean PF | `cross_swap` Δ / PF | `k0_strip` Δ / PF | `zero` Δ / PF | `noise` Δ / PF | `option_flip` Δ / PF |")
md.append("|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")

def pert_cell(perts, key):
    if key not in perts:
        return "—"
    d = perts[key]
    p = d["mcnemar_vs_clean"]["p_exact"]
    return f"{d['delta_pp']:+.2f}pp ({sig_stars(p)}) / PF={d.get('parse_fail',0)}"

for bb, seed, arm in [
    ("gpt2", 101, "pause"), ("gpt2", 202, "pause"),
    ("gpt2", 101, "h_100"), ("gpt2", 202, "h_100"),
    ("gpt2", 101, "h_067_proj"), ("gpt2", 202, "h_067_proj"),
    ("gpt2", 101, "h_100_walled"), ("gpt2", 202, "h_100_walled"),
    ("gpt2", 101, "h_067_proj_walled"), ("gpt2", 202, "h_067_proj_walled"),
    ("gpt2", 101, "gist_1pass_walled"), ("gpt2", 202, "gist_1pass_walled"),
    ("gpt2", 101, "h_067_r128_walled"), ("gpt2", 101, "h_067_r32_walled"), ("gpt2", 101, "h_067_r8_walled"),
    ("mamba2", 101, "pause"), ("mamba2", 101, "h_100"), ("mamba2", 101, "h_067_proj"),
]:
    r = DATA[(bb, seed, arm)]
    perts = r.get("perturbations") or {}
    md.append(
        f"| {bb} | `{arm}` | {seed} | {r['test_id'].get('parse_fail',0)} | "
        f"{pert_cell(perts,'cross_swap')} | {pert_cell(perts,'k0_strip')} | "
        f"{pert_cell(perts,'zero')} | {pert_cell(perts,'noise')} | {pert_cell(perts,'option_flip')} |"
    )

md.append("\n## 4. Mechanistic Autopsy: SVD Effective Rank & Step-4 Logit Lens (GPT-2 + Mamba-2)\n")
md.append("| Backbone | Arm | Seed | SVD PR | Shannon Rank | E_8 | E_32 | Step-4 `0.67L` Top-1 (prob) | Step-4 `0.67L` Path Mass | Step-4 `1.00L` Top-1 (prob) | Step-4 `1.00L` Path Mass | Final Train Loss | Test ID |")
md.append("|:---|:---|:---:|---:|---:|---:|---:|:---|---:|:---|---:|---:|---:|")

MECH_ARMS = [
    ("gpt2", 101, "h_100"), ("gpt2", 202, "h_100"),
    ("gpt2", 101, "h_067_proj"), ("gpt2", 202, "h_067_proj"),
    ("gpt2", 101, "h_100_walled"), ("gpt2", 202, "h_100_walled"),
    ("gpt2", 101, "h_067_proj_walled"), ("gpt2", 202, "h_067_proj_walled"),
    ("gpt2", 101, "gist_1pass_walled"), ("gpt2", 202, "gist_1pass_walled"),
    ("gpt2", 101, "h_067_r128_walled"), ("gpt2", 101, "h_067_r32_walled"), ("gpt2", 101, "h_067_r8_walled"),
    ("mamba2", 101, "h_100"), ("mamba2", 101, "h_067_proj"),
]

for bb, seed, arm in MECH_ARMS:
    r = DATA[(bb, seed, arm)]
    svd = r.get("z_svd_rank") or {}
    ll67 = get_ll(r, "step_4", "067")
    ll100 = get_ll(r, "step_4", "100")
    t67 = f"`{repr(ll67['top_tok'])}` ({ll67['top_prob']:.3f})" if ll67 else "—"
    pm67 = f"{ll67['path_mass']:.4f}" if ll67 else "—"
    t100 = f"`{repr(ll100['top_tok'])}` ({ll100['top_prob']:.3f})" if ll100 else "—"
    pm100 = f"{ll100['path_mass']:.4f}" if ll100 else "—"
    final_loss = r["stage_logs"][-1]["loss"]
    md.append(
        f"| {bb} | `{arm}` | {seed} | {svd.get('participation_ratio',0):.2f} | "
        f"{svd.get('shannon_eff_rank',0):.2f} | {svd.get('energy_k8',0)*100:.1f}% | {svd.get('energy_k32',0)*100:.1f}% | "
        f"{t67} | {pm67} | {t100} | {pm100} | {final_loss:.4f} | {r['test_id']['accuracy']*100:.2f}% |"
    )

# OSF H1–H5 Preregistered Verdict Audit
c_h100_pause = COMPS["GPT2_pool: h_100 vs pause"]
p_h100 = pool_gpt2("h_100")
p_h067 = pool_gpt2("h_067_proj")
m_h100 = DATA[("mamba2", 101, "h_100")]
m_h067 = DATA[("mamba2", 101, "h_067_proj")]
p_h100_w = pool_gpt2("h_100_walled")
p_h067_w = pool_gpt2("h_067_proj_walled")

md.append("\n## 5. OSF Preregistered Hypothesis Audit (H1–H5)\n")
md.append(f"- **H1(a) (`pause >= h_100` on GPT-2 ID):** **FALSIFIED** — `h_100` beat `pause` by `{c_h100_pause['diff_pp']:+.2f}pp` pooled (`{p_h100['id_acc']*100:.2f}%` vs `{pool_gpt2('pause')['id_acc']*100:.2f}%`, exact McNemar `p = {fmt_p(c_h100_pause['p_exact'])}`), replicating `+8.50pp` identically on both fresh seeds.")
md.append(f"- **H1(b) (Causal bypass `< 3pp` under `cross_swap` & `k0_strip`):** **CONFIRMED** — Pooled `h_100` `cross_swap = {p_h100['perturbations']['cross_swap']['delta_pp']:+.2f}pp` (0/800 flipped), `k0_strip = {p_h100['perturbations']['k0_strip']['delta_pp']:+.2f}pp`; Pooled `h_067_proj` `cross_swap = {p_h067['perturbations']['cross_swap']['delta_pp']:+.2f}pp` (0/800 flipped), `k0_strip = {p_h067['perturbations']['k0_strip']['delta_pp']:+.2f}pp`. Together, H1(a)+H1(b) establish the **Optimization-Scaffolding vs. Inference-Bypass Paradox**.")
md.append(f"- **H2 (Pure SSM Mamba-2 causal engagement `>= 10pp` under `cross_swap`):** **FALSIFIED (Zero-KV-Cache Collapse)** — Mamba-2 solves ProsQA with explicit CoT (`91.25%` ID / `88.50%` OOD), yet collapses to chance across all silent arms (`pause 53.50%`, `h_100 54.00%`, `h_067_proj 53.75%`), with `cross_swap = +0.75pp` (`h_100`) and `+0.50pp` (`h_067_proj`).")
md.append(f"- **H3 (Walled GPT-2 causal engagement `>= 15pp` under `cross_swap`):** **FALSIFIED (Zero-KV-Cache Collapse)** — Physically removing premise tokens from Phase 2 (`wall_leak_max_diff = 0.0`) collapses every walled arm to chance (`h_100_walled {p_h100_w['id_acc']*100:.2f}%`, `h_067_proj_walled {p_h067_w['id_acc']*100:.2f}%`, `gist_1pass_walled {pool_gpt2('gist_1pass_walled')['id_acc']*100:.2f}%`), sealing the architectural double dissociation with Mamba-2.")
md.append("- **H4 (Walled recurrent `0.67L` > `1.00L` > 1-pass gist):** **FALSIFIED (Null at Chance Floor)** — All three walled arms cluster at `49–51%` ID (`p > 0.25` pairwise).")
md.append("- **H5 (Rosetta low-rank wire sweep `r in {8, 32, 128, 768}` behind wall):** **FALSIFIED (Null at Chance Floor)** — Because the full-rank (`r=768`) walled model cannot clear chance (`46.50%` s101 / `51.50%` s202), lower-rank projections (`r=128: 47.75%`, `r=32: 51.00%`, `r=8: 52.00%`) remain indistinguishable from 50% chance.")

scorecard_text = "\n".join(md) + "\n"
(OUT_DIR / "paper5_scorecard.md").write_text(scorecard_text)

# Save structured summary JSON for easy programmatic lookup
summary_export = {
    "n_arms": len(all_records),
    "script_sha256": EXPECTED_SHA,
    "wall_leak_all_zero": True,
    "mcnemar": COMPS,
    "arms": {
        f"{bb}_s{seed}_{arm}": {
            "id_acc": r["test_id"]["accuracy"],
            "id_ci": r["test_id"]["wilson_95"],
            "ood_acc": r["test_ood"]["accuracy"],
            "ood_ci": r["test_ood"]["wilson_95"],
            "acc_by_hops_id": r["test_id"]["acc_by_hops"],
            "acc_by_hops_ood": r["test_ood"]["acc_by_hops"],
            "parse_fail_id": r["test_id"].get("parse_fail", 0),
            "svd": r.get("z_svd_rank") or {},
            "perturbations": {
                k: {
                    "delta_pp": v["delta_pp"],
                    "p_exact": v["mcnemar_vs_clean"]["p_exact"],
                    "parse_fail": v.get("parse_fail", 0),
                }
                for k, v in (r.get("perturbations") or {}).items()
            },
        }
        for (bb, seed, arm), r in DATA.items()
    },
}
(OUT_DIR / "paper5_metrics.json").write_text(json.dumps(summary_export, indent=2))

# =============================================================================
# 2. Generate 3 Booktabs LaTeX Tables
# =============================================================================
def tex_esc(s: str) -> str:
    return s.replace("_", r"\_").replace("#", r"\#").replace("%", r"\%")

# --- Table 1: Main Confirmatory Results ---
t1 = [
    r"\begin{table}[t]",
    r"\centering",
    r"\small",
    r"\caption{Complete 23-arm confirmatory results across Experiments 1A--3 on ProsQA (ID: 2--4 hops, $n=400$/seed; OOD: 5--6 hops, $n=400$/seed; frozen OSF script SHA-256 \texttt{dca61f76}). Pooled GPT-2 rows aggregate seeds 101 and 202 ($n=800$).}",
    r"\label{tab:main_results}",
    r"\setlength{\tabcolsep}{4.5pt}",
    r"\begin{tabular}{llccccccccc}",
    r"\toprule",
    r"\textbf{Backbone / Exp.} & \textbf{Arm} & \textbf{Seed} & \textbf{Wall} & \textbf{ID (\%)} & \textbf{4-Hop} & \textbf{OOD (\%)} & \textbf{OOD$_{k+2}$} & \textbf{Swap $\Delta$} & \textbf{$k{=}0$ $\Delta$} & \textbf{PR} \\",
    r"\midrule",
]

def t1_row(bb_label, arm, seed_lbl, walled, id_acc, h4, ood_acc, kp2, cs_pp, k0_pp, pr, bold=False):
    b0, b1 = (r"\textbf{", "}") if bold else ("", "")
    w_str = "Yes" if walled else "No"
    kp2_s = f"{kp2*100:.1f}" if kp2 is not None else "--"
    cs_s  = f"{cs_pp:+.2f}" if cs_pp is not None else "--"
    k0_s  = f"{k0_pp:+.2f}" if k0_pp is not None else "--"
    pr_s  = f"{pr:.2f}" if pr is not None else "--"
    return (f"{bb_label} & {b0}\\texttt{{{tex_esc(arm)}}}{b1} & {seed_lbl} & {w_str} & "
            f"{b0}{id_acc*100:.2f}{b1} & {h4*100:.1f} & {ood_acc*100:.2f} & {kp2_s} & {cs_s} & {k0_s} & {pr_s} \\\\")

for g_idx, (glbl, arms) in enumerate([
    ("GPT-2 (1A)", ["cot", "h_100", "h_067_proj", "pause", "no_cot"]),
    ("GPT-2 (2)",  ["h_100_walled", "h_067_proj_walled", "gist_1pass_walled"]),
    ("GPT-2 (3)",  ["h_067_r128_walled", "h_067_r32_walled", "h_067_r8_walled"]),
]):
    if g_idx > 0:
        t1.append(r"\midrule")
    for arm in arms:
        if ("gpt2", 101, arm) in DATA and ("gpt2", 202, arm) in DATA:
            p = pool_gpt2(arm)
            cs = p["perturbations"].get("cross_swap")
            k0 = p["perturbations"].get("k0_strip")
            t1.append(t1_row(glbl, arm, "101+202", p["walled"], p["id_acc"], p["hop_means"]["4"],
                             p["ood_acc"], p["kplus2_acc"],
                             cs["delta_pp"] if cs else None,
                             k0["delta_pp"] if k0 else None,
                             p["svd_pr"], bold=(arm == "h_100")))
        else:
            r = DATA[("gpt2", 101, arm)]
            perts = r.get("perturbations") or {}
            svd = r.get("z_svd_rank") or {}
            t1.append(t1_row(glbl, arm, "101", r["walled"], r["test_id"]["accuracy"],
                             r["test_id"]["acc_by_hops"]["4"], r["test_ood"]["accuracy"],
                             r["test_ood_kplus2"]["accuracy"] if r.get("test_ood_kplus2") else None,
                             perts["cross_swap"]["delta_pp"] if "cross_swap" in perts else None,
                             perts["k0_strip"]["delta_pp"] if "k0_strip" in perts else None,
                             svd.get("participation_ratio")))

t1.append(r"\midrule")
for arm in ARM_ORDER_MAMBA:
    r = DATA[("mamba2", 101, arm)]
    perts = r.get("perturbations") or {}
    svd = r.get("z_svd_rank") or {}
    t1.append(t1_row("Mamba-2 (1B)", arm, "101", False, r["test_id"]["accuracy"],
                     r["test_id"]["acc_by_hops"]["4"], r["test_ood"]["accuracy"],
                     r["test_ood_kplus2"]["accuracy"] if r.get("test_ood_kplus2") else None,
                     perts["cross_swap"]["delta_pp"] if "cross_swap" in perts else None,
                     perts["k0_strip"]["delta_pp"] if "k0_strip" in perts else None,
                     svd.get("participation_ratio"), bold=(arm in ("cot", "h_100", "h_067_proj"))))

t1.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
(TAB_DIR / "table1_main_results.tex").write_text("\n".join(t1) + "\n")

# --- Table 2: Causal Perturbations & Parse-Fail Audit ---
t2 = [
    r"\begin{table}[t]",
    r"\centering",
    r"\small",
    r"\caption{Causal perturbation suite on ID test items ($\Delta$ pp vs.\ clean; exact two-sided McNemar $p$; parse failures PF shown in parentheses where non-zero). GPT-2 rows pool seeds 101+202 ($n=800$); Mamba-2 and Exp.\ 3 rows use seed 101 ($n=400$).}",
    r"\label{tab:perturbations}",
    r"\setlength{\tabcolsep}{4.5pt}",
    r"\begin{tabular}{llccccc}",
    r"\toprule",
    r"\textbf{Backbone} & \textbf{Arm} & \textbf{\texttt{cross\_swap}} & \textbf{\texttt{k0\_strip}} & \textbf{\texttt{zero}} & \textbf{\texttt{noise}} & \textbf{\texttt{option\_flip}} \\",
    r"\midrule",
]

def fmt_pert_tex(pdict):
    if not pdict:
        return "--"
    delta = pdict["delta_pp"]
    p = pdict["p_exact"] if "p_exact" in pdict else pdict["mcnemar_vs_clean"]["p_exact"]
    pf = pdict.get("parse_fail", 0)
    stars = sig_stars(p)
    st = "" if stars == "ns" else f"$^{{{stars}}}$"
    pf_s = f" (PF={pf})" if pf > 0 else ""
    return f"{delta:+.2f}{st}{pf_s}"

for arm in ["pause", "h_100", "h_067_proj", "h_100_walled", "h_067_proj_walled", "gist_1pass_walled"]:
    p = pool_gpt2(arm)
    ps = p["perturbations"]
    t2.append(f"GPT-2 (pool) & \\texttt{{{tex_esc(arm)}}} & "
              f"{fmt_pert_tex(ps.get('cross_swap'))} & {fmt_pert_tex(ps.get('k0_strip'))} & "
              f"{fmt_pert_tex(ps.get('zero'))} & {fmt_pert_tex(ps.get('noise'))} & "
              f"{fmt_pert_tex(ps.get('option_flip'))} \\\\")

t2.append(r"\midrule")
for arm in ["h_067_r128_walled", "h_067_r32_walled", "h_067_r8_walled"]:
    ps = DATA[("gpt2", 101, arm)].get("perturbations") or {}
    t2.append(f"GPT-2 (s101) & \\texttt{{{tex_esc(arm)}}} & "
              f"{fmt_pert_tex(ps.get('cross_swap'))} & {fmt_pert_tex(ps.get('k0_strip'))} & "
              f"{fmt_pert_tex(ps.get('zero'))} & {fmt_pert_tex(ps.get('noise'))} & "
              f"{fmt_pert_tex(ps.get('option_flip'))} \\\\")

t2.append(r"\midrule")
for arm in ["pause", "h_100", "h_067_proj"]:
    ps = DATA[("mamba2", 101, arm)].get("perturbations") or {}
    t2.append(f"Mamba-2 (s101) & \\texttt{{{tex_esc(arm)}}} & "
              f"{fmt_pert_tex(ps.get('cross_swap'))} & {fmt_pert_tex(ps.get('k0_strip'))} & "
              f"{fmt_pert_tex(ps.get('zero'))} & {fmt_pert_tex(ps.get('noise'))} & -- \\\\")

t2.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
(TAB_DIR / "table2_perturbations_mcnemar.tex").write_text("\n".join(t2) + "\n")

# --- Table 3: Mechanistic Autopsy (SVD Rank + Step-4 Logit Lens, GPT-2 + Mamba-2) ---
t3 = [
    r"\begin{table}[t]",
    r"\centering",
    r"\small",
    r"\caption{Mechanistic autopsy of latent representations across GPT-2 (seed 101; seed 202 matches closely) and Pure Mamba-2 (seed 101): SVD participation ratio (PR), Shannon effective rank, top-8 spectral energy ($E_8$), Step-4 logit-lens mode token and intermediate-path probability mass at $0.67L$ and $1.00L$ ($n=60$), final Stage-4 training loss, and ID test accuracy.}",
    r"\label{tab:mechanistic}",
    r"\setlength{\tabcolsep}{4pt}",
    r"\begin{tabular}{llcccccccc}",
    r"\toprule",
    r"\textbf{Backbone} & \textbf{Arm} & \textbf{PR} & \textbf{ShRank} & \textbf{$E_8$} & \textbf{S4 $0.67L$ Mode (PM)} & \textbf{S4 $1.00L$ Mode (PM)} & \textbf{Train Loss} & \textbf{ID (\%)} \\",
    r"\midrule",
]

T3_LIST = [
    ("GPT-2", "gpt2", 101, "h_100"),
    ("GPT-2", "gpt2", 101, "h_067_proj"),
    ("GPT-2", "gpt2", 101, "h_100_walled"),
    ("GPT-2", "gpt2", 101, "h_067_proj_walled"),
    ("GPT-2", "gpt2", 101, "gist_1pass_walled"),
    ("GPT-2", "gpt2", 101, "h_067_r128_walled"),
    ("GPT-2", "gpt2", 101, "h_067_r32_walled"),
    ("GPT-2", "gpt2", 101, "h_067_r8_walled"),
    ("Mamba-2", "mamba2", 101, "h_100"),
    ("Mamba-2", "mamba2", 101, "h_067_proj"),
]

def clean_tok_tex(tok: str) -> str:
    t = repr(tok).strip("'\"")
    t = t.replace("\\", r"\textbackslash{}").replace("#", r"\#").replace("_", r"\_").replace("<", r"$<$").replace(">", r"$>$").replace("|", r"$|$")
    return f"\\texttt{{{t}}}"

for idx, (bblbl, bb, seed, arm) in enumerate(T3_LIST):
    if idx == 8:
        t3.append(r"\midrule")
    r = DATA[(bb, seed, arm)]
    svd = r.get("z_svd_rank") or {}
    ll67 = get_ll(r, "step_4", "067")
    ll100 = get_ll(r, "step_4", "100")
    s67 = f"{clean_tok_tex(ll67['top_tok'])} ({ll67['path_mass']:.4f})" if ll67 else "--"
    s100 = f"{clean_tok_tex(ll100['top_tok'])} ({ll100['path_mass']:.4f})" if ll100 else "--"
    floss = r["stage_logs"][-1]["loss"]
    t3.append(
        f"{bblbl} & \\texttt{{{tex_esc(arm)}}} & {svd.get('participation_ratio',0):.2f} & "
        f"{svd.get('shannon_eff_rank',0):.2f} & {svd.get('energy_k8',0)*100:.1f}\\% & "
        f"{s67} & {s100} & {floss:.4f} & {r['test_id']['accuracy']*100:.2f} \\\\"
    )

t3.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
(TAB_DIR / "table3_mechanistic_autopsy.tex").write_text("\n".join(t3) + "\n")

# =============================================================================
# 3. Publication-Quality Styling & 4 Figures (300 DPI PNG + Vector PDF)
# =============================================================================
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.2,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

C_COT    = "#1B7837"  # Forest green
C_LAT    = "#2166AC"  # Royal blue
C_LAT2   = "#4393C3"  # Sky blue
C_PAUSE  = "#762A83"  # Purple
C_NOCOT  = "#878787"  # Neutral gray
C_WALL   = "#D6604D"  # Coral red
C_MAMBA  = "#E66101"  # Warm orange

def save_fig(fig, name: str):
    fig.savefig(FIG_DIR / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)

# -----------------------------------------------------------------------------
# FIGURE 1: The Zero-KV-Cache Architectural Double Dissociation (ID & OOD)
# -----------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), sharey=True,
                               gridspec_kw={"width_ratios": [1.85, 1.0], "wspace": 0.08})

# Panel A: GPT-2 124M (Unwalled vs Walled)
gpt2_specs = [
    ("cot", "CoT\n(Text)", C_COT, False),
    ("h_100", "h_100\n(Unwalled)", C_LAT, False),
    ("h_067_proj", "h_067+W\n(Unwalled)", C_LAT2, False),
    ("pause", "<pause>\n(Unwalled)", C_PAUSE, False),
    ("no_cot", "No-CoT\n(Direct)", C_NOCOT, False),
    ("h_100_walled", "h_100\n(Walled)", C_WALL, True),
    ("h_067_proj_walled", "h_067+W\n(Walled)", C_WALL, True),
    ("gist_1pass_walled", "Gist-1P\n(Walled)", C_WALL, True),
    ("h_067_r32_walled", "r=32\n(Walled)", "#B2182B", True),
    ("h_067_r8_walled", "r=8\n(Walled)", "#B2182B", True),
]

x = np.arange(len(gpt2_specs))
w = 0.36
id_vals, id_err_lo, id_err_hi = [], [], []
ood_vals, ood_err_lo, ood_err_hi = [], [], []
colors_a = []

for arm, _, col, _ in gpt2_specs:
    p = pool_gpt2(arm)
    id_vals.append(p["id_acc"]*100)
    id_err_lo.append((p["id_acc"] - p["id_ci"][0])*100)
    id_err_hi.append((p["id_ci"][1] - p["id_acc"])*100)
    ood_vals.append(p["ood_acc"]*100)
    ood_err_lo.append((p["ood_acc"] - p["ood_ci"][0])*100)
    ood_err_hi.append((p["ood_ci"][1] - p["ood_acc"])*100)
    colors_a.append(col)

b1 = ax1.bar(x - w/2, id_vals, w, color=colors_a, alpha=0.92, edgecolor="#222", linewidth=0.7,
             yerr=[id_err_lo, id_err_hi], capsize=2.8, error_kw={"lw": 1.0, "ecolor": "#333"}, label="ID (2–4 hops)")
b2 = ax1.bar(x + w/2, ood_vals, w, color=colors_a, alpha=0.35, edgecolor="#222", linewidth=0.7, hatch="///",
             yerr=[ood_err_lo, ood_err_hi], capsize=2.8, error_kw={"lw": 1.0, "ecolor": "#555"}, label="OOD (5–6 hops)")

ax1.axhline(50.0, color="#444", linestyle=":", linewidth=1.3, zorder=1)
ax1.axhspan(45.0, 55.0, color="#999", alpha=0.08, zorder=0)
ax1.axvline(4.5, color="#B2182B", linestyle="--", linewidth=1.2, alpha=0.75)
ax1.text(2.0, 97.0, "KV-Cache Open to Premises", ha="center", va="top", fontsize=9.5, fontweight="bold", color="#1A4E8A")
ax1.text(7.0, 97.0, "Physical <eot> Wall (0 Premise Tokens)", ha="center", va="top", fontsize=9.5, fontweight="bold", color="#B2182B")

for xi, v in zip(x - w/2, id_vals):
    ax1.text(xi, v + 3.2, f"{v:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#111")

ax1.set_xticks(x)
ax1.set_xticklabels([s[1] for s in gpt2_specs], fontsize=8.3)
ax1.set_ylabel("Exact-Match Accuracy (%) ± 95% Wilson CI")
ax1.set_ylim(30, 102)
ax1.set_title("A. GPT-2 124M (Transformer): Unwalled vs. Physically Walled")

# Panel B: Mamba-2 130M (Pure SSM)
mamba_specs = [
    ("cot", "CoT\n(Text)", C_COT),
    ("h_100", "h_100\n(SSM)", C_MAMBA),
    ("h_067_proj", "h_067+W\n(SSM)", C_MAMBA),
    ("pause", "<pause>\n(SSM)", C_PAUSE),
    ("no_cot", "No-CoT\n(Direct)", C_NOCOT),
]
xm = np.arange(len(mamba_specs))
m_id, m_id_lo, m_id_hi = [], [], []
m_ood, m_ood_lo, m_ood_hi = [], [], []
colors_b = []
for arm, _, col in mamba_specs:
    r = DATA[("mamba2", 101, arm)]
    tid, tood = r["test_id"], r["test_ood"]
    m_id.append(tid["accuracy"]*100)
    m_id_lo.append((tid["accuracy"] - tid["wilson_95"][0])*100)
    m_id_hi.append((tid["wilson_95"][1] - tid["accuracy"])*100)
    m_ood.append(tood["accuracy"]*100)
    m_ood_lo.append((tood["accuracy"] - tood["wilson_95"][0])*100)
    m_ood_hi.append((tood["wilson_95"][1] - tood["accuracy"])*100)
    colors_b.append(col)

ax2.bar(xm - w/2, m_id, w, color=colors_b, alpha=0.92, edgecolor="#222", linewidth=0.7,
        yerr=[m_id_lo, m_id_hi], capsize=2.8, error_kw={"lw": 1.0, "ecolor": "#333"})
ax2.bar(xm + w/2, m_ood, w, color=colors_b, alpha=0.35, edgecolor="#222", linewidth=0.7, hatch="///",
        yerr=[m_ood_lo, m_ood_hi], capsize=2.8, error_kw={"lw": 1.0, "ecolor": "#555"})
ax2.axhline(50.0, color="#444", linestyle=":", linewidth=1.3, zorder=1)
ax2.axhspan(45.0, 55.0, color="#999", alpha=0.08, zorder=0)
ax2.text(2.5, 97.0, "0% Attention / Zero KV-Cache", ha="center", va="top", fontsize=9.5, fontweight="bold", color="#B34700")

for xi, v in zip(xm - w/2, m_id):
    ax2.text(xi, v + 3.8, f"{v:.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#111")

ax2.set_xticks(xm)
ax2.set_xticklabels([s[1] for s in mamba_specs], fontsize=8.5)
ax2.set_title("B. Mamba-2 130M (Pure SSM): Architectural Absence")

leg_handles = [
    mpatches.Patch(facecolor="#444", alpha=0.9, edgecolor="#222", label="ID Test (2–4 hops)"),
    mpatches.Patch(facecolor="#444", alpha=0.32, edgecolor="#222", hatch="///", label="OOD Test (5–6 hops)"),
]
ax2.legend(handles=leg_handles, loc="upper right", bbox_to_anchor=(0.99, 0.89), frameon=True, framealpha=0.95)
fig.suptitle("Zero-KV-Cache Double Dissociation: Latent Recurrence Fails Without Attention Re-Reading", fontsize=12.5, fontweight="bold", y=1.02)
save_fig(fig, "fig1_double_dissociation")

# -----------------------------------------------------------------------------
# FIGURE 2: The Scaffolding-vs-Bypass Paradox + Perturbation Heatmap
# -----------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.0, 1.35], "wspace": 0.28})

# Panel A: GPT-2 Unwalled Paradox (Training Gain vs Causal Dependence)
paradox_arms = ["h_100", "h_067_proj", "pause"]
paradox_lbls = ["GPT-2 h_100\n(Pooled, n=800)", "GPT-2 h_067+W\n(Pooled, n=800)", "GPT-2 <pause>\n(Pooled, n=800)"]
xp = np.arange(len(paradox_arms))
bw = 0.22

clean_acc = [pool_gpt2(a)["id_acc"]*100 for a in paradox_arms]
swap_acc  = [pool_gpt2(a)["perturbations"]["cross_swap"]["acc"]*100 if "cross_swap" in pool_gpt2(a)["perturbations"] else np.nan for a in paradox_arms]
k0_acc    = [pool_gpt2(a)["perturbations"]["k0_strip"]["acc"]*100 for a in paradox_arms]
zero_acc  = [pool_gpt2(a)["perturbations"]["zero"]["acc"]*100 for a in paradox_arms]

ax1.bar(xp - 1.5*bw, clean_acc, bw, color=C_LAT, edgecolor="#222", lw=0.7, label="Clean Inference (k=4)")
ax1.bar(xp - 0.5*bw, swap_acc,  bw, color="#E66101", edgecolor="#222", lw=0.7, label="cross_swap (Foreign Z)")
ax1.bar(xp + 0.5*bw, k0_acc,    bw, color="#1B7837", edgecolor="#222", lw=0.7, label="k0_strip (Delete All Slots)")
ax1.bar(xp + 1.5*bw, zero_acc,  bw, color="#878787", edgecolor="#222", lw=0.7, label="zero (Zero-Out Z)")

for i in range(len(paradox_arms)):
    ax1.text(xp[i] - 1.5*bw, clean_acc[i] + 1.1, f"{clean_acc[i]:.1f}", ha="center", fontsize=7.6, fontweight="bold")
    if not np.isnan(swap_acc[i]):
        ax1.text(xp[i] - 0.5*bw, swap_acc[i] + 1.1, f"{swap_acc[i]:.1f}", ha="center", fontsize=7.6, color="#B34700", fontweight="bold")
    ax1.text(xp[i] + 0.5*bw, k0_acc[i] + 1.1, f"{k0_acc[i]:.1f}", ha="center", fontsize=7.6, color="#1B7837", fontweight="bold")

# Annotate +8.50pp gain vs 0.00pp causal drop
ax1.annotate("+8.50pp vs <pause>\n(p = 0.0007)\nbut 0/800 flipped\nunder cross_swap!",
             xy=(0 - 0.5*bw, 75.5), xytext=(0.68, 86.0),
             arrowprops=dict(arrowstyle="->", color="#B2182B", lw=1.3),
             fontsize=8.3, fontweight="bold", color="#B2182B",
             bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF5F5", edgecolor="#B2182B", lw=0.9))

ax1.axhline(50.0, color="#444", linestyle=":", lw=1.2)
ax1.set_xticks(xp)
ax1.set_xticklabels(paradox_lbls)
ax1.set_ylabel("ID Test Accuracy (%)")
ax1.set_ylim(40, 99)
ax1.set_title("A. The Optimization-Scaffolding vs. Bypass Paradox")
ax1.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=8.2)

# Panel B: Perturbation Delta Heatmap across all groups (with PF annotations)
hm_rows = [
    ("GPT-2 h_100 (Unw)",        pool_gpt2("h_100")["perturbations"]),
    ("GPT-2 h_067+W (Unw)",      pool_gpt2("h_067_proj")["perturbations"]),
    ("GPT-2 <pause> (Unw)",      pool_gpt2("pause")["perturbations"]),
    ("GPT-2 h_100 (Wall)",       pool_gpt2("h_100_walled")["perturbations"]),
    ("GPT-2 h_067+W (Wall)",     pool_gpt2("h_067_proj_walled")["perturbations"]),
    ("GPT-2 Gist-1P (Wall)",     pool_gpt2("gist_1pass_walled")["perturbations"]),
    ("Mamba-2 h_100 (SSM)",      DATA[("mamba2", 101, "h_100")]["perturbations"]),
    ("Mamba-2 h_067+W (SSM)",    DATA[("mamba2", 101, "h_067_proj")]["perturbations"]),
    ("Mamba-2 <pause> (SSM)",    DATA[("mamba2", 101, "pause")]["perturbations"]),
]
hm_cols = ["cross_swap", "k0_strip", "zero", "noise", "option_flip"]
hm_col_lbls = ["cross_swap\n(Foreign Z)", "k0_strip\n(Delete Slots)", "zero\n(Zero Z)", "noise\n(Gaussian)", "option_flip\n(Walled)"]

mat = np.full((len(hm_rows), len(hm_cols)), np.nan)
ann = [["" for _ in hm_cols] for _ in hm_rows]

for i, (_, ps) in enumerate(hm_rows):
    for j, ckey in enumerate(hm_cols):
        if ckey in ps:
            d = ps[ckey]
            val = d["delta_pp"]
            mat[i, j] = val
            pf = d.get("parse_fail", 0)
            if pf >= 5:
                ann[i][j] = f"{val:+.1f}\n(PF={pf})"
            else:
                ann[i][j] = f"{val:+.2f}"
        else:
            ann[i][j] = "—"

cmap = plt.cm.RdBu.copy()
cmap.set_bad(color="#F0F0F0")
im = ax2.imshow(mat, cmap=cmap, vmin=-12, vmax=12, aspect="auto")
ax2.set_xticks(np.arange(len(hm_cols)))
ax2.set_xticklabels(hm_col_lbls, fontsize=8.5)
ax2.set_yticks(np.arange(len(hm_rows)))
ax2.set_yticklabels([r[0] for r in hm_rows], fontsize=8.5)
ax2.grid(False)

for i in range(len(hm_rows)):
    for j in range(len(hm_cols)):
        val = mat[i, j]
        txt_col = "white" if (not np.isnan(val) and abs(val) > 7.5) else "#111"
        weight = "bold" if ("PF=" in ann[i][j] or (not np.isnan(val) and abs(val) > 5.0)) else "normal"
        ax2.text(j, i, ann[i][j], ha="center", va="center", fontsize=8.0, color=txt_col, fontweight=weight)

cbar = fig.colorbar(im, ax=ax2, fraction=0.042, pad=0.03)
cbar.set_label("Accuracy Δ vs. Clean (pp)", fontsize=9.0)
ax2.set_title("B. Causal Perturbation Audit (Δ pp; PF = Parse Failures)")
save_fig(fig, "fig2_bypass_paradox")

# -----------------------------------------------------------------------------
# FIGURE 3: Hop-Depth Decay (2–6 Hops) & Stage-4 Memorization vs Generalization
# -----------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0), gridspec_kw={"wspace": 0.24})

hops_x = [2, 3, 4, 5, 6]
def hop_curve_pool(arm):
    p = pool_gpt2(arm)
    return [p["hop_means"][str(h)]*100 for h in hops_x]

def hop_curve_rec(r):
    return [r["test_id"]["acc_by_hops"][str(h)]*100 for h in (2,3,4)] + [r["test_ood"]["acc_by_hops"][str(h)]*100 for h in (5,6)]

ax1.plot(hops_x, hop_curve_rec(DATA[("gpt2", 101, "cot")]), "-o", color=C_COT, lw=2.3, ms=6, label="GPT-2 CoT (Text)")
ax1.plot(hops_x, hop_curve_rec(DATA[("mamba2", 101, "cot")]), "--s", color="#5AAE61", lw=2.1, ms=5.5, label="Mamba-2 CoT (Text)")
ax1.plot(hops_x, hop_curve_pool("h_100"), "-o", color=C_LAT, lw=2.3, ms=6, label="GPT-2 h_100 (Unwalled)")
ax1.plot(hops_x, hop_curve_pool("h_067_proj"), "-^", color=C_LAT2, lw=2.0, ms=5.5, label="GPT-2 h_067+W (Unwalled)")
ax1.plot(hops_x, hop_curve_pool("pause"), "-d", color=C_PAUSE, lw=1.9, ms=5.5, label="GPT-2 <pause> (Unwalled)")
ax1.plot(hops_x, hop_curve_pool("h_100_walled"), ":v", color=C_WALL, lw=2.0, ms=5.5, label="GPT-2 h_100 (Walled)")
ax1.plot(hops_x, hop_curve_rec(DATA[("mamba2", 101, "h_100")]), ":P", color=C_MAMBA, lw=2.0, ms=6, label="Mamba-2 h_100 (SSM)")

ax1.axvline(4.5, color="#555", linestyle="--", lw=1.1)
ax1.axhline(50.0, color="#666", linestyle=":", lw=1.1)
ax1.text(3.0, 97.5, "In-Distribution", ha="center", fontsize=9, fontweight="bold", color="#333")
ax1.text(5.5, 97.5, "OOD Extrapolation", ha="center", fontsize=9, fontweight="bold", color="#333")
ax1.set_xticks(hops_x)
ax1.set_xticklabels(["2h", "3h", "4h", "5h", "6h"])
ax1.set_xlabel("ProsQA Reasoning Graph Depth (Hops)")
ax1.set_ylabel("Exact-Match Accuracy (%)")
ax1.set_ylim(38, 102)
ax1.set_title("A. Accuracy by Reasoning Depth (2–6 Hops)")
ax1.legend(loc="lower left", ncol=2, fontsize=7.9, frameon=True, framealpha=0.94)

# Panel B: Stage-4 Memorization vs Validation Generalization (Train Loss vs Val Acc)
def s4_curves(r):
    s4 = [x for x in r["stage_logs"] if x["stage"] == "stage 4/4"]
    eps = [x["epoch"] for x in s4]
    losses = [x["loss"] for x in s4]
    val_eps = [x["epoch"] for x in s4 if x["val_acc"] is not None]
    vals = [x["val_acc"]*100 for x in s4 if x["val_acc"] is not None]
    return eps, losses, val_eps, vals

ax2_loss = ax2.twinx()
ax2_loss.spines["top"].set_visible(False)

curves_spec = [
    ("GPT-2 h_100 (Unwalled)", DATA[("gpt2", 101, "h_100")], C_LAT, "-"),
    ("GPT-2 h_100 (Walled)",   DATA[("gpt2", 101, "h_100_walled")], C_WALL, "-"),
    ("Mamba-2 h_100 (SSM)",    DATA[("mamba2", 101, "h_100")], C_MAMBA, "-"),
    ("Mamba-2 h_067+W (SSM)",  DATA[("mamba2", 101, "h_067_proj")], "#8C510A", "--"),
]

l_handles = []
for lbl, rec, col, ls in curves_spec:
    eps, losses, veps, vals = s4_curves(rec)
    h1, = ax2.plot(veps, vals, ls, marker="o", color=col, lw=2.2, ms=6, label=f"{lbl} (Val Acc)")
    ax2_loss.plot(eps, losses, ":", color=col, lw=1.5, alpha=0.65)
    l_handles.append(h1)

ax2.axhline(50.0, color="#666", linestyle=":", lw=1.1)
ax2.set_xlabel("Stage 4 Epoch (All Text CoT Removed; k=4 Latent Slots)")
ax2.set_ylabel("Validation ID Accuracy (%) — Solid Lines", color="#111")
ax2_loss.set_ylabel("Stage-4 Training CE Loss — Dotted Lines", color="#555")
ax2.set_ylim(40, 88)
ax2_loss.set_ylim(-0.005, 0.25)
ax2.set_xticks(range(1, 9))
ax2.set_title("B. Memorization Without Generalization (Stage 4)")
ax2.annotate("Mamba-2 loss → 0.0001\n(100% train memorization)\nwhile Val Acc stays ~50–52%",
             xy=(7.5, 51.5), xytext=(3.1, 67.0),
             arrowprops=dict(arrowstyle="->", color=C_MAMBA, lw=1.3),
             fontsize=8.3, fontweight="bold", color="#993D00",
             bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF8F0", edgecolor=C_MAMBA, lw=0.9))
ax2.legend(handles=l_handles, loc="upper left", fontsize=8.0, frameon=True, framealpha=0.94)
save_fig(fig, "fig3_hop_and_memorization")

# -----------------------------------------------------------------------------
# FIGURE 4: Mechanistic Autopsy — SVD Subspace Rank & Logit-Lens Path Mass (GPT-2 + Mamba-2)
# -----------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.1), gridspec_kw={"wspace": 0.25})

# Panel A: SVD Participation Ratio & Shannon Effective Rank
svd_specs = [
    ("GPT-2\nh_100\n(Unw)",       DATA[("gpt2", 101, "h_100")], C_LAT),
    ("GPT-2\nh_067+W\n(Unw)",     DATA[("gpt2", 101, "h_067_proj")], C_LAT2),
    ("GPT-2\nh_100\n(Wall)",      DATA[("gpt2", 101, "h_100_walled")], C_WALL),
    ("GPT-2\nh_067+W\n(Wall)",    DATA[("gpt2", 101, "h_067_proj_walled")], "#E08214"),
    ("GPT-2\nr=32\n(Wall)",       DATA[("gpt2", 101, "h_067_r32_walled")], "#B2182B"),
    ("GPT-2\nr=8\n(Wall)",        DATA[("gpt2", 101, "h_067_r8_walled")], "#800026"),
    ("Mamba-2\nh_100\n(SSM)",     DATA[("mamba2", 101, "h_100")], C_MAMBA),
    ("Mamba-2\nh_067+W\n(SSM)",   DATA[("mamba2", 101, "h_067_proj")], "#D95F02"),
]
xs = np.arange(len(svd_specs))
bw = 0.36
prs = [s[1]["z_svd_rank"]["participation_ratio"] for s in svd_specs]
shs = [s[1]["z_svd_rank"]["shannon_eff_rank"] for s in svd_specs]
cols = [s[2] for s in svd_specs]

ax1.bar(xs - bw/2, prs, bw, color=cols, alpha=0.92, edgecolor="#222", lw=0.7, label="Participation Ratio (PR)")
ax1.bar(xs + bw/2, shs, bw, color=cols, alpha=0.38, edgecolor="#222", lw=0.7, hatch="///", label="Shannon Effective Rank")
ax1.axvline(5.5, color="#555", linestyle="--", lw=1.1)

for i in range(len(svd_specs)):
    ax1.text(xs[i] - bw/2, prs[i] + 0.35, f"{prs[i]:.1f}", ha="center", fontsize=7.6, fontweight="bold")
    ax1.text(xs[i] + bw/2, shs[i] + 0.35, f"{shs[i]:.1f}", ha="center", fontsize=7.6, color="#333")

ax1.set_xticks(xs)
ax1.set_xticklabels([s[0] for s in svd_specs], fontsize=8.0)
ax1.set_ylabel("Effective Latent Dimensionality (out of d = 768)")
ax1.set_ylim(0, max(shs) * 1.22)
ax1.set_title("A. Latent Subspace Collapse vs. Mid-Layer Expansion")
ax1.legend(loc="upper left", frameon=True, framealpha=0.95)

# Panel B: Logit-Lens Path Probability Mass across Steps 1–4 (at 1.00L)
ll_specs = [
    ("GPT-2 h_100 (Unw)",     DATA[("gpt2", 101, "h_100")], C_LAT, "-o"),
    ("GPT-2 h_067+W (Unw)",   DATA[("gpt2", 101, "h_067_proj")], C_LAT2, "-^"),
    ("GPT-2 h_100 (Wall)",    DATA[("gpt2", 101, "h_100_walled")], C_WALL, "--v"),
    ("GPT-2 h_067+W (Wall)",  DATA[("gpt2", 101, "h_067_proj_walled")], "#B2182B", "--s"),
    ("Mamba-2 h_100 (SSM)",   DATA[("mamba2", 101, "h_100")], C_MAMBA, ":P"),
    ("Mamba-2 h_067+W (SSM)", DATA[("mamba2", 101, "h_067_proj")], "#8C510A", "-D"),
]
steps = [1, 2, 3, 4]
for lbl, rec, col, fmt in ll_specs:
    pms = []
    for st in steps:
        d = (rec.get("logit_lens") or {}).get(f"step_{st}", {}).get("100", {})
        pms.append(d.get("mean_path_mass", 0.0) * 100.0)
    ax2.plot(steps, pms, fmt, color=col, lw=2.2, ms=6.2, label=lbl)

ax2.annotate("Mamba-2 h_067+W breaks '###'\nattractor (0.0% → 8.36% path mass)\nyet still scores 53.75% (chance)!",
             xy=(4, 8.36), xytext=(1.35, 11.5),
             arrowprops=dict(arrowstyle="->", color="#8C510A", lw=1.3),
             fontsize=8.2, fontweight="bold", color="#6E3B00",
             bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF8EE", edgecolor="#8C510A", lw=0.9))

ax2.set_xticks(steps)
ax2.set_xticklabels([f"Slot {s}" for s in steps])
ax2.set_xlabel("Latent Thought Slot (Step 1 → Step 4)")
ax2.set_ylabel("Mean Graph-Path Token Probability Mass at 1.00L (%)")
ax2.set_title("B. Logit-Lens Path Mass & Mamba-2 Attractor Escape")
ax2.legend(loc="upper left", fontsize=8.0, frameon=True, framealpha=0.95)
save_fig(fig, "fig4_mechanistic_autopsy")

print("=" * 95)
print("ANALYSIS & FIGURE GENERATION COMPLETE — ALL 23/23 ARMS VERIFIED")
print("=" * 95)
print(f"Saved scorecard : {OUT_DIR / 'paper5_scorecard.md'}")
print(f"Saved metrics   : {OUT_DIR / 'paper5_metrics.json'}")
print(f"Saved tables    : {sorted(p.name for p in TAB_DIR.glob('*.tex'))}")
print(f"Saved figures   : {sorted(p.name for p in FIG_DIR.glob('*.png'))}")
print("=" * 95)
print()
print(scorecard_text)
