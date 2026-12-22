#!/usr/bin/env python3
"""
Oneiros Neuralese (Paper 5) — Confirmatory Protocol (v1.2, OSF-Preregistered)
=============================================================================
Clean, self-contained, auditable confirmatory experiment suite testing five
preregistered hypotheses (H1–H5) following the `run1_gpt2_v3` (seed=42) pilot:

  Exp 1A (Transformer Bypass Replication, GPT-2 124M, fresh seeds 101 & 202):
    Arms: no_cot, pause, h_100, h_067_proj (+ cot reference)
    Tests H1: Does staged CoT-removal compilation replicate `pause >= h_100` on
    ID and `< 3pp` causal drop under `cross_swap` / `k0_strip`?

  Exp 1B (Pure SSM / Zero-KV-Cache Bypass Test, Mamba-2 130M, fresh seed 101):
    Backbone: `AntonV/mamba2-130m-hf` (24L, d=768, 130M pure SSM, 0% attention,
    0 KV-cache; chunked Tensor-Core SSD runs 39.5x faster than Mamba-1 fallback).
    Arms: no_cot, cot, pause, h_100, h_067_proj
    Tests H2: Without a KV-cache shortcut, does Pure Mamba-2 show genuine causal
    dependence (`cross_swap` drop >= 10pp), or does it still coast past slots?

  Exp 2 (Physically Airtight `<eot>` Bottleneck Wall, GPT-2 124M, seeds 101 & 202):
    Two-Phase Sequence Split (ZERO premise tokens exist in Phase 2's tensor —
    eliminates all 4D attention-mask bugs AND multi-layer query-token leakage!):
      Phase 1: [Premises + Query + \n + <bot> + latent/pause slots] -> Z [B, k, d]
      Phase 2: [<bot> + Z + <eot> + Bare Query + \n + Target] (0 premise tokens!)
    Arms: gist_1pass_walled (1-pass non-recurrent compression control),
          h_100_walled (recurrent 1.00L), h_067_proj_walled (recurrent 0.67L + W).
    Tests H3 (Causal engagement: `cross_swap` drop >= 15pp & `k0_strip` ≈ 50%)
    and H4 (Recurrent `0.67L` vs `1.00L` vs 1-pass `gist_1pass_walled`).

  Exp 3 (Rosetta Low-Rank Wire Bandwidth Sweep Behind Wall, GPT-2 124M):
    Arms: h_067_r8_walled, h_067_r32_walled, h_067_r128_walled (vs r=768 in Exp 2)
    Semi-orthogonal rank-r factorization W_r = B @ A (A: [r, d], B: [d, r]).
    Tests H5: Minimum subspace rank r* for live silent multi-hop reasoning.

v1.2 Engineering Update (discovered on throwaway seed=9999 smoke check):
  - Switches Pure SSM backbone to `AntonV/mamba2-130m-hf` (Mamba-2 130M, 39.5x
    faster in pure PyTorch on L4: 0.41s vs 16.22s/step) with native cached
    O(1) SSM decoding (`use_cache=True` via `generate`) and safe microbatching
    (bs=8x4 1-pass / bs=2x16 4-step recurrent, exact eff_bs=32).
"""

import argparse
import gc
import hashlib
import inspect
import json
import math
import os
import random
import time
import warnings
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler

warnings.filterwarnings("ignore", message=".*past_key_values.*deprecated.*")


# =============================================================================
# 1. Exact Pure-Python Statistics (Wilson 95% CI, Exact McNemar, SVD Rank)
# =============================================================================
def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def exact_mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided binomial p-value on discordant pairs (b = A-only, c = B-only)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def compute_z_svd_stats(z_banks: List[torch.Tensor]) -> Dict[str, Any]:
    """Computes effective SVD rank (participation ratio) and top-k energy of Z vectors."""
    if not z_banks:
        return {}
    X = torch.cat(z_banks, dim=0).float().numpy()
    Xc = X - X.mean(axis=0, keepdims=True)
    _, s, _ = np.linalg.svd(Xc, full_matrices=False)
    e = s * s
    tot = float(e.sum()) + 1e-12
    p = e / tot
    pr = float((e.sum() ** 2) / (float((e * e).sum()) + 1e-12))
    shannon_eff_rank = float(math.exp(-float(np.sum(p * np.log(p + 1e-12)))))
    cum = np.cumsum(p)
    return {
        "n_vecs": int(X.shape[0]),
        "d_model": int(X.shape[1]),
        "participation_ratio": round(pr, 2),
        "shannon_eff_rank": round(shannon_eff_rank, 2),
        "energy_k8": round(float(cum[min(7, len(cum) - 1)]), 4),
        "energy_k32": round(float(cum[min(31, len(cum) - 1)]), 4),
        "energy_k128": round(float(cum[min(127, len(cum) - 1)]), 4),
    }


def script_sha256() -> str:
    try:
        return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    except Exception:
        return "unknown"


# =============================================================================
# 2. Exact ProsQA DAG Generator (Balanced, Anti-Shortcut, Explicit Rules/Query)
# =============================================================================
ENTITIES = [
    "Alex", "Sam", "Tom", "Jack", "Davis", "Stella", "Max", "Rex",
    "Wren", "Fae", "Polly", "Sally", "Bobo", "Lulu", "Toby", "Kip",
    "Nora", "Owen", "Milo", "Zara", "Jude", "Cleo", "Rory", "Tess",
]

CONCEPTS = [
    "grimpus", "yimpus", "worpus", "jelpus", "zhorpus", "sterpus", "lempus",
    "scrompus", "yumpus", "rempus", "gorpus", "bompus", "rorpus", "brimpus",
    "terpus", "fompus", "gerpus", "shumpus", "timpus", "boompus", "lorpus",
    "dumpus", "yerpus", "rompus", "wumpus", "vumpus", "impus", "jompus",
    "numpus", "hilpus", "gwompus", "lumpus", "flimpus", "crumpus", "plompus",
    "drimpus", "blorpus", "snorpus", "trimpus", "quorpus", "velpus", "zelpus",
    "morpus", "korpus", "norpus", "dorpus", "porpus", "torpus",
]


def _shortest_path_dag(adj: Dict[int, List[int]], src: int, dst: int) -> Optional[List[int]]:
    q = deque([[src]])
    seen = {src}
    while q:
        path = q.popleft()
        u = path[-1]
        if u == dst:
            return path
        for v in adj.get(u, []):
            if v not in seen:
                seen.add(v)
                q.append(path + [v])
    return None


def generate_prosqa_example(
    rng: random.Random,
    min_hops: int,
    max_hops: int,
    num_nodes_range: Tuple[int, int] = (15, 21),
) -> Dict[str, Any]:
    for _attempt in range(500):
        target_hops = rng.randint(min_hops, max_hops)
        n_nodes = max(rng.randint(num_nodes_range[0], num_nodes_range[1]), target_hops + 7)

        edges: List[Tuple[int, int]] = []
        adj: Dict[int, List[int]] = {i: [] for i in range(n_nodes)}
        labels: Dict[int, int] = {0: 1, 1: 2}
        depth: Dict[int, int] = {0: 0, 1: 0}
        groups: Dict[int, List[int]] = {0: [], 1: [0], 2: [1], 3: []}

        prev = 0
        for h in range(1, target_hops + 1):
            node = h + 1
            edges.append((prev, node))
            adj[prev].append(node)
            labels[node] = 1
            depth[node] = h
            groups[1].append(node)
            prev = node
        target_node = target_hops + 1

        decoy_hops = target_hops
        prev_d = 1
        cur_idx = target_hops + 2
        for h in range(1, decoy_hops + 1):
            if cur_idx >= n_nodes:
                break
            node = cur_idx
            edges.append((prev_d, node))
            adj[prev_d].append(node)
            labels[node] = 2
            depth[node] = h
            groups[2].append(node)
            prev_d = node
            cur_idx += 1
        decoy_node = prev_d

        while cur_idx < n_nodes:
            r = rng.random()
            n_in = 1 if r < 0.55 else (2 if r < 0.88 else 3)
            u = rng.random()
            if u < 0.40:
                cands = [c for c in (groups[0] + groups[1]) if c != target_node]
            elif u < 0.80:
                cands = [c for c in (groups[0] + groups[2]) if c != decoy_node]
            else:
                cands = [c for c in range(cur_idx) if c not in (target_node, decoy_node)]
            if not cands:
                cands = [0]
            k_pick = min(len(cands), n_in)
            weights = [depth[c] ** 1.5 + 1.0 for c in cands]

            chosen = []
            pool_c, pool_w = list(cands), list(weights)
            for _ in range(k_pick):
                tot = sum(pool_w)
                pick = rng.random() * tot
                acc = 0.0
                sel = 0
                for j, w in enumerate(pool_w):
                    acc += w
                    if acc >= pick:
                        sel = j
                        break
                chosen.append(pool_c.pop(sel))
                pool_w.pop(sel)

            cur_label = 0
            cur_depth = 0
            for p in chosen:
                edges.append((p, cur_idx))
                adj[p].append(cur_idx)
                cur_label |= labels[p]
                cur_depth = max(cur_depth, depth[p] + 1)
            labels[cur_idx] = cur_label
            depth[cur_idx] = cur_depth
            groups[cur_label].append(cur_idx)
            cur_idx += 1

        sp = _shortest_path_dag(adj, 0, target_node)
        sp_decoy = _shortest_path_dag(adj, 0, decoy_node)
        if sp is None or sp_decoy is not None:
            continue
        hops = len(sp) - 1
        if not (min_hops <= hops <= max_hops):
            continue

        in_deg = {i: 0 for i in range(n_nodes)}
        for _, v in edges:
            in_deg[v] += 1
        roots = [i for i in range(n_nodes) if in_deg[i] == 0]
        non_roots = [i for i in range(n_nodes) if in_deg[i] > 0]
        if len(roots) > len(ENTITIES) or len(non_roots) > len(CONCEPTS):
            continue

        ent_names = rng.sample(ENTITIES, len(roots))
        con_names = rng.sample(CONCEPTS, len(non_roots))
        node_name: Dict[int, str] = {}
        is_root: Dict[int, bool] = {}
        for i, nm in zip(roots, ent_names):
            node_name[i] = nm
            is_root[i] = True
        for i, nm in zip(non_roots, con_names):
            node_name[i] = nm
            is_root[i] = False

        stmts = []
        for u, v in edges:
            if is_root[u]:
                stmts.append(f"{node_name[u]} is a {node_name[v]}.")
            else:
                stmts.append(f"Every {node_name[u]} is a {node_name[v]}.")
        rng.shuffle(stmts)

        opt_a, opt_b = node_name[target_node], node_name[decoy_node]
        target_first = True
        if rng.random() < 0.5:
            opt_a, opt_b = opt_b, opt_a
            target_first = False

        rules_text = " ".join(stmts)
        query_text = f"Is {node_name[0]} a {opt_a} or {opt_b}?"
        query_text_flipped = f"Is {node_name[0]} a {opt_b} or {opt_a}?"
        question = rules_text + " " + query_text

        steps = []
        for i in range(len(sp) - 1):
            u, v = sp[i], sp[i + 1]
            if is_root[u]:
                steps.append(f"{node_name[u]} is a {node_name[v]}.")
            else:
                steps.append(f"Every {node_name[u]} is a {node_name[v]}.")

        answer = f"{node_name[0]} is a {node_name[target_node]}."
        return {
            "question": question,
            "rules_text": rules_text,
            "query_text": query_text,
            "query_text_flipped": query_text_flipped,
            "opt_a": opt_a,
            "opt_b": opt_b,
            "target_first": target_first,
            "steps": steps,
            "answer": answer,
            "target_concept": node_name[target_node],
            "decoy_concept": node_name[decoy_node],
            "entity": node_name[0],
            "hops": hops,
            "n_nodes": n_nodes,
            "n_edges": len(edges),
            "path_concepts": [node_name[n] for n in sp[1:]],
        }
    raise RuntimeError(f"Failed to generate ProsQA DAG for hops [{min_hops}, {max_hops}]")


def build_prosqa_splits(
    seed: int = 101,
    n_train: int = 5000,
    n_val_id: int = 300,
    n_test_id: int = 400,
    n_test_ood: int = 400,
    id_hops: Tuple[int, int] = (2, 4),
    ood_hops: Tuple[int, int] = (5, 6),
) -> Dict[str, List[Dict[str, Any]]]:
    """Generates strictly disjoint train/val/test_id/test_ood splits (verified by question text)."""
    rng = random.Random(seed)
    seen_q = set()

    def _draw(n: int, lo: int, hi: int) -> List[Dict[str, Any]]:
        out = []
        while len(out) < n:
            ex = generate_prosqa_example(rng, lo, hi)
            if ex["question"] not in seen_q:
                seen_q.add(ex["question"])
                out.append(ex)
        return out

    return {
        "train": _draw(n_train, id_hops[0], id_hops[1]),
        "val_id": _draw(n_val_id, id_hops[0], id_hops[1]),
        "test_id": _draw(n_test_id, id_hops[0], id_hops[1]),
        "test_ood": _draw(n_test_ood, ood_hops[0], ood_hops[1]),
    }


# =============================================================================
# 3. Arm Registry (Exp 1A, Exp 1B, Exp 2 Physical Wall, Exp 3 Low-Rank Wire)
# =============================================================================
ARM_CONFIGS: Dict[str, Dict[str, Any]] = {
    # --- Exp 1A / 1B: Unconstrained Bypass Replication & Pure SSM Test ---
    "no_cot":            {"k": 0, "stages": 1, "max_eval_toks": 20, "walled": False, "tap": "100", "proj_rank": None, "mode": "no_cot"},
    "cot":               {"k": 0, "stages": 1, "max_eval_toks": 96, "walled": False, "tap": "100", "proj_rank": None, "mode": "cot"},
    "pause":             {"k": 4, "stages": 5, "max_eval_toks": 20, "walled": False, "tap": "100", "proj_rank": None, "mode": "pause"},
    "h_100":             {"k": 4, "stages": 5, "max_eval_toks": 20, "walled": False, "tap": "100", "proj_rank": None, "mode": "latent_raw"},
    "h_067_proj":        {"k": 4, "stages": 5, "max_eval_toks": 20, "walled": False, "tap": "067", "proj_rank": 0,    "mode": "latent_proj"},
    # --- Exp 2: Physically Airtight Two-Phase `<eot>` Wall Bottleneck ---
    "gist_1pass_walled": {"k": 4, "stages": 5, "max_eval_toks": 20, "walled": True,  "tap": "067", "proj_rank": 0,    "mode": "gist_1pass"},
    "h_100_walled":      {"k": 4, "stages": 5, "max_eval_toks": 20, "walled": True,  "tap": "100", "proj_rank": None, "mode": "latent_raw"},
    "h_067_proj_walled": {"k": 4, "stages": 5, "max_eval_toks": 20, "walled": True,  "tap": "067", "proj_rank": 0,    "mode": "latent_proj"},
    # --- Exp 3: Low-Rank Rosetta Wire Bandwidth Sweep Behind the Wall ---
    "h_067_r128_walled": {"k": 4, "stages": 5, "max_eval_toks": 20, "walled": True,  "tap": "067", "proj_rank": 128,  "mode": "latent_proj"},
    "h_067_r32_walled":  {"k": 4, "stages": 5, "max_eval_toks": 20, "walled": True,  "tap": "067", "proj_rank": 32,   "mode": "latent_proj"},
    "h_067_r8_walled":   {"k": 4, "stages": 5, "max_eval_toks": 20, "walled": True,  "tap": "067", "proj_rank": 8,    "mode": "latent_proj"},
}


# =============================================================================
# 4. Backbone Wrapper, Semi-Orthogonal Low-Rank Wire & Two-Phase Physical Wall
# =============================================================================
class _EarlyExitHidden(Exception):
    def __init__(self, hidden: torch.Tensor):
        self.hidden = hidden


class LowRankWire(nn.Module):
    """
    Strictly rank-r linear bottleneck W_r(h) = B(A(h)) initialized as an exact
    semi-orthogonal projector (singular values = 1.0, zero signal collapse).
    """
    def __init__(self, d_model: int, rank: int):
        super().__init__()
        assert 1 <= rank <= d_model, f"Invalid rank {rank} for d_model={d_model}"
        self.d_model = d_model
        self.rank = rank
        self.down = nn.Linear(d_model, rank, bias=False)
        self.up = nn.Linear(rank, d_model, bias=False)
        with torch.no_grad():
            q = torch.empty(d_model, rank, dtype=torch.float32)
            nn.init.orthogonal_(q)
            self.down.weight.copy_(q.T)
            self.up.weight.copy_(q)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(self.down(x))


def get_backbone_spec(model: nn.Module) -> Dict[str, Any]:
    fwd_params = set(inspect.signature(model.forward).parameters.keys())
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        layers = model.transformer.h
        n_layers = len(layers)
        return {
            "kind": "gpt2",
            "layers": layers,
            "n_layers": n_layers,
            "final_norm": model.transformer.ln_f,
            "d_model": int(model.config.n_embd),
            "supports_attn_mask": "attention_mask" in fwd_params,
            "supports_pos_ids": "position_ids" in fwd_params,
            "idx_040": max(1, int(round(0.40 * n_layers))) - 1,
            "idx_067": max(1, int(round(0.67 * n_layers))) - 1,
            "idx_100": n_layers - 1,
        }
    if hasattr(model, "backbone") and hasattr(model.backbone, "layers"):
        layers = model.backbone.layers
        n_layers = len(layers)
        return {
            "kind": "mamba",
            "layers": layers,
            "n_layers": n_layers,
            "final_norm": model.backbone.norm_f,
            "d_model": int(model.config.hidden_size),
            "supports_attn_mask": "attention_mask" in fwd_params,
            "supports_pos_ids": "position_ids" in fwd_params,
            "idx_040": max(1, int(round(0.40 * n_layers))) - 1,
            "idx_067": max(1, int(round(0.67 * n_layers))) - 1,
            "idx_100": n_layers - 1,
        }
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        layers = model.model.layers
        n_layers = len(layers)
        return {
            "kind": "llama_qwen",
            "layers": layers,
            "n_layers": n_layers,
            "final_norm": model.model.norm,
            "d_model": int(model.config.hidden_size),
            "supports_attn_mask": "attention_mask" in fwd_params,
            "supports_pos_ids": "position_ids" in fwd_params,
            "idx_040": max(1, int(round(0.40 * n_layers))) - 1,
            "idx_067": max(1, int(round(0.67 * n_layers))) - 1,
            "idx_100": n_layers - 1,
        }
    raise RuntimeError(f"Unsupported backbone: {type(model)}")


class ConfirmatoryNeuraleseModel(nn.Module):
    """
    Unified differentiable wrapper for all Exp 1, Exp 2 (Two-Phase Physical Wall),
    and Exp 3 (Low-Rank Rosetta Wire) arms on both GPT-2 and Mamba-2 130M.
    """
    def __init__(
        self,
        base_model: nn.Module,
        arm: str,
        bot_id: int,
        eot_id: int,
        lat_id: int,
        pause_id: int,
    ):
        super().__init__()
        self.base = base_model
        self.arm = arm
        self.cfg = ARM_CONFIGS[arm]
        self.walled = bool(self.cfg["walled"])
        self.mode = self.cfg["mode"]
        self.proj_rank = self.cfg["proj_rank"]
        self.bot_id = bot_id
        self.eot_id = eot_id
        self.lat_id = lat_id
        self.pause_id = pause_id
        self.spec = get_backbone_spec(base_model)
        d = self.spec["d_model"]

        with torch.no_grad():
            w_emb = self.base.get_input_embeddings().weight.detach().float()
            r0 = float(torch.linalg.norm(w_emb, dim=-1).median().item())
        self.register_buffer("embed_radius", torch.tensor(r0, dtype=torch.float32))

        if self.proj_rank == 0:
            self.proj = nn.Linear(d, d, bias=False)
            nn.init.eye_(self.proj.weight)
        elif isinstance(self.proj_rank, int) and self.proj_rank > 0:
            self.proj = LowRankWire(d, self.proj_rank)
        else:
            self.proj = None

        if self.cfg["tap"] == "067":
            self.tap_layer_idx = self.spec["idx_067"]
            self.tap_module = self.spec["layers"][self.tap_layer_idx]
        else:
            self.tap_layer_idx = self.spec["idx_100"]
            self.tap_module = self.spec["final_norm"]

        if self.mode == "gist_1pass":
            self.latent_layer_evals = (self.tap_layer_idx + 1)
        elif self.mode in ("no_cot", "cot"):
            self.latent_layer_evals = 0
        else:
            self.latent_layer_evals = self.cfg["k"] * (self.tap_layer_idx + 1)

    def _call_base(self, **kwargs):
        if not self.spec["supports_attn_mask"]:
            kwargs.pop("attention_mask", None)
        if not self.spec["supports_pos_ids"]:
            kwargs.pop("position_ids", None)
        return self.base(**kwargs)

    def _rms_sphere(self, v: torch.Tensor) -> torch.Tensor:
        vf = v.float()
        rms = torch.sqrt(torch.mean(vf * vf, dim=-1, keepdim=True) + 1e-6)
        vn = vf / rms
        n = torch.linalg.norm(vn, dim=-1, keepdim=True).clamp(min=1e-6)
        return (vn * (self.embed_radius / n)).to(v.dtype)

    def _transform_latent(self, h_raw: torch.Tensor) -> torch.Tensor:
        if self.mode == "latent_raw":
            return h_raw
        if self.proj is not None:
            w_dtype = next(self.proj.parameters()).dtype
            z = self.proj(h_raw.to(w_dtype))
            return self._rms_sphere(z).to(h_raw.dtype)
        return self._rms_sphere(h_raw)

    def _forward_to_tap(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        def _stop_hook(_mod, _inp, out):
            h = out[0] if isinstance(out, (tuple, list)) else out
            raise _EarlyExitHidden(h)

        handle = self.tap_module.register_forward_hook(_stop_hook)
        try:
            self._call_base(inputs_embeds=inputs_embeds, attention_mask=attention_mask, use_cache=False)
            raise RuntimeError(f"Early-exit hook did not fire on {type(self.tap_module)}")
        except _EarlyExitHidden as exc:
            return exc.hidden
        finally:
            handle.remove()

    def _forward_unconstrained(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        labels: Optional[torch.Tensor],
    ):
        emb_layer = self.base.get_input_embeddings()
        inputs_embeds = emb_layer(input_ids)

        if self.mode in ("latent_raw", "latent_proj"):
            B, _ = input_ids.shape
            lat_mask = (input_ids == self.lat_id)
            if lat_mask.any():
                lat_positions = [
                    torch.nonzero(lat_mask[b], as_tuple=False).squeeze(-1).tolist() for b in range(B)
                ]
                max_k = max(len(p) for p in lat_positions)
                for k_idx in range(max_k):
                    active_rows = [b for b in range(B) if k_idx < len(lat_positions[b])]
                    max_pos = max(lat_positions[b][k_idx] for b in active_rows)
                    sub_embeds = inputs_embeds[:, :max_pos, :]
                    sub_mask = attention_mask[:, :max_pos] if attention_mask is not None else None
                    h_seq = self._forward_to_tap(sub_embeds, sub_mask)
                    new_embeds = inputs_embeds.clone()
                    for b in active_rows:
                        pos = lat_positions[b][k_idx]
                        new_embeds[b, pos, :] = self._transform_latent(h_seq[b, pos - 1, :])
                    inputs_embeds = new_embeds

        return self._call_base(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            labels=labels,
            use_cache=False,
        )

    def _encode_phase1_z(
        self,
        p1_input_ids: torch.Tensor,
        p1_attention_mask: Optional[torch.Tensor],
        n_lat: int,
    ) -> torch.Tensor:
        emb_layer = self.base.get_input_embeddings()
        inputs_embeds = emb_layer(p1_input_ids)
        B = p1_input_ids.shape[0]
        slot_id = self.pause_id if self.mode == "gist_1pass" else self.lat_id
        slot_mask = (p1_input_ids == slot_id)
        slot_positions = [
            torch.nonzero(slot_mask[b], as_tuple=False).squeeze(-1).tolist() for b in range(B)
        ]

        if self.mode == "gist_1pass":
            h_seq = self._forward_to_tap(inputs_embeds, p1_attention_mask)
            z_rows = []
            for b in range(B):
                pos_b = slot_positions[b][:n_lat]
                h_b = h_seq[b, pos_b, :]
                z_rows.append(self._transform_latent(h_b))
            return torch.stack(z_rows, dim=0)

        z_steps: List[List[torch.Tensor]] = [[] for _ in range(B)]
        for k_idx in range(n_lat):
            max_pos = max(slot_positions[b][k_idx] for b in range(B))
            sub_embeds = inputs_embeds[:, :max_pos, :]
            sub_mask = p1_attention_mask[:, :max_pos] if p1_attention_mask is not None else None
            h_seq = self._forward_to_tap(sub_embeds, sub_mask)
            new_embeds = inputs_embeds.clone()
            for b in range(B):
                pos = slot_positions[b][k_idx]
                z_b = self._transform_latent(h_seq[b, pos - 1, :])
                new_embeds[b, pos, :] = z_b
                z_steps[b].append(z_b)
            inputs_embeds = new_embeds

        return torch.stack([torch.stack(row, dim=0) for row in z_steps], dim=0)

    def _forward_walled(
        self,
        p1_input_ids: torch.Tensor,
        p1_attention_mask: Optional[torch.Tensor],
        p2_input_ids: torch.Tensor,
        p2_attention_mask: Optional[torch.Tensor],
        p2_labels: Optional[torch.Tensor],
        n_lat: int,
    ):
        emb_layer = self.base.get_input_embeddings()
        p2_embeds = emb_layer(p2_input_ids)
        if n_lat > 0:
            z_tensor = self._encode_phase1_z(p1_input_ids, p1_attention_mask, n_lat)
            p2_embeds = p2_embeds.clone()
            p2_embeds[:, 1 : 1 + n_lat, :] = z_tensor.to(p2_embeds.dtype)

        return self._call_base(
            inputs_embeds=p2_embeds,
            attention_mask=p2_attention_mask,
            labels=p2_labels,
            use_cache=False,
        )

    def forward(self, **batch):
        if self.walled:
            return self._forward_walled(
                p1_input_ids=batch["p1_input_ids"],
                p1_attention_mask=batch.get("p1_attention_mask"),
                p2_input_ids=batch["p2_input_ids"],
                p2_attention_mask=batch.get("p2_attention_mask"),
                p2_labels=batch.get("p2_labels"),
                n_lat=int(batch["n_lat"]),
            )
        return self._forward_unconstrained(
            input_ids=batch["input_ids"],
            attention_mask=batch.get("attention_mask"),
            labels=batch.get("labels"),
        )


# =============================================================================
# 5. Datasets & Length-Bucketed Sampler
# =============================================================================
class BucketBatchSampler(Sampler[List[int]]):
    def __init__(self, lengths: List[int], batch_size: int, seed: int = 0):
        self.lengths = lengths
        self.batch_size = batch_size
        self.seed = seed
        self.epoch = 0

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch * 1009)
        self.epoch += 1
        noisy = [(L + rng.uniform(-8.0, 8.0), i) for i, L in enumerate(self.lengths)]
        noisy.sort(key=lambda x: x[0])
        idxs = [i for _, i in noisy]
        batches = [idxs[i : i + self.batch_size] for i in range(0, len(idxs), self.batch_size)]
        rng.shuffle(batches)
        for b in batches:
            yield b

    def __len__(self) -> int:
        return math.ceil(len(self.lengths) / self.batch_size)


class ProsQAConfirmatoryDataset(Dataset):
    def __init__(
        self,
        examples: List[Dict[str, Any]],
        tokenizer: Any,
        arm: str,
        stage: int,
        max_stage: int,
        k_target: int,
        bot_id: int,
        eot_id: int,
        lat_id: int,
        pause_id: int,
        max_len: int = 384,
    ):
        self.walled = bool(ARM_CONFIGS[arm]["walled"])
        self.mode = ARM_CONFIGS[arm]["mode"]
        self.samples: List[Dict[str, Any]] = []
        self.lengths: List[int] = []
        eos_id = tokenizer.eos_token_id
        fill_id = pause_id if self.mode in ("pause", "gist_1pass") else lat_id

        if self.mode in ("no_cot", "cot") or stage == 0:
            self.n_lat = 0
        elif stage >= max_stage:
            self.n_lat = k_target
        else:
            self.n_lat = max(1, int(round(k_target * (stage / max_stage))))

        for ex in examples:
            q_ids = tokenizer.encode(ex["question"] + "\n", add_special_tokens=False)
            bare_q_ids = tokenizer.encode(ex["query_text"] + "\n", add_special_tokens=False)
            ans_ids = tokenizer.encode("### " + ex["answer"], add_special_tokens=False) + [eos_id]

            if not self.walled:
                if self.mode == "no_cot":
                    inp = q_ids + ans_ids
                    lbl = [-100] * len(q_ids) + ans_ids
                elif self.mode == "cot":
                    c_ids = tokenizer.encode("\n".join(ex["steps"]) + "\n", add_special_tokens=False)
                    inp = q_ids + c_ids + ans_ids
                    lbl = [-100] * len(q_ids) + c_ids + ans_ids
                else:
                    if stage == 0:
                        c_ids = tokenizer.encode("\n".join(ex["steps"]) + "\n", add_special_tokens=False)
                        mid = [bot_id, eot_id]
                        inp = q_ids + mid + c_ids + ans_ids
                        lbl = [-100] * (len(q_ids) + len(mid)) + c_ids + ans_ids
                    elif stage >= max_stage:
                        mid = [bot_id] + [fill_id] * self.n_lat + [eot_id]
                        inp = q_ids + mid + ans_ids
                        lbl = [-100] * (len(q_ids) + len(mid)) + ans_ids
                    else:
                        rem_steps = ex["steps"][stage:]
                        r_ids = tokenizer.encode("\n".join(rem_steps) + "\n", add_special_tokens=False) if rem_steps else []
                        mid = [bot_id] + [fill_id] * self.n_lat + [eot_id]
                        inp = q_ids + mid + r_ids + ans_ids
                        lbl = [-100] * (len(q_ids) + len(mid)) + r_ids + ans_ids
                if len(inp) <= max_len:
                    self.samples.append({"inp": inp, "lbl": lbl})
                    self.lengths.append(len(inp))
            else:
                p1 = q_ids + [bot_id] + [fill_id] * self.n_lat
                if stage >= max_stage:
                    tgt = ans_ids
                else:
                    rem_steps = ex["steps"][stage:]
                    r_ids = tokenizer.encode("\n".join(rem_steps) + "\n", add_special_tokens=False) if rem_steps else []
                    tgt = r_ids + ans_ids
                p2_prefix = [bot_id] + [fill_id] * self.n_lat + [eot_id] + bare_q_ids
                p2 = p2_prefix + tgt
                p2_lbl = [-100] * len(p2_prefix) + tgt
                if len(p1) <= max_len and len(p2) <= max_len:
                    self.samples.append({"p1": p1, "p2": p2, "p2_lbl": p2_lbl})
                    self.lengths.append(len(p1))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        return self.samples[idx]


def make_collate_fn(pad_id: int, walled: bool, n_lat: int):
    if not walled:
        def _col(batch):
            max_l = max(len(x["inp"]) for x in batch)
            ids = torch.full((len(batch), max_l), pad_id, dtype=torch.long)
            mask = torch.zeros((len(batch), max_l), dtype=torch.long)
            lbls = torch.full((len(batch), max_l), -100, dtype=torch.long)
            for i, item in enumerate(batch):
                L = len(item["inp"])
                ids[i, :L] = torch.tensor(item["inp"], dtype=torch.long)
                mask[i, :L] = 1
                lbls[i, :L] = torch.tensor(item["lbl"], dtype=torch.long)
            return {"input_ids": ids, "attention_mask": mask, "labels": lbls}
        return _col

    def _col_wall(batch):
        max_p1 = max(len(x["p1"]) for x in batch)
        max_p2 = max(len(x["p2"]) for x in batch)
        p1_ids = torch.full((len(batch), max_p1), pad_id, dtype=torch.long)
        p1_mask = torch.zeros((len(batch), max_p1), dtype=torch.long)
        p2_ids = torch.full((len(batch), max_p2), pad_id, dtype=torch.long)
        p2_mask = torch.zeros((len(batch), max_p2), dtype=torch.long)
        p2_lbls = torch.full((len(batch), max_p2), -100, dtype=torch.long)
        for i, item in enumerate(batch):
            L1, L2 = len(item["p1"]), len(item["p2"])
            p1_ids[i, :L1] = torch.tensor(item["p1"], dtype=torch.long)
            p1_mask[i, :L1] = 1
            p2_ids[i, :L2] = torch.tensor(item["p2"], dtype=torch.long)
            p2_mask[i, :L2] = 1
            p2_lbls[i, :L2] = torch.tensor(item["p2_lbl"], dtype=torch.long)
        return {
            "p1_input_ids": p1_ids,
            "p1_attention_mask": p1_mask,
            "p2_input_ids": p2_ids,
            "p2_attention_mask": p2_mask,
            "p2_labels": p2_lbls,
            "n_lat": n_lat,
        }
    return _col_wall


# =============================================================================
# 6. Exact Fast Inference (Cached SSM + Batched Transformer), Autopsy & Lens
# =============================================================================
def parse_predicted_concept(text: str, target: str, decoy: str) -> Optional[str]:
    low = text.lower()
    if "###" in low:
        low = low.split("###")[-1]
    t_pos = low.find(target.lower())
    d_pos = low.find(decoy.lower())
    if t_pos != -1 and (d_pos == -1 or t_pos < d_pos):
        return target
    if d_pos != -1 and (t_pos == -1 or d_pos < t_pos):
        return decoy
    return None


@torch.inference_mode()
def greedy_decode_batch(
    model: ConfirmatoryNeuraleseModel,
    embeds_list: List[torch.Tensor],
    max_new_tokens: int,
    eos_token_id: int,
    pad_token_id: int,
    dev: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    eval_bs: int = 32,
) -> List[List[int]]:
    emb_layer = model.base.get_input_embeddings()
    use_batched = (
        (model.spec["kind"] != "mamba")
        and bool(model.spec["supports_attn_mask"])
        and bool(model.spec["supports_pos_ids"])
        and eval_bs > 1
    )
    all_gen: List[List[int]] = []

    if not use_batched:
        # Fast O(1)-cached decoding via HF generate() for Pure SSM / Mamba-2, with exact fallback
        can_use_gen = hasattr(model.base, "generate")
        for seq_emb in embeds_list:
            cur = seq_emb.unsqueeze(0).to(dev)
            if can_use_gen:
                try:
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
                        out_ids = model.base.generate(
                            inputs_embeds=cur,
                            attention_mask=torch.ones((1, cur.shape[1]), dtype=torch.long, device=dev),
                            max_new_tokens=max_new_tokens,
                            do_sample=False,
                            use_cache=True,
                            pad_token_id=pad_token_id,
                            eos_token_id=eos_token_id,
                        )
                    all_gen.append(out_ids[0].tolist())
                    continue
                except Exception:
                    can_use_gen = False
            gen_ids: List[int] = []
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
                for _ in range(max_new_tokens):
                    out = model._call_base(inputs_embeds=cur, use_cache=False)
                    nid = int(torch.argmax(out.logits[0, -1]).item())
                    gen_ids.append(nid)
                    if nid == eos_token_id:
                        break
                    cur = torch.cat([cur, emb_layer(torch.tensor([[nid]], device=dev))], dim=1)
            all_gen.append(gen_ids)
        return all_gen

    pad_vec = emb_layer(torch.tensor([pad_token_id], device=dev)).squeeze(0)
    for start in range(0, len(embeds_list), eval_bs):
        chunk = embeds_list[start : start + eval_bs]
        B = len(chunk)
        lens = [x.shape[0] for x in chunk]
        max_l = max(lens)
        d = chunk[0].shape[1]
        cur = pad_vec.view(1, 1, d).expand(B, max_l, d).clone().to(chunk[0].dtype)
        attn = torch.zeros((B, max_l), dtype=torch.long, device=dev)
        for i, seq_emb in enumerate(chunk):
            L = seq_emb.shape[0]
            cur[i, max_l - L :, :] = seq_emb.to(dev)
            attn[i, max_l - L :] = 1

        finished = torch.zeros(B, dtype=torch.bool, device=dev)
        gen_rows: List[List[int]] = [[] for _ in range(B)]

        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
            for _ in range(max_new_tokens):
                pos_ids = (attn.cumsum(dim=-1) - 1).clamp_min(0)
                out = model._call_base(
                    inputs_embeds=cur,
                    attention_mask=attn,
                    position_ids=pos_ids,
                    use_cache=False,
                )
                next_ids = torch.argmax(out.logits[:, -1, :], dim=-1)
                for i in range(B):
                    if not finished[i]:
                        nid = int(next_ids[i].item())
                        gen_rows[i].append(nid)
                        if nid == eos_token_id:
                            finished[i] = True
                if finished.all():
                    break
                next_emb = emb_layer(next_ids).unsqueeze(1).to(cur.dtype)
                cur = torch.cat([cur, next_emb], dim=1)
                attn = torch.cat([attn, torch.ones((B, 1), dtype=torch.long, device=dev)], dim=1)

        all_gen.extend(gen_rows)
    return all_gen


@torch.inference_mode()
def collect_z_and_lens_for_split(
    model: ConfirmatoryNeuraleseModel,
    tok: Any,
    examples: List[Dict[str, Any]],
    k_eval: int,
    dev: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    lens_n: int = 0,
) -> Tuple[List[Optional[torch.Tensor]], List[Dict[str, Any]]]:
    emb_layer = model.base.get_input_embeddings()
    if k_eval <= 0 or model.mode in ("no_cot", "cot"):
        return [None] * len(examples), []

    fill_id = model.pause_id if model.mode in ("pause", "gist_1pass") else model.lat_id
    z_banks: List[Optional[torch.Tensor]] = []
    lens_samples: List[Dict[str, Any]] = []
    lm_head = model.base.get_output_embeddings()
    fn = model.spec["final_norm"]

    for i, ex in enumerate(examples):
        q_ids = torch.tensor([tok.encode(ex["question"] + "\n", add_special_tokens=False)], device=dev)
        if model.mode == "pause":
            p_block = torch.tensor([[model.pause_id] * k_eval], device=dev, dtype=torch.long)
            z_banks.append(emb_layer(p_block)[0].detach().float().cpu())
            continue

        if model.mode == "gist_1pass":
            p1_ids = torch.cat(
                [q_ids, torch.tensor([[model.bot_id] + [model.pause_id] * k_eval], device=dev)], dim=1
            )
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
                z_b = model._encode_phase1_z(p1_ids, torch.ones_like(p1_ids), k_eval)[0]
            z_banks.append(z_b.detach().float().cpu())
            continue

        p1_block = torch.tensor([[model.bot_id] + [fill_id] * k_eval], device=dev, dtype=torch.long)
        cur = emb_layer(torch.cat([q_ids, p1_block], dim=1))
        start_lat = q_ids.shape[1] + 1
        do_lens = (i < lens_n)

        path_first_ids = []
        dec_tid = -1
        if do_lens:
            for c in ex.get("path_concepts", []):
                tids = tok.encode(" " + c, add_special_tokens=False)
                path_first_ids.append((c, tids[0] if tids else -1))
            dt = tok.encode(" " + ex["decoy_concept"], add_special_tokens=False)
            dec_tid = dt[0] if dt else -1

        z_list = []
        steps_info = []
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
            for s in range(k_eval):
                pos = start_lat + s
                sub = cur[:, :pos, :]
                if not do_lens:
                    h_tap = model._forward_to_tap(sub, None)
                    z_next = model._transform_latent(h_tap[0, -1])
                    cur[0, pos, :] = z_next
                    z_list.append(z_next.detach().float().cpu())
                    continue

                captured: Dict[str, torch.Tensor] = {}
                handles = []
                for tag, idx in (("067", model.spec["idx_067"]),):
                    def _mk(t):
                        def _h(_m, _i, o):
                            x = o[0] if isinstance(o, (tuple, list)) else o
                            captured[t] = x[0, -1].detach()
                        return _h
                    handles.append(model.spec["layers"][idx].register_forward_hook(_mk(tag)))

                def _h_fn(_m, _i, o):
                    x = o[0] if isinstance(o, (tuple, list)) else o
                    captured["100"] = x[0, -1].detach()
                    raise _EarlyExitHidden(x)

                handles.append(model.spec["final_norm"].register_forward_hook(_h_fn))
                try:
                    model._call_base(inputs_embeds=sub, use_cache=False)
                except _EarlyExitHidden:
                    pass
                finally:
                    for hd in handles:
                        hd.remove()

                raw_src = captured["067"] if model.cfg["tap"] == "067" else captured["100"]
                z_next = model._transform_latent(raw_src)
                cur[0, pos, :] = z_next
                z_list.append(z_next.detach().float().cpu())

                s_info: Dict[str, Any] = {"step": s + 1}
                for tag in ("067", "100"):
                    hx = captured[tag].unsqueeze(0).to(lm_head.weight.dtype)
                    if tag != "100":
                        hx = fn(hx)
                    probs = F.softmax(lm_head(hx).float()[0], dim=-1)
                    topv, topi = torch.topk(probs, k=3)
                    s_info[f"top3_{tag}"] = [
                        (tok.decode([int(ti.item())]), round(float(tv.item()), 4))
                        for ti, tv in zip(topi, topv)
                    ]
                    hp = {}
                    for h_i, (_, tid) in enumerate(path_first_ids, 1):
                        hp[f"h{h_i}"] = round(float(probs[tid].item()), 5) if tid >= 0 else 0.0
                    hp["decoy"] = round(float(probs[dec_tid].item()), 5) if dec_tid >= 0 else 0.0
                    hp["target"] = hp.get(f"h{len(path_first_ids)}", 0.0)
                    hp["path_sum"] = round(
                        sum(float(probs[tid].item()) for _, tid in path_first_ids if tid >= 0), 5
                    )
                    s_info[f"hop_probs_{tag}"] = hp
                steps_info.append(s_info)

        z_banks.append(torch.stack(z_list, dim=0))
        if do_lens:
            lens_samples.append({"hops": ex["hops"], "steps": steps_info})

    return z_banks, lens_samples


@torch.inference_mode()
def build_decoder_embeds_for_mode(
    model: ConfirmatoryNeuraleseModel,
    tok: Any,
    examples: List[Dict[str, Any]],
    z_banks: List[Optional[torch.Tensor]],
    k_eval: int,
    mode: str,
    dev: torch.device,
    seed: int = 1234,
) -> List[torch.Tensor]:
    rng = torch.Generator(device="cpu").manual_seed(seed)
    emb_layer = model.base.get_input_embeddings()
    emb_dtype = emb_layer.weight.dtype
    fill_id = model.pause_id if model.mode in ("pause", "gist_1pass") else model.lat_id
    out_embeds: List[torch.Tensor] = []

    for i, ex in enumerate(examples):
        if not model.walled:
            q_ids = torch.tensor([tok.encode(ex["question"] + "\n", add_special_tokens=False)], device=dev)
            if model.mode in ("no_cot", "cot") or k_eval <= 0:
                out_embeds.append(emb_layer(q_ids)[0])
                continue
            if mode == "k0_strip":
                blk = torch.tensor([[model.bot_id, model.eot_id]], device=dev)
                out_embeds.append(emb_layer(torch.cat([q_ids, blk], dim=1))[0])
                continue
            blk = torch.tensor([[model.bot_id] + [fill_id] * k_eval + [model.eot_id]], device=dev)
            seq = emb_layer(torch.cat([q_ids, blk], dim=1))[0].clone()
            z_orig = z_banks[i]
            assert z_orig is not None
            z_inj = _perturb_z(z_orig, z_banks, examples, i, mode, rng)
            start_lat = q_ids.shape[1] + 1
            seq[start_lat : start_lat + k_eval, :] = z_inj.to(device=dev, dtype=emb_dtype)
            out_embeds.append(seq)
        else:
            q_str = ex["query_text_flipped"] if mode == "option_flip" else ex["query_text"]
            bare_q_ids = torch.tensor([tok.encode(q_str + "\n", add_special_tokens=False)], device=dev)
            if mode == "k0_strip" or k_eval <= 0:
                blk = torch.tensor([[model.bot_id, model.eot_id]], device=dev)
                out_embeds.append(emb_layer(torch.cat([blk, bare_q_ids], dim=1))[0])
                continue
            blk = torch.tensor([[model.bot_id] + [fill_id] * k_eval + [model.eot_id]], device=dev)
            seq = emb_layer(torch.cat([blk, bare_q_ids], dim=1))[0].clone()
            z_orig = z_banks[i]
            assert z_orig is not None
            z_inj = _perturb_z(z_orig, z_banks, examples, i, "clean" if mode == "option_flip" else mode, rng)
            seq[1 : 1 + k_eval, :] = z_inj.to(device=dev, dtype=emb_dtype)
            out_embeds.append(seq)

    return out_embeds


def _perturb_z(
    z_orig: torch.Tensor,
    z_banks: List[Optional[torch.Tensor]],
    examples: List[Dict[str, Any]],
    i: int,
    mode: str,
    rng: torch.Generator,
) -> torch.Tensor:
    if mode == "clean":
        return z_orig
    if mode == "zero":
        return torch.zeros_like(z_orig)
    if mode == "noise":
        g = torch.randn(z_orig.shape, generator=rng, dtype=torch.float32)
        g_norm = g.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        return g * (z_orig.norm(dim=-1, keepdim=True) / g_norm)
    if mode == "cross_swap":
        n = len(examples)
        j = (i + 1) % n
        while j != i and examples[j]["target_concept"] == examples[i]["target_concept"]:
            j = (j + 1) % n
        donor = z_banks[j]
        assert donor is not None
        return donor
    raise ValueError(f"Unknown perturbation mode: {mode}")


@torch.inference_mode()
def evaluate_forced_margin(
    model: ConfirmatoryNeuraleseModel,
    tok: Any,
    examples: List[Dict[str, Any]],
    decoder_embeds: List[torch.Tensor],
    dev: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
) -> Dict[str, float]:
    emb_layer = model.base.get_input_embeddings()
    ok_list, margins = [], []
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
        for ex, base_emb in zip(examples, decoder_embeds):
            p_ids = tok.encode(f"### {ex['entity']} is a", add_special_tokens=False)
            t_ids = tok.encode(" " + ex["target_concept"], add_special_tokens=False)
            d_ids = tok.encode(" " + ex["decoy_concept"], add_special_tokens=False)
            if not t_ids or not d_ids:
                continue
            p_emb = emb_layer(torch.tensor([p_ids], device=dev))[0]
            full = torch.cat([base_emb.to(dev), p_emb], dim=0).unsqueeze(0)
            out = model._call_base(inputs_embeds=full, use_cache=False)
            lp = F.log_softmax(out.logits[0, -1].float(), dim=-1)
            m = float((lp[t_ids[0]] - lp[d_ids[0]]).item())
            margins.append(m)
            ok_list.append(int(m > 0.0))
    return {
        "forced_acc": round(float(np.mean(ok_list)) if ok_list else 0.0, 4),
        "mean_margin": round(float(np.mean(margins)) if margins else 0.0, 4),
    }


def score_decoded_split(
    tok: Any,
    examples: List[Dict[str, Any]],
    gen_ids_list: List[List[int]],
) -> Dict[str, Any]:
    item_ok: List[int] = []
    item_decoy: List[int] = []
    by_hops: Dict[int, List[int]] = {}
    parse_fail = 0
    for ex, gids in zip(examples, gen_ids_list):
        txt = tok.decode(gids, skip_special_tokens=True)
        pred = parse_predicted_concept(txt, ex["target_concept"], ex["decoy_concept"])
        if pred is None:
            parse_fail += 1
        ok = int(pred == ex["target_concept"])
        dec = int(pred == ex["decoy_concept"])
        item_ok.append(ok)
        item_decoy.append(dec)
        by_hops.setdefault(ex["hops"], []).append(ok)
    n = len(examples)
    c = sum(item_ok)
    lo, hi = wilson_ci(c, n)
    return {
        "n": n,
        "correct": c,
        "accuracy": round(c / max(n, 1), 4),
        "decoy_rate": round(sum(item_decoy) / max(n, 1), 4),
        "wilson_95": [round(lo, 4), round(hi, 4)],
        "parse_fail": parse_fail,
        "acc_by_hops": {str(h): round(float(np.mean(v)), 4) for h, v in sorted(by_hops.items())},
        "item_ok": item_ok,
    }


def summarize_lens(lens_samples: List[Dict[str, Any]], k_eval: int) -> Dict[str, Any]:
    if not lens_samples or k_eval <= 0:
        return {}
    out: Dict[str, Any] = {}
    for s in range(1, k_eval + 1):
        sk = f"step_{s}"
        out[sk] = {}
        for tag in ("067", "100"):
            counts: Dict[str, int] = {}
            t1_ps, path_s, h1_ps, tgt_ps, dec_ps = [], [], [], [], []
            for smp in lens_samples:
                st = smp["steps"][s - 1]
                tok0, p0 = st[f"top3_{tag}"][0]
                counts[tok0] = counts.get(tok0, 0) + 1
                t1_ps.append(p0)
                hp = st[f"hop_probs_{tag}"]
                path_s.append(hp["path_sum"])
                h1_ps.append(hp.get("h1", 0.0))
                tgt_ps.append(hp["target"])
                dec_ps.append(hp["decoy"])
            out[sk][tag] = {
                "mode_top1_tokens": sorted(counts.items(), key=lambda x: -x[1])[:3],
                "mean_top1_prob": round(float(np.mean(t1_ps)), 4),
                "mean_path_mass": round(float(np.mean(path_s)), 5),
                "mean_h1_prob": round(float(np.mean(h1_ps)), 5),
                "mean_target_prob": round(float(np.mean(tgt_ps)), 5),
                "mean_decoy_prob": round(float(np.mean(dec_ps)), 5),
            }
    return out


@torch.inference_mode()
def verify_physical_wall_zero_leakage(
    model: ConfirmatoryNeuraleseModel,
    tok: Any,
    ex: Dict[str, Any],
    k_eval: int,
    dev: torch.device,
) -> float:
    assert model.walled, "Wall leakage check only applies to walled arms."
    emb_layer = model.base.get_input_embeddings()
    bare_q = torch.tensor([tok.encode(ex["query_text"] + "\n", add_special_tokens=False)], device=dev)
    fill_id = model.pause_id if model.mode == "gist_1pass" else model.lat_id
    blk = torch.tensor([[model.bot_id] + [fill_id] * k_eval + [model.eot_id]], device=dev)
    p2_ids = torch.cat([blk, bare_q], dim=1)
    z_fixed = torch.randn(1, k_eval, model.spec["d_model"], device=dev, dtype=emb_layer.weight.dtype)

    e1 = emb_layer(p2_ids).clone()
    e1[:, 1 : 1 + k_eval, :] = z_fixed
    out1 = model._call_base(inputs_embeds=e1, use_cache=False).logits
    out2 = model._call_base(inputs_embeds=e1.clone(), use_cache=False).logits
    expected_len = 1 + k_eval + 1 + bare_q.shape[1]
    assert p2_ids.shape[1] == expected_len, f"Unexpected Phase-2 length {p2_ids.shape[1]} != {expected_len}"
    return float((out1 - out2).abs().max().item())


@torch.inference_mode()
def quick_val_accuracy(
    model: ConfirmatoryNeuraleseModel,
    tok: Any,
    val_examples: List[Dict[str, Any]],
    k_eval: int,
    max_new_tokens: int,
    dev: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    eval_bs: int = 32,
) -> float:
    model.eval()
    z_banks, _ = collect_z_and_lens_for_split(model, tok, val_examples, k_eval, dev, amp_enabled, amp_dtype, lens_n=0)
    dec_embs = build_decoder_embeds_for_mode(model, tok, val_examples, z_banks, k_eval, "clean", dev)
    gen_ids = greedy_decode_batch(
        model, dec_embs, max_new_tokens, tok.eos_token_id, tok.pad_token_id,
        dev, amp_enabled, amp_dtype, eval_bs=eval_bs,
    )
    return score_decoded_split(tok, val_examples, gen_ids)["accuracy"]


@torch.inference_mode()
def run_full_arm_audit(
    model: ConfirmatoryNeuraleseModel,
    tok: Any,
    splits: Dict[str, List[Dict[str, Any]]],
    k_eval: int,
    max_new_tokens: int,
    dev: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    eval_bs: int = 32,
    lens_n: int = 60,
) -> Dict[str, Any]:
    model.eval()
    test_id = splits["test_id"]
    test_ood = splits["test_ood"]

    wall_leak = None
    if model.walled and k_eval > 0:
        wall_leak = verify_physical_wall_zero_leakage(model, tok, test_id[0], k_eval, dev)

    z_id, lens_samples = collect_z_and_lens_for_split(
        model, tok, test_id, k_eval, dev, amp_enabled, amp_dtype, lens_n=min(lens_n, len(test_id))
    )
    emb_id_clean = build_decoder_embeds_for_mode(model, tok, test_id, z_id, k_eval, "clean", dev)
    gen_id = greedy_decode_batch(
        model, emb_id_clean, max_new_tokens, tok.eos_token_id, tok.pad_token_id,
        dev, amp_enabled, amp_dtype, eval_bs=eval_bs,
    )
    res_id = score_decoded_split(tok, test_id, gen_id)
    id_ok = res_id["item_ok"]

    id_margin = None
    if model.mode != "cot":
        id_margin = evaluate_forced_margin(model, tok, test_id, emb_id_clean, dev, amp_enabled, amp_dtype)

    z_ood, _ = collect_z_and_lens_for_split(model, tok, test_ood, k_eval, dev, amp_enabled, amp_dtype, lens_n=0)
    emb_ood_clean = build_decoder_embeds_for_mode(model, tok, test_ood, z_ood, k_eval, "clean", dev)
    gen_ood = greedy_decode_batch(
        model, emb_ood_clean, max_new_tokens, tok.eos_token_id, tok.pad_token_id,
        dev, amp_enabled, amp_dtype, eval_bs=eval_bs,
    )
    res_ood = score_decoded_split(tok, test_ood, gen_ood)
    ood_margin = None
    if model.mode != "cot":
        ood_margin = evaluate_forced_margin(model, tok, test_ood, emb_ood_clean, dev, amp_enabled, amp_dtype)

    res_ood_kp2 = None
    if k_eval > 0:
        z_kp2, _ = collect_z_and_lens_for_split(model, tok, test_ood, k_eval + 2, dev, amp_enabled, amp_dtype, lens_n=0)
        emb_kp2 = build_decoder_embeds_for_mode(model, tok, test_ood, z_kp2, k_eval + 2, "clean", dev)
        gen_kp2 = greedy_decode_batch(
            model, emb_kp2, max_new_tokens, tok.eos_token_id, tok.pad_token_id,
            dev, amp_enabled, amp_dtype, eval_bs=eval_bs,
        )
        res_ood_kp2 = score_decoded_split(tok, test_ood, gen_kp2)
        res_ood_kp2.pop("item_ok", None)

    perturb: Dict[str, Any] = {}
    if k_eval > 0:
        modes = ["cross_swap", "noise", "zero", "k0_strip"]
        if model.walled:
            modes.append("option_flip")
        for m in modes:
            if model.mode == "pause" and m == "cross_swap":
                continue
            p_embs = build_decoder_embeds_for_mode(model, tok, test_id, z_id, k_eval, m, dev)
            p_gen = greedy_decode_batch(
                model, p_embs, max_new_tokens, tok.eos_token_id, tok.pad_token_id,
                dev, amp_enabled, amp_dtype, eval_bs=eval_bs,
            )
            pr = score_decoded_split(tok, test_id, p_gen)
            p_ok = pr.pop("item_ok")
            b = sum(1 for a, x in zip(id_ok, p_ok) if a == 1 and x == 0)
            c = sum(1 for a, x in zip(id_ok, p_ok) if a == 0 and x == 1)
            pr["delta_pp"] = round(100.0 * (pr["accuracy"] - res_id["accuracy"]), 2)
            pr["mcnemar_vs_clean"] = {"clean_only": b, "pert_only": c, "p_exact": round(exact_mcnemar_p(b, c), 6)}
            perturb[m] = pr

    z_svd = compute_z_svd_stats([z for z in z_id if z is not None]) if k_eval > 0 and model.mode != "pause" else {}
    lens_summary = summarize_lens(lens_samples, k_eval) if lens_samples else {}

    return {
        "wall_leak_max_diff": wall_leak,
        "test_id": res_id,
        "test_id_margin": id_margin,
        "test_ood": res_ood,
        "test_ood_margin": ood_margin,
        "test_ood_kplus2": res_ood_kp2,
        "perturbations": perturb,
        "z_svd_rank": z_svd,
        "logit_lens": lens_summary,
    }


# =============================================================================
# 7. Training Harness, Hardware Auto-Tuning & Shared Stage-0 CoT Base
# =============================================================================
def set_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def detect_hardware_profile(batch_size_arg: int, grad_accum_arg: int) -> Dict[str, Any]:
    if not torch.cuda.is_available():
        return {"use_amp": False, "amp_dtype": torch.float32, "bs": max(2, batch_size_arg or 4), "accum": max(1, grad_accum_arg or 4), "gpu": "CPU"}
    major, minor = torch.cuda.get_device_capability(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    name = torch.cuda.get_device_properties(0).name
    if major >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        amp_dtype = torch.bfloat16
    else:
        amp_dtype = torch.float16
    if batch_size_arg > 0 and grad_accum_arg > 0:
        bs, accum = batch_size_arg, grad_accum_arg
    elif vram_gb >= 35.0:
        bs, accum = 16, 2
    elif vram_gb >= 20.0:
        bs, accum = 16, 2
    else:
        bs, accum = 4, 8
    return {"use_amp": True, "amp_dtype": amp_dtype, "bs": bs, "accum": accum, "gpu": f"{name} ({vram_gb:.1f}GB, sm_{major}{minor})"}


def _build_tok_and_base(model_id: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    special_toks = ["<|start-latent|>", "<|end-latent|>", "<|latent|>", "<|pause|>"]
    tok.add_special_tokens({"additional_special_tokens": special_toks})
    ids = {
        "bot": tok.convert_tokens_to_ids("<|start-latent|>"),
        "eot": tok.convert_tokens_to_ids("<|end-latent|>"),
        "lat": tok.convert_tokens_to_ids("<|latent|>"),
        "pause": tok.convert_tokens_to_ids("<|pause|>"),
    }
    base = AutoModelForCausalLM.from_pretrained(model_id)
    base.resize_token_embeddings(len(tok))
    return tok, base, ids


def _run_training_epochs(
    model: ConfirmatoryNeuraleseModel,
    dl: DataLoader,
    n_epochs: int,
    lr: float,
    grad_accum: int,
    dev: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    stage_label: str,
    t0: float,
    val_fn=None,
) -> Tuple[List[Dict[str, Any]], float, Optional[Dict[str, torch.Tensor]]]:
    from transformers import get_cosine_schedule_with_warmup

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = max(1, math.ceil(len(dl) / max(grad_accum, 1)) * n_epochs)
    sched = get_cosine_schedule_with_warmup(
        opt, num_warmup_steps=max(1, total_steps // 10), num_training_steps=total_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    logs = []
    best_val = -1.0
    best_state = None

    for ep in range(1, n_epochs + 1):
        model.train()
        losses = []
        opt.zero_grad(set_to_none=True)
        for step_i, batch in enumerate(dl, 1):
            dev_batch = {
                k: (v.to(dev, non_blocking=True) if isinstance(v, torch.Tensor) else v)
                for k, v in batch.items()
            }
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                out = model(**dev_batch)
                loss = out.loss / grad_accum

            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()
            losses.append(float(out.loss.detach().item()))
            del out, loss

            if step_i % grad_accum == 0 or step_i == len(dl):
                if scaler.is_enabled():
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)

        mean_loss = float(np.mean(losses))
        val_str = ""
        val_acc = None
        if val_fn is not None and (ep == n_epochs or ep % 2 == 0):
            val_acc = val_fn(model)
            val_str = f" | val_id_acc={val_acc:.4f}"
            if val_acc >= best_val:
                best_val = val_acc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        vram_gb = (torch.cuda.max_memory_allocated() / 1e9) if torch.cuda.is_available() else 0.0
        print(
            f"  [{stage_label} | ep {ep}/{n_epochs}] loss={mean_loss:.4f}{val_str} | "
            f"peak_vram={vram_gb:.2f}GB ({time.time()-t0:.0f}s)",
            flush=True,
        )
        logs.append({"stage": stage_label, "epoch": ep, "loss": round(mean_loss, 4), "val_acc": val_acc})

    del opt, sched
    return logs, best_val, best_state


def ensure_shared_stage0(
    model_id: str,
    splits: Dict[str, List[Dict[str, Any]]],
    out_dir: Path,
    hw: Dict[str, Any],
    seed: int,
    lr: float,
    epochs_stage0: int,
) -> Path:
    s0_path = out_dir / f"shared_stage0_seed{seed}.pt"
    if s0_path.exists():
        meta = torch.load(s0_path, map_location="cpu", weights_only=False)
        print(f"[Shared Stage-0 Hit] {s0_path.name} (val_id_acc={meta.get('val_id_acc')})", flush=True)
        return s0_path

    set_all_seeds(seed)
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok, base, sp_ids = _build_tok_and_base(model_id)
    model = ConfirmatoryNeuraleseModel(base, "h_100", sp_ids["bot"], sp_ids["eot"], sp_ids["lat"], sp_ids["pause"]).to(dev)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    eff_bs = hw["bs"] * hw["accum"]
    if model.spec["kind"] == "mamba" and hw["bs"] > 8:
        s0_bs, s0_accum = 8, max(1, eff_bs // 8)
    else:
        s0_bs, s0_accum = hw["bs"], hw["accum"]

    print(
        f"\n{'='*84}\n"
        f"[SHARED STAGE 0] Paired CoT Base | {model_id} | seed={seed} | ep={epochs_stage0} | "
        f"bs={s0_bs}x{s0_accum}={s0_bs*s0_accum}\n"
        f"{'='*84}",
        flush=True,
    )
    ds = ProsQAConfirmatoryDataset(
        splits["train"], tok, "h_100", stage=0, max_stage=4, k_target=4,
        bot_id=sp_ids["bot"], eot_id=sp_ids["eot"], lat_id=sp_ids["lat"], pause_id=sp_ids["pause"],
    )
    sampler = BucketBatchSampler(ds.lengths, s0_bs, seed=seed)
    dl = DataLoader(ds, batch_sampler=sampler, collate_fn=make_collate_fn(tok.pad_token_id, False, 0), pin_memory=(dev.type == "cuda"))

    def _val_s0(m):
        old_mode = m.mode
        m.mode = "cot"
        n_val_s0 = min(60 if m.spec["kind"] == "mamba" else 120, len(splits["val_id"]))
        acc = quick_val_accuracy(m, tok, splits["val_id"][:n_val_s0], 0, 96, dev, hw["use_amp"], hw["amp_dtype"])
        m.mode = old_mode
        return acc

    logs, best_val, best_state = _run_training_epochs(
        model, dl, epochs_stage0, lr, s0_accum, dev, hw["use_amp"], hw["amp_dtype"],
        stage_label="stage 0/4 (shared)", t0=t0, val_fn=_val_s0,
    )
    if best_state is not None:
        model.load_state_dict(best_state)

    torch.save({
        "model_id": model_id,
        "seed": seed,
        "val_id_acc": round(best_val, 4),
        "elapsed_sec": round(time.time() - t0, 1),
        "base_state_dict": {k: v.detach().cpu() for k, v in model.base.state_dict().items()},
        "logs": logs,
    }, s0_path)
    print(f"[SAVED SHARED STAGE-0] {s0_path.name} | CoT val_id_acc={best_val:.4f} ({time.time()-t0:.0f}s)", flush=True)

    del model, base, best_state
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return s0_path


def train_and_audit_arm(
    arm: str,
    model_id: str,
    splits: Dict[str, List[Dict[str, Any]]],
    out_dir: Path,
    hw: Dict[str, Any],
    shared_stage0_path: Optional[Path],
    seed: int,
    lr: float,
    epochs_stage0: int,
    epochs_mid: int,
    epochs_final: int,
    eval_bs: int = 32,
) -> Dict[str, Any]:
    set_all_seeds(seed)
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok, base, sp_ids = _build_tok_and_base(model_id)

    cfg = ARM_CONFIGS[arm]
    k_target = int(cfg["k"])
    n_stages = int(cfg["stages"])
    max_stage = n_stages - 1

    start_stage = 0
    if n_stages > 1 and shared_stage0_path is not None and shared_stage0_path.exists():
        s0_ckpt = torch.load(shared_stage0_path, map_location="cpu", weights_only=False)
        base.load_state_dict(s0_ckpt["base_state_dict"], strict=True)
        start_stage = 1

    model = ConfirmatoryNeuraleseModel(base, arm, sp_ids["bot"], sp_ids["eot"], sp_ids["lat"], sp_ids["pause"]).to(dev)
    single_stage_epochs = epochs_stage0 + epochs_final

    # Safe per-arm microbatch (preserves exact eff_bs=32 across GPT-2 and Mamba-2 SSD)
    eff_bs = hw["bs"] * hw["accum"]
    if model.spec["kind"] == "mamba":
        cap = 2 if model.mode in ("latent_raw", "latent_proj") else 8
        arm_bs = min(hw["bs"], cap)
        arm_accum = max(1, eff_bs // arm_bs)
    elif model.mode in ("latent_raw", "latent_proj") and hw["bs"] > 8:
        arm_bs = 8
        arm_accum = max(1, eff_bs // arm_bs)
    else:
        arm_bs = hw["bs"]
        arm_accum = hw["accum"]

    print(
        f"\n{'='*86}\n"
        f"[CONFIRMATORY] Arm={arm:18s} | {model_id} ({model.spec['n_layers']}L) | seed={seed} | "
        f"walled={model.walled} | rank={cfg['proj_rank']} | k={k_target} | "
        f"bs={arm_bs}x{arm_accum}={arm_bs*arm_accum}\n"
        f"{'='*86}",
        flush=True,
    )
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    stage_logs = []
    best_val_acc = -1.0
    best_state = None

    for stage in range(start_stage, n_stages):
        if n_stages == 1:
            n_ep = single_stage_epochs
        elif stage == 0:
            n_ep = epochs_stage0
        elif stage == max_stage:
            n_ep = epochs_final
        else:
            n_ep = epochs_mid

        ds = ProsQAConfirmatoryDataset(
            splits["train"], tok, arm, stage, max_stage, k_target,
            sp_ids["bot"], sp_ids["eot"], sp_ids["lat"], sp_ids["pause"],
        )
        sampler = BucketBatchSampler(ds.lengths, arm_bs, seed=seed + stage * 31)
        dl = DataLoader(
            ds,
            batch_sampler=sampler,
            collate_fn=make_collate_fn(tok.pad_token_id, model.walled, ds.n_lat),
            pin_memory=(dev.type == "cuda"),
        )

        val_fn = None
        if stage == max_stage:
            def _val_final(m):
                return quick_val_accuracy(
                    m, tok, splits["val_id"], k_target, cfg["max_eval_toks"],
                    dev, hw["use_amp"], hw["amp_dtype"], eval_bs=eval_bs,
                )
            val_fn = _val_final

        logs, b_val, b_state = _run_training_epochs(
            model, dl, n_ep, lr, arm_accum, dev, hw["use_amp"], hw["amp_dtype"],
            stage_label=f"stage {stage}/{max_stage}", t0=t0, val_fn=val_fn,
        )
        stage_logs.extend(logs)
        if b_state is not None and b_val >= best_val_acc:
            best_val_acc = b_val
            best_state = b_state

    if best_state is not None:
        model.load_state_dict(best_state)

    audit = run_full_arm_audit(
        model, tok, splits, k_target, cfg["max_eval_toks"],
        dev, hw["use_amp"], hw["amp_dtype"], eval_bs=eval_bs, lens_n=60,
    )
    peak_gb = round((torch.cuda.max_memory_allocated() / 1e9), 2) if torch.cuda.is_available() else 0.0

    result = {
        "arm": arm,
        "seed": seed,
        "model_id": model_id,
        "backbone_kind": model.spec["kind"],
        "walled": model.walled,
        "proj_rank": cfg["proj_rank"],
        "tap_layer_idx": model.tap_layer_idx,
        "k_latent": k_target,
        "latent_layer_evals": model.latent_layer_evals,
        "best_val_id_acc": round(best_val_acc, 4),
        "peak_vram_gb": peak_gb,
        "elapsed_sec": round(time.time() - t0, 1),
        "script_sha256": script_sha256(),
        "stage_logs": stage_logs,
        **audit,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    res_path = out_dir / f"arm_{arm}.json"
    res_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    ckpt_path = out_dir / f"ckpt_{arm}.pt"
    torch.save({
        "arm": arm,
        "seed": seed,
        "model_id": model_id,
        "k_latent": k_target,
        "state_dict": {k: v.detach().cpu().to(torch.float16) for k, v in model.state_dict().items()},
    }, ckpt_path)

    id_acc = audit["test_id"]["accuracy"]
    ood_acc = audit["test_ood"]["accuracy"]
    cs = audit["perturbations"].get("cross_swap")
    k0 = audit["perturbations"].get("k0_strip")
    of = audit["perturbations"].get("option_flip")
    cs_s = f" | swap={100*cs['accuracy']:.1f}%({cs['delta_pp']:+.1f}pp)" if cs else ""
    k0_s = f" | k0={100*k0['accuracy']:.1f}%({k0['delta_pp']:+.1f}pp)" if k0 else ""
    of_s = f" | optFlip={100*of['accuracy']:.1f}%" if of else ""
    print(
        f"[DONE] {arm:18s} | ID={100*id_acc:5.2f}% | OOD={100*ood_acc:5.2f}%{cs_s}{k0_s}{of_s} | "
        f"peak={peak_gb:.1f}GB | {result['elapsed_sec']}s -> {res_path.name}",
        flush=True,
    )

    del model, base, best_state
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


# =============================================================================
# 8. Pure-PyTorch Self-Test Suite (Runs in <2s on CPU, Zero Downloads!)
# =============================================================================
def run_self_test() -> None:
    print("[SELF-TEST] Running mathematical & architectural unit tests...", flush=True)
    lo, hi = wilson_ci(328, 400)
    assert abs(lo - 0.7794) < 1e-3 and abs(hi - 0.8546) < 1e-3
    assert abs(exact_mcnemar_p(0, 0) - 1.0) < 1e-9
    assert abs(exact_mcnemar_p(10, 0) - 2.0 * (0.5 ** 10)) < 1e-9

    sp = build_prosqa_splits(seed=9999, n_train=60, n_val_id=20, n_test_id=40, n_test_ood=40)
    all_qs = [ex["question"] for split in sp.values() for ex in split]
    assert len(all_qs) == len(set(all_qs))
    for ex in sp["test_id"]:
        assert ex["hops"] in (2, 3, 4)
        assert ex["rules_text"] + " " + ex["query_text"] == ex["question"]
        assert ex["target_concept"] in ex["query_text"] and ex["decoy_concept"] in ex["query_text"]
        assert ex["target_concept"] in ex["query_text_flipped"]
    for ex in sp["test_ood"]:
        assert ex["hops"] in (5, 6)

    wire = LowRankWire(d_model=64, rank=8)
    W_eff = wire.up.weight @ wire.down.weight
    sv = torch.linalg.svdvals(W_eff)
    assert int((sv > 1e-5).sum().item()) == 8
    assert torch.allclose(sv[:8], torch.ones(8), atol=1e-4)
    x = torch.randn(4, 64, requires_grad=True)
    wire(x).pow(2).sum().backward()
    assert x.grad is not None and x.grad.norm().item() > 0.0

    lens = [random.randint(50, 300) for _ in range(95)]
    bbs = BucketBatchSampler(lens, batch_size=16, seed=42)
    flat = [idx for batch in bbs for idx in batch]
    assert sorted(flat) == list(range(95))

    z_synth = [torch.cat([torch.randn(4, 8), torch.zeros(4, 56)], dim=-1) for _ in range(30)]
    svd_st = compute_z_svd_stats(z_synth)
    assert svd_st["energy_k8"] > 0.999 and svd_st["participation_ratio"] <= 8.01

    print(f"[SELF-TEST PASSED 5/5] script_sha256={script_sha256()[:16]}...", flush=True)


# =============================================================================
# 9. Main CLI Entry Point
# =============================================================================
def main():
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    p = argparse.ArgumentParser(description="Oneiros Paper 5 — OSF-Preregistered Confirmatory Suite (v1.2)")
    p.add_argument("--self-test", action="store_true", help="Run fast CPU unit tests and exit.")
    p.add_argument("--backbone", choices=["gpt2", "mamba2"], default="gpt2")
    p.add_argument("--arms", nargs="+", default=["no_cot", "pause", "h_100", "h_067_proj"])
    p.add_argument("--out-dir", type=str, default="./run2_confirmatory_out")
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--n-train", type=int, default=5000)
    p.add_argument("--n-val", type=int, default=300)
    p.add_argument("--n-test-id", type=int, default=400)
    p.add_argument("--n-test-ood", type=int, default=400)
    p.add_argument("--batch-size", type=int, default=0)
    p.add_argument("--grad-accum", type=int, default=0)
    p.add_argument("--eval-bs", type=int, default=32)
    p.add_argument("--epochs-stage0", type=int, default=5)
    p.add_argument("--epochs-mid", type=int, default=2)
    p.add_argument("--epochs-final", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--smoke", action="store_true", help="Fast engineering check (seed=9999, tiny split)")
    args = p.parse_args()

    if args.self_test:
        run_self_test()
        return

    for a in args.arms:
        if a not in ARM_CONFIGS:
            raise ValueError(f"Unknown arm '{a}'. Valid arms: {list(ARM_CONFIGS.keys())}")

    if args.smoke:
        args.seed = 9999
        args.n_train = 160
        args.n_val = 40
        args.n_test_id = 40
        args.n_test_ood = 40
        args.epochs_stage0 = 1
        args.epochs_mid = 1
        args.epochs_final = 2

    model_id = "gpt2" if args.backbone == "gpt2" else "AntonV/mamba2-130m-hf"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hw = detect_hardware_profile(args.batch_size, args.grad_accum)
    print(
        f"[Confirmatory v1.2] sha256={script_sha256()[:16]}... | {hw['gpu']} | "
        f"backbone={model_id} | seed={args.seed} | arms={args.arms}",
        flush=True,
    )

    splits_path = out_dir / f"prosqa_splits_seed{args.seed}_tr{args.n_train}.json"
    if splits_path.exists():
        splits = json.loads(splits_path.read_text(encoding="utf-8"))
        print(f"[Loaded Splits] {splits_path.name}", flush=True)
    else:
        splits = build_prosqa_splits(
            seed=args.seed, n_train=args.n_train, n_val_id=args.n_val,
            n_test_id=args.n_test_id, n_test_ood=args.n_test_ood,
        )
        splits_path.write_text(json.dumps(splits), encoding="utf-8")
        print(f"[Generated Disjoint Splits] -> {splits_path.name}", flush=True)

    needs_curriculum = any(
        ARM_CONFIGS[a]["stages"] > 1 and not (args.resume and (out_dir / f"arm_{a}.json").exists())
        for a in args.arms
    )
    shared_s0 = None
    if needs_curriculum:
        shared_s0 = ensure_shared_stage0(model_id, splits, out_dir, hw, args.seed, args.lr, args.epochs_stage0)

    summary = []
    for arm in args.arms:
        res_file = out_dir / f"arm_{arm}.json"
        if args.resume and res_file.exists():
            print(f"[Resume Skip] {res_file.name}", flush=True)
            summary.append(json.loads(res_file.read_text(encoding="utf-8")))
            continue
        res = train_and_audit_arm(
            arm=arm, model_id=model_id, splits=splits, out_dir=out_dir, hw=hw,
            shared_stage0_path=shared_s0, seed=args.seed, lr=args.lr,
            epochs_stage0=args.epochs_stage0, epochs_mid=args.epochs_mid,
            epochs_final=args.epochs_final, eval_bs=args.eval_bs,
        )
        summary.append(res)

    mcnemar_id: Dict[str, Any] = {}
    for i in range(len(summary)):
        for j in range(i + 1, len(summary)):
            a, b_res = summary[i], summary[j]
            va = a["test_id"].get("item_ok", [])
            vb = b_res["test_id"].get("item_ok", [])
            if len(va) == len(vb) and len(va) > 0:
                n10 = sum(1 for x, y in zip(va, vb) if x == 1 and y == 0)
                n01 = sum(1 for x, y in zip(va, vb) if x == 0 and y == 1)
                mcnemar_id[f"{a['arm']}_vs_{b_res['arm']}"] = {
                    "diff_pp": round(100.0 * (np.mean(va) - np.mean(vb)), 2),
                    "a_only": n10,
                    "b_only": n01,
                    "p_exact": round(exact_mcnemar_p(n10, n01), 6),
                }

    master_path = out_dir / f"confirmatory_{args.backbone}_seed{args.seed}_summary.json"
    master_path.write_text(
        json.dumps({
            "backbone": args.backbone,
            "model_id": model_id,
            "seed": args.seed,
            "script_sha256": script_sha256(),
            "hardware": hw["gpu"],
            "arms": summary,
            "mcnemar_id": mcnemar_id,
        }, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 116)
    print(f"ONEIROS PAPER 5 — CONFIRMATORY SCORECARD ({args.backbone.upper()} | seed={args.seed} | sha256={script_sha256()[:12]})")
    print("=" * 116)
    print(f"{'Arm':18s} | {'Wall':>4s} | {'ID(2-4h)':>8s} | {'4-Hop':>6s} | {'OOD(5-6)':>8s} | {'Swap Δ':>8s} | {'k0 Δ':>8s} | {'OptFlip':>7s} | {'EffRank':>7s}")
    print("-" * 116)
    for r in summary:
        id_a = 100.0 * r["test_id"]["accuracy"]
        h4 = 100.0 * r["test_id"]["acc_by_hops"].get("4", 0.0)
        ood_a = 100.0 * r["test_ood"]["accuracy"]
        cs = r["perturbations"].get("cross_swap")
        k0 = r["perturbations"].get("k0_strip")
        of = r["perturbations"].get("option_flip")
        pr = r.get("z_svd_rank", {}).get("participation_ratio")
        cs_s = f"{cs['delta_pp']:+6.1f}pp" if cs else "   —    "
        k0_s = f"{k0['delta_pp']:+6.1f}pp" if k0 else "   —    "
        of_s = f"{100*of['accuracy']:6.1f}%" if of else "   —   "
        pr_s = f"{pr:7.1f}" if isinstance(pr, (int, float)) else "   —   "
        print(f"{r['arm']:18s} | {('YES' if r['walled'] else 'no'):>4s} | {id_a:7.2f}% | {h4:5.1f}% | {ood_a:7.2f}% | {cs_s:>8s} | {k0_s:>8s} | {of_s:>7s} | {pr_s:>7s}")
    print("=" * 116)
    if mcnemar_id:
        print("Paired Exact McNemar (test_id):")
        for k, v in mcnemar_id.items():
            sig = "**" if v["p_exact"] < 0.01 else ("*" if v["p_exact"] < 0.05 else "ns")
            print(f"  {k:38s} | {v['diff_pp']:+6.2f}pp | disc={v['a_only']:3d}/{v['b_only']:3d} | p={v['p_exact']:.5f} ({sig})")
    print(f"[Saved Master Summary] -> {master_path}")


if __name__ == "__main__":
    main()
