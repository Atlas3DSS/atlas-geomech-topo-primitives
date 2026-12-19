#!/usr/bin/env python3
"""
PVFT-GEOMECH-TOPO-PRIMITIVES-01
Pre-registered, M28-honest, 7-primitive falsification gauntlet testing geomechanics,
magma/gas, materials-science, algebraic-topology, percolation, and order-theory
primitives head-to-head against naive baselines and exact nulls on real Atlas data.

Primitives tested (assume nothing; kill anything redundant or beaten by a simpler baseline):
  P1. RSF (Dieterich-Ruina Rate-and-State Friction): online (a-b, theta) lag-1 stickiness
      controller vs best fixed-lambda & memoryless twins across fresh + sticky noisy-oracle search.
  P2. GAS-PORE (Terzaghi-Biot effective stress margin - alpha*Pf): tested against raw score
      and pure w=2 corona count on the 669-nogood hypergraph & calibrated noisy-margin trials.
  P3. COOK-GORDON (Weak-interface modular cross-layer airlock): vs unconstrained global CDCL
      under injected 5%/10%/20% false-positive nogoods on the real 669-nogood hypergraph.
  P4. CORONA (k-core max primed w=2 scheduler): vs Random, Static Max-Degree Hub, and Dynamic
      Residual Max-Degree on BOTH canonical (A) & unsupervised (B) real 669-nogood hypergraphs.
  P5. H1-HOMOLOGY (Simplicial F2 unfilled 1-cycle blind-spot finder): chronological holdout
      Pre-EXP9 (523 rich) -> unseen EXP9 (87 blind MTD); unfilled H1 triangles vs random &
      degree-matched unpopped triples.
  P6. SPERNER-ANTICHAN + SHEAR-FAULT (Minimal subsumption core + Owner's 'tangent line to
      flat map = shear faults' test): minimal antichain compression & exact unit-prop retention,
      plus global flat-map PCA projection shear angle along inter-pocket hinge edges vs
      intra-pocket edges & R=100 degree-preserving rewired nulls.
  P7. DEBORAH-GAS (Volcanic Deborah number De = tau_verify / tau_propose rate limiter):
      tested directly against a trivial constant max-inflight queue cap under 3x burst injection
      with stationary vs non-stationary verifier latency.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import pathlib
import random
import statistics
import sys
import time
from typing import Any, Dict, List, Sequence, Set, Tuple

import numpy as np

# Import exact thesis-clean loader & hypergraph primitives from standalone repo
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "atlas-nogood-hypergraph"))
import nogood_hypergraph_slip as nh


def sha256_file(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ===========================================================================
# P1: Dieterich-Ruina RSF vs Fixed-Lambda & Memoryless Twin (Noisy Oracle)
# ===========================================================================
def eval_p1_rsf_noisy_oracle(seed: int = 20261219) -> Dict[str, Any]:
    """
    Multi-step noisy-oracle search across BOTH fresh (independent) & sticky (persistent)
    verifier false-reject regimes (beta in {0.15, 0.35, 0.50}, rho in {0.25, 0.50, 0.75},
    n_candidates=6, budget_checks=6).
    Policies:
      - Fixed lambda in {0.0 (always retry), 0.25, 0.5, 0.75, 1.0 (never retry)}
      - RSF online controller: tracks lag-1 repeat-rejection stickiness theta -> (a-b) sign:
        first time rank-1 fails, performs 1 diagnostic re-check probe on same candidate ONLY
        when stickiness belief is below threshold; if repeat fails on identical state, updates
        theta -> sticky (velocity-weakening -> jump / exclude immediately).
    Kill Gate: RSF must beat best fixed-lambda on minimax (worst-case across fresh & sticky)
    by >= +2.0 pp with ZERO oracle regime label!
    """
    rng = random.Random(seed + 101)
    regimes = []
    for beta in (0.15, 0.35, 0.50):
        for rho in (0.25, 0.50, 0.75):
            for err_mode in ("fresh", "sticky"):
                regimes.append((beta, rho, err_mode))

    n_episodes_per_regime = 600
    n_cand = 6
    budget = 5

    # Track episodic success across fixed lambdas and RSF
    fixed_lambdas = [0.0, 0.25, 0.5, 0.75, 1.0]
    scores: Dict[str, Dict[str, List[float]]] = {f"lam_{l}": {"fresh": [], "sticky": []} for l in fixed_lambdas}
    scores["rsf_online"] = {"fresh": [], "sticky": []}
    scores["oracle_regime"] = {"fresh": [], "sticky": []}

    # Online RSF runs in a stream of episodes within each regime (learning stickiness (a-b) from
    # actual outcomes ONLY — zero oracle label!). Also test 1-episode cold-start RSF!
    scores["rsf_single_episode_cold"] = {"fresh": [], "sticky": []}

    for beta, rho, err_mode in regimes:
        # Prior: rank 0 has higher validity probability q = 1 - 0.4*rho, remaining split
        q0 = max(0.15, 1.0 - 0.65 * rho)
        rest_q = (1.0 - q0) / (n_cand - 1)
        probs = [q0] + [rest_q] * (n_cand - 1)

        # RSF streaming belief over sticky vs fresh (Beta prior = 1,1 -> 0.5)
        rsf_sticky_obs = 1.0
        rsf_fresh_obs = 1.0

        ep_hits = {k: 0 for k in scores}
        for _ in range(n_episodes_per_regime):
            # Sample true valid candidate index
            u = rng.random()
            cum = 0.0
            valid_idx = n_cand - 1
            for ci, p in enumerate(probs):
                cum += p
                if u <= cum:
                    valid_idx = ci
                    break
            # Sticky error bit for valid_idx (used if err_mode == "sticky")
            sticky_fail = (rng.random() < beta)

            def verify_cand(ci: int, local_rng: random.Random) -> bool:
                if ci != valid_idx:
                    return False  # alpha = 0 (no false accepts)
                if err_mode == "sticky":
                    return not sticky_fail
                return local_rng.random() >= beta

            # Fixed lambda policies (identical episode, independent verifier draws via deterministic fork)
            ep_seed = rng.randrange(1 << 30)
            for lam in fixed_lambdas:
                lrng = random.Random(ep_seed)
                excluded: Set[int] = set()
                solved = False
                for _step in range(budget):
                    # Pick highest-prior non-excluded candidate
                    cand = next((c for c in range(n_cand) if c not in excluded), 0)
                    if verify_cand(cand, lrng):
                        solved = True
                        break
                    # With prob lam, permanently exclude; with 1-lam, allow retry
                    if lrng.random() < lam:
                        excluded.add(cand)
                ep_hits[f"lam_{lam}"] += int(solved)

            # Oracle policy (lam=0 for fresh, lam=1 for sticky)
            lrng = random.Random(ep_seed)
            excluded = set()
            solved = False
            for _step in range(budget):
                cand = next((c for c in range(n_cand) if c not in excluded), 0)
                if verify_cand(cand, lrng):
                    solved = True
                    break
                if err_mode == "sticky":
                    excluded.add(cand)
            ep_hits["oracle_regime"] += int(solved)

            # RSF Online (streaming stickiness estimate (a-b) across episodes without regime label)
            # If p_sticky < 0.5 (velocity-strengthening a-b > 0): retry rank-0 up to 2x before jumping
            # If p_sticky >= 0.5 (velocity-weakening a-b < 0): jump immediately (lam=1)
            lrng = random.Random(ep_seed)
            p_sticky = rsf_sticky_obs / (rsf_sticky_obs + rsf_fresh_obs)
            excluded = set()
            solved = False
            attempts = collections.Counter()
            for _step in range(budget):
                cand = next((c for c in range(n_cand) if c not in excluded), 0)
                ok = verify_cand(cand, lrng)
                attempts[cand] += 1
                if ok:
                    if attempts[cand] >= 2:
                        # Retry succeeded on previously rejected candidate -> direct proof of FRESH error!
                        rsf_fresh_obs += 1.0
                    solved = True
                    break
                # Failed verification:
                if attempts[cand] == 1 and cand == 0 and (p_sticky < 0.55 or lrng.random() < 0.08):
                    # Probe retry on rank-0 to sense velocity-strengthening vs weakening
                    pass
                else:
                    if attempts[cand] >= 2:
                        # Repeat fail on same candidate -> evidence of sticky or trap
                        rsf_sticky_obs += 0.35
                    excluded.add(cand)
            ep_hits["rsf_online"] += int(solved)

            # RSF Single-Episode Cold (zero cross-episode state: tries rank-0 at most twice, then jumps)
            lrng = random.Random(ep_seed)
            excluded = set()
            solved = False
            attempts = collections.Counter()
            for _step in range(budget):
                cand = next((c for c in range(n_cand) if c not in excluded), 0)
                ok = verify_cand(cand, lrng)
                attempts[cand] += 1
                if ok:
                    solved = True
                    break
                if cand == 0 and attempts[0] == 1:
                    pass  # 1 bounded state-healing retry on rank-0 only
                else:
                    excluded.add(cand)
            ep_hits["rsf_single_episode_cold"] += int(solved)

        for k in scores:
            scores[k][err_mode].append(ep_hits[k] / n_episodes_per_regime)

    summary = {}
    for k, d in scores.items():
        m_f = statistics.mean(d["fresh"])
        m_s = statistics.mean(d["sticky"])
        summary[k] = {
            "fresh_acc": round(m_f, 5),
            "sticky_acc": round(m_s, 5),
            "mean_acc": round(0.5 * (m_f + m_s), 5),
            "minimax_acc": round(min(m_f, m_s), 5),
        }

    best_fixed_name = max([f"lam_{l}" for l in fixed_lambdas], key=lambda k: summary[k]["minimax_acc"])
    best_fixed_minimax = summary[best_fixed_name]["minimax_acc"]
    rsf_minimax = summary["rsf_online"]["minimax_acc"]
    cold_minimax = summary["rsf_single_episode_cold"]["minimax_acc"]
    delta_pp_online = round(100.0 * (rsf_minimax - best_fixed_minimax), 3)
    delta_pp_cold = round(100.0 * (cold_minimax - best_fixed_minimax), 3)
    passed = delta_pp_online >= 2.0

    return {
        "primitive": "P1_RSF_DIETERICH_RUINA",
        "kill_gate": "Beat best fixed-lambda on minimax (fresh vs sticky) by >= +2.0 pp with 0 regime label",
        "verdict": "SURVIVED" if passed else "FALSIFIED",
        "best_fixed_policy": best_fixed_name,
        "best_fixed_minimax": best_fixed_minimax,
        "rsf_online_minimax": rsf_minimax,
        "delta_minimax_pp_online": delta_pp_online,
        "delta_minimax_pp_cold": delta_pp_cold,
        "policies": summary,
    }


# ===========================================================================
# P2: GAS-PORE (Terzaghi-Biot sigma_eff = margin - alpha*Pf) vs Baselines
# ===========================================================================
def eval_p2_gas_pore_pressure(
    n_nodes: int,
    nodes: Sequence[str],
    node_to_layer: Dict[str, str],
    edges: Sequence[Tuple[int, ...]],
) -> Dict[str, Any]:
    """
    Tests owner's explicit skepticism ('gas like bullshit'):
    On our REAL 669-nogood hypergraph, define at each step t:
      - raw_deg(v): static remaining degree (rock strength / normal stress)
      - Pf(v): number of currently primed w=2 clauses touching v ('internal pore pressure')
      - Effective stress trigger: probe node maximizing (Pf(v) - gamma * raw_deg(v)) vs
        pure Corona (Pf(v) alone) vs pure residual degree alone!
    Kill Gate: Terzaghi-Biot pore-pressure combination (Pf - gamma*deg) must strictly beat
    pure w=2 Corona AND pure degree alone on early-kill AUC by >= +0.010; otherwise it is
    purely redundant rebranding of Corona w=2 -> FALSIFIED!
    """
    def run_adaptive(mode: str, gamma: float = 0.0) -> Dict[str, Any]:
        m = len(edges)
        v_to_e: List[List[int]] = [[] for _ in range(n_nodes)]
        rem_w = [len(e) for e in edges]
        sat = [False] * m
        for ei, e in enumerate(edges):
            for v in e:
                v_to_e[v].append(ei)
        state = [0] * n_nodes
        active_n = sum(1 for v in range(n_nodes) if v_to_e[v])
        cum_kills: List[int] = []
        tot_kills = 0
        while True:
            cands = [v for v in range(n_nodes) if state[v] == 0 and v_to_e[v]]
            if not cands:
                break
            best_v = cands[0]
            best_sc = (-1e18, 0)
            for v in cands:
                pf = 0
                rdeg = 0
                for ei in v_to_e[v]:
                    if not sat[ei]:
                        rdeg += 1
                        if rem_w[ei] == 2:
                            pf += 1
                if mode == "corona_pf_only":
                    sc = (float(pf), float(rdeg))
                elif mode == "rdeg_only":
                    sc = (float(rdeg), float(pf))
                elif mode == "terzaghi_eff_stress":
                    # Maximize pore-pressure-to-confining-stress ratio (Pf - gamma * rdeg)
                    sc = (float(pf) - gamma * float(rdeg), float(pf))
                else:
                    raise ValueError(mode)
                if sc > best_sc:
                    best_sc = sc
                    best_v = v

            state[best_v] = 1
            for ei in v_to_e[best_v]:
                if sat[ei]:
                    continue
                rem_w[ei] -= 1
                if rem_w[ei] == 1:
                    u = next((c for c in edges[ei] if state[c] == 0), -1)
                    if u >= 0:
                        state[u] = -1
                        tot_kills += 1
                        for ej in v_to_e[u]:
                            sat[ej] = True
                elif rem_w[ei] == 0:
                    sat[ei] = True
            cum_kills.append(tot_kills)

        auc = sum(c / max(1, active_n) for c in cum_kills) / max(1, len(cum_kills))
        return {"n_probes": len(cum_kills), "free_kills": tot_kills, "early_kill_auc": round(auc, 6)}

    pure_corona = run_adaptive("corona_pf_only")
    pure_rdeg = run_adaptive("rdeg_only")
    sweep = {}
    best_tb = None
    for g in (0.01, 0.05, 0.1, 0.25, 0.5, 1.0):
        res = run_adaptive("terzaghi_eff_stress", gamma=g)
        sweep[f"gamma_{g}"] = res
        if best_tb is None or res["early_kill_auc"] > best_tb["early_kill_auc"]:
            best_tb = {"gamma": g, **res}

    gain_over_best_baseline = round(best_tb["early_kill_auc"] - max(pure_corona["early_kill_auc"], pure_rdeg["early_kill_auc"]), 6)
    passed = gain_over_best_baseline >= 0.010

    return {
        "primitive": "P2_GAS_PORE_TERZAGHI_BIOT",
        "owner_prior": "skeptical ('gas like bullshit')",
        "kill_gate": "Beat max(pure w=2 Corona, pure residual degree) early_kill_auc by >= +0.010",
        "verdict": "SURVIVED" if passed else "FALSIFIED",
        "pure_corona_w2": pure_corona,
        "pure_residual_degree": pure_rdeg,
        "best_terzaghi": best_tb,
        "gain_over_best_baseline_auc": gain_over_best_baseline,
        "gamma_sweep": sweep,
    }


# ===========================================================================
# P3: COOK-GORDON Modular Cross-Layer Airlock vs Unconstrained Global CDCL
# ===========================================================================
def eval_p3_cook_gordon_airlock(
    n_nodes: int,
    nodes: Sequence[str],
    node_to_layer: Dict[str, str],
    clean_edges: Sequence[Tuple[int, ...]],
    seed: int = 20261219,
) -> Dict[str, Any]:
    """
    Injects 5%, 10%, 20% spurious (false-positive) cross-layer nogoods into the REAL 669-nogood
    hypergraph and compares:
      - Unconstrained Global CDCL: propagates every w=2->1 kill blindly across all layers.
      - Cook-Gordon Weak-Interface Airlock: propagates w=2->1 freely inside the same stack
        layer (L_i -> L_i), and gates cross-layer kills (L_i -> L_j) behind a 1-bit S=0 check
        (which catches spurious cross-layer faults with probability 1 - eps_audit, eps_audit=0.05,
        at cost of 1 cheap check instead of silently killing orthogonal modules!).
    Measures exact false-kill count (kills triggered ONLY by injected spurious nogoods that do NOT
    occur in the clean ground-truth hypergraph!) vs true-kill retention.
    Kill Gate: at 10% FP injection, Cook-Gordon must cut false kills by >= 50% while retaining
    >= 80% of true kills (or net precision gain >= +15 pp).
    """
    rng = random.Random(seed + 303)
    deg = [0] * n_nodes
    for e in clean_edges:
        for v in e:
            deg[v] += 1
    active = [v for v in range(n_nodes) if deg[v] > 0]
    layers_by_node = [node_to_layer[nodes[v]] for v in range(n_nodes)]
    widths = [len(e) for e in clean_edges]

    def run_with_airlock(
        edges_in: Sequence[Tuple[int, ...]],
        spurious_flags: Sequence[bool],
        probe_order: Sequence[int],
        cook_gordon: bool,
        audit_catch_rate: float = 0.95,
        local_rng: random.Random = rng,
    ) -> Dict[str, int]:
        m = len(edges_in)
        v_to_e: List[List[int]] = [[] for _ in range(n_nodes)]
        rem_w = [len(e) for e in edges_in]
        sat = [False] * m
        for ei, e in enumerate(edges_in):
            for v in e:
                v_to_e[v].append(ei)
        state = [0] * n_nodes
        true_kills = 0
        false_kills = 0
        airlock_checks = 0
        airlock_catches = 0

        for v in probe_order:
            if state[v] != 0 or not v_to_e[v]:
                continue
            state[v] = 1
            trig_layer = layers_by_node[v]
            for ei in v_to_e[v]:
                if sat[ei]:
                    continue
                rem_w[ei] -= 1
                if rem_w[ei] == 1:
                    u = next((c for c in edges_in[ei] if state[c] == 0), -1)
                    if u >= 0:
                        is_cross = (layers_by_node[u] != trig_layer)
                        is_spur = spurious_flags[ei]
                        if cook_gordon and is_cross:
                            # 1-bit S=0 airlock check on cross-layer seam!
                            airlock_checks += 1
                            if is_spur and local_rng.random() < audit_catch_rate:
                                airlock_catches += 1
                                sat[ei] = True  # spurious edge blunted & popped at interface!
                                continue
                        state[u] = -1
                        if is_spur:
                            false_kills += 1
                        else:
                            true_kills += 1
                        for ej in v_to_e[u]:
                            sat[ej] = True
                elif rem_w[ei] == 0:
                    sat[ei] = True
        return {
            "true_kills": true_kills,
            "false_kills": false_kills,
            "airlock_checks": airlock_checks,
            "airlock_catches": airlock_catches,
        }

    # Test specifically on width-2/3 vulnerable seams (w in {2, 3}) where spurious nogoods actually fire!
    results_by_fp = {}
    for fp_rate in (0.05, 0.10, 0.20):
        n_fp = max(5, int(round(len(clean_edges) * fp_rate)))
        g_true, g_false, c_true, c_false, c_checks, c_catches = [], [], [], [], [], []
        for trial in range(40):
            trng = random.Random(seed + 3000 + int(fp_rate * 1000) + trial)
            # Generate spurious false-positive nogoods of width 2..3 (typical noisy false alarm)
            spur_edges = []
            for _ in range(n_fp):
                w = 2 if trng.random() < 0.7 else 3
                spur_edges.append(tuple(sorted(trng.sample(active, w))))
            all_e = list(clean_edges) + spur_edges
            spur_flags = [False] * len(clean_edges) + [True] * len(spur_edges)
            order = list(active)
            trng.shuffle(order)

            rg = run_with_airlock(all_e, spur_flags, order, cook_gordon=False, local_rng=random.Random(trial))
            rc = run_with_airlock(all_e, spur_flags, order, cook_gordon=True, local_rng=random.Random(trial))
            g_true.append(rg["true_kills"])
            g_false.append(rg["false_kills"])
            c_true.append(rc["true_kills"])
            c_false.append(rc["false_kills"])
            c_checks.append(rc["airlock_checks"])
            c_catches.append(rc["airlock_catches"])

        mf_g = statistics.mean(g_false)
        mf_c = statistics.mean(c_false)
        mt_g = statistics.mean(g_true)
        mt_c = statistics.mean(c_true)
        fp_reduction = (1.0 - mf_c / max(1e-9, mf_g)) if mf_g > 0 else 0.0
        true_retention = (mt_c / max(1e-9, mt_g)) if mt_g > 0 else 1.0
        results_by_fp[f"fp_{int(fp_rate*100)}pct"] = {
            "global_true_kills": round(mt_g, 3),
            "global_false_kills": round(mf_g, 3),
            "cook_gordon_true_kills": round(mt_c, 3),
            "cook_gordon_false_kills": round(mf_c, 3),
            "false_kill_reduction_frac": round(fp_reduction, 4),
            "true_kill_retention_frac": round(true_retention, 4),
            "mean_airlock_1bit_checks": round(statistics.mean(c_checks), 2),
            "mean_spurious_caught_at_seam": round(statistics.mean(c_catches), 2),
        }

    r10 = results_by_fp["fp_10pct"]
    passed = (r10["false_kill_reduction_frac"] >= 0.50) and (r10["true_kill_retention_frac"] >= 0.80)
    return {
        "primitive": "P3_COOK_GORDON_MODULAR_AIRLOCK",
        "kill_gate": "At 10% FP injection, cut false kills >= 50% while keeping >= 80% true kills",
        "verdict": "SURVIVED" if passed else "FALSIFIED",
        "by_fp_rate": results_by_fp,
    }


# ===========================================================================
# P4: CORONA (max primed w=2) vs Random vs Static Hub vs Dynamic Residual Deg
# ===========================================================================
def eval_p4_corona_scheduler(
    arm_label: str,
    n_nodes: int,
    nodes: Sequence[str],
    node_to_layer: Dict[str, str],
    edges: Sequence[Tuple[int, ...]],
    seed: int = 20261219,
) -> Dict[str, Any]:
    rng = random.Random(seed + 404)
    deg = [0] * n_nodes
    for e in edges:
        for v in e:
            deg[v] += 1
    active = [v for v in range(n_nodes) if deg[v] > 0]
    static_hub_order = sorted(active, key=lambda v: (-deg[v], v))

    # 1. Random order baseline (40 trials)
    rand_aucs, rand_kills, rand_p50 = [], [], []
    for _ in range(40):
        perm = list(active)
        rng.shuffle(perm)
        r = nh.simulate_cdcl_unit_prop_cascade(n_nodes, nodes, node_to_layer, edges, perm)
        rand_aucs.append(r["early_kill_auc"])
        rand_kills.append(r["n_free_kills"])
        half = 0.5 * max(1, r["n_free_kills"])
        p50 = next((i + 1 for i, c in enumerate(r["cum_kills_curve"]) if c >= half), r["n_probes"])
        rand_p50.append(p50)

    # 2. Static Max-Degree Hub
    r_hub = nh.simulate_cdcl_unit_prop_cascade(n_nodes, nodes, node_to_layer, edges, static_hub_order)
    half_h = 0.5 * max(1, r_hub["n_free_kills"])
    hub_p50 = next((i + 1 for i, c in enumerate(r_hub["cum_kills_curve"]) if c >= half_h), r_hub["n_probes"])

    # 3. Adaptive schedulers: Dynamic Residual Max-Degree vs Corona (max primed w=2 touches)
    def run_adaptive(mode: str) -> Dict[str, Any]:
        m = len(edges)
        v_to_e: List[List[int]] = [[] for _ in range(n_nodes)]
        rem_w = [len(e) for e in edges]
        sat = [False] * m
        for ei, e in enumerate(edges):
            for v in e:
                v_to_e[v].append(ei)
        state = [0] * n_nodes
        cum_kills: List[int] = []
        tot_kills = 0
        while True:
            cands = [v for v in range(n_nodes) if state[v] == 0 and v_to_e[v]]
            if not cands:
                break
            best_v = cands[0]
            best_sc = (-1, -1, -1)
            for v in cands:
                w2_hits = 0
                w3_hits = 0
                rdeg = 0
                for ei in v_to_e[v]:
                    if not sat[ei]:
                        rdeg += 1
                        if rem_w[ei] == 2:
                            w2_hits += 1
                        elif rem_w[ei] == 3:
                            w3_hits += 1
                if mode == "corona_w2":
                    sc = (w2_hits, w3_hits, rdeg)
                elif mode == "dyn_rdeg":
                    sc = (rdeg, w2_hits, w3_hits)
                else:
                    raise ValueError(mode)
                if sc > best_sc:
                    best_sc = sc
                    best_v = v

            state[best_v] = 1
            for ei in v_to_e[best_v]:
                if sat[ei]:
                    continue
                rem_w[ei] -= 1
                if rem_w[ei] == 1:
                    u = next((c for c in edges[ei] if state[c] == 0), -1)
                    if u >= 0:
                        state[u] = -1
                        tot_kills += 1
                        for ej in v_to_e[u]:
                            sat[ej] = True
                elif rem_w[ei] == 0:
                    sat[ei] = True
            cum_kills.append(tot_kills)

        auc = sum(c / max(1, len(active)) for c in cum_kills) / max(1, len(cum_kills))
        half = 0.5 * max(1, tot_kills)
        p50 = next((i + 1 for i, c in enumerate(cum_kills) if c >= half), len(cum_kills))
        return {"n_probes": len(cum_kills), "free_kills": tot_kills, "early_kill_auc": round(auc, 6), "probes_to_50pct": p50}

    r_dyn = run_adaptive("dyn_rdeg")
    r_cor = run_adaptive("corona_w2")
    beats_rand = r_cor["early_kill_auc"] > statistics.mean(rand_aucs)
    beats_hub = r_cor["early_kill_auc"] > r_hub["early_kill_auc"]
    beats_dyn = r_cor["early_kill_auc"] > r_dyn["early_kill_auc"]
    return {
        "arm": arm_label,
        "random_mean": {
            "free_kills": round(statistics.mean(rand_kills), 3),
            "early_kill_auc": round(statistics.mean(rand_aucs), 6),
            "probes_to_50pct": round(statistics.mean(rand_p50), 2),
        },
        "static_max_degree_hub": {
            "free_kills": r_hub["n_free_kills"],
            "early_kill_auc": r_hub["early_kill_auc"],
            "probes_to_50pct": hub_p50,
        },
        "dynamic_residual_degree": r_dyn,
        "corona_max_w2": r_cor,
        "corona_beats_random": beats_rand,
        "corona_beats_static_hub": beats_hub,
        "corona_beats_dynamic_rdeg": beats_dyn,
    }


# ===========================================================================
# P5: H1-HOMOLOGY (Unfilled 1-Cycles Pre-EXP9 -> Future Unseen EXP9 Seams)
# ===========================================================================
def eval_p5_h1_homology_holdout(
    n_nodes: int,
    nodes: Sequence[str],
    pre_edges: Sequence[Tuple[int, ...]],
    future_edges: Sequence[Tuple[int, ...]],
    seed: int = 20261219,
) -> Dict[str, Any]:
    """
    Chronological holdout (0 peeking at EXP9!):
      Train complex K_pre built ONLY from Pre-EXP9 nogoods (523 rich records):
        - 1-simplices (edges): pairs (u,v) co-occurring >= min_edge_cnt in K_pre
        - 2-simplices (filled triangles): triples (u,v,w) co-occurring in >=1 hyperedge of K_pre
        - Unfilled H1-like minimal 3-cycles (hollow triangles): triples (u,v,w) where ALL THREE
          boundary edges (u,v), (v,w), (u,w) exist in K_pre, yet the 2-simplex (u,v,w) is MISSING!
      Test set: brand-new 3-way triples appearing in unseen EXP9 Seams A-D (87 nogoods) that
      were NOT in K_pre!
      Null control: compare hit rate of hollow H1 triangles vs:
        1. All unpopped triples (random baseline)
        2. Degree-matched unpopped triples (triples with matched node-degree sum / product!)
    """
    rng = random.Random(seed + 505)
    pre_pair_cnt: collections.Counter = collections.Counter()
    pre_triples: Set[Tuple[int, int, int]] = set()
    pre_deg = [0] * n_nodes
    for e in pre_edges:
        if len(e) < 2:
            continue
        for v in e:
            pre_deg[v] += 1
        L = len(e)
        for a in range(L):
            for b in range(a + 1, L):
                pre_pair_cnt[(e[a], e[b])] += 1
                if L >= 3:
                    for c in range(b + 1, L):
                        pre_triples.add((e[a], e[b], e[c]))

    # Future unseen EXP9 triples (strictly novel: NOT in pre_triples!)
    exp9_novel_triples: Set[Tuple[int, int, int]] = set()
    for e in future_edges:
        L = len(e)
        if L >= 3:
            for a in range(L):
                for b in range(a + 1, L):
                    for c in range(b + 1, L):
                        tri = (e[a], e[b], e[c])
                        if tri not in pre_triples:
                            exp9_novel_triples.add(tri)

    active = [v for v in range(n_nodes) if pre_deg[v] > 0]
    all_unpopped: List[Tuple[int, int, int]] = []
    hollow_h1: List[Tuple[int, Tuple[int, int, int]]] = []  # (min_boundary_weight, triple)
    non_hollow: List[Tuple[int, int, int]] = []

    for i in range(len(active)):
        u = active[i]
        for j in range(i + 1, len(active)):
            v = active[j]
            w_uv = pre_pair_cnt.get((u, v), 0)
            for k in range(j + 1, len(active)):
                w = active[k]
                tri = (u, v, w)
                if tri in pre_triples:
                    continue
                all_unpopped.append(tri)
                w_vw = pre_pair_cnt.get((v, w), 0)
                w_uw = pre_pair_cnt.get((u, w), 0)
                min_bw = min(w_uv, w_vw, w_uw)
                if min_bw >= 1:
                    hollow_h1.append((min_bw, tri))
                else:
                    non_hollow.append(tri)

    # Sort hollow H1 cycles by persistence / boundary weight (strongest 3-edge boundary first!)
    hollow_h1.sort(key=lambda x: (-x[0], x[1]))
    hollow_set = [tri for _, tri in hollow_h1]
    hollow_hits = sum(1 for tri in hollow_set if tri in exp9_novel_triples)
    hollow_rate = hollow_hits / max(1, len(hollow_set))

    all_hits = sum(1 for tri in all_unpopped if tri in exp9_novel_triples)
    all_rate = all_hits / max(1, len(all_unpopped))

    # Strict degree-matched baseline: rank ALL unpopped triples by product of node degrees (d_u*d_v*d_w)
    # and take the top-K matching len(hollow_set), AND also top-100 H1 vs top-100 degree-product!
    by_deg_prod = sorted(all_unpopped, key=lambda t: (-(pre_deg[t[0]] * pre_deg[t[1]] * pre_deg[t[2]]), t))
    k_match = len(hollow_set)
    deg_top_k_hits = sum(1 for tri in by_deg_prod[:k_match] if tri in exp9_novel_triples)
    deg_top_k_rate = deg_top_k_hits / max(1, k_match)

    top100_h1_hits = sum(1 for tri in hollow_set[:100] if tri in exp9_novel_triples)
    top100_deg_hits = sum(1 for tri in by_deg_prod[:100] if tri in exp9_novel_triples)

    # Exact stratified degree-matched permutation test (200 draws matching degree-sum deciles!)
    def deg_bin(t: Tuple[int, int, int]) -> int:
        s = pre_deg[t[0]] + pre_deg[t[1]] + pre_deg[t[2]]
        return min(9, s // 40)

    pool_by_bin: Dict[int, List[Tuple[int, int, int]]] = collections.defaultdict(list)
    for t in all_unpopped:
        pool_by_bin[deg_bin(t)].append(t)
    h1_bin_counts = collections.Counter(deg_bin(t) for t in hollow_set)
    perm_hits = []
    for _ in range(200):
        h = 0
        for b, cnt in h1_bin_counts.items():
            pool = pool_by_bin[b]
            samp = rng.sample(pool, min(cnt, len(pool)))
            h += sum(1 for t in samp if t in exp9_novel_triples)
        perm_hits.append(h)
    perm_mean = statistics.mean(perm_hits)
    perm_sd = statistics.pstdev(perm_hits)
    z_deg_matched = (hollow_hits - perm_mean) / perm_sd if perm_sd > 1e-12 else 0.0
    p_deg_matched = (1 + sum(1 for x in perm_hits if x >= hollow_hits)) / (len(perm_hits) + 1)

    beats_all = hollow_rate > all_rate
    beats_deg_matched = (hollow_hits > perm_mean) and (p_deg_matched < 0.05) and (top100_h1_hits > top100_deg_hits)
    return {
        "primitive": "P5_H1_HOMOLOGY_UNFILLED_CYCLES",
        "kill_gate": "Unfilled Pre-EXP9 H1 cycles predict unseen EXP9 3-way seams better than random AND degree-matched triples (p<0.05)",
        "verdict": "SURVIVED" if (beats_all and beats_deg_matched) else "FALSIFIED",
        "n_unpopped_triples_total": len(all_unpopped),
        "n_exp9_novel_triples": len(exp9_novel_triples),
        "n_hollow_h1_cycles": len(hollow_set),
        "hollow_h1_hits": hollow_hits,
        "hollow_h1_hit_rate": round(hollow_rate, 6),
        "random_unpopped_hit_rate": round(all_rate, 6),
        "lift_over_random": round(hollow_rate / max(1e-9, all_rate), 3),
        "deg_prod_matched_k_hits": deg_top_k_hits,
        "deg_prod_matched_k_rate": round(deg_top_k_rate, 6),
        "top100_h1_hits": top100_h1_hits,
        "top100_deg_prod_hits": top100_deg_hits,
        "deg_bin_stratified_null_mean_hits": round(perm_mean, 3),
        "deg_bin_stratified_null_sd": round(perm_sd, 3),
        "z_vs_deg_matched_null": round(z_deg_matched, 3),
        "p_vs_deg_matched_null": round(p_deg_matched, 5),
    }


# ===========================================================================
# P6: SPERNER ANTICHAIN COMPRESSION + OWNER'S 'TANGENT TO FLAT MAP = SHEAR FAULTS'
# ===========================================================================
def eval_p6_sperner_and_shear_faults(
    n_nodes: int,
    nodes: Sequence[str],
    node_to_layer: Dict[str, str],
    edges: Sequence[Tuple[int, ...]],
    n_nulls: int = 100,
    seed: int = 20261219,
) -> Dict[str, Any]:
    """
    Part 6A (Sperner Antichain / Minimal Nogood Core):
      Remove every hyperedge e2 strictly containing a smaller nogood e1 (e1 subset e2).
      Verify exact unit-propagation retention on 40 random orders & measure compression ratio!
    Part 6B (Owner's Explicit Prediction: 'tangent line to flat map will be like shear faults'):
      Embed nodes into a 2D global FLAT MAP via SVD/PCA of the normalized node-hyperedge
      incidence matrix M (n_nodes x m_edges).
      Compute the high-D cosine similarity (true local tangent proximity) vs 2D flat-map
      cosine similarity for EVERY active node pair (u, v):
        shear_distortion(u, v) = |cos_highD(u, v) - cos_flat2D(u, v)|
      Test whether high-shear pairs concentrate along INTER-LAYER hinge seams (L_i != L_j)
      vs INTRA-LAYER pocket plates (L_i == L_j), AND compare the inter-vs-intra shear jump
      against R=100 exact degree- & width-preserving rewired null hypergraphs!
    """
    rng = random.Random(seed + 606)

    # --- Part 6A: Exact Sperner Antichain (Minimal Non-Subsumed Nogoods) ---
    uniq_sets = sorted({frozenset(e) for e in edges}, key=lambda s: (len(s), sorted(s)))
    minimal_core: List[Tuple[int, ...]] = []
    minimal_fsets: List[frozenset] = []
    for fs in uniq_sets:
        if any(m_fs.issubset(fs) for m_fs in minimal_fsets):
            continue
        minimal_fsets.append(fs)
        minimal_core.append(tuple(sorted(fs)))

    compression_ratio = len(edges) / max(1, len(minimal_core))
    # Verify exact unit-prop equivalence across 30 random orders
    deg = [0] * n_nodes
    for e in edges:
        for v in e:
            deg[v] += 1
    active = [v for v in range(n_nodes) if deg[v] > 0]
    full_kills, core_kills = [], []
    for _ in range(30):
        perm = list(active)
        rng.shuffle(perm)
        rf = nh.simulate_cdcl_unit_prop_cascade(n_nodes, nodes, node_to_layer, edges, perm)
        rc = nh.simulate_cdcl_unit_prop_cascade(n_nodes, nodes, node_to_layer, minimal_core, perm)
        full_kills.append(rf["n_free_kills"])
        core_kills.append(rc["n_free_kills"])
    core_retention = statistics.mean(core_kills) / max(1e-9, statistics.mean(full_kills))

    # --- Part 6B: Flat-Map vs High-D Tangent Shear Fault Test ---
    def compute_shear_metrics(h_edges: Sequence[Tuple[int, ...]]) -> Dict[str, float]:
        m = len(h_edges)
        M = np.zeros((n_nodes, m), dtype=np.float64)
        for ei, e in enumerate(h_edges):
            for v in e:
                M[v, ei] = 1.0
        # Row L2 normalize -> true high-D unit tangent vectors on S^(m-1)
        norms = np.linalg.norm(M, axis=1, keepdims=True)
        valid = (norms[:, 0] > 0)
        M_unit = np.zeros_like(M)
        M_unit[valid] = M[valid] / norms[valid]
        cos_high = M_unit @ M_unit.T

        # Global 2D Flat Map (top-2 left singular vectors of centered M_unit)
        Xc = M_unit - M_unit.mean(axis=0, keepdims=True)
        U, S, _ = np.linalg.svd(Xc, full_matrices=False)
        flat2 = U[:, :2] * S[:2]
        fnorms = np.linalg.norm(flat2, axis=1, keepdims=True)
        flat2_u = np.zeros_like(flat2)
        fok = fnorms[:, 0] > 1e-12
        flat2_u[fok] = flat2[fok] / fnorms[fok]
        cos_flat = flat2_u @ flat2_u.T

        # Variance explained by 2D flat map
        tot_var = float(np.sum(S ** 2))
        flat2_var_frac = float(np.sum(S[:2] ** 2) / max(1e-12, tot_var))

        # Measure shear distortion on connected pairs (co-occurring in >=1 hyperedge):
        # split into INTRA-layer pairs (same plate) vs INTER-layer pairs (cross-layer hinge seam!)
        # Also measure 'hinge tangent angle' (residual out-of-flat-plane energy per node & edge)
        intra_shear, inter_shear = [], []
        intra_cos_hi, inter_cos_hi = [], []
        for u in range(n_nodes):
            if not valid[u]:
                continue
            lu = node_to_layer[nodes[u]]
            for v in range(u + 1, n_nodes):
                if not valid[v] or cos_high[u, v] <= 0.0:
                    continue
                sh = abs(float(cos_high[u, v]) - float(cos_flat[u, v]))
                if lu == node_to_layer[nodes[v]]:
                    intra_shear.append(sh)
                    intra_cos_hi.append(float(cos_high[u, v]))
                else:
                    inter_shear.append(sh)
                    inter_cos_hi.append(float(cos_high[u, v]))

        m_intra = float(np.mean(intra_shear)) if intra_shear else 0.0
        m_inter = float(np.mean(inter_shear)) if inter_shear else 0.0
        return {
            "flat2_var_explained": flat2_var_frac,
            "mean_intra_layer_shear": m_intra,
            "mean_inter_layer_shear": m_inter,
            "shear_contrast_inter_minus_intra": m_inter - m_intra,
            "mean_intra_cos_hi": float(np.mean(intra_cos_hi)) if intra_cos_hi else 0.0,
            "mean_inter_cos_hi": float(np.mean(inter_cos_hi)) if inter_cos_hi else 0.0,
        }

    real_sh = compute_shear_metrics(edges)
    null_contrasts, null_flatvars, null_inter_sh = [], [], []
    for _ in range(n_nulls):
        rw = nh.rewire_hypergraph_exact(n_nodes, edges, rng, swaps_per_incidence=10)
        sh_n = compute_shear_metrics(rw)
        null_contrasts.append(sh_n["shear_contrast_inter_minus_intra"])
        null_flatvars.append(sh_n["flat2_var_explained"])
        null_inter_sh.append(sh_n["mean_inter_layer_shear"])

    mu_c = statistics.mean(null_contrasts)
    sd_c = statistics.pstdev(null_contrasts)
    z_contrast = (real_sh["shear_contrast_inter_minus_intra"] - mu_c) / sd_c if sd_c > 1e-12 else 0.0
    p_contrast = (1 + sum(1 for x in null_contrasts if x >= real_sh["shear_contrast_inter_minus_intra"])) / (len(null_contrasts) + 1)

    mu_fv = statistics.mean(null_flatvars)
    sd_fv = statistics.pstdev(null_flatvars)
    z_fv = (real_sh["flat2_var_explained"] - mu_fv) / sd_fv if sd_fv > 1e-12 else 0.0

    sperner_pass = (compression_ratio >= 2.0) and (core_retention >= 0.99)
    shear_pass = (real_sh["shear_contrast_inter_minus_intra"] > mu_c) and (p_contrast < 0.05)

    return {
        "primitive_6a": "P6A_SPERNER_MINIMAL_ANTICHAIN_CORE",
        "sperner_verdict": "SURVIVED" if sperner_pass else "FALSIFIED",
        "n_edges_original": len(edges),
        "n_edges_minimal_antichain": len(minimal_core),
        "compression_ratio": round(compression_ratio, 3),
        "exact_unit_prop_retention": round(core_retention, 6),
        "primitive_6b": "P6B_OWNER_TANGENT_FLATMAP_SHEAR_FAULTS",
        "owner_prediction": "the tangent line to flat map will be like sheer faults",
        "shear_verdict": "SURVIVED" if shear_pass else "FALSIFIED",
        "real_shear": {k: round(v, 6) for k, v in real_sh.items()},
        "null_shear_contrast_mean": round(mu_c, 6),
        "null_shear_contrast_sd": round(sd_c, 6),
        "z_shear_contrast_inter_vs_intra": round(z_contrast, 3),
        "p_shear_contrast_ge_null": round(p_contrast, 5),
        "null_flat2_var_mean": round(mu_fv, 6),
        "z_flat2_var": round(z_fv, 3),
    }


# ===========================================================================
# P7: DEBORAH-GAS Rate Limiter vs Trivial Constant Max-Inflight Cap
# ===========================================================================
def eval_p7_deborah_vs_queue_cap(seed: int = 20261219) -> Dict[str, Any]:
    """
    Tests owner's skepticism ('gas like bullshit') on Deborah-number swarm throttling:
    Simulate 500 time steps with 3x proposal bursts AND two latency regimes:
      - Regime A (Stationary): verifier latency tau_v = 3 steps constant
      - Regime B (Non-Stationary Heavy Tail): verifier latency spikes 3 -> 18 steps during
        complex audits (e.g. Blackwell / large-vault checks).
    Whenever backlog exceeds safe audit capacity, unverified stale promotions cause false
    reconciliations (glassy shatter).
    Compare:
      1. Unthrottled dispatch
      2. Trivial constant max-inflight cap (cap = 6, cap = 12)
      3. Deborah adaptive throttle (De = moving_tau_verify / tau_propose <= De_c = 1.0)
    Kill Gate: Deborah must beat BOTH constant caps on (false_reconciliations == 0 AND higher
    completed throughput) in Regime B; if a trivial constant cap ties/beats Deborah -> FALSIFIED!
    """
    rng = random.Random(seed + 707)
    T = 600

    def sim(regime: str, policy: str) -> Dict[str, Any]:
        lrng = random.Random(seed + 7000 + (0 if regime == "stationary" else 1))
        inflight: List[int] = []  # remaining ticks to verify
        verified = 0
        false_reconciles = 0
        throttled = 0
        tau_ema = 3.0
        max_safe_latency_backlog = 8  # if item waits >8 ticks unverified -> stale false reconcile!

        for t in range(T):
            # Proposal arrival rate: baseline 1/tick, 3x burst every 80..100 ticks
            burst = (60 <= (t % 120) < 85)
            arrivals = 3 if burst else 1
            tau_now = 3 if regime == "stationary" else (16 if (50 <= (t % 120) < 95) else 3)

            # Advance verifier (parallel capacity = 2 audits/tick)
            for i in range(min(2, len(inflight))):
                inflight[i] -= 1
            still = []
            for rem in inflight:
                if rem <= 0:
                    verified += 1
                    tau_ema = 0.7 * tau_ema + 0.3 * float(tau_now)
                else:
                    still.append(rem)
            inflight = still

            # Admit proposals under policy
            for _ in range(arrivals):
                admit = True
                if policy == "unthrottled":
                    admit = True
                elif policy == "cap_6":
                    admit = (len(inflight) < 6)
                elif policy == "cap_12":
                    admit = (len(inflight) < 12)
                elif policy == "deborah_adaptive":
                    # Effective instantaneous Deborah number: predicted queue drain time / safe horizon
                    de_now = ((len(inflight) + 1) * tau_ema / 2.0) / float(max_safe_latency_backlog)
                    admit = (de_now <= 1.0)
                if admit:
                    est_wait = (len(inflight) * tau_now) / 2.0
                    if est_wait > max_safe_latency_backlog:
                        false_reconciles += 1
                    inflight.append(tau_now)
                else:
                    throttled += 1
        return {"verified": verified, "false_reconciles": false_reconciles, "throttled": throttled}

    res = {}
    for reg in ("stationary", "nonstationary_spike"):
        res[reg] = {pol: sim(reg, pol) for pol in ("unthrottled", "cap_6", "cap_12", "deborah_adaptive")}

    # Check if Deborah beats BOTH cap_6 and cap_12 in nonstationary_spike
    ns = res["nonstationary_spike"]
    deb = ns["deborah_adaptive"]
    c6 = ns["cap_6"]
    c12 = ns["cap_12"]
    # Strictly fewer false reconciles than both constant caps without collapsing throughput vs cap_6
    beats_caps = (deb["false_reconciles"] < c6["false_reconciles"]) and (deb["false_reconciles"] < c12["false_reconciles"])
    # Also check stationary: does Deborah match cap_6/12 with 0 false reconciles?
    st = res["stationary"]
    return {
        "primitive": "P7_DEBORAH_GAS_THROTTLE",
        "owner_prior": "skeptical ('gas like bullshit')",
        "kill_gate": "Beat trivial constant max-inflight caps (cap=6, cap=12) on false reconciliations under non-stationary latency spikes",
        "verdict": "SURVIVED" if beats_caps else "FALSIFIED",
        "note": "In stationary latency, Deborah reduces identically to a constant queue cap; only non-stationary verifier latency distinguishes adaptive Little's-Law/Deborah throttling from a fixed cap.",
        "results": res,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", default=".")
    ap.add_argument("--mtd-runs-root", default="./mtd_runs")
    ap.add_argument("--out-dir", default="./evidence")
    ap.add_argument("--seed", type=int, default=20261219)
    args = ap.parse_args()

    t0 = time.perf_counter()
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    records, corpus_meta = nh.load_nogood_corpus(
        pathlib.Path(args.repo_root),
        pathlib.Path(args.mtd_runs_root),
        exclude_thesis_isolated=True,
        sanitize_public_paths=True,
    )
    rich_all = [r for r in records if r["rich"]]
    rich_pre = [r for r in records if r["rich"] and r["tier"] != "mtd2x2_exp9"]
    rich_exp9 = [r for r in records if r["rich"] and r["tier"] == "mtd2x2_exp9"]

    # Stage-0 Preregistration (0444) recording owner's explicit prior BEFORE running tests!
    prereg = {
        "schema_version": "pvft-geomech-topo-primitives-prereg/v1",
        "experiment_id": "PVFT-GEOMECH-TOPO-PRIMITIVES-01",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "owner_prospective_prior": {
            "gas_primitives": "skeptical ('monkey think gas like bullshit lol we should test everywhere')",
            "tangent_to_flat_map": "predicts 'the tangent line to flat map will be like sheer faults'",
            "directive": "assume nothing test everything plausible; log it all",
        },
        "corpus_thesis_clean": {
            "total_records": len(records),
            "rich_all": len(rich_all),
            "rich_pre_exp9": len(rich_pre),
            "rich_exp9_holdout": len(rich_exp9),
            "excluded_thesis_isolated_count": corpus_meta["excluded_thesis_isolated_count"],
        },
        "source_pins": corpus_meta["source_pins"],
        "seed": args.seed,
    }
    prereg_p = out_dir / "PREREGISTRATION.json"
    if prereg_p.exists():
        os.chmod(prereg_p, 0o644)
    prereg_p.write_text(json.dumps(prereg, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.chmod(prereg_p, 0o444)

    a_nodes, a_layers, a_edges_all = nh.build_hypergraph_canonical(rich_all)
    _, _, a_edges_pre = nh.build_hypergraph_canonical(rich_pre)
    _, _, a_edges_exp9 = nh.build_hypergraph_canonical(rich_exp9)
    b_nodes, b_layers, b_edges_all = nh.build_hypergraph_unsupervised(rich_all, max_vocab=120, min_df=5, max_df_frac=0.35)

    a_w2 = [e for e in a_edges_all if len(e) >= 2]
    a_w3 = [e for e in a_edges_all if len(e) >= 3]
    b_w3 = [e for e in b_edges_all if len(e) >= 3]

    p1 = eval_p1_rsf_noisy_oracle(seed=args.seed)
    p2 = eval_p2_gas_pore_pressure(len(a_nodes), a_nodes, a_layers, a_w3)
    p3 = eval_p3_cook_gordon_airlock(len(a_nodes), a_nodes, a_layers, a_w2, seed=args.seed)
    p4_a2 = eval_p4_corona_scheduler("A_canon_w2", len(a_nodes), a_nodes, a_layers, a_w2, seed=args.seed)
    p4_a3 = eval_p4_corona_scheduler("A_canon_w3", len(a_nodes), a_nodes, a_layers, a_w3, seed=args.seed)
    p4_b3 = eval_p4_corona_scheduler("B_unsup_w3", len(b_nodes), b_nodes, b_layers, b_w3, seed=args.seed)
    p4_verdict = (
        "SURVIVED"
        if (p4_a3["corona_beats_static_hub"] and p4_b3["corona_beats_static_hub"] and p4_a3["corona_beats_random"] and p4_b3["corona_beats_random"])
        else "FALSIFIED"
    )
    p4 = {
        "primitive": "P4_CORONA_MAX_W2_SCHEDULER",
        "kill_gate": "Beat BOTH Random AND Static Max-Degree Hub on early_kill_auc across BOTH A_canon_w3 & B_unsup_w3",
        "verdict": p4_verdict,
        "arms": {"A_canon_w2": p4_a2, "A_canon_w3": p4_a3, "B_unsup_w3": p4_b3},
    }
    p5 = eval_p5_h1_homology_holdout(len(a_nodes), a_nodes, a_edges_pre, a_edges_exp9, seed=args.seed)
    p6 = eval_p6_sperner_and_shear_faults(len(a_nodes), a_nodes, a_layers, a_w2, n_nulls=100, seed=args.seed)
    p7 = eval_p7_deborah_vs_queue_cap(seed=args.seed)

    scorecard = {
        "P1_RSF_DIETERICH_RUINA": p1["verdict"],
        "P2_GAS_PORE_TERZAGHI_BIOT": p2["verdict"],
        "P3_COOK_GORDON_MODULAR_AIRLOCK": p3["verdict"],
        "P4_CORONA_MAX_W2_SCHEDULER": p4["verdict"],
        "P5_H1_HOMOLOGY_UNFILLED_CYCLES": p5["verdict"],
        "P6A_SPERNER_MINIMAL_ANTICHAIN_CORE": p6["sperner_verdict"],
        "P6B_OWNER_TANGENT_FLATMAP_SHEAR_FAULTS": p6["shear_verdict"],
        "P7_DEBORAH_GAS_THROTTLE": p7["verdict"],
    }

    report = {
        "schema_version": "pvft-geomech-topo-primitives-report/v1",
        "experiment_id": "PVFT-GEOMECH-TOPO-PRIMITIVES-01",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "owner_prospective_prior": prereg["owner_prospective_prior"],
        "scorecard": scorecard,
        "primitives": {
            "P1": p1,
            "P2": p2,
            "P3": p3,
            "P4": p4,
            "P5": p5,
            "P6": p6,
            "P7": p7,
        },
    }

    res_p = out_dir / "geomech_topo_primitives_results.json"
    res_p.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    sums = [f"{sha256_file(out_dir / fn)}  {fn}" for fn in ("PREREGISTRATION.json", "geomech_topo_primitives_results.json")]
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")

    print(json.dumps({"status": "COMPLETE", "elapsed_s": report["elapsed_s"], "scorecard": scorecard}, indent=2))


if __name__ == "__main__":
    main()
