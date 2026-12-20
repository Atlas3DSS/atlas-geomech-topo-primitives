#!/usr/bin/env python3
"""Pre-registered falsification suite PVFT-GEOMECH-TOPO-PRIMITIVES-01.

Tests eight candidate computational primitives borrowed from geomechanics,
magma/gas rheology, materials science, algebraic topology, percolation, and
order theory against naive baselines and degree-/width-preserving rewired
nulls on the thesis-clean Atlas nogood hypergraph.

Primitives evaluated:
  - P1 (RSF): Dieterich-Ruina Rate-and-State Friction online stickiness
    controller vs fixed-lambda and oracle baselines in noisy-oracle search.
  - P2 (GAS-PORE): Terzaghi-Biot effective stress (Pf - gamma * deg) vs
    pure w=2 corona count and pure residual degree.
  - P3 (COOK-GORDON): Weak-interface modular cross-layer 1-bit airlock vs
    unconstrained global CDCL under 5%, 10%, and 20% injected false positives.
  - P4 (CORONA): k-core max primed w=2 scheduler vs random, static hub, and
    dynamic residual degree on canonical (A) and unsupervised (B) arms.
  - P5 (H1-HOMOLOGY): Simplicial unfilled 1-cycle (hollow triangle) finder on
    chronological holdout Pre-EXP9 -> unseen EXP9 seams.
  - P6A/P6B (SPERNER-ANTICHAIN + SHEAR-FAULT): Minimal subsumption antichain
    core compression/retention plus 2D flat-map PCA shear distortion test.
  - P7 (DEBORAH-GAS): Adaptive Deborah-number rate limiter vs constant
    max-inflight caps under stationary and non-stationary latency spikes.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import pathlib
import random
import statistics
import sys
import time
from typing import Any, Dict, List, Sequence, Set, Tuple

import numpy as np

# Load thesis-clean hypergraph primitives from the sibling repository.
SIBLING_HYPERGRAPH_DIR = (
    pathlib.Path(__file__).resolve().parent.parent / "atlas-nogood-hypergraph"
)
if str(SIBLING_HYPERGRAPH_DIR) not in sys.path:
    sys.path.insert(0, str(SIBLING_HYPERGRAPH_DIR))
import nogood_hypergraph_slip as nh  # noqa: E402


def sha256_file(p: pathlib.Path) -> str:
    """Return the lowercase hexadecimal SHA-256 digest of a file.

    Args:
        p: Path to the file to hash.

    Returns:
        64-character SHA-256 hex digest string.
    """
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ===========================================================================
# P1: Dieterich-Ruina RSF vs Fixed-Lambda & Memoryless Twin (Noisy Oracle)
# ===========================================================================
def eval_p1_rsf_noisy_oracle(seed: int = 20261219) -> Dict[str, Any]:
    """Evaluate Dieterich-Ruina RSF stickiness control in noisy-oracle search.

    Simulates multi-step search across fresh (independent) and sticky
    (persistent) verifier false-reject regimes (beta in {0.15, 0.35, 0.50},
    rho in {0.25, 0.50, 0.75}, 6 candidates, 5 checks). Compares fixed
    exclusion probabilities (lambda in {0.0, 0.25, 0.5, 0.75, 1.0}), an
    online RSF controller, a single-episode cold RSF controller, and a
    regime-aware oracle.

    Kill Gate:
        RSF online must beat the best fixed-lambda policy on minimax accuracy
        (worst case across fresh vs sticky) by >= +2.0 pp without regime
        labels.

    Args:
        seed: Base PRNG seed for deterministic regime and episode sampling.

    Returns:
        Dictionary containing the verdict, minimax deltas, and per-policy
        fresh, sticky, mean, and minimax accuracy metrics.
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

    # Track episodic success across fixed lambdas and RSF variants.
    fixed_lambdas = [0.0, 0.25, 0.5, 0.75, 1.0]
    scores: Dict[str, Dict[str, List[float]]] = {
        f"lam_{lam}": {"fresh": [], "sticky": []} for lam in fixed_lambdas
    }
    scores["rsf_online"] = {"fresh": [], "sticky": []}
    scores["oracle_regime"] = {"fresh": [], "sticky": []}
    scores["rsf_single_episode_cold"] = {"fresh": [], "sticky": []}

    for beta, rho, err_mode in regimes:
        # Prior: rank 0 has higher validity probability; remainder split.
        q0 = max(0.15, 1.0 - 0.65 * rho)
        rest_q = (1.0 - q0) / (n_cand - 1)
        probs = [q0] + [rest_q] * (n_cand - 1)

        # Streaming Beta(1, 1) belief over sticky vs fresh errors.
        rsf_sticky_obs = 1.0
        rsf_fresh_obs = 1.0

        ep_hits = {k: 0 for k in scores}
        for _ in range(n_episodes_per_regime):
            u = rng.random()
            cum = 0.0
            valid_idx = n_cand - 1
            for ci, p in enumerate(probs):
                cum += p
                if u <= cum:
                    valid_idx = ci
                    break
            sticky_fail = rng.random() < beta

            def verify_cand(ci: int, local_rng: random.Random) -> bool:
                """Simulate noisy verification for a candidate index.

                Args:
                    ci: Candidate index being verified.
                    local_rng: Episode-forked PRNG for fresh-error draws.

                Returns:
                    True if the candidate is valid and passes verification.
                """
                if ci != valid_idx:
                    return False  # alpha = 0 (no false accepts)
                if err_mode == "sticky":
                    return not sticky_fail
                return local_rng.random() >= beta

            # Fixed-lambda policies with deterministic per-episode PRNG fork.
            ep_seed = rng.randrange(1 << 30)
            for lam in fixed_lambdas:
                lrng = random.Random(ep_seed)
                excluded: Set[int] = set()
                solved = False
                for _step in range(budget):
                    cand = next(
                        (c for c in range(n_cand) if c not in excluded), 0
                    )
                    if verify_cand(cand, lrng):
                        solved = True
                        break
                    if lrng.random() < lam:
                        excluded.add(cand)
                ep_hits[f"lam_{lam}"] += int(solved)

            # Oracle policy (lam=0 for fresh, lam=1 for sticky).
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

            # RSF Online: streaming stickiness belief without regime label.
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
                        # Retry success proves transient (fresh) rejection.
                        rsf_fresh_obs += 1.0
                    solved = True
                    break
                should_probe = (
                    attempts[cand] == 1
                    and cand == 0
                    and (p_sticky < 0.55 or lrng.random() < 0.08)
                )
                if should_probe:
                    pass
                else:
                    if attempts[cand] >= 2:
                        rsf_sticky_obs += 0.35
                    excluded.add(cand)
            ep_hits["rsf_online"] += int(solved)

            # RSF Single-Episode Cold: at most one retry on rank 0.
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
                    pass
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

    best_fixed_name = max(
        [f"lam_{lam}" for lam in fixed_lambdas],
        key=lambda k: summary[k]["minimax_acc"],
    )
    best_fixed_minimax = summary[best_fixed_name]["minimax_acc"]
    rsf_minimax = summary["rsf_online"]["minimax_acc"]
    cold_minimax = summary["rsf_single_episode_cold"]["minimax_acc"]
    delta_pp_online = round(100.0 * (rsf_minimax - best_fixed_minimax), 3)
    delta_pp_cold = round(100.0 * (cold_minimax - best_fixed_minimax), 3)
    passed = delta_pp_online >= 2.0

    return {
        "primitive": "P1_RSF_DIETERICH_RUINA",
        "kill_gate": (
            "Beat best fixed-lambda on minimax (fresh vs sticky) "
            "by >= +2.0 pp with 0 regime label"
        ),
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
    """Evaluate Terzaghi-Biot pore-pressure scoring against Corona and degree.

    Compares adaptive probe selection maximizing ``Pf(v) - gamma * rdeg(v)``
    across ``gamma in {0.01, 0.05, 0.1, 0.25, 0.5, 1.0}`` against pure w=2
    corona count ``Pf(v)`` and pure residual degree ``rdeg(v)`` on the nogood
    hypergraph.

    Kill Gate:
        Must beat ``max(pure w=2 Corona, pure residual degree)`` early-kill
        AUC by >= +0.010.

    Args:
        n_nodes: Total number of hypergraph vertices.
        nodes: Ordered sequence of node names.
        node_to_layer: Mapping from node name to stack layer identifier.
        edges: Hyperedges as tuples of integer vertex indices.

    Returns:
        Dictionary with baseline metrics, gamma sweep results, AUC gain, and
        falsification verdict.
    """
    def run_adaptive(mode: str, gamma: float = 0.0) -> Dict[str, Any]:
        """Run greedy adaptive probing under the selected scoring mode.

        Args:
            mode: Scoring rule (``corona_pf_only``, ``rdeg_only``, or
                ``terzaghi_eff_stress``).
            gamma: Confining-stress weight used when ``mode`` is
                ``terzaghi_eff_stress``.

        Returns:
            Dictionary with ``n_probes``, ``free_kills``, and
            ``early_kill_auc``.

        Raises:
            ValueError: If ``mode`` is not one of the supported scoring modes.
        """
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
            best_sc = (-1e18, 0.0)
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

        auc = sum(c / max(1, active_n) for c in cum_kills) / max(
            1, len(cum_kills)
        )
        return {
            "n_probes": len(cum_kills),
            "free_kills": tot_kills,
            "early_kill_auc": round(auc, 6),
        }

    pure_corona = run_adaptive("corona_pf_only")
    pure_rdeg = run_adaptive("rdeg_only")
    sweep = {}
    best_tb: Dict[str, Any] = {}
    for g in (0.01, 0.05, 0.1, 0.25, 0.5, 1.0):
        res = run_adaptive("terzaghi_eff_stress", gamma=g)
        sweep[f"gamma_{g}"] = res
        if (
            not best_tb
            or res["early_kill_auc"] > best_tb["early_kill_auc"]
        ):
            best_tb = {"gamma": g, **res}

    best_base_auc = max(
        pure_corona["early_kill_auc"], pure_rdeg["early_kill_auc"]
    )
    gain_over_best_baseline = round(
        best_tb["early_kill_auc"] - best_base_auc, 6
    )
    passed = gain_over_best_baseline >= 0.010

    return {
        "primitive": "P2_GAS_PORE_TERZAGHI_BIOT",
        "owner_prior": "skeptical ('gas like bullshit')",
        "kill_gate": (
            "Beat max(pure w=2 Corona, pure residual degree) "
            "early_kill_auc by >= +0.010"
        ),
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
    """Evaluate Cook-Gordon cross-layer 1-bit airlock under injected FP noise.

    Injects 5%, 10%, and 20% spurious width-2/3 nogoods into the clean
    hypergraph and compares unconstrained global CDCL propagation against a
    weak-interface airlock that gates cross-layer kills behind a 1-bit check
    (95% spurious catch rate).

    Kill Gate:
        At 10% FP injection, cut false kills by >= 50% while retaining >= 80%
        of true kills.

    Args:
        n_nodes: Total number of hypergraph vertices.
        nodes: Ordered sequence of node names.
        node_to_layer: Mapping from node name to stack layer identifier.
        clean_edges: Ground-truth hyperedges as vertex-index tuples.
        seed: Base PRNG seed for spurious edge injection and probe orders.

    Returns:
        Dictionary containing the verdict and per-FP-rate true/false kill
        comparisons and seam check counts.
    """
    rng = random.Random(seed + 303)
    deg = [0] * n_nodes
    for e in clean_edges:
        for v in e:
            deg[v] += 1
    active = [v for v in range(n_nodes) if deg[v] > 0]
    layers_by_node = [node_to_layer[nodes[v]] for v in range(n_nodes)]

    def run_with_airlock(
        edges_in: Sequence[Tuple[int, ...]],
        spurious_flags: Sequence[bool],
        probe_order: Sequence[int],
        cook_gordon: bool,
        audit_catch_rate: float = 0.95,
        local_rng: random.Random = rng,
    ) -> Dict[str, int]:
        """Simulate unit propagation with or without cross-layer airlock.

        Args:
            edges_in: Combined clean and spurious hyperedges.
            spurious_flags: Boolean mask marking injected spurious edges.
            probe_order: Sequence of vertex indices to probe.
            cook_gordon: Whether to enable cross-layer 1-bit airlock gating.
            audit_catch_rate: Probability that an airlock check catches a
                spurious cross-layer edge.
            local_rng: PRNG used for stochastic audit catches.

        Returns:
            Dictionary with ``true_kills``, ``false_kills``,
            ``airlock_checks``, and ``airlock_catches``.
        """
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
                        is_cross = layers_by_node[u] != trig_layer
                        is_spur = spurious_flags[ei]
                        if cook_gordon and is_cross:
                            airlock_checks += 1
                            if is_spur and (
                                local_rng.random() < audit_catch_rate
                            ):
                                airlock_catches += 1
                                sat[ei] = True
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

    results_by_fp = {}
    for fp_rate in (0.05, 0.10, 0.20):
        n_fp = max(5, int(round(len(clean_edges) * fp_rate)))
        g_true: List[int] = []
        g_false: List[int] = []
        c_true: List[int] = []
        c_false: List[int] = []
        c_checks: List[int] = []
        c_catches: List[int] = []
        for trial in range(40):
            trng = random.Random(
                seed + 3000 + int(fp_rate * 1000) + trial
            )
            spur_edges = []
            for _ in range(n_fp):
                w = 2 if trng.random() < 0.7 else 3
                spur_edges.append(tuple(sorted(trng.sample(active, w))))
            all_e = list(clean_edges) + spur_edges
            spur_flags = [False] * len(clean_edges) + [True] * len(spur_edges)
            order = list(active)
            trng.shuffle(order)

            rg = run_with_airlock(
                all_e,
                spur_flags,
                order,
                cook_gordon=False,
                local_rng=random.Random(trial),
            )
            rc = run_with_airlock(
                all_e,
                spur_flags,
                order,
                cook_gordon=True,
                local_rng=random.Random(trial),
            )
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
        results_by_fp[f"fp_{int(fp_rate * 100)}pct"] = {
            "global_true_kills": round(mt_g, 3),
            "global_false_kills": round(mf_g, 3),
            "cook_gordon_true_kills": round(mt_c, 3),
            "cook_gordon_false_kills": round(mf_c, 3),
            "false_kill_reduction_frac": round(fp_reduction, 4),
            "true_kill_retention_frac": round(true_retention, 4),
            "mean_airlock_1bit_checks": round(statistics.mean(c_checks), 2),
            "mean_spurious_caught_at_seam": round(
                statistics.mean(c_catches), 2
            ),
        }

    r10 = results_by_fp["fp_10pct"]
    passed = (
        r10["false_kill_reduction_frac"] >= 0.50
        and r10["true_kill_retention_frac"] >= 0.80
    )
    return {
        "primitive": "P3_COOK_GORDON_MODULAR_AIRLOCK",
        "kill_gate": (
            "At 10% FP injection, cut false kills >= 50% "
            "while keeping >= 80% true kills"
        ),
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
    """Evaluate the k-core Corona max-primed-w=2 probe scheduler on one arm.

    Compares four probe-ordering policies on early-kill AUC and probes to 50%
    free kills: 40-trial random order, static max-degree hub, dynamic residual
    max-degree, and Corona max primed w=2 touches.

    Args:
        arm_label: Identifier for the hypergraph arm (e.g. ``A_canon_w3``).
        n_nodes: Total number of hypergraph vertices.
        nodes: Ordered sequence of node names.
        node_to_layer: Mapping from node name to stack layer identifier.
        edges: Hyperedges as tuples of integer vertex indices.
        seed: Base PRNG seed for random baseline permutations.

    Returns:
        Dictionary containing summary metrics for each scheduler and boolean
        dominance flags for Corona over random, static hub, and dynamic degree.
    """
    rng = random.Random(seed + 404)
    deg = [0] * n_nodes
    for e in edges:
        for v in e:
            deg[v] += 1
    active = [v for v in range(n_nodes) if deg[v] > 0]
    static_hub_order = sorted(active, key=lambda v: (-deg[v], v))

    # 1. Random order baseline (40 trials).
    rand_aucs: List[float] = []
    rand_kills: List[int] = []
    rand_p50: List[int] = []
    for _ in range(40):
        perm = list(active)
        rng.shuffle(perm)
        r = nh.simulate_cdcl_unit_prop_cascade(
            n_nodes, nodes, node_to_layer, edges, perm
        )
        rand_aucs.append(r["early_kill_auc"])
        rand_kills.append(r["n_free_kills"])
        half = 0.5 * max(1, r["n_free_kills"])
        p50 = next(
            (i + 1 for i, c in enumerate(r["cum_kills_curve"]) if c >= half),
            r["n_probes"],
        )
        rand_p50.append(p50)

    # 2. Static Max-Degree Hub baseline.
    r_hub = nh.simulate_cdcl_unit_prop_cascade(
        n_nodes, nodes, node_to_layer, edges, static_hub_order
    )
    half_h = 0.5 * max(1, r_hub["n_free_kills"])
    hub_p50 = next(
        (i + 1 for i, c in enumerate(r_hub["cum_kills_curve"]) if c >= half_h),
        r_hub["n_probes"],
    )

    # 3. Adaptive schedulers: Dynamic Residual Max-Degree vs Corona w=2.
    def run_adaptive(mode: str) -> Dict[str, Any]:
        """Run adaptive CDCL probe scheduling under the requested policy.

        Args:
            mode: Scheduler mode (``corona_w2`` or ``dyn_rdeg``).

        Returns:
            Dictionary with ``n_probes``, ``free_kills``, ``early_kill_auc``,
            and ``probes_to_50pct``.

        Raises:
            ValueError: If ``mode`` is not ``corona_w2`` or ``dyn_rdeg``.
        """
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

        auc = sum(c / max(1, len(active)) for c in cum_kills) / max(
            1, len(cum_kills)
        )
        half = 0.5 * max(1, tot_kills)
        p50 = next(
            (i + 1 for i, c in enumerate(cum_kills) if c >= half),
            len(cum_kills),
        )
        return {
            "n_probes": len(cum_kills),
            "free_kills": tot_kills,
            "early_kill_auc": round(auc, 6),
            "probes_to_50pct": p50,
        }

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
    """Evaluate unfilled H1 hollow triangles on chronological EXP9 holdout.

    Builds the simplicial 1-skeleton and filled 2-simplices strictly from
    Pre-EXP9 hyperedges, identifies hollow 3-cycles (all three boundary edges
    present, 2-simplex absent), and tests whether they predict strictly novel
    3-way triples in unseen EXP9 hyperedges better than random unpopped triples
    and degree-stratified permutation nulls (200 draws).

    Kill Gate:
        Hollow H1 hit rate must exceed random unpopped triples AND beat the
        degree-stratified null (p < 0.05) and top-100 degree-product baseline.

    Args:
        n_nodes: Total number of hypergraph vertices.
        nodes: Ordered sequence of node names.
        pre_edges: Training hyperedges collected before EXP9.
        future_edges: Chronological holdout hyperedges from EXP9.
        seed: Base PRNG seed for degree-stratified null permutations.

    Returns:
        Dictionary containing hit counts, rates, lift over random, top-100
        comparisons, permutation z/p statistics, and falsification verdict.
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
        edge_len = len(e)
        for a in range(edge_len):
            for b in range(a + 1, edge_len):
                pre_pair_cnt[(e[a], e[b])] += 1
                if edge_len >= 3:
                    for c in range(b + 1, edge_len):
                        pre_triples.add((e[a], e[b], e[c]))

    # Strictly novel future EXP9 triples absent from pre_triples.
    exp9_novel_triples: Set[Tuple[int, int, int]] = set()
    for e in future_edges:
        edge_len = len(e)
        if edge_len >= 3:
            for a in range(edge_len):
                for b in range(a + 1, edge_len):
                    for c in range(b + 1, edge_len):
                        tri = (e[a], e[b], e[c])
                        if tri not in pre_triples:
                            exp9_novel_triples.add(tri)

    active = [v for v in range(n_nodes) if pre_deg[v] > 0]
    all_unpopped: List[Tuple[int, int, int]] = []
    hollow_h1: List[Tuple[int, Tuple[int, int, int]]] = []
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

    # Sort hollow H1 cycles by strongest minimum boundary edge weight first.
    hollow_h1.sort(key=lambda x: (-x[0], x[1]))
    hollow_set = [tri for _, tri in hollow_h1]
    hollow_hits = sum(1 for tri in hollow_set if tri in exp9_novel_triples)
    hollow_rate = hollow_hits / max(1, len(hollow_set))

    all_hits = sum(1 for tri in all_unpopped if tri in exp9_novel_triples)
    all_rate = all_hits / max(1, len(all_unpopped))

    # Degree-product matched baseline over all unpopped triples.
    by_deg_prod = sorted(
        all_unpopped,
        key=lambda t: (-(pre_deg[t[0]] * pre_deg[t[1]] * pre_deg[t[2]]), t),
    )
    k_match = len(hollow_set)
    deg_top_k_hits = sum(
        1 for tri in by_deg_prod[:k_match] if tri in exp9_novel_triples
    )
    deg_top_k_rate = deg_top_k_hits / max(1, k_match)

    top100_h1_hits = sum(
        1 for tri in hollow_set[:100] if tri in exp9_novel_triples
    )
    top100_deg_hits = sum(
        1 for tri in by_deg_prod[:100] if tri in exp9_novel_triples
    )

    def deg_bin(t: Tuple[int, int, int]) -> int:
        """Assign a vertex triple to one of 10 degree-sum strata.

        Args:
            t: 3-tuple of vertex indices.

        Returns:
            Stratum index in ``0..9``.
        """
        s = pre_deg[t[0]] + pre_deg[t[1]] + pre_deg[t[2]]
        return min(9, s // 40)

    pool_by_bin: Dict[int, List[Tuple[int, int, int]]] = (
        collections.defaultdict(list)
    )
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
    z_deg_matched = (
        (hollow_hits - perm_mean) / perm_sd if perm_sd > 1e-12 else 0.0
    )
    p_deg_matched = (
        1 + sum(1 for x in perm_hits if x >= hollow_hits)
    ) / (len(perm_hits) + 1)

    beats_all = hollow_rate > all_rate
    beats_deg_matched = (
        hollow_hits > perm_mean
        and p_deg_matched < 0.05
        and top100_h1_hits > top100_deg_hits
    )
    return {
        "primitive": "P5_H1_HOMOLOGY_UNFILLED_CYCLES",
        "kill_gate": (
            "Unfilled Pre-EXP9 H1 cycles predict unseen EXP9 3-way seams "
            "better than random AND degree-matched triples (p<0.05)"
        ),
        "verdict": "SURVIVED" if (beats_all and beats_deg_matched) else (
            "FALSIFIED"
        ),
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
# P6: SPERNER ANTICHAIN COMPRESSION + FLAT-MAP TANGENT SHEAR FAULT TEST
# ===========================================================================
def eval_p6_sperner_and_shear_faults(
    n_nodes: int,
    nodes: Sequence[str],
    node_to_layer: Dict[str, str],
    edges: Sequence[Tuple[int, ...]],
    n_nulls: int = 100,
    seed: int = 20261219,
) -> Dict[str, Any]:
    """Evaluate Sperner antichain compression (P6A) and flat-map shear (P6B).

    Part 6A removes every hyperedge strictly subsumed by a smaller nogood and
    verifies exact unit-propagation kill retention across 30 random orders.
    Part 6B embeds active vertices into a 2D PCA flat map from row-normalized
    node-hyperedge incidence vectors and tests whether cosine shear distortion
    concentrates along inter-layer pairs versus intra-layer pairs compared to
    exact degree- and width-preserving rewired null hypergraphs.

    Args:
        n_nodes: Total number of hypergraph vertices.
        nodes: Ordered sequence of node names.
        node_to_layer: Mapping from node name to stack layer identifier.
        edges: Hyperedges as tuples of integer vertex indices.
        n_nulls: Number of exact degree-/width-preserving rewired nulls.
        seed: Base PRNG seed for retention permutations and null rewiring.

    Returns:
        Dictionary containing both P6A (Sperner antichain) and P6B (flat-map
        shear fault) metrics, null statistics, and verdicts.
    """
    rng = random.Random(seed + 606)

    # --- Part 6A: Exact Sperner Antichain (Minimal Non-Subsumed Nogoods) ---
    uniq_sets = sorted(
        {frozenset(e) for e in edges}, key=lambda s: (len(s), sorted(s))
    )
    minimal_core: List[Tuple[int, ...]] = []
    minimal_fsets: List[frozenset] = []
    for fs in uniq_sets:
        if any(m_fs.issubset(fs) for m_fs in minimal_fsets):
            continue
        minimal_fsets.append(fs)
        minimal_core.append(tuple(sorted(fs)))

    compression_ratio = len(edges) / max(1, len(minimal_core))
    deg = [0] * n_nodes
    for e in edges:
        for v in e:
            deg[v] += 1
    active = [v for v in range(n_nodes) if deg[v] > 0]
    full_kills: List[int] = []
    core_kills: List[int] = []
    for _ in range(30):
        perm = list(active)
        rng.shuffle(perm)
        rf = nh.simulate_cdcl_unit_prop_cascade(
            n_nodes, nodes, node_to_layer, edges, perm
        )
        rc = nh.simulate_cdcl_unit_prop_cascade(
            n_nodes, nodes, node_to_layer, minimal_core, perm
        )
        full_kills.append(rf["n_free_kills"])
        core_kills.append(rc["n_free_kills"])
    core_retention = statistics.mean(core_kills) / max(
        1e-9, statistics.mean(full_kills)
    )

    # --- Part 6B: Flat-Map vs High-D Tangent Shear Fault Test ---
    def compute_shear_metrics(
        h_edges: Sequence[Tuple[int, ...]],
    ) -> Dict[str, float]:
        """Compute 2D PCA flat-map variance and intra-/inter-layer shear.

        Args:
            h_edges: Hyperedge list for which incidence SVD shear is measured.

        Returns:
            Dictionary with ``flat2_var_explained``, intra-/inter-layer mean
            shear, inter-minus-intra contrast, and high-D cosine means.
        """
        m = len(h_edges)
        inc_mat = np.zeros((n_nodes, m), dtype=np.float64)
        for ei, e in enumerate(h_edges):
            for v in e:
                inc_mat[v, ei] = 1.0
        norms = np.linalg.norm(inc_mat, axis=1, keepdims=True)
        valid = norms[:, 0] > 0
        m_unit = np.zeros_like(inc_mat)
        m_unit[valid] = inc_mat[valid] / norms[valid]
        cos_high = m_unit @ m_unit.T

        # Global 2D flat map via top-2 left singular vectors.
        x_centered = m_unit - m_unit.mean(axis=0, keepdims=True)
        u_mat, s_vals, _ = np.linalg.svd(x_centered, full_matrices=False)
        flat2 = u_mat[:, :2] * s_vals[:2]
        fnorms = np.linalg.norm(flat2, axis=1, keepdims=True)
        flat2_u = np.zeros_like(flat2)
        fok = fnorms[:, 0] > 1e-12
        flat2_u[fok] = flat2[fok] / fnorms[fok]
        cos_flat = flat2_u @ flat2_u.T

        tot_var = float(np.sum(s_vals ** 2))
        flat2_var_frac = float(np.sum(s_vals[:2] ** 2) / max(1e-12, tot_var))

        intra_shear: List[float] = []
        inter_shear: List[float] = []
        intra_cos_hi: List[float] = []
        inter_cos_hi: List[float] = []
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
            "mean_intra_cos_hi": (
                float(np.mean(intra_cos_hi)) if intra_cos_hi else 0.0
            ),
            "mean_inter_cos_hi": (
                float(np.mean(inter_cos_hi)) if inter_cos_hi else 0.0
            ),
        }

    real_sh = compute_shear_metrics(edges)
    null_contrasts: List[float] = []
    null_flatvars: List[float] = []
    for _ in range(n_nulls):
        rw = nh.rewire_hypergraph_exact(
            n_nodes, edges, rng, swaps_per_incidence=10
        )
        sh_n = compute_shear_metrics(rw)
        null_contrasts.append(sh_n["shear_contrast_inter_minus_intra"])
        null_flatvars.append(sh_n["flat2_var_explained"])

    mu_c = statistics.mean(null_contrasts)
    sd_c = statistics.pstdev(null_contrasts)
    real_contrast = real_sh["shear_contrast_inter_minus_intra"]
    z_contrast = (real_contrast - mu_c) / sd_c if sd_c > 1e-12 else 0.0
    p_contrast = (
        1 + sum(1 for x in null_contrasts if x >= real_contrast)
    ) / (len(null_contrasts) + 1)

    mu_fv = statistics.mean(null_flatvars)
    sd_fv = statistics.pstdev(null_flatvars)
    z_fv = (
        (real_sh["flat2_var_explained"] - mu_fv) / sd_fv
        if sd_fv > 1e-12
        else 0.0
    )

    sperner_pass = (compression_ratio >= 2.0) and (core_retention >= 0.99)
    shear_pass = (real_contrast > mu_c) and (p_contrast < 0.05)

    return {
        "primitive_6a": "P6A_SPERNER_MINIMAL_ANTICHAIN_CORE",
        "sperner_verdict": "SURVIVED" if sperner_pass else "FALSIFIED",
        "n_edges_original": len(edges),
        "n_edges_minimal_antichain": len(minimal_core),
        "compression_ratio": round(compression_ratio, 3),
        "exact_unit_prop_retention": round(core_retention, 6),
        "primitive_6b": "P6B_OWNER_TANGENT_FLATMAP_SHEAR_FAULTS",
        "owner_prediction": (
            "the tangent line to flat map will be like sheer faults"
        ),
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
    """Evaluate adaptive Deborah-number throttling vs static queue caps.

    Simulates 600 ticks with periodic 3x proposal bursts under two verifier
    latency regimes: stationary (3 ticks) and non-stationary latency spikes
    (3 -> 16 ticks). Compares unthrottled dispatch, static max-inflight caps
    (6 and 12), and adaptive Deborah-number admission control.

    Kill Gate:
        Beat both constant max-inflight caps (cap=6, cap=12) on false
        reconciliations under non-stationary latency spikes.

    Args:
        seed: Base PRNG seed (retained for uniform primitive interface).

    Returns:
        Dictionary containing regime results, mechanism note, and verdict.
    """
    _ = seed
    n_ticks = 600

    def sim(regime: str, policy: str) -> Dict[str, Any]:
        """Simulate verifier admission and backlog drainage for one policy.

        Args:
            regime: Latency regime (``stationary`` or
                ``nonstationary_spike``).
            policy: Admission controller (``unthrottled``, ``cap_6``,
                ``cap_12``, or ``deborah_adaptive``).

        Returns:
            Dictionary with ``verified``, ``false_reconciles``, and
            ``throttled`` counts.
        """
        inflight: List[int] = []
        verified = 0
        false_reconciles = 0
        throttled = 0
        tau_ema = 3.0
        max_safe_latency_backlog = 8

        for t in range(n_ticks):
            burst = 60 <= (t % 120) < 85
            arrivals = 3 if burst else 1
            if regime == "stationary":
                tau_now = 3
            else:
                tau_now = 16 if (50 <= (t % 120) < 95) else 3

            # Advance verifier (parallel capacity = 2 audits/tick).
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

            # Admit proposals under the active policy.
            for _ in range(arrivals):
                admit = True
                if policy == "unthrottled":
                    admit = True
                elif policy == "cap_6":
                    admit = len(inflight) < 6
                elif policy == "cap_12":
                    admit = len(inflight) < 12
                elif policy == "deborah_adaptive":
                    # Instantaneous Deborah ratio: queue drain / safe horizon.
                    de_now = (
                        (len(inflight) + 1) * tau_ema / 2.0
                    ) / float(max_safe_latency_backlog)
                    admit = de_now <= 1.0
                if admit:
                    est_wait = (len(inflight) * tau_now) / 2.0
                    if est_wait > max_safe_latency_backlog:
                        false_reconciles += 1
                    inflight.append(tau_now)
                else:
                    throttled += 1
        return {
            "verified": verified,
            "false_reconciles": false_reconciles,
            "throttled": throttled,
        }

    policies = ("unthrottled", "cap_6", "cap_12", "deborah_adaptive")
    res = {
        reg: {pol: sim(reg, pol) for pol in policies}
        for reg in ("stationary", "nonstationary_spike")
    }

    ns = res["nonstationary_spike"]
    deb = ns["deborah_adaptive"]
    c6 = ns["cap_6"]
    c12 = ns["cap_12"]
    beats_caps = (
        deb["false_reconciles"] < c6["false_reconciles"]
        and deb["false_reconciles"] < c12["false_reconciles"]
    )
    return {
        "primitive": "P7_DEBORAH_GAS_THROTTLE",
        "owner_prior": "skeptical ('gas like bullshit')",
        "kill_gate": (
            "Beat trivial constant max-inflight caps (cap=6, cap=12) on "
            "false reconciliations under non-stationary latency spikes"
        ),
        "verdict": "SURVIVED" if beats_caps else "FALSIFIED",
        "note": (
            "In stationary latency, Deborah reduces identically to a "
            "constant queue cap; only non-stationary verifier latency "
            "distinguishes adaptive Little's-Law/Deborah throttling from "
            "a fixed cap."
        ),
        "results": res,
    }


def main() -> None:
    """Run the full 8-primitive falsification suite and emit evidence JSONs.

    Parses CLI arguments, loads the thesis-clean nogood corpus via
    ``nogood_hypergraph_slip``, freezes ``PREREGISTRATION.json`` (mode 0444),
    runs P1 through P7, writes ``geomech_topo_primitives_results.json`` and
    ``SHA256SUMS.txt`` inside ``--out-dir``, and prints a JSON summary.
    """
    ap = argparse.ArgumentParser(
        description="Run PVFT-GEOMECH-TOPO-PRIMITIVES-01 falsification suite."
    )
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
    rich_pre = [
        r for r in records if r["rich"] and r["tier"] != "mtd2x2_exp9"
    ]
    rich_exp9 = [
        r for r in records if r["rich"] and r["tier"] == "mtd2x2_exp9"
    ]

    # Freeze Stage-0 preregistration (0444) before executing primitives.
    prereg = {
        "schema_version": "pvft-geomech-topo-primitives-prereg/v1",
        "experiment_id": "PVFT-GEOMECH-TOPO-PRIMITIVES-01",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "owner_prospective_prior": {
            "gas_primitives": (
                "skeptical ('monkey think gas like bullshit lol we should "
                "test everywhere')"
            ),
            "tangent_to_flat_map": (
                "predicts 'the tangent line to flat map will be like "
                "sheer faults'"
            ),
            "directive": (
                "assume nothing test everything plausible; log it all"
            ),
        },
        "corpus_thesis_clean": {
            "total_records": len(records),
            "rich_all": len(rich_all),
            "rich_pre_exp9": len(rich_pre),
            "rich_exp9_holdout": len(rich_exp9),
            "excluded_thesis_isolated_count": (
                corpus_meta["excluded_thesis_isolated_count"]
            ),
        },
        "source_pins": corpus_meta["source_pins"],
        "seed": args.seed,
    }
    prereg_p = out_dir / "PREREGISTRATION.json"
    if prereg_p.exists():
        os.chmod(prereg_p, 0o644)
    prereg_p.write_text(
        json.dumps(prereg, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.chmod(prereg_p, 0o444)

    a_nodes, a_layers, a_edges_all = nh.build_hypergraph_canonical(rich_all)
    _, _, a_edges_pre = nh.build_hypergraph_canonical(rich_pre)
    _, _, a_edges_exp9 = nh.build_hypergraph_canonical(rich_exp9)
    b_nodes, b_layers, b_edges_all = nh.build_hypergraph_unsupervised(
        rich_all, max_vocab=120, min_df=5, max_df_frac=0.35
    )

    a_w2 = [e for e in a_edges_all if len(e) >= 2]
    a_w3 = [e for e in a_edges_all if len(e) >= 3]
    b_w3 = [e for e in b_edges_all if len(e) >= 3]

    p1 = eval_p1_rsf_noisy_oracle(seed=args.seed)
    p2 = eval_p2_gas_pore_pressure(len(a_nodes), a_nodes, a_layers, a_w3)
    p3 = eval_p3_cook_gordon_airlock(
        len(a_nodes), a_nodes, a_layers, a_w2, seed=args.seed
    )
    p4_a2 = eval_p4_corona_scheduler(
        "A_canon_w2", len(a_nodes), a_nodes, a_layers, a_w2, seed=args.seed
    )
    p4_a3 = eval_p4_corona_scheduler(
        "A_canon_w3", len(a_nodes), a_nodes, a_layers, a_w3, seed=args.seed
    )
    p4_b3 = eval_p4_corona_scheduler(
        "B_unsup_w3", len(b_nodes), b_nodes, b_layers, b_w3, seed=args.seed
    )
    p4_passed = (
        p4_a3["corona_beats_static_hub"]
        and p4_b3["corona_beats_static_hub"]
        and p4_a3["corona_beats_random"]
        and p4_b3["corona_beats_random"]
    )
    p4 = {
        "primitive": "P4_CORONA_MAX_W2_SCHEDULER",
        "kill_gate": (
            "Beat BOTH Random AND Static Max-Degree Hub on early_kill_auc "
            "across BOTH A_canon_w3 & B_unsup_w3"
        ),
        "verdict": "SURVIVED" if p4_passed else "FALSIFIED",
        "arms": {
            "A_canon_w2": p4_a2,
            "A_canon_w3": p4_a3,
            "B_unsup_w3": p4_b3,
        },
    }
    p5 = eval_p5_h1_homology_holdout(
        len(a_nodes), a_nodes, a_edges_pre, a_edges_exp9, seed=args.seed
    )
    p6 = eval_p6_sperner_and_shear_faults(
        len(a_nodes), a_nodes, a_layers, a_w2, n_nulls=100, seed=args.seed
    )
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
    res_p.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    sums = [
        f"{sha256_file(out_dir / fn)}  {fn}"
        for fn in (
            "PREREGISTRATION.json",
            "geomech_topo_primitives_results.json",
        )
    ]
    (out_dir / "SHA256SUMS.txt").write_text(
        "\n".join(sums) + "\n", encoding="utf-8"
    )

    print(
        json.dumps(
            {
                "status": "COMPLETE",
                "elapsed_s": report["elapsed_s"],
                "scorecard": scorecard,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
