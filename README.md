# Atlas Geomechanics, Topology & Order-Theory Primitives Falsification Suite (`atlas-geomech-topo-primitives`)

`SPDX-License-Identifier: LicenseRef-MITNC-1.0` · `certifies_zero_unknowns: false`

Pre-registered, M28-honest empirical falsification gauntlet (`PVFT-GEOMECH-TOPO-PRIMITIVES-01`) testing **8 candidate computational primitives** borrowed from geomechanics, magma/gas rheology, materials science, algebraic topology, percolation physics, and order theory directly against simpler baselines and `R = 100` exact degree- & width-preserving rewired nulls on the **`669`-record thesis-clean Atlas nogood hypergraph** (`Atlas3DSS/atlas-nogood-hypergraph`, `0` blind positive metrics).

Prospective owner prior frozen in [evidence/PREREGISTRATION.json](evidence/PREREGISTRATION.json) *before* execution: skeptical of gas/fluid metaphors, predicted flat-map tangent shear concentrates like shear faults, directive *"assume nothing, test everything plausible, log it all."*

## 1. Exact 8-Primitive Scorecard (**4 SURVIVED · 4 FALSIFIED**)

| ID | Candidate Primitive (Upstream Math) | Pre-Registered Kill Gate | Measured Result | Verdict |
|---|---|---|---|---|
| **P6A** | **Sperner Minimal Antichain Core** (Birkhoff 1940 / Duquenne–Guigues 1986) | `>= 2×` compression with `>= 99%` exact unit-prop retention | **`575 -> 111` irreducible clauses (`5.18×` compression)**, **`100.0%` (`1.0000`) exact unit-prop retention** across 30 random orders. Usable as `<0.1 ms` CPU gate before launching `2×2` Mirror Twin Darkly. | **SURVIVED** |
| **P4** | **$k$-Core Corona `max w=2` Scheduler** (Dorogovtsev–Goltsev–Mendes 2006) | Beat *both* Random and Static Max-Degree Hub on early-kill AUC across `A_canon_w3` & `B_unsup_w3` | **Unsup `B` (`w>=3`):** Corona `AUC = 0.2806` (`17` probes to 50%) vs Dynamic Deg `0.1965` (`42`), Static Hub `0.1621` (`47`), Random `0.0912` (`60.4`) = **`2.76×` fewer probes than Static Hub, `3.55×` fewer than Random**. **Canon `A` (`w>=3`):** `0.4948` beats Dynamic `0.4857`, Static `0.4484`, Random `0.1949`. | **SURVIVED** |
| **P3** | **Cook–Gordon Cross-Layer 1-Bit Airlock** (Cook & Gordon 1964) | At `10%` injected FP nogoods, cut false kills `>= 50%` while keeping `>= 80%` true kills | At `10%` FP: false kills **`15.10 -> 4.55` (`-69.9%`)** while true kills *rose* **`12.00 -> 17.50` (`145.8%`)** (blunting fake cross-layer cracks prevents premature node nuking). Holds at `5%` (`-75.4%` FP, `120.0%` TP) & `20%` (`-62.3%` FP, `149.7%` TP). | **SURVIVED** |
| **P7** | **Deborah Adaptive Throttle** ($\text{De}=\tau_{\text{verify}}/\tau_{\text{propose}}$, Sparks 1978 / Little's Law) | Beat constant caps (`cap=6`, `cap=12`) on false reconciles under non-stationary latency spikes | Stationary: identical to `cap=6` (`0` false, `398` verified). Non-stationary spike (`3 -> 16` ticks): **`0` false reconciles & `238` verified** vs `cap=6` (`50` false, `190` verified) and `cap=12` (`137` false, `139` verified). Mechanically reduces to adaptive Little's Law, not gas physics. | **SURVIVED** |
| **P2** | **Terzaghi–Biot Pore Pressure** ($\sigma_{\text{eff}} = P_f - \gamma d$, Terzaghi 1925) | Beat `max(Corona w=2, residual deg)` early-kill AUC by `>= +0.010` | **Worse across every $\gamma \in [0.01, 1.0]$:** best `0.3650` vs pure Corona `0.4948` (`-0.130` AUC). Pure `Corona w=2` strictly dominates; gas/pore term is dead weight. | **FALSIFIED** |
| **P5** | **Persistent $H_1$ Unfilled-Cycle Finder** (Chronological `Pre-EXP9 523 -> EXP9 87`) | Beat random & degree-stratified null (`p < 0.05`) predicting unseen `EXP9` 3-way seams | `3,169` hollow Pre-EXP9 triangles hit `127` novel EXP9 triples (`4.01%`) vs random `4.16%` (`lift = 0.964×`) and degree-stratified null `133.8 ± 9.1` (`z = -0.75, p = 0.801`). New campaigns open genuinely new boundary seams rather than filling old triangles. | **FALSIFIED** |
| **P1** | **Dieterich–Ruina RSF Online Stickiness** (Dieterich 1979 / Ruina 1983) | Beat best fixed-$\lambda$ on **minimax** (fresh vs sticky) by `>= +2.0 pp` | Beat fixed `λ=1.0` on *mean* accuracy (`65.15%` vs `62.22%`, `+2.93 pp`, fresh `68.87%`), **failed minimax kill gate**: exploration cost `-0.35 pp` on sticky (`61.43%` vs `61.78%`, `Δ = -0.352 pp`). | **FALSIFIED** |
| **P6B** | **Flat-Map Inter-Layer Shear Faults** (Owner prospective prediction) | Inter-layer shear exceeds intra-layer shear vs `R=100` exact rewired nulls (`p < 0.05`) | 2D flat map loses `88.7%` variance (`flat2_var = 11.28%`, `z = +21.39` vs null `7.65%`) with severe shear (`~0.61`) everywhere — **both inside (`0.619`) and across (`0.609`) layers** (inter−intra contrast `-0.0097` vs null `+0.0248 ± 0.0299`, `z = -1.15, p = 0.822`). | **FALSIFIED** |

## 2. Operational Takeaways (What Ships Into Atlas Tooling)

1. **Pre-MTD2x2 Birkhoff/Sperner Gate (`P6A`):** Before spending tokens/GPUs on a `2×2` Mirror Twin Darkly array, test the candidate against the **`111` minimal antichain roots** (`5.18×` compressed, `100%` exact implication retention). Skip already-entailed dead designs at zero cost.
2. **Corona Knee Trigger (`P4`):** Rank next 1-bit probes by **`max primed w=2` corona touches** — cuts probes-to-50%-pruned by **`2.5×–3.5×`** over hub-first and random selection.
3. **Cook–Gordon Cross-Layer Airlock (`P3`):** Propagate `w=2 -> 1` freely inside a stack layer; gate cross-layer propagation behind a 1-bit `S=0` check (`-70%` false kills, `+46%` true kills under `10%` noise).
4. **Adaptive Little's-Law / Deborah Swarm Limiter (`P7`):** Gate proposal admission on moving `tau_verify / tau_propose` when verifier latency is non-stationary (`0` false reconciliations vs `50–137` for static queue caps).
5. **Retired to Nogood Bank:** Terzaghi pore-pressure weighting (`P2`), unfilled $H_1$ triangle extrapolation across campaigns (`P5`), RSF minimax claim (`P1`), and inter-layer-only flat-map shear concentration (`P6B`).

## 3. Reproduce & Verify Locally

```bash
python3 -B -m unittest discover -s tests -p 'test_*.py' -v
sha256sum -c SHA256SUMS.txt
```
