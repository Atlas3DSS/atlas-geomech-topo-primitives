# Atlas Geomechanics, Topology & Order-Theory Primitives Falsification Suite (`atlas-geomech-topo-primitives`)

`SPDX-License-Identifier: LicenseRef-MITNC-1.0` · `certifies_zero_unknowns: false`

## Overview (Plain-English Summary)

- **Who:** Atlas 3D Support Solutions (`Atlas3DSS`), evaluating candidate heuristics for internal constraint-propagation, search-scheduling, and verification-throttling tooling.
- **What:** Pre-registered, M28-honest empirical falsification gauntlet (`PVFT-GEOMECH-TOPO-PRIMITIVES-01`) testing **8 candidate computational primitives** borrowed from geomechanics, magma/gas rheology, materials science, algebraic topology, percolation physics, and order theory directly against simpler baselines and `R = 100` exact degree- and width-preserving rewired nulls. Outcome: **4 SURVIVED** (`P6A`, `P4`, `P3`, `P7`) and **4 FALSIFIED** (`P2`, `P5`, `P1`, `P6B`).
- **Where:** Single-module Python suite ([`geomech_topo_primitives.py`](geomech_topo_primitives.py)), unit tests ([`tests/test_geomech_topo_primitives.py`](tests/test_geomech_topo_primitives.py)), and frozen JSON evidence ([`evidence/PREREGISTRATION.json`](evidence/PREREGISTRATION.json), [`evidence/geomech_topo_primitives_results.json`](evidence/geomech_topo_primitives_results.json)), coupled with the sibling hypergraph loader repository (`Atlas3DSS/atlas-nogood-hypergraph`).
- **When:** Pre-registered and executed `2026-12-19T23:31:02Z` (`seed = 20261219`). The prospective owner prior—skeptical of gas/fluid metaphors, predicting flat-map tangent shear concentrates like shear faults, with directive *"assume nothing, test everything plausible, log it all"*—was frozen in [`evidence/PREREGISTRATION.json`](evidence/PREREGISTRATION.json) before execution.
- **Why:** Separate primitives that beat simpler baselines on pre-registered kill gates from redundant physics metaphors before shipping anything into production Atlas tooling.
- **What-Not (Explicit Limits & Non-Claims):**
  - `certifies_zero_unknowns: false`: passing a kill gate here does not certify soundness or generalization outside the tested corpus and simulators.
  - Does not validate physical geomechanics or volcanic rheology: `P7` survives strictly because it reduces to adaptive Little's Law under non-stationary latency, not gas physics.
  - `P1` and `P7` are synthetic discrete-time simulations, and `P3` injects synthetic width-2/3 false positives onto the real hypergraph; results hold only for the stated noise and latency models.
  - Raw upstream nogood source files (`669` records) are SHA-256 pinned in [`evidence/PREREGISTRATION.json`](evidence/PREREGISTRATION.json) and are not redistributed in this public repository.

## Engineering Specification

### Target System & Hardware

- **Compute:** CPU-only; no GPU required. Reference full-suite run completed in `4.77 s` wall clock (`elapsed_s` in [`evidence/geomech_topo_primitives_results.json`](evidence/geomech_topo_primitives_results.json)).
- **Runtime:** Python `>= 3.10` (verified on Python `3.12.3`, Linux `x86_64`).
- **Dependencies:** `numpy>=1.24,<3` (verified on `numpy 2.4.3`; declared in [`pyproject.toml`](pyproject.toml) and [`requirements.txt`](requirements.txt)) plus sibling checkout `../atlas-nogood-hypergraph` providing `nogood_hypergraph_slip`.

### Data Provenance & Known Limitations

- **Hypergraph Corpus (`P2`, `P3`, `P4`, `P5`, `P6A`, `P6B`):** Built from the **`669`-record thesis-clean Atlas nogood hypergraph** (`Atlas3DSS/atlas-nogood-hypergraph`, `0` blind positive metrics; `5` thesis-isolated records excluded). Of those `669` records, `610` are rich records split chronologically into `523` Pre-EXP9 records and `87` unseen EXP9 holdout records. All 12 upstream JSON source files are pinned by SHA-256 in [`evidence/PREREGISTRATION.json`](evidence/PREREGISTRATION.json).
- **Synthetic & Injected-Noise Benchmarks (`P1`, `P3`, `P7`):**
  - `P1` evaluates 18 synthetic `(beta, rho, err_mode)` noisy-oracle regimes (`600` episodes each, `6` candidates, `5`-check budget, `alpha = 0` false-accept rate).
  - `P3` injects `5%`, `10%`, and `20%` random width-2/3 spurious edges (`40` trials per rate) onto the real canonical `w >= 2` hypergraph with a `95%` 1-bit cross-layer audit catch rate.
  - `P7` simulates `600` discrete ticks with periodic `3x` arrival bursts, `2` audits/tick parallel capacity, and either constant (`3` ticks) or spiky (`3 -> 16` ticks) verifier latency.
- **Known Limitations:**
  - Full end-to-end regeneration of [`evidence/geomech_topo_primitives_results.json`](evidence/geomech_topo_primitives_results.json) requires local access to the 12 SHA-256-pinned nogood corpus and MTD run directories (`--repo-root`, `--mtd-runs-root`).
  - Unit tests (`tests/`), `P1`/`P7` deterministic checks, synthetic `P5`/`P6` tests, and `SHA256SUMS.txt` verification run offline without the private corpus once `atlas-nogood-hypergraph` is cloned alongside this repo.

### How to Install & Reproduce

```bash
# 1. Clone both repositories into the same parent directory
git clone https://github.com/Atlas3DSS/atlas-nogood-hypergraph.git
git clone https://github.com/Atlas3DSS/atlas-geomech-topo-primitives.git
cd atlas-geomech-topo-primitives

# 2. Create a Python >= 3.10 virtual environment and install dependencies
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt

# 3. Run unit tests and verify SHA-256 artifact checksums
python3 -B -m unittest discover -s tests -p 'test_*.py' -v
sha256sum -c SHA256SUMS.txt
```

To re-run the full corpus falsification gauntlet against a local copy of the pinned nogood corpus (writing to a separate output directory so frozen evidence is not overwritten):

```bash
python3 geomech_topo_primitives.py \
  --repo-root /path/to/nogood-corpus-root \
  --mtd-runs-root /path/to/mtd_runs \
  --out-dir ./evidence_repro \
  --seed 20261219
```

## Detailed Evidence & Technical Reference

<details>
<summary><strong>1. Exact 8-Primitive Scorecard (4 SURVIVED · 4 FALSIFIED)</strong></summary>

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

</details>

<details>
<summary><strong>2. Operational Takeaways (What Ships Into Atlas Tooling)</strong></summary>

1. **Pre-MTD2x2 Birkhoff/Sperner Gate (`P6A`):** Before spending tokens/GPUs on a `2×2` Mirror Twin Darkly array, test the candidate against the **`111` minimal antichain roots** (`5.18×` compressed, `100%` exact implication retention). Skip already-entailed dead designs at zero cost.
2. **Corona Knee Trigger (`P4`):** Rank next 1-bit probes by **`max primed w=2` corona touches** — cuts probes-to-50%-pruned by **`2.5×–3.5×`** over hub-first and random selection.
3. **Cook–Gordon Cross-Layer Airlock (`P3`):** Propagate `w=2 -> 1` freely inside a stack layer; gate cross-layer propagation behind a 1-bit `S=0` check (`-70%` false kills, `+46%` true kills under `10%` noise).
4. **Adaptive Little's-Law / Deborah Swarm Limiter (`P7`):** Gate proposal admission on moving `tau_verify / tau_propose` when verifier latency is non-stationary (`0` false reconciliations vs `50–137` for static queue caps).
5. **Retired to Nogood Bank:** Terzaghi pore-pressure weighting (`P2`), unfilled $H_1$ triangle extrapolation across campaigns (`P5`), RSF minimax claim (`P1`), and inter-layer-only flat-map shear concentration (`P6B`).

</details>

<details>
<summary><strong>3. Pre-Registered Prior, Corpus Split & Frozen Artifacts</strong></summary>

- **Experiment ID:** `PVFT-GEOMECH-TOPO-PRIMITIVES-01` (`seed = 20261219`, `elapsed_s = 4.77`)
- **Pre-Registration Record:** [`evidence/PREREGISTRATION.json`](evidence/PREREGISTRATION.json) (`schema_version: pvft-geomech-topo-primitives-prereg/v1`)
  - `gas_primitives`: skeptical (`'monkey think gas like bullshit lol we should test everywhere'`)
  - `tangent_to_flat_map`: predicts `'the tangent line to flat map will be like sheer faults'`
  - `directive`: `'assume nothing test everything plausible; log it all'`
- **Corpus Split (`corpus_thesis_clean`):** `669` total records (`610` rich total: `523` Pre-EXP9, `87` EXP9 holdout; `5` thesis-isolated records excluded; `12` SHA-256-pinned upstream JSON inputs).
- **Full Numerical Results:** [`evidence/geomech_topo_primitives_results.json`](evidence/geomech_topo_primitives_results.json) (`schema_version: pvft-geomech-topo-primitives-report/v1`).
- **Cryptographic Manifest:** [`SHA256SUMS.txt`](SHA256SUMS.txt) covers every tracked non-`.git` file in the repository.

</details>
