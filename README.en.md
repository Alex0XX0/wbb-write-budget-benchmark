# WBB — Write-Budget Benchmark / "The Cost of Keeping Silence"

**English** · [Русский](README.md)

Research project on the write budget in neuromorphic systems. Working
hypothesis: neuromorphic chips are compared incorrectly — by energy per
operation (TOPS/W) — while what dominates is the **write budget** (how many
times a synapse can be rewritten) and the **cost of keeping silence** (how
much area/energy is spent on silent elements).

The repository turns the thesis into a measurable, testable protocol: metrics,
formulas, an RRAM array emulator, three learning policies, independent checks,
and result tables.

**Central result:** the write-budget invariant — **write-budget law**:
`total_writes ≤ N×E`. Alongside the law, a dimensionless metric **WPI (writes
per inference)** is introduced. Preprint draft — `PREPRINT-PUBLIC.md`; full
topic map — `RESEARCH-SYNTHESIS.md`.

Open source: license — `LICENSE`, contributing — `CONTRIBUTING.md`, citation —
`CITATION.cff`, data — `data/README.md`.

---

## What is here

| File | Contents |
|---|---|
| `PROTOCOL.md` | definitions of metrics `W_max`, `WPI`, `BU`, `EoS`, `ASN`; formulas; units |
| `rram.py` | RRAM cell model: endurance, write energy, noise, drift, variability |
| `policies.py` | three learning policies: full (write everything), readout-only (0 writes), budgeted (write while budget remains) |
| `mnist_wbb.py` | main experiment: MNIST, domain shift, budgets |
| `sweep.py` | sweep: number of adaptation examples × write noise |
| `stats.py` | statistics: 2 tasks × 10 seeds × 3 policies, CIs, t-test |
| `crossing.py` | crossing point (at what noise full = readout) |
| `bestcase.py` | best case for full (σ=0, endurance=1e6) |
| `lifecycle.py` | lifetime: budget vs time, Monte Carlo |
| `conservation.py` | write-budget conservation law |
| `full_network.py` | [stage 3] full retraining of the WHOLE network vs readout-only |
| `boundary.py` | [stage 3] applicability boundary of readout (shift/rotation) |
| `theory_policy.py` | [stage 3] switching threshold full→readout (formula) |
| `wod_fallback.py` | [stage 3] write-on-demand + readout-fallback (WBB-2) |
| `metrics_compare.py` | [stage 3] WPI/EoS give a different verdict than TOPS/W |
| `cell_advanced.py` | [stage 3] realistic cell: partial/stuck/noise |
| `AUDIT.md` | [stage 3] six vulnerabilities of the idea and how they were closed |
| `fsciil.py` | [stage 4] FSCIL: incremental classes (5×2), replay buffer |
| `shd_wbb.py` | [stage 4] SHD: real event-based speech data (Zenke Lab) |
| `dvs_emulate.py` | [stage 4] DVS: event-based emulation of 11 gestures (32×32) |
| `eos_calc.py` | [stage 4] EoS/ASN via `hardware/scenarios.py` |
| `hidden_writes.py` | [stage 5] disturbance/hidden writes in the write budget |
| `bcl_map.py` | [stage 5] BCL: accuracy under a write limit |
| `RESEARCH-SYNTHESIS.md` | [stage 5] 6 deep literature reviews: topic map and gaps |
| `PREPRINT.md` | [stage 6] preprint draft (EN) + appendices/patent note |
| `sim_neuromorph.py` | [stage 7] virtual neuromorphic sandbox (50 days, all policies) |
| `MATHEMATICAL-FOUNDATIONS.md` | [stage 8 + 13] axioms A1–A6 → theorems 1–15 (T12–T15 added 2026-12-30; T5–T8 conditional/empirical, Rule 8 heuristic) → corollaries → predictions → boundaries |
| `formal_tests.py` | [stage 8] 10 numerical/empirical checks (10/10; some read `out/*.json`; T6 uses fixed empirical ε=0.05) |
| `predictive_tests.py` | [stage 8] predictions (4/4) |
| `stress_tests.py` | [stage 8] boundary stress test (5/5) |
| `cross_validation.py` | [stage 8] hardware cross-validation (4/4) |
| `independent_audit.py` | [stage 9] external audit: Z3 (SMT proof) + Hypothesis (generation) |
| `PATENT-CLAIMS.md` | [stage 10] draft patent claims: device + method, 15 claims |
| `PREPRINT-PUBLIC.md` | [stage 10] public preprint version (EN, ready for arXiv) |
| `FTO.md` | [stage 10] terms of reference for paid patent search (CPC, families, Tsinghua) |
| `EXPERIMENT-PROTOCOL.md` | [stage 11] hardware experiment protocol (Tang Nano): falsification criteria |
| `write-budget-law-blackboard.png` | blackboard diagram of the law (for non-specialists) |
| `write-budget-law-matrix.html` | animated HTML page "law on the blackboard" |
| `PHYSICAL-FOUNDATIONS.md` | [stage 12] dimensional analysis + derivation from Landauer/thermodynamics + SPICE status (including Monte Carlo, array, energy) |
| `EXTERNAL-AUDIT-LOG.md` | external strictness checklists and how they were closed |
| `spice/` | SPICE verification (ngspice): physical cell model + array invariant + **Monte Carlo 50/50** + **4×4 array** |
| `spice/montecarlo_spice.py` | Monte Carlo: write/read/reset with RON/ROFF/Vt/k/W0 spread (±30%), read does not consume endurance, invariant total≤N×E (50/50, mc_results.json) |
| `spice/array_physical.py` | physical 4×4 crossbar array: full=80/80 (stuck), readout=0, random=70, burst=29; write energy vs Landauer (4.8e+11×) |
| `spice/dafny_invariant.dfy` | **second independent formal tool** (Microsoft Dafny 4.11.0): theorem total≤N×E + SumBound lemma + full/readout/stuck scenarios — `dafny verify` = **5 verified, 0 errors** |
| `spice/dafny_hetero.dfy` | **generalization** (heterogeneous): HeteroSumBound lemma total≤ΣE_i + tightness (192 attempted → factual=10 exactly) — **8 verified, 0 errors** |
| `spice/dafny_supermartingale.dfy` | **stage 23**: supermartingale bound — B_t=ΣE−S nonnegative and nonincreasing under any policy, E[S]≤ΣE; model writes=min(attempts,E) — **19 verified, 0 errors** |
| `spice/dafny_entropy.dfy` | **stage 23**: entropy theorem I ≤ ΣE·log₂M (X ≤ M^{ΣE}, PowMonotone, EntropyTheorem, EntropyBits) — **26 verified, 0 errors** |
| `spice/supermartingale_z3.py` + `spice/entropy_z3.py` | **stage 23**: Z3 checks of the supermartingale invariant and entropy inequalities — all UNSAT (pointwise and symbolic), tightness SAT; degree monotonicity 45/45 |
| `spice/supermartingale_mc.py` | **stage 23**: Monte Carlo, 400 trajectories × 600 steps — max S=ΣE=33, min B=0, 0 violations, saturation 100%; time to array death ∝ ΣE |
| `spice/openvaf/` | **open ReRAM compact models via OpenVAF→OSDI→ngspice**: VTEAM (Kvatinsky 2015) connected and working (R_ON≈1 Ω ↔ R_OFF≈40 kΩ hysteresis, SET/RESET cycle); JART VCM v1b diagnosed (Python ground truth confirmed, ngspice-42/OSDI does not solve its 8 virtual nodes — recorded honestly); **`vteam_budget` — compact model with endurance invariant (write-budget law in Verilog-A): stuck exactly at E, readout free, array N=4 total=7.99 (full) / 0 (readout) / 4.96 (random) — all ≤ N×E**. **Stage 22: stress N=8,E=3 — 400 random operations (278 write attempts for capacity 24) → total=24.0 exactly, all cells stuck at 3; heterogeneous array E=[1,2,3,4] (78 attempts for ΣE=10) → total=10.0 exactly — total ≤ ΣE_i generalization confirmed** |
| `RESEARCH-IDEAS-2026-11-30.md` | literature review: SPICE models (JART/VTEAM/PDK), readout-only, formal verification (CertiFlash/PRISM/Dafny), hardware (INA228/FRAM), law presentation — key ideas with links |
| `metrics.py` | metric functions + unit tests of formulas |
| `tests.py` | independent checks: **9/9** |
| `write_verify.py` | **stage 13** (Theorem 12): write-verify — expected attempts `ΣE_i/p_i`, variance `ΣE_i(1−p_i)/p_i²`; 2000 trajectories |
| `reliability.py` | **stage 13** (Theorem 13): random endurance — `E[B]=Σμ_i`, `Var(B)=Σσ_i²`, Cantelli bound, Weibull; 20 000 arrays |
| `theory_extra.py` | **stage 13** (Theorems 14–15): Gaussian noise and σ* for quadratic loss; Chernoff/Cantelli tails for write-verify; `THEORY_EXTRA_OK` |
| `external_validity.py` | **stage 13**: external test outside MNIST (synthetic): readout-only dominates under noise, WOD-RF fallback fails outside MNIST; 10 seeds |
| `out/*-2026-12-30.md` | 2026-12-30 reports: `theory-audit`, `empirical-audit`, `adversarial-audit`, `synthesis`; `out/theory-extra.json`, `out/external_validity-2026-12-30.json` |
| `RESULTS.md` | results: tables, proofs, boundaries |

## Plan

1. Formalize metrics (PROTOCOL.md).
2. Write RRAM cell model and emulator with write budget.
3. Implement three learning policies.
4. Run MNIST: clean task, domain shift, budgets 10^2–10^6.
5. Sweep endurance/drift/readout size.
6. Independent tests: formulas, determinism, convergence, conservation law. (9/9)
7. Statistics: 2 tasks × 10 seeds × 3 policies, t-test.
8. Lifecycle and crossing point.
9. Collect RESULTS.md with evidence.
10. Stage 3: self-check of the hypothesis, 6 vulnerabilities closed.
11. Stage 4: FSCIL, SHD (event data), DVS, EoS/ASN recalculation.
12. Stage 5: 6 deep reviews (topic map), hidden writes, FeFET, BCL.
13. Stages 12–13: physical foundations, Dafny/Z3/TLA+, T12–T15, write-verify, stochastic endurance, external test, and 2026-12-30 audit.

## Running

Stages 1–2:

```
python3 metrics.py && python3 rram.py && python3 policies.py \
  && python3 mnist_wbb.py && python3 sweep.py && python3 stats.py \
  && python3 crossing.py && python3 bestcase.py \
  && python3 lifecycle.py && python3 conservation.py && python3 tests.py
```

Stage 3 (self-check and development):

```
python3 full_network.py \
  && python3 boundary.py && python3 theory_policy.py \
  && python3 wod_fallback.py && python3 metrics_compare.py \
  && python3 cell_advanced.py
```

Stage 4 (new tasks and EoS recalculation):

```
python3 fsciil.py && python3 shd_wbb.py && python3 dvs_emulate.py \
  && python3 eos_calc.py
```

Stage 5 (based on 6 deep literature reviews — map in RESEARCH-SYNTHESIS.md):

```
python3 hidden_writes.py && python3 lifecycle.py && python3 bcl_map.py
```

Stage 7 (virtual neuromorphic sandbox, 50 days of device life):

```
python3 sim_neuromorph.py
```

Stage 8 (formal proof base — axioms → theorems → verification):

```
python3 formal_tests.py && python3 predictive_tests.py \
  && python3 stress_tests.py && python3 cross_validation.py
```

Stage 9 (external independent audit — Z3 + Hypothesis):

```
python3 -m venv .venv-audit
.venv-audit/bin/pip install -r requirements.txt
.venv-audit/bin/python independent_audit.py
```

Requires: Python 3.12, `numpy`, `z3-solver`, `hypothesis` (see `requirements.txt`).

`shd_wbb.py` requires `h5py` (optional: `pip install h5py`) and SHD data
(`data/shd_train.npz`, `data/shd_test.npz` — download from zenkelab.org).
Datasets and their checksums are not shipped; see `data/README.md`.

All results are written to `out/*.json`; summary — `RESULTS.md` (§4a, 6a, 6b).
`AUDIT.md` is a Markdown list of closed vulnerabilities; it is not executable.

## Data

Scripts read datasets from `data/` (see `data/README.md`): `mnist.npz`,
`fashion_mnist.npz`, `shd_train.npz`, `shd_test.npz`. The original datasets
are not included in the repository.

## Limitations and status

- All numbers are computed/emulated; there is no silicon, TRL 2–3.
- Related hardware experiments are not included in this repository.
- Some documents (`PATENT-CLAIMS.md`, `FTO.md`, `PUBLICATION-PLAN.md`) are
  research drafts, not legal advice and not a patent application.

---

## Update 2026-12-29 — global prior-art review and audit

A global prior-art review (six directions: science, patents, theory, fallback,
disturbance, 2025–2026) and an independent audit of code and proofs were
performed. Result — `PRIOR-ART-REVIEW-2026-12-29.md`; matrix updated in
`PRIOR-ART-MATRIX.md`.

**Novelty:** no direct competitor was found — the combination "successful
writes ≤ ΣE_i + supermartingale/entropy + trigger-based fallback + formal
verification" does not appear in the literature reviewed. Closest:
Mikhaylov 2026, Go & Kim 2026, AURA 2026, ERGo 2026, ALLOT, "Memory as a
Wasting Asset", SGS/ESSENCE, DoRA.

**Fixed after audit:**
- `hidden_writes.py` — neighbor disturbance model (ring), per-cell
  `min(w_i+h_i, E_i)`, axiom A6; the formula in the text no longer contradicts
  the law.
- `formal_tests.py` — T1–T8 + P1–P4; some checks read `out/*.json`, T6 uses
  fixed empirical ε=0.05; boundary test with a real counterexample without A1.
- `independent_audit.py` — Z3 without tautology: inductive step from per-cell
  bounds, per-cell cap, monotonicity.
- `crossing.py` — removed duplicate σ=0; interpolation of saved rows gives
  σ*≈0.0056; rerunning σ=0.001/0.01 requires `data/mnist.npz`.
- `bcl_map.py` — numbers from `out/wod_fallback.json`, curves depend on L.
- `cross_validation.py` — TSMC k=1000 → 9.5 years (matches), Resch — an honest
  discrepancy (5 min → E≈286 at HfO2 ~1e6).
- `MATHEMATICAL-FOUNDATIONS.md` — T3/T4/T10/T5.
- `RESULTS.md`, `PREPRINT-PUBLIC.md` — hidden-write tables synchronized.

Digital budget: `digital_budget.py` (Theorem 11) — the NVM array and the
digital readout have separate `ΣE_i` and `ΣE_j^dig`; readout writes do not
consume the NVM budget, and the invariant holds component-wise. Formula A6
(`min(w_i + h_i, E_i)`) is in `CLAIM-CHART.md`, `PATENT-CLAIMS.md` and
`MATHEMATICAL-FOUNDATIONS.md`.

Open questions: ADC energy comparison; distinguish from "token write budget";
do not oversell the fallback as an MNIST effect. Write-verify is defined in
Theorem 12 (`write_verify.py`); stochastic endurance — Theorem 13
(`reliability.py`); T14/T15 — `theory_extra.py`.

## Current state (2026-12-30)

- Five independent streams (prior art, theory, empirical tests, red team,
  synthesis): reports in `out/theory-audit-2026-12-30.md`,
  `out/empirical-audit-2026-12-30.md`, `out/adversarial-audit-2026-12-30.md`,
  `out/synthesis-2026-12-30.md`.
- T14/T15 added; T8 is heuristic; P3/σ*≈0.0056 is an interpolation of saved
  rows, recalculation needs `data/mnist.npz`.
- `stats.py`: WPI = 513,000 writes / 2000 inferences = **256.5**; p-values are
  exact paired t-tests (MNIST 2.65e-5, Fashion 1.995e-3); BCL table matches
  `out/bcl_map.json`.
- `external_validity.py`: readout-only dominates under noise; WOD-RF fallback
  outside MNIST fails (0 triggers); `total ≤ ΣE` holds.
- Limitations: `data/` is not bundled and no checksums are shipped; ADC energy,
  SHD/DVS and P3 recalculation remain next steps.
- `./verify.sh`: 7/7 runs ALL_OK, including MANIFEST (151 files, `.git`
  excluded).

## License and citation

Code and text — MIT (`LICENSE`). If you use the results — see `CITATION.cff`.
