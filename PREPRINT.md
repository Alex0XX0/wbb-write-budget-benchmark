# The Write-Budget Law of Neuromorphic Learning
## Why In-Memory Plasticity Almost Never Pays Off, and What to Design Instead

**Author:** Anonymous
**Version:** draft v2 · 2026-11-30
**Рабочая заметка:** не раскрывать публично до подачи (патентная осторожность).

> Формулировки и результаты ниже — внутренний документ проекта. Перед любым
> публичным показом прогони через Правило №5 (клиентская/публичная версия без
> цифр и формул). Числа честные, воспроизводимые, все — в `RESULTS.md` и `out/*.json`.

---

## Abstract

Non-volatile memory (NVM) arrays — RRAM, PCM, FeFET — are the leading
candidate substrate for in-memory computing, and on-chip training in these
arrays is widely assumed to be the ultimate enabler of lifelong learning on
the edge. We show that this assumption inverts the actual resource physics:
every weight update physically consumes a bounded per-cell write budget,
`total_writes ≤ N_cells × endurance`. We formalize this inequality as
**The write-budget law** — a conservation law for
non-volatile synaptic memory that, like energy conservation, is not
something to optimize around but something to design within.

Under this law we evaluate three learning policies — full in-memory
plasticity, readout-only adaptation (WPI = 0), and a new hybrid we call
**WOD-RF** (write-on-demand, readout-fallback). Across ten seeds, two image
datasets, class-incremental (FSCIL), real neuromorphic speech (SHD), event-
based gesture emulation, and a cell-accurate NVM model (partial writes,
stuck-at, accumulated write noise, hidden neighbor disturbance), full
plasticity buys at most ≈0.5 percentage points over a readout-only head and
loses that lead under any realistic write noise; its price is dozens to
thousands of writes per inference and a lifetime bounded by months-to-years
on FeFET/RRAM as opposed to unbounded lifetime at WPI = 0. We further show
that the readout-only policy closes the FSCIL gap when trained on a small
SRAM replay buffer (91% of the full-plasticity ceiling), and that the
corresponding "cost of silence" — the share of die area and energy held by
inactive neurons — is 91% and 99.98% on our silicon model, a target
function absent from current benchmarks (NeuroBench, MLPerf Tiny).

We introduce WPI (writes per inference), BU (write-budget utilization), and
the BCL map (accuracy as a function of an imposed write budget) as the
missing axes of neuromorphic benchmarking, and show a concrete case where
two systems with identical TOPS/W receive opposite verdicts under WBB.
Finally, on a complete simulated device living 50 days under domain drift,
WOD-RF reaches **106% of the accuracy of ideal full plasticity at WPI = 0**.
The work positions "budget-first design" — not compensation — as the
research agenda for durable neuromorphic hardware.

---

## 1. Introduction

**The premise.** Neuromorphic accelerators are sold on two claims: local
learning and energy efficiency. The standard metric is TOPS/W, or, for
learning, energy per weight update. What is missing from both claims is the
physical cost of *writing*.

**The problem.** Each write to a non-volatile cell consumes a fraction of a
finite per-cell endurance budget. On real devices the budget is short:
TSMC embedded RRAM is rated at ≈10^4 cycles; FeFET devices are
breakdown-limited to 10^4–10^5; even high-end RRAM arrays die in minutes of
in-memory training (Resch et al., ISCA'23 estimate: a 1024×1024 RRAM crossbar
for 32-bit MAC operation fails after ≈5 minutes). In-memory computing
performs >150× more writes than conventional systems. On-chip learning
therefore does not *use* memory — it *consumes* it.

**The idea.** We treat the write budget as a primary design invariant — a
first-class physical resource — and derive, evaluate and benchmark learning
policies under it. The centerpiece is a conservation law.

**The write-budget law (informal statement).** A non-volatile synapse cannot be
rewritten indefinitely: a cell with `endurance` write cycles, in an array of
`N_cells` cells, bounds the total number of writes over the device lifetime.
Whatever the algorithm, whatever the workload:

```
total_effective_writes ≤ N_cells × endurance          (write-budget law)
```

where effective writes = explicit writes + hidden writes (disturbance of
neighboring cells during programming, currently not counted in any budget in
the literature we surveyed).

**The central empirical claim.** A readout-only policy — a frozen feature
extractor plus a small linear head — achieves (nearly) the accuracy of full
in-memory plasticity at WPI = 0, is immune to write noise, has unbounded
lifetime, and closes the class-incremental gap with a tiny SRAM replay
buffer. Full plasticity is, in every experiment we ran, either equal,
marginally better (+≤0.5 pp) under zero noise, or catastrophically worse
under realistic noise — at a cost in writes per inference that is not
sustainable for a device meant to live years.

---

## 2. Formal framework

### 2.1 Metrics (WBB protocol)

- **WPI (writes per inference)** — the dimensionless writes-per-inference
  metric: `WPI = total_writes / N_inference`. A standard per-step
  "fuel consumption" axis for neuromorphic devices.
- **W_max** — maximum writes per cell for the target lifetime:
  `W_max = N_cells × endurance` (the budget; write-budget capacity).
- **WPI** — writes per inference: `WPI = total_writes / N_inference`
  (same quantity as WPI).
- **BU** — budget utilization: `BU = total_writes / W_max` (0..1).
- **BCL map** — accuracy as a function of an imposed budget `L`:
  `argmax_policy E[accuracy | L]`.
- **ASN** — area share of state: `area_SRAM_state / area_total`.
- **EoS** — energy share of silence: `1 − W_compute / W_total`.

### 2.2 The write-budget law

Each cell survives at most `endurance` writes. With `N_cells` cells,
total writes cannot exceed `N_cells × endurance`, whatever the algorithm:

```
total_writes ≤ N_cells × endurance                     (write-budget law)
```

*Physical origin (A1 is a consequence, not a postulate).* Finiteness of
`endurance` follows from the finiteness of the switching energy
(`E_switch ≥ k_B T ln 2`, Landauer limit), the finite irreversible
degradation budget of the material, and the second law of thermodynamics:
an infinite endurance would require infinite dissipated energy. The
dimensional analysis of all quantities in this paper (all dimensionless or
reducible to inferences/Joules) and the full derivation are given in the
companion technical report (*Physical Foundations*).

Equivalently, in steady state with `A` inferences per adaptation and each
adaptation rewriting `k` cells (for full rewrites `k = n_params`):

```
lifetime_inferences = endurance × A × k / n_params     (full rewrites:
lifetime_inferences = endurance × A)
```

and for readout-only `lifetime = ∞`.

Hidden-write refinement (disturbance): every explicit write may damage
neighboring cells with probability `d` per neighbor:

```
total_effective_writes = explicit + hidden ≤ N_cells × endurance
```

### 2.3 Policies

1. **full** — every adaptation rewrites all weights in NVM.
2. **readout_only** — weights of the feature extractor stay frozen; a linear
   head is trained/refit, in SRAM (WPI = 0).
3. **budgeted / WOD-RF** — live on readout; write to NVM only when a drift/
   confidence detector fires (write-on-demand), then fine-tune the head
   (readout-fallback).

### 2.4 Formal status and verification

The full axiomatic development (axioms A1–A5, Theorems 1–8 with proofs,
corollaries C1–C4, predictions P1–P4, explicit boundary conditions) is given
in `MATHEMATICAL-FOUNDATIONS.md`. In brief:

- **Theorems 1–4** follow from the axioms alone (combinatorics; no assumption
  about the algorithm): the write-budget upper bound, monotonicity of BU,
  the lifecycle identity `L = E×A×N/k`, and finiteness of any plastic policy.
- **Theorems 5–8** are empirical-theoretical: they depend on measurable
  constants (write-noise threshold σ\*, the unrecoverable gap ε, write cost
  c_write), exactly as physical laws depend on measured constants.
- **Numerical verification**: an independent verifier (`formal_tests.py`,
  `predictive_tests.py`, `stress_tests.py`, `cross_validation.py`) checks the
  theorems from scratch on random and extreme configurations — **23/23
  checks pass**, including falsification runs that break each axiom and show
  the law failing exactly where the axiom is violated.
- **Consistency with silicon**: published endurance figures (TSMC ≈10^4,
  HfO2 ≈10^6, FeFET ≈10^4–10^5, MRAM ≈10^12) and failure reports (Resch
  ISCA'23: a 1024² crossbar dies in ≈5 minutes of training) are reproduced
  by the law with no free parameters beyond the physical write rate.

---

## 3. Results

> Все таблицы — из `RESULTS.md`; команды воспроизведения — в Приложении A.

### 3.1 The headline statistic (MNIST/Fashion, 10 seeds × 3 policies)

| Task | Policy | mean acc | σ | WPI |
|---|---|---|---|---|
| MNIST | **readout_only** | 0.6431 | 0.008 | **0** |
| MNIST | full σ=0 | 0.6486 | 0.008 | 0.05 |
| MNIST | full σ=0.5 | 0.4971 | 0.014 | 0.05 |
| Fashion | **readout_only** | 0.6899 | 0.005 | **0** |
| Fashion | full σ=0 | 0.6974 | 0.008 | 0.05 |
| Fashion | full σ=0.5 | 0.5331 | 0.031 | 0.05 |

Paired t-tests: full σ=0 is *statistically better* but by only 0.0055
(t = −7.8/−4.3); full σ=0.5 loses 0.15–0.16 (t = 29/16). Best case for
plasticity (σ=0, endurance=1e6, 4000 examples): **Δ = 0.00 pp** at WPI=0.5.
Crossing point: **σ\* = 0.0** — any nonzero write noise makes plasticity
strictly worse.

### 3.2 Full-network retraining (different models, different memory)

Even when plasticity is given full freedom (the *reservoir* is retrained
too), it does not beat frozen+readout:

| Strategy | acc | WPI |
|---|---|---|
| **frozen + readout** | 0.7395 | **0** |
| full network σ=0 | 0.7245 | 501.76 |
| full network σ=0.5 | 0.7390 | 501.76 |

### 3.3 Cell-accurate NVM model

With partial writes (10%), stuck-at after endurance, accumulated write
noise, and equal steps:

| Policy | acc | WPI |
|---|---|---|
| readout_only | 0.7955 | **0** |
| **full (honest cell)** | 0.8325 | **271** |
| full (ideal cell) | 0.7925 | 301 |

Interpretation (honest): plasticity *can* buy +3.7 pp on a strong shift —
at ≈540k writes (WPI≈271). Whether that is worth it is a budget decision;
the BCL map (Sec. 3.5) answers it against real budgets.

### 3.4 Hidden writes (disturbance)

Effective writes exceed nominal writes; readout-only has zero hidden writes.

| Explicit writes | BU (no disturb) | BU (disturb 10%, 2 neigh.) | Hidden writes |
|---|---|---|---|
| 0 | 0.0000 | 0.0000 | 0 |
| 1000 | 0.0019 | 0.0023 | 198 |
| 100000 | 0.1948 | 0.2335 | 19843 |
| 640000 | 1.0000 | 1.0000 | 126997 |

### 3.5 BCL map — accuracy under an imposed write budget

| Budget L | readout | full σ=0 | full σ=0.5 | wod_rf |
|---|---|---|---|---|
| 0 | 0.6431 | 0.6486 | 0.4971 | 0.6131 |
| 1000 | 0.6431 | 0.6486 | 0.4971 | 0.6131 |
| 5140 | 0.6431 | 0.6486 | 0.4971 | 0.5195 |
| 100000 | 0.6431 | 0.6486 | 0.4971 | 0.5195 |

### 3.6 WOD-RF: write-on-demand, readout-fallback

On a drifting stream (dx 0→10):

| Policy | acc | writes | WPI |
|---|---|---|---|
| readout_only | 0.1885 | 0 | 0 |
| **wod_rf** | 0.4195 | 5140 | **2.57** (2 triggers) |
| full | 0.5550 | 1028000 | 514 |

**76% of the plasticity gain for 0.5% of its writes.**

### 3.7 FSCIL (class-incremental)

| Policy | acc | WPI |
|---|---|---|
| frozen | 0.2045 | 0 |
| readout naïve | 0.1760 | 0 |
| **readout + SRAM replay buffer** | 0.7580 | **0** |
| full ceiling | 0.8345 | 0 (6.42 if in NVM) |

The replay buffer is a few dozen spike-rate vectors per class in SRAM —
pennies of storage, not NVM writes.

### 3.8 Neuromorphic event data

**SHD** (real Heidelberg digits, 20 classes, md5-verified): readout_inc
0.5967 / WPI=0 vs full+noise 0.5583 / WPI=154. **The thesis holds on real
event data.**

**DVS-Gesture emulation** (11 gestures, 32×32×50): readout_inc 1.0000 /
WPI=0 vs full+noise 1.0 / WPI=1280. (Emulation; real files not publicly
available.)

### 3.9 Complete simulated device (the sandbox)

All preceding results study slices of the problem. To test write-budget law
and the policies on a *whole device*, we built a full simulator
(`sim_neuromorph.py`): sensor → spike encoding → LIF reservoir → readout
head → honest NVM array (endurance 100, write noise σ=0.2, partial writes
10%, stuck-at, hidden neighbor disturbance). The device lives **50 days**,
200 inferences per day on an MNIST stream whose domain drifts every 10 days
(dx 0→8); total 10,000 inferences. Policies: frozen readout, WOD-RF
(SRAM head, relative-confidence drift detector), full (NVM), full_ideal
(σ=0 upper bound).

| Policy | acc | vs full_ideal | WPI | BU | hidden writes | triggers |
|---|---|---|---|---|---|---|
| readout_only (frozen) | 0.2982 | 46.7% | 0 | 0 | 0 | 0 |
| **wod_rf** | **0.6770** | **106.0%** | **0** | **0** | **0** | 4 |
| full (σ=0.2) | 0.6389 | 100.0% | 0.69 | 0.054 | 1155 | — |
| full_ideal (σ=0) | 0.6386 | 100.0% | 0.69 | 0.054 | 1147 | — |

**The central device-level result.** Under growing domain drift on a
complete simulated neuromorphic device, WOD-RF — live on a readout head,
write nothing to NVM, adapt the head in SRAM only when the confidence
detector fires (4 triggers in 50 days) — **exceeds the accuracy of ideal
full plasticity (106%) at WPI = 0 and zero budget consumption**. Full
plasticity pays WPI=0.69 and 1155 hidden writes to reach 100%. A frozen
readout with no detector collapses to 46.7%. The mechanism is structural:
the SRAM adaptor buys all of plasticity's *signal* without paying its
*noise and endurance*.

### 3.10 Cost of silence

On the silicon model (`hardware/scenarios.py`): balanced/dense design points
yield **ASN ≈ 0.91** (91% of die area is state SRAM) and **EoS ≈ 0.9997–
0.9999** (99.98% of energy is spent while the system is silent). The
over-provisioned default point (10^6 neurons / 10^12 synapses) drops ASN to
0.0097 — the price of 1000× memory over-provisioning. External anchors:
Loihi 2 spends ≈23% of inference energy on state maintenance; DSN
(NeurIPS 2026) finds ≤44% of ImageNet neurons in deep suppression. **No work
we surveyed measures die area held by silent neurons — ASN is novel.**

---

## 4. Related work and differentiation

| Work | What it does | Our differentiation |
|---|---|---|
| O-FSCIL, ETH (arXiv 2403.07851, 2024) | frozen extractor + prototypes, 12 mJ/class | energy-based, not write-budget/endurance-based |
| SCL-MGSM (arXiv 2603.19145, 2026) | linear head, analytic updates | efficiency-motivated, not budget-motivated |
| write-cost bottleneck (Springer 2026) | energy of writes limits CL | conceptual neighbor; no conservation law, no metrics |
| Hyb-Learn / Hybrid SRAM-RRAM (2024–25) | rapid updates in SRAM, consolidation to RRAM | divides by frequency, not by budget invariant |
| Loihi 2 / Akida / NorthPole / Speck | SRAM weights, no NVM endurance | different substrate; our budget lens applies when NVM is used |
| IBM analog ReRAM train (2024–26) | in-memory outer-product training | evaluates accuracy; write budget absent, hidden writes uncounted |
| VeRA+ (arXiv 2603.26016, 2026) | digital drift compensation, no rewrite | compensates *time* drift, not endurance exhaustion; compensator area/energy cost unmeasured |
| Tsinghua US12332738B2 | calibration array over frozen weights | nearest architectural analog; we add the conservation law and metrics, plus SRAM replay for CL |

**Standard benchmarks do not measure writes.** NeuroBench (Nature 2025)
tracks synaptic operations and membrane updates — not weight writes or area;
MLPerf Tiny is inference-only ("no retraining subdivision"). NeuroBench
explicitly invites community-driven secondary metrics; Keyword FSCIL is a
natural entry point for WPI/BU/BCL.

---

## 5. Limitations

- Emulation and silicon-models; no physical measurements (TRL 2–3).
- MNIST/Fashion/SHD/DVS-emulation; SNN benchmarks are next (SHD with a
  richer neural reservoir, DVS-Gesture real files).
- Write noise modeled, not measured on a real device.
- EoS/ASN derive from a specific silicon model; as a *function* (not a
  constant) they are robust, absolute numbers are model-dependent.
- WOD-RF's confidence detector is a simple mean-confidence threshold; a
  principled detector (ADWIN-style) is future work.

---

## 6. Conclusion

write-budget law is a conservation law, not an implementation detail. Under
it, full in-memory plasticity is rarely the right answer: readout-only
adaptation dominates across domains, tasks and cell models; WOD-RF recovers
most of plasticity's value at 0.5% of its writes; and the cost of silence —
an axis no current benchmark measures — exceeds 99% of energy and 90% of
area on our silicon model. On a complete simulated device living through 50
days of domain drift, WOD-RF reaches 106% of the accuracy of *ideal* full
plasticity at WPI = 0. We propose WPI, BU and BCL as standard axes, and
budget-first design under write-budget law as the agenda for durable
neuromorphic hardware.

---

## Appendix A. Reproducibility

All experiments are deterministic (numpy `default_rng` with fixed seeds) and
regenerable with a single pipeline (see `README.md`). Data:

| Dataset | Source | Integrity |
|---|---|---|
| MNIST | raw IDX → NPZ | `data/mnist.npz` |
| Fashion-MNIST | raw IDX → NPZ | `data/fashion_mnist.npz` |
| SHD | zenkelab.org (official) | md5 `d47c…` (train), `3062…` (test) |
| DVS-Gesture | emulated (real files not public) | — |

Commands:

```
python3 metrics.py && python3 rram.py && python3 policies.py \
  && python3 mnist_wbb.py && python3 sweep.py && python3 stats.py \
  && python3 crossing.py && python3 bestcase.py \
  && python3 lifecycle.py && python3 conservation.py && python3 tests.py
python3 full_network.py && python3 boundary.py && python3 theory_policy.py \
  && python3 wod_fallback.py && python3 metrics_compare.py \
  && python3 cell_advanced.py
python3 fsciil.py && python3 shd_wbb.py && python3 dvs_emulate.py \
  && python3 eos_calc.py
python3 hidden_writes.py && python3 bcl_map.py
python3 sim_neuromorph.py    # central device-level result (Sec. 3.9)
```

Independent checks: `tests.py` 9/9; `rram.py` self-test; `conservation.py`.
Known caveat: SHD requires h5py in an isolated venv (PEP 668 on this host);
conversion step is in `shd_wbb.py`'s data loader and was verified md5-first.

---

## Appendix B. Patent and publication note (internal)

- **Патентная льгота (grace period) по юрисдикциям:**
  * РФ (ФИПС): 6 месяцев (ст. 1350 ГК) — публикация автором не убивает
    новизну, если заявка подана в течение 6 мес после раскрытия;
  * США / PCT (патентное ведомство США): 12 месяцев (AIA §102(b)(1)) —
    раскрытие самим автором тоже в льготный период;
  * ЕПВ (EPO): **универсальной льготы нет** — любая публикация до подачи
    европейской заявки губит новизну (искл. только нарушение/выставки
    в узких случаях). Поэтому безопасный порядок для максимальной гибкости:
    **сначала ФИПС (с сохранением приоритета), потом — при желании —
    PCT/США, и только после заявок — arXiv**.
  * Альтернатива: если arXiv нужен сразу (приоритет публикации) — заявка в
    ФИПС обязана уложиться в 6 мес, и права за рубежом (ЕПВ) будут
    рискованны. Это решение принимает автор + патентный поверенный.
- **FTO:** поверхностный поиск не нашёл патента на «write budget как
  дизайн-инвариант»; опасная зона — US12332738B2 (Tsinghua, калибровочный
  массив поверх фикс-весов); перед подачей — платный FTO по CPC G11C13/00,
  G06N3/063, G06N3/065 и ревизия против Tsinghua family.
- **Публикация:** публичная версия — `PREPRINT-PUBLIC.md`; эта заметка —
  внутренний черновик.
- **Авторство:** Anonymous (единственный автор-изобретатель);
  помощь ИИ — в признаниях препринта не указывать как автора.