"""Write-verify budget: numerical check for Theorem 12.

Model:
- N cells, cell i has endurance E_i successful state changes.
- Each write attempt to an alive cell succeeds independently with probability p_i.
- On success: w_i += 1; on failure: w_i unchanged.
- A verify read follows every attempt; reads do not consume endurance.

Theorem 12:
(a) S_t = sum w_i(t) <= sum E_i at every step;
(b) if each cell is written until w_i = E_i, total attempts to exhaust the
    array is sum_i NegBin(E_i, p_i):
        mean = sum E_i / p_i
        var  = sum E_i (1 - p_i) / p_i^2
(c) expected verify reads = expected attempts (one per attempt).

Run: python3 write_verify.py
"""

from __future__ import annotations

import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")


def simulate(E, p, seed: int):
    E = np.asarray(E, dtype=np.int64)
    p = np.asarray(p, dtype=float)
    if E.ndim != 1 or p.shape != E.shape:
        raise ValueError("E and p must be 1-D arrays of the same length")
    if np.any(E < 1) or np.any((p <= 0.0) | (p > 1.0)):
        raise ValueError("require E_i >= 1 and 0 < p_i <= 1")

    rng = np.random.default_rng(seed)
    w = np.zeros(len(E), dtype=np.int64)
    per_cell = np.zeros(len(E), dtype=np.int64)
    attempts = 0

    while True:
        alive = np.flatnonzero(w < E)
        if alive.size == 0:
            break
        i = int(alive[rng.integers(0, alive.size)])
        attempts += 1
        per_cell[i] += 1
        if rng.random() < p[i]:
            w[i] += 1

    return attempts, int(w.sum()), per_cell


def theory(E, p):
    E = np.asarray(E, dtype=float)
    p = np.asarray(p, dtype=float)
    mean = float(np.sum(E / p))
    var = float(np.sum(E * (1.0 - p) / (p * p)))
    return mean, var


def main():
    E = [20, 30, 40, 50]
    p = [0.6, 0.7, 0.8, 0.9]
    trials = 2000

    mean_th, var_th = theory(E, p)
    sims = []
    for t in range(trials):
        attempts, successes, per_cell = simulate(E, p, seed=7000 + t)
        assert successes == sum(E), "successful writes must equal sum(E)"
        assert int(per_cell.min()) > 0
        sims.append(attempts)

    sims = np.asarray(sims, dtype=float)
    mean_sim = float(sims.mean())
    var_sim = float(sims.var(ddof=1))
    se = float(np.sqrt(var_th / trials))

    ok_mean = abs(mean_sim - mean_th) < 5.0 * se
    ok_var = 0.5 * var_th < var_sim < 1.5 * var_th

    # p=1: every attempt is a success, so attempts == sum(E) exactly.
    exact_attempts, exact_successes, _ = simulate(E, [1.0] * len(E), seed=1)
    ok_exact = (exact_attempts == sum(E)) and (exact_successes == sum(E))

    assert ok_mean, f"mean mismatch: sim={mean_sim}, theory={mean_th}"
    assert ok_var, f"var mismatch: sim={var_sim}, theory={var_th}"
    assert ok_exact, "p=1 must give attempts == sum(E)"

    result = {
        "E": E,
        "p": p,
        "trials": trials,
        "successes_per_trial": sum(E),
        "theory": {"mean_attempts": mean_th, "var_attempts": var_th},
        "simulation": {"mean_attempts": mean_sim, "var_attempts": var_sim},
        "checks": {
            "mean_within_5se": ok_mean,
            "var_within_50pct": ok_var,
            "p1_exact": ok_exact,
        },
    }
    with open(os.path.join(OUT, "write_verify.json"), "w",
              encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print("=" * 72)
    print("WRITE-VERIFY · Теорема 12")
    print("=" * 72)
    print(f"  trials={trials}, E={E}, p={p}")
    print(f"  attempts mean: theory={mean_th:.3f}, sim={mean_sim:.3f}")
    print(f"  attempts var : theory={var_th:.3f}, sim={var_sim:.3f}")
    print(f"  p=1 exact: {ok_exact}")
    print("WRITE_VERIFY_OK")


if __name__ == "__main__":
    main()
