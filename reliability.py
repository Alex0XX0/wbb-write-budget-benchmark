"""Stochastic endurance: numerical check for Theorem 13.

Model:
- E_i are independent random endurance values with finite mu_i = E[E_i],
  var_i = Var(E_i).
- B = sum E_i is the array budget.

Theorem 13:
  E[B] = sum mu_i,  Var(B) = sum var_i,
  P(B < sum mu_i - delta) <= sum var_i / (sum var_i + delta^2)   (Cantelli).

Weibull(k, lambda): mu = lambda * Gamma(1 + 1/k),
  var = lambda^2 * (Gamma(1 + 2/k) - Gamma(1 + 1/k)^2).

Run: python3 reliability.py
"""

from __future__ import annotations

import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")


def weibull_moments(k: float, lam: float):
    m = lam * math.gamma(1.0 + 1.0 / k)
    v = lam * lam * (math.gamma(1.0 + 2.0 / k) - math.gamma(1.0 + 1.0 / k) ** 2)
    return m, v


def main():
    N = 100
    k = 2.0
    lam = 100.0
    trials = 20000

    mu, var = weibull_moments(k, lam)
    mu_sum = N * mu
    var_sum = N * var
    sd = math.sqrt(var_sum)

    rng = np.random.default_rng(20261230)
    samples = rng.weibull(k, size=(trials, N)) * lam
    totals = samples.sum(axis=1)

    sim_mu = float(totals.mean())
    sim_var = float(totals.var(ddof=1))
    delta = 2.0 * sd
    emp_tail = float(np.mean(totals < mu_sum - delta))
    cantelli = var_sum / (var_sum + delta * delta)

    ok_mean = abs(sim_mu - mu_sum) < 0.02 * mu_sum
    ok_var = abs(sim_var - var_sum) < 0.12 * var_sum
    ok_bound = emp_tail <= cantelli + 1e-9

    assert ok_mean, f"mean mismatch: sim={sim_mu}, theory={mu_sum}"
    assert ok_var, f"var mismatch: sim={sim_var}, theory={var_sum}"
    assert ok_bound, f"tail {emp_tail} exceeds Cantelli bound {cantelli}"

    result = {
        "N": N,
        "weibull": {"k": k, "lambda": lam},
        "trials": trials,
        "theory": {
            "mu_per_cell": mu,
            "var_per_cell": var,
            "mu_sum": mu_sum,
            "var_sum": var_sum,
            "sd_sum": sd,
            "cantelli_tail": cantelli,
            "delta": delta,
        },
        "simulation": {
            "mu_sum": sim_mu,
            "var_sum": sim_var,
            "empirical_tail": emp_tail,
        },
        "checks": {
            "mean_within_2pct": ok_mean,
            "var_within_12pct": ok_var,
            "tail_below_cantelli": ok_bound,
        },
    }
    with open(os.path.join(OUT, "reliability.json"), "w",
              encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print("=" * 72)
    print("RELIABILITY · Теорема 13 (стохастический endurance)")
    print("=" * 72)
    print(f"  N={N}, Weibull(k={k}, lambda={lam}), trials={trials}")
    print(f"  mean: theory={mu_sum:.2f}, sim={sim_mu:.2f}")
    print(f"  var : theory={var_sum:.2f}, sim={sim_var:.2f}")
    print(f"  P(B < mu - 2sd): empirical={emp_tail:.5f}, Cantelli={cantelli:.5f}")
    print("RELIABILITY_OK")


if __name__ == "__main__":
    main()
