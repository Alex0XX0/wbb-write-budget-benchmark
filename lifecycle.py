"""Lifecycle-симуляция: когда система «умирает» (бюджет записи исчерпан).

Вопрос: сколько инференсов проживёт система, если каждая адаптация требует
перезаписи N ячеек массива? Ответ зависит от endurance и политики.

Правило (закон сохранения бюджета): WPI × N_inf ≤ endurance.
- readout_only: WPI = 0 -> N_inf = ∞ (бюджет не расходуется).
- full с адаптацией каждые A инференсов: WPI = N_params / A;
  N_inf(до отказа) = endurance × A / N_params.
- budgeted: часть бюджета на full, потом readout, потом смерть.

Монте-Карло: случайные отказы ячеек (endurance распределена логнормально),
система деградирует по мере накопления мёртвых ячеек.

Запуск: python3 lifecycle.py
"""

from __future__ import annotations

import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")

# Параметры, типичные для нашего сценария (readout 512×10 + 10 = 5130)
N_READOUT = 5130


def lifetime_inferences_full(endurance, n_params, adapt_every):
    """Полная пластичность: сколько инференсов до отказа бюджета.

    Каждая адаптация перезаписывает ВСЕ n_params ячеек, поэтому каждая
    ячейка получает ровно 1 запись за адаптацию. При однородном endurance
    срок = endurance адаптаций = endurance × adapt_every инференсов.
    n_params задаёт площадь/энергию записи, НЕ срок службы.
    """
    if adapt_every <= 0:
        return float("inf")
    return endurance * adapt_every


def lifetime_inferences_readout():
    return float("inf")


def lifetime_inferences_budgeted(endurance, n_params, adapt_every,
                                 budget_fraction=0.5):
    """Budgeted: тратим budget_fraction бюджета на full, потом readout.

    Режим full живёт endurance*budget_fraction*adapt_every/n_params инференсов,
    потом переключение в readout (∞). Итог — сумма (полный срок = ∞).
    Возвращает (до переключения, полный).
    """
    t_full = lifetime_inferences_full(endurance * budget_fraction,
                                      n_params, adapt_every)


def monte_carlo_full(endurance_mean, n_params, adapt_every, n_sims=1000,
                     cv=0.5, seed=0):
    """Монте-Карло: endurance каждой ячейки логнормальный.

    Система живёт, пока все n_params ячеек живы (для полной перезаписи
    нужны все). Возвращаем распределение срока службы в инференсах.
    """
    rng = np.random.default_rng(seed)
    sigma = np.sqrt(np.log(1 + cv ** 2))
    mu = np.log(endurance_mean) - 0.5 * sigma ** 2
    lifetimes = []
    for _ in range(n_sims):
        E = np.exp(rng.normal(mu, sigma, n_params))
        # срок каждой ячейки в перезаписях; инференсов до отказа = E*adapt_every
        lif = E * adapt_every
        lifetimes.append(float(lif.min()))  # слабое звено умирает первым
    lifetimes = np.array(lifetimes)
    return {
        "mean_inf": float(lifetimes.mean()),
        "median_inf": float(np.median(lifetimes)),
        "p5_inf": float(np.percentile(lifetimes, 5)),
        "p95_inf": float(np.percentile(lifetimes, 95)),
        "n_sims": n_sims,
    }


def main():
    adapters = {"каждый 1000 инф": 1000, "каждый 100 инф": 100,
                "каждый 10 инф": 10}
    endurances = {"RRAM 1e4": 1e4, "RRAM 1e5": 1e5,
                  "FeFET 1e4": 1e4, "FeFET 1e5": 1e5,
                  "PCM 1e8": 1e8, "MRAM 1e12": 1e12}

    print("=" * 78)
    print("LIFECYCLE · сколько живёт система до отказа (в инференсах)")
    print("=" * 78)
    print(f"readout_only: ∞ (0 записей, бюджет не расходуется)\n")

    table = {}
    for a_label, a in adapters.items():
        row = {}
        for e_label, e in endurances.items():
            t_full = lifetime_inferences_full(e, N_READOUT, a)
            mc = monte_carlo_full(e, N_READOUT, a, n_sims=500)
            row[e_label] = {
                "deterministic": round(t_full, 1),
                "mc_mean": round(mc["mean_inf"], 1),
                "mc_median": round(mc["median_inf"], 1),
                "mc_p5": round(mc["p5_inf"], 1),
            }
            print(f"  {a_label:<16} | {e_label:<10} | "
                  f"детерм: {t_full:>12.0f} | MC mean: {mc['mean_inf']:>12.0f} | "
                  f"MC p5: {mc['p5_inf']:>10.0f}")
        table[a_label] = row
        print()

    # ключевой сценарий для доклада: RRAM 1e5, адаптация каждые 1000 инференсов
    e1000 = lifetime_inferences_full(1e5, N_READOUT, 1000)
    print(f"Ключевой случай: RRAM endurance=1e5, адаптация каждые 1000 "
          f"инф → срок {e1000:.0f} инференсов = {e1000/1000/365:.3f} лет "
          f"(при 1000 инференсов/день)")

    # энергия записи за срок службы (полная пластичность vs readout)
    write_energy_j = 1e-12  # типичная 1 пДж на запись (PROTOCOL.md)
    n_adapt_full = e1000 / 1000                      # адаптаций за срок
    e_write_full = n_adapt_full * N_READOUT * write_energy_j
    print(f"Энергия записи full за срок: {n_adapt_full:.0f} адаптаций × "
          f"{N_READOUT} ячеек × 1 пДж = {e_write_full:.6f} Дж")
    print(f"Энергия записи readout_only за тот же срок: 0 Дж "
          f"(в SRAM, не в NVM)")

    res = {
        "n_readout": N_READOUT,
        "table": table,
        "readout_only": "inf",
        "key_case": {"endurance": 1e5, "adapt_every": 1000,
                     "lifetime_inf": e1000,
                     "lifetime_days": e1000 / 1000,
                     "lifetime_years": e1000 / 1000 / 365,
                     "write_energy_full_j": round(e_write_full, 6),
                     "write_energy_readout_j": 0.0},
    }
    with open(os.path.join(OUT, "lifecycle.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()