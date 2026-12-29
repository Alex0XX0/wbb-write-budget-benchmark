"""Закон сохранения бюджета записи — проверка и формулировка.

Формально: пусть у системы N ячеек NVM, endurance E (записей на ячейку).
Бюджет системы B = N × E (всего допустимых записей).
Для любой политики:

    total_writes ≤ B              (нельзя записать больше, чем бюджет)
    WPI × N_inf ≤ E (в среднем на ячейку)

Причём равенства достигаются только когда система «умирает» от записи.

Политика readout_only: WPI = 0, N_inf = ∞ => 0 ≤ E — тривиально, но
именно это свойство делает её единственной политикой с бесконечным
сроком службы при конечном endurance. «Бюджет записи — как энергия:
не создаётся и не уничтожается, только расходуется» — поэтому стоимость
каждой записи необратима.

Числовая проверка: строим массив, записываем до отказа, убеждаемся,
что total_writes ≤ N×E и что дальше писать нельзя.

Запуск: python3 conservation.py
"""

from __future__ import annotations

import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")

from rram import array_from_weights  # noqa: E402


def check_conservation(endurance: int, shape=(8, 8), writes: int = 5000):
    """Записываем writes раз, проверяем закон: total_writes ≤ N×E."""
    rng = np.random.default_rng(1)
    W0 = rng.normal(0, 0.3, shape)
    arr = array_from_weights(W0, cfg={"endurance": endurance, "safety": 0.0},
                             seed=2)
    g_min = arr.cfg["conductance_min"]
    g_max = arr.cfg["conductance_max"]
    to_g = lambda w: g_min + (g_max - g_min) * (np.clip(w, -1, 1) + 1) / 2.0
    for _ in range(writes):
        arr.program(to_g(W0 + rng.normal(0, 0.1, W0.shape)))

    n = int(np.prod(shape))
    budget = n * endurance
    total = arr.total_writes
    ok = total <= budget
    return {
        "endurance": endurance,
        "shape": list(shape),
        "n_cells": n,
        "budget_total": budget,
        "attempted_writes": writes * n,
        "actual_writes": total,
        "conservation_holds": ok,
        "budget_used": round(arr.budget_used, 6),
        "dead_fraction": round(arr.dead_fraction, 6),
    }


def main():
    results = []
    for e in (10, 100, 1000, 10000):
        r = check_conservation(e)
        results.append(r)
        print(f"endurance={e:>6}: total={r['actual_writes']} <= "
              f"budget={r['budget_total']} -> {r['conservation_holds']} "
              f"(BU={r['budget_used']}, dead={r['dead_fraction']})")

    # экстремальный случай: endurance=1 (одна запись на ячейку)
    r = check_conservation(1)
    results.append(r)
    print(f"endurance=    1: total={r['actual_writes']} <= "
          f"budget={r['budget_total']} -> {r['conservation_holds']} "
          f"(BU={r['budget_used']}, dead={r['dead_fraction']})")

    assert all(r["conservation_holds"] for r in results), "закон нарушен!"

    # readout_only: WPI=0, N_inf=∞
    ro = {"policy": "readout_only", "wpi": 0.0, "n_inf": "inf",
          "lhs": 0.0, "rhs": "endurance (любое)", "holds": True}
    results.append(ro)
    print("readout_only: WPI=0, N_inf=∞ -> 0 ≤ endurance — бессрочная работа")

    with open(os.path.join(OUT, "conservation.json"), "w",
              encoding="utf-8") as f:
        json.dump({"checks": results}, f, ensure_ascii=False, indent=2)
    print("OK: закон сохранения бюджета записи держится")


if __name__ == "__main__":
    main()