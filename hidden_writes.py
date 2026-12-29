"""Hidden writes / disturbance: возмущение соседних ячеек при записи.

Из ресёрча (30.11.2026): IBM Zurich (ReRAM in-memory train) показывает, что
обновление ячейки disturb-импульсами возмущает СОСЕДНИЕ ячейки («hidden
writes»). Их никто не учитывает в бюджете. Мы это формализуем.

Закон сохранения уточняется:
    total_eff_writes  = total_writes + hidden_writes
    hidden_writes     = disturbance_rate × total_writes × N_neighbors
    total_eff_writes ≤ N × E   (бюджет расходуется и на явные, и на скрытые записи)

ВАЖНО (после аудита 29.12.2026): ячейка не может «умереть сильнее», чем E,
поэтому effective изнашивание каждой ячейки = min(explicit_i + hidden_i, E)
(аксиома A6: dead cell is dead). Без этого усечения формула при насыщении
давала бы total_eff = (1 + disturbance·N_neighbors)·N·E > N·E и противоречила
бы закону — это было ошибкой текста, а не закона. Инвариант:
    Σ_i min(w_i + h_i, E_i) ≤ Σ E_i
следует из min(x, E_i) ≤ E_i для каждого слагаемого.

Для readout-only: total_writes = 0 → hidden_writes = 0 → бюджет не расходуется
вообще. Для full-пластичности: каждая явная запись тянет скрытые → реальный
износ массива ВЫШЕ номинального → срок жизни короче, чем кажется.

Проверяем на модели: сколько реально ячеек изнашивается при явном бюджете B,
и как это меняет BU (budget utilization) и срок жизни.

Запуск: python3 hidden_writes.py
"""

from __future__ import annotations

import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")


def simulate(N, E, total_writes, disturbance_rate=0.0,
             n_neighbors=1, seed=0):
    """Симуляция износа массива с учётом hidden writes.

    N ячеек, endurance E. total_writes явных записей распределяются по
    ячейкам равномерно. Каждая явная запись в ячейку дополнительно
    disturb-воздействует на n_neighbors соседей с вероятностью
    disturbance_rate (это скрытые записи в соседние ячейки).

    Возвращает: явные/скрытые/эффективные записи, BU, долю мёртвых ячеек.
    """
    rng = np.random.default_rng(seed)
    # распределение явных записей по ячейкам (равномерно, с шумом)
    counts = np.zeros(N, dtype=np.float64)
    per_cell = total_writes / N
    counts += per_cell
    # шум распределения (случайность, какая ячейка сколько раз писалась)
    noise = rng.normal(0, per_cell * 0.3, N)
    counts += noise
    counts = np.clip(counts, 0, None)

    hidden = np.zeros(N, dtype=np.float64)
    if disturbance_rate > 0 and N > 1:
        # соседи по кольцу: каждая явная запись в ячейку j disturb-ит соседей j±d
        offs = []
        for d in range(1, n_neighbors // 2 + 1):
            offs += [d, -d]
        if n_neighbors % 2 == 1:
            offs.append(n_neighbors // 2 + 1)
        neighbor_counts = np.zeros(N, dtype=np.float64)
        for off in offs:
            neighbor_counts += np.roll(counts, off)
        hidden = disturbance_rate * neighbor_counts
    # A6 (dead cell is dead): изнашивание ячейки = min(явные + скрытые, E).
    # Это не глобальное усечение: инвариант Σ min(w_i + h_i, E_i) ≤ Σ E_i
    # следует из per-cell ограничения и остаётся содержательным.
    eff = np.minimum(counts + hidden, E)
    budget = N * E
    dead = eff >= E
    bu = eff.sum() / budget if budget > 0 else 0.0
    return {
        "explicit": float(counts.sum()),
        "hidden": float(hidden.sum()),
        "effective": float(eff.sum()),
        "bu": float(min(bu, 1.0)),
        "dead_fraction": float(dead.mean()),
        "budget": float(budget),
    }


def main():
    N, E = 5130, 100
    explicit_budget = [0, 100, 1000, 10000, 100000, 640000]
    rows = []
    for w in explicit_budget:
        base = simulate(N, E, w, disturbance_rate=0.0)
        with_d = simulate(N, E, w, disturbance_rate=0.1, n_neighbors=2)
        rows.append({
            "explicit_writes": w,
            "bu_no_disturbance": round(base["bu"], 4),
            "bu_with_disturbance": round(with_d["bu"], 4),
            "hidden": round(with_d["hidden"]),
            "dead_no_disturbance": round(base["dead_fraction"], 4),
            "dead_with_disturbance": round(with_d["dead_fraction"], 4),
        })

    res = {"N": N, "E": E, "disturbance_rate": 0.1, "n_neighbors": 2,
           "rows": rows}
    with open(os.path.join(OUT, "hidden_writes.json"), "w",
              encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    print("=" * 72)
    print("HIDDEN WRITES · disturbance-возмущение соседей при записи")
    print("=" * 72)
    print(f"  массив {N} ячеек, endurance {E}, disturbance 10%, соседей 2")
    print(f"  {'явные':>9} {'BU (без)':>9} {'BU (с disturb)':>14} "
          f"{'скрытые':>9} {'мертвы (без)':>12} {'мертвы (с)':>11}")
    for r in rows:
        print(f"  {r['explicit_writes']:>9} {r['bu_no_disturbance']:>9.4f} "
              f"{r['bu_with_disturbance']:>14.4f} {r['hidden']:>9} "
              f"{r['dead_no_disturbance']:>12.4f} {r['dead_with_disturbance']:>11.4f}")
    print("\n  Вывод: hidden writes двигают BU к 1.0 и жгут ячейки быстрее.")
    print("  readout-only (0 явных) → hidden=0 → бюджет не расходует вообще.")


if __name__ == "__main__":
    main()