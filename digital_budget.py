"""WBB · Два бюджета: NVM-массив и цифровой readout.

Закон покомпонентный:
    total_nvm ≤ Σ_i E_i,        total_dig ≤ Σ_j E_j^dig

Записи в цифровую readout-голову (SRAM/DRAM) не расходуют бюджет NVM,
но ограничены собственным ресурсом. Моделируем WOD-RF: пока в NVM есть
бюджет, адаптация пишет k_nvm ячеек; после исчерпания — только k_dig
ячеек цифровой головы. Считаем оба счётчика и срок до остановки.

Запуск: python3 digital_budget.py
"""

from __future__ import annotations

import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")


class Array:
    """Массив ячеек с endurance E; запись — только в живые ячейки."""

    def __init__(self, n: int, E: int):
        self.n = n
        self.E = E
        self.counts = np.zeros(n, dtype=np.int64)
        self.pos = 0

    @property
    def budget(self) -> int:
        return int(self.n * self.E)

    @property
    def total(self) -> int:
        return int(self.counts.sum())

    def write(self, k: int) -> int:
        """Пишет до k успешных записей в живые ячейки (round-robin)."""
        written = 0
        for _ in range(k):
            if self.total >= self.budget:
                break
            tries = 0
            while self.counts[self.pos % self.n] >= self.E and tries < self.n:
                self.pos = (self.pos + 1) % self.n
                tries += 1
            if tries >= self.n:
                break
            self.counts[self.pos % self.n] += 1
            self.pos = (self.pos + 1) % self.n
            written += 1
        return written


def simulate(n_inf, A, k_nvm, k_dig, nvm_n, nvm_E, dig_n, dig_E):
    nvm = Array(nvm_n, nvm_E)
    dig = Array(dig_n, dig_E)
    nvm_w = dig_w = 0
    t_nvm_exhaust = t_dig_exhaust = None

    steps = n_inf // A
    for step in range(1, steps + 1):
        t = step * A
        if nvm.total < nvm.budget:
            nvm_w += nvm.write(k_nvm)
            if nvm.total >= nvm.budget and t_nvm_exhaust is None:
                t_nvm_exhaust = t
        elif dig.total < dig.budget:
            dig_w += dig.write(k_dig)
            if dig.total >= dig.budget and t_dig_exhaust is None:
                t_dig_exhaust = t
        if nvm.total >= nvm.budget and dig.total >= dig.budget:
            break

    stopped_by = "n_inf"
    if nvm.total >= nvm.budget and dig.total >= dig.budget:
        stopped_by = "both"
    elif nvm.total >= nvm.budget and dig.total < dig.budget:
        stopped_by = "nvm (readout continues)"

    return {
        "nvm_budget": nvm.budget,
        "nvm_writes": nvm_w,
        "nvm_bu": round(nvm.total / nvm.budget, 4),
        "dig_budget": dig.budget,
        "dig_writes": dig_w,
        "dig_bu": round(dig.total / dig.budget, 4),
        "lifetime_inf": steps * A if stopped_by == "n_inf" else max(
            t_nvm_exhaust or 0, t_dig_exhaust or 0),
        "t_nvm_exhaust": t_nvm_exhaust,
        "t_dig_exhaust": t_dig_exhaust,
        "stopped_by": stopped_by,
        "invariant_ok": (nvm.total <= nvm.budget and dig.total <= dig.budget),
    }


def main():
    # N=100, E=100 → бюджет NVM 10 000; k_nvm=10, адаптация каждые A=10 инф.
    # Цифровая голова: D=100, k_dig=10.
    scenarios = [
        ("dig_1e6 (SRAM-подобный)", 100, 10**6),
        ("dig_500", 100, 500),
        ("dig_10", 100, 10),
    ]
    rows = []
    for name, dig_n, dig_E in scenarios:
        r = simulate(
            n_inf=300000, A=10, k_nvm=10, k_dig=10,
            nvm_n=100, nvm_E=100, dig_n=dig_n, dig_E=dig_E,
        )
        r["scenario"] = name
        assert r["invariant_ok"], r
        rows.append(r)

    res = {
        "nvm": {"n": 100, "E": 100, "budget": 10000},
        "policy": "WOD-RF: NVM until exhausted, then digital readout; "
                  "k_nvm=k_dig=10 per adaptation every A=10 inferences",
        "rows": rows,
    }
    with open(os.path.join(OUT, "digital_budget.json"), "w",
              encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    print("=" * 78)
    print("DIGITAL BUDGET · покомпонентный закон: NVM + цифровой readout")
    print("=" * 78)
    print(f"  NVM: 100 ячеек × E=100 → бюджет 10 000; k_nvm=10, A=10")
    print(f"  {'сценарий':<24} {'NVM writes':>10} {'NVM BU':>7} "
          f"{'DIG writes':>10} {'DIG BU':>7} {'жизнь, инф':>10}  остановлен")
    for r in rows:
        print(f"  {r['scenario']:<24} {r['nvm_writes']:>10} {r['nvm_bu']:>7.4f} "
              f"{r['dig_writes']:>10} {r['dig_bu']:>7.4f} "
              f"{r['lifetime_inf']:>10}  {r['stopped_by']}")
    print("\n  Вывод: каждый компонент упирается в собственный бюджет;")
    print("  записи в цифровой readout не расходуют NVM-бюджет, а инвариант")
    print("  выполняется покомпонентно (total_nvm ≤ ΣE_i, total_dig ≤ ΣE_j^dig).")


if __name__ == "__main__":
    main()
