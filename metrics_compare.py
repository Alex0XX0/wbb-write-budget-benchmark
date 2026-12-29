"""Метрики сравниваются: где WPI/EoS дают ДРУГОЙ ответ, чем TOPS/W.

Уязвимость 6: «это переименование idle power / записей на инференс».

Доказательство новизны: строим две гипотетические системы A и B с
ОДИНАКОВЫМ TOPS/W (энергия на вычисление), но разным:
- WPI (у A 0 записей, у B много) ⇨ A выигрывает по нашему протоколу;
- EoS (у A 0.99, у B 0.5) ⇨ A «тихая», B «шумная».

Классика: по TOPS/W системы равны, вердикт «равны». По WPI/EoS — A
доминирует. Если бы WPI/EoS были старыми метриками, ответы бы совпадали —
а они не совпадают, значит метрики несут новую информацию.

Запуск: python3 metrics_compare.py
"""

from __future__ import annotations

import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")


def tops_per_watt(ops, energy_j):
    return ops / energy_j if energy_j > 0 else float("inf")


def verdict_tops_per_watt(d, threshold=1.0):
    """Классика: сравниваем TOPS/W, разница < порога => равны."""
    a, b = d["tops_per_watt"]
    r = a / b if b > 0 else float("inf")
    if abs(r - 1.0) < threshold:
        return "равны"
    return "A лучше" if a > b else "B лучше"


def verdict_wbb(d):
    """Наш протокол: сначала WPI (0 лучше), потом EoS."""
    a_wpi, b_wpi = d["wpi"]
    if a_wpi < b_wpi:
        return "A лучше (WPI)"
    if a_wpi > b_wpi:
        return "B лучше (WPI)"
    a_eos, b_eos = d["eos"]
    if a_eos < b_eos:
        return "A лучше (EoS)"
    if a_eos > b_eos:
        return "B лучше (EoS)"
    return "равны"


def main():
    # Две системы: одинаковое число операций и энергии на инференс,
    # но A — readout-архитектура (0 записей, тихая), B — пластичная (много записей, шумная)
    A = {"ops": 1e6, "energy_j": 1e-3, "wpi": 0.0, "eos": 0.98}
    B = {"ops": 1e6, "energy_j": 1e-3, "wpi": 1.0, "eos": 0.55}

    d = {
        "A": A, "B": B,
        "wpi": [A["wpi"], B["wpi"]],
        "eos": [A["eos"], B["eos"]],
        "tops_per_watt": [tops_per_watt(A["ops"], A["energy_j"]),
                          tops_per_watt(B["ops"], B["energy_j"])],
    }
    vt = verdict_tops_per_watt(d, threshold=0.05)
    vw = verdict_wbb(d)

    res = {
        "A": A, "B": B,
        "tops_per_watt": d["tops_per_watt"],
        "verdict_tops_per_watt": vt,
        "verdict_wbb": vw,
        "different_answer": vt != vw,
    }
    with open(os.path.join(OUT, "metrics_compare.json"), "w",
              encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    print("=" * 68)
    print("METRICS COMPARE · одинаковый TOPS/W, разный вердикт")
    print("=" * 68)
    print(f"  {'':12} {'ops':>10} {'E, Дж':>8} {'TOPS/W':>10} {'WPI':>6} {'EoS':>6}")
    for name, s in (("A", A), ("B", B)):
        print(f"  {name:12} {s['ops']:>10} {s['energy_j']:>8} "
              f"{tops_per_watt(s['ops'], s['energy_j']):>10.0f} "
              f"{s['wpi']:>6} {s['eos']:>6}")
    print(f"\n  TOPS/W: A и B {'равны' if d['tops_per_watt'][0]==d['tops_per_watt'][1] else 'разные'}")
    print(f"  вердикт TOPS/W: {vt}")
    print(f"  вердикт WBB (WPI→EoS): {vw}")
    print(f"  разные ответы? {res['different_answer']}")
    print("\n  Вывод: WPI/EoS несут информацию, которой нет в TOPS/W.")


if __name__ == "__main__":
    main()