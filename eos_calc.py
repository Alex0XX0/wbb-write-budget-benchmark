"""Пересчёт EoS/ASN через hardware/scenarios.py (железная модель).

Раньше EoS=0.99985 и ASN=0.91 импортировались из модели S1. Теперь считаем
их на параметрической модели кристалла scenarios.py — те же формулы
площади и мощности, но из железа, а не из ручного расчёта.

Определения (PROTOCOL.md):
- ASN (Area of State/Neurons) = доля площади на состояние (SRAM) от всей
  площади кристалла: area_sram / area_total. «Молчащие» нейроны занимают
  SRAM состояния — это и есть «площадь удержания тишины».
- EoS (Energy of Silence) = доля энергии, НЕ потраченной на вычисления
  (синаптические события + маршрутизация спайков зависят от активности;
  статика/логика/утечка тратятся всегда, в том числе на молчащие
  элементы): 1 − W_compute/W_total.

Считаем на: (1) дефолтной точке проекта (1e6 нейронов, 1e12 синапсов),
(2) лучшей точке в 20 кВт, (3) канонической сбалансированной B.

Запуск: python3 eos_calc.py
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
NEURO = os.path.abspath(os.path.join(HERE, "..", "НЕЙРОМОРФ-ПОРТ"))
sys.path.insert(0, NEURO)
sys.path.insert(0, os.path.join(NEURO, "hardware"))

import scenarios as S   # noqa: E402
import model as M       # noqa: E402


def compute(point):
    area_total = point["area_cm2"]
    area_sram = point["area_sram_cm2"]
    asn = area_sram / area_total if area_total > 0 else np.nan

    # вычислительная мощность = синаптические события + маршрутизация спайков
    w_compute = (point["W_syn_per_die"] + point["W_route_per_die"]) * point["dies"]
    w_total = point["W_total"]
    eos = 1.0 - w_compute / w_total if w_total > 0 else np.nan
    return {"asn": float(asn), "eos": float(eos),
            "area_total_cm2": float(area_total),
            "area_sram_cm2": float(area_sram),
            "w_total": float(w_total), "w_compute": float(w_compute)}


def main():
    pts = []
    # 1. дефолт проекта
    d = S.evaluate(M.NEURONS_PER_DIE, 1e12, 2)
    pts.append(("дефолт проекта (1e6 н, 1e12 c, 2 бита)", compute(d)))
    # 2. лучшая 20 кВт
    all_p = S.sweep()
    best = S.best_20kW(all_p)
    if best:
        pts.append((f"лучшая 20 кВт ({best['neurons']:.0e} н, "
                    f"{best['synapses']:.0e} c)", compute(best)))
    # 3. сбалансированная B (1e7 н, 1e10 c)
    b = S.evaluate(1e7, 1e10, 2)
    pts.append(("сбалансированная B (1e7 н, 1e10 c)", compute(b)))
    # 4. плотная C (1e8 н, 1e11 c)
    c = S.evaluate(1e8, 1e11, 2)
    pts.append(("плотная C (1e8 н, 1e11 c)", compute(c)))

    rows = [{"point": name, **metrics} for name, metrics in pts]
    res = {"rows": rows, "prev_S1": {"eos": 0.99985, "asn": 0.91}}
    with open(os.path.join(OUT, "eos_calc.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    print("=" * 66)
    print("EoS / ASN · пересчёт на железной модели scenarios.py")
    print("=" * 66)
    print(f"  {'точка':<38}{'ASN':>8}{'EoS':>10}")
    for name, m in pts:
        print(f"  {name:<38}{m['asn']:>8.4f}{m['eos']:>10.6f}")
    print(f"\n  ранее из S1: ASN=0.91, EoS=0.99985")
    print(f"  подтверждение: {'ДА' if abs(rows[0]['asn'] - 0.91) < 0.05 else 'НЕТ'} "
          f"(дефолт), EoS близко к 0.99985: "
          f"{'ДА' if abs(rows[0]['eos'] - 0.99985) < 0.02 else 'НЕТ'}")


if __name__ == "__main__":
    main()