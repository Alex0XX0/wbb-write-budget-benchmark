#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Исчерпывающий поиск контрпримеров к закону бюджета записи.

Для малых N, E перебираются ВСЕ последовательности попыток записи длины L.
Проверяется:
  * factual = Σ min(attempts_i, E_i) ≤ ΣE_i;
  * total никогда не превышает бюджет;
  * при достижении бюджета срабатывает fallback и дальнейшие попытки не пишут;
  * попытки (attempted) могут быть больше бюджета — это не нарушение.

Запуск: python3 exhaustive_counterexample.py
Выход: out/exhaustive_results.json + печать.
"""
from __future__ import annotations

import itertools
import json
import os


def run_homogeneous(N: int, E: int, L: int):
    states = 0
    violations = 0
    attempts_total = 0
    for seq in itertools.product(range(N), repeat=L):
        cnt = [0] * N
        total = 0
        mode = "learn"
        for cell in seq:
            attempts_total += 1
            if mode == "learn" and cnt[cell] < E:
                cnt[cell] += 1
                total += 1
            if total >= N * E:
                mode = "fallback"
            states += 1
            if total > N * E:
                violations += 1
            if sum(cnt) != total:
                violations += 1
            if mode == "fallback" and total != N * E:
                violations += 1
    return {"N": N, "E": E, "L": L, "states": states,
            "attempts": attempts_total, "violations": violations}


def run_heterogeneous(Evec, L: int):
    N = len(Evec)
    cap = sum(Evec)
    states = 0
    violations = 0
    for seq in itertools.product(range(N), repeat=L):
        cnt = [0] * N
        total = 0
        for cell in seq:
            if cnt[cell] < Evec[cell]:
                cnt[cell] += 1
                total += 1
            states += 1
            if total > cap:
                violations += 1
            if sum(cnt) != total:
                violations += 1
    return {"E": list(Evec), "N": N, "L": L, "cap": cap,
            "states": states, "violations": violations}


def main():
    os.makedirs("out", exist_ok=True)
    runs = []
    # однородные: N 1..4, E 1..4, длина 6..10
    for N in range(1, 5):
        for E in range(1, 5):
            for L in (6, 8, 10):
                if N ** L > 2_000_000:
                    continue
                runs.append(("hom", run_homogeneous(N, E, L)))
    # разнородные: N=3, E_i ∈ {1,2,3}, длина 8
    for Evec in itertools.product((1, 2, 3), repeat=3):
        runs.append(("het", run_heterogeneous(Evec, 8)))

    total_states = sum(r[1]["states"] for r in runs)
    total_viol = sum(r[1]["violations"] for r in runs)
    out = {"runs": len(runs), "states": total_states, "violations": total_viol,
           "results": [r[1] for r in runs]}
    with open("out/exhaustive_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    print("=" * 68)
    print("EXHAUSTIVE · перебор всех последовательностей попыток")
    print("=" * 68)
    for kind, r in runs[:6]:
        print(f"  {kind} N={r.get('N')} E={r.get('E')} L={r['L']}: "
              f"состояний {r['states']:,}, нарушений {r['violations']}")
    print(f"  ... всего прогонов: {len(runs)}")
    print(f"  всего состояний: {total_states:,}")
    print(f"  нарушений: {total_viol}")
    print("  [OK] контрпримеров не найдено" if total_viol == 0
          else "  [FAIL] есть нарушения")
    return 0 if total_viol == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
