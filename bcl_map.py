"""Budget-Constrained Learning (BCL): точность при лимите записей.

Числа загружаются из out/wod_fallback.json (один протокол: потоковый сдвиг,
2000 инференсов) — без рукописных констант и без смешивания протоколов.
Политики: readout_only (0 записей), wod_rf (5140 записей), full (1 028 000).

При L ниже измеренного числа записей политика не может выйти на свой уровень:
кривая линейно интерполируется от readout (L=0) к измеренному значению
(L=writes). Это иллюстративная граница допустимости, а не новая модель.

Запуск: python3 bcl_map.py
"""

from __future__ import annotations

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")


def load():
    with open(os.path.join(OUT, "wod_fallback.json"), encoding="utf-8") as f:
        d = json.load(f)
    return {r["policy"]: r for r in d["rows"]}


def curve(row, L, ro):
    """readout constant; иначе линейно от readout при L=0 до acc при L>=writes."""
    if row["writes"] == 0:
        return row["acc"]
    if L >= row["writes"]:
        return row["acc"]
    return ro + (row["acc"] - ro) * (L / row["writes"])


def main():
    rows = load()
    ro = rows["readout_only"]["acc"]
    budgets = [0, 10, 100, 500, 1000, 2000, 5140, 10000, 100000, 1028000]
    out_rows = []
    for L in budgets:
        r = {k: curve(rows[k], L, ro)
             for k in ("readout_only", "wod_rf", "full")}
        best = max(r, key=r.get)
        out_rows.append({
            "budget": L,
            "readout": round(r["readout_only"], 4),
            "wod_rf": round(r["wod_rf"], 4),
            "full": round(r["full"], 4),
            "best": best,
        })

    res = {
        "rows": out_rows,
        "source": "out/wod_fallback.json",
        "note": "интерполяция при L<writes; один протокол (поток 0→10px); "
                "числа не смешиваются со stats.json",
    }
    with open(os.path.join(OUT, "bcl_map.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    print("=" * 70)
    print("BCL MAP · точность при лимите бюджета записей")
    print("=" * 70)
    print(f"  {'бюджет':>8} {'readout':>9} {'wod_rf':>8} {'full':>8}  {'лучший':>8}")
    for r in out_rows:
        print(f"  {r['budget']:>8} {r['readout']:>9.4f} {r['wod_rf']:>8.4f} "
              f"{r['full']:>8.4f}  {r['best']:>8}")
    print("\n  Вывод: при L=0 все равны readout; при L≥5140 wod_rf выходит")
    print("  на свой уровень; full доступен только при L≈1e6 (полная пластичность).")


if __name__ == "__main__":
    main()
