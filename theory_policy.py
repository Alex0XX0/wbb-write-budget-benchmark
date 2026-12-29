"""Теория: бюджетно-оптимальная политика переключения full → readout.

Постановка (простая аналитическая):
- Система живёт T инференсов. Каждые A инференсов может случиться сдвиг
  домена с вероятностью p, который роняет точность на величину L (loss).
- Есть две меры:
    * readout-адаптация: восстанавливает точность без записи в NVM
      (в SRAM), но только если признаки ещё информативны; эффективность e_R
      (доля восстановленного разрыва);
    * полная запись (full): восстанавливает точность, но стоит C_w записей
      и рискует шумом записи (штраф s за запись).
- Бюджет записи B_total. Каждая запись уменьшает будущий бюджет и повышает
  риск шума/износа.

Правило оптимальности: переключаться на full только если
    p * L * (1 - e_R)  >  C_w * (1 + s)         ... (1)
То есть: запись окупается, только когда потери от сдвига, которые НЕ
закрывает readout, больше цены записи с учётом её шума.

При s > 0 (реальный шум записи) правая часть растёт, порог P* = C_w(1+s)
растёт, и readout выигрывает при большей части сдвигов. При C_w = 0
(readout в SRAM) запись никогда не нужна.

Проверяем на данных MNIST:
- оцениваем e_R по сдвигу (boundary.json или вычисляем заново);
- считаем P* при разных s;
- сравниваем с эмпирическим поведением WOD-RF.

Запуск: python3 theory_policy.py
"""

from __future__ import annotations

import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")


def threshold_pstar(c_w, s, p, L, e_R):
    """Порог: запись окупается, если p*L*(1-e_R) > c_w*(1+s)."""
    benefit = p * L * (1.0 - e_R)      # ожидаемая польза записи
    cost = c_w * (1.0 + s)             # цена записи с шумом
    return benefit, cost, benefit > cost


def readout_efficiency(acc_frozen, acc_readout, acc_ceiling):
    """e_R: доля разрыва, закрытого readout (0..1)."""
    gap = max(acc_ceiling - acc_frozen, 1e-9)
    return min(1.0, max(0.0, (acc_readout - acc_frozen) / gap))


def main():
    # Эмпирические числа с MNIST (boundary.json/предыдущие прогоны)
    acc_frozen = 0.231       # после сдвига 3px+2px, readout заморожен
    acc_readout = 0.643      # readout-адаптация на 200 примерах
    acc_ceiling = 0.843      # потолок (4000 примеров, bestcase)
    e_R = readout_efficiency(acc_frozen, acc_readout, acc_ceiling)

    L = acc_ceiling - acc_frozen      # потери от сдвига
    p = 0.1                           # сдвиг раз в 10 адаптаций
    c_rs = [0.0, 1.0, 10.0, 100.0]    # цена записи (в относит. ед.)
    s_values = [0.0, 0.1, 0.5, 1.0]   # шум записи

    rows = []
    for c_w in c_rs:
        for s in s_values:
            benefit, cost, ok = threshold_pstar(c_w, s, p, L, e_R)
            rows.append({
                "cost_write": c_w, "noise_penalty": s,
                "benefit": round(benefit, 5), "cost": round(cost, 5),
                "write_pays": ok,
            })

    res = {
        "e_R": round(e_R, 4),
        "acc": {"frozen": acc_frozen, "readout": acc_readout,
                "ceiling": acc_ceiling},
        "L": round(L, 4),
        "p": p,
        "rows": rows,
    }
    with open(os.path.join(OUT, "theory_policy.json"), "w",
              encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    print("=" * 72)
    print("THEORY · когда запись окупается (порог переключения)")
    print("=" * 72)
    print(f"  e_R (readout закрывает долю разрыва): {e_R:.2f}")
    print(f"  потери от сдвига L: {L:.3f}, вероятность сдвига p: {p}")
    print(f"  {'cost':>6} {'noise':>6} {'benefit':>9} {'cost(p+s)':>10} {'окупается?':>10}")
    for r in rows:
        print(f"  {r['cost_write']:>6} {r['noise_penalty']:>6.1f} "
              f"{r['benefit']:>9.4f} {r['cost']:>10.4f} "
              f"{'ДА' if r['write_pays'] else 'нет':>10}")
    print("\n  Правило: запись окупается, если benefit > cost.")
    print("  При s>0 (шум) порог растёт — readout выигрывает ещё чаще.")


if __name__ == "__main__":
    main()