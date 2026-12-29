"""Независимые проверки пакета WBB.

Запуск:  python3 tests.py
Всё должно упасть (assert), если что-то сломано. Собирает сводку.

Проверяем:
1. Формулы метрик (metrics.py) — базовые и предельные случаи.
2. Модель RRAM (rram.py): деградация, отказ при исчерпании endurance.
3. Политики (policies.py): счётчики записей, WPI=0 у readout.
4. Детерминизм: одинаковый seed -> одинаковый результат.
5. Сходимость readout: с ростом шагов качество не падает.
"""

from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import metrics          # noqa: E402
import policies         # noqa: E402
import rram             # noqa: E402

CHECKS: list[tuple[str, bool]] = []


def check(name: str, fn) -> None:
    try:
        fn()
        CHECKS.append((name, True))
        print(f"  [OK] {name}")
    except AssertionError as e:
        CHECKS.append((name, False))
        print(f"  [FAIL] {name}: {e}")


# --- 1. метрики ---
def t_metrics_basic():
    assert metrics.w_max(100, 0.0) == 100
    assert metrics.w_max(100, 0.1) == 90
    assert metrics.wpi(0, 10) == 0.0
    assert metrics.bu(90, 90) == 1.0
    assert metrics.asn(0, 10) == 0.0
    assert metrics.eos(1.0, 1.0) == 1.0
    assert metrics.teos_from_stats(1.0, 1.0) == 0.5
    a = metrics.teos_from_stats(0.1, 0.9)
    c = metrics.teos_from_stats(0.9, 0.1)
    assert a < c


def t_metrics_limits():
    assert metrics.wpi(0, 1) == 0.0
    assert metrics.bu(1, 1) == 1.0
    assert metrics.asn(0, 1) == 0.0
    assert metrics.eos(0.0, 0.0001) == 0.0


# --- 2. RRAM ---
def t_rram_degradation():
    rng = np.random.default_rng(1)
    W0 = rng.normal(0, 0.3, (8, 8))
    arr = rram.array_from_weights(W0, cfg={"endurance": 10, "safety": 0.0}, seed=2)
    g_min = arr.cfg["conductance_min"]
    g_max = arr.cfg["conductance_max"]
    to_g = lambda w: g_min + (g_max - g_min) * (np.clip(w, -1, 1) + 1) / 2.0
    for _ in range(50):
        arr.program(to_g(W0 + rng.normal(0, 0.1, W0.shape)))
    assert arr.dead_fraction > 0, "endurance 10 при 50 записях -> должны умереть"
    assert arr.budget_used >= 1.0, "бюджет должен быть исчерпан"
    # после отказа дальнейшая запись даёт 0 фактических записей
    before = arr.total_writes
    arr.program(to_g(W0))
    assert arr.total_writes == before, "мёртвые ячейки не записываются"


def t_rram_budget():
    arr = rram.Array((4, 4), cfg={"endurance": 100, "safety": 0.1}, seed=0)
    assert arr.budget_used == 0.0
    g_min = arr.cfg["conductance_min"]
    g_max = arr.cfg["conductance_max"]
    arr.program(np.full((4, 4), (g_min + g_max) / 2))
    # одна запись на ячейку = 1/90 от бюджета
    assert abs(arr.budget_used - 16 / (16 * 90)) < 1e-6


# --- 3. политики (демо на синтетике) ---
def _synth():
    rng = np.random.default_rng(0)
    X = rng.normal(0, 1, (200, 8)).astype(np.float32)
    y = (X[:, 0] > 0).astype(np.int64)
    Xte = rng.normal(0, 1, (50, 8)).astype(np.float32)
    yte = (Xte[:, 0] > 0).astype(np.int64)

    def fit_readout(R, y_, steps=100):
        W = np.zeros((8, 2), np.float32)
        b = np.zeros(2, np.float32)
        Y = np.eye(2)[y_]
        lr = 0.1
        for _ in range(steps):
            z = R @ W + b
            z -= z.max(1, keepdims=True)
            p = np.exp(z); p /= p.sum(1, keepdims=True)
            dz = (p - Y) / len(Y)
            W -= lr * R.T @ dz
            b -= lr * dz.sum(0)
        return W, b

    def fit_full(X_, y_, epochs=5):
        return fit_readout(X_, y_, steps=epochs * 20)

    def acc(model, X_, y_):
        W, b = model
        return float((np.argmax(X_ @ W + b, 1) == y_).mean())

    return X, y, Xte, yte, fit_readout, fit_full, acc


def t_policies_writecounts():
    X, y, Xte, yte, fr, ff, ac = _synth()
    r1 = policies.run_policy_full(ff, ac, X, y, Xte, yte, epochs=3, array_size=16)
    r2 = policies.run_policy_readout(fr, ac, X, y, Xte, yte, steps=40, array_size=16)
    r3 = policies.run_policy_budgeted(ff, fr, ac, X, y, Xte, yte,
                                      epochs=3, steps=40, array_size=16,
                                      budget_ratio=0.3)
    assert r1.writes == 48
    assert r2.writes == 0
    assert r2.wpi == 0.0
    assert 0 < r3.writes < r1.writes


# --- 4. детерминизм ---
def t_determinism():
    X, y, Xte, yte, fr, ff, ac = _synth()
    r2a = policies.run_policy_readout(fr, ac, X, y, Xte, yte, steps=40, array_size=16)
    r2b = policies.run_policy_readout(fr, ac, X, y, Xte, yte, steps=40, array_size=16)
    assert r2a.acc == r2b.acc


# --- 5. сходимость readout ---
def t_readout_convergence():
    X, y, Xte, yte, fr, ff, ac = _synth()
    a10 = policies.run_policy_readout(fr, ac, X, y, Xte, yte, steps=10, array_size=16).acc
    a200 = policies.run_policy_readout(fr, ac, X, y, Xte, yte, steps=200, array_size=16).acc
    assert a200 >= a10 - 1e-9, "больше шагов не должно ухудшать"


# --- 6. закон сохранения бюджета записи ---
def t_conservation():
    from conservation import check_conservation
    for e in (1, 10, 100, 10000):
        r = check_conservation(e, shape=(4, 4), writes=300)
        assert r["conservation_holds"], f"закон нарушен при endurance={e}"
        assert r["actual_writes"] <= r["budget_total"]


# --- 7. WPI у readout всегда 0, у full > 0 ---
def t_wpi_policies():
    X, y, Xte, yte, fr, ff, ac = _synth()
    r1 = policies.run_policy_full(ff, ac, X, y, Xte, yte, epochs=3, array_size=16)
    r2 = policies.run_policy_readout(fr, ac, X, y, Xte, yte, steps=40, array_size=16)
    assert r2.wpi == 0.0
    assert r1.wpi > 0.0


def main():
    print("Проверки WBB:")
    check("метрики: базовые", t_metrics_basic)
    check("метрики: пределы", t_metrics_limits)
    check("RRAM: деградация и отказ", t_rram_degradation)
    check("RRAM: бюджет", t_rram_budget)
    check("политики: счётчики записей", t_policies_writecounts)
    check("детерминизм", t_determinism)
    check("сходимость readout", t_readout_convergence)
    check("закон сохранения бюджета", t_conservation)
    check("WPI: readout=0, full>0", t_wpi_policies)
    n_ok = sum(1 for _, ok in CHECKS if ok)
    print(f"\nИтог: {n_ok}/{len(CHECKS)} проверок прошло")
    if n_ok != len(CHECKS):
        sys.exit(1)


if __name__ == "__main__":
    main()