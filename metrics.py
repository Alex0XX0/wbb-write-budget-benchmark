"""Метрики протокола WBB и их независимые проверки.

Определения (полные формулировки — в PROTOCOL.md):

    W_max(c) = floor(E_c * (1 - SAFETY))              # бюджет записи на ячейку
    WPI      = writes_total / inferences_total         # writes per inference
    BU       = writes_used / writes_budget             # budget utilization
    ASN      = N_silent / N_total                      # доля молчащих (площадь)
    EoS      = E_silent / E_total                      # доля энергии на молчание

Здесь же: unit-тесты формул, которые должны выполняться при любых входных
числах (геометрия и пределы).
"""

from __future__ import annotations

import math

import numpy as np


def w_max(endurance: int, safety: float = 0.1) -> int:
    """Бюджет записи на ячейку за срок службы."""
    assert endurance > 0
    assert 0.0 <= safety < 1.0
    return math.floor(endurance * (1.0 - safety))


def wpi(writes_total: int, inferences_total: int) -> float:
    """Записей на инференс."""
    assert inferences_total > 0
    assert writes_total >= 0
    return writes_total / inferences_total


def bu(writes_used: int, writes_budget: int) -> float:
    """Доля израсходованного бюджета (0..1; >1 = превышение)."""
    assert writes_budget > 0
    assert writes_used >= 0
    return writes_used / writes_budget


def asn(n_silent: int, n_total: int) -> float:
    """Доля молчащих элементов по площади."""
    assert n_total > 0
    assert 0 <= n_silent <= n_total
    return n_silent / n_total


def eos(e_silent: float, e_total: float) -> float:
    """Доля энергии на молчащие элементы."""
    assert e_total > 0
    assert 0.0 <= e_silent <= e_total
    return e_silent / e_total


def teos_from_stats(static_power: float, dynamic_power: float) -> float:
    """EoS по компонентам мощности: статическая/(статическая+динамическая).

    Это приближение «цена тишины»: молчащий чип потребляет статику.
    """
    assert static_power >= 0 and dynamic_power >= 0
    total = static_power + dynamic_power
    assert total > 0
    return static_power / total


# ---------------------------------------------------------------------------
# Unit-тесты формул (независимая проверка)
# ---------------------------------------------------------------------------

def _test_basic() -> None:
    assert w_max(100, 0.0) == 100
    assert w_max(100, 0.1) == 90
    assert w_max(1, 0.0) == 1
    assert wpi(0, 10) == 0.0
    assert wpi(5, 10) == 0.5
    assert bu(0, 90) == 0.0
    assert bu(90, 90) == 1.0
    assert bu(110, 90) > 1.0           # превышение возможно после отказа
    assert asn(0, 10) == 0.0
    assert asn(10, 10) == 1.0
    assert eos(0.0, 1.0) == 0.0
    assert eos(1.0, 1.0) == 1.0
    assert teos_from_stats(0.0, 1.0) == 0.0
    assert teos_from_stats(1.0, 1.0) == 0.5


def _test_limits() -> None:
    # Предельные случаи не должны падать
    assert wpi(0, 1) == 0.0
    assert wpi(1, 1) == 1.0
    assert bu(1, 1) == 1.0
    assert asn(0, 1) == 0.0
    assert eos(0.0, 0.0001) == 0.0
    # EoS монотонно растёт со статикой
    a = teos_from_stats(0.1, 0.9)
    b = teos_from_stats(0.5, 0.5)
    c = teos_from_stats(0.9, 0.1)
    assert a < b < c


def _test_fifty_writes_endurance() -> None:
    """Классика: endurance 100, 1 запись на 100 инференсов -> WPI=0.01."""
    assert wpi(1, 100) == 0.01
    budget = w_max(100, 0.0)
    assert budget == 100


def run_all_metric_tests() -> None:
    _test_basic()
    _test_limits()
    _test_fifty_writes_endurance()
    print("metrics.py: все unit-проверки формул прошли")


if __name__ == "__main__":
    run_all_metric_tests()