"""Модель NVM-ячейки (RRAM) и кроссбар-массива с бюджетом записи.

Это эмуляция деградации и записи, достаточная для метрик WBB:
endurance, write-energy, шум записи, дрейф, вариабельность между ячейками.

Никаких сведений о конкретной технологии из листов данных мы не вшиваем:
все параметры задаются конфигом и по умолчанию берутся из реалистичного
диапазона (см. PROTOCOL.md §1). Кремний не замерялся — это расчёт.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

# Диапазоны реалистичных значений NVM (по литературе, 2020–2025):
# endurance RRAM ~ 10^4..10^6, MRAM до 10^12, PCM ~ 10^8..10^9.
# write-energy на запись ~ пДж..нДж.
DEFAULT_CFG: dict[str, Any] = {
    "endurance": int(1e5),       # E_c: циклов записи до отказа
    "write_energy_j": 1e-12,     # W_e: Дж на запись (1 пДж)
    "write_noise_sigma": 0.1,    # σ_w: шум записи (отн. ед. проводимости)
    "drift_rate": 0.01,          # D: относительный дрейф за 1 условный такт
    "cell_to_cell_var": 0.05,    # вариабельность между ячейками
    "conductance_min": 1e-6,     # См (нижняя проводимость)
    "conductance_max": 1e-5,     # См (верхняя)
    "safety": 0.1,               # запас прочности: используем (1-safety)*E_c
}


@dataclass
class Cell:
    """Одна ячейка массива."""
    g: float                       # текущая проводимость, См
    writes: int = 0                # сколько раз перезаписана
    dead: bool = False             # исчерпала endurance
    _g_after_program: float = 0.0  # опорное значение после последней записи

    def remaining(self, endurance: int, safety: float) -> int:
        return max(0, int((1.0 - safety) * endurance) - self.writes)


class Array:
    """Кроссбар-массив: матрица проводимостей + поддержка бюджета записи."""

    def __init__(self, shape: tuple[int, int], cfg: dict[str, Any] | None = None,
                 seed: int = 0):
        self.shape = shape
        self.cfg = {**DEFAULT_CFG, **(cfg or {})}
        self.rng = np.random.default_rng(seed)
        g_min = self.cfg["conductance_min"]
        g_max = self.cfg["conductance_max"]
        # начальные проводимости: логнормальное распределение с вариабельностью
        base = np.exp(self.rng.normal(
            math.log(math.sqrt(g_min * g_max)),
            self.cfg["cell_to_cell_var"],
            size=shape))
        self.cells = np.empty(shape, dtype=object)
        for idx in np.ndindex(shape):
            self.cells[idx] = Cell(g=float(np.clip(base[idx], g_min, g_max)))
        self.total_writes = 0
        self.write_energy_total = 0.0

    # --- доступ к проводимости ---
    def conductance(self) -> np.ndarray:
        """Текущая матрица проводимостей с учётом дрейфа с последней записи."""
        out = np.empty(self.shape, dtype=np.float64)
        for idx in np.ndindex(self.shape):
            c = self.cells[idx]
            # дрейф: проводимость дрейфует от опорного значения
            drift = (1.0 - self.cfg["drift_rate"]) ** c.writes
            out[idx] = c.g * drift
        return out

    # --- запись ---
    def program(self, target: np.ndarray) -> dict[str, float]:
        """Записать целевые проводимости.

        Возвращает статистику: сколько ячеек пытались писать, сколько
        реально записали, сколько уже мертвы, энергию записи.
        """
        assert target.shape == self.shape, "форма цели не совпадает с массивом"
        attempts = 0
        written = 0
        refused_dead = 0
        e = 0.0
        for idx in np.ndindex(self.shape):
            c = self.cells[idx]
            t = float(target[idx])
            attempts += 1
            if c.dead:
                refused_dead += 1
                continue
            # шум записи: реальная проводимость = цель + гауссов шум.
            # Цель — проводимость, всегда >= 0; scale не может быть отрицательным.
            assert t >= 0, "цель записи должна быть проводимостью (>= 0)"
            scale = max(self.cfg["write_noise_sigma"] * t, 0.0)
            noisy = t + self.rng.normal(0.0, scale)
            noisy = float(np.clip(noisy, self.cfg["conductance_min"],
                                  self.cfg["conductance_max"]))
            c.g = noisy
            c._g_after_program = noisy
            c.writes += 1
            if c.writes >= self.cfg["endurance"]:
                c.dead = True
            written += 1
            self.total_writes += 1
            e += self.cfg["write_energy_j"]
        self.write_energy_total += e
        # Учитываем запас прочности: ячейка «мертва» для использования
        # когда использовано (1-safety)*endurance.
        for idx in np.ndindex(self.shape):
            c = self.cells[idx]
            if c.remaining(self.cfg["endurance"], self.cfg["safety"]) == 0:
                c.dead = True
        return {"attempts": attempts, "written": written,
                "refused_dead": refused_dead, "energy_j": e}

    # --- бюджет ---
    @property
    def budget_used(self) -> float:
        """BU: доля израсходованного бюджета (0..1+)."""
        total = 0
        used = 0
        for idx in np.ndindex(self.shape):
            c = self.cells[idx]
            wmax = int((1.0 - self.cfg["safety"]) * self.cfg["endurance"])
            total += wmax
            used += min(c.writes, wmax)
        return used / total if total else 1.0

    @property
    def total_writes_count(self) -> int:
        return self.total_writes

    @property
    def dead_fraction(self) -> float:
        dead = sum(1 for idx in np.ndindex(self.shape) if self.cells[idx].dead)
        return dead / self.cells.size

    def stats(self) -> dict[str, Any]:
        return {
            "shape": list(self.shape),
            "endurance": self.cfg["endurance"],
            "write_energy_j": self.cfg["write_energy_j"],
            "budget_used": round(self.budget_used, 6),
            "total_writes": self.total_writes,
            "dead_fraction": round(self.dead_fraction, 6),
            "write_energy_total_j": self.write_energy_total,
        }


def array_from_weights(weights: np.ndarray, cfg=None, seed=0) -> Array:
    """Создать массив, начальная проводимость = веса (в условных ед.)."""
    g_min = (cfg or {}).get("conductance_min", DEFAULT_CFG["conductance_min"])
    g_max = (cfg or {}).get("conductance_max", DEFAULT_CFG["conductance_max"])
    w = np.clip(weights, -1, 1)
    # отображаем вес в проводимость линейно
    g = g_min + (g_max - g_min) * (w + 1) / 2.0
    arr = Array(w.shape, cfg=cfg, seed=seed)
    arr.cells = np.empty(w.shape, dtype=object)
    for idx in np.ndindex(w.shape):
        arr.cells[idx] = Cell(g=float(g[idx]))
    arr.total_writes = 0
    arr.write_energy_total = 0.0
    return arr


def main() -> None:
    """Краткая самопроверка модели."""
    rng = np.random.default_rng(1)
    W0 = rng.normal(0, 0.3, (8, 8))
    arr = array_from_weights(W0, cfg={"endurance": 100, "safety": 0.0}, seed=2)
    print("до записи:", arr.stats())
    # 150 записей на ячейку, endurance 100 -> должны умереть ячейки
    g_min = arr.cfg["conductance_min"]
    g_max = arr.cfg["conductance_max"]

    def to_conductance(w):
        return g_min + (g_max - g_min) * (np.clip(w, -1, 1) + 1) / 2.0

    last_res = None
    for _ in range(150):
        target_w = W0 + rng.normal(0, 0.1, W0.shape)
        last_res = arr.program(to_conductance(target_w))
    print("после 150 записей на ячейку: ", arr.stats())
    print("программирование (последний вызов):", last_res)
    assert arr.dead_fraction > 0, "endurance 100 при 150 записях -> должны быть мёртвые"
    print("OK: модель RRAM работает, деградация есть")


if __name__ == "__main__":
    main()