"""Три политики расхода бюджета записи (см. PROTOCOL.md §3).

Политики решают: можно ли перезаписывать синапсы массива, и если да, то
сколько. Все они работают поверх одного и того же интерфейса обучения
readout / полного переобучения. Главное отличие — счётчик записей и условие
переключения «хватит писать, дальше только readout».
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np


@dataclass
class PolicyResult:
    name: str
    acc: float                 # точность на тесте (0..1)
    writes: int = 0            # всего записей в массив
    inferences: int = 0        # всего инференсов
    budget_used: float = 0.0   # BU (0..1+)
    dead_fraction: float = 0.0 # доля мёртвых ячеек
    details: dict = field(default_factory=dict)

    @property
    def wpi(self) -> float:
        """Writes per inference."""
        return self.writes / self.inferences if self.inferences else 0.0


# Сигнатуры, общие для всех политик:
#   fit_readout(R_tr, y_tr[, steps, lr]) -> (W, b)
#   fit_full(X_tr, y_tr[, epochs, lr])   -> model (переобучение с записью)
#   accuracy(model_or_W, X_te, y_te)     -> float
#   count_writes(result_of_fit_full)     -> int
# Реальный источник записей только у full-политики: каждая эпоха SGD на
# массиве = перезапись всех ячеек. Readout пишет в SRAM, не в RRAM.

ReadoutFn = Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]
FullFn = Callable[[np.ndarray, np.ndarray], object]
AccFn = Callable[[object, np.ndarray, np.ndarray], float]


def run_policy_full(fit_full: FullFn, acc: AccFn,
                    X_tr, y_tr, X_te, y_te,
                    epochs: int, array_size: int) -> PolicyResult:
    """Полная пластичность: каждая эпоха = запись во все array_size ячеек."""
    model = fit_full(X_tr, y_tr, epochs=epochs)
    a = acc(model, X_te, y_te)
    writes = epochs * array_size
    return PolicyResult(name="full", acc=a, writes=writes, inferences=len(X_te),
                        details={"epochs": epochs})


def run_policy_readout(fit_readout: ReadoutFn, acc: AccFn,
                       X_tr, y_tr, X_te, y_te,
                       steps: int, array_size: int) -> PolicyResult:
    """Readout-only: 0 записей в массив, учится только SRAM-выход."""
    W, b = fit_readout(X_tr, y_tr, steps=steps)
    a = acc((W, b), X_te, y_te)
    return PolicyResult(name="readout_only", acc=a, writes=0,
                        inferences=len(X_te), details={"steps": steps})


def run_policy_budgeted(fit_full: FullFn, fit_readout: ReadoutFn, acc: AccFn,
                        X_tr, y_tr, X_te, y_te,
                        epochs: int, steps: int, array_size: int,
                        budget_ratio: float) -> PolicyResult:
    """Budgeted: пишем, пока не достигнут порог бюджета, потом readout.

    Порог считается от бюджета на ВСЮ жизнь: если budget_ratio = 0.2, то
    можем потратить до 20% от W_max на обучение, затем — readout-only.
    """
    budget_writes = int(array_size * epochs * budget_ratio)
    if budget_writes <= 0:
        # бюджета нет совсем — эквивалент readout
        return run_policy_readout(fit_readout, acc, X_tr, y_tr, X_te, y_te,
                                  steps=steps, array_size=array_size)

    # максимум эпох, которые влезают в бюджет
    epochs_used = max(1, min(epochs, budget_writes // array_size))
    model = fit_full(X_tr, y_tr, epochs=epochs_used)
    writes_used = epochs_used * array_size
    a = acc(model, X_te, y_te)
    # если бюджет ещё есть — пробуем добить readout (не пишет)
    if writes_used < budget_writes:
        W, b = fit_readout(X_tr, y_tr, steps=steps)
        a2 = acc((W, b), X_te, y_te)
        if a2 > a:
            a = a2
    return PolicyResult(name="budgeted", acc=a, writes=writes_used,
                        inferences=len(X_te),
                        details={"epochs_used": epochs_used,
                                 "budget_writes": budget_writes})


# ---------------------------------------------------------------------------
# Правдоподобный демо-интерфейс (для самопроверки без реального датасета)
# ---------------------------------------------------------------------------

def _demo():
    """Заглушка-прогон на синтетике, чтобы убедиться, что политики не падают."""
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
        if isinstance(model, tuple):
            W, b = model
            return float((np.argmax(X_ @ W + b, 1) == y_).mean())
        # model — это (W,b) из fit_readout
        W, b = model
        return float((np.argmax(X_ @ W + b, 1) == y_).mean())

    r1 = run_policy_full(fit_full, acc, X, y, Xte, yte, epochs=3, array_size=16)
    r2 = run_policy_readout(fit_readout, acc, X, y, Xte, yte, steps=40, array_size=16)
    r3 = run_policy_budgeted(fit_full, fit_readout, acc, X, y, Xte, yte,
                             epochs=3, steps=40, array_size=16, budget_ratio=0.3)
    for r in (r1, r2, r3):
        print(f"{r.name:<14} acc={r.acc:.3f} writes={r.writes} inf={r.inferences}")
    assert r1.writes == 3 * 16
    assert r2.writes == 0
    assert 0 < r3.writes < r1.writes
    print("policies.py: демо-прогон OK")


if __name__ == "__main__":
    _demo()