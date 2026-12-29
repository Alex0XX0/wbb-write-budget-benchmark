"""Параметрический sweep: число примеров адаптации × шум записи.

Ключевой вопрос: при каком шуме записи полная пластичность (readout в NVM)
проигрывает readout-only (readout в SRAM, 0 записей)?

Физика (литература): шум записи NVM часто больше величины обновления веса
(|epsilon_cell| >> |Delta G|). Тогда каждая запись не приближает к оптимуму,
а отбрасывает в сторону. SRAM-readout такого шума не имеет.

Скрипт:
- готовит резервуар один раз (как mnist_wbb.py);
- readout_only SRAM при n_adapt = 50/200/1000 (0 записей);
- full NVM с шумом записи sigma = 0 / 0.1 / 0.5 при endurance=100.

Запуск: python3 sweep.py
"""

from __future__ import annotations

import json
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)
DATA = "data/mnist.npz"

H = 512
T = 10
BETA, THR = 0.9, 1.0
SEED = 3
ENDURANCE = 100


def load(n_train=12000, n_test=2000):
    d = np.load(DATA)
    Xtr = d["Xtr"][:n_train].reshape(n_train, -1).astype(np.float32) / 255.0
    ytr = d["ytr"][:n_train].astype(np.int64)
    Xte = d["Xte"][:n_test].reshape(n_test, -1).astype(np.float32) / 255.0
    yte = d["yte"][:n_test].astype(np.int64)
    return Xtr, ytr, Xte, yte


def shift(X, dx=3, dy=2, gain=0.6):
    img = X.reshape(-1, 28, 28)
    out = np.roll(np.roll(img, dx, axis=2), dy, axis=1)
    out = np.clip(out * gain, 0, 1)
    return out.reshape(len(X), -1).astype(np.float32)


def reservoir_rates(X, W, rng, chunk=500):
    out = np.zeros((len(X), H), dtype=np.float32)
    for i in range(0, len(X), chunk):
        xb = X[i:i + chunk]
        b = len(xb)
        spk = (rng.random((T, b, xb.shape[1])) < xb[None]).astype(np.float32)
        u = np.zeros((b, H), dtype=np.float32)
        s = np.zeros((b, H), dtype=np.float32)
        acc = np.zeros((b, H), dtype=np.float32)
        for t in range(T):
            I = spk[t] @ W
            u = BETA * u * (1.0 - s) + I - THR * s
            s = (u > THR).astype(np.float32)
            acc += s
        out[i:i + chunk] = acc / T
    return out


def _step_adam(R, y, W, b, mW, vW, mb, vb, t, lr=0.3, l2=1e-4):
    n, d = R.shape
    k = W.shape[1]
    Y = np.eye(k, dtype=np.float32)[y]
    z = R @ W + b
    z -= z.max(axis=1, keepdims=True)
    p = np.exp(z); p /= p.sum(axis=1, keepdims=True)
    dz = (p - Y) / n
    gW = R.T @ dz + l2 * W
    gb = dz.sum(0)
    b1, b2 = 0.9, 0.999
    mW = b1 * mW + (1 - b1) * gW; vW = b2 * vW + (1 - b2) * gW ** 2
    mb = b1 * mb + (1 - b1) * gb; vb = b2 * vb + (1 - b2) * gb ** 2
    W = W - lr * (mW / (1 - b1 ** t)) / (np.sqrt(vW / (1 - b2 ** t)) + 1e-8)
    b = b - lr * (mb / (1 - b1 ** t)) / (np.sqrt(vb / (1 - b2 ** t)) + 1e-8)
    return W, b, mW, vW, mb, vb


def fit_readout_sram(R, y, steps=400, lr=0.3, l2=1e-4):
    n, d = R.shape
    k = 10
    W = np.zeros((d, k), dtype=np.float32)
    b = np.zeros(k, dtype=np.float32)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    for t in range(1, steps + 1):
        W, b, mW, vW, mb, vb = _step_adam(R, y, W, b, mW, vW, mb, vb, t, lr, l2)
    return W, b


def fit_readout_nvm_noisy(R, y, endurance, sigma, steps=400, lr=0.3, l2=1e-4):
    """Readout в NVM с шумом записи sigma.

    Каждая запись добавляет гауссов шум к обновлению веса (программирование
    неточно). При sigma=0 это обычный readout с бюджетом (как mnist_wbb).
    При sigma>>0 каждая запись ломает направление обучения.
    """
    n, d = R.shape
    k = 10
    rng = np.random.default_rng(42)
    W = np.zeros((d, k), dtype=np.float32)
    b = np.zeros(k, dtype=np.float32)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    writes_per_cell = 0
    for t in range(1, steps + 1):
        if writes_per_cell >= endurance:
            break
        W, b, mW, vW, mb, vb = _step_adam(R, y, W, b, mW, vW, mb, vb, t, lr, l2)
        if sigma > 0:
            dW = rng.normal(0, sigma, W.shape).astype(np.float32)
            db = rng.normal(0, sigma, b.shape).astype(np.float32)
            W = W + dW
            b = b + db
        writes_per_cell += 1
    return W, b, writes_per_cell


def accuracy(R, y, W, b):
    return float((np.argmax(R @ W + b, axis=1) == y).mean())


def main():
    t0 = time.perf_counter()
    Xtr, ytr, Xte, yte = load()
    rng = np.random.default_rng(SEED)
    Wres = (rng.normal(0, 1.0 / np.sqrt(Xtr.shape[1]), (Xtr.shape[1], H))
            .astype(np.float32))

    Rtr = reservoir_rates(Xtr, Wres, rng)
    Rte = reservoir_rates(Xte, Wres, rng)
    Xte_s = shift(Xte)
    Rte_s = reservoir_rates(Xte_s, Wres, rng)
    Rs_tr = reservoir_rates(shift(Xtr[:4000]), Wres, rng)

    n_adapts = (50, 200, 1000)
    sigmas = (0.0, 0.1, 0.5)

    rows = []
    # readout_only SRAM: по n_adapt
    for n in n_adapts:
        W, b = fit_readout_sram(Rs_tr[:n], ytr[:n])
        rows.append({
            "kind": "readout_only_sram", "n_adapt": n, "sigma": None,
            "acc": round(accuracy(Rte_s, yte, W, b), 4), "writes": 0,
        })
    # full NVM с шумом: по n_adapt × sigma
    for n in n_adapts:
        for s in sigmas:
            W, b, wpc = fit_readout_nvm_noisy(Rs_tr[:n], ytr[:n], ENDURANCE, s)
            rows.append({
                "kind": "full_nvm", "n_adapt": n, "sigma": s,
                "acc": round(accuracy(Rte_s, yte, W, b), 4),
                "writes": wpc,
            })

    results = {
        "endurance": ENDURANCE,
        "rows": rows,
        "seconds": round(time.perf_counter() - t0, 1),
    }
    with open(os.path.join(OUT, "sweep.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print("=" * 74)
    print("SWEEP · n_adapt × шум записи · endurance=100")
    print("=" * 74)
    print(f"  {'kind':<18}{'n':>5}{'sigma':>8}{'acc':>8}{'writes':>8}")
    for r in rows:
        s = "-" if r["sigma"] is None else f"{r['sigma']:.1f}"
        print(f"  {r['kind']:<18}{r['n_adapt']:>5}{s:>8}"
              f"{r['acc']:>8}{r['writes']:>8}")
    print(f"  время: {results['seconds']} с")


if __name__ == "__main__":
    main()