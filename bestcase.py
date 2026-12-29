"""Best case для полной пластичности — честная граница тезиса.

Чтобы не продавать «readout всегда лучше» как догму, ставим пластичности
максимально выгодные условия:
- нет шума записи (σ = 0);
- много примеров адаптации (4000 вместо 200);
- много шагов (1000 вместо 400), endurance большой;
- сравниваем с readout-only при тех же данных.

Вопрос: сколько полная пластичность выигрывает НАД readout, когда ей дали
всё? Если выигрыш всё равно мал (единицы п.п.) при ненулевой цене записей
(WPI > 0), тезис «пластичность не окупается» держится даже в её пользу.

Запуск: python3 bestcase.py
"""

from __future__ import annotations

import json
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")

H = 512
T = 10
BETA, THR = 0.9, 1.0
LR = 0.3


def load(n_train=12000, n_test=2000):
    d = np.load("data/mnist.npz")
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


def _adam_step(R, y, W, b, mW, vW, mb, vb, t, lr, l2):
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


def fit_readout(R, y, steps=1000, lr=LR, l2=1e-4):
    n, d = R.shape
    k = 10
    W = np.zeros((d, k), dtype=np.float32)
    b = np.zeros(k, dtype=np.float32)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    for t in range(1, steps + 1):
        W, b, mW, vW, mb, vb = _adam_step(R, y, W, b, mW, vW, mb, vb, t, lr, l2)
    return W, b


def fit_readout_nvm(R, y, endurance, steps=1000, lr=LR, l2=1e-4):
    n, d = R.shape
    k = 10
    W = np.zeros((d, k), dtype=np.float32)
    b = np.zeros(k, dtype=np.float32)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    writes_per_cell = 0
    for t in range(1, steps + 1):
        if writes_per_cell >= endurance:
            break
        W, b, mW, vW, mb, vb = _adam_step(R, y, W, b, mW, vW, mb, vb, t, lr, l2)
        writes_per_cell += 1
    return W, b, writes_per_cell


def accuracy(R, y, W, b):
    return float((np.argmax(R @ W + b, axis=1) == y).mean())


def main():
    t0 = time.perf_counter()
    Xtr, ytr, Xte, yte = load()
    rng = np.random.default_rng(3)
    Wres = (rng.normal(0, 1.0 / np.sqrt(784), (784, H)).astype(np.float32))

    Rs_tr = reservoir_rates(shift(Xtr[:4000]), Wres, rng)
    Rte_s = reservoir_rates(shift(Xte), Wres, rng)

    rows = []
    for n in (200, 1000, 4000):
        Ra = Rs_tr[:n]
        ya = ytr[:n]
        Wr, br = fit_readout(Ra, ya, steps=1000)
        acc_ro = accuracy(Rte_s, yte, Wr, br)
        Wf, bf, wpc = fit_readout_nvm(Ra, ya, endurance=1_000_000, steps=1000)
        acc_f = accuracy(Rte_s, yte, Wf, bf)
        rows.append({
            "n_adapt": n,
            "readout_acc": round(acc_ro, 4),
            "full_acc": round(acc_f, 4),
            "delta_pp": round((acc_f - acc_ro) * 100, 2),
            "writes": wpc,
            "wpi": round(wpc / len(Rte_s), 6),
        })

    res = {"rows": rows, "seconds": round(time.perf_counter() - t0, 1)}
    with open(os.path.join(OUT, "bestcase.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    print("=" * 70)
    print("BEST CASE · пластичности дали всё: σ=0, endurance=1e6, 1000 шагов")
    print("=" * 70)
    print(f"  {'n_adapt':>8} {'readout':>9} {'full':>9} {'Δ, п.п.':>9} "
          f"{'writes':>7} {'WPI':>8}")
    for r in rows:
        print(f"  {r['n_adapt']:>8} {r['readout_acc']:>9.4f} {r['full_acc']:>9.4f} "
              f"{r['delta_pp']:>9.2f} {r['writes']:>7} {r['wpi']:>8.5f}")
    print(f"  время: {res['seconds']} с")


if __name__ == "__main__":
    main()