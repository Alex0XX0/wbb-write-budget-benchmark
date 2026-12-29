"""Crossing point: при каком шуме записи полная пластичность догоняет readout.

Показываем компактно: для MNIST (reservoir 512, n_adapt=200) прогоняем
readout_only (σ не влияет) и full при σ от 0 до 1.0. Находим σ*, где
accuracy(full) = accuracy(readout) — «точка пересечения». До σ* полная
пластичность чуть лучше, после — хуже, и разрыв растёт.

Это делает тезис про шум записи измеримым: не «есть шум, значит плохо»,
а «есть конкретный порог σ*, после которого readout доминирует».

Запуск: python3 crossing.py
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
N_ADAPT = 200
ENDURANCE = 100
LR = 0.3
SIGMAS = (0.0, 0.001, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0)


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


def fit_readout(R, y, steps=400, lr=LR, l2=1e-4):
    n, d = R.shape
    k = 10
    W = np.zeros((d, k), dtype=np.float32)
    b = np.zeros(k, dtype=np.float32)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    for t in range(1, steps + 1):
        W, b, mW, vW, mb, vb = _adam_step(R, y, W, b, mW, vW, mb, vb, t, lr, l2)
    return W, b


def fit_readout_nvm_noisy(R, y, endurance, sigma, steps=400, lr=LR,
                          l2=1e-4, seed=7):
    n, d = R.shape
    k = 10
    rng = np.random.default_rng(seed)
    W = np.zeros((d, k), dtype=np.float32)
    b = np.zeros(k, dtype=np.float32)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    writes_per_cell = 0
    for t in range(1, steps + 1):
        if writes_per_cell >= endurance:
            break
        W, b, mW, vW, mb, vb = _adam_step(R, y, W, b, mW, vW, mb, vb, t, lr, l2)
        if sigma > 0:
            dW = rng.normal(0, sigma, W.shape).astype(np.float32)
            db = rng.normal(0, sigma, b.shape).astype(np.float32)
            W = W + dW
            b = b + db
        writes_per_cell += 1
    return W, b, writes_per_cell


def accuracy(R, y, W, b):
    return float((np.argmax(R @ W + b, axis=1) == y).mean())


def crossing_sigma(ro, full_points):
    """σ*, где full = readout; full_points — (σ, acc), σ≥0."""
    if not full_points:
        return None
    if full_points[0][1] <= ro:
        return 0.0
    prev_s, prev_a = full_points[0]
    for s, a in full_points[1:]:
        if a <= ro <= prev_a:
            t = (prev_a - ro) / (prev_a - a) if prev_a != a else 0.0
            return prev_s + t * (s - prev_s)
        prev_s, prev_a = s, a
    return None


def main():
    t0 = time.perf_counter()
    Xtr, ytr, Xte, yte = load()
    rng = np.random.default_rng(3)
    Wres = (rng.normal(0, 1.0 / np.sqrt(784), (784, H)).astype(np.float32))

    Rs_tr = reservoir_rates(shift(Xtr[:4000]), Wres, rng)
    Rte_s = reservoir_rates(shift(Xte), Wres, rng)

    Ra = Rs_tr[:N_ADAPT]
    ya = ytr[:N_ADAPT]

    # readout_only — базовый уровень (шум не влияет)
    W, b = fit_readout(Ra, ya)
    acc_ro = accuracy(Rte_s, yte, W, b)

    rows = [{"sigma": 0.0, "kind": "readout", "acc": round(acc_ro, 4)}]
    for s in SIGMAS:
        Wf, bf, wpc = fit_readout_nvm_noisy(Ra, ya, ENDURANCE, s, seed=3)
        rows.append({"sigma": s, "kind": "full", "acc": round(accuracy(Rte_s, yte, Wf, bf), 4)})

    # точка пересечения: между full σ>=0 и readout
    tvals = [(r["sigma"], r["acc"]) for r in rows if r["kind"] == "full"]
    cs = crossing_sigma(acc_ro, tvals)

    res = {
        "readout_acc": round(acc_ro, 4),
        "endurance": ENDURANCE,
        "n_adapt": N_ADAPT,
        "rows": rows,
        "crossing_sigma": None if cs is None else round(cs, 4),
        "seconds": round(time.perf_counter() - t0, 1),
    }
    with open(os.path.join(OUT, "crossing.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    print("=" * 60)
    print("CROSSING · где full догоняет readout (MNIST, n_adapt=200)")
    print("=" * 60)
    print(f"  readout_only (не зависит от σ):  {acc_ro:.4f}")
    print(f"  {'σ':>6} {'full acc':>10}")
    for r in rows:
        if r["kind"] == "full":
            print(f"  {r['sigma']:>6.2f} {r['acc']:>10.4f}")
    print(f"  точка пересечения σ* = {res['crossing_sigma']}")
    if cs is not None:
        print(f"  => при σ > {cs:.3f} readout-only строго лучше (интерполяция)")
    print(f"  время: {res['seconds']} с")


if __name__ == "__main__":
    main()