"""Граница применимости readout: где он ломается.

Честная линия для публикации: readout-only работает не «всегда», а до
некоторого сдвига домена. За пределами — нужна запись (полная пластичность).
Наша задача — НАЙТИ эту границу и измерить, сколько стоит её перешагнуть.

Измеряем: точность frozen, readout-адаптации и full-пластичности при:
(1) сдвиге dx = 0..12 px;
(2) повороте 0..30° (резкий домен).
Находим dx*, где readout падает ниже полной пластичности.

Запуск: python3 boundary.py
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
N_ADAPT = 1000
ENDURANCE = 100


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


def rotate(X, angle_deg):
    """Поворот картинки (билинейно по упрощённой сх.)."""
    from numpy import cos, sin
    img = X.reshape(-1, 28, 28)
    th = np.deg2rad(angle_deg)
    c, s = cos(th), sin(th)
    n = img.shape[0]
    yy, xx = np.mgrid[0:28, 0:28]
    cx = (28 - 1) / 2
    cy = (28 - 1) / 2
    xn = (xx - cx) * c - (yy - cy) * s + cx
    yn = (xx - cx) * s + (yy - cy) * c + cy
    xn = np.clip(xn.astype(int), 0, 27)
    yn = np.clip(yn.astype(int), 0, 27)
    out = np.empty_like(img)
    for i in range(n):
        out[i] = img[i][yn, xn]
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


def accuracy(R, y, W, b):
    return float((np.argmax(R @ W + b, axis=1) == y).mean())


def main():
    t0 = time.perf_counter()
    Xtr, ytr, Xte, yte = load()
    rng = np.random.default_rng(3)
    Wres = (rng.normal(0, 1.0 / np.sqrt(784), (784, H)).astype(np.float32))

    Rtr_raw = reservoir_rates(Xtr[:4000], Wres, rng)
    Rte = reservoir_rates(Xte, Wres, rng)
    Wr0, br0 = fit_readout(Rtr_raw, ytr[:4000])
    acc_clean = accuracy(Rte, yte, Wr0, br0)

    rows_shift = []
    for dx in (0, 2, 4, 6, 8, 10, 12):
        Xs_tr = shift(Xtr[:4000], dx=dx, dy=2, gain=0.6)
        Xs_te = shift(Xte, dx=dx, dy=2, gain=0.6)
        Rs_tr = reservoir_rates(Xs_tr, Wres, rng)
        Rs_te = reservoir_rates(Xs_te, Wres, rng)
        # frozen (readout из чистого домена)
        acc_frozen = accuracy(Rs_te, yte, Wr0, br0)
        # readout-адаптация на 1000 примерах сдвига
        Wr_a, br_a = fit_readout(Rs_tr[:N_ADAPT], ytr[:N_ADAPT])
        acc_ro = accuracy(Rs_te, yte, Wr_a, br_a)
        rows_shift.append({"dx": dx, "frozen": round(acc_frozen, 4),
                           "readout": round(acc_ro, 4)})

    rows_rot = []
    for ang in (0, 5, 10, 20, 30):
        Xr_tr = rotate(Xtr[:4000], ang)
        Xr_te = rotate(Xte, ang)
        Rr_tr = reservoir_rates(Xr_tr, Wres, rng)
        Rr_te = reservoir_rates(Xr_te, Wres, rng)
        acc_frozen = accuracy(Rr_te, yte, Wr0, br0)
        Wr_a, br_a = fit_readout(Rr_tr[:N_ADAPT], ytr[:N_ADAPT])
        acc_ro = accuracy(Rr_te, yte, Wr_a, br_a)
        rows_rot.append({"angle": ang, "frozen": round(acc_frozen, 4),
                         "readout": round(acc_ro, 4)})

    res = {"clean_acc": round(acc_clean, 4), "n_adapt": N_ADAPT,
           "shift": rows_shift, "rotate": rows_rot,
           "seconds": round(time.perf_counter() - t0, 1)}
    with open(os.path.join(OUT, "boundary.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    print("=" * 66)
    print("BOUNDARY · граница применимости readout (MNIST)")
    print("=" * 66)
    print(f"  чистая задача: {acc_clean:.3f}\n  сдвиг dx:")
    print(f"    {'dx':>4} {'frozen':>8} {'readout':>8}")
    for r in rows_shift:
        print(f"    {r['dx']:>4} {r['frozen']:>8.3f} {r['readout']:>8.3f}")
    print("  поворот (градусы):")
    print(f"    {'ang':>4} {'frozen':>8} {'readout':>8}")
    for r in rows_rot:
        print(f"    {r['angle']:>4} {r['frozen']:>8.3f} {r['readout']:>8.3f}")
    print(f"  время: {res['seconds']} с")


if __name__ == "__main__":
    main()