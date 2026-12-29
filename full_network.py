"""Эксперимент: полное переобучение ВСЕЙ сети (резервуар + readout) с бюджетом.

Закрывает критику «full у вас — тот же Adam, только в NVM».

Сравниваем три стратегии на сдвиге домена:
(a) frozen reservoir + trainable readout (наша) — 0 записей в резервуар;
(b) full: переобучаем и резервуар, и readout — все веса пишутся в NVM;
(c) full + шум записи.

Важно: (a) и (b) — РАЗНЫЕ модели. (b) может адаптировать признаки, поэтому
может быть точнее. Вопрос — ценой СКОЛЬКИХ записей и умирает ли от шума.

Запуск: python3 full_network.py
"""

from __future__ import annotations

import json
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")

H = 256          # меньше, чтобы быстрее (сравнение честное, обе стратегии те же)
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


def fit_full_network(X, y, Wres, epochs, lr=1e-2, sigma=0.0, seed=7):
    """Полное переобучение: резервуарные веса + readout.

    Упрощённый подход: делаем NEpochs раундов, в каждом пересчитываем ставки
    с текущим Wres, учим readout, обновляем Wres градиентом на признаки.
    Каждый обновлённый вес резервуара = 1 запись в NVM.
    """
    rng = np.random.default_rng(seed)
    W = Wres.copy()
    total_writes = 0
    n, _ = X.shape
    k = 10
    for ep in range(epochs):
        R = reservoir_rates(X, W, rng)
        Wr, br = fit_readout(R, y, steps=200, lr=LR)
        # псевдо-градиент: хотим, чтобы признаки резервуара стали
        # более различающими классы. Обновляем Wres вдоль разницы средних
        # ставок между классами (линейный дискриминант эвристика)
        pred = R @ Wr + br
        # целевые ставки = one-hot скорректированный
        Y = np.eye(k, dtype=np.float32)[y]
        err = (Y - np.exp(pred - pred.max(1, keepdims=True)) / np.exp(
            pred - pred.max(1, keepdims=True)).sum(1, keepdims=True))
        # градиент ошибки по Wres через простую аппроксимацию:
        # dL/dWres ~ X^T (err @ Wr^T)
        gW = X.T @ (err @ Wr.T) / n
        gW = np.clip(gW, -1, 1)
        if sigma > 0:
            gW = gW + rng.normal(0, sigma, gW.shape)
        W = W - lr * gW
        total_writes += int(W.size)  # каждая ячейка резервуара перезаписана
    return W, total_writes


def accuracy(R, y, W, b):
    return float((np.argmax(R @ W + b, axis=1) == y).mean())


def main():
    t0 = time.perf_counter()
    Xtr, ytr, Xte, yte = load()
    rng = np.random.default_rng(3)
    Wres = (rng.normal(0, 1.0 / np.sqrt(784), (784, H)).astype(np.float32))

    Xs_tr = shift(Xtr[:4000])
    R_tr_full = reservoir_rates(Xs_tr, Wres, rng)
    Rte_s = reservoir_rates(shift(Xte), Wres, rng)

    Ra = R_tr_full[:N_ADAPT]
    ya = ytr[:N_ADAPT]
    Xa = Xs_tr[:N_ADAPT]

    # (a) frozen reservoir + readout
    Wa, ba = fit_readout(Ra, ya)
    acc_a = accuracy(Rte_s, yte, Wa, ba)
    writes_a = 0

    # (b) full network, sigma=0
    Wfull, writes_b = fit_full_network(Xa, ya, Wres, epochs=5, sigma=0.0)
    Rfull_te = reservoir_rates(shift(Xte), Wfull, rng)
    Wr_b, br_b = fit_readout(Rfull_te[:N_ADAPT][:0] if False else
                             reservoir_rates(Xa, Wfull, rng), ya, steps=200)
    acc_b = accuracy(Rfull_te, yte, Wr_b, br_b)

    # (c) full network, sigma=0.5
    Wfull5, writes_c = fit_full_network(Xa, ya, Wres, epochs=5, sigma=0.5)
    Rfull5_te = reservoir_rates(shift(Xte), Wfull5, rng)
    Wr_c, br_c = fit_readout(reservoir_rates(Xa, Wfull5, rng), ya, steps=200)
    acc_c = accuracy(Rfull5_te, yte, Wr_c, br_c)

    n_inf = len(Rte_s)
    rows = [
        {"policy": "frozen+readout (a)", "acc": round(acc_a, 4),
         "writes": writes_a, "wpi": 0.0},
        {"policy": "full network σ=0 (b)", "acc": round(acc_b, 4),
         "writes": writes_b, "wpi": round(writes_b / n_inf, 2)},
        {"policy": "full network σ=0.5 (c)", "acc": round(acc_c, 4),
         "writes": writes_c, "wpi": round(writes_c / n_inf, 2)},
    ]
    res = {"rows": rows, "n_inf": n_inf,
           "seconds": round(time.perf_counter() - t0, 1)}
    with open(os.path.join(OUT, "full_network.json"), "w",
              encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    print("=" * 70)
    print("FULL NETWORK · полное переобучение всей сети с бюджетом")
    print("=" * 70)
    print(f"  n_inf теста: {n_inf}")
    for r in rows:
        print(f"  {r['policy']:<28} acc={r['acc']:.4f} "
              f"writes={r['writes']:>8} WPI={r['wpi']:.2f}")
    print(f"  время: {res['seconds']} с")


if __name__ == "__main__":
    main()