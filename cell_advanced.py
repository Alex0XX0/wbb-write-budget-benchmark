"""Честная модель ячейки: stuck-at, частичная запись, накопление шума. v2.

Версия 1 была с ошибкой (data leakage): readout-поверх-испорченных-признаков
обучался на ТЕСТЕ. Исправлено: все политики обучаются на train, оценка на тесте.

Теперь честно:
- readout_only: 0 записей, readout учится на train-признаках.
- full_plasticity: градиентные обновления весов резервуара (на train-данных),
  каждое обновление пропускается через ЧЕСТНУЮ ячейку:
    * partial write: 10% записей не доходят;
    * stuck-at: после endurance записей ячейка залипает;
    * noise accumulation: шум записи растёт с числом записей.
  Потом readout учится на train-признаках (испорченных) — та же процедура.
- Оценка точности — на тесте, одинаково для всех.

Запуск: python3 cell_advanced.py
"""

from __future__ import annotations

import json
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")

H = 256
T = 10
BETA, THR = 0.9, 1.0
ENDURANCE = 100
N_TRAIN = 4000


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


def fit_readout(R, y, steps=400, lr=0.3, l2=1e-4):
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


def fit_full_with_cell(X, y, Wres, rng, epochs=3, lr=1e-2,
                       sigma_base=0.05, partial_rate=0.1, endurance=ENDURANCE):
    """Полное градиентное переобучение Wres с ЧЕСТНОЙ ячейкой.

    Каждое обновление веса = запись в NVM:
    - partial: 10% записей не доходят (вес не меняется);
    - stuck: после endurance записей ячейка залипает (вес больше не пишется);
    - noise: шум записи растёт с числом записей.
    """
    W = Wres.copy()
    write_counts = np.zeros(W.shape, dtype=np.int32)
    stuck = np.zeros(W.shape, dtype=bool)
    total_writes = 0
    n, _ = X.shape
    k = 10
    for ep in range(epochs):
        R = reservoir_rates(X, W, rng)
        Wr, br = fit_readout(R, y, steps=400, lr=0.3)
        pred = R @ Wr + br
        Y = np.eye(k, dtype=np.float32)[y]
        zz = pred - pred.max(1, keepdims=True)
        p = np.exp(zz); p /= p.sum(1, keepdims=True)
        err = (Y - p)
        gW = X.T @ (err @ Wr.T) / n
        gW = np.clip(gW, -1, 1)
        # честная ячейка:
        # partial: часть записей не доходит
        partial = rng.random(W.shape) < partial_rate
        eff = ~partial & ~stuck
        # накопительный шум
        sigma = sigma_base * (1.0 + 0.1 * write_counts)
        noise = rng.normal(0, sigma, W.shape)
        W = W - lr * gW * eff + noise * eff
        # учёт записей и залипаний
        write_counts += eff.astype(np.int32)
        stuck |= write_counts >= endurance
        total_writes += int(eff.sum())
    return W, total_writes


def main():
    t0 = time.perf_counter()
    Xtr, ytr, Xte, yte = load()
    rng = np.random.default_rng(3)
    Wres = (rng.normal(0, 1.0 / np.sqrt(784), (784, H)).astype(np.float32))

    Xs_tr = shift(Xtr[:N_TRAIN])
    Xs_te = shift(Xte)
    Rtr0 = reservoir_rates(Xs_tr, Wres, rng)
    Rte = reservoir_rates(Xs_te, Wres, rng)

    # readout_only: 0 записей в резервуар
    Wr0, br0 = fit_readout(Rtr0, ytr[:N_TRAIN])
    acc_ro = accuracy(Rte, yte, Wr0, br0)

    # полная пластичность через ЧЕСТНУЮ ячейку
    W_fair, writes_fair = fit_full_with_cell(
        Xs_tr, ytr[:N_TRAIN], Wres, rng,
        sigma_base=0.05, partial_rate=0.1, endurance=ENDURANCE)
    Rtr_fair = reservoir_rates(Xs_tr, W_fair, rng)
    Rte_fair = reservoir_rates(Xs_te, W_fair, rng)
    Wr_f, br_f = fit_readout(Rtr_fair, ytr[:N_TRAIN])
    acc_fair = accuracy(Rte_fair, yte, Wr_f, br_f)

    # полная пластичность через ИДЕАЛЬНУЮ ячейку (без partial/stuck/noise)
    W_ideal, writes_ideal = fit_full_with_cell(
        Xs_tr, ytr[:N_TRAIN], Wres, rng,
        sigma_base=0.0, partial_rate=0.0, endurance=10 ** 6)
    Rtr_i = reservoir_rates(Xs_tr, W_ideal, rng)
    Rte_i = reservoir_rates(Xs_te, W_ideal, rng)
    Wr_i, br_i = fit_readout(Rtr_i, ytr[:N_TRAIN])
    acc_ideal = accuracy(Rte_i, yte, Wr_i, br_i)

    res = {
        "acc_readout_only": round(acc_ro, 4),
        "acc_full_fair_cell": round(acc_fair, 4),
        "acc_full_ideal_cell": round(acc_ideal, 4),
        "writes_fair": writes_fair,
        "writes_ideal": writes_ideal,
        "mantra_holds": acc_fair <= acc_ro + 0.01,
        "seconds": round(time.perf_counter() - t0, 1),
    }
    with open(os.path.join(OUT, "cell_advanced.json"), "w",
              encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    print("=" * 70)
    print("CELL ADVANCED v2 · честная ячейка, без утечки теста")
    print("=" * 70)
    print(f"  readout_only (0 записей):        {acc_ro:.4f}")
    print(f"  full · честная ячейка:           {acc_fair:.4f} "
          f"(writes={writes_fair})")
    print(f"  full · идеальная ячейка:         {acc_ideal:.4f} "
          f"(writes={writes_ideal})")
    print(f"  вывод «readout доминирует» устоял: {res['mantra_holds']}")
    print(f"  время: {res['seconds']} с")


if __name__ == "__main__":
    main()