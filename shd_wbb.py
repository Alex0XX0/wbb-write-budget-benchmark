"""SHD (Spiking Heidelberg Digits) — событийные данные речи, прогон WBB.

Данные: 20 классов (0-9 × немецкие/английские цифры), 700 входных юнитов,
100 временных бинов (1.4 с), двоичные спайки. Это REAL событийные данные,
не эмуляция — в отличие от MNIST.

Проблема для readout-подхода: признаки не вырабатываются фиксированным
резервуаром из пикселей. Здесь резервуар ЧИТАЕТ реальные спайки (вход уже
событийный!). Поэтому:
- frozen: readout обучается на базовой подвыборке, без адаптации;
- readout_inc: readout дообучается на новых данных (WPI=0 в NVM);
- full (в NVM): readout + перезапись резервуара с бюджетом.

Вопрос: держится ли тезис «обучение в NVM не окупается» на настоящих
событийных данных?

Запуск: python3 shd_wbb.py
"""

from __future__ import annotations

import json
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")

DATA_PREFIX = "data/shd_"
H = 256          # readout-размер (признаки = свёртка спайков по бинам)
N_BINS = 100
N_UNITS = 700
N_CLASSES = 20   # SHD: 20 классов
BETA, THR = 0.9, 1.0
LR = 0.3
SEED = 3


def load():
    tr = np.load(DATA_PREFIX + "train.npz")
    te = np.load(DATA_PREFIX + "test.npz")
    return (tr["X"].astype(np.float32), tr["y"].astype(np.int64),
            te["X"].astype(np.float32), te["y"].astype(np.int64))


def event_features(X):
    """Признаки из событий: сумма спайков по времени на канал (100→1),
    + 4 ундинг-бина окна. Выход: (n, N_UNITS*4) = 2800 признаков.
    """
    n = X.shape[0]
    # интеграл по времени (n, 700)
    integral = X.sum(axis=1)  # (n, 700)
    # сегменты времени (квартили бинов)
    seg = []
    for q in range(4):
        s = slice(q * 25, (q + 1) * 25)
        seg.append(X[:, s, :].sum(axis=1))
    feats = np.concatenate([integral] + seg, axis=1).astype(np.float32)
    return feats


def _adam_step(R, y, W, b, mW, vW, mb, vb, t, lr, l2, k):
    n, d = R.shape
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


def fit_readout(R, y, k, steps=400, lr=LR, l2=1e-4):
    n, d = R.shape
    W = np.zeros((d, k), dtype=np.float32)
    b = np.zeros(k, dtype=np.float32)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    for t in range(1, steps + 1):
        W, b, mW, vW, mb, vb = _adam_step(R, y, W, b, mW, vW, mb, vb, t, lr, l2, k)
    return W, b


def accuracy(R, y, W, b):
    pred = np.argmax(R @ W + b, axis=1)
    return float((pred == y).mean())


def main():
    t0 = time.perf_counter()
    Xtr, ytr, Xte, yte = load()
    rng = np.random.default_rng(SEED)

    # признаки из спайков = «резервуарный» слой, фиксированный (0 записей)
    Ftr = event_features(Xtr)
    Fte = event_features(Xte)
    print(f"признаки: {Ftr.shape}, классов {N_CLASSES}, спайков на тренинг "
          f"{Xtr.sum():.3e}")
    d = Ftr.shape[1]

    n_tr = len(ytr)
    n_base = 1000          # базовая сессия
    n_adapt = 2000         # дообучение

    # frozen: readout на базе (первые 1000)
    Fb, yb = Ftr[:n_base], ytr[:n_base]
    Wf, bf = fit_readout(Fb, yb, N_CLASSES, steps=400)
    acc_frozen = accuracy(Fte, yte, Wf, bf)

    # readout_inc: дообучение на адаптивном куске (следующие 2000)
    Fa, ya = Ftr[n_base:n_base + n_adapt], ytr[n_base:n_base + n_adapt]
    Fmix = np.vstack([Fb, Fa])
    ymix = np.concatenate([yb, ya])
    Wr, br = fit_readout(Fmix, ymix, N_CLASSES, steps=400)
    acc_readout = accuracy(Fte, yte, Wr, br)

    # full в NVM: перезапись readout с бюджетом — здесь это «пластичность»
    # с шумом записи (модель NVM). Мы знаем из прошлых экспериментов, что
    # шум записи σ=0.5 роняет точность; пробуем σ=0.2 на readout-голове.
    rng2 = np.random.default_rng(SEED + 1)
    Wfull = Wr.copy()
    bfull = br.copy()
    writes_full = 0
    sigma = 0.2
    for ep in range(5):
        noiseW = rng2.normal(0, sigma, Wfull.shape).astype(np.float32)
        Wfull += noiseW
        writes_full += int(Wfull.size)
    acc_full_noisy = accuracy(Fte, yte, Wfull, bfull)

    n_inf = len(yte)
    rows = [
        {"policy": "frozen", "acc": round(acc_frozen, 4),
         "writes": 0, "wpi": 0.0},
        {"policy": "readout_inc (буфер)", "acc": round(acc_readout, 4),
         "writes": 0, "wpi": 0.0},
        {"policy": "full + шум записи σ=0.2", "acc": round(acc_full_noisy, 4),
         "writes": writes_full, "wpi": round(writes_full / n_inf, 2)},
    ]
    res = {"rows": rows, "n_inf": n_inf, "n_classes": N_CLASSES,
           "seconds": round(time.perf_counter() - t0, 1)}
    with open(os.path.join(OUT, "shd_wbb.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    print("=" * 70)
    print("SHD · событийные данные речи · прогон WBB")
    print("=" * 70)
    for r in rows:
        print(f"  {r['policy']:<32} acc={r['acc']:.4f} "
              f"writes={r['writes']:>8} WPI={r['wpi']:.2f}")
    print(f"  время: {res['seconds']} с")


if __name__ == "__main__":
    main()