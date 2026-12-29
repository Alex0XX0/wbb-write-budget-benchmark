"""WBB-2 · Write-on-demand + readout-fallback: эволюция идеи.

Политика WOD-RF (write-on-demand, readout-fallback):
1. Система живёт на readout (WPI=0), веса резервуара заморожены.
2. Каждый инференс считаем «подозрение»: если доверие readout
   (максимальная softmax-вероятность) систематически падает ниже порога,
   это сигнал доменного сдвига.
3. Тогда (и только тогда) делаем ограниченную запись в NVM (fine-tune
   readout в NVM) — но не весь массив, а сколько нужно по бюджету.

Это закрывает главную критику «readout вообще не адаптируется»: он
адаптируется, но только по требованию, и платит за это только тогда,
когда это окупается.

Сравниваем на MNIST с постепенным сдвигом:
- readout_only: никогда не пишет;
- full: пишет всегда (как раньше);
- wod_rf: пишет только при срабатывании детектора.

Метрики: acc на тесте с дрейфом, WPI, BU.
Запуск: python3 wod_fallback.py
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
LR = 0.3
N_ADAPT = 1000
ENDURANCE = 100
CONF_THRESHOLD = 0.5   # ниже — подозреваем сдвиг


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


def predict(R, W, b, k=10):
    z = R @ W + b
    z -= z.max(axis=1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=1, keepdims=True)
    return np.argmax(p, axis=1), p.max(axis=1)


def accuracy(R, y, W, b):
    pred, _ = predict(R, W, b)
    return float((pred == y).mean())


def run_wod_rf(R_stream, y_stream, Rte_s, yte, Wres, rng,
               n_readout, endurance, conf_thr):
    """WOD-RF на потоке: сначала readout, при срабатывании детектора — запись.

    Возвращает acc, writes, n_triggers.
    """
    # начальный readout на первом батче (чистый домен)
    R0 = reservoir_rates(R_stream[0], Wres, rng) if False else None
    # на практике: стартуем с readout, обученного на чистом домене
    Wr = np.zeros((H, 10), dtype=np.float32)
    br = np.zeros(10, dtype=np.float32)
    writes = 0
    n_triggers = 0
    buf_R, buf_y = [], []

    for i, (Rchunk, ychunk) in enumerate(
            zip(np.array_split(R_stream, 20), np.array_split(y_stream, 20))):
        # инференс
        conf = predict(Rchunk, Wr, br)[1]
        # если readout ещё не обучен (все нули) — учим с нуля на первом чанке
        if i == 0 or np.abs(Wr).sum() < 1e-9:
            Wr, br = fit_readout(Rchunk, ychunk, steps=200)
            continue
        mean_conf = conf.mean()
        if mean_conf < conf_thr:
            # сдвиг: добиваем readout на накопленном буфере, это запись
            if len(buf_R) > 0:
                Rall = np.vstack(buf_R + [Rchunk])
                yall = np.concatenate(buf_y + [ychunk])
                Wr, br = fit_readout(Rall, yall, steps=100)
                writes += n_readout   # перезаписали readout
                n_triggers += 1
            buf_R, buf_y = [], []
        else:
            buf_R.append(Rchunk)
            buf_y.append(ychunk)
    acc = accuracy(Rte_s, yte, Wr, br)
    return acc, writes, n_triggers


def main():
    t0 = time.perf_counter()
    Xtr, ytr, Xte, yte = load()
    rng = np.random.default_rng(3)
    Wres = (rng.normal(0, 1.0 / np.sqrt(784), (784, H)).astype(np.float32))

    n_readout = H * 10 + 10

    # Поток с постепенным сдвигом: 20 чанков, dx растёт 0 -> 10
    stream_X = []
    stream_y = []
    for j, dx in enumerate(np.linspace(0, 10, 20)):
        Xs = shift(Xtr[j * 200:(j + 1) * 200], dx=int(dx), dy=2, gain=0.8)
        stream_X.append(Xs)
        stream_y.append(ytr[j * 200:(j + 1) * 200])
    Rs_tr = [reservoir_rates(Xs, Wres, rng) for Xs in stream_X]
    Rte_s = reservoir_rates(shift(Xte, dx=10, dy=2, gain=0.8), Wres, rng)

    # readout_only: обучаемся на первом чанке, дальше не пишем
    Wr0, br0 = fit_readout(Rs_tr[0], stream_y[0], steps=200)
    acc_ro = accuracy(Rte_s, yte, Wr0, br0)

    # write-on-demand + readout-fallback
    acc_wod, writes_wod, n_trig = run_wod_rf(
        np.vstack(Rs_tr), np.concatenate(stream_y), Rte_s, yte, Wres, rng,
        n_readout, ENDURANCE, CONF_THRESHOLD)

    # full: переобучение на всём потоке (как правая граница)
    Rall = np.vstack(Rs_tr)
    yall = np.concatenate(stream_y)
    Wr_f, br_f = fit_readout(Rall, yall, steps=400)
    acc_full = accuracy(Rte_s, yte, Wr_f, br_f)
    writes_full = 400 * n_readout  # 400 шагов перезаписи readout

    n_inf = len(Rte_s)
    rows = [
        {"policy": "readout_only", "acc": round(acc_ro, 4),
         "writes": 0, "wpi": 0.0},
        {"policy": "wod_rf", "acc": round(acc_wod, 4),
         "writes": writes_wod, "wpi": round(writes_wod / n_inf, 3),
         "n_triggers": n_trig},
        {"policy": "full", "acc": round(acc_full, 4),
         "writes": writes_full, "wpi": round(writes_full / n_inf, 3)},
    ]
    res = {"rows": rows, "n_inf": n_inf, "conf_threshold": CONF_THRESHOLD,
           "seconds": round(time.perf_counter() - t0, 1)}
    with open(os.path.join(OUT, "wod_fallback.json"), "w",
              encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    print("=" * 70)
    print("WBB-2 · write-on-demand + readout-fallback (поток со сдвигом)")
    print("=" * 70)
    for r in rows:
        extra = f" (триггеров: {r.get('n_triggers')})" if "n_triggers" in r else ""
        print(f"  {r['policy']:<16} acc={r['acc']:.4f} "
              f"writes={r['writes']:>7} WPI={r['wpi']:.3f}{extra}")
    print(f"  время: {res['seconds']} с")


if __name__ == "__main__":
    main()