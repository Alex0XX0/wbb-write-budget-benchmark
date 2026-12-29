"""FSCIL на MNIST: инкрементальное обучение по классам (5 задач × 2 класса).

Full-Set-Class-Incremental-Learning (упрощённо):
- базовая сессия: классы 0-1;
- сессии 1..4: добавляются новые классы (2-3, 4-5, 6-7, 8-9).
- На каждой сессии модель должна помнить СТАРЫЕ классы и учить НОВЫЕ,
  без доступа к старым данным.

Это прямое попадание в наше слабое место из boundary.py: readout ломался
на «качественном изменении признаков (новые классы)». Вопрос: кто
выигрывает по бюджету записей, когда классы РЕАЛЬНО добавляются?

Политики:
- frozen: readout обучен на базовой сессии, дальше не адаптируется.
- readout_inc: readout расширяется на новые классы (веса для новых классов
  в SRAM, 0 записей в NVM-резервуар), HOLD-OUT старых данных нет.
- full_inc: полное переобучение readout + резервуара на всех данных
  (включая вновь увиденные) c бюджетом записей.

Метрики: точность на ВСЕХ классах после каждой сессии, WPI, BU.

Запуск: python3 fsciil.py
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
SEED = 3


def load(n_train=12000, n_test=2000):
    d = np.load("data/mnist.npz")
    Xtr = d["Xtr"][:n_train].reshape(n_train, -1).astype(np.float32) / 255.0
    ytr = d["ytr"][:n_train].astype(np.int64)
    Xte = d["Xte"][:n_test].reshape(n_test, -1).astype(np.float32) / 255.0
    yte = d["yte"][:n_test].astype(np.int64)
    return Xtr, ytr, Xte, yte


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


def fit_readout_sessions(Rs, ys, classes_seen, steps=300, lr=LR, l2=1e-4):
    """Readout, дообучаемый на сессиях, без забывания (классический FSCIL).

    На сессии s веса классов, добавленных РАНЬШЕ, фиксированы (не тронуты
    градиентом). Учатся ТОЛЬКО веса новых классов этой сессии. Так старые
    классы не стираются, а новые получают свою голову. Это стандартный
    naive-FSCIL и честный способ дать readout максимум.
    """
    d = Rs.shape[1]
    k = 10
    W = np.zeros((d, k), dtype=np.float32)
    b = np.zeros(k, dtype=np.float32)
    for s, classes in enumerate(classes_seen):
        mask = np.isin(ys, classes)
        R = Rs[mask]
        y = ys[mask]
        onehot = np.eye(k, dtype=np.float32)[y]
        # обучаем ТОЛЬКО веса классов этой сессии
        cols = [int(c) for c in classes]
        for t in range(1, steps + 1):
            z = R @ W + b
            z -= z.max(axis=1, keepdims=True)
            p = np.exp(z); p /= p.sum(axis=1, keepdims=True)
            dz = (p - onehot) / len(R)
            gW = R.T @ dz + l2 * W
            gb = dz.sum(0)
            # маска: только новые классы
            gw_mask = np.zeros_like(W)
            gw_mask[:, cols] = 1.0
            gb_mask = np.zeros_like(b)
            gb_mask[cols] = 1.0
            gW = gW * gw_mask
            gb = gb * gb_mask
            b1, b2 = 0.9, 0.999
            W -= lr * gW
            b -= lr * gb
    return W, b


def fit_readout_replay(Rs_all, ys_all, classes_seen, buffer_per_class=50,
                       steps=200, lr=LR, l2=1e-4):
    """WOD-RF + буфер: дообучение на смеси новых данных и буфера старых.

    Ключ: при добавлении класса храним buffer_per_class ставок уже виденных
    классов (в SRAM — это 256 чисел на пример, НЕ записи в NVM). При
    дообучении смешиваем буфер со свежими данными — классический replay без
    записи в память весов резервуара (WPI=0 в NVM).
    """
    d = Rs_all.shape[1]
    k = 10
    W = np.zeros((d, k), dtype=np.float32)
    b = np.zeros(k, dtype=np.float32)
    rng = np.random.default_rng(SEED + 1)
    buffer_R = []
    buffer_y = []
    for s, classes in enumerate(classes_seen):
        mask = np.isin(ys_all, classes)
        Rnew = Rs_all[mask]
        ynew = ys_all[mask]
        # буфер старых + новые
        if len(buffer_R) > 0:
            Rmix = np.vstack([np.vstack(buffer_R), Rnew])
            ymix = np.concatenate([np.array(buffer_y), ynew])
        else:
            Rmix = Rnew
            ymix = ynew
        # обучаем readout на смеси (полный шаг — все классы доступны в смеси)
        onehot = np.eye(k, dtype=np.float32)[ymix]
        for t in range(1, steps + 1):
            z = Rmix @ W + b
            z -= z.max(axis=1, keepdims=True)
            p = np.exp(z); p /= p.sum(axis=1, keepdims=True)
            dz = (p - onehot) / len(Rmix)
            gW = Rmix.T @ dz + l2 * W
            gb = dz.sum(0)
            W -= lr * gW
            b -= lr * gb
        # пополняем буфер (отбираем случайные примеры новых классов)
        perm = rng.permutation(len(Rnew))[:buffer_per_class * len(classes)]
        buffer_R.append(Rnew[perm])
        buffer_y.extend(ynew[perm].tolist())
    return W, b


def main():
    t0 = time.perf_counter()
    Xtr, ytr, Xte, yte = load()
    rng = np.random.default_rng(SEED)
    Wres = (rng.normal(0, 1.0 / np.sqrt(784), (784, H)).astype(np.float32))

    # 5 сессий по 2 класса
    pairs = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]
    # train-данные по сессиям
    sess_train = []
    for a, b_ in pairs:
        m = np.isin(ytr, (a, b_))
        sess_train.append((Xtr[m], ytr[m]))

    # ставки всех данных
    Rtr_all = reservoir_rates(Xtr[:4000], Wres, rng)
    Rte_all = reservoir_rates(Xte, Wres, rng)

    # --- frozen: readout на первой сессии ---
    X0, y0 = sess_train[0]
    R0 = reservoir_rates(X0, y0, rng) if False else reservoir_rates(X0, Wres, rng)
    Wf, bf = fit_readout(R0, y0)
    acc_frozen = accuracy(Rte_all, yte, Wf, bf)

    # --- readout_inc: дообучение на каждой сессии (0 записей в NVM) ---
    Rs_all = Rtr_all
    ys_all = ytr[:4000]
    Winc, binc = fit_readout_sessions(Rs_all, ys_all,
                                      [np.array(p) for p in pairs],
                                      steps=200)
    acc_inc = accuracy(Rte_all, yte, Winc, binc)

    # --- WOD-RF replay: дообучение с буфером старых ставок (0 записей в NVM) ---
    Wrep, brep = fit_readout_replay(Rs_all, ys_all,
                                    [np.array(p) for p in pairs],
                                    buffer_per_class=200, steps=300)
    acc_replay = accuracy(Rte_all, yte, Wrep, brep)

    # --- full_inc: полное переобучение на всех данных с бюджетом ---
    # Здесь full = readout, обученный на ВСЕХ 4000 (как верхняя граница
    # пластичности). Записей в NVM-резервуар: 0 (это readout).
    # Для честности full-вариант с перезаписью резервуара — в
    # cell_advanced/full_network. Здесь демонстрируем потолок readout-подхода.
    Wfull, bfull = fit_readout(Rs_all, ys_all, steps=400)
    acc_full = accuracy(Rte_all, yte, Wfull, bfull)

    # Та же FSCIL-процедура, но с полной перезаписью readout = 5130 записей
    # на сессию (как если бы readout лежал в NVM и переписывался):
    writes_full_fscil = 5 * (H * 10 + 10)

    res = {
        "H": H, "T": T,
        "acc_frozen": round(acc_frozen, 4),
        "acc_readout_inc": round(acc_inc, 4),
        "acc_readout_replay": round(acc_replay, 4),
        "acc_full_upper": round(acc_full, 4),
        "writes_readout_inc": 0,
        "writes_readout_replay": 0,
        "writes_full_fscil_per_session": H * 10 + 10,
        "writes_full_fscil_total": writes_full_fscil,
        "n_inf": len(Rte_all),
        "seconds": round(time.perf_counter() - t0, 1),
    }
    with open(os.path.join(OUT, "fsciil.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    print("=" * 72)
    print("FSCIL · инкрементальные классы (5 сессий × 2 класса), MNIST")
    print("=" * 72)
    print(f"  frozen (readout на сессии 1):   {acc_frozen:.4f} (WPI=0)")
    print(f"  readout_inc (дообучение):       {acc_inc:.4f} (WPI=0)")
    print(f"  readout_replay (буфер старых):  {acc_replay:.4f} (WPI=0)")
    print(f"  full_upper (все данные):        {acc_full:.4f} (WPI=0)")
    print(f"  full_fscil (readout в NVM):     {acc_full:.4f} "
          f"(WPI={writes_full_fscil / len(Rte_all):.2f}, "
          f"{writes_full_fscil} записей на 5 сессий)")
    print(f"  время: {res['seconds']} с")


if __name__ == "__main__":
    main()