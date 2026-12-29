"""DVS-Gesture: честная событийная эмуляция движений руки.

DVS-камера (128x128) генерирует спайки на изменения яркости. Жест руки =
активная точка/полоса, движущаяся по сетке во времени. Мы эмулируем
11 классов жестов (как DVS-Gesture, 11 категорий):
  0 вверх, 1 вниз, 2 влево, 3 вправо, 4 диагональ \/, 5 диагональ /\,
  6 круг (CW), 7 круг (CCW), 8 взмах влево-вправо, 9 взмах вверх-вниз,
  10 «зигзаг»

Вход событийный: бинарные спайки T×H×W (T=50 бинов, сетка 32×32 —
эквивалент 128×128 с пулингом 4×4). Это даёт ПРОСТРАНСТВЕННУЮ структуру,
которой не было в SHD.

Признаки = свёртка по времени: интеграл + 4 сегмента (как в SHD), затем
сумма по пространству в 4 квадрантах + глобальный интеграл → вектор
признаков d = 5·(H·W) = 5120. Резервуаром здесь выступает сама
пространственная сцена.

Политики: frozen / readout_inc / full+NVM-шум. Вопрос тот же: окупается ли
пластичность в NVM на событийном видео?

Запуск: python3 dvs_emulate.py
"""

from __future__ import annotations

import json
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")

GRID = 32
T = 50
N_CLASSES = 11
LR = 0.3
SEED = 3


def make_vector_grid(start, end, width=2, step=2):
    """Движение полосы из start в end по сетке (линейная интерполяция).

    Возвращает список позиций [x0,y0],[x1,y1],... по времени T.
    """
    sx, sy = start
    ex, ey = end
    steps = T // step
    out = []
    for i in range(T):
        k = min(i // step, steps - 1) / max(steps - 1, 1)
        x = int(round(sx + (ex - sx) * k))
        y = int(round(sy + (ey - sy) * k))
        out.append((x, y))
    return out


def make_circle(center, radius=10, cw=True, step=2):
    out = []
    cx, cy = center
    for i in range(T):
        ang = 2 * np.pi * (i / T) * (1 if cw else -1)
        x = int(round(cx + radius * np.cos(ang)))
        y = int(round(cy + radius * np.sin(ang)))
        if i % step == 0:
            out.append((x, y))
    # добить до T
    while len(out) < T:
        out.append(out[-1])
    return out[:T]


def make_patrol(axis, step=2):
    """Взмах: точка ходит туда-сюда по оси."""
    out = []
    for i in range(T):
        phase = (i // step) % 4
        frac = [0.0, 0.33, 0.66, 1.0][phase]
        if axis == 0:      # горизонталь
            x = int(round(5 + (GRID - 6) * frac))
            y = GRID // 2
        else:              # вертикаль
            x = GRID // 2
            y = int(round(5 + (GRID - 6) * frac))
        out.append((x, y))
    return out


def make_zigzag(step=2):
    out = []
    for i in range(T):
        seg = (i // (T // 4)) % 2
        k = (i % (T // 4)) / max(T // 4 - 1, 1)
        if seg == 0:
            x = int(5 + (GRID - 6) * k)
        else:
            x = int(GRID - 6 - (GRID - 11) * k)
        y = 8 + (seg * 12)
        out.append((x, y))
    return out


def trajectory(cls):
    c = GRID // 2
    m = 6
    if cls == 0:   return make_vector_grid((c, GRID - m), (c, m))
    if cls == 1:   return make_vector_grid((c, m), (c, GRID - m))
    if cls == 2:   return make_vector_grid((GRID - m, c), (m, c))
    if cls == 3:   return make_vector_grid((m, c), (GRID - m, c))
    if cls == 4:   return make_vector_grid((GRID - m, GRID - m), (m, m))
    if cls == 5:   return make_vector_grid((m, GRID - m), (GRID - m, m))
    if cls == 6:   return make_circle((c, c), radius=10, cw=True)
    if cls == 7:   return make_circle((c, c), radius=10, cw=False)
    if cls == 8:   return make_patrol(0)   # взмах влево-вправо
    if cls == 9:   return make_patrol(1)   # взмах вверх-вниз
    return make_zigzag()


def gen_example(cls, rng):
    """Один пример: (T, GRID, GRID) двоичные спайки с шумом."""
    tr = trajectory(cls)
    X = np.zeros((T, GRID, GRID), dtype=np.float32)
    for t, (x, y) in enumerate(tr):
        x = min(max(x, 0), GRID - 1)
        y = min(max(y, 0), GRID - 1)
        X[t, y, x] = 1.0
        if rng.random() < 0.3:            # несколько соседних пикселей
            dx = rng.integers(-1, 2); dy = rng.integers(-1, 2)
            X[t, min(max(y + dy, 0), GRID - 1),
              min(max(x + dx, 0), GRID - 1)] = 1.0
    # шумовые спайки (фон) — ~0.5% пикселей за весь клип
    n_noise = int(GRID * GRID * T * 0.005)
    for _ in range(n_noise):
        X[rng.integers(T), rng.integers(GRID), rng.integers(GRID)] = 1.0
    return X


def event_features(X):
    """Свёртка по времени: интеграл + 4 сегмента → (n, 5·GRID²)."""
    n = X.shape[0]
    integral = X.sum(axis=1)                      # (n, GRID, GRID)
    segs = []
    for q in range(4):
        s = slice(q * T // 4, (q + 1) * T // 4)
        segs.append(X[:, s, :, :].sum(axis=1))
    feats = np.concatenate([integral] + segs, axis=1)   # (n, 5, GRID, GRID)
    return feats.reshape(n, -1).astype(np.float32)


def _adam_step(R, y, W, b, mW, vW, mb, vb, t, lr, l2, k):
    n = R.shape[0]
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
    return float((np.argmax(R @ W + b, axis=1) == y).mean())


def main():
    t0 = time.perf_counter()
    rng = np.random.default_rng(SEED)
    n_per_cls = 80
    n_base, n_adapt = 30, 30

    Xtr, ytr = [], []
    Xte, yte = [], []
    for cls in range(N_CLASSES):
        for i in range(n_per_cls):
            ex = gen_example(cls, rng)
            (Xtr if i < n_per_cls - 20 else Xte).append(ex)
            (ytr if i < n_per_cls - 20 else yte).append(cls)
    Xtr = np.stack(Xtr); ytr = np.array(ytr)
    Xte = np.stack(Xte); yte = np.array(yte)
    print(f"train {Xtr.shape}, test {Xte.shape}, спайков на пример "
          f"{Xtr[0].sum():.1f}")

    Ftr = event_features(Xtr)
    Fte = event_features(Xte)
    d = Ftr.shape[1]

    Fb, yb = Ftr[:n_base * N_CLASSES], ytr[:n_base * N_CLASSES]
    Fa, ya = Ftr[n_base * N_CLASSES:(n_base + n_adapt) * N_CLASSES], \
             ytr[n_base * N_CLASSES:(n_base + n_adapt) * N_CLASSES]

    Wf, bf = fit_readout(Fb, yb, N_CLASSES, steps=400)
    acc_frozen = accuracy(Fte, yte, Wf, bf)

    Fmix = np.vstack([Fb, Fa])
    ymix = np.concatenate([yb, ya])
    Wr, br = fit_readout(Fmix, ymix, N_CLASSES, steps=400)
    acc_readout = accuracy(Fte, yte, Wr, br)

    # full + шум записи в NVM
    rng2 = np.random.default_rng(SEED + 1)
    Wfull = Wr.copy(); bfull = br.copy()
    writes = 0
    for ep in range(5):
        Wfull += rng2.normal(0, 0.2, Wfull.shape).astype(np.float32)
        writes += int(Wfull.size)
    acc_full_noisy = accuracy(Fte, yte, Wfull, bfull)

    n_inf = len(yte)
    rows = [
        {"policy": "frozen", "acc": round(acc_frozen, 4),
         "writes": 0, "wpi": 0.0},
        {"policy": "readout_inc (буфер)", "acc": round(acc_readout, 4),
         "writes": 0, "wpi": 0.0},
        {"policy": "full + шум записи σ=0.2", "acc": round(acc_full_noisy, 4),
         "writes": writes, "wpi": round(writes / n_inf, 2)},
    ]
    res = {"rows": rows, "n_inf": n_inf, "n_classes": N_CLASSES,
           "seconds": round(time.perf_counter() - t0, 1)}
    with open(os.path.join(OUT, "dvs_emulate.json"), "w",
              encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    print("=" * 70)
    print("DVS-GESTURE · событийная эмуляция 11 жестов (32×32×50)")
    print("=" * 70)
    for r in rows:
        print(f"  {r['policy']:<28} acc={r['acc']:.4f} "
              f"writes={r['writes']:>8} WPI={r['wpi']:.2f}")
    print(f"  время: {res['seconds']} с")


if __name__ == "__main__":
    main()