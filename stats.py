"""Статистический прогон WBB: 2 задачи × 10 сидов × 3 политики.

Цель — статистическая устойчивость вывода «readout-only не хуже full, но с WPI=0»
должен держаться на 10 независимых запусках с доверительными интервалами
и парным t-тестом, а не на одном прогоне.

Данные: data/mnist.npz (MNIST), data/fashion_mnist.npz.

Запуск: python3 stats.py            # полный, ~несколько минут
         python3 stats.py --quick   # 3 сида, для быстрой проверки
"""

from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)

H = 512           # нейронов резервуара (как в mnist_wbb.py)
T = 10
BETA, THR = 0.9, 1.0
N_TRAIN = 12000
N_TEST = 2000
N_ADAPT = 200
ENDURANCE = 100
LR = 0.3


def load(path, n_train=N_TRAIN, n_test=N_TEST):
    d = np.load(path)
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


def fit_readout_nvm(R, y, endurance, sigma, steps=400, lr=LR, l2=1e-4, seed=7):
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


def run_one_task(path, n_seeds):
    Xtr, ytr, Xte, yte = load(path)
    Rs_tr_all = None
    Rte_all = None
    Rte_s_all = None

    # готовим резервуарные ставки для 4000 примеров сдвига (общие для сидов)
    Xs_tr = shift(Xtr[:4000])
    rows = []
    P = 5130  # параметров readout (512*10 + 10)

    # единственный разовый прогон резервуара на чистом и сдвинутом
    for run in range(n_seeds):
        rng = np.random.default_rng(run)
        Wres = (rng.normal(0, 1.0 / np.sqrt(784), (784, H)).astype(np.float32))
        if Rs_tr_all is None:
            Rs_tr_all = reservoir_rates(Xs_tr, Wres, rng)
            Rte_all = reservoir_rates(Xte, Wres, rng)
            Rte_s_all = reservoir_rates(shift(Xte), Wres, rng)
        else:
            # для остальных сидов резервуар разный -> нужны свои ставки
            Rs_tr_all = reservoir_rates(Xs_tr, Wres, rng)
            Rte_all = reservoir_rates(Xte, Wres, rng)
            Rte_s_all = reservoir_rates(shift(Xte), Wres, rng)

        Ra = Rs_tr_all[:N_ADAPT]
        ya = ytr[:N_ADAPT]

        # readout-only (SRAM)
        W, b = fit_readout(Ra, ya)
        acc_ro = accuracy(Rte_s_all, yte, W, b)

        # full NVM без шума (σ=0)
        Wf, bf, wpc = fit_readout_nvm(Ra, ya, ENDURANCE, 0.0, seed=run)
        acc_full0 = accuracy(Rte_s_all, yte, Wf, bf)

        # full NVM с шумом σ=0.5
        Wf2, bf2, _ = fit_readout_nvm(Ra, ya, ENDURANCE, 0.5, seed=run)
        acc_full5 = accuracy(Rte_s_all, yte, Wf2, bf2)

        rows.append({
            "seed": run,
            "readout_only": round(acc_ro, 4),
            "full_noise0": round(acc_full0, 4),
            "full_noise05": round(acc_full5, 4),
            "writes": wpc * P,
            "wpi": round(wpc * P / len(Rte_s_all), 6),
        })
    return rows, P


def summarize(rows, key):
    import statistics as st
    vals = [r[key] for r in rows]
    m = st.mean(vals)
    sd = st.stdev(vals) if len(vals) > 1 else 0.0
    ci95 = 1.96 * sd / np.sqrt(len(vals))
    return {"mean": round(m, 4), "sd": round(sd, 4),
            "ci95": round(ci95, 4), "n": len(vals)}


def paired_ttest(a, b):
    """Парный t-тест: H0 — разность средних = 0. Возвращает t и p."""
    import statistics as st
    d = [x - y for x, y in zip(a, b)]
    n = len(d)
    md = st.mean(d)
    sd = st.stdev(d) if n > 1 else 0.0
    if sd == 0:
        return float("inf"), 0.0
    t = md / (sd / np.sqrt(n))
    # точный двусторонний p по t-распределению (df = n-1); fallback — нормальное
    try:
        from scipy.stats import t as _tdist
        p = float(2.0 * _tdist.sf(abs(t), n - 1))
    except Exception:
        from math import erf
        p = 2 * (1 - 0.5 * (1 + erf(abs(t) / np.sqrt(2))))
    return t, p


def run(n_seeds, quick=False):
    tasks = [("mnist", "data/mnist.npz"),
             ("fashion", "data/fashion_mnist.npz")]
    results = {}
    for name, path in tasks:
        rows, P = run_one_task(path, n_seeds)
        ro = [r["readout_only"] for r in rows]
        f0 = [r["full_noise0"] for r in rows]
        f5 = [r["full_noise05"] for r in rows]

        t_ro_f0, p_ro_f0 = paired_ttest(ro, f0)
        t_ro_f5, p_ro_f5 = paired_ttest(ro, f5)

        results[name] = {
            "n_seeds": n_seeds,
            "readout_only": summarize(rows, "readout_only"),
            "full_noise0": summarize(rows, "full_noise0"),
            "full_noise05": summarize(rows, "full_noise05"),
            "writes": rows[0]["writes"],
            "wpi": rows[0]["wpi"],
            "ttest_ro_vs_full0": {"t": round(t_ro_f0, 3), "p": round(p_ro_f0, 6)},
            "ttest_ro_vs_full05": {"t": round(t_ro_f5, 3), "p": round(p_ro_f5, 6)},
            "rows": rows,
        }

    results["endurance"] = ENDURANCE
    results["n_adapt"] = N_ADAPT
    with open(os.path.join(OUT, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print("=" * 76)
    print("WBB · статистика: 2 задачи × 10 сидов × 3 политики")
    print("=" * 76)
    for name in ("mnist", "fashion"):
        r = results[name]
        print(f"\n--- {name} (n_seeds={r['n_seeds']}) ---")
        print(f"  readout_only   : {r['readout_only']}")
        print(f"  full σ=0       : {r['full_noise0']}")
        print(f"  full σ=0.5     : {r['full_noise05']}")
        print(f"  t-тест ro vs full0 : t={r['ttest_ro_vs_full0']['t']} "
              f"p={r['ttest_ro_vs_full0']['p']}")
        print(f"  t-тест ro vs full5 : t={r['ttest_ro_vs_full05']['t']} "
              f"p={r['ttest_ro_vs_full05']['p']}")
        print(f"  WPI readout=0; full: {r['wpi']}")
    return results


if __name__ == "__main__":
    n = 3 if "--quick" in sys.argv else 10
    t0 = time.perf_counter()
    run(n)
    print(f"\nвремя: {time.perf_counter() - t0:.0f} с")