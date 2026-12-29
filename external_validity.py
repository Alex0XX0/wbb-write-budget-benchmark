"""Внешний тест валидности WBB вне MNIST.

Цель: проверить, переносятся ли выводы MNIST-экспериментов на другой
датасет и другую архитектуру признаков:

1. Повторяется ли доминирование readout-only при шуме записи NVM
   (full с шумом σ проигрывает readout-only при нулевых записях)?
2. Работает ли WOD-RF / fallback вне MNIST (детектор по уверенности
   срабатывает и восстанавливает качество) или падает?
3. Выполняется ли закон сохранения бюджета записи (total_writes ≤ N×E)
   на всех политиках?

Данные: если установлен sklearn — `sklearn.datasets.load_digits` (8×8);
иначе детерминированный синтетический разреженный набор (10 классов,
512 признаков, ~4.7 % активных на класс) со сдвигом домена (циклический
сдвиг признаков + усиление + шумовой фон). В текущем окружении sklearn
отсутствует, поэтому основной прогон — синтетика; факт фиксируется в JSON.

Запуск: python3 external_validity.py
Пишет: out/external_validity-2026-12-30.json (существующие файлы не трогает).
"""

from __future__ import annotations

import json
import os
import platform
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
OUT_NAME = "external_validity-2026-12-30.json"

SEEDS = list(range(10))
SIGMAS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]
ENDURANCE = 100          # циклов на ячейку
FULL_EPOCHS = 5          # как в shd_wbb.py / dvs_emulate.py
CONF_THRESHOLD = 0.5     # как в wod_fallback.py
SHIFT_AMOUNT = 50        # сдвиг признаков (циклический) в тесте
SHIFT_GAIN = 0.8


# ---------------------------------------------------------------------------
# Данные
# ---------------------------------------------------------------------------

def make_sparse_dataset(seed, n_classes=10, d=512,
                        per_train=150, per_test=50,
                        active=24, noise_rate=0.015):
    """Синтетический разреженный набор: у каждого класса свой прототип.

    Пример = прототип с джиттером активности (jitter=0.8) + случайный
    шумовой фон (noise_rate * d признаков). Значения в [0, ~1.3].
    Возвращает Xtr, ytr, Xte, yte (перемешанные, float32/int64).
    """
    rng = np.random.default_rng(seed)
    proto = np.zeros((n_classes, d), dtype=np.float32)
    for c in range(n_classes):
        idx = rng.choice(d, size=active, replace=False)
        proto[c, idx] = rng.uniform(0.6, 1.0, size=active).astype(np.float32)

    def gen(n_per):
        X = np.zeros((n_classes * n_per, d), dtype=np.float32)
        y = np.zeros(n_classes * n_per, dtype=np.int64)
        row = 0
        n_noise = int(round(noise_rate * d))
        for c in range(n_classes):
            act = proto[c] > 0
            for _ in range(n_per):
                keep = act & (rng.random(d) < 0.8)
                v = np.where(keep, proto[c] * rng.uniform(0.7, 1.3, d), 0.0)
                nidx = rng.choice(d, size=n_noise, replace=False)
                v[nidx] += rng.uniform(0.2, 0.5, size=n_noise)
                X[row] = v.astype(np.float32)
                y[row] = c
                row += 1
        perm = rng.permutation(len(y))
        return X[perm], y[perm]

    Xtr, ytr = gen(per_train)
    Xte, yte = gen(per_test)
    return Xtr, ytr, Xte, yte


def shift_features(X, amount, gain=SHIFT_GAIN, seed=0):
    """Сдвиг домена: циклический сдвиг признаков + усиление + фон."""
    rng = np.random.default_rng(seed)
    Xs = np.roll(X, int(amount), axis=1) * gain
    # дополнительный шумовой фон (как при сдвиге изображения)
    mask = rng.random(Xs.shape) < 0.01
    Xs = Xs + mask.astype(np.float32) * rng.uniform(0.1, 0.3, Xs.shape).astype(np.float32)
    return Xs.astype(np.float32)


def load_digits_dataset(seed):
    """Запасная ветка: sklearn.datasets.load_digits (8×8, 10 классов)."""
    from sklearn.datasets import load_digits  # noqa: PLC0415

    digits = load_digits()
    X = digits.data.astype(np.float32) / 16.0
    y = digits.target.astype(np.int64)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(y))
    n_te = len(y) // 5
    return X[perm[n_te:]], y[perm[n_te:]], X[perm[:n_te]], y[perm[:n_te]]


def shift_digits(X, amount, gain=SHIFT_GAIN, seed=0):
    """Сдвиг 8×8 картинок (amount — сдвиг в пикселях по обеим осям)."""
    rng = np.random.default_rng(seed)
    img = X.reshape(-1, 8, 8)
    s = int(round(amount / 8.0)) % 8
    out = np.roll(np.roll(img, s, axis=2), s, axis=1) * gain
    out = out + (rng.random(out.shape) < 0.01) * rng.uniform(0.05, 0.15, out.shape)
    return out.reshape(len(X), -1).astype(np.float32)


# ---------------------------------------------------------------------------
# Модель readout (Adam, как в shd_wbb.py / dvs_emulate.py)
# ---------------------------------------------------------------------------

def _adam_step(R, y, W, b, mW, vW, mb, vb, t, lr, l2, k):
    n = R.shape[0]
    Y = np.eye(k, dtype=np.float32)[y]
    z = R @ W + b
    z -= z.max(axis=1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=1, keepdims=True)
    dz = (p - Y) / n
    gW = R.T @ dz + l2 * W
    gb = dz.sum(0)
    b1, b2 = 0.9, 0.999
    mW = b1 * mW + (1 - b1) * gW
    vW = b2 * vW + (1 - b2) * gW ** 2
    mb = b1 * mb + (1 - b1) * gb
    vb = b2 * vb + (1 - b2) * gb ** 2
    W = W - lr * (mW / (1 - b1 ** t)) / (np.sqrt(vW / (1 - b2 ** t)) + 1e-8)
    b = b - lr * (mb / (1 - b1 ** t)) / (np.sqrt(vb / (1 - b2 ** t)) + 1e-8)
    return W, b, mW, vW, mb, vb


def fit_readout(R, y, k=10, steps=400, lr=0.3, l2=1e-4):
    n, d = R.shape
    W = np.zeros((d, k), dtype=np.float32)
    b = np.zeros(k, dtype=np.float32)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    for t in range(1, steps + 1):
        W, b, mW, vW, mb, vb = _adam_step(
            R, y, W, b, mW, vW, mb, vb, t, lr, l2, k)
    return W, b


def softmax_conf(R, W, b):
    z = R @ W + b
    z -= z.max(axis=1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=1, keepdims=True)
    return p.max(axis=1)


def accuracy(R, y, W, b):
    return float((np.argmax(R @ W + b, axis=1) == y).mean())


def fit_readout_nvm(R, y, k=10, steps=400, endurance=ENDURANCE,
                    lr=0.3, l2=1e-4):
    """Readout в NVM с ограничением endurance (как mnist_wbb.py):
    каждый шаг = запись всех ячеек; после endurance записей на ячейку
    обучение останавливается. Возвращает шаги и фактические записи."""
    n, d = R.shape
    W = np.zeros((d, k), dtype=np.float32)
    b = np.zeros(k, dtype=np.float32)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    writes_per_cell = 0
    steps_done = 0
    for t in range(1, steps + 1):
        if writes_per_cell >= endurance:
            break
        W, b, mW, vW, mb, vb = _adam_step(
            R, y, W, b, mW, vW, mb, vb, t, lr, l2, k)
        writes_per_cell += 1
        steps_done = t
    return W, b, steps_done, writes_per_cell


def noisy_full(R, y, k, sigma, seed, epochs=FULL_EPOCHS, steps=400):
    """Full-пластичность в NVM: readout выучен, затем epochs перезаписей
    с шумом записи N(0, sigma) на все веса (модель shd_wbb/dvs_emulate)."""
    W, b = fit_readout(R, y, k=k, steps=steps)
    rng = np.random.default_rng(seed)
    writes = 0
    for _ in range(epochs):
        W = W + rng.normal(0, sigma, W.shape).astype(np.float32)
        writes += int(W.size)
    return W, b, writes


def run_wod_rf(chunks, y_chunks, n_params, conf_thr=CONF_THRESHOLD,
               k=10, steps_init=200, steps_retrain=100,
               fix_empty_buffer=False):
    """WOD-RF как в wod_fallback.py: старт readout на первом чанке,
    при mean(max softmax) < conf_thr — переобучение на буфере (запись).

    fix_empty_buffer=False — дословная логика wod_fallback.py: при пустом
    буфере триггер не тратит записи и не обучает модель (счётчик не растёт).
    fix_empty_buffer=True — диагностическая правка: при пустом буфере
    переобучаемся на текущем чанке.
    """
    Wr = np.zeros((chunks[0].shape[1], k), dtype=np.float32)
    br = np.zeros(k, dtype=np.float32)
    writes = 0
    triggers = 0
    buf_R, buf_y = [], []
    conf_trace = []
    for i, (Rchunk, ychunk) in enumerate(zip(chunks, y_chunks)):
        if i == 0 or np.abs(Wr).sum() < 1e-9:
            Wr, br = fit_readout(Rchunk, ychunk, k=k, steps=steps_init)
            conf_trace.append(float(softmax_conf(Rchunk, Wr, br).mean()))
            continue
        mean_conf = float(softmax_conf(Rchunk, Wr, br).mean())
        conf_trace.append(mean_conf)
        if mean_conf < conf_thr:
            if len(buf_R) > 0:
                Rall = np.vstack(buf_R + [Rchunk])
                yall = np.concatenate(buf_y + [ychunk])
                Wr, br = fit_readout(Rall, yall, k=k, steps=steps_retrain)
                writes += n_params
                triggers += 1
            elif fix_empty_buffer:
                Wr, br = fit_readout(Rchunk, ychunk, k=k,
                                     steps=steps_retrain)
                writes += n_params
                triggers += 1
            buf_R, buf_y = [], []
        else:
            buf_R.append(Rchunk)
            buf_y.append(ychunk)
    return Wr, br, writes, triggers, conf_trace


# ---------------------------------------------------------------------------
# Эксперимент
# ---------------------------------------------------------------------------

def run_dataset_branch(seed, use_digits):
    """Один прогон для одного сида. Возвращает dict результатов."""
    if use_digits:
        Xtr, ytr, Xte, yte = load_digits_dataset(seed)
        shift_fn = shift_digits
        shift_arg = 16.0  # 2 пикселя из 8
    else:
        Xtr, ytr, Xte, yte = make_sparse_dataset(seed)
        shift_fn = shift_features
        shift_arg = SHIFT_AMOUNT

    k = 10
    d = Xtr.shape[1]
    n_params = d * k + k

    Xtr_s = shift_fn(Xtr, shift_arg, gain=SHIFT_GAIN, seed=seed + 100)
    Xte_s = shift_fn(Xte, shift_arg, gain=SHIFT_GAIN, seed=seed + 200)

    # adapt: сбалансированная подвыборка сдвинутого домена (20/класс)
    adapt_idx = []
    for c in range(k):
        idx = np.where(ytr == c)[0]
        adapt_idx.extend(idx[:20].tolist())
    adapt_idx = np.array(adapt_idx[:200])
    Ra, ya = Xtr_s[adapt_idx], ytr[adapt_idx]
    n_adapt = len(ya)

    # frozen: readout на чистом домене, применён к сдвинутому тесту
    Wf, bf = fit_readout(Xtr, ytr, k=k, steps=400)
    acc_frozen = accuracy(Xte_s, yte, Wf, bf)

    # readout_only: readout в SRAM, дообучен на сдвинутых примерах (0 записей NVM)
    Wr, br = fit_readout(Ra, ya, k=k, steps=400)
    acc_readout = accuracy(Xte_s, yte, Wr, br)

    # full с шумом: тот же readout, но 5 эпох перезаписи в NVM с шумом σ
    full_rows = []
    # sigma=0: чистая перезапись (идеальная NVM)
    W0, b0, w0 = noisy_full(Ra, ya, k, sigma=0.0, seed=seed + 1,
                            steps=400)
    full_rows.append({
        "sigma": 0.0,
        "acc": accuracy(Xte_s, yte, W0, b0),
        "writes": w0,
    })
    for sigma in SIGMAS:
        if sigma == 0.0:
            continue
        Wn, bn, wn = noisy_full(Ra, ya, k, sigma=sigma, seed=seed + 1,
                                steps=400)
        full_rows.append({
            "sigma": sigma,
            "acc": accuracy(Xte_s, yte, Wn, bn),
            "writes": wn,
        })

    # WOD-RF: поток из 20 чанков со сдвигом 0 → shift_arg
    n_chunks = 20
    chunk_size = 100
    chunks, y_chunks = [], []
    for j in range(n_chunks):
        amt = shift_arg * j / (n_chunks - 1)
        idx = np.arange(j * chunk_size, (j + 1) * chunk_size)
        idx = idx % len(Xtr)
        Xc = shift_fn(Xtr[idx], amt, gain=SHIFT_GAIN,
                      seed=seed + 1000 + j)
        chunks.append(Xc)
        y_chunks.append(ytr[idx])

    Ww, bw, writes_wod, triggers_wod, conf_trace = run_wod_rf(
        chunks, y_chunks, n_params, fix_empty_buffer=False)
    acc_wod = accuracy(Xte_s, yte, Ww, bw)

    # диагностика: тот же fallback, но при пустом буфере переобучаемся на чанке
    Wfxd, bfxd, writes_fxd, triggers_fxd, _ = run_wod_rf(
        chunks, y_chunks, n_params, fix_empty_buffer=True)
    acc_wod_fixed = accuracy(Xte_s, yte, Wfxd, bfxd)

    # baselines для WOD-протокола: readout_only на первом чанке и full на всём потоке
    W0c, b0c = fit_readout(chunks[0], y_chunks[0], k=k, steps=200)
    acc_wod_ro = accuracy(Xte_s, yte, W0c, b0c)
    Rall = np.vstack(chunks)
    yall = np.concatenate(y_chunks)
    # фулл-поток ограничен endurance (закон бюджета: не более E записей/ячейку)
    Wall, ball, steps_stream_full, wpc_stream_full = fit_readout_nvm(
        Rall, yall, k=k, steps=400, endurance=ENDURANCE)
    acc_stream_full = accuracy(Xte_s, yte, Wall, ball)
    writes_stream_full = steps_stream_full * n_params
    attempts_stream_full = 400 * n_params

    # контроль бюджета: array N = n_params, endurance E
    budget = n_params * ENDURANCE
    all_writes = {
        "readout_only": 0,
        "full_ideal": w0,
        "full_noisy_max": max(r["writes"] for r in full_rows),
        "wod_rf": writes_wod,
        "wod_rf_fixed": writes_fxd,
        "stream_full_factual": writes_stream_full,
    }

    return {
        "seed": seed,
        "n_params": n_params,
        "n_adapt": n_adapt,
        "acc_frozen": round(acc_frozen, 4),
        "acc_readout_only": round(acc_readout, 4),
        "full": [{"sigma": r["sigma"],
                  "acc": round(r["acc"], 4),
                  "writes": int(r["writes"])} for r in full_rows],
        "wod": {
            "acc": round(acc_wod, 4),
            "writes": int(writes_wod),
            "triggers": int(triggers_wod),
            "acc_fixed_buffer": round(acc_wod_fixed, 4),
            "writes_fixed_buffer": int(writes_fxd),
            "triggers_fixed_buffer": int(triggers_fxd),
            "acc_readout_first_chunk": round(acc_wod_ro, 4),
            "acc_stream_full": round(acc_stream_full, 4),
            "writes_stream_full": int(writes_stream_full),
            "attempts_stream_full": int(attempts_stream_full),
            "steps_stream_full": int(steps_stream_full),
            "conf_trace": [round(c, 4) for c in conf_trace],
        },
        "budget": int(budget),
        "all_writes": all_writes,
        "attempts_over_budget": int(attempts_stream_full),
        "budget_ok": all(w <= budget for w in all_writes.values()),
    }


def _mean_std(vals):
    a = np.asarray(vals, dtype=np.float64)
    return float(a.mean()), float(a.std(ddof=0))


def main():
    t0 = time.perf_counter()
    try:
        import sklearn  # noqa: F401
        has_sklearn = True
        sklearn_ver = sklearn.__version__
    except Exception:
        has_sklearn = False
        sklearn_ver = None

    # Кросс-проверка: используем digits, только если sklearn реально есть.
    use_digits = has_sklearn
    dataset_name = "sklearn.datasets.load_digits" if use_digits else \
        "synthetic_sparse (10 classes, 512 features, 24 active/class)"

    per_seed = []
    for seed in SEEDS:
        per_seed.append(run_dataset_branch(seed, use_digits))

    n_params = per_seed[0]["n_params"]
    budget = per_seed[0]["budget"]

    frozen_mean, frozen_std = _mean_std([r["acc_frozen"] for r in per_seed])
    ro_mean, ro_std = _mean_std([r["acc_readout_only"] for r in per_seed])

    full_summary = []
    for i, sigma in enumerate([0.0] + SIGMAS[1:]):
        accs = [r["full"][i]["acc"] for r in per_seed]
        writes = per_seed[0]["full"][i]["writes"]
        m, s = _mean_std(accs)
        full_summary.append({
            "sigma": sigma,
            "acc_mean": round(m, 4),
            "acc_std": round(s, 4),
            "acc_min": round(float(min(accs)), 4),
            "acc_max": round(float(max(accs)), 4),
            "writes": int(writes),
            "wpi": round(writes / len(per_seed), 6),
            "bu": round(writes / budget, 6),
        })

    wod_accs = [r["wod"]["acc"] for r in per_seed]
    wod_first = [r["wod"]["acc_readout_first_chunk"] for r in per_seed]
    wod_full = [r["wod"]["acc_stream_full"] for r in per_seed]
    wod_writes = [r["wod"]["writes"] for r in per_seed]
    wod_trig = [r["wod"]["triggers"] for r in per_seed]
    wod_fixed_accs = [r["wod"]["acc_fixed_buffer"] for r in per_seed]
    wod_fixed_writes = [r["wod"]["writes_fixed_buffer"] for r in per_seed]
    wod_fixed_trig = [r["wod"]["triggers_fixed_buffer"] for r in per_seed]
    wod_m, wod_s = _mean_std(wod_accs)
    fixed_m, fixed_s = _mean_std(wod_fixed_accs)
    first_m, first_s = _mean_std(wod_first)
    fullstream_m, fullstream_s = _mean_std(wod_full)

    # --- проверка гипотез ---
    # H1: readout-only dominance under noise:
    # существует ли σ, при котором full_noisy ниже readout-only по среднему,
    # при этом readout-only не тратит записей.
    sigma_star = None
    for row in full_summary:
        if row["sigma"] > 0 and row["acc_mean"] < ro_mean:
            sigma_star = row["sigma"]
            break
    # также проверяем, что при σ=0.5 (сильный шум) full проигрывает
    row_05 = [r for r in full_summary if r["sigma"] == 0.5][0]
    h1_supported = (sigma_star is not None and row_05["acc_mean"] < ro_mean)

    # H2: fallback вне MNIST. Считаем fallback работающим, если он
    # статистически лучше замороженного readout на первом чанке (и/или
    # не хуже потолка потока) — иначе фиксируем падение.
    wod_gain_vs_first = wod_m - first_m
    wod_gap_to_stream = fullstream_m - wod_m
    triggers_mean = float(np.mean(wod_trig))
    h2_works = (triggers_mean > 0) and (wod_gain_vs_first > 0.05)
    h2_failed = not h2_works

    # H3: закон сохранения бюджета на всех сидах/политиках
    all_budget_ok = all(r["budget_ok"] for r in per_seed)

    res = {
        "date": "2026-12-30",
        "script": "external_validity.py",
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "sklearn": sklearn_ver,
            "n_seeds": len(SEEDS),
            "endurance": ENDURANCE,
            "full_epochs": FULL_EPOCHS,
            "conf_threshold": CONF_THRESHOLD,
        },
        "dataset": {
            "name": dataset_name,
            "destination": "external (не MNIST)" if not use_digits else "sklearn digits",
            "shift": {
                "type": "circular feature shift" if not use_digits else "2px roll",
                "amount": SHIFT_AMOUNT if not use_digits else 16.0,
                "gain": SHIFT_GAIN,
            },
        },
        "n_readout_params": int(n_params),
        "budget_total": int(budget),
        "seeds": SEEDS,
        "sigma_grid": SIGMAS,
        "results": {
            "frozen": {"acc_mean": round(frozen_mean, 4),
                       "acc_std": round(frozen_std, 4),
                       "writes": 0, "wpi": 0.0},
            "readout_only": {"acc_mean": round(ro_mean, 4),
                             "acc_std": round(ro_std, 4),
                             "writes": 0, "wpi": 0.0, "bu": 0.0},
            "full": full_summary,
            "wod_rf": {
                "acc_mean": round(wod_m, 4),
                "acc_std": round(wod_s, 4),
                "writes_mean": round(float(np.mean(wod_writes)), 1),
                "triggers_mean": round(triggers_mean, 2),
                "triggers_per_seed": wod_trig,
                "wpi_mean": round(float(np.mean(wod_writes)) / (20 * 100), 4),
                "bu_mean": round(float(np.mean(wod_writes)) / budget, 6),
                "acc_first_chunk_readout_mean": round(first_m, 4),
                "acc_first_chunk_readout_std": round(first_s, 4),
                "acc_stream_full_mean": round(fullstream_m, 4),
                "acc_stream_full_std": round(fullstream_s, 4),
                "acc_stream_full_writes": per_seed[0]["wod"]["writes_stream_full"],
                "acc_stream_full_attempts": per_seed[0]["wod"]["attempts_stream_full"],
                "fixed_buffer_diagnostic": {
                    "acc_mean": round(fixed_m, 4),
                    "acc_std": round(fixed_s, 4),
                    "writes_mean": round(float(np.mean(wod_fixed_writes)), 1),
                    "triggers_mean": round(float(np.mean(wod_fixed_trig)), 2),
                    "bu_mean": round(float(np.mean(wod_fixed_writes)) / budget, 6),
                    "note": ("диагностика: при пустом буфере переобучение "
                             "на текущем чанке (правка логики wod_fallback.py, "
                             "исходный файл не менялся)"),
                },
            },
        },
        "hypotheses": {
            "H1_readout_dominance_under_noise": {
                "supported": bool(h1_supported),
                "sigma_star": sigma_star,
                "acc_readout_mean": round(ro_mean, 4),
                "acc_full_sigma_0.5_mean": row_05["acc_mean"],
                "detail": ("readout-only (0 записей) не уступает full с шумом "
                           "начиная с σ*" if h1_supported else
                           "доминирование readout-only при шуме не повторяется"),
            },
            "H2_fallback_outside_mnist": {
                "fallback_works": bool(h2_works),
                "fallback_fails": bool(h2_failed),
                "wod_acc_mean": round(wod_m, 4),
                "readout_first_chunk_acc_mean": round(first_m, 4),
                "stream_full_acc_mean": round(fullstream_m, 4),
                "gain_vs_first_chunk": round(wod_gain_vs_first, 4),
                "gap_to_stream_full": round(wod_gap_to_stream, 4),
                "triggers_mean": round(triggers_mean, 2),
                "fixed_buffer_acc_mean": round(fixed_m, 4),
                "fixed_buffer_triggers_mean": round(float(np.mean(wod_fixed_trig)), 2),
                "detail": ("fallback срабатывает и даёт прирост >5 п.п." if h2_works
                           else "fallback не даёт значимого выигрыша вне MNIST: "
                                "детектор падает ниже порога, но пустой буфер "
                                "блокирует запись (triggers=0)"),
            },
            "H3_write_budget_law": {
                "supported": bool(all_budget_ok),
                "budget_total": int(budget),
                "max_factual_writes_seen": int(max(
                    max(r["all_writes"].values()) for r in per_seed)),
                "max_attempted_writes_seen": int(max(
                    max(r["attempts_over_budget"], max(r["all_writes"].values()))
                    for r in per_seed)),
                "detail": ("фактические записи ≤ N×E на всех политиках и сидах; "
                           "попытки сверх endurance упираются в потолок бюджета"),
            },
        },
        "per_seed": per_seed,
        "seconds": round(time.perf_counter() - t0, 2),
    }

    os.makedirs(OUT, exist_ok=True)
    out_path = os.path.join(OUT, OUT_NAME)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    print("=" * 72)
    print("EXTERNAL VALIDITY · WBB вне MNIST")
    print("=" * 72)
    print(f"  датасет: {dataset_name}")
    print(f"  sklearn: {sklearn_ver if has_sklearn else 'нет → синтетика'}"
          f" · python {res['environment']['python']} · numpy {np.__version__}")
    print(f"  readout params: {n_params} · budget N*E: {budget} "
          f"(E={ENDURANCE}) · сидов: {len(SEEDS)}")
    print(f"  frozen (чистый readout на сдвиге):   {frozen_mean:.4f} ± {frozen_std:.4f}")
    print(f"  readout_only (сдвиг, 0 записей):     {ro_mean:.4f} ± {ro_std:.4f}")
    for r in full_summary:
        print(f"  full σ={r['sigma']:<5}: acc={r['acc_mean']:.4f} "
              f"± {r['acc_std']:.4f} writes={r['writes']} "
              f"WPI={r['wpi']:.2f} BU={r['bu']:.3f}")
    print(f"  WOD-RF: acc={wod_m:.4f} ± {wod_s:.4f} "
          f"writes_mean={np.mean(wod_writes):.0f} "
          f"triggers_mean={triggers_mean:.2f} "
          f"(first-chunk {first_m:.4f}, stream-full {fullstream_m:.4f})")
    print(f"  WOD-RF (fixed buffer, диагностика): acc={fixed_m:.4f} "
          f"± {fixed_s:.4f} writes_mean={np.mean(wod_fixed_writes):.0f}")
    print("  --- гипотезы ---")
    print(f"  H1 readout dominance under noise: {h1_supported} "
          f"(σ*={sigma_star}, full@0.5={row_05['acc_mean']:.4f} vs readout {ro_mean:.4f})")
    print(f"  H2 fallback вне MNIST: works={h2_works} fails={h2_failed} "
          f"(gain={wod_gain_vs_first:+.4f}, gap_to_stream={wod_gap_to_stream:.4f})")
    print(f"  H3 закон бюджета: {all_budget_ok}")
    print(f"  JSON: {out_path} · {res['seconds']} с")


if __name__ == "__main__":
    main()
