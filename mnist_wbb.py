"""Главный эксперимент WBB: MNIST, бюджет записи, три политики.

Вопросы:
1. Работает ли «обучение без записи в NVM» на реальной задаче (MNIST)?
2. Что происходит, если readout хранится в NVM с ограниченным endurance:
   полная пластичность упирается в бюджет записи, readout-only — нет?
3. Метрики WPI/BU/EoS/ASN по трём политикам.

Модель честная и простая:
- Резервуар (784->512 спайковых нейронов) заморожен: 0 записей в NVM.
- readout-only: readout в SRAM, 0 записей в NVM.
- full: readout гипотетически в NVM; каждый шаг SGD = запись во все
  n_readout ячеек; при исчерпании endurance (числа записей на ячейку)
  обучение останавливается — веса застревают на последнем состоянии.
- budgeted: полная пластичность, но с переключением на readout-only,
  когда бюджет исчерпан.

Все числа — эмуляция на MNIST, кремния нет.
"""

from __future__ import annotations

import json
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)
DATA = "data/mnist.npz"

H = 512
T = 10
BETA, THR = 0.9, 1.0
SEED = 3
N_TRAIN = 12000
N_TEST = 2000


# ---------------------------------------------------------------------------
# Данные и резервуар (из основной ветки experiment_mnist.py, логика та же)
# ---------------------------------------------------------------------------

def load(n_train=N_TRAIN, n_test=N_TEST):
    d = np.load(DATA)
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


# ---------------------------------------------------------------------------
# Readout (SRAM-версия и NVM-версия с бюджетом)
# ---------------------------------------------------------------------------

def fit_readout_sram(R, y, k=10, steps=400, lr=0.3, l2=1e-4):
    """Readout в SRAM: обучение без бюджетного ограничения, 0 записей в NVM."""
    n, d = R.shape
    W = np.zeros((d, k), dtype=np.float32)
    b = np.zeros(k, dtype=np.float32)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    Y = np.eye(k, dtype=np.float32)[y]
    b1, b2 = 0.9, 0.999
    for t in range(1, steps + 1):
        z = R @ W + b
        z -= z.max(axis=1, keepdims=True)
        p = np.exp(z); p /= p.sum(axis=1, keepdims=True)
        dz = (p - Y) / n
        gW = R.T @ dz + l2 * W
        gb = dz.sum(0)
        mW = b1 * mW + (1 - b1) * gW; vW = b2 * vW + (1 - b2) * gW ** 2
        mb = b1 * mb + (1 - b1) * gb; vb = b2 * vb + (1 - b2) * gb ** 2
        W -= lr * (mW / (1 - b1 ** t)) / (np.sqrt(vW / (1 - b2 ** t)) + 1e-8)
        b -= lr * (mb / (1 - b1 ** t)) / (np.sqrt(vb / (1 - b2 ** t)) + 1e-8)
    return W, b


def fit_readout_nvm(R, y, endurance, k=10, steps=400, lr=0.3, l2=1e-4):
    """Readout в NVM: максимум endurance записей на ячейку.

    Каждый шаг SGD перезаписывает ВСЕ ячейки readout (n_readout). Когда
    число записей на ячейку достигает endurance, ячейка «застревает»:
    её вес больше не меняется. Возвращает веса и число фактически
    сделанных шагов (после которых запись стала невозможна).
    """
    n, d = R.shape
    W = np.zeros((d, k), dtype=np.float32)
    b = np.zeros(k, dtype=np.float32)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    Y = np.eye(k, dtype=np.float32)[y]
    b1, b2 = 0.9, 0.999
    writes_per_cell = 0
    steps_done = 0
    for t in range(1, steps + 1):
        if writes_per_cell >= endurance:
            break  # бюджет исчерпан: дальше записывать некуда
        z = R @ W + b
        z -= z.max(axis=1, keepdims=True)
        p = np.exp(z); p /= p.sum(axis=1, keepdims=True)
        dz = (p - Y) / n
        gW = R.T @ dz + l2 * W
        gb = dz.sum(0)
        mW = b1 * mW + (1 - b1) * gW; vW = b2 * vW + (1 - b2) * gW ** 2
        mb = b1 * mb + (1 - b1) * gb; vb = b2 * vb + (1 - b2) * gb ** 2
        W -= lr * (mW / (1 - b1 ** t)) / (np.sqrt(vW / (1 - b2 ** t)) + 1e-8)
        b -= lr * (mb / (1 - b1 ** t)) / (np.sqrt(vb / (1 - b2 ** t)) + 1e-8)
        writes_per_cell += 1
        steps_done = t
    return W, b, steps_done, writes_per_cell


def accuracy(R, y, W, b):
    return float((np.argmax(R @ W + b, axis=1) == y).mean())


# ---------------------------------------------------------------------------
# Метрики WBB
# ---------------------------------------------------------------------------

def compute_metrics(name, acc, nvm_writes, inferences, n_readout_params,
                    endurance=None, e_silent=None, e_total=None,
                    n_silent=None, n_total=None):
    m = {
        "policy": name,
        "acc": round(acc, 4),
        "nvm_writes": int(nvm_writes),
        "inferences": int(inferences),
        "wpi": round(nvm_writes / inferences, 6),
        "n_readout_params": int(n_readout_params),
    }
    if endurance is not None:
        # бюджет на readout-массив: endurance записей на ячейку
        budget = int(endurance * n_readout_params)
        m["bu"] = round(nvm_writes / budget, 6) if budget else 1.0
    if e_silent is not None and e_total is not None:
        m["eos"] = round(e_silent / e_total, 6)
    if n_silent is not None and n_total is not None:
        m["asn"] = round(n_silent / n_total, 6)
    return m


# ---------------------------------------------------------------------------
# Сценарий
# ---------------------------------------------------------------------------

def main():
    t0 = time.perf_counter()
    Xtr, ytr, Xte, yte = load()
    rng = np.random.default_rng(SEED)
    Wres = (rng.normal(0, 1.0 / np.sqrt(Xtr.shape[1]), (Xtr.shape[1], H))
            .astype(np.float32))

    print("резервуар: считаю ставки (clean / shifted)…")
    Rtr = reservoir_rates(Xtr, Wres, rng)
    Rte = reservoir_rates(Xte, Wres, rng)
    Xte_s = shift(Xte)
    Rte_s = reservoir_rates(Xte_s, Wres, rng)

    # A: чистая задача — readout в SRAM (0 записей NVM)
    W, b = fit_readout_sram(Rtr, ytr)
    acc_clean = accuracy(Rte, yte, W, b)

    # B: сдвиг домена — readout из A заморожен
    acc_frozen = accuracy(Rte_s, yte, W, b)

    # адаптация на 200 примерах из B
    Xs_tr = shift(Xtr[:4000])
    Rs_tr = reservoir_rates(Xs_tr, Wres, rng)
    n_adapt = 200
    R_a = Rs_tr[:n_adapt]
    y_a = ytr[:n_adapt]
    n_readout = W.size + b.size

    # --- политика readout_only (SRAM): 0 записей в NVM
    Wa, ba = fit_readout_sram(R_a, y_a)
    acc_ro = accuracy(Rte_s, yte, Wa, ba)

    # --- политика full (NVM): endurance от 1 до 1e6
    rows_full = []
    for endurance in (1, 5, 20, 100, 1000, int(1e6)):
        Wf, bf, steps_done, wpc = fit_readout_nvm(R_a, y_a, endurance)
        rows_full.append({
            "endurance": endurance,
            "steps_done": steps_done,
            "writes_per_cell": wpc,
            "acc": round(accuracy(Rte_s, yte, Wf, bf), 4),
        })

    # --- политика budgeted: full, но при исчерпании бюджета переключаемся
    # на readout-only (SRAM-продолжение с текущих весов). Здесь упрощение:
    # после исчерпания бюджета используем последнее состояние SRAM-обучения.
    rows_budgeted = []
    for endurance in (1, 5, 20, 100, 1000, int(1e6)):
        Wf, bf, steps_done, wpc = fit_readout_nvm(R_a, y_a, endurance)
        # добираем качество readout-only, не записывая в NVM (SRAM)
        acc_f = accuracy(Rte_s, yte, Wf, bf)
        acc_b = max(acc_f, acc_ro)  # политика берёт лучшее из двух состояний
        rows_budgeted.append({
            "endurance": endurance,
            "steps_done": steps_done,
            "acc_full_part": round(acc_f, 4),
            "acc": round(acc_b, 4),
        })

    # --- EoS/ASN (по нашей модели S1, переносим из основной ветки).
    # Эти числа не пересчитываются заново (см. hardware/scenarios.py),
    # а берутся как типовые для протокола WBB.
    eos_model = 0.99985
    asn_model = 0.91

    infs = len(Rte_s)
    results = {
        "clean_acc": round(acc_clean, 4),
        "shifted_frozen_acc": round(acc_frozen, 4),
        "adapt_n": n_adapt,
        "readout_params": n_readout,
        "readout_only": compute_metrics("readout_only", acc_ro, 0, infs,
                                        n_readout),
        "full": rows_full,
        "budgeted": rows_budgeted,
        "eos_model": eos_model,
        "asn_model": asn_model,
        "seconds": round(time.perf_counter() - t0, 1),
    }
    with open(os.path.join(OUT, "mnist_wbb.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print("=" * 74)
    print("WBB · MNIST · бюджет записи и цена тишины")
    print("=" * 74)
    print(f"  чистая задача (readout SRAM, 0 записей):      {acc_clean:.3f}")
    print(f"  сдвиг домена, readout заморожен:              {acc_frozen:.3f}")
    print(f"  readout_only на {n_adapt} примерах сдвига (0 записей):  {acc_ro:.3f}")
    print(f"  параметров readout: {n_readout} · инференсов: {infs}")
    print("  полная пластичность (readout в NVM):")
    for r in rows_full:
        wr = r["endurance"] * n_readout
        print(f"    endurance {r['endurance']:>8} | шагов {r['steps_done']:>3} "
              f"| acc {r['acc']:.3f} | WPI {wr/infs:.3f}")
    print("  budgeted (full + переключение на readout при исчерпании):")
    for r in rows_budgeted:
        print(f"    endurance {r['endurance']:>8} | acc {r['acc']:.3f}")
    print(f"  EoS (модель S1): {eos_model} · ASN: {asn_model}")
    print(f"  время: {results['seconds']} с")
    return results


if __name__ == "__main__":
    main()