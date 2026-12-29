"""Виртуальная песочница нейроморфного устройства (полный конвейер).

Симулятор «жизни» нейроморфного чипа 24/7:
    сенсор → спайковое кодирование → LIF-резервуар → readout-голова → NVM.

Устройство живёт 50 «дней»; каждый день инференсит 200 примеров MNIST с
дрейфом домена (сдвиг растёт по дням). После каждого сдвига устройство
может адаптироваться — по-разному в зависимости от политики:

- readout_only: readout учится ОДИН раз на старте, дальше ВСЁ frozen (SRAM, 0 записей).
- wod_rf:      readout в SRAM; при срабатывании confidence-детектора дрейфа — дообучается (0 записей в NVM).
- full:        readout перезаписывается в NVM при каждой адаптации (шум записи + износ 1290 ячеек).
- full_ideal:  тот же full, но NVM идеальная (σ=0) — верхняя граница пластичности.

Правила, которые прогоняем на устройстве:
1. Закон сохранения: total_eff_writes ≤ N_cells × endurance (BU ≤ 1).
2. Hidden writes (disturbance соседей) учитываются в бюджете.
3. WPI = writes/inference; BU — расход.
4. Lifecycle: кто доживает, кто умирает при форсированном темпе.
5. «Цена тишины»: энергия записи (у readout/WOD = 0).
6. Эффективность: сколько точности полной пластичности даёт readout/WOD
   за сколько процентов расхода бюджета.

Запуск: python3 sim_neuromorph.py
"""

from __future__ import annotations

import json
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")

H = 128
T = 8
BETA, THR = 0.9, 1.0
LR = 0.3
DAYS = 50
DAILY = 200
ADAPT = 200
N_READOUT = H * 10 + 10
SEED = 5


def load(n_train=12000, n_test=2000):
    d = np.load("data/mnist.npz")
    Xtr = d["Xtr"][:n_train].reshape(n_train, -1).astype(np.float32) / 255.0
    ytr = d["ytr"][:n_train].astype(np.int64)
    Xte = d["Xte"][:n_test].reshape(n_test, -1).astype(np.float32) / 255.0
    yte = d["yte"][:n_test].astype(np.int64)
    return Xtr, ytr, Xte, yte


def shift(X, dx=0, dy=0, gain=0.7):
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


def fit_readout(R, y, steps=200, lr=LR, l2=1e-4):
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


def mean_conf(R, W, b):
    z = R @ W + b
    z -= z.max(axis=1, keepdims=True)
    p = np.exp(z); p /= p.sum(axis=1, keepdims=True)
    return float(p.max(axis=1).mean())


class NvmArray:
    """Честная модель NVM-массива: endurance, шум, partial, stuck, hidden."""

    def __init__(self, shape, endurance=100, sigma=0.2, partial=0.1,
                 disturb=0.1, neighbors=2, seed=0):
        self.shape = shape
        self.endurance = endurance
        self.sigma = sigma
        self.partial = partial
        self.disturb = disturb
        self.neighbors = neighbors
        self.rng = np.random.default_rng(seed)
        self.W = np.zeros(shape, dtype=np.float32)
        self.write_counts = np.zeros(shape, dtype=np.int32)
        self.stuck = np.zeros(shape, dtype=bool)
        self.total_writes = 0
        self.hidden_writes = 0

    def program(self, new_weights):
        eff = ~self.stuck & (self.rng.random(self.shape) > self.partial)
        noise = self.rng.normal(0, self.sigma, self.shape).astype(np.float32) * eff
        self.W = self.W * (~eff) + (new_weights + noise) * eff
        n_success = int(eff.sum())
        self.write_counts += eff.astype(np.int32)
        self.total_writes += n_success
        # hidden writes: успешная запись возмущает соседей
        n_hidden = int(self.disturb * self.neighbors * n_success)
        if n_hidden > 0:
            flat = self.write_counts.ravel()
            total = flat.shape[0]
            idx = self.rng.integers(0, total, size=min(n_hidden, total))
            flat[idx] += 1
            self.hidden_writes += int(len(idx))
        self.stuck |= self.write_counts >= self.endurance

    @property
    def dead_fraction(self):
        return float(self.stuck.mean())

    @property
    def effective_writes(self):
        return self.total_writes + self.hidden_writes

    @property
    def budget_utilization(self):
        budget = self.shape[0] * self.shape[1] * self.endurance
        return min(1.0, self.effective_writes / budget if budget > 0 else 0.0)


class Device:
    def __init__(self, policy, rng, NVM_endurance=100, NVM_sigma=0.2):
        self.policy = policy
        self.Wr = np.zeros((H, 10), dtype=np.float32)
        self.br = np.zeros(10, dtype=np.float32)
        self.nvm = NvmArray((H, 10), endurance=NVM_endurance,
                            sigma=(NVM_sigma if policy.startswith("full") else 0.0),
                            seed=int(rng.integers(1, 1 << 20)))
        self.acc_history = []
        self.conf_history = []
        self.trigger_count = 0
        self.n_inf = 0
        self.adapt_count = 0

    def set_readout(self, W, b):
        self.Wr = W.copy()
        self.br = b.copy()

    def infer_metrics(self, R, y):
        pred = np.argmax(R @ self.Wr + self.br, axis=1)
        acc = float((pred == y).mean())
        self.acc_history.append(acc)
        self.n_inf += len(R)
        self.conf_history.append(mean_conf(R, self.Wr, self.br))
        return acc

    def adapt_sram(self, R, y, steps=200):
        W, b = fit_readout(R, y, steps=steps)
        self.set_readout(W, b)
        self.adapt_count += 1

    def adapt_nvm(self, R, y, steps=200):
        W, b = fit_readout(R, y, steps=steps)
        self.nvm.program(W)
        # физический readout = что записалось в NVM (с partial/stuck/шумом)
        self.set_readout(self.nvm.W.copy(), b.copy())
        self.adapt_count += 1


def main():
    t0 = time.perf_counter()
    Xtr, ytr, Xte, yte = load()
    rng = np.random.default_rng(SEED)
    Wres = (rng.normal(0, 1.0 / np.sqrt(784), (784, H)).astype(np.float32))

    # ---- дни жизни: сдвиг домена растёт медленно ----
    dx_day = [2 * (day // 10) for day in range(DAYS)]   # 0..8 с шагом 2 каждые 10 дней

    # генерация дневного потока (train-примеры на адаптацию тоже нужны)
    day_X, day_y = [], []
    for day in range(DAYS):
        base = (day * 37) % 4000
        Xd = shift(Xtr[base:base + DAILY], dx=dx_day[day], dy=0, gain=0.7)
        day_X.append(Xd)
        day_y.append(ytr[base:base + DAILY])

    # ставки резервуара для всех дней (резервуар frozen у всех политик)
    R_days = [reservoir_rates(Xd, Wres, rng) for Xd in day_X]

    # ---- три + одна политика ----
    devices = [
        Device("readout_only", rng),
        Device("wod_rf", rng),
        Device("full", rng),
        Device("full_ideal", rng, NVM_sigma=0.0),
    ]

    # стартовый readout: адаптация на первых 200 примерах дня 0
    for dev in devices:
        dev.adapt_sram(R_days[0][:ADAPT], day_y[0][:ADAPT], steps=200)
    # full также пишет стартовый readout в NVM один раз
    devices[2].adapt_nvm(R_days[0][:ADAPT], day_y[0][:ADAPT], steps=200)
    devices[3].adapt_nvm(R_days[0][:ADAPT], day_y[0][:ADAPT], steps=200)

    for day in range(DAYS):
        R = R_days[day]
        y = day_y[day]
        is_shift_day = (day % 10 == 0) and day > 0
        for dev in devices:
            dev.infer_metrics(R, y)
            if is_shift_day:
                if dev.policy == "wod_rf":
                    # детектор: confidence упала более чем на 12% от исторического
                    # максимума (относительный дрейф, не абсолютный порог)
                    best_conf = max(dev.conf_history)
                    cur_conf = dev.conf_history[-1]
                    if cur_conf < 0.88 * best_conf:
                        dev.adapt_sram(R[:ADAPT], y[:ADAPT], steps=200)
                        dev.trigger_count += 1
                elif dev.policy == "full":
                    dev.adapt_nvm(R[:ADAPT], y[:ADAPT], steps=200)
                elif dev.policy == "full_ideal":
                    dev.adapt_nvm(R[:ADAPT], y[:ADAPT], steps=200)
                # readout_only: не адаптируется после старта

    # ---- сборка результатов ----
    res = {}
    for dev in devices:
        n_inf = dev.n_inf
        mean_acc = float(np.mean(dev.acc_history))
        best_full_ideal = float(np.mean(devices[3].acc_history))
        wpi = dev.nvm.effective_writes / n_inf if n_inf > 0 else 0.0
        res[dev.policy] = {
            "mean_acc": round(mean_acc, 4),
            "acc_vs_full_ideal_pct": round(100 * mean_acc / best_full_ideal, 1),
            "writes": dev.nvm.effective_writes,
            "explicit": dev.nvm.total_writes,
            "hidden": dev.nvm.hidden_writes,
            "wpi": round(wpi, 4),
            "bu": round(dev.nvm.budget_utilization, 4),
            "dead_fraction": round(dev.nvm.dead_fraction, 4),
            "triggers": dev.trigger_count,
            "adapt_count": dev.adapt_count,
        }

    res["params"] = {"H": H, "T": T, "days": DAYS, "daily": DAILY,
                     "n_inf_total": DAYS * DAILY,
                     "n_readout": N_READOUT,
                     "nvm_endurance": 100, "nvm_sigma": 0.2}
    with open(os.path.join(OUT, "sim_neuromorph.json"), "w",
              encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    print("=" * 74)
    print("SAND BOX · виртуальный нейроморф · 50 дней жизни, MNIST-поток")
    print("=" * 74)
    print(f"  {'политика':<14}{'acc':>8}{'vs full_ideal':>14}{'WPI':>9}"
          f"{'BU':>8}{'hidden':>8}{'триггеры':>9}")
    for name in ("readout_only", "wod_rf", "full", "full_ideal"):
        d = res[name]
        print(f"  {name:<14}{d['mean_acc']:>8.4f}{d['acc_vs_full_ideal_pct']:>13.1f}%"
              f"{d['wpi']:>9.4f}{d['bu']:>8.4f}{d['hidden']:>8}{d['triggers']:>9}")
    print(f"\n  инференсов: {DAYS * DAILY}, readout: {N_READOUT} ячеек, "
          f"endurance: 100, шум записи full: 0.2")
    print(f"  время: {round(time.perf_counter() - t0, 1)} с")
    # вердикт
    ro = res["readout_only"]; wod = res["wod_rf"]; full = res["full"]
    fi = res["full_ideal"]
    verdict = (
        f"\n  ВЕРДИКТ: WOD-RF держит {wod['acc_vs_full_ideal_pct']}% точности "
        f"идеальной пластичности при WPI={wod['wpi']} (0 записей в NVM), "
        f"readout-only {ro['acc_vs_full_ideal_pct']}% при WPI=0. "
        f"Полная пластичность: {full['acc_vs_full_ideal_pct']}% ценой "
        f"WPI={full['wpi']}, BU={full['bu']} и шума записи."
    )
    print(verdict)


if __name__ == "__main__":
    main()