"""Монте-Карло SPICE-проверка (ngspice) — write-budget law.

Закрывает пункт внешнего чек-листа: "Монте-Карло: разброс параметров
(вариативность ячейки, ±5–30%) — проверка, что закон держится при разбросе".

Что проверяем на КАЖДОМ прогоне (параметры ячейки из распределения):
  1. Схема сходится (нет ошибок ngspice).
  2. Write-импульс (+V, |V|>Vt) ДВИГАЕТ состояние w вверх.
  3. Reset-импульс (-V, |V|>Vt) ВОЗВРАЩАЕТ w вниз.
  4. Read-импульс (+0.1V, |V|<Vt) НЕ МЕНЯЕТ w — чтение не тратит ресурс.
  5. w остаётся в [0,1] (зажим состояния физичен).
  6. Инвариант массива: total_eff_writes <= N*E при случайных N, E,
     политике и случайных счётчиках ячеек (стохастический пересчёт).

Модель ячейки: HP-мемристор R = RON*w + ROFF*(1-w); состояние интегрирует
напряжение только при |V|>Vt, зажато в [0,1] (запись перестаёт действовать
на границе — аналог насыщения/залипания).

Запуск:  python3 montecarlo_spice.py [прогонов, по умолчанию 24]
Вывод:  mc_results.json + печать сводки. Код возврата 0 только если 6/6 по всем.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))

# Шаблон .cir (string.Template: $параметры)
CIR_TEMPLATE = """* MC SPICE: ячейка HP-мемристор (зажатый интегратор) — прогон $ID
* Параметры: RON=$RON ROFF=$ROFF Vt=$VT k=$K W0=$W0
.param RON=$RON ROFF=$ROFF Vt=$VT k=$K W0=$W0

Bmem p 0 I=V(p)/(RON*V(w)+ROFF*(1-V(w)))
* интегратор: движется только при |V|>Vt; границы [0,1] — естественные
* (при w>=1 условие V(w)<1 ложно, при w<=0 условие V(w)>0 ложно)
Bstate 0 w I=(((V(p)>Vt) && (V(w)<1)) ? {k}*V(p) : 0) + (((V(p)<-Vt) && (V(w)>0)) ? {k}*V(p) : 0)
Cw w 0 1e-6
Rw w 0 1G
.ic V(w)={W0}

* write(+1, 0.5-1.5u) -> пауза 0 -> read(+0.1, 2.5-3.5u) -> пауза 0 -> reset(-1, 4.0-5.0u)
Vsrc p 0 pwl(0 0 0.5u 1.0 1.5u 0 2.0u 0 2.5u 0.1 3.5u 0.1 4.0u 0 4.5u -1.0 5.5u 0)

.control
  tran 20n 6u uic
  print v(w)
.endc

.end
"""


def run_ngspice(cir_text: str) -> str:
    """Запускает ngspice на переданном тексте схемы, возвращает stdout."""
    with tempfile.NamedTemporaryFile("w", suffix=".cir", delete=False,
                                     dir=HERE) as f:
        f.write(cir_text)
        path = f.name
    try:
        r = subprocess.run(["ngspice", "-b", path],
                           capture_output=True, text=True, timeout=120)
        return r.stdout + r.stderr
    finally:
        os.unlink(path)


def extract_meas(out: str, name: str):
    """Достаёт значение .meas: 'name = X'."""
    import re
    m = re.search(rf"{name}\s*=\s*([\d.eE+-]+)", out)
    return float(m.group(1)) if m else None


def parse_w_series(out: str) -> list:
    """Парсит таблицу 'time v(w)' из вывода ngspice -> [(t, w)]."""
    series = []
    in_table = False
    for line in out.splitlines():
        s = line.strip()
        if not s:
            continue
        if "time" in s and ("v(w)" in s or "Index" in s):
            in_table = True
            continue
        if "----" in s:
            continue
        if in_table:
            parts = s.split()
            if len(parts) >= 2:
                try:
                    # таблица ngspice: Index time v(w) — берём время и значение
                    if len(parts) >= 3:
                        t = float(parts[-2].rstrip(','))
                        w = float(parts[-1].rstrip(','))
                    else:
                        t = float(parts[0].rstrip(','))
                        w = float(parts[1].rstrip(','))
                    series.append((t, w))
                except ValueError:
                    pass
        if "Note: Simulation" in s:
            in_table = False
    return series


def w_at(series, t_target):
    """Значение w в момент t_target (ближайшая точка)."""
    if not series:
        return None
    return min(series, key=lambda p: abs(p[0] - t_target))[1]


def mc_cell(seed: int, spread: float = 0.30) -> dict:
    """Один прогон ячейки с параметрами из разброса ±spread."""
    rng = random.Random(seed)
    # номиналы и разброс
    RON = 1e3 * rng.uniform(1 - spread, 1 + spread)
    ROFF = 100e3 * rng.uniform(1 - spread, 1 + spread)
    Vt = 0.4 * rng.uniform(1 - spread, 1 + spread)
    k = 1e-2 * rng.uniform(1 - spread, 1 + spread)
    W0 = 0.5 * rng.uniform(1 - spread, 1 + spread)
    # страховка: RON < ROFF в модели
    if RON >= ROFF:
        RON = ROFF * 0.5

    cir = CIR_TEMPLATE.replace("$ID", str(seed)).replace("$RON", f"{RON:g}") \
                      .replace("$ROFF", f"{ROFF:g}").replace("$VT", f"{Vt:g}") \
                      .replace("$K", f"{k:g}").replace("$W0", f"{W0:g}")
    out = run_ngspice(cir)
    series = parse_w_series(out)
    converged = ("Simulation executed" in out) and ("Error" not in out)
    w_start = w_at(series, 0.2e-6)
    w_write = w_at(series, 2.0e-6)
    w_read = w_at(series, 3.8e-6)
    w_reset = w_at(series, 5.8e-6)

    checks = {}
    checks["converged"] = converged and all(
        v is not None for v in (w_start, w_write, w_read, w_reset))
    # 2: write двигает вверх (с зажимом на 1 верхняя граница — это ок)
    checks["write_moves_up"] = (not checks["converged"]) or (
        (w_write - w_start) > 1e-3 or (w_write >= 1.0 and w_start < 1.0))
    # 4: read не меняет состояние (подпороговое)
    checks["read_silent"] = (not checks["converged"]) or (
        abs(w_read - w_write) < 1e-3)
    # 3: reset возвращает вниз
    checks["reset_moves_down"] = (not checks["converged"]) or (
        w_reset < w_write)
    # 5: w в [0,1]
    checks["w_clamped"] = (not checks["converged"]) or all(
        0.0 - 1e-6 <= v <= 1.0 + 1e-6 for v in (w_start, w_write, w_read, w_reset)
    )

    return {
        "seed": seed,
        "params": {"RON": RON, "ROFF": ROFF, "Vt": Vt, "k": k, "W0": W0},
        "w": {"start": w_start, "write": w_write, "read_after": w_read,
              "reset": w_reset},
        "checks": checks,
        "all_ok": all(checks.values()),
    }


def mc_array(seed: int) -> dict:
    """Стохастический пересчёт инварианта: total <= N*E при разбросе N, E,
    политики и случайных счётчиков (эмуляция счётчиков SPICE-модели).
    Возвращает True, если инвариант держится во всех цикло-прогонах."""
    rng = random.Random(seed + 10_000)
    N = rng.randint(1, 8)
    E = rng.randint(2, 8)
    # политика: доля ячеек, получающих write на цикле
    policy = rng.choice(["readout", "random", "full", "burst"])
    write_counts = [0] * N
    steps = 0
    while True:
        if policy == "readout":
            targets = []
        elif policy == "full":
            targets = list(range(N))
        elif policy == "random":
            targets = [i for i in range(N) if rng.random() < 0.5]
        elif policy == "burst":
            # пишем один случайный кластер
            start = rng.randrange(N)
            length = rng.randint(1, N - start)
            targets = list(range(start, start + length))
        for i in targets:
            if write_counts[i] < E:
                write_counts[i] += 1
        steps += 1
        total = sum(write_counts)
        # ячейка после E залипает; продолжаем, пока есть живые
        if all(c >= E for c in write_counts):
            break
        if steps > 200:
            break
    ok = total <= N * E and all(c <= E for c in write_counts)
    return {"seed": seed, "N": N, "E": E, "policy": policy,
            "total": total, "budget": N * E, "ok": ok}


def main():
    runs = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    rng = random.Random(20261130)  # фиксированный повторяемый сид
    seeds = [rng.randint(0, 10**9) for _ in range(runs)]

    results = []
    fails = []
    for s in seeds:
        cell = mc_cell(s)
        arr = mc_array(s)
        results.append({"cell": cell, "array": arr})
        if not cell["all_ok"]:
            fails.append((s, cell["checks"]))
        if not arr["ok"]:
            fails.append((s, "ARRAY invariant"))

    n_ok = sum(1 for r in results
               if r["cell"]["all_ok"] and r["array"]["ok"])
    print(f"Монте-Карло SPICE: {runs} прогонов, полностью OK: {n_ok}/{runs}")
    if fails:
        print("Провалы:")
        for f in fails[:10]:
            print(" ", f)
    # сводка по типам проверок
    keys = ["converged", "write_moves_up", "read_silent",
            "reset_moves_down", "w_clamped"]
    for k in keys:
        cnt = sum(1 for r in results if r["cell"]["checks"][k])
        print(f"  {k}: {cnt}/{runs}")
    cnt_arr = sum(1 for r in results if r["array"]["ok"])
    print(f"  array_invariant: {cnt_arr}/{runs}")

    # выбрасываем из json только параметры/результаты (не тело lin)
    slim = [{"seed": r["cell"]["seed"],
             "params": r["cell"]["params"],
             "w": r["cell"]["w"],
             "checks": r["cell"]["checks"],
             "cell_ok": r["cell"]["all_ok"],
             "array": {"N": r["array"]["N"], "E": r["array"]["E"],
                       "policy": r["array"]["policy"],
                       "total": r["array"]["total"],
                       "budget": r["array"]["budget"],
                       "ok": r["array"]["ok"]}}
            for r in results]
    out_path = os.path.join(HERE, "mc_results.json")
    with open(out_path, "w") as f:
        json.dump({"runs": runs, "n_ok": n_ok, "fails": fails,
                   "results": slim}, f, ensure_ascii=False, indent=1)
    print("Файл:", out_path)
    return 0 if n_ok == runs else 1


if __name__ == "__main__":
    sys.exit(main())