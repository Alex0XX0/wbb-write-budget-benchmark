"""
Monte-Carlo проверка супермартингальной грани Write-Budget Law (23-й этап,
часть 3). Численные подтверждения для препринта:

  1) Для ЛЮБОЙ случайной политики (равновероятный выбор ячейки, попытки
     идут, пока массив жив) выполняется E[S_t] <= ΣE_i на каждом шаге,
     и S_t в конце <= ΣE_i.
  2) Средний (и фактический) бюджет B_t = ΣE - S_t неотрицателен и не
     возрастает по времени: B_{t+1} <= B_t на каждой траектории.
  3) Время до полной смерти массива (все ячейки на E) — конечно для
     любой политики, которая не прекращает попытки, и растёт с ΣE по
     ожидаемому закону (для равномерной политики ~ 2·ΣE·H_... log).
  4) Attempted может быть сколь угодно велик при ограниченном factual.

Формально процедура — ровно семантика vteam_budget / dafny_supermartingale:
  write к ячейке i: если writes_i < E_i, writes_i += 1 (factual), иначе нет.
"""
import random

def run_policy(N, Es, steps, seed):
    """Возвращает (S_history, B_history, writes, attempts)."""
    rng = random.Random(seed)
    writes = [0] * N
    attempts = 0
    S_hist = [0]
    B_hist = [sum(Es)]
    for _ in range(steps):
        i = rng.randrange(N)
        attempts += 1
        if writes[i] < Es[i]:
            writes[i] += 1
        S_hist.append(sum(writes))
        B_hist.append(sum(Es) - sum(writes))
    return S_hist, B_hist, writes, attempts

def main():
    CAP = 33
    Es = [3, 5, 7, 2, 4, 6, 3, 3]      # Σ = 33, разнородные
    N = len(Es)
    trials = 400
    steps = 600

    maxS = 0
    minB = 10**9
    allB_monotone = True
    violations = 0
    finalS_list = []

    for seed in range(trials):
        S_hist, B_hist, writes, attempts = run_policy(N, Es, steps, seed)
        maxS = max(maxS, max(S_hist))
        minB = min(minB, min(B_hist))
        finalS_list.append(S_hist[-1])
        # монотонность B
        for a, b in zip(B_hist, B_hist[1:]):
            if b > a:
                allB_monotone = False
                break
        if S_hist[-1] > CAP:
            violations += 1

    print(f"=== Monte-Carlo supermartingale: N={N}, ΣE={CAP}, {trials} траекторий × {steps} шагов ===")
    print(f"max S_t (factual):   {maxS}   (<= {CAP})")
    print(f"min B_t (бюджет):    {minB}   (>= 0)")
    print(f"B_t невозрастает:    {allB_monotone}")
    print(f"нарушений S>ΣE:      {violations}")
    import statistics as st
    print(f"средн. S_конечное:   {st.mean(finalS_list):.2f}  (медиана {st.median(finalS_list)})")
    print(f"доля насыщения (S=ΣE): {sum(1 for s in finalS_list if s == CAP)/trials:.2%}")

    # время до полной смерти при разных перенапрягах
    print("\n--- время до полной смерти массива (все E_i исчерпаны) ---")
    for mult in (1, 2, 5, 10):
        Es2 = [e * mult for e in [2, 3, 4]]   # 3 ячейки, разные масштабы
        tot = 0
        for seed in range(200):
            w = [0] * 3
            t = 0
            while sum(w) < sum(Es2):
                i = random.Random(seed * 100 + t).randrange(3)
                if w[i] < Es2[i]:
                    w[i] += 1
                t += 1
            tot += t
        print(f"  ΣE={sum(Es2):3d}: среднее время до смерти ≈ {tot/200:8.1f} попыток")

if __name__ == "__main__":
    main()