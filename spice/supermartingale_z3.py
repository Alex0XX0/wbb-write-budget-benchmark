"""
Z3-проверка supermartingale-грани Write-Budget Law (23-й этап, часть 2).

Утверждение (для массива ячеек с индивидуальными E_i):
  S = Σ writes_i   (factual writes)
  B = ΣE_i - S     (остаточный бюджет записи)

Для ЛЮБОЙ пары состояний (до/после одного attempted-шага):
  (SM1) 0 <= B_new                            (бюджет не уходит в минус)
  (SM2) B_new <= B_old                        (невозрастание, супермартингал)
  (SM3) 0 <= S_new - S_old <= 1               (factual меняется на 0/1 за шаг)

Z3 ищет КОНТР-ПРИМЕР: если найдёт Assign(0<=i<N) с нарушением любого из
условий — значит закон (супермартингальная грань) НЕ выполняется.
Результат: UNSAT => свойство доказано для всех состояний/шагов данного
класса (поточечно, не только среднее).

Дополнительно (вероятностная грань):
  для любого профиля attempts >= 0:  S = Σ min(attempts_i, E_i) <= ΣE_i
  => E[S] <= ΣE_i  (линейность ожидания). Проверяется символьным
  неравенством min(a_i, E_i) <= E_i.
"""
from z3 import *

# ============ 1) Поточечный супермартингальный инвариант ============

def check_pointwise(N=5, maxE=4):
    s = Solver()
    # состояния: writes_old, writes_new (целые, неотрицат. <= E), E_i
    E      = [Int(f"E{i}") for i in range(N)]
    w_old  = [Int(f"wold{i}") for i in range(N)]
    w_new  = [Int(f"wnew{i}") for i in range(N)]
    # флаги: какая ячейка получила попытку (ровно одна)
    pick   = [Bool(f"pick{i}") for i in range(N)]

    # диапазоны
    for i in range(N):
        s.add(E[i] >= 1, E[i] <= maxE)
        s.add(w_old[i] >= 0, w_old[i] <= E[i])
        s.add(w_new[i] >= 0, w_new[i] <= E[i])
    # ровно одна попытка
    s.add(Or(*pick))
    for i in range(N):
        for j in range(N):
            if i != j:
                s.add(Implies(And(pick[i], pick[j]), False))

    # семантика шага: w_new[i] = w_old[i]+1 если pick[i] и w_old[i]<E[i],
    #                   w_new[i] = w_old[i]   если pick[i] и w_old[i]=E[i] (залипание)
    #                   w_new[i] = w_old[i]   если не pick[i]
    for i in range(N):
        s.add(Implies(And(pick[i], w_old[i] < E[i]), w_new[i] == w_old[i] + 1))
        s.add(Implies(And(pick[i], w_old[i] == E[i]), w_new[i] == w_old[i]))
        s.add(Implies(Not(pick[i]), w_new[i] == w_old[i]))

    S_old = Sum(w_old)
    S_new = Sum(w_new)
    B_old = Sum(E) - S_old
    B_new = Sum(E) - S_new

    # Поиск нарушения (SM1) или (SM2) или (SM3)
    violation = Or(B_new < 0, B_new > B_old,
                   S_new - S_old < 0, S_new - S_old > 1)
    s.add(violation)
    res = s.check()
    print(f"--- pointwise N={N}, E in [1,{maxE}] ---")
    if res == unsat:
        print("UNSAT: инвариант SM1+SM2+SM3 доказан для ВСЕХ состояний/шагов (поточечно)")
        return True
    else:
        m = s.model()
        print("SAT: НАЙДЕН контр-пример!")
        for i in range(N):
            print(f"  cell{i}: E={m[E[i]]}, w_old={m[w_old[i]]}, w_new={m[w_new[i]]}, pick={m[pick[i]]}")
        return False

# ============ 2) Символьное: S = Σ min(attempts_i, E_i) <= ΣE_i ============

def check_sym_min(N=5, maxE=8, maxA=16):
    s = Solver()
    attempts = [Int(f"a{i}") for i in range(N)]
    E = [Int(f"E{i}") for i in range(N)]
    for i in range(N):
        s.add(E[i] >= 1, E[i] <= maxE)
        s.add(attempts[i] >= 0, attempts[i] <= maxA)

    S = Sum([If(attempts[i] < E[i], attempts[i], E[i]) for i in range(N)])
    B = Sum(E) - S
    s.add(B < 0)   # ищем нарушение S > ΣE
    res = s.check()
    print(f"--- symbolic S=Σmin(a,E) <= ΣE: N={N} ---")
    if res == unsat:
        print("UNSAT: S <= ΣE_i доказано символьным решателем для ВСЕХ профилей attempts")
        return True
    else:
        m = s.model()
        print("SAT: контр-пример:", [(i, m[attempts[i]], m[E[i]]) for i in range(N)])
        return False

# ============ 3) Tightness: существует профиль с S == ΣE ============

def check_tightness(N=5, maxE=8):
    # Тиghtness: существует профиль attempts (с перебором) с S == ΣE_i ровно.
    s = Solver()
    attempts = [Int(f"a{i}") for i in range(N)]
    E = [Int(f"E{i}") for i in range(N)]
    for i in range(N):
        s.add(E[i] >= 1, E[i] <= maxE)
        s.add(attempts[i] >= 0, attempts[i] <= 2 * maxE + 1)
    S = Sum([If(attempts[i] < E[i], attempts[i], E[i]) for i in range(N)])
    s.add(S == Sum(E))
    res = s.check()
    print(f"--- tightness N={N} ---")
    if res == sat:
        m = s.model()
        print("SAT: профиль attempts достигает S == ΣE_i ровно (tightness достижима)")
        print("     пример:", [(i, m[attempts[i]], m[E[i]]) for i in range(N)])
        return True
    else:
        print("UNSAT: равный профиль не найден (tightness НЕ доказана)")
        return False

if __name__ == "__main__":
    allok = True
    allok &= check_pointwise(3, 3)
    allok &= check_pointwise(5, 4)
    allok &= check_pointwise(4, 6)
    allok &= check_sym_min(3, 8, 16)
    allok &= check_sym_min(5, 8, 32)
    allok &= check_tightness(4, 8)
    print("\n=== ИТОГ ===")
    print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ (супермартингальная грань доказана Z3)" if allok else "ЕСТЬ ПРОБЛЕМЫ")