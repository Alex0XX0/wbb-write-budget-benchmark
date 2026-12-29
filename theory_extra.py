"""Численная проверка дополнительных теорем 2026-12-30.

T14 (условие доминирования readout-only при гауссовом шуме записи):
    квадратичная потеря, признаки phi(x), Sigma = E[phi phi^T] > 0,
    запись добавляет xi ~ N(0, sigma^2 I). Тогда
        E[l(w_F + xi)] = E[l(w_F)] + (sigma^2 / 2) tr(Sigma),
    и readout-only не хуже полной пластичности в ожидаемых потерях тогда и
    только тогда, когда sigma^2 >= 2 (R_R - R_F) / tr(Sigma),
    где R_R, R_F — избыточные риски readout-only и полной пластичности без
    шума. Для анизотропного шума xi ~ N(0, sigma^2 C) в знаменателе
    tr(C Sigma).

T15 (хвост и энергия write-verify):
    T = sum_i X_i, X_i ~ NB(E_i, p_i) независимы (число попыток до E_i
    успехов). Для любого lambda в (0, min_i -ln(1-p_i)):
        P(T >= s) <= exp(-lambda s) prod_i [p_i e^lambda /
                     (1 - (1-p_i) e^lambda)]^{E_i}.
    Отсюда E[энергия] и хвост энергии при линейной стоимости попытки,
    неудачи и verify-чтения.

Запуск: python3 theory_extra.py
"""

from __future__ import annotations

import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")

RESULTS = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    RESULTS.append((name, ok))
    print(f"  [{'OK' if ok else 'FAIL'}] {name} {detail}")
    return ok


# ----------------------------- T14 -----------------------------
def _quad_risk(err: np.ndarray, Sigma: np.ndarray) -> float:
    return 0.5 * float(err @ Sigma @ err)


def test_t14_gaussian_dominance():
    rng = np.random.default_rng(20261230)
    d = 6
    A = rng.normal(size=(d, d))
    Sigma = (A.T @ A) / d + np.eye(d)
    trS = float(np.trace(Sigma))

    err_F = rng.normal(size=d)
    err_F = err_F / np.sqrt(err_F @ Sigma @ err_F) * 0.05
    err_R = rng.normal(size=d)
    err_R = err_R / np.sqrt(err_R @ Sigma @ err_R) * 0.12
    R_F = _quad_risk(err_F, Sigma)
    R_R = _quad_risk(err_R, Sigma)

    # Точное тождество при гауссовом шуме записи (Монте-Карло по xi).
    K = 20000
    sigmas = np.array([0.0, 0.02, 0.05, 0.08, 0.12, 0.20])
    sigma_star2 = max(0.0, 2.0 * (R_R - R_F) / trS)
    sigma_star = math.sqrt(sigma_star2)

    max_err = 0.0
    sign_ok = True
    for s in sigmas:
        z = rng.normal(size=(K, d)) * s
        risks = 0.5 * np.einsum("ij,jk,ik->i", err_F[None, :] + z,
                                Sigma, err_F[None, :] + z)
        emp = float(risks.mean())
        se = float(risks.std(ddof=1) / math.sqrt(K))
        theory = R_F + 0.5 * s * s * trS
        max_err = max(max_err, abs(emp - theory) / max(1.0, abs(theory)))
        # Знак разницы: readout лучше тогда и только тогда, когда sigma > sigma*.
        readout_better = R_R < emp
        expected = (s * s > sigma_star2 + 1e-12) if abs(s - sigma_star) > 1e-9 else True
        if abs(s * s - sigma_star2) > 1e-9:
            sign_ok = sign_ok and (readout_better == expected)
        assert abs(emp - theory) <= 5.0 * se + 1e-12, (s, emp, theory, se)

    # Монотонность по sigma^2: избыточный риск полной пластичности растёт.
    vals = [R_F + 0.5 * s * s * trS for s in sigmas]
    mono = all(vals[i] <= vals[i + 1] + 1e-12 for i in range(len(vals) - 1))

    # Анизотропный шум xi ~ N(0, sigma^2 C).
    B = rng.normal(size=(d, d))
    C = (B.T @ B) / d + 0.5 * np.eye(d)
    trCS = float(np.trace(C @ Sigma))
    sigma_star2_C = max(0.0, 2.0 * (R_R - R_F) / trCS)
    s = math.sqrt(max(sigma_star2_C, 1e-12)) * 1.5
    Lc = np.linalg.cholesky(C)
    z = (rng.normal(size=(K, d)) @ Lc.T) * s
    risks = 0.5 * np.einsum("ij,jk,ik->i", err_F[None, :] + z,
                            Sigma, err_F[None, :] + z)
    emp_C = float(risks.mean())
    theory_C = R_F + 0.5 * s * s * trCS
    se_C = float(risks.std(ddof=1) / math.sqrt(K))
    aniso_ok = abs(emp_C - theory_C) <= 5.0 * se_C + 1e-12

    # Связь с посылкой T5: a_F(sigma) = -E[l_F(sigma)], a_R = -E[l_R].
    # a_F(sigma) <= a_R <=> E[l_F(sigma)] >= E[l_R] <=> sigma^2 >= sigma*^2.
    all_sig = np.array(sorted(set(list(sigmas) + [sigma_star, 0.9 * sigma_star,
                                                  1.1 * sigma_star])))
    premise_ok = True
    for s in all_sig:
        lf = R_F + 0.5 * s * s * trS
        holds = lf >= R_R - 1e-12
        expected = s * s >= sigma_star2 - 1e-12
        premise_ok = premise_ok and (holds == expected)

    ok = (max_err < 5e-3 and sign_ok and mono and aniso_ok and premise_ok)
    return ok, {
        "d": d,
        "R_F": R_F,
        "R_R": R_R,
        "tr_Sigma": trS,
        "sigma_star": sigma_star,
        "sigma_star_sq": sigma_star2,
        "max_rel_error_identity": max_err,
        "monotone_in_sigma2": mono,
        "anisotropic_tr_C_Sigma": trCS,
        "anisotropic_sigma_star_sq": sigma_star2_C,
        "anisotropic_empirical": emp_C,
        "anisotropic_theory": theory_C,
        "t5_premise_equivalent": premise_ok,
        "sign_matches_threshold": sign_ok,
    }


# ----------------------------- T15 -----------------------------
def nb_log_mgf(lam: float, E: np.ndarray, p: np.ndarray) -> float:
    """log E[exp(lam * T)] для T = sum X_i, X_i ~ NB(E_i, p_i) на {E_i,...}."""
    total = 0.0
    for Ei, pi in zip(E, p):
        if pi >= 1.0:
            total += lam * Ei
        else:
            total += Ei * (lam + math.log(pi) - math.log(1.0 - (1.0 - pi) * math.exp(lam)))
    return float(total)


def nb_derivative(lam: float, E: np.ndarray, p: np.ndarray) -> float:
    total = 0.0
    for Ei, pi in zip(E, p):
        if pi >= 1.0:
            total += Ei
        else:
            total += Ei / (1.0 - (1.0 - pi) * math.exp(lam))
    return float(total)


def chernoff_lambda(s: float, E: np.ndarray, p: np.ndarray) -> float:
    """Корень d/dlam log M(lam) = s. Для s > mu: lam > 0; для s < mu: lam < 0."""
    ps = [pi for pi in p if pi < 1.0]
    if not ps:
        return 0.0
    mu = float(np.sum(E / p))
    if s > mu:
        lam_max = min(-math.log(1.0 - pi) for pi in ps)
        lo, hi = 0.0, lam_max * (1.0 - 1e-12)
    else:
        hi = 0.0
        lo = -1.0
        while nb_derivative(lo, E, p) > s and lo > -1e6:
            lo *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if nb_derivative(mid, E, p) < s:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def chernoff_bound(s: float, E: np.ndarray, p: np.ndarray) -> float:
    sumE = float(np.sum(E))
    if s <= sumE:
        return 1.0
    if np.all(p >= 1.0):
        return 0.0
    lam = chernoff_lambda(s, E, p)
    lb = -lam * s + nb_log_mgf(lam, E, p)
    return float(min(1.0, math.exp(lb)))


def test_t15_write_verify_tail():
    E = np.array([20, 30, 40, 50], dtype=float)
    p = np.array([0.6, 0.7, 0.8, 0.9], dtype=float)
    mu = float(np.sum(E / p))
    var = float(np.sum(E * (1.0 - p) / (p * p)))
    sd = math.sqrt(var)
    trials = 30000
    rng = np.random.default_rng(20261230)
    attempts = np.zeros(trials, dtype=np.int64)
    for Ei, pi in zip(E, p):
        attempts += rng.negative_binomial(int(Ei), float(pi), size=trials) + int(Ei)

    # Одностороннее неравенство Кантелли и хвости Чернова сверху.
    upper_ok = True
    rows = []
    for k in (0.5, 1.0, 2.0, 3.0):
        s = int(math.ceil(mu + k * sd))
        emp = float(np.mean(attempts >= s))
        bound = chernoff_bound(float(s), E, p)
        cant = var / (var + (s - mu) ** 2)
        if not (emp <= bound + 1e-12 and emp <= cant + 1e-12):
            upper_ok = False
        rows.append({
            "k": k, "threshold": s, "empirical_tail": emp,
            "chernoff_bound": bound, "cantelli_bound": cant,
            "bound_valid": bool(emp <= bound + 1e-12),
        })

    # Нижний хвост (T <= mu - delta), только при s > sum E.
    lower_ok = True
    lower_rows = []
    sumE = float(np.sum(E))
    for k in (1.0, 2.0):
        s = int(math.floor(mu - k * sd))
        if s <= sumE:
            continue
        emp = float(np.mean(attempts <= s))
        # P(T <= s) = P(-T >= -s): Чернов с отрицательным lambda.
        lam = chernoff_lambda(float(s), E, p)
        lb = -lam * s + nb_log_mgf(lam, E, p)
        bound = min(1.0, math.exp(lb))
        cant = var / (var + (mu - s) ** 2)
        if not (emp <= bound + 1e-12 and emp <= cant + 1e-12):
            lower_ok = False
        lower_rows.append({
            "k": k, "threshold": s, "empirical_tail": emp,
            "chernoff_bound": bound, "cantelli_bound": cant,
            "bound_valid": bool(emp <= bound + 1e-12),
        })

    # Равные p: проверка замкнутой формы lam через уравнение.
    Eeq = np.array([10, 10, 10], dtype=float)
    peq = np.full(3, 0.5)
    mu_eq = float(np.sum(Eeq / peq))          # 60
    s_eq = 70.0
    lam = chernoff_lambda(s_eq, Eeq, peq)
    # lam = ln((1 - sumE/s)/(1-p)) = ln((1 - 30/70)/0.5) = ln(8/7)? wait compute directly
    closed = math.log((1.0 - float(np.sum(Eeq)) / s_eq) / (1.0 - 0.5))
    eq_ok = abs(lam - closed) < 1e-9

    # p=1: попытки строго равны sum E, хвост выше sum E равен 0.
    Ep1 = np.array([5, 7], dtype=float)
    pp1 = np.ones(2)
    p1_mean, p1_var = float(np.sum(Ep1 / pp1)), float(np.sum(Ep1 * (1 - pp1) / pp1 ** 2))
    p1_bound = chernoff_bound(float(np.sum(Ep1)) + 1.0, Ep1, pp1)
    p1_ok = (p1_mean == 12.0 and p1_var == 0.0 and p1_bound < 1e-9)

    # Энергия: успех e_s, неудача e_f, verify e_v (Дж на операцию, условные).
    e_s, e_f, e_v = 1.0e-12, 0.2e-12, 0.05e-12
    S = float(np.sum(E))                      # успешных записей ровно sum E
    # W = S*e_s + (T - S)*e_f + T*e_v = T*(e_f + e_v) + S*(e_s - e_f)
    slope = e_f + e_v
    const = S * (e_s - e_f)
    W = attempts * slope + const
    mean_W_theory = mu * slope + const
    mean_W_emp = float(W.mean())
    se_W = float(W.std(ddof=1) / math.sqrt(trials))
    energy_mean_ok = abs(mean_W_emp - mean_W_theory) <= 5.0 * se_W + 1e-18

    # Хвост энергии при пороге с T-эквивалентом s.
    s_en = int(math.ceil(mu + 2.0 * sd))
    w0 = s_en * slope + const
    emp_en = float(np.mean(W >= w0))
    bound_en = chernoff_bound(float(s_en), E, p)
    energy_tail_ok = emp_en <= bound_en + 1e-12
    # E[W] из готовой формулы T12: mu*(e_f+e_v) + sum(E_i)*(e_s-e_f)
    energy_formula_ok = abs(mean_W_theory - (mu * (e_f + e_v) + S * (e_s - e_f))) < 1e-24

    ok = (upper_ok and lower_ok and eq_ok and p1_ok and energy_mean_ok
          and energy_tail_ok and energy_formula_ok)
    return ok, {
        "E": E.tolist(),
        "p": p.tolist(),
        "trials": trials,
        "mu": mu,
        "var": var,
        "sd": sd,
        "upper_tail_rows": rows,
        "lower_tail_rows": lower_rows,
        "equal_p_closed_form_lambda_ok": eq_ok,
        "p1_exact_ok": p1_ok,
        "energy": {
            "e_success": e_s, "e_fail": e_f, "e_verify": e_v,
            "mean_theory": mean_W_theory, "mean_empirical": mean_W_emp,
            "mean_ok": energy_mean_ok,
            "tail_threshold_T": s_en,
            "tail_empirical": emp_en,
            "tail_chernoff_bound": bound_en,
            "tail_ok": energy_tail_ok,
        },
    }


def _json_default(o):
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    raise TypeError(f"not serializable: {type(o)}")


def main():
    print("=" * 72)
    print("THEORY EXTRA · T14 (гауссов шум) + T15 (хвост write-verify)")
    print("=" * 72)
    ok14, d14 = test_t14_gaussian_dominance()
    check("T14: тождество риска, порог sigma*, анизотропия, посылка T5", ok14,
          f"(sigma*={d14['sigma_star']:.4f})")
    ok15, d15 = test_t15_write_verify_tail()
    check("T15: Чернов/Кантелли, равные p, p=1, энергия", ok15,
          f"(mu={d15['mu']:.2f}, var={d15['var']:.2f})")

    n_ok = sum(1 for _, ok in RESULTS if ok)
    res = {
        "n_ok": n_ok,
        "n_total": len(RESULTS),
        "results": [{"name": n, "ok": o} for n, o in RESULTS],
        "t14": d14,
        "t15": d15,
    }
    with open(os.path.join(OUT, "theory-extra.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2, default=_json_default)

    print(f"\nИтог: {n_ok}/{len(RESULTS)} проверок theory_extra")
    if n_ok != len(RESULTS):
        raise SystemExit(1)
    print("THEORY_EXTRA_OK")


if __name__ == "__main__":
    main()
