# WBB — Write-Budget Benchmark / «Цена удержания тишины»

**Русский** · [English](README.en.md)

Исследовательский проект о бюджете записи в нейроморфных системах. Рабочая
гипотеза: нейроморфные чипы сравнивают неправильно — по энергии на операцию
(TOPS/W), тогда как доминирует другое: **бюджет записи** (сколько раз можно
перезаписать синапс) и **цена удержания тишины** (сколько площади/энергии
уходит на молчащие элементы).

Задача репозитория — превратить тезис в измеримый, проверяемый протокол:
метрики, формулы, эмулятор RRAM-массива, три политики обучения,
независимые проверки, таблицы результатов.

**Центральный результат:** закон сохранения бюджета записи — **write-budget
law**: `total_writes ≤ N×E`. В паре с законом введена безразмерная метрика
**WPI (writes per inference)** — записей на инференс. Черновик препринта —
`PREPRINT.md`; полная карта темы — `RESEARCH-SYNTHESIS.md`.

Open source: лицензия — `LICENSE`, участие — `CONTRIBUTING.md`, цитирование —
`CITATION.cff`, данные — `data/README.md`.

---

## Что здесь будет

| Файл | Содержимое |
|---|---|
| `PROTOCOL.md` | определения метрик `W_max`, `WPI`, `BU`, `EoS`, `ASN`; формулы; единицы |
| `rram.py` | модель RRAM-ячейки: endurance, write-энергия, шум, дрейф, вариабельность |
| `policies.py` | три политики обучения: full (пишем всё), readout-only (0 записей), budgeted (пишем пока есть бюджет) |
| `mnist_wbb.py` | главный эксперимент: MNIST, сдвиг домена, бюджеты |
| `sweep.py` | sweep: число примеров адаптации × шум записи |
| `stats.py` | статистика: 2 задачи × 10 сидов × 3 политики, ДИ, t-тест |
| `crossing.py` | точка пересечения (при каком шуме full = readout) |
| `bestcase.py` | максимально в пользу full (σ=0, endurance=1e6) |
| `lifecycle.py` | срок жизни: бюджет vs время, Монте-Карло |
| `conservation.py` | закон сохранения бюджета записи |
| `full_network.py` | [3-й этап] полное переобучение ВСЕЙ сети vs readout-only |
| `boundary.py` | [3-й этап] граница применимости readout (сдвиг/поворот) |
| `theory_policy.py` | [3-й этап] порог переключения full→readout (формула) |
| `wod_fallback.py` | [3-й этап] write-on-demand + readout-fallback (WBB-2) |
| `metrics_compare.py` | [3-й этап] WPI/EoS дают другой вердикт, чем TOPS/W |
| `cell_advanced.py` | [3-й этап] честная ячейка: partial/stuck/noise |
| `AUDIT.md` | [3-й этап] шесть уязвимостей идеи и как закрыты |
| `fsciil.py` | [4-й этап] FSCIL: инкрементальные классы (5×2), replay-буфер |
| `shd_wbb.py` | [4-й этап] SHD: настоящие событийные данные речи (Zenke Lab) |
| `dvs_emulate.py` | [4-й этап] DVS: событийная эмуляция 11 жестов (32×32) |
| `eos_calc.py` | [4-й этап] EoS/ASN через `hardware/scenarios.py` |
| `hidden_writes.py` | [5-й этап] disturbance/hidden writes в бюджете записи |
| `bcl_map.py` | [5-й этап] BCL: точность при лимите записей |
| `RESEARCH-SYNTHESIS.md` | [5-й этап] 6 глубоких ресёрчей: карта темы и разрывы |
| `PREPRINT.md` | [6-й этап] черновик препринта (EN) + приложения/патентная заметка |
| `sim_neuromorph.py` | [7-й этап] виртуальная песочница нейроморфа (50 дней, все политики) |
| `MATHEMATICAL-FOUNDATIONS.md` | [8-й этап] аксиомы A1–A5 → теоремы 1–8 → следствия → предсказания → границы |
| `formal_tests.py` | [8-й этап] верификатор теорем (10/10) |
| `predictive_tests.py` | [8-й этап] предсказания (4/4) |
| `stress_tests.py` | [8-й этап] стресс-тест границ (5/5) |
| `cross_validation.py` | [8-й этап] согласование с железом (4/4) |
| `independent_audit.py` | [9-й этап] внешний аудит: Z3 (SMT-доказательство) + Hypothesis (генерация) |
| `PATENT-CLAIMS.md` | [10-й этап] черновик формулы изобретения: устройство + способ, 15 пунктов |
| `PREPRINT-PUBLIC.md` | [10-й этап] публичная версия препринта (EN, готова к arXiv) |
| `FTO.md` | [10-й этап] ТЗ на платный патентный поиск (CPC, семьи, Tsinghua) |
| `EXPERIMENT-PROTOCOL.md` | [11-й этап] протокол натурного эксперимента (Tang Nano): критерии опровержения |
| `write-budget-law-blackboard.png` | схема закона «на школьной доске» (для объяснения неспециалисту) |
| `write-budget-law-matrix.html` | анимированная HTML-страница «закон на доске» (для показа у доски) |
| `PHYSICAL-FOUNDATIONS.md` | [12-й этап] размерностный анализ + вывод из Ландауэра/термодинамики + SPICE-статус (вкл. Монте-Карло, массив, энергию) |
| `EXTERNAL-AUDIT-LOG.md` | внешние чек-листы строгости и их закрытие |
| `spice/` | SPICE-верификация (ngspice): физическая модель ячейки + инвариант массива + **Монте-Карло 50/50** + **массив 4×4** |
| `spice/montecarlo_spice.py` | Монте-Карло: write/read/reset при разбросе RON/ROFF/Vt/k/W0 (±30%), чтение не тратит ресурс, инвариант total≤N×E (50/50, mc_results.json) |
| `spice/array_physical.py` | физический crossbar-массив 4×4: full=80/80 (залипание), readout=0, random=70, burst=29; энергия записи vs Ландауэр (4.8e+11×) |
| `spice/dafny_invariant.dfy` | **второй независимый формальный инструмент** (Microsoft Dafny 4.11.0): теорема total≤N×E + SumBound-лемма + сценарии full/readout/залипание — `dafny verify` = **5 verified, 0 errors** |
| `spice/dafny_hetero.dfy` | **обобщение закона** (heterogeneous): лемма HeteroSumBound total≤ΣE_i + tightness (192 attempted → factual=10 ровно) — **8 verified, 0 errors** |
| `spice/dafny_supermartingale.dfy` | **23-й этап**: супермартингальная грань — B_t=ΣE−S неотрицателен и невозрастает при любой политике, E[S]≤ΣE; модель writes=min(attempts,E) — **19 verified, 0 errors** |
| `spice/dafny_entropy.dfy` | **23-й этап**: энтропийная теорема I ≤ ΣE·log₂M (X ≤ M^{ΣE}, PowMonotone, EntropyTheorem, EntropyBits) — **26 verified, 0 errors** |
| `spice/supermartingale_z3.py` + `spice/entropy_z3.py` | **23-й этап**: Z3-проверки супермартингального инварианта и энтропийных неравенств — все UNSAT (поточечно и символьно), tightness SAT; монотонность степени 45/45 |
| `spice/supermartingale_mc.py` | **23-й этап**: Monte-Carlo, 400 траекторий × 600 шагов — max S=ΣE=33, min B=0, нарушений 0, насыщение 100%; время до смерти массива ∝ ΣE |
| `spice/openvaf/` | **открытые компакт-модели ReRAM через OpenVAF→OSDI→ngspice**: VTEAM (Kvatinsky 2015) подключена и работает (гистерезис R_ON≈1 Ом ↔ R_OFF≈40 кОм, цикл SET/RESET); JART VCM v1b диагностирована (Python ground truth подтверждён, ngspice-42/OSDI не решает её 8 виртуальных узлов — честно зафиксировано); **`vteam_budget` — компакт-модель с endurance-инвариантом (write-budget law в Verilog-A): залипание ровно на E, readout бесплатен, массив N=4 total=7.99 (full) / 0 (readout) / 4.96 (random) — все ≤ N×E**. **22-й этап: стресс N=8,E=3 — 400 случайных операций (278 write-попыток на ёмкость 24) → total=24.0 ровно, все ячейки залипли на 3; гетерогенный массив E=[1,2,3,4] (78 попыток на ΣE=10) → total=10.0 ровно — обобщение total ≤ ΣE_i подтверждено** |
| `RESEARCH-IDEAS-2026-11-30.md` | литературный обзор: SPICE-модели (JART/VTEAM/PDK), readout-only, формальная верификация (CertiFlash/PRISM/Dafny), железо (INA228/FRAM), оформление закона — ключевые идеи со ссылками |
| `metrics.py` | функции метрик + юнит-тесты формул |
| `tests.py` | независимые проверки: **9/9** |
| `write_verify.py` | **13-й этап** (Теорема 12): write-verify — ожидаемые попытки `ΣE_i/p_i`, дисперсия `ΣE_i(1−p_i)/p_i²`; 2000 траекторий |
| `reliability.py` | **13-й этап** (Теорема 13): случайный endurance — `E[B]=Σμ_i`, `Var(B)=Σσ_i²`, граница Кантелли, Weibull; 20 000 массивов |
| `RESULTS.md` | итоги: таблицы, доказательства, границы |

## План работ

1. Формализовать метрики (PROTOCOL.md). 
2. Написать модель RRAM-ячейки и эмулятор с учётом бюджета записи. 
3. Реализовать три политики обучения. 
4. Прогнать MNIST: чистая задача, сдвиг домена, бюджеты 10^2–10^6. 
5. Sweep по endurance/дрейфу/размеру readout. 
6. Независимые тесты: формулы, детерминизм, сходимость, закон сохранения.  (9/9)
7. Статистика: 2 задачи × 10 сидов × 3 политики, t-тест. 
8. Lifecycle и crossing point. 
9. Собрать RESULTS.md с доказательствами. 
10. Третий этап: самопроверка гипотезы, закрыты 6 уязвимостей.
11. Четвёртый этап: FSCIL, SHD (событийные данные), DVS, пересчёт EoS/ASN. 
12. Пятый этап: 6 глубоких ресёрчей (карта темы), hidden writes, FeFET, BCL. 

## Запуск

Первый и второй этапы:

```
python3 metrics.py && python3 rram.py && python3 policies.py \
  && python3 mnist_wbb.py && python3 sweep.py && python3 stats.py \
  && python3 crossing.py && python3 bestcase.py \
  && python3 lifecycle.py && python3 conservation.py && python3 tests.py
```

Третий этап (самопроверка и развитие):

```
python3 full_network.py \
  && python3 boundary.py && python3 theory_policy.py \
  && python3 wod_fallback.py && python3 metrics_compare.py \
  && python3 cell_advanced.py
```

Четвёртый этап (новые задачи и пересчёт EoS):

```
python3 fsciil.py && python3 shd_wbb.py && python3 dvs_emulate.py \
  && python3 eos_calc.py
```

Пятый этап (по итогам 6 глубоких ресёрчей — карта в RESEARCH-SYNTHESIS.md):

```
python3 hidden_writes.py && python3 lifecycle.py && python3 bcl_map.py
```

Седьмой этап (виртуальная песочница нейроморфа, 50 дней жизни устройства):

```
python3 sim_neuromorph.py
```

Восьмой этап (формальная доказательная база — аксиомы → теоремы → верификация):

```
python3 formal_tests.py && python3 predictive_tests.py \
  && python3 stress_tests.py && python3 cross_validation.py
```

Девятый этап (внешний независимый аудит — Z3 + Hypothesis):

```
python3 -m venv .venv-audit
.venv-audit/bin/pip install -r requirements.txt
.venv-audit/bin/python independent_audit.py
```

Требует: Python 3.12, `numpy`, `z3-solver`, `hypothesis` (см. `requirements.txt`).

`shd_wbb.py` требует `h5py` (опционально: `pip install h5py`) и данные SHD
(`data/shd_train.npz`, `data/shd_test.npz` — скачиваются с zenkelab.org,
md5 проверены).

Все результаты пишутся в `out/*.json`; сводка — `RESULTS.md` (§4a, 6a, 6b).
`AUDIT.md` — маркдаун с перечнем закрытых уязвимостей, не исполняется.

## Данные

Скрипты читают датасеты из `data/` (см. `data/README.md`): `mnist.npz`,
`fashion_mnist.npz`, `shd_train.npz`, `shd_test.npz`. Исходные датасеты не
входят в репозиторий.

## Ограничения и статус

- Все числа — расчётные/эмуляционные, кремния нет, TRL 2–3.
- Связанные эксперименты с железом в этот репозиторий не включены.
- Часть документов (`PATENT-CLAIMS.md`, `FTO.md`, `PUBLICATION-PLAN.md`) —
  исследовательские черновики, не юридическая консультация и не патентная
  заявка.

---

## Обновление 29.12.2026 — глобальный ресёрч и аудит

Проведён глобальный prior-art обзор (шесть направлений: наука, патенты,
теория, fallback, disturbance, 2025–2026) и независимый аудит кода и
доказательств.
Итог — `PRIOR-ART-REVIEW-2026-12-29.md`; матрица обновлена в
`PRIOR-ART-MATRIX.md`.

**Новизна:** прямого конкурента нет — комбинация «успешные записи ≤ ΣE_i +
супермартингал/энтропия + fallback по триггеру + формальная верификация» в
найденном не встречается. Ближайшие: Mikhaylov 2026, Go & Kim 2026, AURA
2026, ERGo 2026, ALLOT, «Memory as a Wasting Asset», SGS/ESSENCE, DoRA.

**Исправлено по аудиту:**
- `hidden_writes.py` — соседняя disturbance-модель (кольцо), per-cell
  `min(w_i+h_i, E_i)`, аксиома A6; формула в тексте больше не противоречит
  закону.
- `formal_tests.py` — T3 (first/all), T5–T8 из `out/*.json`, boundary-тест
  с настоящим контрпримером без A1.
- `independent_audit.py` — Z3 без тавтологии: индуктивный шаг из per-cell
  границ, per-cell cap, монотонность.
- `crossing.py` — убран дубль σ=0, интерполяция σ*≈0.005.
- `bcl_map.py` — числа из `out/wod_fallback.json`, кривые зависят от L.
- `cross_validation.py` — TSMC k=1000 → 9.5 лет (согласуется), Resch —
  честное расхождение (5 мин → E≈286 при HfO2 ~1e6).
- `MATHEMATICAL-FOUNDATIONS.md` — T3/T4/T10/T5.
- `RESULTS.md`, `PREPRINT-PUBLIC.md` — таблицы hidden writes синхронизированы.

Цифровой бюджет: `digital_budget.py` (Теорема 11) — у NVM-массива и
цифрового readout раздельные `ΣE_i` и `ΣE_j^dig`; записи в readout не
расходуют бюджет NVM, инвариант выполняется покомпонентно. Формула A6
(`min(w_i + h_i, E_i)`) внесена в `CLAIM-CHART.md`, `PATENT-CLAIMS.md` и
`MATHEMATICAL-FOUNDATIONS.md`.

Открытые вопросы: сравнить энергию ADC; отграничиться от «token write budget»;
не перепродавать fallback как эффект на MNIST. Write-verify определён в T12
(`write_verify.py`); стохастический endurance — T13 (`reliability.py`).

## Лицензия и цитирование

Код и текст — MIT (`LICENSE`). Если используете результаты — см. `CITATION.cff`.