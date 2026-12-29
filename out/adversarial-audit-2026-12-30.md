# Независимый red-team аудит WBB · 2026-12-30

Репозиторий: `WBB-WRITE-BUDGET-BENCHMARK`, состояние на 30.12.2026 (HEAD `586eab8`).
Аудитор: внешняя проверка «заявления против фактов», только чтение + прогон `verify.sh` и `sha256sum -c`. Ни один существующий файл не изменён.

## 0. Что запускалось и что получилось

### `./verify.sh` → `ALL_OK` (exit 0)

| Шаг | Результат |
|---|---|
| Dafny (4 файла) | 5 + 8 + 19 + 26 = **58 verified, 0 errors** |
| Z3 + Hypothesis | **2/2** |
| formal_tests.py | **10/10** |
| exhaustive_counterexample.py | 0 контрпримеров (48 195 864 состояний по `out/exhaustive_results.json`) |
| hidden_writes.py | запущен, **утверждений нет** (только echo, `verify.sh:52-54`) |
| cross_validation.py | **4/4** |
| tests.py | **9/9** |
| TLA+ | No error, 27 distinct states |
| write_verify.py + reliability.py | `WRITE_VERIFY_OK`, `RELIABILITY_OK` |

**Важно:** `ALL_OK` достигнут без данных — `data/` содержит только `README.md`. Ни один скрипт с `np.load("data/mnist.npz")` (`stats.py`, `crossing.py`, `mnist_wbb.py`, `bestcase.py`, `sweep.py`, `full_network.py`, `boundary.py`, `wod_fallback.py`, `cell_advanced.py`, `fsciil.py`, `shd_wbb.py`, `sim_neuromorph.py`) в `verify.sh` не вызывается. Формальные тесты T5–T7 читают готовые `out/*.json` (`formal_tests.py:153-183`), поэтому «зелёные» без данных и без пересчёта.

### `sha256sum -c MANIFEST.sha256` → **FAIL**

```
ПРЕДУПРЕЖДЕНИЕ: НЕ совпали 7 вычисленных контрольных сумм
.git/COMMIT_EDITMSG, .git/index, .git/logs/HEAD, .git/logs/refs/heads/main,
.git/logs/refs/remotes/origin/main, .git/refs/heads/main,
.git/refs/remotes/origin/main: ПОВРЕЖДЁН
```

В `MANIFEST.sha256` 321 строка, из них **178 — файлы `.git/`**. Любой git-операции достаточно, чтобы проверка целостности ломалась; сам `verify.sh` манифест не проверяет вообще. `MANIFEST.sha256` себя также не включает.

### Воспроизводимость заявлений без отсутствующих данных

| Заявление | Артефакт | Воспроизводится без `data/`? |
|---|---|---|
| Все эмпирические таблицы (MNIST/Fashion, crossing, bestcase, boundary, WOD-RF, cell_advanced, FSCIL, SHD, DVS, песочница, BCL) | `out/*.json` | **Нет** — `data/mnist.npz`, `fashion_mnist.npz`, `shd_*.npz` отсутствуют (`data/README.md:1-44`) |
| T5/T6/T7 «на данных» | `out/stats.json`, `out/sim_neuromorph.json` | Только как чтение ранее сохранённого JSON, не пересчёт |
| T1–T4, TLA+, Dafny, write_verify, reliability | код | Да (синтетика) |
| `crossing.py` (σ*) | — | Нет; и `out/crossing.json` не соответствует текущему коду (см. находку 2) |

---

## 1. Top-10 находок

### 1. [BLOCKER] WPI считается по-разному: заголовочное `WPI=0.05` занижает цену full в ~5130 раз

**Evidence:**
- `PROTOCOL.md:41-44`: `WPI = (число записей в массив за всё время) / (число инференсов)`.
- `stats.py:172`: `"wpi": round(wpc / len(Rte_s_all), 6)`, где `wpc` — записи **на ячейку** (`stats.py:108-118`), а не в массив.
- `out/stats.json`: `wpi = 0.05` (100 записей/ячейку ÷ 2000 инференсов).
- Для того же full-протокола: `out/full_network.json` WPI **501.76** (total writes / n_inf), `out/cell_advanced.json` WPI **271** (541731/2000), `out/wod_fallback.json` WPI **514** (1028000/2000), `out/sim_neuromorph.json` WPI **0.6946** (eff. writes/n_inf).
- `README.md:15-16`, `RESULTS.md:16, 39-42`, `PREPRINT-PUBLIC.md:188-199` несут именно `WPI=0.05`.

**Почему blocker:** заголовочная метрика не соответствует собственному протоколу. По протоколу full в MNIST-статье = 100 × 5130 / 2000 = **256.5** WPI, а не 0.05. Вся риторика «полпроцента за 0.05 записей на инференс» и все сравнения WPI между таблицами (0.05 vs 271 vs 501 vs 514) несопоставимы.

**Fix:** пересчитать WPI в `stats.py` как `wpc * (512*10 + 10) / n_inf` (≈256.5), перегенерировать `stats.json`, обновить Table 1, §1, abstract и все места, где WPI=0.05; явно указать формулу в подписи таблиц.

---

### 2. [BLOCKER] T5 / P3 / σ*: артефакт `out/crossing.json` устарел относительно `crossing.py`, а тексты противоречат друг другу

**Evidence:**
- `crossing.py:31`: `SIGMAS = (0.0, 0.001, 0.01, 0.05, …)` — в `out/crossing.json` строк `0.001` и `0.01` **нет** (только `0.0, 0.05, 0.1, …`).
- `out/crossing.json`: `crossing_sigma = 0.0`. Текущая функция `crossing_sigma()` (`crossing.py:125-137`) на этих же числах даёт интерполяцию **0.0056** (`(0.6400−0.6395)/(0.6400−0.6355)·0.05`), а не 0.0. То есть JSON сгенерирован старой версией скрипта.
- `RESULTS.md:71-73`: «σ* = 0.0: при любом σ>0 readout строго лучше… порога нет вообще» — противоречит `README.md:201` («интерполяция σ*≈0.005»), `MATHEMATICAL-FOUNDATIONS.md:139-142, 246-249` («σ*=0 … интерполяция даёт ≈0.005»), и самой сетке: между 0 и 0.05 нет ни одной точки, поэтому «при любом σ>0» не измерено.
- `formal_tests.py:153-160` (T5) проверяет только `full_noise05 < readout` из `out/stats.json`, при этом называется «σ>0 → full ≤ readout».
- `crossing.py:34-40` требует `data/mnist.npz` — перезапуск невозможен.

**Fix:** перегенерировать `crossing.py` на данных (включая σ=0.001, 0.01), зафиксировать `σ*≈0.0056` в JSON, привести `RESULTS.md` к «σ*≈0.006 (интерполяция); при σ≥0.05 разрыв растёт», переименовать T5 в «σ=0.5: full < readout» либо добавить точки в (0, σ*).

---

### 3. [BLOCKER] Эмпирическая база не воспроизводится: данных нет, а «проверки с нуля» читают готовые `out/*.json`

**Evidence:**
- `data/` содержит только `README.md`; `data/README.md:1-44` прямо говорит, что датасеты не поставляются и контрольных сумм не содержит, хотя `PREPRINT-PUBLIC.md:379-384` заявляет «checksummed / md5-verified».
- `formal_tests.py:153-183` (T5, T6, T7) читают `out/stats.json` и `out/sim_neuromorph.json`; `formal_tests.py:198-208` (predictions) не пересчитывает MNIST.
- `PREPRINT-PUBLIC.md:165-168`: «an independent verifier checks the theorems from scratch»; `MATHEMATICAL-FOUNDATIONS.md:293-295`: «строит симуляции „с нуля“» — для T5–T7 неверно.
- `README.md:143-145`, `RESULTS.md:432-459` — инструкция «Как воспроизвести» неполна: в `RESULTS.md:434-459` нет `formal_tests`, `predictive_tests`, `stress_tests`, `cross_validation`, `write_verify`, `reliability`, `sim_neuromorph`, а `RESULTS.md:4` ссылается на раздел README «Как воспроизвести», которого нет (в README раздел «Запуск»).

**Fix:** выложить скрипт загрузки/конвертации данных с sha256/md5, зафиксировать в `data/README.md`; в `formal_tests.py` при отсутствии данных явно падать/помечать SKIP, а не читать кэш; в текстах заменить «from scratch» на «from cached out/*.json»; синхронизировать раздел воспроизведения.

---

### 4. [HIGH] Устаревшие таблицы BCL: `RESULTS.md` и `PREPRINT-PUBLIC.md` противоречат `out/bcl_map.json`

**Evidence:**
- `RESULTS.md:385-390` и `PREPRINT-PUBLIC.md:243-248`: budget 0/1000/5140/100000 → readout 0.6431, full σ=0 0.6486, full σ=0.5 0.4971, wod_rf 0.6131 / 0.6131 / 0.5195 / 0.5195.
- `out/bcl_map.json` (перегенерирован из `out/wod_fallback.json`, см. `bcl_map.py:1-60`): readout **0.1885**, wod_rf **0.1885 / 0.2334 / 0.4195 / 0.4195**, full **0.1885 / 0.1889 / 0.1903 / 0.2242**, лучший при L≤100000 — **wod_rf**, full — только при 1028000. `note`: «числа не смешиваются со stats.json».
- `README.md:202` уже объявляет исправление («bcl_map.py — числа из out/wod_fallback.json»), но таблицы в RESULTS/PREPRINT не обновлены.

**Fix:** заменить обе таблицы значениями `out/bcl_map.json` (или перегенерировать сводку скриптом), убрать старые числа протокола stats из BCL-раздела, пояснить, что при L<writes это линейная интерполяция (`bcl_map.py:29-35`), а не измерение.

---

### 5. [HIGH] p-value в парных t-тестах завышены: нормальное приближение при df=9 и округление до 6 знаков

**Evidence:**
- `stats.py:187-200`: p считается через `erf` (нормальное приближение) и `round(p, 6)` (`stats.py:223-224`) → в `out/stats.json` `p: 0.0` (MNIST) и `p: 1.7e-05` (Fashion).
- `RESULTS.md:34`: «MNIST t=−7.82 (p < 1e-10), Fashion t=−4.30 (p=1.7e-5)».
- Точный двусторонний t-тест с df=9: для t=−7.822 **p=2.65e-5**; для t=−4.298 **p=2.0e-3**. Заявление `p < 1e-10` ложно на ~6 порядков, `1.7e-5` занижено в ~120 раз. (Вывод «разница значима» держится, но цифра неверна.)

**Fix:** использовать `scipy.stats.ttest_rel` или точную CDF Стьюдента, писать p без округления до нуля (`< 1e-4` и т.п.), обновить `out/stats.json`, `RESULTS.md:33-37`, `PREPRINT-PUBLIC.md:197-199`.

---

### 6. [HIGH] Абстракт «full plasticity buys at most ≈0.5 pp» опровергается собственным `out/cell_advanced.json` (+3.7 п.п., `mantra_holds: false`)

**Evidence:**
- `PREPRINT-PUBLIC.md:26-29`: «full plasticity buys at most ≈0.5 percentage points over a readout-only head»; `PREPRINT-PUBLIC.md:85-87`: «either equal, marginally better (+≤0.5 pp) … or catastrophically worse».
- `out/cell_advanced.json`: `acc_readout_only 0.7955`, `acc_full_fair_cell 0.8325` (+3.7 п.п.), `"mantra_holds": false`.
- `RESULTS.md:198-205` и `PREPRINT-PUBLIC.md:225-227` сами приводят +3.7 п.п. с оговоркой «на сильном сдвиге».
- `README.en.md:55-56`/`README.md:55-56` подают `formal_tests 10/10`, а `out/formal_tests.json` не содержит теста, который ловил бы `mantra_holds=false`.

**Fix:** переформулировать abstract: «≤0.5 п.п. при сравнении той же головы; до +3.7 п.п., если переобучать резервуар, но по цене WPI≈271 и с уязвимостью к шуму»; убрать «in every experiment»; упомянуть `mantra_holds:false` в основных выводах.

---

### 7. [HIGH] «Независимый аудит» Z3+Hypothesis и формальные T8/P — тавтологичны или тривиальны

**Evidence:**
- Z3 (`independent_audit.py:54-61`): в предусловия явно вброшены `w <= E - 1` и `rest <= (N - 1) * E`; из них `S + 1 > N*E` UNSAT чистой арифметикой. Это не проверка перехода/модели, а подстановка A1 в арифметику (что, впрочем, и есть смысл A1).
- Hypothesis H1–H3 (`independent_audit.py:91-127`) вызывают `hidden_writes.simulate`, где `eff = np.minimum(counts + hidden, E)` (`hidden_writes.py:77`). Проверка `effective <= budget` верна **по построению** — та же функция уже усечена по `E`.
- T8 (`formal_tests.py:186-195`) — сравнение двух захардкоженных пар чисел; `test_predictions` (`formal_tests.py:198-208`) проверяет `r["effective"] <= r["budget"]` того же усечённого симулятора.
- Заявления: `RESULTS.md:396-410` «Это закрывает возражение „проверки можно подделать“»; `PREPRINT-PUBLIC.md:169-173` «Hypothesis confirms the law on hundreds of configurations the authors did not hand-select».

**Fix:** честно назвать это проверкой кодирования модели и арифметики, а не независимым доказательством закона; для содержательности добавить модель без усечения (нарушение A1 даёт нарушение инварианта — это уже есть в `test_boundary_falsification`, его и сделать главным); в Z3 кодировать переход как функцию состояния до/после, а не готовые границы; в текстах снять «нельзя подделать».

---

### 8. [HIGH] `verify.sh` не проверяет целостность, не ассертит hidden writes и не покрывает ключевые эмпирические скрипты

**Evidence:**
- `verify.sh:52-54`: `hidden_writes.py` только запускается, строка `echo "$(tail -1 …)"`; ни `grep`, ни проверки инварианта.
- `verify.sh:1-89`: нет `sha256sum -c MANIFEST.sha256`; нет запуска `stats.py`, `crossing.py`, `mnist_wbb.py`, `full_network.py`, `boundary.py`, `wod_fallback.py`, `cell_advanced.py`, `fsciil.py`, `shd_wbb.py`, `dvs_emulate.py`, `sim_neuromorph.py`, `bcl_map.py`, `lifecycle.py`, `bestcase.py`.
- `MANIFEST.sha256`: 178 из 321 записей — `.git/*`; `sha256sum -c` падает (7 «ПОВРЕЖДЁН»).
- `IRONCLAD.md:14, 27` обещает «ALL_OK», но «Ожидаемый итог» не подразумевает проверку манифеста; `hidden_writes` в таблице описан как «hidden writes двигают BU к 1» — фактически `out/hidden_writes.json` даёт максимум `bu_with_disturbance=0.9845`, а не 1.

**Fix:** исключить `.git` из манифеста и пересобрать его; добавить в `verify.sh` шаг `sha256sum -c`; для `hidden_writes.py` добавить assert `effective <= N*E` и `bu_with_disturbance >= bu_no_disturbance`; выделить `verify.sh --full` с эмпирикой (требует данные) и в `IRONCLAD.md` разделить «проверено без данных» / «требует data/».

---

### 9. [MEDIUM] Внутренние противоречия нумерации аксиом/теорем/предсказаний

**Evidence:**
- `MATHEMATICAL-FOUNDATIONS.md:55`: «A1 и A6 — содержательные физические аксиомы» vs `:282`: «5 аксиом (A1 — единственная физическая)».
- `MATHEMATICAL-FOUNDATIONS.md:191` — «Правило 8 (эвристика)», но `:325` всё ещё «Теоремы 5, 6, 8» в статусе доказанного; `README.md:476` и `RESULTS.md:476` говорят, что T8 переформулирована.
- P-нумерация: `MATHEMATICAL-FOUNDATIONS.md:238-253` (P1 закон, P2 scaling, P3 порог σ*, P4 WOD-RF) vs `out/predictive_tests.json` (П1 L∝E, П2 σ*, П3 WOD-RF, П4 закон на 100 политиках); `formal_tests.py:205-207` комментарии «P3: σ* = 0 (уже в T5)».
- `PREPRINT-PUBLIC.md:155`: «axioms A1–A5» — A6 не упомянута, хотя hidden-write раздел и `README.md:193-212` ссылаются на A6; `MATHEMATICAL-FOUNDATIONS.md:138-142` ссылается на «Теорему 5» как на доказанную, при том что она эмпирико-теоретическая.
- `PREPRINT-PUBLIC.md:96-102`: WPI определён дважды подряд.

**Fix:** единая нумерация в одном месте (A1–A6, T1–T7, Rule 8, P1–P4), синхронизировать `formal_tests.py`, `predictive_tests.py`, `MATHEMATICAL-FOUNDATIONS.md`, `RESULTS.md`, `PREPRINT-PUBLIC.md`; в §2.1 PREPRINT убрать дубль WPI и добавить A6.

---

### 10. [MEDIUM] «Цена тишины 91% / 99.98%» — выборочная точка и подмена определения ASN

**Evidence:**
- `out/eos_calc.json`: дефолт проекта — `asn 0.0097`, `eos 0.9972`; 0.91/0.9997–0.9999 только у «лучшей/сбалансированной/плотной» точек. `prev_S1`: eos 0.99985, asn 0.91.
- `PREPRINT-PUBLIC.md:33-35, 312-321`: «91% of die area and 99.98% of energy on our silicon model» без оговорки о дефолтной точке (там 0.97% площади и 99.72% энергии).
- Определения расходятся: `PREPRINT-PUBLIC.md:106` — `ASN = area_SRAM_state / area_total` (доля SRAM-состояния), `PROTOCOL.md:64-69` — «доля молчащих элементов / площадь», `PREPRINT-PUBLIC.md:33-34` — «share of die area … held by inactive neurons». Это три разных величины под одним именем.
- `RESULTS.md:315-330` и `PREPRINT-PUBLIC.md:318-321` называют утверждение о площади молчащих нейронов «novel/nowhere», хотя `PROTOCOL.md:66` сам определяет ASN как площадь молчащих элементов — надо либо унифицировать, либо разделить `ASN_state` и `ASN_silent`.

**Fix:** определить ASN однозначно (например, `ASN = area_SRAM_state / area_total`), привести PROTOCOL/PREPRINT/MATHEMATICAL-FOUNDATIONS к одному определению, в абстракте указать диапазон (0.01 на дефолте … 0.91 на сбалансированной точке) и что 91% — расчёт выбранной точки модели.

---

## 2. Дополнительные замечания (ниже severity)

- `RESULTS.md:3` — «Обновлено: 29.11.2026», хотя содержит T12/T13 и ссылки на правки 29.12; `RESULTS.md:4` ссылается на несуществующий раздел README «Как воспроизвести».
- `OUT`-числа `Results §4a.7` «63% выигрыша за 0.5% записей» арифметически верны (`(0.4195−0.1885)/(0.555−0.1885)=63.0%`, `5140/1028000=0.50%`); ок.
- `RESULTS.md:233`: «76% — доля точности full» — 0.4195/0.555=75.6%, допустимо.
- `cross_validation` в `README.md:203` пишет «TSMC k=1000 → 9.5 лет», а `out/cross_validation.json` — «согласуется с CHIMERA (10 лет)»; проверить формулировку.
- `PREPRINT-PUBLIC.md` §3.9: `full (σ=0.2) 0.6389` > `full_ideal (σ=0) 0.6386` — шумная модель «лучше» идеальной (шум сида/масштаб 0.0003); стоит оговорить, что разница в пределах шума.
- `formal_tests.py:44-50` использует несидированный `np.random.randint` (T1/T2) — заявление `PREPRINT-PUBLIC.md:376` «All experiments are deterministic (numpy default_rng with fixed seeds)» неверно для `formal_tests.py`.
- `README.md:11-18` и `PREPRINT-PUBLIC.md:17-19, 361` называют `total_writes ≤ N×E` «законом сохранения» («conservation law, like energy conservation»). Это верхняя граница, следующая из определения `E` (A1, `MATHEMATICAL-FOUNDATIONS.md:27-29, 72-75`); сам документ это признаёт в §10 (`:335-339`). Термин «conservation law» в абстракте лучше заменить на «endurance budget bound» или явно оговорить метафору.
- Оценки «ньютоновского уровня»/«как закон Ньютона» (`MATHEMATICAL-FOUNDATIONS.md:4-6, 12-14, 278-287`) — риторика без измеримого содержания; для рецензии лучше убрать.
- `MATHEMATICAL-FOUNDATIONS.md:464-465` ссылается на «A3» для утверждения «verify-чтение не расходует endurance» — A3 (`:42-43`) про отсутствие отрицательных записей, а не про чтения; это отдельное допущение модели, а не следствие A3.
- `out/cell_advanced.json` содержит `"mantra_holds": false` — флаг, который нигде в документах не объяснён и не используется в проверках.
- В рабочем дереве есть неотслеживаемый `external_validity.py`, отсутствующий в `MANIFEST.sha256` и в README.
- `README.md:166-168` и `PREPRINT-PUBLIC.md:379-384` говорят про «md5 проверены»/«checksummed», но в `data/README.md` нет ни одной контрольной суммы.

## 3. Итог

Проект хорошо самопроверяем на уровне **синтетических инвариантов** (Dafny/Z3/TLA+ проходят, `T1–T4` и `write_verify`/`reliability` честные численные проверки), но **заголовочные эмпирические и метрические заявления сейчас не выдерживают независимой сверки**: WPI определён по-разному в разных скриптах (0.05 против 256.5 по протоколу), `out/crossing.json` не соответствует текущему `crossing.py` и противоречит сразу трём документам (σ* = 0 vs 0.005), BCL-таблицы в RESULTS/PREPRINT — от старого протокола, p-value завышены, абстракт «≤0.5 п.п.» опровергается собственным `cell_advanced.json` (+3.7 п.п.), а «независимый аудит» Hypothesis/Z3 проверяет функцию, уже усечённую по `E`, то есть тавтологичен. `verify.sh` даёт `ALL_OK` без датасетов, а `MANIFEST.sha256` не проходит `sha256sum -c` из-за 178 записей `.git/*`. Пока эти девять пунктов не исправлены, заявления README/PREPRINT о «доказуемом, воспроизводимом» законе и метриках завышены.
