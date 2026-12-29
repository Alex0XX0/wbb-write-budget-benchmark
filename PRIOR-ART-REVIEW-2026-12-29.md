# WBB · Глобальный ресёрч prior art — 29.12.2026

Метод: обзор по шести направлениям — научные публикации (arXiv/IEEE/ACM), патенты (Google Patents/Espacenet/USPTO/ФИПС), теория (мартингалы/энтропия/budgeted learning), fallback/readout-only, disturbance/hidden writes, свежие работы 2025–2026; плюс отдельный аудит кода и доказательств. Ниже — только то, что удалось подтвердить по источникам; отрицательные результаты («не нашли») не являются доказательством отсутствия.

## Главный вывод

**Прямого конкурента нет.** Ни одна найденная работа не соединяет одновременно:
1. учёт **успешных** переключений (а не попыток) с гетерогенным бюджетом `ΣE_i`;
2. супермартингал остаточного бюджета и энтропийную границу `I ≤ ΣE_i·log₂M`;
3. fallback на цифровой readout **по триггеру исчерпания бюджета**;
4. формальную верификацию инварианта (Dafny/Z3/TLA+).

Ближайшие соседи — по одному признаку каждый.

## Новые и ближайшие работы 2020–2026

| Работа | Год | Что сделано | Чего нет у них |
|---|---|---|---|
| **eSpine** (Titirsha et al., TPDS; arXiv 2103.05707) | 2021 | endurance-aware маппинг SNN, гетерогенные ячейки | нет успешных-vs-попыток, `ΣE_i`, fallback, формальной границы |
| **ELight** (Zhu et al.; arXiv 2112.08512, TCAD) | 2021/22 | write-aware training, минимум суммарных записей (фотоника) | нет per-cell `ΣE_i`, fallback, инварианта |
| **SGS/ESSENCE** (ACM 10.1145/3656171) | 2023 | pruning + gradient sparsification для ReRAM-PIM | нет `ΣE_i`, успешных-vs-попыток, fallback |
| **DoRA** (arXiv 2504.03763) | 2025 | эффективная калибровка RRAM, endurance как bottleneck | нет бюджета/триггера |
| **OpenMENA** (arXiv 2511.03747) | 2025 | открытая плата memristor-in-memory, chip-in-the-loop | платформа, не бюджет |
| **Mikhaylov et al.** (Electronics 15(18):4267) | 2026 | замороженный 32×8 1T1R кроссбар + обучаемая голова (ResNet-18), MNIST 98%, CIFAR ≥77.5% | заморозка by design, нет триггера по бюджету, нет инварианта |
| **Go & Kim** (Electronics 15(6):1217) | 2026 | гибрид CMOS–SDC, «preserves the endurance budget», цифровой классик, MNIST 97.8% | цифровая часть сразу, нет stop-trigger/инварианта |
| **ALLOT** (arXiv 2609.32344) | 2026 | жёсткий бюджет параметрических записей LLM (20% writes, 0.760), retrieval-fallback | нет износа ячеек, `ΣE_i`, мартингала, верификации |
| **Memory as a Wasting Asset** (arXiv 2606.18144) | 2026 | износ flash как невозобновляемый запас, теневая цена η | нет мемристивного обучения, `ΣE_i`, мартингала |
| **AURA** (arXiv 2606.02775) | 2026 | action-gated memory: пишем только при влиянии на действие, 7× меньше записей | нет бюджета `ΣE_i`, инварианта |
| **ERGo** (arXiv 2611.17478) | 2026 | прямой проход на NVM, обратный — на SRAM, обход endurance | архитектурное решение, нет бюджета/теории |
| **The write-cost bottleneck** (Cognitive Neurodynamics 20:139) | 2026 | рамка «стоимость пластичности — узкое место» | биологическая/энергетическая, без NVM-бюджета |
| **EaPU** (Nature Communications, 2026) | 2026 | error-aware probabilistic update, снижение энергии на 6 порядков | шум/ошибки записи, не счётчик успешных переключений |
| **arXiv 2510.02516** | 2025 | multi-tile residual learning, заморозка тайлов при малом числе состояний | ограничение по состояниям, нет цифровой головы/бюджета |
| **«How Long Can They Learn?»** (HAL, hal-05452166) | 2025 | значимых обновлений синапсов <10, у горячих ~200–500 за сессию | контраргумент к мотивации: бюджет на MNIST обычно не исчерпывается |
| **«Write or Not»** (Meng, Sun, Qian, SJTU) | — | вероятность остановки write-and-verify на устройстве | уровень устройства, без перехода на другой обучаемый блок |
| **TIME** (Cai et al., TCAD 2020) | 2020 | разрежение градиентов + wear leveling | в этой сессии первоисточник не подтверждён; считать непроверенным |

## Патенты

Известные документы подтверждены: Tsinghua US20220374688A1 (лимит попыток), Tetramem US10852350B2 (дефекты), USAF US9715655B2 (status tracker), IBM US10783432B2 (update management; формулы дословно не проверялись), RU2737794C1 и RU2814564C1 (ННГУ, переключение импульсами).

Новые найденные:
- **US20240248840A1** — «Write budget control of time-shift buffer»: лимит записей пула, но storage/streaming, не нейроморфная система и не `ΣE_i`.
- **US11145369B2** — коррекция параметров записи по счётчику (endurance), не нейроморфный, без fallback.
- **US8014190B2** — read-verify, завершение по PASS; учёт попыток vs успехов, но без бюджета/fallback.
- **US8244642B2** — метеринг storage + endurance, не нейроморфный.
- **EP2884369B1** — bank counter + блокировка запросов при пороге (кэш/память), не обучение.
- **US10656994B2** — verify-after-write, детект endurance failure, re-map; hardware-уровень, не обучение/бюджет.

Свободные признаки: `total_eff = total + hidden`, инвариант `total_eff ≤ ΣE_i`, fallback на цифровой readout по исчерпанию, способ с инвариантом. «Успешные vs попытки» имеет частичное пересечение с read-verify — усиливать связкой с `hidden` и per-cell `E_i`.

## Теория

- Прямого результата «`B_t = ΣE_i − S_t` — супермартингал» и границы `I ≤ ΣE_i·log₂M` не найдено.
- Ближайшие формальные линии: **budgeted learning** (Madani–Lizotte, bandits), **switching-constrained OCO** (NeurIPS 2020, arXiv 1910.10873), **budget-constrained bandits** (arXiv 2003.00365), **WOM/ELM-коды** (Endurance-Limited Memories, write-unidirectional memory, Willems–Vinck).
- Термин «write budget» в 2026 часто означает бюджет токенов/контекста (δ-mem, MemoryGym), а не износ — надо явно оговаривать в обзоре.
- Наши пункты (супермартингал, энтропийная граница, WPI) в найденном корпусе не встречаются; считать новыми, но проверить полные тексты перед публикацией.

## Fallback / disturbance

- Fallback: Mikhaylov 2026 и Go & Kim 2026 — замороженный массив + обучаемая голова, но без триггера «бюджет исчерпан»; arXiv 2510.02516 — заморозка тайлов по числу состояний. Наш WOD-RF с триггером по `ΣE_i` — не найден.
- Disturbance: Li et al. IRPS 2014 (half-selected, 5×10⁶ импульсов → ~164 false bits), Cassuto–Kvatinsky ISIT 2016 (sneak-path constraints), thermal crosstalk (7×10¹¹ / 2×10¹³ циклов), disturbance-aware 6T1C (2025). Все моделируют disturbance, но не включают его в единый бюджет с успешными записями и fallback.

## Пробелы, которые ресёрч вскрыл у нас

1. **Цифровой readout тоже пишет** (SRAM/DRAM). Нужно ввести отдельный бюджет `ΣE_i^dig` или явно ограничить закон RRAM-массивом.
2. **Что считать «успешной записью»**: нужен write-verify и порог ΔG; иначе счётчик неоперационален.
3. **Энергия readout-цепочки (ADC)** в WOD-RF не сравнена с full; сравнивать не только accuracy, но и энергию/латентность.
4. **SHD/DVS**: у конкурентов только MNIST/CIFAR; наш задел на событийные данные — преимущество, но нет внешнего сравнения.
5. **Терминология**: «write budget» перегружен (токены/контекст); в статье явно отграничиться.
6. **Мотивация**: на MNIST бюджет E часто не исчерпывается (HAL: <10 значимых обновлений у большинства синапсов); fallback нужен для длинных/онлайн-потоков — не перепродавать его как «MNIST-эффект».

## Что уже внесено в проект 29.12.2026

- `hidden_writes.py`: соседняя disturbance-модель (кольцо, `j±d`), per-cell `min(w_i+h_i, E_i)`, явная аксиома A6; формула в тексте исправлена.
- `formal_tests.py`: T3 переписан (round-robin до исчерпания vs первая смерть, случайный выбор), T5–T8 читают `out/*.json` вместо литералов, boundary-тест даёт настоящий контрпример без A1.
- `independent_audit.py`: Z3-слой без тавтологии — индуктивный шаг из per-cell границ, per-cell cap, монотонность.
- `crossing.py`: убрано дублирование σ=0, интерполяция между σ=0 и 0.001/0.01, `crossing_sigma(ro, full_points)`.
- `bcl_map.py`: числа из `out/wod_fallback.json`, кривые зависят от лимита L, без рукописных добавок.
- `cross_validation.py`: TSMC-тест при k=1000 даёт 9.5 лет (согласуется с 10 годами); Resch-тест честно фиксирует расхождение (5 мин → E≈286 при паспортном HfO2 ~1e6).
- `MATHEMATICAL-FOUNDATIONS.md`: T3 (first/all), T4 (k=1 с ротацией), T10 (`I = log₂X`), T5 (σ*≈0.005).
- `RESULTS.md` / `PREPRINT-PUBLIC.md`: таблицы hidden writes синхронизированы с JSON; «63% выигрыша», «0.55 п.п.».

## Источники (основные)

- eSpine: https://arxiv.org/abs/2103.05707
- ELight: https://arxiv.org/abs/2112.08512
- ALLOT: https://arxiv.org/abs/2609.32344
- Memory as a Wasting Asset: https://arxiv.org/abs/2606.18144
- OpenMENA: https://arxiv.org/abs/2511.03747
- AURA: https://arxiv.org/abs/2606.02775
- ERGo: https://arxiv.org/abs/2611.17478
- The write-cost bottleneck: https://link.springer.com/article/10.1007/s11571-026-10508-1
- Mikhaylov 2026: https://www.mdpi.com/2079-9292/15/18/4267
- Go & Kim 2026: https://www.mdpi.com/2079-9292/15/6/1217
- EaPU: https://techxplore.com/news/2026-01-memristor-method-slashes-ai-energy.html
- US20220374688A1: https://patents.google.com/patent/US20220374688A1/en
- US20240248840A1: https://patents.google.com/patent/US20240248840A1/en
- US11145369B2: https://patents.google.com/patent/US11145369B2/en
- US10656994B2: https://patents.google.com/patent/US10656994B2/en
- Li et al. IRPS 2014: https://www.researchgate.net/publication/271424803
- Cassuto–Kvatinsky ISIT 2016: https://asic2.group/wp-content/uploads/2017/06/resistive_write_disturb_ISIT16.pdf
- Budgeted Learning: https://webdocs.cs.ualberta.ca/~rgreiner/PAPERS/Budget-Bandit.pdf
- Switching-constrained OCO: https://arxiv.org/abs/1910.10873
- Budget-constrained bandits: https://arxiv.org/abs/2003.00365
