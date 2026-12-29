# WBB · Ironclad

## Что это
Проверка WBB одной командой: формальные доказательства, независимый Z3+Hypothesis,
численные теоремы, исчерпывающий перебор, скрытые записи, кросс-валидация,
unit-тесты и TLA+-модель контроллера.

## Запуск
```bash
chmod +x verify.sh
./verify.sh
```

Ожидаемый итог: `ALL_OK`.

## Что проверяется
| Шаг | Инструмент | Ожидание |
|---|---|---|
| 1 | Dafny | 5 + 8 + 19 + 26 = **58 verified, 0 errors** |
| 2 | Z3 + Hypothesis | **2/2** слоя |
| 3 | formal_tests.py | **10/10** |
| 4 | exhaustive_counterexample.py | **48 195 864** состояний, **0** нарушений |
| 5 | hidden_writes.py | hidden writes двигают BU к 1, readout не тратит |
| 6 | cross_validation.py | **4/4** |
| 7 | tests.py | **9/9** |
| 8 | TLA+ TLC | **No error**, 27 distinct states |
| 9 | write_verify.py + reliability.py | **T12/T13 OK** (`WRITE_VERIFY_OK` / `RELIABILITY_OK`) |

## Зависимости
- Python 3.12, numpy, z3 (бинарник), java 21, dotnet 8.
- Dafny 4.11 (`dotnet tool install --global dafny`).
- Hypothesis ставится в `.venv-audit` автоматически.

## Что не входит
- Независимый второй человек (replication by another person) — отдельный шаг.
- Кремний/FPGA — отдельный трек.
