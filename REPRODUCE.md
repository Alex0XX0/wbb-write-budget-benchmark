# WBB · Reproduce

Одна команда: `./verify.sh` (или `make verify`).

## Версии, на которых получен результат (04.12.2026)
- Python 3.12.3
- numpy 1.26.4
- Hypothesis 6.170.28
- Dafny 4.11.0+fcb2042d6d043a2634f0854338c08feeaaaf4ae2
- TLC 2.19 (08.08.2024)
- Java 21.0.13
- dotnet 8.0.134
- z3: `z3` в PATH (или `pip install z3-solver`)

## Ожидаемые выводы
```
Dafny program verifier finished with 5 verified, 0 errors
Dafny program verifier finished with 8 verified, 0 errors
Dafny program verifier finished with 19 verified, 0 errors
Dafny program verifier finished with 26 verified, 0 errors
Итог: 2/2 слоёв независимого аудита пройдено
Итог: 10/10 теорем и предсказаний подтверждено
всего состояний: 48,195,864 · нарушений: 0
Итог: 4/4 кросс-проверок пройдено
Итог: 9/9 проверок прошло
Model checking completed. No error has been found.
ALL_OK
```

## Если что-то не так
- `dafny: command not found` → `dotnet tool install --global dafny`, затем `export PATH="$PATH:$HOME/.dotnet/tools"`.
- `hypothesis` нет → скрипт сам создаст `.venv-audit` и поставит.
- TLA+ нет → скачать `tla2tools.jar` с GitHub tlaplus; без него шаг 8 пропускается.
- z3 нет → `pip install z3-solver` или бинарник; скрипт использует внешний z3.
