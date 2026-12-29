#!/usr/bin/env bash
# Единая проверка WBB: Dafny, Z3+Hypothesis, численные теоремы, перебор,
# скрытые записи, кросс-валидация, unit-тесты, TLA+.
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$PATH:$HOME/.dotnet/tools"

echo "=============================================================="
echo " WBB · IRONCLAD VERIFY"
echo "=============================================================="

# 0. Манифест (без .git; пересобирать после правок)
echo "[0/9] MANIFEST"
if ! sha256sum -c MANIFEST.sha256 >/tmp/wbb_manifest.log 2>&1; then
  echo "  FAIL: MANIFEST"
  grep -v ': OK' /tmp/wbb_manifest.log | head -10
  exit 1
fi
echo "  OK: $(wc -l < MANIFEST.sha256) files"

# 1. Dafny
if ! command -v dafny >/dev/null 2>&1; then
  echo "[setup] Dafny не найден — ставлю через dotnet tool"
  dotnet tool install --global dafny
  export PATH="$PATH:$HOME/.dotnet/tools"
fi
echo "[1/9] Dafny"
for f in spice/dafny_invariant.dfy spice/dafny_hetero.dfy spice/dafny_supermartingale.dfy spice/dafny_entropy.dfy; do
  out=$(dafny verify "$f" 2>&1 | tail -1)
  echo "  $f: $out"
  echo "$out" | grep -q "0 errors" || { echo "FAIL: $f"; exit 1; }
done

# 2. venv
PY=".venv-audit/bin/python"
if [ ! -x "$PY" ]; then
  echo "[setup] создаю .venv-audit + hypothesis"
  python3 -m venv --system-site-packages .venv-audit
  "$PY" -m pip install -q hypothesis
fi

# 3. Z3 + Hypothesis
echo "[2/9] Z3 + Hypothesis"
out=$("$PY" independent_audit.py 2>&1 | tee /tmp/wbb_audit.log | tail -1)
grep -q "2/2" /tmp/wbb_audit.log || { echo "FAIL: independent_audit"; exit 1; }
echo "  $out"

# 4. Численные теоремы
echo "[3/9] Формальные численные тесты"
out=$("$PY" formal_tests.py 2>&1 | tail -1)
echo "  $out"
echo "$out" | grep -q "10/10" || { echo "FAIL: formal_tests"; exit 1; }

# 5. Исчерпывающий перебор
echo "[4/9] Исчерпывающий перебор"
out=$("$PY" exhaustive_counterexample.py 2>&1 | tail -1)
echo "  $out"
echo "$out" | grep -q "контрпримеров не найдено" || { echo "FAIL: exhaustive"; exit 1; }

# 6. Скрытые записи
echo "[5/9] Hidden writes"
"$PY" hidden_writes.py >/tmp/wbb_hidden.log 2>&1
echo "  $(tail -1 /tmp/wbb_hidden.log)"

# 7. Кросс-валидация
echo "[6/9] Cross-validation"
out=$("$PY" cross_validation.py 2>&1 | tail -1)
echo "  $out"
echo "$out" | grep -q "4/4" || { echo "FAIL: cross_validation"; exit 1; }

# 8. Unit/behavior
echo "[7/9] Unit/behavior"
out=$("$PY" tests.py 2>&1 | tail -1)
echo "  $out"
echo "$out" | grep -q "9/9" || { echo "FAIL: tests"; exit 1; }

# 9. TLA+
echo "[8/9] TLA+"
if [ -f tla2tools.jar ]; then
  out=$(java -jar tla2tools.jar -config spec/WBBController.cfg spec/WBBController.tla 2>&1 | grep -E "No error|states generated|distinct states" | tr '\n' ' ')
  echo "  $out"
  echo "$out" | grep -q "No error" || { echo "FAIL: TLA+"; exit 1; }
else
  echo "  SKIP: tla2tools.jar нет"
fi

# 9. Новые теоремы: write-verify + reliability
echo "[9/9] Write-verify + reliability"
out=$("$PY" write_verify.py 2>&1 | tail -1)
echo "  $out"
echo "$out" | grep -q "WRITE_VERIFY_OK" || { echo "FAIL: write_verify"; exit 1; }
out=$("$PY" reliability.py 2>&1 | tail -1)
echo "  $out"
echo "$out" | grep -q "RELIABILITY_OK" || { echo "FAIL: reliability"; exit 1; }

echo "=============================================================="
echo " ALL_OK"
echo "=============================================================="
