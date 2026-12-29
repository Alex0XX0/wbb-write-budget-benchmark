# Contributing

Thanks for considering a contribution. WBB is a small research repository;
the most useful help is reproducible experiments, independent checks, and
clear counterexamples.

## Setup

```bash
git clone <repo-url>
cd wbb-write-budget-benchmark
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Data is not in git — see `data/README.md`.

## Checks before opening a PR

```bash
python3 tests.py
python3 formal_tests.py
python3 exhaustive_counterexample.py
python3 digital_budget.py
```

Full verification (optional; needs Dafny, Java and `tla2tools.jar`):

```bash
./verify.sh
```

`verify.sh` creates `.venv-audit` and installs Hypothesis if needed. It skips
the TLA+ step if `tla2tools.jar` is absent.

## What we look for

- Reproducible results: keep the random seeds, report exact commands and
  versions, and update `out/*.json` / `RESULTS.md` if numbers change.
- Honest claims: separate **computed/emulated** numbers from **hardware**
  measurements. The repository currently has no silicon measurements.
- Explicit assumptions and counterexamples: a failed claim is a useful
  contribution if it is small and reproducible.
- No personal data, credentials, local absolute paths or secrets in commits.
- Do not commit `data/`, `.venv-audit/`, `.hypothesis/`, `__pycache__/`,
  `tla2tools.jar`, or other generated caches.

## Issues

Use GitHub Issues for bugs and questions. For security-sensitive reports see
`SECURITY.md`.

## License

By contributing you agree that your contributions are licensed under the
MIT License (see `LICENSE`).
