# Contributing

Contributions are welcome: new verifiers, proposers, estimators, benchmarks and documentation.

```bash
pip install -e ".[all]"
pytest                          # unit, calibration, CLI and regression tests
ruff check src tests experiments && ruff format --check src tests
```

Guidelines:

* Keep the numerical engines (`GraphEngine`, `TabularEngine`, `verify/`, `estimators.py`)
  deterministic; `tests/test_regression.py` must keep passing. If a change alters
  results on purpose, document it in `CHANGELOG.md` and in `docs/experiments.md`.
* New checks should return `CheckResult` objects with a calibrated p-value (or 0/1 for
  hard constraints) and come with a calibration test under a correct plan.
* Add a test for every bug fix and every new public function.
* Public functions need type hints and a docstring.
