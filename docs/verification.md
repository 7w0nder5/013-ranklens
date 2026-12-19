# Release verification

Run from the checkout on Python 3.11 or newer. The default test suite needs only the standard library. Output paths in the examples must be unused.

```sh
python -m unittest discover -s tests -v
python -m checks.bundle dist
python -I dist/ranklens.pyz compare examples/demo.json keyword hybrid --html smoke.html
```

The CI matrix exercises Linux on Python 3.11 and 3.14, Windows on 3.12 and macOS on 3.13. It builds the zip application, runs it in isolated mode, and verifies fusion with a frozen reference. CI does not download benchmark datasets.

## Independent checks

The optional tools below were used locally. Install Ruff, mypy, build and Playwright in the validation environment. The browser test uses an installed Chromium browser through Playwright. For Microsoft Edge add `--channel msedge`. For the numerical checks install the [experiment dependencies](../experiments/requirements.txt).

```sh
python -m ruff check .
python -m ruff format --check .
python -m mypy --strict ranklens
python -m checks.numerics -v
python -m checks.browser --channel msedge
python -m build --wheel
```

- Core tests cover malformed JSON, duplicate IDs, empty rankings, reference drift, invalid TREC rows, fusion ties, gate outcomes, stale reviews and output collisions. Sensitivity bounds are compared to exhaustive binary labeling over 80 seeded cases.
- Numerical tests check the neural gradient against central differences, compare nDCG with scikit-learn on 250 randomized rankings, and check binomial bounds against SciPy through 10,000 observations.
- Browser checks run offline, validate language changes, filtering, row expansion, JSON download, script-like text, malformed embedded reports and viewport widths from 320 to 1,440 pixels.

For measured experiments, see [results and limitations](results.md). Store raw input data and local reports outside version control. The release bundle includes only a synthetic demo.
