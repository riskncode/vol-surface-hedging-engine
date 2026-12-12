## What and why

<!-- One paragraph: the change and the reason for it. -->

## Verification

- [ ] `python -m ruff check .` and `python -m mypy` pass
- [ ] `python -m pytest -q` passes (all five verification gates)
- [ ] C++ changes have a matching Python reference change (`tests/test_cpp_parity.py`)
- [ ] If reported numbers moved: benchmarks re-run and `docs/results/`, `docs/figures/` updated

## Results

<!-- Before / after numbers for anything that changes accuracy or speed. -->
