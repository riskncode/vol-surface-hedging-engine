# Contributing

## Development setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install scikit-build-core pybind11 cmake ninja numpy scipy polars pyarrow httpx pydantic \
    pyyaml matplotlib pytest ruff mypy types-PyYAML
pip install -e . --no-build-isolation          # compiles the C++20 extension
python colab_setup.py --target . --stages verify
```

Set `VOLENGINE_NATIVE=OFF` for a portable build without `-march=native`. The C++ sources are not
rebuilt automatically on edit: re-run `pip install -e . --no-build-isolation` after changing
anything under `cpp/`.

## Before opening a pull request

```bash
python -m ruff check .
python -m mypy
python -m pytest -q
```

CI runs the same commands on Python 3.10, 3.11 and 3.12, plus the kernel self-checks and a smoke
run of both benchmarks.

## Ground rules

* **Every numerical kernel has two implementations.** A change to a C++ kernel needs the matching
  change in its Python reference under `src/volengine/pricing/`; `tests/test_cpp_parity.py` holds
  them to 1e-12.
* **The five verification gates must stay green** (see the README). Tolerances are part of the
  contract: tighten them freely, loosen them only with a written reason in the test.
* **No network in tests.** Use the offline snapshot or `httpx.MockTransport`
  (see `tests/test_snapshot_collector.py`).
* **Regenerate the evidence pack** (`python benchmarks/bench_python_vs_cpp.py` and
  `python benchmarks/bench_hedging_ablation.py`) when a change moves any reported number, and
  commit the updated `docs/results/` and `docs/figures/` with it.
* Style: ruff (line length 100), type hints on public functions, NumPy-style vectorisation over
  Python loops in hot paths.
