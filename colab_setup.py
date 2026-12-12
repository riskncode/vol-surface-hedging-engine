#!/usr/bin/env python3
"""One-command build / verify / export for Google Colab (and any Linux box).

Usage in a Colab cell::

    !python /content/vol-surface-hedging-engine/colab_setup.py            # everything
    !python colab_setup.py --stages install build verify                   # subset
    !python colab_setup.py --source /content/drive/MyDrive/vse.zip --drive # from a zip

Stages (run in this order, each can be selected with ``--stages``):

``install``  pip-install build + runtime + dev dependencies.
``build``    compile the C++20 extension: ``pip install -e . --no-build-isolation``
             (scikit-build-core + CMake + Ninja, parallel jobs capped by ``--jobs``).
``verify``   import ``volengine._volengine_cpp`` in a fresh interpreter and run
             numerical self-checks of every kernel (IV round trip, Heston -> Black
             limit, SABR exact partials vs finite differences, QE martingale) and
             of the data layer (offline chain -> clean OTM surface with zero
             static-arbitrage violations, forward/discount recovery) and of
             calibration (SABR slices, arbitrage gate, Heston fit).
``test``     ``pytest`` (skipped if ``tests/`` holds no test files yet).
``lint``     ``ruff check`` and ``mypy``.
``bench``    run ``benchmarks/bench_*.py`` headless (Agg backend); figures go to
             ``docs/figures/``.
``export``   zip the repo (without build artefacts) to ``/content`` and, with
             ``--drive``, copy it to ``MyDrive/vol-surface-hedging-engine/``.

The script only uses the standard library so it can run before anything is
installed. It exits non-zero if any selected stage fails.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import textwrap
import time
import zipfile
from collections.abc import Sequence
from pathlib import Path

REPO_NAME = "vol-surface-hedging-engine"
HERE = Path(__file__).resolve().parent
IN_COLAB = "google.colab" in sys.modules or (
    Path("/content").is_dir() and "COLAB_RELEASE_TAG" in os.environ
)
DEFAULT_TARGET = Path("/content") / REPO_NAME if IN_COLAB else HERE

BUILD_DEPS = ["scikit-build-core>=0.9", "pybind11>=2.12", "cmake>=3.18", "ninja>=1.10"]
RUNTIME_DEPS = [
    "numpy>=1.24",
    "scipy>=1.11",
    "polars>=0.20",
    "pyarrow>=14",
    "httpx>=0.25",
    "pydantic>=2.5",
    "pyyaml>=6.0",
    "matplotlib>=3.7",
    "plotly>=5.18",
    "numba>=0.58",
]
DEV_DEPS = ["pytest>=7.4", "ruff>=0.4", "mypy>=1.8", "types-PyYAML"]

ALL_STAGES = ("install", "build", "verify", "test", "lint", "bench", "export")
EXPORT_EXCLUDE_DIRS = {"build", ".git", "__pycache__", ".pytest_cache", ".mypy_cache",
                       ".ruff_cache", ".ipynb_checkpoints", "_skbuild"}
EXPORT_EXCLUDE_SUFFIXES = {".so", ".pyd", ".o", ".pyc"}


# --------------------------------------------------------------------------- helpers


def banner(msg: str) -> None:
    print(f"\n{'=' * 78}\n{msg}\n{'=' * 78}", flush=True)


def run(cmd: Sequence[str], cwd: Path, env: dict[str, str] | None = None,
        tail_on_error: int = 80) -> bool:
    """Run a command, streaming output; on failure echo the last lines again."""
    shown = " ".join(a if len(a) <= 120 else a.strip().splitlines()[0][:60] + " ..." for a in cmd)
    print("$", shown, flush=True)
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        list(cmd), cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1,
    )
    lines: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        lines.append(line)
        print(line, end="", flush=True)
    rc = proc.wait()
    dt = time.perf_counter() - t0
    if rc != 0:
        print(f"\n[colab_setup] command failed (exit {rc}, {dt:.1f}s). Last lines:")
        print("".join(lines[-tail_on_error:]))
        return False
    print(f"[colab_setup] ok ({dt:.1f}s)")
    return True


def pip(*args: str, cwd: Path) -> bool:
    return run([sys.executable, "-m", "pip", *args], cwd=cwd)


def has_python_files(folder: Path, pattern: str) -> bool:
    return folder.is_dir() and any(folder.glob(pattern))


# --------------------------------------------------------------------------- source


def materialise_source(source: str | None, target: Path) -> Path:
    """Make sure the repo exists at ``target``; return the repo root."""
    if source is None:
        if target.resolve() == HERE:
            return HERE
        if (target / "pyproject.toml").is_file():
            print(f"[colab_setup] using existing checkout at {target}")
            return target
        source = str(HERE)

    src_path = Path(source)
    if source.startswith(("http://", "https://", "git@")) and not source.endswith(".zip"):
        if target.exists():
            print(f"[colab_setup] {target} exists; skipping git clone")
        elif not run(["git", "clone", "--depth", "1", source, str(target)], cwd=target.parent):
            raise SystemExit("git clone failed")
        return target

    if src_path.suffix == ".zip":
        if not src_path.is_file():
            raise SystemExit(f"zip not found: {src_path}")
        extract_root = target.parent
        extract_root.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(src_path) as zf:
            names = zf.namelist()
            top = {n.split("/", 1)[0] for n in names if n.strip("/")}
            zf.extractall(extract_root)
        # Archives produced by the export stage contain a single top folder.
        if len(top) == 1:
            extracted = extract_root / top.pop()
            if extracted.resolve() != target.resolve():
                if target.exists():
                    shutil.rmtree(target)
                extracted.rename(target)
        return target

    if not (src_path / "pyproject.toml").is_file():
        raise SystemExit(f"{src_path} does not look like the repo (no pyproject.toml)")
    if src_path.resolve() == target.resolve():
        return target
    print(f"[colab_setup] copying {src_path} -> {target}")
    shutil.copytree(
        src_path, target, dirs_exist_ok=True,
        ignore=shutil.ignore_patterns(*EXPORT_EXCLUDE_DIRS),
    )
    return target


# --------------------------------------------------------------------------- stages


def stage_install(root: Path, args: argparse.Namespace) -> bool:
    banner("install: build + runtime + dev dependencies")
    ok = pip("install", "-q", "--upgrade", "pip", cwd=root)
    ok = ok and pip("install", "-q", *BUILD_DEPS, *RUNTIME_DEPS, *DEV_DEPS, cwd=root)
    return ok


def stage_build(root: Path, args: argparse.Namespace) -> bool:
    banner(f"build: C++20 extension (jobs={args.jobs}, native={not args.no_native})")
    env = dict(os.environ)
    env["CMAKE_BUILD_PARALLEL_LEVEL"] = str(args.jobs)
    env["VOLENGINE_NATIVE"] = "OFF" if args.no_native else "ON"
    env.setdefault("CMAKE_GENERATOR", "Ninja")
    if args.clean and (root / "build").exists():
        shutil.rmtree(root / "build")
    cmd = [sys.executable, "-m", "pip", "install", "-e", ".", "--no-build-isolation",
           "--no-deps", "-v" if args.verbose else "-q"]
    return run(cmd, cwd=root, env=env)


VERIFY_SNIPPET = textwrap.dedent(
    """
    import time
    import numpy as np
    from volengine import _volengine_cpp as c

    failures = []
    def check(name, ok, detail):
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")
        if not ok:
            failures.append(name)

    rng = np.random.default_rng(0)
    n = 10_000
    F = np.full(n, 95_000.0)
    K = F * np.exp(rng.uniform(-1.0, 1.0, n))
    T = rng.uniform(0.01, 2.0, n)
    D = np.exp(-0.03 * T)
    sig = rng.uniform(0.2, 1.5, n)
    is_call = rng.random(n) < 0.5
    px = c.black76_price_batch(F, K, T, D, sig, is_call)
    c.implied_vol_batch(px, F, K, T, D, is_call)
    t0 = time.perf_counter()
    iv = c.implied_vol_batch(px, F, K, T, D, is_call)
    ms = (time.perf_counter() - t0) * 1e3
    err = np.max(np.abs(c.black76_price_batch(F, K, T, D, iv, is_call) - px) / (D * F))
    check("IV round trip (10k options)", bool(err < 1e-10 and np.isfinite(iv).all()),
          f"max |BS(IV(p)) - p| / DF = {err:.2e}, {ms:.2f} ms")

    Ks = np.linspace(50.0, 200.0, 61)
    hp = c.heston_cos_price(100.0, 0.97, 1.0, Ks, Ks >= 100.0, 1.5, 0.04, 1e-5, 0.0, 0.04)
    bs = c.black76_price_batch(np.full(61, 100.0), Ks, np.ones(61), np.full(61, 0.97),
                               np.full(61, 0.2), Ks >= 100.0)
    err = np.max(np.abs(hp - bs))
    check("Heston COS -> Black-76 (sigma_v = 1e-5)", bool(err < 1e-7), f"max abs err {err:.2e}")

    K2 = 100.0 * np.exp(np.linspace(-1.5, 1.0, 30))
    a = c.heston_cos_price(100.0, 1.0, 2.0, K2, K2 >= 100.0, 2.0, 0.5, 1.2, -0.6, 0.45)
    b = c.heston_cos_price(100.0, 1.0, 2.0, K2, K2 >= 100.0, 2.0, 0.5, 1.2, -0.6, 0.45,
                           n_terms=4096, L=14.0)
    err = np.max(np.abs(a - b))
    check("Heston COS N=128 vs N=4096 (high vol-of-vol)", bool(err < 1e-5), f"max abs {err:.2e}")

    Kq = np.array([40.0, 80.0, 99.9995, 100.0, 125.0, 250.0])
    r = c.sabr_vol_partials(100.0, Kq, 1.0, 0.6, 1.0, -0.4, 1.1, True)
    h = 1e-6
    fd = (c.sabr_vol_batch(100.0 * (1 + h), Kq, 1.0, 0.6, 1.0, -0.4, 1.1, True)
          - c.sabr_vol_batch(100.0 * (1 - h), Kq, 1.0, 0.6, 1.0, -0.4, 1.1, True)) / (200.0 * h)
    err = np.max(np.abs(r["dF"] - fd))
    check("SABR exact dSigma/dF vs central FD", bool(err < 1e-7), f"max abs {err:.2e}")

    S0, rate, T1 = 95_000.0, 0.03, 1.0
    t0 = time.perf_counter()
    S, v = c.qe_simulate(S0, rate, 0.0, T1, 60, 5000, 2.5, 0.36, 1.4, -0.35, 0.32, seed=7)
    ms = (time.perf_counter() - t0) * 1e3
    disc = S[:, -1] * np.exp(-rate * T1)
    pair = disc.reshape(-1, 2).mean(axis=1)
    z = (disc.mean() - S0) / (pair.std(ddof=1) / np.sqrt(pair.size))
    check("QE martingale (5000 x 60)", bool(abs(z) < 2.0 and v.min() >= 0.0),
          f"z = {z:+.2f} SE, min v = {v.min():.2e}, {ms:.1f} ms")

    from volengine.data import clean_chain, load_chain, offline_truth
    from volengine.utils.config import load_surface_config

    cfg = load_surface_config()
    t0 = time.perf_counter()
    cc = clean_chain(load_chain(cfg, source="offline"), cfg)
    ms = (time.perf_counter() - t0) * 1e3
    rep = cc.report
    check("Chain cleaning: zero parity / monotonicity / convexity violations",
          rep["post_clean_violations"] == 0 and rep["post_parity_violations"] == 0
          and rep["n_expiries"] == len(cfg.expiry_buckets.targets_years),
          f"{rep['n_raw']} raw -> {rep['n_clean']} OTM quotes on {rep['n_expiries']} expiries, "
          f"{ms:.0f} ms")
    truth = offline_truth()
    fw = cc.forwards
    idx = [list(truth["expiry"]).index(e) for e in fw["expiry"].to_list()]
    f_err = np.max(np.abs(fw["F"].to_numpy() / truth["forward"][idx] - 1.0))
    r_err = np.max(np.abs(fw["implied_rate"].to_numpy() - 0.04))
    check("Put-call parity bootstrap recovers F(0,T), D(0,T)",
          bool(f_err < 5e-4 and r_err < 5e-3),
          f"max |F/F_true - 1| = {f_err:.1e}, max |r - r_true| = {r_err * 1e4:.1f} bp")

    from volengine.calibration import (
        calibrate_heston,
        calibrate_sabr_surface,
        check_surface,
        default_mesh,
    )
    from volengine.pricing import invert_quotes

    q = invert_quotes(cc.otm)
    t0 = time.perf_counter()
    sabr = calibrate_sabr_surface(q, cfg.sabr)
    ms_sabr = (time.perf_counter() - t0) * 1e3
    worst = max(s.rmse_bp for s in sabr.slices)
    check("SABR slice calibration (8 expiries)", bool(worst < 50.0),
          f"worst slice RMSE {worst:.1f} bp, {ms_sabr:.0f} ms")
    kg, Tg = default_mesh(cfg.arbitrage, sabr.slices[0].T, sabr.slices[-1].T)
    rep = check_surface(sabr.surface(), kg, Tg, cfg.arbitrage)
    check("SABR surface static-arbitrage gate", rep.passed, rep.summary())
    hf = calibrate_heston(q, cfg.heston)
    check("Heston two-stage calibration (8 expiries)", bool(hf.success and hf.wall_ms < 2000),
          f"IV RMSE {hf.rmse_iv_bp:.1f} bp, Feller {hf.feller_ratio:.2f}, {hf.wall_ms:.0f} ms")

    from volengine.hedging import CostModel, bs_hedge_error_gbm, run_synthetic_experiment
    from volengine.utils.config import load_hedging_config

    errs = [bs_hedge_error_gbm(100.0, 100.0, 0.25, 0.6, n, 4000, seed=1).std() * np.sqrt(n)
            for n in (16, 64)]
    check("GBM delta-hedge error shrinks like sqrt(dt)", bool(abs(errs[1] / errs[0] - 1) < 0.15),
          f"std*sqrt(n) = {errs[0]:.2f} -> {errs[1]:.2f}")
    hc = load_hedging_config()
    hc = hc.model_copy(update={"simulation": hc.simulation.model_copy(update={"n_paths": 1000})})
    t0 = time.perf_counter()
    ex = run_synthetic_experiment(hc, strategies=["bs_delta", "heston_delta_vega"],
                                  cost_models=[CostModel.zero()])
    ms_h = (time.perf_counter() - t0) * 1e3
    tab = {r["strategy"]: r for r in ex.table.iter_rows(named=True)}
    attr = [c for c in ex.table.columns if c.startswith("attr_")]
    gap = max(abs(sum(r[c] for c in attr) - r["mean_pnl"]) for r in tab.values())
    check("Hedging P&L attribution conserves P&L", bool(gap < 1e-6), f"max gap {gap:.1e} USD")
    sd_bs, sd_h = tab["bs_delta"]["std_pnl"], tab["heston_delta_vega"]["std_pnl"]
    check("Heston delta-vega beats BS delta (fitted DGP, 1000 paths)", bool(sd_h < 0.25 * sd_bs),
          f"std {sd_h:,.0f} vs {sd_bs:,.0f} USD, {ms_h:.0f} ms")

    if failures:
        raise SystemExit(f"self-checks failed: {failures}")
    print("  all kernel self-checks passed")
    """
)


def stage_verify(root: Path, args: argparse.Namespace) -> bool:
    banner("verify: import extension + kernel self-checks (fresh interpreter)")
    return run([sys.executable, "-c", VERIFY_SNIPPET], cwd=root)


def stage_test(root: Path, args: argparse.Namespace) -> bool:
    banner("test: pytest")
    if not has_python_files(root / "tests", "test_*.py"):
        print("[colab_setup] no tests/test_*.py yet; skipping")
        return True
    return run([sys.executable, "-m", "pytest", "-q", "tests"], cwd=root)


def stage_lint(root: Path, args: argparse.Namespace) -> bool:
    banner("lint: ruff + mypy")
    ok = run([sys.executable, "-m", "ruff", "check", "."], cwd=root)
    ok = run([sys.executable, "-m", "mypy"], cwd=root) and ok
    return ok


def stage_bench(root: Path, args: argparse.Namespace) -> bool:
    banner("bench: benchmarks (headless)")
    scripts = sorted((root / "benchmarks").glob("bench_*.py"))
    if not scripts:
        print("[colab_setup] no benchmarks/bench_*.py yet; skipping")
        return True
    env = dict(os.environ, MPLBACKEND="Agg")
    (root / "docs" / "figures").mkdir(parents=True, exist_ok=True)
    ok = True
    for script in scripts:
        ok = run([sys.executable, str(script)], cwd=root, env=env) and ok
    return ok


def stage_export(root: Path, args: argparse.Namespace) -> bool:
    banner("export: zip archive")
    out_dir = Path("/content") if IN_COLAB else root.parent
    stamp = time.strftime("%Y%m%d_%H%M%S")
    archive = out_dir / f"{REPO_NAME}_{stamp}.zip"
    n_files = 0
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(root.rglob("*")):
            rel = path.relative_to(root)
            if any(part in EXPORT_EXCLUDE_DIRS for part in rel.parts):
                continue
            if path.is_dir() or path.suffix in EXPORT_EXCLUDE_SUFFIXES:
                continue
            if path.name.endswith(".egg-info"):
                continue
            zf.write(path, Path(REPO_NAME) / rel)
            n_files += 1
    print(f"[colab_setup] wrote {archive} ({n_files} files, "
          f"{archive.stat().st_size / 1e6:.2f} MB)")

    if args.drive:
        drive_root = Path("/content/drive/MyDrive")
        if not drive_root.is_dir():
            try:
                from google.colab import drive  # type: ignore[import-not-found]

                drive.mount("/content/drive")
            except Exception as exc:
                print(f"[colab_setup] could not mount Google Drive ({exc}); zip kept locally")
                return True
        dest = drive_root / REPO_NAME
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copy2(archive, dest / archive.name)
        print(f"[colab_setup] copied archive to {dest / archive.name}")
    elif IN_COLAB:
        print("[colab_setup] download with: from google.colab import files; "
              f"files.download('{archive}')")
    return True


STAGE_FUNCS = {
    "install": stage_install,
    "build": stage_build,
    "verify": stage_verify,
    "test": stage_test,
    "lint": stage_lint,
    "bench": stage_bench,
    "export": stage_export,
}


# --------------------------------------------------------------------------- in-process


def activate_in_process(root: Path | str = DEFAULT_TARGET) -> None:
    """Make a freshly built editable install importable in the *running* kernel.

    ``pip install -e`` registers a ``.pth`` hook that Python only processes at
    start-up; Jupyter kernels that were already running would otherwise need a
    restart. Notebooks call this after running the build stage.
    """
    import importlib
    import site

    for sp in [*site.getsitepackages(), site.getusersitepackages()]:
        if Path(sp).is_dir():
            site.addsitedir(sp)
    src = Path(root) / "src"
    if src.is_dir() and str(src) not in sys.path:
        sys.path.insert(0, str(src))
    importlib.invalidate_caches()


# --------------------------------------------------------------------------- main


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--target", type=Path, default=DEFAULT_TARGET,
                   help=f"repo location to build in (default: {DEFAULT_TARGET})")
    p.add_argument("--source", default=None,
                   help="where to get the repo from: a directory, a .zip or a git URL "
                        "(default: the directory containing this script)")
    p.add_argument("--stages", nargs="+", choices=ALL_STAGES, default=list(ALL_STAGES))
    p.add_argument("--skip", nargs="+", choices=ALL_STAGES, default=[],
                   help="stages to drop from --stages")
    p.add_argument("--jobs", type=int, default=min(2, os.cpu_count() or 1),
                   help="parallel compile jobs (Colab: 2 keeps RAM in check)")
    p.add_argument("--no-native", action="store_true",
                   help="build without -march=native (portable binary)")
    p.add_argument("--clean", action="store_true", help="delete build/ before compiling")
    p.add_argument("--drive", action="store_true", help="copy the exported zip to Google Drive")
    p.add_argument("--keep-going", action="store_true", help="continue after a failed stage")
    p.add_argument("--verbose", action="store_true", help="verbose pip/CMake build output")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    target: Path = args.target.resolve() if args.target.exists() else args.target
    target.parent.mkdir(parents=True, exist_ok=True)
    root = materialise_source(args.source, target)
    print(f"[colab_setup] repo root: {root}  (colab={IN_COLAB}, python={sys.version.split()[0]})")

    stages = [s for s in ALL_STAGES if s in args.stages and s not in args.skip]
    results: dict[str, bool] = {}
    for stage in stages:
        ok = STAGE_FUNCS[stage](root, args)
        results[stage] = ok
        if not ok and not args.keep_going:
            break

    banner("summary")
    for stage in stages:
        status = results.get(stage)
        label = "skipped (earlier failure)" if status is None else ("ok" if status else "FAILED")
        print(f"  {stage:<8} {label}")
    return 0 if all(results.get(s, False) for s in stages) else 1


if __name__ == "__main__":
    sys.exit(main())
