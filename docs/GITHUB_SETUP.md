# Publishing to GitHub

This repository is ready to push as-is. Everything GitHub needs is already in
place:

| File | Purpose |
|---|---|
| `LICENSE` | MIT licence (replace the copyright holder with your name) |
| `README.md` | Research memo, evidence pack, Colab run-sheet |
| `CHANGELOG.md`, `CITATION.cff` | Release notes and the "Cite this repository" button |
| `CONTRIBUTING.md`, `SECURITY.md` | Contributor workflow and vulnerability reporting |
| `.gitignore`, `.gitattributes`, `.editorconfig` | Keep build output and snapshots out; normalise line endings; mark notebooks and figures |
| `.pre-commit-config.yaml` | ruff + mypy + whitespace hooks (`pre-commit install`) |
| `.github/workflows/ci.yml` | Build the C++ extension, run tests, lint, type-check and smoke the benchmarks on 3.10-3.12 |
| `.github/workflows/collect_snapshots.yml` | Daily Deribit snapshot, committed to the `data-snapshots` branch |
| `.github/ISSUE_TEMPLATE/`, `.github/pull_request_template.md` | Issue forms and PR checklist |
| `.github/dependabot.yml` | Weekly updates for pip dependencies and GitHub Actions |

## Option A: script

```bash
scripts/publish_to_github.sh <your-user>/vol-surface-hedging-engine          # private
scripts/publish_to_github.sh <your-user>/vol-surface-hedging-engine --public # public
```

With the GitHub CLI (`gh auth login`) the script creates the repository. Without
it, first create an empty repository at <https://github.com/new> (no README,
licence or .gitignore), then run the script.

## Option B: by hand

```bash
git init -b main
git add -A
git commit -m "Initial commit: vol-surface-hedging-engine 0.1.0"
git remote add origin https://github.com/<your-user>/vol-surface-hedging-engine.git
git push -u origin main
```

## After the first push

1. **Actions**: open the Actions tab and enable workflows if prompted. CI runs on
   every push and pull request to `main`.
2. **Workflow permissions**: Settings > Actions > General > Workflow permissions >
   "Read and write permissions". The snapshot collector needs this to push.
3. **Start the snapshot history**: Actions > collect-snapshots > Run workflow with
   `force: true`. This creates the orphan `data-snapshots` branch; afterwards it
   runs daily at 08:05 UTC, with a 14:35 UTC retry slot in case GitHub drops
   the morning run. GitHub pauses scheduled workflows after 60 days with
   no repository activity, so push something (or re-enable) if it goes quiet.
4. **Profile polish** (optional): add topics such as `quantitative-finance`,
   `volatility`, `heston`, `sabr`, `pybind11`, `cpp20`; pin the repository on
   your profile.
5. **Colab badge** (optional): once public, the notebooks open directly at
   `https://colab.research.google.com/github/<your-user>/vol-surface-hedging-engine/blob/main/notebooks/00_colab_build_and_verify.ipynb`.

## What is committed

Build output (`build/`, `*.so`), caches, zips and collected snapshots
(`data/snapshots/`) are ignored. Source, configs, the offline sample chain in
`data/sample/`, tests, benchmarks, executed notebooks and the evidence-pack
figures and results under `docs/` are committed, so the README renders with
real numbers and charts on GitHub.
