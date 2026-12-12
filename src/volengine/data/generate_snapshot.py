"""Build (or fetch) the frozen option-chain snapshot used by CI and the notebooks.

    python -m volengine.data.generate_snapshot                 # offline, configured seed
    python -m volengine.data.generate_snapshot --source live   # Deribit public API
    python -m volengine.data.generate_snapshot --seed 1 --out /tmp/chain.parquet

The offline build is deterministic: the same seed always yields the same
quotes, so ``data/sample/deribit_btc_2026_snapshot.parquet`` can be
regenerated bit-for-bit in content on any machine.
"""

from __future__ import annotations

from volengine.data.deribit_client import main

if __name__ == "__main__":
    raise SystemExit(main())
