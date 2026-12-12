"""Daily Deribit snapshot collector (CLI wrapper; see ``snapshot_collector``).

    python -m volengine.data.collect_snapshots once                  # collect today's BTC chain
    python -m volengine.data.collect_snapshots once --currency BTC ETH \
        --out /content/drive/MyDrive/vse_snapshots
    python -m volengine.data.collect_snapshots daily --at 08:05      # keep running, collect daily
    python -m volengine.data.collect_snapshots list                  # what has been collected

Exit code 1 if any currency failed, so cron and CI can alert on it.
"""

from __future__ import annotations

from volengine.data.snapshot_collector import main

if __name__ == "__main__":
    raise SystemExit(main())
