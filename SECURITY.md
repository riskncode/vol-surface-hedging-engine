# Security policy

This is a research codebase: it uses only Deribit's public, unauthenticated market-data
endpoints, holds no API keys and places no orders.

If you find a vulnerability (for example in how downloaded snapshots are parsed), please report
it privately through GitHub's **Security -> Report a vulnerability** form on this repository rather
than in a public issue. Reports are acknowledged within a week.

Never commit credentials. The collector does not need any, and `.gitignore` excludes local
snapshot stores (`data/snapshots/`).
