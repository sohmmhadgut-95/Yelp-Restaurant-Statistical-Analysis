"""Support running the package via ``python -m yelp_analysis``."""

from __future__ import annotations

from yelp_analysis.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
