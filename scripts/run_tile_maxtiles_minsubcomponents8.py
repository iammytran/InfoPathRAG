#!/usr/bin/env python3
"""Run estimated-component tile variants for min_subcomponents=8."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import run_tile_maxtiles


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    run_tile_maxtiles.main(
        [
            "--min-subcomponents",
            "8",
            "--max-tiles",
            "2",
            "4",
            "6",
            "8",
            "10",
        ]
    )


if __name__ == "__main__":
    main()
