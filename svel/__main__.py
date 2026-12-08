"""Module entry point for `python -m svel`."""

from __future__ import annotations

import sys

from svel.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
