"""Module entrypoint for `python -m reviewbench`."""

from __future__ import annotations

import sys

from reviewbench.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
