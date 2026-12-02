"""Compatibility entry point for the complete offline pipeline."""
import sys

from pipeline import main


if __name__ == "__main__":
    sys.argv[1:1] = ["run"]
    raise SystemExit(main())
