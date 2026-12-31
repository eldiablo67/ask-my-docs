"""Entry point so `python -m askmydocs` works."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
