"""Entry point for ``python -m lamp``."""

import sys

from .run_lamp import main

if __name__ == "__main__":
    sys.exit(main())
