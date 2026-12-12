"""Run from a local checkout without requiring editable installation."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from spyvol.__main__ import main

if __name__ == "__main__":
    main()
