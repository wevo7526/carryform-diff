"""Compatibility entry point for running from a source checkout."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
if __name__ == "__main__":
    from carryform_diff import main
    sys.exit(main())
else:
    from src.carryform_diff import *  # Re-export the public API for checkout users.
