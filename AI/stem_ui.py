from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ai.interfaces.web.stem_flask_app import app, main

__all__ = ["app", "main"]

if __name__ == "__main__":
    main()
