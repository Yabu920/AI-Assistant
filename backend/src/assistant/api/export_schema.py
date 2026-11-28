"""Export public OpenAPI without starting Docker or reading private runtime state."""

import json
from pathlib import Path
import sys

from .app import create_app
from .settings import Settings


if __name__ == "__main__":
    output = Path(sys.argv[1])
    output.write_text(json.dumps(create_app(Settings()).openapi(), indent=2) + "\n", encoding="utf-8")
