"""``python -m k2mcp`` (or ``python k2mcp/__main__.py``): serve MCP over stdio."""

import sys
from pathlib import Path

# Run by file path from another directory, the repository root is not on
# sys.path and `import core` would fail.
_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from k2mcp.server import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
