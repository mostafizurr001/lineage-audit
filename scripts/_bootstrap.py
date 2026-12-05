"""Makes `import lineage_audit` work even if the package was not pip-installed (run from the project root)."""
import logging
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")


def fail(msg: str, code: int = 2) -> None:
    """Exit with a clear message (no stack trace) for user-fixable problems."""
    print(f"\nERROR: {msg}\n", file=sys.stderr)
    raise SystemExit(code)
