"""Load the canonical NCPN version from the repo-root VERSION file."""

from __future__ import annotations

from pathlib import Path

_VERSION_FILE = Path(__file__).resolve().parents[1] / "VERSION"


def _parse_version_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return {"MAJOR": "0", "MINOR": "0", "VERSION": "0.0", "RELEASE_NAME": "unknown"}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip()
    return values


_META = _parse_version_file(_VERSION_FILE)

MAJOR = int(_META.get("MAJOR", "0"))
MINOR = int(_META.get("MINOR", "0"))
__version__ = _META.get("VERSION", f"{MAJOR}.{MINOR}")
RELEASE_NAME = _META.get("RELEASE_NAME", "unknown")
RELEASE_DATE = _META.get("RELEASE_DATE", "")


def version_string() -> str:
    """Human-readable version banner used in docs and eval headers."""
    extra = f" ({RELEASE_NAME})" if RELEASE_NAME else ""
    date = f", {RELEASE_DATE}" if RELEASE_DATE else ""
    return f"NCPN v{__version__}{extra}{date}"
