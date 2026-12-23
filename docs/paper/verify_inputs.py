"""Verify the local study snapshot against paper_inputs.csv without reading ratings."""
import csv
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1] / "hsv_hgb_v2_classifier"
MANIFEST = HERE / "paper_inputs.csv"


def digest(path):
    # Git checkouts may convert LF to CRLF. Hash design text with LF endings.
    if path.suffix.lower() in {".csv", ".json", ".md", ".txt"}:
        return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify():
    with MANIFEST.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    errors = []
    for row in rows:
        path = BASE / row["file"]
        if not path.is_file():
            errors.append(f"missing {row['file']}")
        elif digest(path) != row["sha256"]:
            errors.append(f"changed {row['file']}")
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"Verified {len(rows)} paper inputs")


if __name__ == "__main__":
    verify()
