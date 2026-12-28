"""Download the delivery records used here and check their SHA-256.

    python scripts/download_data.py            Yantai and Jilin (17 MB)
    python scripts/download_data.py --tracks   also the courier tracks used for the road factor (160 MB)
Files go to data/raw/, which is not part of the repository. Terms: docs/sources.md.
"""
from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def fetch(url: str, path: Path) -> None:
    part = path.with_suffix(path.suffix + ".part")
    with urllib.request.urlopen(url, timeout=60) as r, part.open("wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    part.replace(path)


def main() -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    listed = json.loads((ROOT / "data" / "SHA256SUMS.json").read_text(encoding="utf-8"))
    for name, item in listed.items():
        if item.get("optional") and "--tracks" not in sys.argv:
            continue
        path = RAW / name
        if not path.exists():
            print("downloading", name, flush=True)
            fetch(item["url"], path)
        if sha256(path) != item["sha256"]:
            print("wrong SHA-256, delete the file and try again:", path)
            return 1
        print("ok", name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
