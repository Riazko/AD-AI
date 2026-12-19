"""Download public Filament Challenge data. No extraction or account required."""

import argparse
import hashlib
import shutil
import time
from http.client import IncompleteRead
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

from dataset import SYNTH, REAL, load_split


def digest(path, algorithm):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def fetch(record, path, checksum, algorithm="sha256"):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and digest(path, algorithm) == checksum:
        return
    temp = path.with_suffix(path.suffix + ".part")
    url = f"https://zenodo.org/api/records/{record}/files/{path.name}/content"
    for attempt in range(4):
        try:
            with urlopen(url, timeout=60) as response, temp.open("wb") as stream:
                shutil.copyfileobj(response, stream)
            if digest(temp, algorithm) != checksum:
                raise ValueError(f"Checksum mismatch: {path.name}")
            temp.replace(path)
            print(f"OK {path.name} ({path.stat().st_size:,} bytes)", flush=True)
            return
        except (URLError, TimeoutError, ConnectionError, IncompleteRead, ValueError) as err:
            if attempt == 3:
                raise
            pause = 2 ** (attempt + 1)
            if isinstance(err, HTTPError) and err.code == 429:
                pause = int(err.headers.get("Retry-After", "65"))
            print(f"{path.name}: {err}. Retry in {pause}s", flush=True)
            time.sleep(pause)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subset", default="pilot", choices=("pilot", "dev", "all"))
    args = parser.parse_args()
    manifest = SYNTH / "SHA256SUMS.txt"
    fetch(24190760, manifest, "6a57bcffcab1662253636ea9ed4d65a19071b6f46b2ee5601fb0568b57384562")
    checksums = {}
    for line in manifest.read_text(encoding="utf-8-sig").splitlines():
        sha, filename = line.split()
        checksums[filename.lstrip("*")] = sha
    for name in ("index.csv", "CONTENTS.csv", "README.md", "dataset.yaml"):
        fetch(24190760, SYNTH / name, checksums[name])
    rows = load_split()
    fetch(21991618, REAL, "f783377c3bc4d2e25ef3bdf8bd9a7ddc", "md5")
    if args.subset == "pilot":
        selected = [r for r in rows if r["pilot"] == "1"]
    elif args.subset == "dev":
        selected = [r for r in rows if r["split"] == "dev"]
    else:
        selected = rows
    for row in sorted(selected, key=lambda r: r["pilot"] != "1"):
        name = row["id"] + ".zip"
        fetch(24190760, SYNTH / name, checksums[name])
    print(f"Verified {len(selected)} synthetic archives (SHA-256) and real TIFF (Zenodo MD5).")


if __name__ == "__main__":
    main()
