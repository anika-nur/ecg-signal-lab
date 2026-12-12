"""Download PTB-XL v1.0.3 and extract only its 100 Hz recordings."""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

import requests

URL = "https://physionet.org/content/ptb-xl/get-zip/1.0.3/"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=Path("data"))
    args = parser.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)
    archive = args.dest / "ptb-xl-1.0.3.zip"
    if not archive.exists():
        with requests.get(URL, stream=True, timeout=120) as response:
            response.raise_for_status()
            with archive.open("wb") as output:
                for chunk in response.iter_content(chunk_size=4 * 1024 * 1024):
                    output.write(chunk)
    with zipfile.ZipFile(archive) as zipped:
        names = [name for name in zipped.namelist() if "/records100/" in name or name.endswith(("/ptbxl_database.csv", "/scp_statements.csv", "/LICENSE.txt"))]
        for i, name in enumerate(names, start=1):
            zipped.extract(name, args.dest)
            if i % 10000 == 0:
                print(f"Extracted {i}/{len(names)} files", flush=True)
    print(f"Dataset ready at {args.dest}")


if __name__ == "__main__":
    main()
