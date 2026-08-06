"""Download and unzip a MovieLens dataset into data/raw/.

Usage:
    python scripts/download_data.py                 # ml-latest-small (fast)
    python scripts/download_data.py --dataset ml-25m

MovieLens is released by GroupLens (https://grouplens.org/datasets/movielens/)
for research/education use.
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from recsys.config import DATA_RAW  # noqa: E402

URLS = {
    "ml-latest-small": "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip",
    "ml-25m": "https://files.grouplens.org/datasets/movielens/ml-25m.zip",
}


def _progress(block_num: int, block_size: int, total_size: int) -> None:
    if total_size <= 0:
        return
    downloaded = block_num * block_size
    pct = min(100, downloaded * 100 // total_size)
    print(f"\r  downloading... {pct:3d}%", end="", flush=True)


def download(dataset: str) -> None:
    if dataset not in URLS:
        raise SystemExit(f"Unknown dataset '{dataset}'. Choose from: {list(URLS)}")

    DATA_RAW.mkdir(parents=True, exist_ok=True)
    zip_path = DATA_RAW / f"{dataset}.zip"
    target_dir = DATA_RAW / dataset

    if target_dir.exists():
        print(f"[skip] {target_dir} already exists.")
        return

    print(f"[download] {dataset} -> {zip_path}")
    urllib.request.urlretrieve(URLS[dataset], zip_path, _progress)
    print()

    print(f"[unzip] -> {DATA_RAW}")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(DATA_RAW)

    zip_path.unlink()
    print(f"[done] data available at {target_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="ml-latest-small", choices=list(URLS))
    args = parser.parse_args()
    download(args.dataset)
