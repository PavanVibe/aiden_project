from __future__ import annotations

import io
import zipfile
from pathlib import Path

import httpx

KAGGLE_DATASET_URL = (
    "https://www.kaggle.com/api/v1/datasets/download/"
    "itachi9604/disease-symptom-description-dataset"
)
DEFAULT_KAGGLE_DIR = Path(__file__).resolve().parent.parent / "data" / "kaggle"


def download_kaggle_dataset(dest_dir: Path = DEFAULT_KAGGLE_DIR) -> list[Path]:
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    response = httpx.get(KAGGLE_DATASET_URL, follow_redirects=True, timeout=30.0)
    response.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        archive.extractall(dest_dir)
    return sorted(dest_dir.glob("*.csv"))


if __name__ == "__main__":
    files = download_kaggle_dataset()
    print("Downloaded Kaggle files:", [f.name for f in files])
