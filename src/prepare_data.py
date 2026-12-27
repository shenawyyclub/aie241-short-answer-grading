"""Restore the exact three splits without executing a notebook or fitting a model."""
from hashlib import sha256
from urllib.request import urlopen

import pandas as pd

from .final_evaluation import LOCK, ROOT, check_partitions

REVISION = "dac06732b42d01a5169f543f6d272f1476cced3e"
URL = f"https://huggingface.co/datasets/nkazi/MohlerASAG/resolve/{REVISION}/data/raw-oe-00001.parquet"
DIGEST = "6b120a31aac6eb69e5922b954f8dfc27846177394b8d8e6a7590b5741b19cc7c"


def get_source(path):
    if path.exists():
        raw = path.read_bytes()
    else:
        with urlopen(URL, timeout=60) as response:
            raw = response.read()
    if sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Dataset checksum mismatch. Check the revision and local raw.parquet.")
    if not path.exists():
        path.write_bytes(raw)
    return pd.read_parquet(path)


def main():
    data = ROOT / "data"
    data.mkdir(exist_ok=True)
    manifest = ROOT / "reports/splits.csv"
    if sha256(manifest.read_text(encoding="utf-8").encode()).hexdigest() != LOCK["splits_sha256"]:
        raise ValueError("The split manifest differs from the frozen evaluation.")
    frame = get_source(data / "raw.parquet")
    split = pd.read_csv(manifest)
    # Preserve the raw row order used by the notebook.
    parts = {name: frame.loc[frame.id.isin(split.loc[split.split == name, "id"])]
             for name in LOCK["n"]}
    check_partitions(parts, split)
    for name, part in parts.items():
        part.to_csv(data / f"{name}.csv", index=False)
        print(f"{name}: {len(part)} answers")
    print("Dataset and split checks passed.")


if __name__ == "__main__":
    main()
