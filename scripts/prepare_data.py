"""Build a stratified train/val/test manifest from the extracted RealWaste tree."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pandas as pd

from sortline.labels import MATERIALS

RAW = Path("data/raw/realwaste-main/RealWaste")
OUT = Path("data/interim")
SEED = 20261207
SPLITS = {"train": 0.70, "val": 0.15, "test": 0.15}


def build(seed: int = SEED) -> pd.DataFrame:
    rows = []
    for material in MATERIALS:
        files = sorted((RAW / material).glob("*.jpg"))
        if not files:
            raise FileNotFoundError(f"no images for {material} under {RAW}")
        rng = random.Random(f"{seed}-{material}")
        files = list(files)
        rng.shuffle(files)
        n = len(files)
        n_train = int(round(n * SPLITS["train"]))
        n_val = int(round(n * SPLITS["val"]))
        for i, path in enumerate(files):
            split = "train" if i < n_train else ("val" if i < n_train + n_val else "test")
            rows.append({"path": str(path), "material": material, "split": split})
    df = pd.DataFrame(rows)
    return df


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = build()
    df.to_csv(OUT / "manifest.csv", index=False)
    summary = df.groupby(["material", "split"]).size().unstack(fill_value=0)
    summary.to_csv(OUT / "manifest_summary.csv")
    (OUT / "manifest_meta.json").write_text(
        json.dumps(
            {
                "seed": SEED,
                "total": int(len(df)),
                "splits": {k: int((df.split == k).sum()) for k in SPLITS},
                "note": "stratified per material; RealWaste filenames carry no capture-session id, so splits cannot be grouped by session",
            },
            indent=2,
        )
    )
    print(summary)
    print("total", len(df))


if __name__ == "__main__":
    main()
