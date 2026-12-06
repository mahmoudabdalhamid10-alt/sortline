"""Score contamination estimation on synthetic bins built from held-out photos.

Each bin is a random draw of items from the test split, so its true
contamination is known from the labels. Three estimators are compared:
  - oracle labels (upper bound)
  - model probabilities through contamination_rate (our method)
  - argmax labels treated as certain (naive method)
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np

from sortline.contamination import contamination_rate
from sortline.labels import BIN_PROFILES, MATERIALS

ARTIFACTS = Path("artifacts")
BINS = 400
ITEMS_PER_BIN = (6, 16)
SEED = 7


def main() -> None:
    probs = np.load(ARTIFACTS / "test_probs.npy")
    labels = np.load(ARTIFACTS / "test_labels.npy", allow_pickle=True)
    classes = json.loads((ARTIFACTS / "classes.json").read_text())
    order = [classes.index(m) for m in MATERIALS]
    probs = probs[:, order]
    rng = random.Random(SEED)

    truth, ours, naive = [], [], []
    for _ in range(BINS):
        n = rng.randint(*ITEMS_PER_BIN)
        idx = [rng.randrange(len(labels)) for _ in range(n)]
        onehot = np.zeros((n, len(MATERIALS)))
        for row, i in enumerate(idx):
            onehot[row, MATERIALS.index(labels[i])] = 1.0
        truth.append(contamination_rate(onehot, "recycling_mixed"))
        ours.append(contamination_rate(probs[idx], "recycling_mixed"))
        argmax = np.zeros_like(onehot)
        argmax[np.arange(n), probs[idx].argmax(axis=1)] = 1.0
        naive.append(contamination_rate(argmax, "recycling_mixed"))

    truth = np.array(truth)
    out = {"bins": BINS, "items_per_bin": list(ITEMS_PER_BIN), "profile": "recycling_mixed"}
    for name, est in (("model_probabilities", np.array(ours)), ("argmax_certain", np.array(naive))):
        out[name] = {
            "mae": float(np.abs(est - truth).mean()),
            "rmse": float(np.sqrt(((est - truth) ** 2).mean())),
            "bias": float((est - truth).mean()),
            "correlation": float(np.corrcoef(est, truth)[0, 1]),
        }
    out["mean_true_contamination"] = float(truth.mean())
    out["profiles_available"] = sorted(BIN_PROFILES)
    (ARTIFACTS / "bin_metrics.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
