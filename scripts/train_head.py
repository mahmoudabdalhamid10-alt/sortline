"""Frozen-backbone vision baseline: ImageNet features + a linear head.

Runs on CPU in minutes, so nothing here depends on a GPU queue. Writes
artifacts/metrics.json with accuracy, macro-F1 and per-class recall against a
majority-class baseline, plus the confusion matrix.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from torchvision import transforms
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from sortline.labels import MATERIALS

MANIFEST = Path("data/interim/manifest.csv")
ARTIFACTS = Path("artifacts")
BATCH = 32
IMG = 224


def load_backbone():
    weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1
    model = mobilenet_v3_small(weights=weights)
    model.classifier = torch.nn.Identity()  # 576-d pooled features
    model.eval()
    return model, weights.transforms()


def extract(df: pd.DataFrame, model, tf) -> np.ndarray:
    feats = []
    with torch.inference_mode():
        for start in range(0, len(df), BATCH):
            chunk = df.iloc[start : start + BATCH]
            batch = torch.stack(
                [tf(Image.open(p).convert("RGB")) for p in chunk["path"]]
            )
            feats.append(model(batch).numpy())
    return np.concatenate(feats)


def cached(split: str, df: pd.DataFrame, model, tf) -> np.ndarray:
    """Extract once per split; a rerun reuses the cache instead of recomputing."""
    path = ARTIFACTS / f"feat_{split}.npy"
    if path.exists():
        feats = np.load(path)
        if feats.shape[0] == len(df):
            return feats
    feats = extract(df.reset_index(drop=True), model, tf)
    np.save(path, feats)
    return feats


def main() -> None:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(MANIFEST)
    model, tf = load_backbone()

    X = {split: cached(split, df[df.split == split], model, tf) for split in ("train", "val", "test")}
    y = {split: df[df.split == split]["material"].to_numpy() for split in ("train", "val", "test")}

    clf = LogisticRegression(max_iter=2000, C=1.0, multi_class="multinomial")
    clf.fit(X["train"], y["train"])

    metrics = {"model": "mobilenet_v3_small frozen + logistic regression", "classes": MATERIALS}
    for split in ("val", "test"):
        probs = clf.predict_proba(X[split])
        pred = clf.classes_[probs.argmax(axis=1)]
        metrics[split] = {
            "n": int(len(pred)),
            "accuracy": float(accuracy_score(y[split], pred)),
            "macro_f1": float(f1_score(y[split], pred, average="macro")),
            "per_class_recall": {
                c: float(r) for c, r in zip(clf.classes_, recall_score(y[split], pred, average=None, labels=clf.classes_))
            },
        }
        if split == "test":
            cm = confusion_matrix(y[split], pred, labels=list(clf.classes_))
            metrics["test"]["confusion_matrix"] = cm.tolist()
            np.save(ARTIFACTS / "test_probs.npy", probs)
            np.save(ARTIFACTS / "test_labels.npy", y[split])
            (ARTIFACTS / "classes.json").write_text(json.dumps(list(clf.classes_)))

    import joblib

    joblib.dump({"model": clf, "classes": list(clf.classes_)}, ARTIFACTS / "head.joblib")

    majority = pd.Series(y["train"]).mode()[0]
    metrics["baseline_majority_class"] = {
        "class": majority,
        "test_accuracy": float(accuracy_score(y["test"], [majority] * len(y["test"]))),
    }
    (ARTIFACTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps({k: metrics[k] for k in ("val", "test", "baseline_majority_class")}, indent=2)[:1500])


if __name__ == "__main__":
    main()
