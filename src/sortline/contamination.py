"""Contamination maths for a photographed bin or tipping load.

The vision model returns a probability distribution over materials for every
item it sees. Contamination is computed on those distributions rather than on
the single most likely label, so an item the model is genuinely unsure about
contributes in proportion to its uncertainty instead of being rounded to a
class and overstated.
"""

from __future__ import annotations

from typing import Iterable, Mapping, Sequence

import numpy as np

from .labels import BIN_PROFILES, MATERIALS

_TOL = 1e-6


def _as_matrix(class_probs: Sequence[Sequence[float]]) -> np.ndarray:
    arr = np.asarray(class_probs, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2:
        raise ValueError(f"expected a 2-D array of class probabilities, got shape {arr.shape}")
    if arr.shape[1] != len(MATERIALS):
        raise ValueError(f"expected {len(MATERIALS)} material columns, got {arr.shape[1]}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("class probabilities contain non-finite values")
    if np.any(arr < -_TOL):
        raise ValueError("class probabilities must be non-negative")
    row_sums = arr.sum(axis=1)
    if np.any(np.abs(row_sums - 1.0) > 1e-3):
        raise ValueError("each row of class probabilities must sum to 1")
    return arr / row_sums[:, None]


def _rejected_mask(profile: str | Mapping[str, object]) -> np.ndarray:
    if isinstance(profile, str):
        if profile not in BIN_PROFILES:
            raise KeyError(f"unknown bin profile {profile!r}; known: {sorted(BIN_PROFILES)}")
        accept = BIN_PROFILES[profile]["accept"]
    else:
        accept = profile["accept"]
    unknown = set(accept) - set(MATERIALS)
    if unknown:
        raise ValueError(f"bin profile accepts unknown materials: {sorted(unknown)}")
    return np.array([m not in accept for m in MATERIALS], dtype=bool)


def _as_weights(weights: Iterable[float] | None, n_items: int) -> np.ndarray:
    if weights is None:
        return np.ones(n_items)
    w = np.asarray(list(weights), dtype=float)
    if w.shape != (n_items,):
        raise ValueError(f"expected {n_items} weights, got {w.shape}")
    if np.any(w < 0) or not np.all(np.isfinite(w)):
        raise ValueError("weights must be finite and non-negative")
    if w.sum() <= 0:
        raise ValueError("weights must not sum to zero")
    return w


def item_evidence(
    class_probs: Sequence[Sequence[float]],
    profile: str | Mapping[str, object],
) -> np.ndarray:
    """Probability mass each item puts on materials the stream rejects."""
    probs = _as_matrix(class_probs)
    return probs @ _rejected_mask(profile).astype(float)


def contamination_rate(
    class_probs: Sequence[Sequence[float]],
    profile: str | Mapping[str, object] = "recycling_mixed",
    weights: Iterable[float] | None = None,
) -> float:
    """Expected share of the load, by count or by weight, that is contamination."""
    probs = _as_matrix(class_probs)
    w = _as_weights(weights, probs.shape[0])
    return float(np.dot(w, probs @ _rejected_mask(profile).astype(float)) / w.sum())


def contamination_report(
    class_probs: Sequence[Sequence[float]],
    profile: str | Mapping[str, object] = "recycling_mixed",
    weights: Iterable[float] | None = None,
    top_k: int = 3,
) -> dict:
    """Rate plus the items and materials responsible for it."""
    probs = _as_matrix(class_probs)
    rejected = _rejected_mask(profile)
    evidence = probs @ rejected.astype(float)
    w = _as_weights(weights, probs.shape[0])
    rate = float(np.dot(w, evidence) / w.sum())

    driver_mass = (probs * rejected.astype(float)).sum(axis=0)
    order = np.argsort(driver_mass)[::-1][:top_k]
    drivers = [
        {"material": MATERIALS[i], "mass": float(driver_mass[i])}
        for i in order
        if driver_mass[i] > 0
    ]
    flagged = [
        {
            "item": int(i),
            "contamination_probability": float(evidence[i]),
            "likely_material": MATERIALS[int(np.argmax(probs[i]))],
        }
        for i in np.argsort(evidence)[::-1][:top_k]
        if evidence[i] > 0
    ]
    return {
        "profile": profile if isinstance(profile, str) else "custom",
        "items": int(probs.shape[0]),
        "contamination_rate": rate,
        "contamination_flagged_share": float((evidence > 0.5).mean()),
        "drivers": drivers,
        "flagged_items": flagged,
    }
