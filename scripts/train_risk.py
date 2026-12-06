"""District-level contamination risk model with a rolling-origin backtest.

Target: which community districts will report more waste complaints next week
than their own recent baseline. The evaluation asks the operational question -
if an inspector can visit K districts, how many true problem districts does the
ranking catch - and compares the model against random choice and against last
week's ranking.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

RAW = Path("data/raw/nyc311_waste_daily.csv")
ARTIFACTS = Path("artifacts")
TOP_K = 10
LOOKBACK = 8  # weeks of history used as features


def load_weekly() -> pd.DataFrame:
    df = pd.read_csv(RAW, parse_dates=["day"])
    # "Unspecified <borough>" rows are geocoding fallbacks, not real districts
    df = df[~df["community_board"].str.startswith("Unspecified")]
    df["week"] = df["day"].dt.to_period("W-SUN").dt.start_time
    weekly = df.groupby(["community_board", "week"], as_index=False)["n"].sum()
    return weekly


def add_features(weekly: pd.DataFrame) -> pd.DataFrame:
    weekly = weekly.sort_values(["community_board", "week"]).copy()
    g = weekly.groupby("community_board")["n"]
    for lag in range(1, LOOKBACK + 1):
        weekly[f"lag_{lag}"] = g.shift(lag)
    weekly["roll_mean_4"] = g.shift(1).rolling(4).mean().reset_index(level=0, drop=True)
    weekly["roll_std_4"] = g.shift(1).rolling(4).std().reset_index(level=0, drop=True)
    weekly["trend"] = weekly["lag_1"] - weekly["lag_4"]
    weekly["log_lag_1"] = np.log1p(weekly["lag_1"])
    weekly["month"] = pd.to_datetime(weekly["week"]).dt.month
    weekly["month_sin"] = np.sin(2 * np.pi * weekly["month"] / 12)
    weekly["month_cos"] = np.cos(2 * np.pi * weekly["month"] / 12)
    weekly["borough"] = weekly["community_board"].str.split().str[-1]
    borough_week = weekly.groupby(["borough", "week"])["n"].transform("sum")
    weekly["borough_share"] = weekly["n"] / borough_week.replace(0, np.nan)
    weekly["district_code"] = weekly["community_board"].astype("category").cat.codes
    # label: next week above this district's own trailing median
    weekly["next_n"] = g.shift(-1)
    weekly["threshold"] = g.shift(1).rolling(12).median().reset_index(level=0, drop=True)
    weekly["target"] = (weekly["next_n"] > weekly["threshold"]).astype(float)
    return weekly


def backtest(weekly: pd.DataFrame) -> dict:
    feats = [
        c
        for c in weekly.columns
        if c.startswith(("lag_", "roll_", "trend", "log_", "month_", "borough_share"))
    ] + ["district_code"]
    data = weekly.dropna(subset=feats + ["target"]).copy()
    weeks = sorted(data["week"].unique())
    results = []
    for cut in weeks[-40:-1]:  # last 16 weeks, train on everything before each cut
        train = data[data["week"] < cut]
        test = data[data["week"] == cut]
        if len(train) < 200 or len(test) < 20:
            continue
        model = HistGradientBoostingClassifier(
            max_iter=400,
            learning_rate=0.05,
            random_state=7,
            categorical_features=[feats.index("district_code")],
        )
        model.fit(train[feats], train["target"].astype(int))
        proba = model.predict_proba(test[feats])[:, 1]
        y = test["target"].to_numpy()
        k = min(TOP_K, len(test))
        top = np.argsort(proba)[::-1][:k]
        last_week = np.argsort(test["lag_1"].to_numpy())[::-1][:k]
        rng = np.random.default_rng(0)
        rand = rng.choice(len(test), size=k, replace=False)
        results.append(
            {
                "week": str(pd.Timestamp(cut).date()),
                "n_districts": int(len(test)),
                "positive_rate": float(y.mean()),
                "precision_at_k_model": float(y[top].mean()),
                "precision_at_k_lastweek": float(y[last_week].mean()),
                "precision_at_k_random": float(y[rand].mean()),
                "roc_auc": float(roc_auc_score(y, proba)) if len(set(y)) > 1 else None,
                "average_precision": float(average_precision_score(y, proba)) if len(set(y)) > 1 else None,
            }
        )
    frame = pd.DataFrame(results)
    summary = {
        "weeks_evaluated": int(len(frame)),
        "top_k": TOP_K,
        "precision_at_k": {
            "model": float(frame["precision_at_k_model"].mean()),
            "last_week_ranking": float(frame["precision_at_k_lastweek"].mean()),
            "random": float(frame["precision_at_k_random"].mean()),
        },
        "mean_roc_auc": float(frame["roc_auc"].dropna().mean()) if frame["roc_auc"].notna().any() else None,
        "mean_average_precision": float(frame["average_precision"].dropna().mean()),
        "per_week": results,
    }
    return summary


def score_next_week(weekly: pd.DataFrame) -> pd.DataFrame:
    """Fit on all complete weeks and score the most recent one, for the service."""
    feats = [
        c
        for c in weekly.columns
        if c.startswith(("lag_", "roll_", "trend", "log_", "month_", "borough_share"))
    ] + ["district_code"]
    data = weekly.dropna(subset=feats + ["target"]).copy()
    latest_week = data["week"].max()
    train = data[data["week"] < latest_week]
    current = data[data["week"] == latest_week].copy()
    model = HistGradientBoostingClassifier(
        max_iter=400,
        learning_rate=0.05,
        random_state=7,
        categorical_features=[feats.index("district_code")],
    )
    model.fit(train[feats], train["target"].astype(int))
    current["risk"] = model.predict_proba(current[feats])[:, 1]
    current["recent_weekly_complaints"] = current["lag_1"]
    current["week"] = current["week"].dt.strftime("%Y-%m-%d")
    return current[["week", "community_board", "risk", "recent_weekly_complaints"]].sort_values(
        "risk", ascending=False
    )


def main() -> None:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    weekly = add_features(load_weekly())
    score_next_week(weekly).to_csv(ARTIFACTS / "district_risk.csv", index=False)
    summary = backtest(weekly)
    (ARTIFACTS / "risk_metrics.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "per_week"}, indent=2))


if __name__ == "__main__":
    main()
