"""HTTP service: audit a bin from item probabilities, and rank districts by risk."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .contamination import contamination_report
from .labels import BIN_PROFILES, MATERIALS

ARTIFACTS = Path("artifacts")
app = FastAPI(title="SortLine", version="0.1.0")


class ItemScores(BaseModel):
    probabilities: list[float] = Field(..., description="one probability per material, in MATERIALS order")


class AuditRequest(BaseModel):
    profile: str = "recycling_mixed"
    items: list[ItemScores]
    weights: list[float] | None = None


@lru_cache(maxsize=1)
def district_risk() -> pd.DataFrame:
    """Latest model scores per district, computed by scripts/train_risk.py."""
    path = ARTIFACTS / "district_risk.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "materials": MATERIALS, "profiles": sorted(BIN_PROFILES)}


@app.post("/audit")
def audit(req: AuditRequest) -> dict:
    if not req.items:
        raise HTTPException(status_code=422, detail="send at least one item")
    try:
        probs = [item.probabilities for item in req.items]
        return contamination_report(probs, req.profile, req.weights)
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/districts")
def districts(limit: int = 10) -> dict:
    try:
        df = district_risk()
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="risk scores not built yet; run scripts/train_risk.py")
    top = df.sort_values("risk", ascending=False).head(max(1, min(limit, 77)))
    return {
        "as_of": str(df["week"].max()),
        "districts": top[["community_board", "risk", "recent_weekly_complaints"]].to_dict(orient="records"),
    }


@app.get("/", response_class=HTMLResponse)
def dashboard() -> str:
    return (Path(__file__).parent / "static" / "index.html").read_text()
