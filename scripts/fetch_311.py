"""Pull waste-related NYC 311 complaints aggregated by community district and day.

Uses the public Socrata API (no key needed, rate-limited) and stores one CSV so
the risk model never refetches.
"""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import requests

URL = "https://data.cityofnewyork.us/resource/erm2-nwe9.json"
OUT = Path("data/raw/nyc311_waste_daily.csv")
TYPES = [
    "Illegal Dumping",
    "Missed Collection (All Materials)",
    "Dirty Condition",
    "Overflowing Litter Baskets",
    "Commercial Disposal Complaint",
    "Residential Disposal Complaint",
    "Recycling Enforcement",
]
PAGE = 50_000


def fetch_year(year: int, session: requests.Session) -> list[dict]:
    quoted = ",".join(f"'{t}'" for t in TYPES)
    params = {
        "$select": "community_board, date_trunc_ymd(created_date) AS day, complaint_type, count(*) AS n",
        "$where": (
            f"complaint_type in({quoted}) AND community_board IS NOT NULL "
            f"AND created_date >= '{year}-01-01T00:00:00' AND created_date < '{year + 1}-01-01T00:00:00'"
        ),
        "$group": "community_board, day, complaint_type",
        "$order": "day ASC",
        "$limit": PAGE,
    }
    for attempt in range(3):
        try:
            r = session.get(URL, params=params, timeout=90)
            if r.status_code == 200:
                return r.json()
            time.sleep(2 * (attempt + 1))
        except requests.RequestException:
            time.sleep(3 * (attempt + 1))
    r.raise_for_status()
    return []


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    parts: list[pd.DataFrame] = []
    for year in range(2018, 2027):
        year_path = OUT.parent / f"nyc311_waste_daily_{year}.csv"
        if year_path.exists():
            part = pd.read_csv(year_path, parse_dates=["day"])
            print(f"{year}: cached {len(part)} rows", flush=True)
            parts.append(part)
            continue
        chunk = fetch_year(year, session)
        print(f"{year}: {len(chunk)} rows", flush=True)
        if not chunk:
            year_path.write_text("community_board,day,complaint_type,n\n")
            continue
        part = pd.DataFrame(chunk)
        part["n"] = part["n"].astype(int)
        part["day"] = pd.to_datetime(part["day"]).dt.normalize()
        part = part.groupby(["community_board", "day", "complaint_type"], as_index=False)["n"].sum()
        part.to_csv(year_path, index=False)
        parts.append(part)
    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if len(df):
        df = df.groupby(["community_board", "day", "complaint_type"], as_index=False)["n"].sum()
        df.to_csv(OUT, index=False)
        print(f"wrote {len(df)} rows -> {OUT}")
        print("date range", df["day"].min().date(), df["day"].max().date())
        print("districts", df["community_board"].nunique(), "types", df["complaint_type"].nunique())


if __name__ == "__main__":
    main()
