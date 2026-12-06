# SortLine

Contamination audit for recycling streams. One photo of a bin or tipping load goes
in; a contamination rate, the materials responsible for it, and a ranked list of
districts worth inspecting come out.

Built for Arbiter Hacks V1, Theme track (Rethinking Waste).

![SortLine dashboard](docs/dashboard.png)

## What it does

Two models, two jobs.

1. **Item classification.** A frozen MobileNetV3-Small backbone (ImageNet weights)
   plus a trained logistic-regression head classifies each visible item into nine
   RealWaste material classes. Trains on CPU in about 75 seconds, so nothing here
   waits on a GPU queue.
2. **Contamination estimate.** The per-item class distribution is combined with a
   bin profile - what that stream is allowed to accept - to produce the expected
   share of the load that is contamination, by count or by weight, together with
   the materials driving it. Carrying the full distribution rather than the top
   label is measurably better (below).
3. **District risk.** A gradient-boosted model on NYC 311 waste complaints ranks
   community districts by the chance that next week runs above their own recent
   baseline, so a limited number of inspections goes where the evidence points.

## Results

Item classification, held-out test split (713 photos):

| model | accuracy | macro-F1 |
| --- | --- | --- |
| majority class (Plastic) | 0.194 | - |
| frozen backbone + linear head | **0.814** | **0.813** |

Per-class recall on test: Cardboard 0.884, Food Organics 0.820, Glass 0.825,
Metal 0.807, Miscellaneous Trash 0.707, Paper 0.827, Plastic 0.790,
Textile Trash 0.723, Vegetation 0.955.

Contamination on 400 synthetic bins of 6-16 held-out photos (mean true
contamination 0.342, mixed-recycling profile):

| estimator | MAE | RMSE | correlation with truth |
| --- | --- | --- | --- |
| model probabilities (this repo) | **0.047** | **0.066** | **0.902** |
| argmax treated as certain | 0.049 | 0.077 | 0.869 |

District risk, rolling-origin backtest over the last 39 weeks, top-10 districts
per week:

| ranking | precision@10 |
| --- | --- |
| model | **0.610** |
| last week's complaint volume | 0.541 |
| random | 0.456 |

ROC AUC 0.650, average precision 0.645.

## Honest limits

- **Session leakage risk.** RealWaste filenames carry no capture-session id, so the
  train/val/test split is stratified by class but cannot be grouped by session.
  Photos from one session may land in different splits, which likely makes the
  accuracy figures optimistic. Reported rather than papered over.
- **Synthetic bins.** Contamination accuracy is measured on bins composed from
  single-item photos, not on photographs of real bins. Real loads have occlusion,
  bags and lighting the synthetic evaluation does not.
- **Weak district signal.** AUC 0.650 is modest. The ranker beats both baselines,
  but it is a screening aid, not a forecast. Next steps: complaint-type mix per
  district, a stricter target, borough spillover lags.
- **No vessel-side or scale data.** Contamination is estimated by item count
  unless weights are supplied.

## Layout

```
src/sortline/          contamination maths, labels, FastAPI service, dashboard
scripts/prepare_data.py  build the stratified manifest from the RealWaste tree
scripts/train_head.py    extract frozen features, fit the head, write metrics
scripts/evaluate_bins.py score contamination on synthetic held-out bins
scripts/fetch_311.py     pull NYC 311 waste complaints by district-day
scripts/train_risk.py    district risk model, backtest, next-week scores
tests/                  metric and service tests
artifacts/              metrics, cached features, model head, dashboard screenshot
```

## Run it

```bash
python -m pip install -r requirements.txt
export PYTHONPATH=src

# data
# RealWaste: https://archive.ics.uci.edu/dataset/908/realwaste -> data/raw/realwaste-main/
python scripts/prepare_data.py
python scripts/train_head.py
python scripts/evaluate_bins.py
python scripts/fetch_311.py        # cached per year under data/raw/
python scripts/train_risk.py

# service and dashboard
python -m uvicorn sortline.service:app --port 8000
```

```bash
python -m pytest -q tests
```

## API

`POST /audit`

```json
{"profile": "recycling_mixed",
 "items": [{"probabilities": [0.02,0.01,0.03,0.88,0.01,0.01,0.03,0.00,0.01]}]}
```

Material order: Cardboard, Food Organics, Glass, Metal, Miscellaneous Trash,
Paper, Plastic, Textile Trash, Vegetation. Profiles: `recycling_mixed`,
`organics`, `landfill`.

`GET /districts?limit=10` returns the current ranked districts with their recent
weekly complaint volume.

## Data

- RealWaste (Single, Iranmanesh, Raad, 2023), UCI ML Repository, 4,752 photos,
  9 classes. CC BY 4.0.
- NYC 311 Service Requests (erm2-nwe9), NYC Open Data, public domain.
