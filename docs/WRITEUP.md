# SortLine - contamination audit for recycling streams

## The problem

Recycling loads get rejected for contamination. One greasy pizza box, a bag of
food waste or a bundle of textiles can push a whole truckload past a facility's
threshold, and the load is then landfilled: the city pays disposal costs twice and
the recyclable material is lost. Inspectors cannot open every bin, and the crews
that could flag a bad load have no instrument beyond a glance.

SortLine turns a phone photo of a bin or a tipping load into a contamination
figure with the materials responsible for it, and ranks districts by where the
next bad load is most likely to come from, so a small inspection budget goes where
the evidence points.

## What it does

- **Audit a load.** Photograph a bin. Each visible item is classified into one of
  nine material classes (cardboard, food organics, glass, metal, miscellaneous
  trash, paper, plastic, textile, vegetation). The item distributions are combined
  with the receiving stream's accepted materials to give the expected share of the
  load that is contamination, the items individually above 50% contamination, and
  the materials driving the number.
- **Rank districts.** A gradient-boosted model on NYC 311 waste complaints ranks
  community districts by the chance next week runs above their own recent
  baseline, so inspectors visit the top of a list instead of choosing at random.
- **Explain itself.** Every number comes with its evidence: per-item
  contamination probability, driver materials, and the district's recent volume.

## How it was built

Vision: a frozen MobileNetV3-Small backbone with ImageNet weights, features
extracted once and cached, plus a multinomial logistic-regression head. Training
the head takes about 75 seconds on a single CPU core, which matters because the
whole point is a tool a city can retrain on its own waste stream without a GPU.

Contamination maths: instead of taking the top label and calling it certain, the
estimator carries the full class distribution, so an item the model is unsure
about contributes in proportion to its uncertainty. On held-out data that is a
measurably better estimate, not a cosmetic difference.

District risk: weekly complaint counts per district from NYC 311, features from
eight weekly lags plus rolling mean and standard deviation, trend, district
identity, borough share and month seasonality, scored with a rolling-origin
backtest so every prediction is made from data that existed at the time.

Service: FastAPI with two endpoints and a single-page dashboard, 13 tests, and a
reproduction path from raw data to metrics in six scripts.

## Results

Item classification, 713 held-out photos:

| model | accuracy | macro-F1 |
| --- | --- | --- |
| majority class | 0.194 | - |
| frozen backbone + linear head | 0.814 | 0.813 |

Contamination on 400 synthetic bins of 6-16 held-out photos, mean true
contamination 0.342:

| estimator | MAE | RMSE | correlation |
| --- | --- | --- | --- |
| model probabilities | 0.047 | 0.066 | 0.902 |
| argmax as certain | 0.049 | 0.077 | 0.869 |

District risk, 39 backtested weeks, top-10 districts per week:

| ranking | precision@10 |
| --- | --- |
| model | 0.610 |
| last week's volume | 0.541 |
| random | 0.456 |

ROC AUC 0.650, average precision 0.645.

## What it does not do yet

- The RealWaste filenames carry no capture-session id, so splits are stratified by
  class but cannot be grouped by session. Photos from one session can land in
  different splits, which likely makes the accuracy figures optimistic.
- Contamination accuracy is measured on bins composed from single-item photos, not
  on photographs of real mixed loads with occlusion, bags and poor light.
- The district model's AUC of 0.650 is modest. It beats both baselines but it is a
  screening aid, not a forecast.
- Contamination is counted by item unless weights are supplied.

## Next

Fit the vision model on real mixed-load photographs rather than single items;
learn per-stream thresholds from facility rejection data; add complaint-type mix
and borough spillover to the risk model; and let an inspector confirm or reject a
flagged item so the model keeps improving on the city's own stream.

## Theme: the waste problem and how success is measured

The problem is contamination: recyclable material diverted to landfill because a
load carried too much of the wrong thing. Success is measured at two points. On
the audit side, the error between the estimated contamination share and the true
share of a load (MAE 0.047 on held-out bins today), because a figure an operator
cannot trust will not be used. On the inspection side, the number of genuinely
problem districts caught per ten inspections (0.610 against 0.456 for random
choice today), because that is the number that decides whether a city with a fixed
crew can cut rejected loads without hiring.
