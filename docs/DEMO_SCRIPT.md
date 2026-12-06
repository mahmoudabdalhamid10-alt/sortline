# SortLine demo - script (target 2:30, hard max 3:00)

Rules: video must be 2-3 minutes, hosted on YouTube or Vimeo, and linked on the
Devpost submission. Screen recording of the running app, one voiceover.

## 0:00-0:20 - the problem
On screen: a plain title card, "SortLine".
Voiceover: "A recycling truck gets rejected for contamination and the whole load
goes to landfill. The city pays twice and the material is lost. SortLine is an
audit tool: photograph a bin, get a contamination figure you can act on."

## 0:20-1:00 - audit a load
On screen: dashboard, audit panel. Paste three item rows, click Audit.
Voiceover: "Each visible item is classified into nine material classes. Instead of
trusting the top label, the tool carries the full distribution, so an item the
model is unsure about counts in proportion. Here the load comes out at 31.7%
contamination, and it names the driver: food organics at 82% of the load. That is
the number a hauler needs, and the material behind it."

## 1:00-1:35 - the numbers behind it
On screen: README metric tables.
Voiceover: "On 713 held-out photos the classifier scores 0.814 accuracy and 0.813
macro-F1, against 0.194 for guessing the majority class. On 400 simulated bins the
contamination estimate is within 0.047 of the truth and correlates 0.90. The
probability-based estimate beats treating each top label as certain on both RMSE
and correlation. Training the head takes about 75 seconds on one CPU core."

## 1:35-2:10 - where to inspect
On screen: districts table.
Voiceover: "The second half ranks districts by the chance next week runs above
their own recent baseline, from NYC 311 waste complaints. Across 39 backtested
weeks the model puts a true problem district in the top ten 61% of the time,
against 54% for ranking by last week's volume and 46% for random choice."

## 2:10-2:30 - limits and close
On screen: "Honest limits" section of the README.
Voiceover: "The AUC is 0.650, which is modest: this is a screening aid, not a
forecast. The vision split cannot be grouped by capture session, so the accuracy
is probably optimistic, and the contamination test uses composed bins rather than
real mixed loads. Those are the next things to fix. Repo and reproduction steps
are in the description."

## Recording checklist
- 1280x720 or larger, cursor visible, no personal browser tabs or notifications.
- Dashboard served locally; do not show any account menus.
- Record the metric tables from the README as they appear on GitHub, not from a
  local editor, so the video matches the repo.
- No mention of AI assistance in the narration.
