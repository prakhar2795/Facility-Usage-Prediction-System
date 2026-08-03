# Facility Usage Prediction System

Predicts, per resident, the next **facility**, **usage day**, **usage hour**, and
**notification/nudge time** from historical booking behaviour in a residential
community. Built as a fully reproducible prototype: synthetic dataset generator,
leakage-safe feature pipeline, four trained models, chronological holdout
evaluation, and a prediction-review spreadsheet.

Full write-up (data, features, modelling alternatives, leakage controls,
results, error analysis, limitations): **`technical_documentation.docx`**.

## Repository layout

```
facility-usage-prediction/
├── data/
│   ├── bookings_raw.csv        # synthetic dataset (generated)
│   ├── feature_table.csv       # engineered features, all rows (generated)
│   ├── train.csv / holdout.csv # chronological split used for fit/eval (generated)
│   └── baseline_*.csv          # naive baseline predictions (generated)
├── models/                     # trained model artifacts (generated)
├── outputs/
│   ├── prediction_review.xlsx  # predictions vs. actuals, per booking, with match indicators
│   ├── metrics_report.json     # all metrics + error analysis
│   └── facility_confusion_matrix.csv
├── src/
│   ├── generate_dataset.py     # step 1: synthetic data
│   ├── features.py             # step 2: leakage-safe feature engineering
│   ├── train.py                # step 3: builds features, splits, trains 4 models
│   ├── evaluate.py             # step 4: holdout metrics + error analysis
│   └── predict_review.py       # step 5: prediction-review spreadsheet
├── requirements.txt
└── technical_documentation.docx
```

## Setup

Requires Python 3.10+.

```bash
cd facility-usage-prediction
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Run the full pipeline

Run from the repository root, in this order:

```bash
python3 src/generate_dataset.py   # -> data/bookings_raw.csv
python3 src/train.py              # -> data/feature_table.csv, data/train.csv, data/holdout.csv, models/*.joblib
python3 src/evaluate.py           # -> outputs/metrics_report.json, outputs/facility_confusion_matrix.csv
python3 src/predict_review.py     # -> outputs/prediction_review.xlsx
```

Everything is seeded (`numpy.random.default_rng(42)` for data generation,
`random_state=42` for every model), so re-running from a clean checkout
reproduces the dataset, the trained models, the metrics, and the review
spreadsheet exactly.

Expect the full run to take well under a minute on a laptop (~30k bookings,
~27k training rows, shallow gradient-boosted trees).

## What to look at first

1. **`outputs/prediction_review.xlsx`** - open the "Summary" tab for headline
   metrics, then the "Prediction Review" tab for every holdout booking
   (predicted vs. actual facility/day/hour/nudge time, with match indicators
   and an "N of 4" score), filterable/sortable in Excel.
2. **`technical_documentation.docx`** - the full explanation of the data,
   features, modelling choices and alternatives considered, leakage controls,
   evaluation methodology, results, error analysis, and limitations.
3. **`outputs/metrics_report.json`** - machine-readable version of the same
   metrics, for anyone who wants to script further analysis.

## Key design points (details in the technical documentation)

- **Leakage safety**: every feature is computed strictly from information
  available *before* the booking being predicted - including calendar context
  and community trend features, which are keyed off the resident's *previous*
  booking time, never the target booking's own timestamp.
- **Chronological evaluation**: models are trained on bookings created before
  2025-04-01 and evaluated only on the 4,575 bookings created after that date.
- **Model choice**: `HistGradientBoostingClassifier` / `Regressor`
  (scikit-learn), chosen over Markov chains, k-NN, logistic regression,
  RNN/sequence models, and collaborative filtering - see section 4.3 of the
  technical documentation for the full comparison.
