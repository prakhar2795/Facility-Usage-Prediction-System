"""
Train the four prediction models:
  1. facility        (multiclass classification, 9 classes)
  2. usage day-of-week (multiclass classification, 7 classes)
  3. usage hour        (multiclass classification over observed hour values)
  4. lead time / notification timing (regression, in log-hours)

Model family: sklearn HistGradientBoostingClassifier / Regressor.
Why this family (see technical_documentation.md section 4 for full
discussion of alternatives - Markov chains, k-NN, logistic regression,
RNN/sequence models, matrix factorization):
  - handles the mixed numeric + native categorical feature set
    (last_facility, last_facility_2) without manual one-hot blow-up
  - robust to the moderate class imbalance and non-linear interactions
    (e.g. "loyal + recent-Gym + January" -> Gym) without heavy tuning
  - trains in seconds on ~30k rows, fully reproducible with a fixed seed
  - production-friendly: no GPU, small artifact size, fast inference

A same-features "historical baseline" (resident's own most frequent /
median value, falling back to the community mode/median for cold-start
residents) is trained/computed alongside each model, purely to quantify
the lift the learned model provides over a naive-but-reasonable rule.
"""

import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from features import build_feature_table, FEATURE_COLUMNS_NUMERIC, FEATURE_COLUMNS_CATEGORICAL, FACILITY_NAMES

SEED = 42
HOLDOUT_CUTOFF = pd.Timestamp("2025-04-01")  # chronologically later holdout, never used for fit/tune


def prepare_xy(df):
    X = df[FEATURE_COLUMNS_NUMERIC + FEATURE_COLUMNS_CATEGORICAL].copy()
    for c in FEATURE_COLUMNS_CATEGORICAL:
        X[c] = X[c].astype("category")
    cat_mask = [c in FEATURE_COLUMNS_CATEGORICAL for c in X.columns]
    return X, cat_mask


def align_categories(X_train, X_holdout, cat_cols):
    """Ensure holdout categorical columns share the training set's category
    list (unseen categories become NaN, which HGB treats as missing)."""
    for c in cat_cols:
        cats = X_train[c].cat.categories
        X_holdout[c] = pd.Categorical(X_holdout[c], categories=cats)
    return X_holdout


def historical_baselines(train_df, eval_df):
    """Naive resident-history baselines used only as a reference point in
    the evaluation report (not used to make the submitted predictions)."""
    global_facility_mode = train_df["facility"].mode()[0]
    global_dow_mode = train_df["usage_dow"].mode()[0]
    global_hour_mode = train_df["usage_hour"].mode()[0]
    global_lead_median = train_df["lead_time_hours"].median()

    fac_cols = [f"facility_freq_{f}" for f in FACILITY_NAMES]

    def pick_facility(row):
        if row["is_cold_start"]:
            return global_facility_mode
        vals = row[fac_cols].values.astype(float)
        return FACILITY_NAMES[int(np.argmax(vals))]

    pred_facility = eval_df.apply(pick_facility, axis=1)
    pred_dow = np.where(eval_df["is_cold_start"] == 1, global_dow_mode, eval_df["last_dow"])
    pred_dow = np.where(pred_dow < 0, global_dow_mode, pred_dow)
    pred_hour = np.where(eval_df["is_cold_start"] == 1, global_hour_mode, eval_df["last_hour"])
    pred_hour = np.where(pred_hour < 0, global_hour_mode, pred_hour)
    pred_lead = np.where(eval_df["is_cold_start"] == 1, global_lead_median,
                          np.expm1(eval_df["lead_log_ewma"]) - 0.1)
    pred_lead = np.clip(pred_lead, 0.1, None)

    return pd.DataFrame({
        "baseline_facility": pred_facility,
        "baseline_dow": pred_dow,
        "baseline_hour": pred_hour,
        "baseline_lead_hours": pred_lead,
    }, index=eval_df.index)


def main():
    print("Building feature table (leakage-safe, causal)...")
    ft = build_feature_table()
    ft.to_csv("data/feature_table.csv", index=False)

    train_df = ft[ft["booking_created_at"] < HOLDOUT_CUTOFF].reset_index(drop=True)
    holdout_df = ft[ft["booking_created_at"] >= HOLDOUT_CUTOFF].reset_index(drop=True)
    print(f"Train rows: {len(train_df):,} | Holdout rows: {len(holdout_df):,} "
          f"(cutoff {HOLDOUT_CUTOFF.date()})")
    train_df.to_csv("data/train.csv", index=False)
    holdout_df.to_csv("data/holdout.csv", index=False)

    X_train, cat_mask = prepare_xy(train_df)
    X_holdout, _ = prepare_xy(holdout_df)
    X_holdout = align_categories(X_train, X_holdout, FEATURE_COLUMNS_CATEGORICAL)

    # Shallow, strongly-regularized trees + a low learning rate + early
    # stopping on a held-out validation slice of the TRAINING data (never the
    # holdout). This combination was chosen empirically (see
    # technical_documentation.md, section 4.3): deeper / less-regularized
    # settings memorize resident-specific noise (train accuracy > 0.9) while
    # generalizing worse than a simple historical-frequency baseline; this
    # configuration is the one that reliably beats the baselines out-of-sample.
    common_kwargs = dict(
        random_state=SEED, categorical_features=cat_mask,
        max_depth=3, learning_rate=0.03, max_iter=900,
        l2_regularization=1.5,
        early_stopping=True, n_iter_no_change=40, validation_fraction=0.15,
    )

    # ---- 1. Facility classifier ----
    y_fac = train_df["facility"]
    facility_model = HistGradientBoostingClassifier(**common_kwargs)
    facility_model.fit(X_train, y_fac)

    # ---- 2. Usage day-of-week classifier ----
    y_dow = train_df["usage_dow"]
    dow_model = HistGradientBoostingClassifier(**common_kwargs)
    dow_model.fit(X_train, y_dow)

    # ---- 3. Usage hour classifier ----
    y_hour = train_df["usage_hour"]
    hour_model = HistGradientBoostingClassifier(**common_kwargs)
    hour_model.fit(X_train, y_hour)

    # ---- 4. Lead time / notification-timing regressor (log-hours target) ----
    y_lead = np.log(train_df["lead_time_hours"] + 0.1)
    lead_kwargs = dict(common_kwargs)
    lead_model = HistGradientBoostingRegressor(**lead_kwargs)
    lead_model.fit(X_train, y_lead)

    joblib.dump(facility_model, "models/facility_model.joblib")
    joblib.dump(dow_model, "models/dow_model.joblib")
    joblib.dump(hour_model, "models/hour_model.joblib")
    joblib.dump(lead_model, "models/lead_model.joblib")
    joblib.dump(list(X_train.columns), "models/feature_columns.joblib")
    joblib.dump({c: X_train[c].cat.categories for c in FEATURE_COLUMNS_CATEGORICAL},
                "models/categorical_levels.joblib")

    # ---- naive baselines (for the evaluation report only) ----
    baseline_train = historical_baselines(train_df, train_df)
    baseline_holdout = historical_baselines(train_df, holdout_df)
    baseline_train.to_csv("data/baseline_train.csv", index=False)
    baseline_holdout.to_csv("data/baseline_holdout.csv", index=False)

    meta = dict(
        seed=SEED, holdout_cutoff=str(HOLDOUT_CUTOFF.date()),
        n_train=len(train_df), n_holdout=len(holdout_df),
        n_features=len(FEATURE_COLUMNS_NUMERIC) + len(FEATURE_COLUMNS_CATEGORICAL),
        facility_classes=sorted(y_fac.unique().tolist()),
    )
    with open("models/train_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    print("Training complete. Models saved to models/.")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
