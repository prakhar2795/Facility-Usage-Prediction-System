"""
Leakage-safe feature engineering for the Facility Usage Prediction System.

Core principle
--------------
Every prediction is made "as of" the moment a resident's most recent prior
booking was created (or their move-in date, if this is their first booking
ever -> cold start). All features for a given row are built ONLY from
information that existed strictly before that row's own `booking_created_at`:

  * resident history features use `.shift(1)` / cumulative stats computed
    on bookings ordered by `booking_created_at`, so the row being predicted
    never contributes to its own features
  * the community "trend" features use a trailing, previous-week-ending
    rolling window, so the current (and future) week's bookings cannot leak
    into it
  * the row's own `usage_start_at`, `facility`, `booking_created_at` (beyond
    deriving the "as of" reference), and `lead_time_hours` are never used as
    inputs - they are exactly what the four models must predict

This module produces one feature row per booking (the "event to be
predicted") plus the four target columns.
"""

import numpy as np
import pandas as pd

FACILITY_NAMES = [
    "Gym", "Swimming Pool", "Badminton Court", "Tennis Court", "Squash Court",
    "Clubhouse", "Multipurpose Hall", "Kids Play Area", "Yoga Lawn",
]

EWMA_DECAY = 0.85  # weight given to "history so far" vs. new event (higher = longer memory)


def _load_raw(path="data/bookings_raw.csv"):
    df = pd.read_csv(path, parse_dates=["booking_created_at", "usage_start_at"])
    df["usage_dow"] = df["usage_start_at"].dt.dayofweek  # 0=Mon..6=Sun
    df["usage_hour"] = df["usage_start_at"].dt.hour
    df["lead_time_hours"] = (df["usage_start_at"] - df["booking_created_at"]).dt.total_seconds() / 3600.0
    df = df.sort_values(["booking_created_at"]).reset_index(drop=True)
    return df


def _community_trend_features(df):
    """Trailing 8-week, previous-week-ending community popularity share per
    facility. Uses only fully completed weeks strictly before the current
    week, so it cannot leak same-week or future information.

    Crucially, the merge key is `as_of_time` (the timestamp of the
    resident's own previous booking - i.e. the moment the prediction is
    actually being made), NOT the target row's own `booking_created_at`.
    Using the target's own creation time here would leak the timing of the
    very event being forecast."""
    weekly = (
        df.set_index("booking_created_at")
          .groupby([pd.Grouper(freq="W-MON"), "facility"])
          .size()
          .unstack(fill_value=0)
          .reindex(columns=FACILITY_NAMES, fill_value=0)
    )
    weekly_share = weekly.div(weekly.sum(axis=1).replace(0, np.nan), axis=0)
    trailing = weekly_share.rolling(8, min_periods=1).mean().shift(1)
    trailing = trailing.fillna(1.0 / len(FACILITY_NAMES))
    trailing = trailing.add_prefix("community_share_")
    trailing = trailing.reset_index().rename(columns={"booking_created_at": "week"})

    df_sorted = df.sort_values("as_of_time")
    merged = pd.merge_asof(
        df_sorted, trailing.sort_values("week"),
        left_on="as_of_time", right_on="week", direction="backward",
    )
    return merged.drop(columns=["week"]).sort_values("booking_created_at").reset_index(drop=True)


def _resident_history_features(df):
    """Per-resident expanding / EWMA features built with a single causal
    pass over each resident's bookings ordered by booking_created_at."""
    df = df.sort_values(["resident_id", "booking_created_at"]).reset_index(drop=True)

    n = len(df)
    fac_freq_cols = {f: np.zeros(n) for f in FACILITY_NAMES}
    fac_ewma_cols = {f: np.zeros(n) for f in FACILITY_NAMES}
    dow_ewma_cols = {d: np.zeros(n) for d in range(7)}
    hour_sin_ewma = np.zeros(n)
    hour_cos_ewma = np.zeros(n)
    lead_log_ewma = np.zeros(n)
    lead_log_var = np.zeros(n)
    n_prior = np.zeros(n, dtype=int)
    is_cold_start = np.zeros(n, dtype=int)
    gap_days_ewma = np.zeros(n)
    tenure_days = np.zeros(n)
    last_facility = np.empty(n, dtype=object)
    last_facility_2 = np.empty(n, dtype=object)
    last_dow = np.full(n, -1, dtype=int)
    last_hour = np.full(n, -1, dtype=int)
    last_lead_hours = np.zeros(n)
    as_of_time = np.array([np.datetime64("NaT")] * n, dtype="datetime64[ns]")

    GLOBAL_LEAD_LOG_PRIOR = np.log(24.0 + 0.1)  # ~1 day, used for cold start
    GLOBAL_GAP_PRIOR_DAYS = 20.0  # weakly-informative prior for a brand-new resident

    resident_col = df["resident_id"].values
    created_col = df["booking_created_at"].values
    usage_col = df["usage_start_at"].values
    facility_col = df["facility"].values
    dow_col = df["usage_dow"].values
    hour_col = df["usage_hour"].values
    lead_col = df["lead_time_hours"].values

    # running per-resident state
    state = {}

    for i in range(n):
        rid = resident_col[i]
        if rid not in state:
            state[rid] = dict(
                count=0,
                fac_count={f: 0 for f in FACILITY_NAMES},
                fac_ewma={f: 0.0 for f in FACILITY_NAMES},
                dow_ewma={d: 0.0 for d in range(7)},
                hour_sin_ewma=0.0, hour_cos_ewma=0.0,
                lead_log_ewma=GLOBAL_LEAD_LOG_PRIOR, lead_log_m2=0.0,
                gap_ewma_days=GLOBAL_GAP_PRIOR_DAYS,
                first_created=None, last_created=None, last_usage=None,
                last_facility=None, last_facility_2=None,
                last_dow=-1, last_hour=-1, last_lead=0.0,
            )
        s = state[rid]

        # ---- emit features using state BEFORE this booking ----
        cnt = s["count"]
        n_prior[i] = cnt
        is_cold_start[i] = 1 if cnt == 0 else 0
        for f in FACILITY_NAMES:
            fac_freq_cols[f][i] = (s["fac_count"][f] / cnt) if cnt > 0 else 0.0
            fac_ewma_cols[f][i] = s["fac_ewma"][f]
        for d in range(7):
            dow_ewma_cols[d][i] = s["dow_ewma"][d]
        hour_sin_ewma[i] = s["hour_sin_ewma"]
        hour_cos_ewma[i] = s["hour_cos_ewma"]
        lead_log_ewma[i] = s["lead_log_ewma"]
        lead_log_var[i] = s["lead_log_m2"]
        last_facility[i] = s["last_facility"] if s["last_facility"] else "NONE"
        last_facility_2[i] = s["last_facility_2"] if s["last_facility_2"] else "NONE"
        last_dow[i] = s["last_dow"]
        last_hour[i] = s["last_hour"]
        last_lead_hours[i] = s["last_lead"]
        gap_days_ewma[i] = s["gap_ewma_days"]

        # `as_of_time` = the moment the prediction is actually being made,
        # i.e. the timestamp of the resident's own previous booking. All
        # "current" calendar-context features (as_of_month/as_of_dow) and
        # the community-trend lookup key off this, never off the target
        # row's own booking_created_at (which would leak the timing of the
        # very event being forecast).
        if s["last_created"] is not None:
            as_of_time[i] = s["last_created"]
            tenure_days[i] = (s["last_created"] - s["first_created"]) / np.timedelta64(1, "D")
        else:
            as_of_time[i] = np.datetime64("NaT")
            tenure_days[i] = 0.0

        # ---- update state WITH this booking (for future rows only) ----
        f = facility_col[i]
        s["count"] += 1
        s["fac_count"][f] += 1
        for ff in FACILITY_NAMES:
            target_val = 1.0 if ff == f else 0.0
            s["fac_ewma"][ff] = EWMA_DECAY * s["fac_ewma"][ff] + (1 - EWMA_DECAY) * target_val
        for d in range(7):
            target_val = 1.0 if d == dow_col[i] else 0.0
            s["dow_ewma"][d] = EWMA_DECAY * s["dow_ewma"][d] + (1 - EWMA_DECAY) * target_val
        ang = 2 * np.pi * hour_col[i] / 24.0
        s["hour_sin_ewma"] = EWMA_DECAY * s["hour_sin_ewma"] + (1 - EWMA_DECAY) * np.sin(ang)
        s["hour_cos_ewma"] = EWMA_DECAY * s["hour_cos_ewma"] + (1 - EWMA_DECAY) * np.cos(ang)
        log_lead = np.log(lead_col[i] + 0.1)
        delta = log_lead - s["lead_log_ewma"]
        s["lead_log_ewma"] = EWMA_DECAY * s["lead_log_ewma"] + (1 - EWMA_DECAY) * log_lead
        s["lead_log_m2"] = EWMA_DECAY * s["lead_log_m2"] + (1 - EWMA_DECAY) * (delta ** 2)

        if s["last_created"] is not None:
            observed_gap_days = (created_col[i] - s["last_created"]) / np.timedelta64(1, "D")
            s["gap_ewma_days"] = EWMA_DECAY * s["gap_ewma_days"] + (1 - EWMA_DECAY) * observed_gap_days
        if s["first_created"] is None:
            s["first_created"] = created_col[i]
        s["last_facility_2"] = s["last_facility"]
        s["last_facility"] = f
        s["last_dow"] = dow_col[i]
        s["last_hour"] = hour_col[i]
        s["last_lead"] = lead_col[i]
        s["last_created"] = created_col[i]
        s["last_usage"] = usage_col[i]

    out = df.copy()
    out["n_prior_bookings"] = n_prior
    out["is_cold_start"] = is_cold_start
    out["gap_days_ewma"] = gap_days_ewma
    out["tenure_days_at_prediction"] = tenure_days
    out["last_facility"] = last_facility
    out["last_facility_2"] = last_facility_2
    out["last_dow"] = last_dow
    out["last_hour"] = last_hour
    out["last_lead_hours"] = last_lead_hours
    out["hour_ewma_sin"] = hour_sin_ewma
    out["hour_ewma_cos"] = hour_cos_ewma
    out["lead_log_ewma"] = lead_log_ewma
    out["lead_log_var"] = lead_log_var
    out["as_of_time"] = as_of_time
    for f in FACILITY_NAMES:
        out[f"facility_freq_{f}"] = fac_freq_cols[f]
        out[f"facility_ewma_{f}"] = fac_ewma_cols[f]
    for d in range(7):
        out[f"dow_ewma_{d}"] = dow_ewma_cols[d]

    return out


def build_feature_table(raw_path="data/bookings_raw.csv"):
    df = _load_raw(raw_path)
    df = _resident_history_features(df)

    # Fallback as_of_time for cold-start rows (no prior booking exists yet):
    # use the earliest timestamp in the whole dataset, i.e. "no community
    # trend information is available yet". This never uses the target row's
    # own booking_created_at.
    global_min_time = df["booking_created_at"].min()
    df["as_of_time"] = df["as_of_time"].fillna(global_min_time)

    df = _community_trend_features(df)

    # Calendar context = the month/day-of-week AT THE MOMENT the prediction
    # is made (as_of_time), never the target row's own booking_created_at.
    df["as_of_month"] = df["as_of_time"].dt.month
    df["as_of_dow"] = df["as_of_time"].dt.dayofweek

    df = df.sort_values("booking_created_at").reset_index(drop=True)
    return df


FEATURE_COLUMNS_NUMERIC = (
    ["n_prior_bookings", "is_cold_start", "gap_days_ewma",
     "tenure_days_at_prediction",
     "last_dow", "last_hour", "last_lead_hours",
     "hour_ewma_sin", "hour_ewma_cos", "lead_log_ewma", "lead_log_var",
     "as_of_month", "as_of_dow"]
    + [f"facility_freq_{f}" for f in FACILITY_NAMES]
    + [f"facility_ewma_{f}" for f in FACILITY_NAMES]
    + [f"dow_ewma_{d}" for d in range(7)]
    + [f"community_share_{f}" for f in FACILITY_NAMES]
)
FEATURE_COLUMNS_CATEGORICAL = ["last_facility", "last_facility_2"]

TARGET_COLUMNS = ["facility", "usage_dow", "usage_hour", "lead_time_hours"]


if __name__ == "__main__":
    ft = build_feature_table()
    ft.to_csv("data/feature_table.csv", index=False)
    print("Feature table shape:", ft.shape)
    print("Cold-start rows:", ft["is_cold_start"].sum(), "/", len(ft))
