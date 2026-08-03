"""
Synthetic dataset generator for the Facility Usage Prediction System.

Simulates historical facility bookings for one residential community over a
multi-year window. The generator is designed to reproduce the realistic
properties called out in the assignment brief:

  - resident preferences        -> per-resident Dirichlet-sampled facility
                                    affinity, some residents loyal, some
                                    exploratory
  - facility popularity          -> global popularity weights + seasonality
  - time patterns                -> per-facility day-of-week / hour modes,
                                    blended with a personal chronotype
  - booking lead times            -> resident- and facility-specific lognormal
                                    lead-time distributions
  - sparsity                     -> heavy-tailed activity levels, move-in /
                                    move-out (churn) dates, many low-activity
                                    residents
  - imbalance                    -> facility popularity spans ~4x, some
                                    residents book far more than others
  - noise                        -> random exploratory bookings, walk-ins with
                                    near-zero lead time, occasional
                                    "wrong-facility" outliers
  - changing behaviour over time -> habit formation (recently used facility
                                    becomes more likely next time), seasonal
                                    swings (e.g. New Year gym surge, summer
                                    pool surge), and slow drift of individual
                                    preference vectors

Everything is seeded for reproducibility.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

RNG_SEED = 42

# ----------------------------------------------------------------------------
# Community configuration
# ----------------------------------------------------------------------------

WINDOW_START = datetime(2023, 1, 1)
WINDOW_END = datetime(2025, 6, 30)
N_RESIDENTS = 450

FACILITIES = {
    # name: (base_popularity, weekday_bias, weekend_bias, hour_modes, hour_sd, seasonal_fn)
    "Gym": dict(pop=0.22, day_weights=[1.1, 1.0, 1.0, 1.0, 1.1, 1.3, 1.2],
                hour_modes=[6, 7, 18, 19], hour_sd=1.2),
    "Swimming Pool": dict(pop=0.16, day_weights=[0.9, 0.8, 0.8, 0.8, 0.9, 1.5, 1.6],
                          hour_modes=[7, 17, 18], hour_sd=1.3),
    "Badminton Court": dict(pop=0.14, day_weights=[1.0, 1.0, 1.1, 1.0, 1.2, 1.4, 1.3],
                            hour_modes=[19, 20], hour_sd=1.0),
    "Tennis Court": dict(pop=0.08, day_weights=[1.0, 0.9, 1.0, 0.9, 1.0, 1.4, 1.3],
                        hour_modes=[6, 7, 17], hour_sd=1.1),
    "Squash Court": dict(pop=0.06, day_weights=[1.0, 1.0, 1.0, 1.0, 1.1, 1.2, 1.1],
                        hour_modes=[18, 19, 20], hour_sd=1.0),
    "Clubhouse": dict(pop=0.10, day_weights=[0.7, 0.7, 0.8, 0.8, 1.2, 1.8, 1.7],
                      hour_modes=[19, 20], hour_sd=1.5),
    "Multipurpose Hall": dict(pop=0.05, day_weights=[0.6, 0.6, 0.6, 0.7, 1.1, 1.9, 1.9],
                              hour_modes=[11, 17], hour_sd=2.0),
    "Kids Play Area": dict(pop=0.12, day_weights=[0.9, 0.9, 0.9, 0.9, 1.0, 1.5, 1.6],
                          hour_modes=[16, 17], hour_sd=1.4),
    "Yoga Lawn": dict(pop=0.07, day_weights=[1.2, 1.1, 1.2, 1.1, 1.0, 1.1, 1.2],
                      hour_modes=[6, 7], hour_sd=0.8),
}
FACILITY_NAMES = list(FACILITIES.keys())
BASE_POP = np.array([FACILITIES[f]["pop"] for f in FACILITY_NAMES])
BASE_POP = BASE_POP / BASE_POP.sum()

CHANNELS = ["App", "Website", "Reception Desk"]
CHANNEL_P = [0.72, 0.20, 0.08]


def seasonal_multiplier(facility, month):
    """Return a seasonal demand multiplier for a facility in a given month (1-12).

    Encodes believable, changing-behaviour seasonal effects:
      - Gym: New Year resolution spike (Jan/Feb), monsoon dip
      - Swimming Pool: summer spike (Apr-Jun), winter dip (Dec-Jan)
      - Outdoor courts (Tennis/Badminton/Yoga Lawn): monsoon dip (Jul-Sep)
      - Clubhouse/Multipurpose Hall: festive/wedding season spike (Oct-Dec)
      - Kids Play Area: school-vacation spike (May-Jun, Dec)
    """
    m = month
    if facility == "Gym":
        if m in (1, 2):
            return 1.45
        if m in (7, 8):
            return 0.85
        return 1.0
    if facility == "Swimming Pool":
        if m in (4, 5, 6):
            return 1.6
        if m in (12, 1):
            return 0.5
        return 0.9
    if facility in ("Tennis Court", "Badminton Court", "Yoga Lawn"):
        if m in (7, 8, 9):
            return 0.7
        return 1.05
    if facility in ("Clubhouse", "Multipurpose Hall"):
        if m in (10, 11, 12):
            return 1.6
        return 0.85
    if facility == "Kids Play Area":
        if m in (5, 6, 12):
            return 1.5
        return 0.9
    return 1.0


def make_residents(rng):
    """Create per-resident latent behavioural parameters."""
    residents = []
    for i in range(N_RESIDENTS):
        rid = f"R-{100 + i}"

        # Heavy-tailed activity level (bookings per month), creates sparsity +
        # imbalance across residents: many light users, a few power users.
        activity = np.exp(rng.normal(loc=1.1, scale=0.7))
        activity = float(np.clip(activity, 0.4, 14))

        # Personal loyalty: three archetypes.
        #  - loyalist: one dominant "home" facility (e.g. the gym rat)
        #  - dual: two favourites (e.g. gym + pool)
        #  - explorer: no strong individual pull, tracks community popularity
        resident_type = rng.choice(["loyalist", "dual", "explorer"], p=[0.45, 0.30, 0.25])
        if resident_type == "loyalist":
            primary_idx = rng.choice(len(FACILITY_NAMES), p=BASE_POP)
            primary_weight = rng.uniform(0.62, 0.88)
            rest = rng.dirichlet(BASE_POP * 3 * len(FACILITY_NAMES))
            rest[primary_idx] = 0
            rest = rest / rest.sum() * (1 - primary_weight)
            pref = rest
            pref[primary_idx] = primary_weight
        elif resident_type == "dual":
            idx1, idx2 = rng.choice(len(FACILITY_NAMES), size=2, replace=False, p=BASE_POP)
            combined_weight = rng.uniform(0.58, 0.80)
            split = rng.uniform(0.4, 0.6)
            rest = rng.dirichlet(BASE_POP * 3 * len(FACILITY_NAMES))
            rest[idx1] = 0
            rest[idx2] = 0
            rest = rest / rest.sum() * (1 - combined_weight)
            pref = rest
            pref[idx1] = combined_weight * split
            pref[idx2] = combined_weight * (1 - split)
        else:  # explorer - mild individual variation around community popularity
            pref = rng.dirichlet(BASE_POP * 6 * len(FACILITY_NAMES))

        # Chronotype: morning person (-) vs evening person (+), shifts each
        # facility's typical hour by a personal offset.
        chronotype_shift = rng.normal(0, 1.3)

        # Personal median lead time in hours (log-normal), i.e. how far in
        # advance this resident typically books. Some plan days ahead, some
        # book last minute.
        lead_median_hours = np.exp(rng.normal(loc=3.0, scale=0.9))  # ~ a few hrs to a few days
        lead_sigma = rng.uniform(0.4, 0.9)

        # Tenure: move-in some time in/near the window; a fraction move out
        # (churn) before the window ends, a fraction join late.
        start_offset_days = int(rng.uniform(0, (WINDOW_END - WINDOW_START).days * 0.7))
        start_date = WINDOW_START + timedelta(days=start_offset_days)
        will_churn = rng.random() < 0.18
        if will_churn:
            tenure_days = int(rng.uniform(120, 700))
            end_date = min(start_date + timedelta(days=tenure_days), WINDOW_END)
        else:
            end_date = WINDOW_END

        # Personal preferred days (soft mask over 7 days), independent of
        # facility day pattern - blended multiplicatively at sampling time.
        day_pref = rng.dirichlet(np.ones(7) * rng.uniform(1.5, 6.0))

        residents.append(dict(
            resident_id=rid, activity=activity, pref=pref,
            chronotype_shift=chronotype_shift,
            lead_median_hours=lead_median_hours, lead_sigma=lead_sigma,
            start_date=start_date, end_date=end_date, day_pref=day_pref,
        ))
    return residents


def simulate_bookings(rng):
    residents = make_residents(rng)
    rows = []
    booking_counter = 0

    for res in residents:
        pref = res["pref"].copy()
        t = res["start_date"]
        # habit-formation memory of most recent facility
        last_facility = None

        while t < res["end_date"]:
            month = t.month
            season_mult = np.array([seasonal_multiplier(f, month) for f in FACILITY_NAMES])
            effective_pop = BASE_POP * season_mult
            effective_pop = effective_pop / effective_pop.sum()

            # Blend global (seasonal) popularity with personal preference.
            # Personal preference dominates (0.72) so individual loyalty is
            # actually observable in the booking history, with community
            # seasonality as a secondary modulating signal (0.28).
            combined = 0.15 * effective_pop + 0.85 * pref
            combined = combined / combined.sum()

            # Habit formation: recently used facility gets a temporary boost.
            if last_facility is not None:
                idx = FACILITY_NAMES.index(last_facility)
                boost = np.zeros(len(FACILITY_NAMES))
                boost[idx] = 0.10
                combined = combined + boost
                combined = combined / combined.sum()

            # Noise: 5% pure-random exploratory booking (ignores preference).
            if rng.random() < 0.05:
                facility = rng.choice(FACILITY_NAMES)
            else:
                facility = rng.choice(FACILITY_NAMES, p=combined)

            fconf = FACILITIES[facility]

            # --- choose usage day-of-week: blend facility pattern + personal day pref
            day_w = np.array(fconf["day_weights"], dtype=float) * (0.5 + res["day_pref"] * 3.5)
            day_w = day_w / day_w.sum()
            usage_dow = rng.choice(7, p=day_w)  # 0=Mon .. 6=Sun

            # --- choose usage hour: facility modal hours + personal chronotype + noise
            mode_hour = rng.choice(fconf["hour_modes"]) + res["chronotype_shift"]
            hour_noise = rng.normal(0, fconf["hour_sd"])
            usage_hour = int(np.clip(round(mode_hour + hour_noise), 5, 22))
            usage_minute = int(rng.choice([0, 15, 30, 45]))

            # find the next date >= t whose weekday == usage_dow
            days_ahead = (usage_dow - t.weekday()) % 7
            days_ahead = days_ahead if days_ahead > 0 else rng.choice([0, 7], p=[0.3, 0.7])
            usage_date = t + timedelta(days=int(days_ahead))
            usage_ts = usage_date.replace(hour=usage_hour, minute=usage_minute, second=0, microsecond=0)

            # --- lead time (booking creation ahead of usage)
            if rng.random() < 0.05:
                # walk-in / last-minute noise booking
                lead_hours = float(rng.uniform(0.05, 1.5))
            else:
                lead_hours = float(rng.lognormal(mean=np.log(res["lead_median_hours"]),
                                                  sigma=res["lead_sigma"]))
                # popular weekend slots tend to need earlier booking (contention)
                if facility in ("Swimming Pool", "Clubhouse", "Multipurpose Hall") and usage_dow >= 5:
                    lead_hours *= 1.4
                lead_hours = float(np.clip(lead_hours, 0.2, 20 * 24))

            booking_created = usage_ts - timedelta(hours=lead_hours)

            if WINDOW_START <= usage_ts <= WINDOW_END + timedelta(days=14) and booking_created >= res["start_date"] - timedelta(days=1):
                booking_counter += 1
                rows.append(dict(
                    booking_id=f"B-{booking_counter:06d}",
                    resident_id=res["resident_id"],
                    facility=facility,
                    booking_created_at=booking_created,
                    usage_start_at=usage_ts,
                    duration_minutes=int(rng.choice([30, 45, 60, 90], p=[0.25, 0.25, 0.35, 0.15])),
                    booking_channel=rng.choice(CHANNELS, p=CHANNEL_P),
                ))
                last_facility = facility

                # Slow preference drift: nudge preference vector a little
                # toward the just-used facility (reinforcement) and re-normalize,
                # representing evolving taste over the tenure.
                idx = FACILITY_NAMES.index(facility)
                pref = pref.copy()
                pref[idx] += 0.02
                pref = pref / pref.sum()

            # advance time to next booking event using resident's own rate
            # (inter-arrival ~ Exponential with mean = 30/activity days)
            gap_days = rng.exponential(scale=30.0 / res["activity"])
            gap_days = max(gap_days, 0.5)
            t = t + timedelta(days=gap_days)

    df = pd.DataFrame(rows)
    df = df.sort_values("booking_created_at").reset_index(drop=True)
    return df


def main():
    rng = np.random.default_rng(RNG_SEED)
    df = simulate_bookings(rng)
    out_path = "data/bookings_raw.csv"
    df.to_csv(out_path, index=False)
    print(f"Generated {len(df):,} bookings for {df['resident_id'].nunique()} residents "
          f"across {df['facility'].nunique()} facilities.")
    print(df['facility'].value_counts(normalize=True).round(3))
    print("Date range:", df['booking_created_at'].min(), "to", df['booking_created_at'].max())
    print("Saved to", out_path)


if __name__ == "__main__":
    main()
