"""
Build the prediction-review spreadsheet: one row per held-out booking, showing
the resident's recent past bookings, the model's four predictions, the actual
outcome, and per-field + overall match indicators - in the format illustrated
in section 3.5 of the assignment brief.
"""

import json
import joblib
import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

from features import FEATURE_COLUMNS_CATEGORICAL, FACILITY_NAMES
from train import prepare_xy, align_categories

DOW_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def fmt_hour(h):
    return f"{int(h):02d}:00"


def fmt_dt(ts):
    if pd.isna(ts):
        return ""
    return f"{DOW_NAMES[ts.dayofweek]} {ts.strftime('%d-%b')} {ts.strftime('%H:%M')}"


def past_bookings_text(raw_df, resident_id, before_time, n=2):
    hist = raw_df[(raw_df["resident_id"] == resident_id) & (raw_df["booking_created_at"] < before_time)]
    hist = hist.sort_values("booking_created_at").tail(n)
    lines = []
    for _, r in hist.iterrows():
        u = r["usage_start_at"]
        lines.append(f"{r['facility']} / {DOW_NAMES[u.dayofweek]} / {fmt_hour(u.hour)} / "
                      f"booked {fmt_dt(r['booking_created_at'])}")
    return "\n".join(lines) if lines else "(no prior bookings - cold start)"


def main():
    raw_df = pd.read_csv("data/bookings_raw.csv", parse_dates=["booking_created_at", "usage_start_at"])
    train_df = pd.read_csv("data/train.csv", parse_dates=["booking_created_at", "usage_start_at", "as_of_time"])
    holdout_df = pd.read_csv("data/holdout.csv", parse_dates=["booking_created_at", "usage_start_at", "as_of_time"])

    facility_model = joblib.load("models/facility_model.joblib")
    dow_model = joblib.load("models/dow_model.joblib")
    hour_model = joblib.load("models/hour_model.joblib")
    lead_model = joblib.load("models/lead_model.joblib")

    X_train, _ = prepare_xy(train_df)
    X_holdout, _ = prepare_xy(holdout_df)
    X_holdout = align_categories(X_train, X_holdout, FEATURE_COLUMNS_CATEGORICAL)

    pred_facility = facility_model.predict(X_holdout)
    pred_dow = dow_model.predict(X_holdout)
    pred_hour = hour_model.predict(X_holdout)
    pred_lead_hours = np.clip(np.exp(lead_model.predict(X_holdout)) - 0.1, 0.05, None)

    as_of = holdout_df["as_of_time"]
    days_ahead = (pred_dow - as_of.dt.dayofweek.values) % 7
    days_ahead = np.where(days_ahead == 0, 7, days_ahead)
    usage_date_pred = as_of + pd.to_timedelta(days_ahead, unit="D")
    usage_dt_pred = pd.to_datetime(usage_date_pred.dt.date) + pd.to_timedelta(pred_hour, unit="h")
    nudge_pred = usage_dt_pred - pd.to_timedelta(pred_lead_hours, unit="h")

    with open("outputs/metrics_report.json") as f:
        report = json.load(f)

    rows = []
    for i in range(len(holdout_df)):
        row = holdout_df.iloc[i]
        actual_usage = row["usage_start_at"]
        actual_created = row["booking_created_at"]

        fac_match = pred_facility[i] == row["facility"]
        day_match = pred_dow[i] == row["usage_dow"]
        hour_diff = min(abs(pred_hour[i] - row["usage_hour"]), 24 - abs(pred_hour[i] - row["usage_hour"]))
        hour_match = hour_diff <= 1
        lead_diff = abs(pred_lead_hours[i] - row["lead_time_hours"])
        lead_match = lead_diff <= max(2.0, 0.25 * row["lead_time_hours"])
        n_match = int(fac_match) + int(day_match) + int(hour_match) + int(lead_match)

        rows.append(dict(
            record_id=row["booking_id"],
            resident_id=row["resident_id"],
            past_bookings=past_bookings_text(raw_df, row["resident_id"], row["booking_created_at"]),
            pred_facility=pred_facility[i],
            pred_day=DOW_NAMES[pred_dow[i]],
            pred_hour=fmt_hour(pred_hour[i]),
            pred_nudge=fmt_dt(nudge_pred.iloc[i]),
            actual_facility=row["facility"],
            actual_day=DOW_NAMES[row["usage_dow"]],
            actual_hour=fmt_hour(row["usage_hour"]),
            actual_booked_at=fmt_dt(actual_created),
            facility_match="YES" if fac_match else "NO",
            day_match="YES" if day_match else "NO",
            hour_match="YES" if hour_match else "NO",
            nudge_match="YES" if lead_match else "NO",
            score=f"{n_match} of 4",
            n_match=n_match,
        ))

    review_df = pd.DataFrame(rows)

    # ---------------- workbook ----------------
    wb = Workbook()

    # ---- Sheet 1: Summary ----
    ws = wb.active
    ws.title = "Summary"
    header_font = Font(name="Arial", bold=True, size=13)
    sub_font = Font(name="Arial", bold=True, size=11)
    normal_font = Font(name="Arial", size=10)
    ws["A1"] = "Facility Usage Prediction System - Prediction Review Summary"
    ws["A1"].font = header_font
    ws["A2"] = "Evaluated on a chronologically later holdout set not used for fitting or tuning."
    ws["A2"].font = normal_font
    ws["A3"] = f"Holdout size: {len(holdout_df):,} bookings | Train size: {len(train_df):,} bookings"
    ws["A3"].font = normal_font

    r = 5
    m = report["metrics"]
    sections = [
        ("Facility prediction", [
            ("Accuracy", f"{m['facility']['accuracy']:.1%}"),
            ("Top-2 accuracy", f"{m['facility']['top2_accuracy']:.1%}"),
            ("Macro F1", f"{m['facility']['macro_f1']:.3f}"),
            ("Historical-frequency baseline accuracy", f"{m['facility']['baseline_accuracy']:.1%}"),
        ]),
        ("Usage day prediction", [
            ("Exact accuracy", f"{m['usage_day']['accuracy']:.1%}"),
            ("Within +/-1 day accuracy", f"{m['usage_day']['within_1_day_accuracy']:.1%}"),
            ("Macro F1", f"{m['usage_day']['macro_f1']:.3f}"),
            ("Mean absolute day error (circular)", f"{m['usage_day']['mean_abs_day_error']:.2f} days"),
            ("Baseline accuracy", f"{m['usage_day']['baseline_accuracy']:.1%}"),
        ]),
        ("Usage hour prediction", [
            ("Exact accuracy", f"{m['usage_hour']['exact_accuracy']:.1%}"),
            ("Within +/-1 hour accuracy", f"{m['usage_hour']['within_1_hour_accuracy']:.1%}"),
            ("Mean absolute hour error (circular)", f"{m['usage_hour']['mean_abs_hour_error']:.2f} hrs"),
            ("Baseline mean absolute hour error", f"{m['usage_hour']['baseline_mean_abs_hour_error']:.2f} hrs"),
        ]),
        ("Notification / nudge timing", [
            ("Lead-time model MAE", f"{m['notification_time']['lead_time_mae_hours']:.1f} hrs"),
            ("Baseline lead-time MAE", f"{m['notification_time']['baseline_lead_time_mae_hours']:.1f} hrs"),
            ("End-to-end nudge-timestamp MAE (compounds day+hour+lead errors)",
             f"{m['notification_time']['end_to_end_nudge_mae_hours']:.1f} hrs"),
            ("End-to-end nudge-timestamp median abs error",
             f"{m['notification_time']['end_to_end_nudge_median_abs_hours']:.1f} hrs"),
        ]),
        ("Overall (4 outputs combined)", [
            ("Mean fields correct out of 4", f"{m['overall']['mean_fields_correct_of_4']:.2f}"),
            ("Records with all 4 correct", f"{m['overall']['pct_all_4_correct']:.1%}"),
            ("Records with >=2 correct", f"{m['overall']['pct_at_least_2_correct']:.1%}"),
            ("Records with 0 correct", f"{m['overall']['pct_0_correct']:.1%}"),
        ]),
    ]
    for title, kvs in sections:
        ws.cell(row=r, column=1, value=title).font = sub_font
        r += 1
        for k, v in kvs:
            ws.cell(row=r, column=1, value=k).font = normal_font
            ws.cell(row=r, column=2, value=v).font = normal_font
            r += 1
        r += 1

    ws.cell(row=r, column=1, value="Error analysis notes").font = sub_font
    r += 1
    note = report["error_analysis"]["note"]
    ws.cell(row=r, column=1, value=note).font = normal_font
    ws.cell(row=r, column=1).alignment = Alignment(wrap_text=True)
    ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=6)
    ws.row_dimensions[r].height = 60
    ws.column_dimensions["A"].width = 45
    ws.column_dimensions["B"].width = 20

    # ---- Sheet 2: Prediction Review ----
    ws2 = wb.create_sheet("Prediction Review")
    columns = [
        ("Record", "record_id", 10), ("Resident", "resident_id", 10),
        ("Past Bookings\n(facility / day / use time / booked at)", "past_bookings", 42),
        ("Pred: Facility", "pred_facility", 15), ("Pred: Day", "pred_day", 9),
        ("Pred: Use Time", "pred_hour", 11), ("Pred: Nudge Time", "pred_nudge", 16),
        ("Actual: Facility", "actual_facility", 15), ("Actual: Day", "actual_day", 9),
        ("Actual: Use Time", "actual_hour", 11), ("Actual: Booked At", "actual_booked_at", 16),
        ("Facility Match", "facility_match", 12), ("Day Match", "day_match", 10),
        ("Hour Match (+/-1h)", "hour_match", 14), ("Nudge Match", "nudge_match", 11),
        ("Score", "score", 8),
    ]
    header_fill = PatternFill("solid", fgColor="1F3864")
    header_font_w = Font(name="Arial", bold=True, size=10, color="FFFFFF")
    thin = Side(style="thin", color="CCCCCC")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)

    for c, (label, _, width) in enumerate(columns, start=1):
        cell = ws2.cell(row=1, column=c, value=label)
        cell.font = header_font_w
        cell.fill = header_fill
        cell.alignment = Alignment(wrap_text=True, vertical="center", horizontal="center")
        ws2.column_dimensions[get_column_letter(c)].width = width
    ws2.freeze_panes = "A2"
    ws2.auto_filter.ref = f"A1:{get_column_letter(len(columns))}1"

    yes_fill = PatternFill("solid", fgColor="C6EFCE")
    no_fill = PatternFill("solid", fgColor="FFC7CE")
    yes_font = Font(name="Arial", size=10, color="006100")
    no_font = Font(name="Arial", size=10, color="9C0006")
    plain_font = Font(name="Arial", size=10)

    match_cols = {"facility_match", "day_match", "hour_match", "nudge_match"}

    for ridx, row in enumerate(rows, start=2):
        for c, (_, key, _) in enumerate(columns, start=1):
            val = row[key]
            cell = ws2.cell(row=ridx, column=c, value=val)
            cell.border = border
            cell.alignment = Alignment(wrap_text=(key == "past_bookings"), vertical="top")
            if key in match_cols:
                if val == "YES":
                    cell.fill = yes_fill
                    cell.font = yes_font
                else:
                    cell.fill = no_fill
                    cell.font = no_font
            elif key == "score":
                cell.font = Font(name="Arial", size=10, bold=True)
            else:
                cell.font = plain_font

    wb.save("outputs/prediction_review.xlsx")
    print(f"Saved outputs/prediction_review.xlsx with {len(rows):,} reviewed records.")


if __name__ == "__main__":
    main()
