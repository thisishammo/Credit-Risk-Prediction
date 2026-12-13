"""Date, price, customer-history and macro features, built without future loans."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.preprocessing import MACRO_MODEL_FEATURES, clean_loans, load_loans, load_macro, reshape_macro

DURATION_BINS = [0, 7, 14, 30, 90, 10_000]
DURATION_LABELS = ["1-7 days", "8-14 days", "15-30 days", "31-90 days", "90+ days"]


def add_date_features(loans: pd.DataFrame) -> pd.DataFrame:
    frame = loans.copy()
    frame["loan_year"] = frame["disbursement_date"].dt.year.astype(int)
    frame["loan_month"] = frame["disbursement_date"].dt.month.astype(int)
    frame["loan_dow"] = frame["disbursement_date"].dt.dayofweek.astype(int)
    frame["duration_bin"] = pd.cut(
        frame["duration_raw"] if "duration_raw" in frame.columns else frame["duration"],
        bins=DURATION_BINS,
        labels=DURATION_LABELS,
        right=True,
    ).astype(str)
    return frame


def add_financial_features(loans: pd.DataFrame) -> pd.DataFrame:
    frame = loans.copy()
    principal = frame["Total_Amount"].astype(float)
    repay = frame["Total_Amount_to_Repay"].astype(float)
    frame["interest_amount"] = repay - principal
    # A zero amount to repay is not a real price; leave the ratio missing so the
    # training-fold median imputer fills it instead of teaching the model a zero fee.
    frame.loc[repay <= 0, "interest_amount"] = np.nan
    frame["repayment_ratio"] = np.where(principal > 0, repay / principal, np.nan)
    frame.loc[repay <= 0, "repayment_ratio"] = np.nan
    frame["log_amount"] = np.log1p(principal.clip(lower=0))
    return frame


def add_customer_history(loans: pd.DataFrame) -> pd.DataFrame:
    """Aggregates that use only loans disbursed before the current one.

    Rows are ordered by customer, disbursement date and loan id. The running
    sum of the target minus the current target is the count of earlier defaults,
    so a loan never sees its own label or a later loan.
    """
    frame = loans.sort_values(
        ["customer_id", "disbursement_date", "tbl_loan_id"]
    ).copy()
    grouped = frame.groupby("customer_id", sort=False)
    frame["prior_loan_count"] = grouped.cumcount()
    frame["prior_default_count"] = grouped["target"].cumsum() - frame["target"]
    frame["prior_default_rate"] = np.where(
        frame["prior_loan_count"] > 0,
        frame["prior_default_count"] / frame["prior_loan_count"],
        0.0,
    )
    prior_amount = grouped["Total_Amount"].cumsum() - frame["Total_Amount"]
    prior_duration = grouped["duration"].cumsum() - frame["duration"]
    count = frame["prior_loan_count"].replace(0, np.nan)
    frame["prior_avg_amount"] = prior_amount / count
    frame["prior_avg_duration"] = prior_duration / count
    frame["days_since_prev_loan"] = grouped["disbursement_date"].diff().dt.days
    return frame


def assert_history_is_causal(frame: pd.DataFrame) -> None:
    ordered = frame.sort_values(["customer_id", "disbursement_date", "tbl_loan_id"])
    first = ordered.groupby("customer_id", sort=False).head(1)
    if not (first["prior_loan_count"] == 0).all():
        raise AssertionError("First observed loan has a non-zero prior count.")
    if not (first["prior_default_count"] == 0).all():
        raise AssertionError("First observed loan includes its own target in history.")
    grouped = ordered.groupby("customer_id", sort=False)
    expected = grouped["target"].cumsum() - ordered["target"]
    if not np.array_equal(ordered["prior_default_count"].to_numpy(), expected.to_numpy()):
        raise AssertionError("prior_default_count does not match earlier loans only.")


def join_macro(loans: pd.DataFrame, macro_wide: pd.DataFrame) -> pd.DataFrame:
    macro = macro_wide.rename(columns={"Country": "country_id", "year": "loan_year"})
    merged = loans.merge(macro, on=["country_id", "loan_year"], how="left")
    return merged


def build_customer_snapshot(featured: pd.DataFrame) -> pd.DataFrame:
    """History a new application would see after the last loan in the extract."""
    ordered = featured.sort_values(["customer_id", "disbursement_date", "tbl_loan_id"])
    last = ordered.groupby("customer_id", as_index=False).tail(1).copy()
    prior_n = last["prior_loan_count"].astype(float)
    total_n = prior_n + 1.0
    prior_defaults = last["prior_default_count"].astype(float) + last["target"].astype(float)
    prior_amount_sum = last["prior_avg_amount"].fillna(0).astype(float) * prior_n + last["Total_Amount"].astype(float)
    prior_duration_sum = (
        last["prior_avg_duration"].fillna(0).astype(float) * prior_n + last["duration"].astype(float)
    )
    snapshot = pd.DataFrame(
        {
            "customer_id": last["customer_id"].astype(int).to_numpy(),
            "prior_loan_count": total_n.to_numpy(),
            "prior_default_rate": (prior_defaults / total_n).to_numpy(),
            "prior_avg_amount": (prior_amount_sum / total_n).to_numpy(),
            "prior_avg_duration": (prior_duration_sum / total_n).to_numpy(),
            "last_disbursement_date": last["disbursement_date"].dt.strftime("%Y-%m-%d").to_numpy(),
        }
    )
    return snapshot


def build_feature_table(
    loans_raw: pd.DataFrame | None = None,
    macro_raw: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    raw_loans = load_loans() if loans_raw is None else loans_raw
    raw_macro = load_macro() if macro_raw is None else macro_raw
    loans, cleaning_report = clean_loans(raw_loans)
    loans = add_date_features(loans)
    loans = add_financial_features(loans)
    loans = add_customer_history(loans)
    assert_history_is_causal(loans)
    macro_wide, macro_report = reshape_macro(raw_macro)
    featured = join_macro(loans, macro_wide)
    report = {"cleaning": cleaning_report, "macro": macro_report}
    snapshot = build_customer_snapshot(featured)
    return featured, macro_wide, snapshot, report


def application_frame(record: dict, snapshot: pd.DataFrame, macro_wide: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Turn one API payload into the same columns the pipeline was trained on."""
    disbursement = pd.Timestamp(record["disbursement_date"])
    duration = int(record["duration"])
    principal = float(record["Total_Amount"])
    repay = float(record["Total_Amount_to_Repay"])
    history_status = "new_customer"
    prior_loan_count = 0.0
    prior_default_rate = 0.0
    prior_avg_amount = np.nan
    prior_avg_duration = np.nan
    days_since = np.nan

    customer_id = record.get("customer_id")
    known = None
    if customer_id is not None and snapshot is not None and len(snapshot):
        matched = snapshot.loc[snapshot["customer_id"] == int(customer_id)]
        if len(matched):
            known = matched.iloc[0]
            history_status = "known_customer"

    repeat_flag = record["New_versus_Repeat"]
    if known is not None:
        prior_loan_count = float(known["prior_loan_count"])
        prior_default_rate = float(known["prior_default_rate"])
        prior_avg_amount = float(known["prior_avg_amount"])
        prior_avg_duration = float(known["prior_avg_duration"])
        last_date = pd.Timestamp(known["last_disbursement_date"])
        days_since = float((disbursement - last_date).days)
    elif repeat_flag == "Repeat Loan":
        # Unseen repeat borrower: leave history missing so the imputer applies
        # the training median instead of pretending the customer is new.
        history_status = "repeat_customer_not_in_history"
        prior_loan_count = np.nan
        prior_default_rate = np.nan

    interest = repay - principal
    ratio = repay / principal if principal > 0 else np.nan
    if repay <= 0:
        interest = np.nan
        ratio = np.nan

    duration_for_bin = duration
    duration_model = float(min(duration, 365))
    row = {
        "loan_type": record["loan_type"],
        "New_versus_Repeat": repeat_flag,
        "duration_bin": str(
            pd.cut(
                [duration_for_bin],
                bins=DURATION_BINS,
                labels=DURATION_LABELS,
                right=True,
            )[0]
        ),
        "log_amount": float(np.log1p(max(principal, 0.0))),
        "interest_amount": interest,
        "repayment_ratio": ratio,
        "duration": duration_model,
        "loan_month": int(disbursement.month),
        "loan_dow": int(disbursement.dayofweek),
        "n_lenders": int(record.get("n_lenders") or 1),
        "prior_loan_count": prior_loan_count,
        "prior_default_rate": prior_default_rate,
        "prior_avg_amount": prior_avg_amount,
        "prior_avg_duration": prior_avg_duration,
        "days_since_prev_loan": days_since,
        "country_id": record.get("country_id") or "Kenya",
        "loan_year": int(disbursement.year),
    }
    frame = pd.DataFrame([row])
    macro = macro_wide.rename(columns={"Country": "country_id", "year": "loan_year"})
    frame = frame.merge(macro, on=["country_id", "loan_year"], how="left")
    for column in MACRO_MODEL_FEATURES:
        if column not in frame.columns:
            frame[column] = np.nan
    return frame, history_status
