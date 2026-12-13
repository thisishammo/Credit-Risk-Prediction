"""Load the loan and macro extracts and collapse co-funded loans to one row."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.utils import DURATION_CEILING_DAYS, LOANS_FILE, MACRO_FILE

# Indicators we keep as model features. Precipitation is constant for Kenya,
# fossil-fuel use stops in 2014, and the interest-rate spread is lending minus
# deposit, so those three are reshaped for the audit and then left out of the model.
MACRO_MODEL_FEATURES = [
    "inflation",
    "exchange_rate",
    "real_interest_rate",
    "deposit_interest_rate",
    "lending_interest_rate",
    "unemployment",
]

INDICATOR_MAP = {
    "Inflation, consumer prices (annual %)": "inflation",
    "Official exchange rate (LCU per US$, period average)": "exchange_rate",
    "Real interest rate (%)": "real_interest_rate",
    "Average precipitation in depth (mm per year)": "precipitation",
    "Deposit interest rate (%)": "deposit_interest_rate",
    "Lending interest rate (%)": "lending_interest_rate",
    "Interest rate spread (lending rate minus deposit rate, %)": "interest_rate_spread",
    "Fossil fuel energy consumption (% of total)": "fossil_fuel_energy",
    "Unemployment rate": "unemployment",
}

NUMERIC_FEATURES = [
    "log_amount",
    "interest_amount",
    "repayment_ratio",
    "duration",
    "loan_month",
    "loan_dow",
    "n_lenders",
    "prior_loan_count",
    "prior_default_rate",
    "prior_avg_amount",
    "prior_avg_duration",
    "days_since_prev_loan",
    *MACRO_MODEL_FEATURES,
]

CATEGORICAL_FEATURES = [
    "loan_type",
    "New_versus_Repeat",
    "duration_bin",
]

CAP_COLUMNS = [
    "log_amount",
    "interest_amount",
    "prior_avg_amount",
    "prior_avg_duration",
    "days_since_prev_loan",
]


class ColumnCapper(BaseEstimator, TransformerMixin):
    """Cap selected columns at a quantile learned on the fit fold only."""

    def __init__(self, columns: list[str] | None = None, upper: float = 0.99):
        self.columns = columns if columns is not None else CAP_COLUMNS
        self.upper = upper

    def fit(self, X, y=None):
        frame = _as_frame(X)
        self.caps_ = {}
        for column in self.columns:
            if column not in frame.columns:
                continue
            values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
            if np.isfinite(values).any():
                self.caps_[column] = float(np.nanquantile(values, self.upper))
        return self

    def transform(self, X):
        frame = _as_frame(X).copy()
        for column, cap in self.caps_.items():
            if column in frame.columns:
                values = pd.to_numeric(frame[column], errors="coerce")
                frame[column] = np.minimum(values, cap)
        return frame


def _as_frame(X) -> pd.DataFrame:
    if isinstance(X, pd.DataFrame):
        return X
    raise TypeError("ColumnCapper expects a pandas DataFrame with named columns.")


def load_loans(path: Path | None = None) -> pd.DataFrame:
    frame = pd.read_csv(path or LOANS_FILE)
    return frame


def load_macro(path: Path | None = None) -> pd.DataFrame:
    frame = pd.read_csv(path or MACRO_FILE)
    return frame


def _iqr_upper_count(series: pd.Series) -> dict:
    q1 = float(series.quantile(0.25))
    q3 = float(series.quantile(0.75))
    iqr = q3 - q1
    upper = q3 + 1.5 * iqr
    return {
        "q1": q1,
        "q3": q3,
        "upper_fence": upper,
        "n_above_fence": int((series > upper).sum()),
        "p99": float(series.quantile(0.99)),
        "max": float(series.max()),
    }


def clean_loans(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Parse dates, audit duplicates, and collapse each loan to one row.

    A loan funded by two lenders is two rows that share ``tbl_loan_id`` and
    differ on ``lender_id``. Those rows are co-funding records, not duplicates.
    The target is a property of the loan, so the modelling table keeps the
    worst label when the two lender rows disagree.
    """
    frame = raw.copy()
    n_rows = int(len(frame))
    frame["disbursement_date"] = pd.to_datetime(frame["disbursement_date"], errors="coerce")
    frame["due_date"] = pd.to_datetime(frame["due_date"], errors="coerce")
    date_mismatch = int(
        ((frame["due_date"] - frame["disbursement_date"]).dt.days != frame["duration"]).sum()
    )
    invalid_dates = int(frame["disbursement_date"].isna().sum() + frame["due_date"].isna().sum())

    exact_duplicates = int(frame.duplicated().sum())
    id_duplicates = int(frame["ID"].duplicated().sum())
    lenders_per_loan = frame.groupby("tbl_loan_id")["lender_id"].nunique()
    cofunded_loans = int((lenders_per_loan > 1).sum())
    conflicting_target = int(frame.groupby("tbl_loan_id")["target"].nunique().gt(1).sum())
    conflicting_repeat_flag = int(
        frame.groupby("tbl_loan_id")["New_versus_Repeat"].nunique().gt(1).sum()
    )

    # Primary funder row first, so "first" aggregations follow the largest share.
    ordered = frame.sort_values(
        ["tbl_loan_id", "Lender_portion_Funded"], ascending=[True, False]
    )
    loans = ordered.groupby("tbl_loan_id", as_index=False).agg(
        customer_id=("customer_id", "first"),
        country_id=("country_id", "first"),
        loan_type=("loan_type", "first"),
        Total_Amount=("Total_Amount", "first"),
        Total_Amount_to_Repay=("Total_Amount_to_Repay", "first"),
        disbursement_date=("disbursement_date", "first"),
        due_date=("due_date", "first"),
        duration=("duration", "first"),
        New_versus_Repeat=("New_versus_Repeat", "first"),
        n_lenders=("lender_id", "nunique"),
        target=("target", "max"),
        target_nunique=("target", "nunique"),
    )
    # Short-term book: a handful of terms run past a year. Cap the numeric
    # duration with a fixed product rule (not a quantile estimated from y).
    loans["duration_raw"] = loans["duration"]
    loans["duration_capped_flag"] = (loans["duration"] > DURATION_CEILING_DAYS).astype(int)
    loans["duration"] = loans["duration"].clip(upper=DURATION_CEILING_DAYS)

    report = {
        "rows": n_rows,
        "columns": int(raw.shape[1]),
        "customers": int(frame["customer_id"].nunique()),
        "loans": int(frame["tbl_loan_id"].nunique()),
        "lenders": int(frame["lender_id"].nunique()),
        "countries": sorted(frame["country_id"].dropna().unique().tolist()),
        "exact_duplicate_rows": exact_duplicates,
        "duplicate_ids": id_duplicates,
        "cofunded_loans": cofunded_loans,
        "rows_belonging_to_cofunded_loans": int(
            frame["tbl_loan_id"].isin(lenders_per_loan[lenders_per_loan > 1].index).sum()
        ),
        "loans_with_conflicting_target": conflicting_target,
        "loans_with_conflicting_new_repeat_flag": conflicting_repeat_flag,
        "invalid_dates": invalid_dates,
        "duration_date_mismatches": date_mismatch,
        "missing_by_column": {column: int(raw[column].isna().sum()) for column in raw.columns},
        "date_columns_stored_as_text": ["disbursement_date", "due_date"],
        "row_default_rate": float(frame["target"].mean()),
        "loan_default_rate": float(loans["target"].mean()),
        "loan_defaults": int(loans["target"].sum()),
        "loan_rows_after_collapse": int(len(loans)),
        "duration_above_ceiling": int(loans["duration_capped_flag"].sum()),
        "duration_ceiling_days": DURATION_CEILING_DAYS,
        "amount_outlier_screen": _iqr_upper_count(loans["Total_Amount"]),
        "duration_outlier_screen": _iqr_upper_count(loans["duration_raw"]),
        "zero_repay_rows": int((frame["Total_Amount_to_Repay"] == 0).sum()),
        "repay_below_principal_rows": int(
            (frame["Total_Amount_to_Repay"] < frame["Total_Amount"]).sum()
        ),
        "treatment": {
            "duplicates": "No exact duplicate rows. Co-funded loans collapsed to one row per tbl_loan_id; n_lenders retained.",
            "conflicting_target": "If lender rows disagree, the loan is labelled default (max). This happened on 2 loans.",
            "outliers": (
                "No rows deleted for extreme amounts. Total_Amount is log-transformed and "
                "money-like features are capped at the training-fold 99th percentile inside the pipeline. "
                f"Duration above {DURATION_CEILING_DAYS} days is clipped by a fixed product rule."
            ),
            "missing_loans": "The loan extract has no missing values, so no loan row was dropped or imputed for nulls.",
            "missing_macro": "Macro gaps are interpolated inside each country-series and the latest published year is carried forward.",
        },
    }
    return loans, report


def reshape_macro(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Unpivot YR2001..YR2023 so indicators join to a loan on country and year."""
    year_columns = [column for column in raw.columns if str(column).startswith("YR")]
    long = raw.melt(
        id_vars=["Country", "Indicator"],
        value_vars=year_columns,
        var_name="year_label",
        value_name="value",
    )
    long["year"] = long["year_label"].str.replace("YR", "", regex=False).astype(int)
    long["value"] = pd.to_numeric(long["value"], errors="coerce")
    unknown = sorted(set(long["Indicator"].unique()) - set(INDICATOR_MAP))
    if unknown:
        raise ValueError(f"Unmapped macro indicators: {unknown}")
    long["indicator_key"] = long["Indicator"].map(INDICATOR_MAP)

    gap_before = (
        long.groupby("indicator_key")["value"]
        .apply(lambda s: int(s.isna().sum()))
        .to_dict()
    )
    filled = []
    for (_, _), part in long.groupby(["Country", "indicator_key"], sort=False):
        part = part.sort_values("year").copy()
        # Internal gaps only. Leading blanks stay blank so we do not copy a future print.
        part["value"] = part["value"].interpolate(method="linear", limit_area="inside")
        filled.append(part)
    long = pd.concat(filled, ignore_index=True)
    wide = (
        long.pivot_table(
            index=["Country", "year"],
            columns="indicator_key",
            values="value",
            aggfunc="mean",
        )
        .reset_index()
    )
    wide.columns.name = None

    # Carry the last published year forward so a 2024 disbursement can be scored
    # before that year's FRED print exists. Do not back-fill.
    completed = []
    last_published = int(wide["year"].max())
    for country, part in wide.groupby("Country", sort=False):
        part = part.set_index("year").sort_index()
        part = part.reindex(range(int(part.index.min()), last_published + 2))
        part = part.ffill()
        part["Country"] = country
        completed.append(part.reset_index(names="year"))
    wide = pd.concat(completed, ignore_index=True)
    gap_after = {
        column: int(wide[column].isna().sum())
        for column in wide.columns
        if column not in {"Country", "year"}
    }
    report = {
        "shape_wide_raw": [int(raw.shape[0]), int(raw.shape[1])],
        "year_columns": year_columns,
        "shape_long": [int(len(long)), 5],
        "nulls_before_fill": gap_before,
        "nulls_after_fill_country_year_rows": gap_after,
        "countries": sorted(wide["Country"].unique().tolist()),
        "join_keys": ["country_id = Country", "disbursement year = year"],
        "dropped_from_model": {
            "precipitation": "Constant 630mm for Kenya, so it cannot separate defaults.",
            "fossil_fuel_energy": "Series ends in 2014, before this loan book.",
            "interest_rate_spread": "Defined as lending rate minus deposit rate.",
        },
    }
    return wide, report
