"""Tables used by the exploratory notebooks. Modelling lives in src.train."""

from __future__ import annotations

import pandas as pd
from scipy.stats import chi2_contingency, pointbiserialr

from src.preprocessing import MACRO_MODEL_FEATURES


def dataset_overview(raw: pd.DataFrame) -> dict:
    return {
        "rows": int(len(raw)),
        "columns": int(raw.shape[1]),
        "customers": int(raw["customer_id"].nunique()),
        "loans": int(raw["tbl_loan_id"].nunique()),
        "lenders": int(raw["lender_id"].nunique()),
        "countries": sorted(raw["country_id"].unique().tolist()),
        "row_default_rate": float(raw["target"].mean()),
        "missing": {column: int(raw[column].isna().sum()) for column in raw.columns},
        "dtypes": {column: str(dtype) for column, dtype in raw.dtypes.items()},
    }


def default_rate_table(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    table = (
        frame.groupby(column, dropna=False)["target"]
        .agg(loans="size", defaults="sum", default_rate="mean")
        .sort_values("default_rate", ascending=False)
        .reset_index()
    )
    table["default_rate"] = table["default_rate"].round(4)
    return table


def chi_square(frame: pd.DataFrame, column: str) -> dict:
    counts = pd.crosstab(frame[column], frame["target"])
    chi2, pvalue, dof, _ = chi2_contingency(counts)
    n = counts.to_numpy().sum()
    cramers_v = (chi2 / (n * (min(counts.shape) - 1))) ** 0.5
    return {
        "feature": column,
        "chi2": float(chi2),
        "p_value": float(pvalue),
        "dof": int(dof),
        "cramers_v": float(cramers_v),
        "crosstab": counts,
    }


def point_biserial_table(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    rows = []
    y = frame["target"].astype(float)
    for column in columns:
        values = pd.to_numeric(frame[column], errors="coerce")
        mask = values.notna()
        if values[mask].nunique() < 2:
            continue
        corr, pvalue = pointbiserialr(y[mask], values[mask])
        rows.append({"feature": column, "point_biserial_r": corr, "p_value": pvalue, "abs_r": abs(corr)})
    return pd.DataFrame(rows).sort_values("abs_r", ascending=False).drop(columns="abs_r").reset_index(drop=True)


def collinear_pairs(frame: pd.DataFrame, columns: list[str], threshold: float = 0.8) -> pd.DataFrame:
    corr = frame[columns].apply(pd.to_numeric, errors="coerce").corr()
    pairs = []
    for i, left in enumerate(columns):
        for right in columns[i + 1 :]:
            value = corr.loc[left, right]
            if pd.notna(value) and abs(value) >= threshold:
                pairs.append({"feature_a": left, "feature_b": right, "correlation": float(value)})
    if not pairs:
        return pd.DataFrame(columns=["feature_a", "feature_b", "correlation"])
    return pd.DataFrame(pairs).sort_values("correlation", key=lambda s: s.abs(), ascending=False)


NUMERIC_EDA_COLUMNS = [
    "Total_Amount",
    "Total_Amount_to_Repay",
    "interest_amount",
    "repayment_ratio",
    "duration",
    "n_lenders",
    "prior_loan_count",
    "prior_default_rate",
    "prior_avg_amount",
    "days_since_prev_loan",
    "loan_month",
    *MACRO_MODEL_FEATURES,
]
