"""Train, compare and save the credit-default pipelines.

The holdout is the latest 20% of loans by disbursement date, so a later vintage
is never used to fit a score that would have been issued earlier. Cross-validation
inside the development window is stratified because the default rate is about 1.6%.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
import joblib

from src.features import build_feature_table
from src.preprocessing import (
    CAP_COLUMNS,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    ColumnCapper,
)
from src.utils import (
    DATA_PROCESSED,
    F_BETA,
    FIGURES_DIR,
    MODELS_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
    ensure_dirs,
    write_json,
)

warnings.filterwarnings("ignore", category=UserWarning)
sns.set_theme(style="whitegrid", context="notebook")


def make_preprocessor() -> ColumnTransformer:
    numeric = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                    min_frequency=30,
                ),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric, NUMERIC_FEATURES),
            ("cat", categorical, CATEGORICAL_FEATURES),
        ]
    )


def make_pipeline(estimator) -> Pipeline:
    preprocess = Pipeline(
        steps=[
            ("cap", ColumnCapper(columns=CAP_COLUMNS, upper=0.99)),
            ("columns", make_preprocessor()),
        ]
    )
    return Pipeline(steps=[("preprocess", preprocess), ("clf", estimator)])


def chronological_split(frame: pd.DataFrame, test_fraction: float = 0.2):
    ordered = frame.sort_values(["disbursement_date", "tbl_loan_id"]).reset_index(drop=True)
    cut_index = int(len(ordered) * (1 - test_fraction))
    cut_date = ordered.loc[cut_index, "disbursement_date"]
    development = ordered.loc[ordered["disbursement_date"] < cut_date].copy()
    test = ordered.loc[ordered["disbursement_date"] >= cut_date].copy()
    if development["target"].nunique() < 2 or test["target"].nunique() < 2:
        raise RuntimeError("Time split produced a fold with a single class.")
    return development, test, pd.Timestamp(cut_date)


def feature_matrix(frame: pd.DataFrame) -> pd.DataFrame:
    columns = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    return frame[columns].copy()


def metric_bundle(y_true, proba, threshold: float) -> dict:
    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    predicted = (proba >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, predicted)),
        "precision_default": float(precision_score(y_true, predicted, pos_label=1, zero_division=0)),
        "recall_default": float(recall_score(y_true, predicted, pos_label=1, zero_division=0)),
        "f1_default": float(fbeta_score(y_true, predicted, beta=1, pos_label=1, zero_division=0)),
        "f2_default": float(fbeta_score(y_true, predicted, beta=F_BETA, pos_label=1, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "average_precision": float(average_precision_score(y_true, proba)),
        "threshold": float(threshold),
        "flag_rate": float(predicted.mean()),
        "defaults": int(y_true.sum()),
        "loans": int(len(y_true)),
    }


def best_fbeta_threshold(y_true, proba, beta: float = F_BETA) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    if len(thresholds) == 0:
        return 0.5
    beta_sq = beta ** 2
    precision = precision[:-1]
    recall = recall[:-1]
    score = (1 + beta_sq) * precision * recall / (beta_sq * precision + recall + 1e-12)
    return float(thresholds[int(np.nanargmax(score))])


def _xgb(scale_pos_weight: float, **kwargs) -> XGBClassifier:
    params = dict(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=1,
        objective="binary:logistic",
        eval_metric="logloss",
        scale_pos_weight=scale_pos_weight,
        random_state=RANDOM_STATE,
        n_jobs=4,
        tree_method="hist",
    )
    params.update(kwargs)
    return XGBClassifier(**params)


def candidate_estimators(scale_pos_weight: float) -> dict:
    return {
        "logistic_regression": LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            solver="lbfgs",
            random_state=RANDOM_STATE,
        ),
        "decision_tree": DecisionTreeClassifier(
            class_weight="balanced",
            max_depth=6,
            min_samples_leaf=40,
            random_state=RANDOM_STATE,
        ),
        "random_forest": RandomForestClassifier(
            class_weight="balanced_subsample",
            n_estimators=120,
            max_depth=10,
            min_samples_leaf=20,
            random_state=RANDOM_STATE,
            n_jobs=4,
        ),
        "xgboost": _xgb(scale_pos_weight),
    }


def cross_validated_auc(pipeline: Pipeline, X: pd.DataFrame, y: pd.Series) -> dict:
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_score(pipeline, X, y, cv=cv, scoring="roc_auc", n_jobs=1)
    return {
        "roc_auc_mean": float(scores.mean()),
        "roc_auc_std": float(scores.std()),
        "roc_auc_folds": [float(score) for score in scores],
    }


def tune_xgboost(X: pd.DataFrame, y: pd.Series, scale_pos_weight: float) -> dict:
    pipeline = make_pipeline(_xgb(scale_pos_weight))
    search = GridSearchCV(
        pipeline,
        param_grid={
            "clf__max_depth": [3, 5],
            "clf__learning_rate": [0.05, 0.1],
            "clf__min_child_weight": [1, 10],
        },
        scoring="roc_auc",
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE),
        n_jobs=1,
        refit=True,
    )
    search.fit(X, y)
    return {
        "best_params": {key: _plain(value) for key, value in search.best_params_.items()},
        "best_cv_roc_auc": float(search.best_score_),
        "estimator": search.best_estimator_,
    }


def _plain(value):
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def choose_model(cv_table: pd.DataFrame) -> str:
    """Prefer ranking quality, then the operating point the lender can act on.

    Accuracy is ignored. A model within 0.01 ROC-AUC of the leader wins if its
    calibration-free F2 (threshold 0.5 is not used here; F2 is computed later)
    is not the selection key. Selection itself is cross-validated ROC-AUC.
    """
    return str(cv_table.sort_values(["roc_auc_mean", "model"], ascending=[False, True]).iloc[0]["model"])


def fit_and_score_test(estimators: dict, X_dev, y_dev, X_test, y_test) -> tuple[dict, dict]:
    fitted = {}
    test_scores = {}
    for name, estimator in estimators.items():
        pipeline = make_pipeline(estimator)
        pipeline.fit(X_dev, y_dev)
        proba = pipeline.predict_proba(X_test)[:, 1]
        fitted[name] = pipeline
        test_scores[name] = {
            "at_0_5": metric_bundle(y_test, proba, 0.5),
            "proba": proba,
        }
    return fitted, test_scores


def operating_point(pipeline: Pipeline, X_dev, y_dev, X_test, y_test) -> tuple[Pipeline, float, dict, dict]:
    """Tune the threshold on a stratified slice of development data, then refit."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    # One stratified 80/20 cut: first fold's validation indices are the calibration slice.
    fit_idx, cal_idx = next(cv.split(X_dev, y_dev))
    calibrator = clone(pipeline)
    calibrator.fit(X_dev.iloc[fit_idx], y_dev.iloc[fit_idx])
    cal_proba = calibrator.predict_proba(X_dev.iloc[cal_idx])[:, 1]
    threshold = best_fbeta_threshold(y_dev.iloc[cal_idx], cal_proba, beta=F_BETA)
    calibration_metrics = metric_bundle(y_dev.iloc[cal_idx], cal_proba, threshold)
    refit = clone(pipeline)
    refit.fit(X_dev, y_dev)
    test_proba = refit.predict_proba(X_test)[:, 1]
    test_metrics = metric_bundle(y_test, test_proba, threshold)
    return refit, threshold, calibration_metrics, test_metrics


def permutation_importance_table(pipeline: Pipeline, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Shuffle one raw column at a time.

    sklearn's permutation helper would turn the frame into an array and drop the
    column names the ColumnTransformer is fitted on, so the shuffle stays in pandas.
    """
    sample = X.copy()
    sample["_y"] = np.asarray(y)
    if len(sample) > 4000:
        defaults = sample.loc[sample["_y"] == 1]
        goods = sample.loc[sample["_y"] == 0].sample(
            n=min(3500, int((sample["_y"] == 0).sum())),
            random_state=RANDOM_STATE,
        )
        sample = pd.concat([defaults, goods], ignore_index=True)
    y_sample = sample.pop("_y")
    baseline = roc_auc_score(y_sample, pipeline.predict_proba(sample)[:, 1])
    rng = np.random.default_rng(RANDOM_STATE)
    rows = []
    for column in sample.columns:
        drops = []
        original = sample[column].to_numpy().copy()
        for _ in range(4):
            sample[column] = rng.permutation(original)
            score = roc_auc_score(y_sample, pipeline.predict_proba(sample)[:, 1])
            drops.append(baseline - score)
        sample[column] = original
        rows.append(
            {
                "feature": column,
                "importance_mean": float(np.mean(drops)),
                "importance_std": float(np.std(drops)),
            }
        )
    return pd.DataFrame(rows).sort_values("importance_mean", ascending=False)


def plot_roc(curves: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, (fpr, tpr, auc) in curves.items():
        ax.plot(fpr, tpr, label=f"{name} (AUC {auc:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="0.6", label="chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate (recall on defaults)")
    ax.set_title("Held-out ROC curves")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_confusion(y_true, proba, threshold: float, path: Path, model_name: str) -> None:
    predicted = (np.asarray(proba) >= threshold).astype(int)
    matrix = confusion_matrix(y_true, predicted, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["repaid", "default"],
        yticklabels=["repaid", "default"],
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"{model_name} at threshold {threshold:.3f}")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_importance(table: pd.DataFrame, path: Path) -> None:
    top = table.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(top["feature"], top["importance_mean"], xerr=top["importance_std"], color="#1f4e79")
    ax.set_xlabel("Drop in ROC-AUC when shuffled")
    ax.set_title("Permutation importance on a held-out sample")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def engineered_associations(development: pd.DataFrame) -> dict:
    from scipy.stats import pointbiserialr

    engineered = [
        "interest_amount",
        "repayment_ratio",
        "loan_month",
        "loan_dow",
        "prior_loan_count",
        "prior_default_rate",
        "prior_avg_amount",
        "prior_avg_duration",
        "days_since_prev_loan",
        "inflation",
        "exchange_rate",
        "real_interest_rate",
        "deposit_interest_rate",
        "lending_interest_rate",
        "unemployment",
        "n_lenders",
        "log_amount",
        "duration",
    ]
    rows = []
    y = development["target"].astype(float)
    for column in engineered:
        values = pd.to_numeric(development[column], errors="coerce")
        mask = values.notna()
        if mask.sum() < 30 or values[mask].nunique() < 2:
            continue
        corr, pvalue = pointbiserialr(y[mask], values[mask])
        rows.append({"feature": column, "point_biserial": float(corr), "p_value": float(pvalue)})
    table = pd.DataFrame(rows).sort_values("point_biserial", key=lambda s: s.abs(), ascending=False)
    top = table.iloc[0].to_dict() if len(table) else {}
    return {"ranked": table.to_dict(orient="records"), "strongest_numeric": top}


def save_artifacts(
    pipeline: Pipeline,
    threshold: float,
    model_name: str,
    snapshot: pd.DataFrame,
    macro_wide: pd.DataFrame,
    spec: dict,
) -> None:
    preprocess = pipeline.named_steps["preprocess"]
    estimator = pipeline.named_steps["clf"]
    joblib.dump(preprocess, MODELS_DIR / "pipeline.pkl")
    joblib.dump(estimator, MODELS_DIR / "best_model.pkl")
    joblib.dump(pipeline, MODELS_DIR / "full_pipeline.pkl")
    snapshot.to_csv(MODELS_DIR / "customer_history.csv", index=False)
    macro_wide.to_csv(MODELS_DIR / "macro_lookup.csv", index=False)
    spec["model_name"] = model_name
    spec["threshold"] = threshold
    spec["positive_class"] = "default (target = 1)"
    spec["decision_rule"] = (
        "Flag the application when default_probability >= threshold. "
        "The threshold maximises F2 on a stratified calibration slice so missed defaults "
        "count more than false alarms."
    )
    write_json(MODELS_DIR / "feature_spec.json", spec)


def train_and_evaluate() -> dict:
    ensure_dirs()
    print("Building features...")
    featured, macro_wide, snapshot, build_report = build_feature_table()
    featured.to_csv(DATA_PROCESSED / "loans_featured.csv", index=False)
    write_json(REPORTS_DIR / "cleaning_summary.json", build_report)

    development, test, cut_date = chronological_split(featured)
    X_dev, y_dev = feature_matrix(development), development["target"].astype(int)
    X_test, y_test = feature_matrix(test), test["target"].astype(int)
    scale_pos_weight = float((y_dev == 0).sum() / max(int((y_dev == 1).sum()), 1))

    print(f"Development loans {len(X_dev):,} through {cut_date.date()} | test {len(X_test):,}")
    print(f"Default rate development {y_dev.mean():.4f} | test {y_test.mean():.4f}")

    cv_rows = []
    estimators = candidate_estimators(scale_pos_weight)
    for name, estimator in estimators.items():
        print(f"Cross-validating {name}...")
        scores = cross_validated_auc(make_pipeline(estimator), X_dev, y_dev)
        scores["model"] = name
        cv_rows.append(scores)
        print(f"  ROC-AUC {scores['roc_auc_mean']:.4f} ± {scores['roc_auc_std']:.4f}")

    print("Tuning xgboost...")
    tuned = tune_xgboost(X_dev, y_dev, scale_pos_weight)
    print(f"  tuned ROC-AUC {tuned['best_cv_roc_auc']:.4f} params {tuned['best_params']}")
    baseline_auc = next(row["roc_auc_mean"] for row in cv_rows if row["model"] == "xgboost")
    cv_rows.append(
        {
            "model": "xgboost_tuned",
            "roc_auc_mean": tuned["best_cv_roc_auc"],
            "roc_auc_std": None,
            "roc_auc_folds": None,
        }
    )

    cv_table = pd.DataFrame(cv_rows)
    winner_name = choose_model(cv_table)
    print(f"Selected {winner_name} on cross-validated ROC-AUC")

    if winner_name == "xgboost_tuned":
        winner_pipeline = tuned["estimator"]
    else:
        winner_pipeline = make_pipeline(estimators[winner_name])
        winner_pipeline.fit(X_dev, y_dev)

    # Threshold from a calibration slice, then refit on all development loans.
    print("Setting the F2 threshold...")
    winner_pipeline, threshold, calibration_metrics, chosen_test = operating_point(
        winner_pipeline, X_dev, y_dev, X_test, y_test
    )

    print("Scoring every model on the held-out vintage...")
    fitted, test_pack = fit_and_score_test(estimators, X_dev, y_dev, X_test, y_test)
    # The tuned booster is already the search refit; score it directly, then
    # replace the saved winner with the threshold-refit pipeline.
    tuned_proba = tuned["estimator"].predict_proba(X_test)[:, 1]
    test_pack["xgboost_tuned"] = {
        "at_0_5": metric_bundle(y_test, tuned_proba, 0.5),
        "proba": tuned_proba,
    }
    fitted["xgboost_tuned"] = tuned["estimator"]

    heldout_at_half = {
        name: {key: value for key, value in pack["at_0_5"].items()}
        for name, pack in test_pack.items()
    }
    # Operating threshold is defined for the chosen model. Also show each model
    # at 0.5 so the accuracy trap is visible in the same table.
    chosen_test_proba = winner_pipeline.predict_proba(X_test)[:, 1]

    print("Permutation importance...")
    importance = permutation_importance_table(winner_pipeline, X_test, y_test)
    importance.to_csv(REPORTS_DIR / "permutation_importance.csv", index=False)
    associations = engineered_associations(development)

    curves = {}
    for name, pack in test_pack.items():
        fpr, tpr, _ = roc_curve(y_test, pack["proba"])
        curves[name] = (fpr, tpr, pack["at_0_5"]["roc_auc"])
    fpr, tpr, _ = roc_curve(y_test, chosen_test_proba)
    curves[f"{winner_name} (saved)"] = (fpr, tpr, chosen_test["roc_auc"])
    plot_roc(curves, FIGURES_DIR / "roc_curves.png")
    plot_confusion(y_test, chosen_test_proba, threshold, FIGURES_DIR / "confusion_matrix.png", winner_name)
    plot_importance(importance, FIGURES_DIR / "feature_importance.png")

    precision, recall, _ = precision_recall_curve(y_test, chosen_test_proba)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(recall, precision, color="#1f4e79")
    ax.set_xlabel("Recall on defaults")
    ax.set_ylabel("Precision on defaults")
    ax.set_title(f"Held-out precision-recall ({winner_name})")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "precision_recall.png", dpi=120)
    plt.close(fig)

    spec = {
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "cap_columns": CAP_COLUMNS,
        "loan_types": sorted(development["loan_type"].dropna().unique().tolist()),
        "countries": sorted(featured["country_id"].dropna().unique().tolist()),
        "column_transformer": {
            "numeric": "median impute, then standardise",
            "categorical": "most-frequent impute, then one-hot with min_frequency 30 and unknown categories ignored",
            "before_columns": "cap log amount, interest, prior averages and days since previous loan at the training 99th percentile",
        },
        "split": {
            "development_end_exclusive": str(cut_date.date()),
            "development_loans": int(len(development)),
            "test_loans": int(len(test)),
            "development_default_rate": float(y_dev.mean()),
            "test_default_rate": float(y_test.mean()),
            "scheme": "chronological holdout; stratified 3-fold CV inside development",
        },
    }
    save_artifacts(winner_pipeline, threshold, winner_name, snapshot, macro_wide, spec)

    strongest = associations["strongest_numeric"]
    summary = {
        "chosen_model": winner_name,
        "selection_rule": "Highest stratified 3-fold ROC-AUC on loans disbursed before the holdout cut. Accuracy was not used.",
        "threshold": threshold,
        "threshold_rule": f"Maximise F{F_BETA:g} on a stratified 20% calibration slice of the development window, then refit on all development loans.",
        "scale_pos_weight": scale_pos_weight,
        "xgboost_baseline_cv_roc_auc": baseline_auc,
        "xgboost_tuned_cv_roc_auc": tuned["best_cv_roc_auc"],
        "xgboost_tuned_params": tuned["best_params"],
        "tuning_delta_roc_auc": float(tuned["best_cv_roc_auc"] - baseline_auc),
        "cross_validation": cv_rows,
        "heldout_at_threshold_0_5": heldout_at_half,
        "chosen_calibration": calibration_metrics,
        "chosen_heldout": chosen_test,
        "strongest_engineered_numeric_feature": strongest,
        "top_permutation_features": importance.head(8).to_dict(orient="records"),
        "class_balance": {
            "loan_default_rate": build_report["cleaning"]["loan_default_rate"],
            "always_repaid_accuracy": float(1 - build_report["cleaning"]["loan_default_rate"]),
        },
    }
    write_json(REPORTS_DIR / "metrics.json", summary)
    print(
        "Held-out recall {recall:.3f} precision {precision:.3f} ROC-AUC {auc:.3f} at threshold {thr:.3f}".format(
            recall=chosen_test["recall_default"],
            precision=chosen_test["precision_default"],
            auc=chosen_test["roc_auc"],
            thr=threshold,
        )
    )
    return summary


if __name__ == "__main__":
    train_and_evaluate()
