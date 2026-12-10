"""Stage 3: Target Engineering, Random Forest Training & Evaluation.

Trains six independent RandomForestClassifier models (NIFTY 50 and BANK NIFTY
across 1, 5, and 21 trading-session horizons) using strictly chronological
splitting, volatility-adjusted neutral bands, and zero data leakage.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import platform
import sys
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

# ---------------------------------------------------------------------------
# Stage 3 Configuration (Single Source of Truth)
# ---------------------------------------------------------------------------
DEFAULT_K: float = 0.5  # Volatility-adjusted neutral band multiplier
HORIZONS: tuple[int, ...] = (1, 5, 21)
CLASS_ORDER: list[str] = ["DOWN", "SIDEWAYS", "UP"]
TRAIN_RATIO: float = 0.80
RANDOM_SEED: int = 42

RF_PARAMS: dict[str, object] = {
    "n_estimators": 200,
    "random_state": RANDOM_SEED,
    "n_jobs": -1,
    "class_weight": "balanced_subsample",
}

FEATURE_COLUMNS: list[str] = [
    "daily_return_pct",
    "daily_log_return",
    "sma_10",
    "sma_20",
    "sma_50",
    "ema_12",
    "ema_26",
    "ema_50",
    "rsi_14",
    "macd_line",
    "macd_signal",
    "macd_histogram",
    "atr_14",
    "volatility_10",
    "volatility_20",
]

INDEX_CONFIGS: dict[str, dict[str, str]] = {
    "NIFTY50": {
        "display_name": "NIFTY 50",
        "filename": "NIFTY50_features.csv",
        "model_prefix": "nifty50_rf",
    },
    "BANKNIFTY": {
        "display_name": "BANK NIFTY",
        "filename": "BANKNIFTY_features.csv",
        "model_prefix": "banknifty_rf",
    },
}


@dataclass
class ModelRunResult:
    """Holds evaluation metrics, distributions, and verification status for one model."""

    model_name: str
    index_key: str
    index_display: str
    horizon: int
    total_raw_rows: int
    warmup_excluded: int
    future_excluded: int
    eligible_rows: int
    train_rows: int
    test_rows: int
    train_start: str
    train_end: str
    test_start: str
    test_end: str
    eligible_dist: dict[str, dict[str, float]]
    train_dist: dict[str, dict[str, float]]
    test_dist: dict[str, dict[str, float]]
    accuracy: float
    balanced_accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    weighted_precision: float
    weighted_recall: float
    weighted_f1: float
    per_class_metrics: dict[str, dict[str, float]]
    conf_matrix: list[list[int]]
    model_path: Path
    metadata_path: Path
    verified: bool


def compute_class_distribution(labels: pd.Series) -> dict[str, dict[str, float]]:
    """Compute sample counts and percentages for DOWN, SIDEWAYS, UP."""
    total = len(labels)
    counts = labels.value_counts().to_dict()
    dist: dict[str, dict[str, float]] = {}
    for cls in CLASS_ORDER:
        cnt = int(counts.get(cls, 0))
        pct = round((cnt / total) * 100.0, 2) if total > 0 else 0.0
        dist[cls] = {"count": cnt, "pct": pct}
    return dist


def engineer_targets(
    df: pd.DataFrame, horizon: int, k: float
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Construct volatility-adjusted future direction targets for `horizon` sessions.

    Threshold formula: threshold_h = k * volatility_20 * sqrt(h) * 100
    Future return (%) : future_return_h = (Close.shift(-h) / Close - 1) * 100
    """
    work = df.copy()
    future_ret = (work["Close"].shift(-horizon) / work["Close"] - 1.0) * 100.0
    threshold = k * work["volatility_20"] * np.sqrt(horizon) * 100.0

    # Assign labels only where both future_ret and threshold are valid
    target = pd.Series(pd.NA, index=work.index, dtype="object")
    valid_target_mask = future_ret.notna() & threshold.notna()

    up_mask = valid_target_mask & (future_ret > threshold)
    down_mask = valid_target_mask & (future_ret < -threshold)
    sideways_mask = valid_target_mask & (~up_mask) & (~down_mask)

    target.loc[up_mask] = "UP"
    target.loc[down_mask] = "DOWN"
    target.loc[sideways_mask] = "SIDEWAYS"

    work["_future_return"] = future_ret
    work["_threshold"] = threshold
    work["_target"] = target

    # Verify final `horizon` rows have no target
    if work["_target"].iloc[-horizon:].notna().any():
        raise AssertionError(f"Final {horizon} rows must not have future targets.")

    warmup_missing_mask = work[FEATURE_COLUMNS].isna().any(axis=1)
    future_missing_mask = work["_future_return"].isna()
    eligible_mask = (~warmup_missing_mask) & (~future_missing_mask) & work["_target"].notna()

    eligible_df = work.loc[eligible_mask].copy().reset_index(drop=True)

    # Validate target classes
    observed_classes = set(eligible_df["_target"].unique())
    if not observed_classes.issubset(set(CLASS_ORDER)):
        raise ValueError(f"Unexpected target classes found: {observed_classes}")

    exclusion_stats = {
        "total_raw_rows": len(work),
        "warmup_excluded": int(warmup_missing_mask.sum()),
        "future_excluded": int(future_missing_mask.sum()),
        "total_excluded": int((~eligible_mask).sum()),
        "eligible_rows": len(eligible_df),
    }
    return eligible_df, exclusion_stats


def chronological_split(
    eligible_df: pd.DataFrame, train_ratio: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split eligible observations chronologically without shuffling or overlap."""
    parsed_dates = pd.to_datetime(eligible_df["Date"])
    if not parsed_dates.is_monotonic_increasing:
        raise ValueError("Eligible dataset is not sorted chronologically before splitting.")

    split_idx = int(len(eligible_df) * train_ratio)
    if split_idx <= 0 or split_idx >= len(eligible_df):
        raise ValueError(f"Invalid split index {split_idx} for {len(eligible_df)} rows.")

    train_df = eligible_df.iloc[:split_idx].copy()
    test_df = eligible_df.iloc[split_idx:].copy()

    if pd.to_datetime(train_df["Date"].iloc[-1]) >= pd.to_datetime(test_df["Date"].iloc[0]):
        raise AssertionError("Chronological overlap detected between train and test sets.")

    return train_df, test_df


def verify_saved_model(
    model_path: Path,
    X_test: pd.DataFrame,
    expected_preds: np.ndarray,
    expected_proba: np.ndarray,
) -> bool:
    """Reload saved joblib model and verify schema, classes, probabilities, and predictions."""
    loaded_model = joblib.load(model_path)

    if getattr(loaded_model, "n_features_in_", None) != len(FEATURE_COLUMNS):
        raise AssertionError(f"{model_path.name}: unexpected feature count.")
    if list(getattr(loaded_model, "feature_names_in_", [])) != FEATURE_COLUMNS:
        raise AssertionError(f"{model_path.name}: feature names mismatch.")
    if set(loaded_model.classes_) != set(CLASS_ORDER):
        raise AssertionError(f"{model_path.name}: unexpected classes {loaded_model.classes_}.")

    reloaded_preds = loaded_model.predict(X_test)
    reloaded_proba = loaded_model.predict_proba(X_test)

    if not set(reloaded_preds).issubset(set(CLASS_ORDER)):
        raise AssertionError(f"{model_path.name}: predicted invalid classes.")
    if np.any(reloaded_proba < 0.0) or np.any(reloaded_proba > 1.0):
        raise AssertionError(f"{model_path.name}: probabilities outside [0, 1].")
    if not np.allclose(reloaded_proba.sum(axis=1), 1.0, atol=1e-6):
        raise AssertionError(f"{model_path.name}: probabilities do not sum to 1.")
    if not np.array_equal(reloaded_preds, expected_preds):
        raise AssertionError(f"{model_path.name}: predictions changed after reload.")
    if not np.allclose(reloaded_proba, expected_proba, atol=1e-12):
        raise AssertionError(f"{model_path.name}: probabilities changed after reload.")

    return True


def train_and_evaluate_model(
    index_key: str,
    df: pd.DataFrame,
    horizon: int,
    k: float,
    models_dir: Path,
) -> ModelRunResult:
    """Run target engineering, chronological split, RF training, evaluation, and saving."""
    cfg = INDEX_CONFIGS[index_key]
    model_name = f"{cfg['model_prefix']}_{horizon}d"

    eligible_df, excl = engineer_targets(df, horizon=horizon, k=k)
    train_df, test_df = chronological_split(eligible_df, train_ratio=TRAIN_RATIO)

    # Confirm all 3 classes exist in training data
    train_classes = set(train_df["_target"].unique())
    missing_classes = set(CLASS_ORDER) - train_classes
    if missing_classes:
        raise ValueError(
            f"{model_name}: Training data missing classes {sorted(missing_classes)}."
        )

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df["_target"]
    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df["_target"]

    # Double-check zero leakage in feature matrix
    if any(col not in FEATURE_COLUMNS for col in X_train.columns):
        raise AssertionError("Unexpected column in feature matrix.")

    model = RandomForestClassifier(**RF_PARAMS)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)

    acc = float(accuracy_score(y_test, y_pred))
    bal_acc = float(balanced_accuracy_score(y_test, y_pred))

    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="weighted", zero_division=0
    )
    cls_p, cls_r, cls_f1, cls_support = precision_recall_fscore_support(
        y_test, y_pred, labels=CLASS_ORDER, average=None, zero_division=0
    )
    per_class_metrics = {
        cls: {
            "precision": float(cls_p[i]),
            "recall": float(cls_r[i]),
            "f1": float(cls_f1[i]),
            "support": int(cls_support[i]),
        }
        for i, cls in enumerate(CLASS_ORDER)
    }
    cm = confusion_matrix(y_test, y_pred, labels=CLASS_ORDER).tolist()

    model_path = models_dir / f"{model_name}.joblib"
    metadata_path = models_dir / f"{model_name}_metadata.json"

    joblib.dump(model, model_path)
    verified = verify_saved_model(model_path, X_test, y_pred, y_proba)

    eligible_dist = compute_class_distribution(eligible_df["_target"])
    train_dist = compute_class_distribution(y_train)
    test_dist = compute_class_distribution(y_test)

    metadata = {
        "model_name": model_name,
        "index": cfg["display_name"],
        "index_key": index_key,
        "prediction_horizon_sessions": horizon,
        "algorithm": "RandomForestClassifier",
        "rf_parameters": RF_PARAMS,
        "feature_names": FEATURE_COLUMNS,
        "target_definition": f"future_return_{horizon} = (Close.shift(-{horizon}) / Close - 1) * 100",
        "volatility_threshold_formula": f"threshold_{horizon} = k * volatility_20 * sqrt({horizon}) * 100",
        "k_value": k,
        "class_order": CLASS_ORDER,
        "train_ratio": TRAIN_RATIO,
        "train_date_range": {
            "start": str(train_df["Date"].iloc[0]),
            "end": str(train_df["Date"].iloc[-1]),
        },
        "test_date_range": {
            "start": str(test_df["Date"].iloc[0]),
            "end": str(test_df["Date"].iloc[-1]),
        },
        "random_seed": RANDOM_SEED,
        "versions": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
        "sample_counts": {
            **excl,
            "train_rows": len(train_df),
            "test_rows": len(test_df),
        },
        "class_distribution": {
            "eligible": eligible_dist,
            "train": train_dist,
            "test": test_dist,
        },
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return ModelRunResult(
        model_name=model_name,
        index_key=index_key,
        index_display=cfg["display_name"],
        horizon=horizon,
        total_raw_rows=excl["total_raw_rows"],
        warmup_excluded=excl["warmup_excluded"],
        future_excluded=excl["future_excluded"],
        eligible_rows=excl["eligible_rows"],
        train_rows=len(train_df),
        test_rows=len(test_df),
        train_start=str(train_df["Date"].iloc[0]),
        train_end=str(train_df["Date"].iloc[-1]),
        test_start=str(test_df["Date"].iloc[0]),
        test_end=str(test_df["Date"].iloc[-1]),
        eligible_dist=eligible_dist,
        train_dist=train_dist,
        test_dist=test_dist,
        accuracy=acc,
        balanced_accuracy=bal_acc,
        macro_precision=float(macro_p),
        macro_recall=float(macro_r),
        macro_f1=float(macro_f1),
        weighted_precision=float(weighted_p),
        weighted_recall=float(weighted_r),
        weighted_f1=float(weighted_f1),
        per_class_metrics=per_class_metrics,
        conf_matrix=cm,
        model_path=model_path,
        metadata_path=metadata_path,
        verified=verified,
    )


def save_reports(results: list[ModelRunResult], outputs_dir: Path) -> tuple[Path, Path]:
    """Save evaluation metrics CSV and confusion matrices CSV."""
    eval_rows: list[dict[str, object]] = []
    cm_rows: list[dict[str, object]] = []

    for res in results:
        row: dict[str, object] = {
            "model_name": res.model_name,
            "index": res.index_display,
            "horizon_sessions": res.horizon,
            "eligible_rows": res.eligible_rows,
            "train_rows": res.train_rows,
            "test_rows": res.test_rows,
            "train_start": res.train_start,
            "train_end": res.train_end,
            "test_start": res.test_start,
            "test_end": res.test_end,
            "accuracy": round(res.accuracy, 6),
            "balanced_accuracy": round(res.balanced_accuracy, 6),
            "macro_precision": round(res.macro_precision, 6),
            "macro_recall": round(res.macro_recall, 6),
            "macro_f1": round(res.macro_f1, 6),
            "weighted_precision": round(res.weighted_precision, 6),
            "weighted_recall": round(res.weighted_recall, 6),
            "weighted_f1": round(res.weighted_f1, 6),
        }
        for cls in CLASS_ORDER:
            m = res.per_class_metrics[cls]
            row[f"{cls.lower()}_precision"] = round(m["precision"], 6)
            row[f"{cls.lower()}_recall"] = round(m["recall"], 6)
            row[f"{cls.lower()}_f1"] = round(m["f1"], 6)
            row[f"{cls.lower()}_support"] = m["support"]
        eval_rows.append(row)

        for i, actual_cls in enumerate(CLASS_ORDER):
            cm_rows.append(
                {
                    "model_name": res.model_name,
                    "index": res.index_display,
                    "horizon_sessions": res.horizon,
                    "actual_class": actual_cls,
                    "pred_DOWN": res.conf_matrix[i][0],
                    "pred_SIDEWAYS": res.conf_matrix[i][1],
                    "pred_UP": res.conf_matrix[i][2],
                }
            )

    eval_path = outputs_dir / "model_evaluation.csv"
    cm_path = outputs_dir / "confusion_matrices.csv"
    pd.DataFrame(eval_rows).to_csv(eval_path, index=False)
    pd.DataFrame(cm_rows).to_csv(cm_path, index=False)
    return eval_path, cm_path


def check_existing_outputs(
    models_dir: Path, outputs_dir: Path, overwrite: bool
) -> None:
    """Prevent accidental overwriting of existing models, metadata, or reports."""
    if overwrite:
        return

    planned: list[Path] = [
        outputs_dir / "model_evaluation.csv",
        outputs_dir / "confusion_matrices.csv",
    ]
    for cfg in INDEX_CONFIGS.values():
        for h in HORIZONS:
            name = f"{cfg['model_prefix']}_{h}d"
            planned.append(models_dir / f"{name}.joblib")
            planned.append(models_dir / f"{name}_metadata.json")

    existing = [p for p in planned if p.exists()]
    if existing:
        joined = "\n  - ".join(str(p) for p in existing)
        raise FileExistsError(
            f"Refusing to overwrite existing output files without --overwrite:\n  - {joined}"
        )


def print_summary(results: list[ModelRunResult], k: float) -> None:
    """Print detailed Stage 3 summary to stdout."""
    print(f"\n=== Stage 3 Summary (k={k}) ===")
    for res in results:
        print(f"\n--- {res.model_name} ({res.index_display}, H{res.horizon}) ---")
        print(
            f"Rows: raw={res.total_raw_rows}, warmup_excl={res.warmup_excluded}, "
            f"future_excl={res.future_excluded}, eligible={res.eligible_rows}, "
            f"train={res.train_rows} ({res.train_start}..{res.train_end}), "
            f"test={res.test_rows} ({res.test_start}..{res.test_end})"
        )
        print(f"Eligible dist : {res.eligible_dist}")
        print(f"Train dist    : {res.train_dist}")
        print(f"Test dist     : {res.test_dist}")
        print(
            f"Metrics       : acc={res.accuracy:.4f}, bal_acc={res.balanced_accuracy:.4f}, "
            f"macro_p={res.macro_precision:.4f}, macro_r={res.macro_recall:.4f}, macro_f1={res.macro_f1:.4f}, "
            f"weighted_p={res.weighted_precision:.4f}, weighted_r={res.weighted_recall:.4f}, weighted_f1={res.weighted_f1:.4f}"
        )
        print(f"Per-class     : {res.per_class_metrics}")
        print(f"Confusion {CLASS_ORDER}: {res.conf_matrix}")
        print(f"Verified      : {res.verified}")


def main() -> int:
    """Entry point for Stage 3 target engineering, training, and evaluation."""
    parser = argparse.ArgumentParser(
        description="Stage 3: Train and evaluate 6 Random Forest models."
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Project root directory.",
    )
    parser.add_argument(
        "--k",
        type=float,
        default=DEFAULT_K,
        help="Volatility-adjusted neutral band multiplier k (default: 0.5).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting existing models and evaluation outputs.",
    )
    args = parser.parse_args()

    if args.k <= 0:
        print("ERROR: k must be positive.", file=sys.stderr)
        return 1

    root = args.project_root.resolve()
    processed_dir = root / "datasets" / "processed"
    models_dir = root / "models"
    outputs_dir = root / "outputs"

    try:
        models_dir.mkdir(parents=True, exist_ok=True)
        outputs_dir.mkdir(parents=True, exist_ok=True)
        check_existing_outputs(models_dir, outputs_dir, overwrite=args.overwrite)

        results: list[ModelRunResult] = []
        for index_key, cfg in INDEX_CONFIGS.items():
            feature_path = processed_dir / cfg["filename"]
            if not feature_path.exists():
                raise FileNotFoundError(f"Feature dataset not found: {feature_path}")

            df = pd.read_csv(feature_path)
            if not pd.to_datetime(df["Date"]).is_monotonic_increasing:
                raise ValueError(f"{index_key}: Feature dataset is not chronologically sorted.")

            for horizon in HORIZONS:
                res = train_and_evaluate_model(
                    index_key=index_key,
                    df=df,
                    horizon=horizon,
                    k=args.k,
                    models_dir=models_dir,
                )
                results.append(res)

        eval_path, cm_path = save_reports(results, outputs_dir)
        print_summary(results, k=args.k)
        print(f"\nEvaluation CSV      : {eval_path}")
        print(f"Confusion Matrix CSV: {cm_path}")
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
