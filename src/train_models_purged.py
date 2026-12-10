"""Stage 3 Audit & Retraining: Purged Chronological Split (Zero Boundary Target Leakage).

Purges `h` observations at the end of the training window before the test boundary
so no training target uses any closing price from the test period. Saves all
corrected models, metadata, and evaluation reports separately without modifying
any existing Stage 3 artifacts.
"""

from __future__ import annotations

import argparse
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

from src.train_models import (
    CLASS_ORDER,
    DEFAULT_K,
    FEATURE_COLUMNS,
    HORIZONS,
    INDEX_CONFIGS,
    RANDOM_SEED,
    RF_PARAMS,
    TRAIN_RATIO,
    ModelRunResult,
    compute_class_distribution,
    engineer_targets,
    save_reports,
    verify_saved_model,
)


def purged_chronological_split(
    eligible_df: pd.DataFrame, train_ratio: float, purge_gap: int
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str | int]]:
    """Split eligible data chronologically with a purge gap of `purge_gap` sessions.

    The test set starts at `split_idx = int(len(eligible_df) * train_ratio)`.
    The training set ends at `split_idx - purge_gap` (exclusive), ensuring that
    the last training row at index `split_idx - purge_gap - 1` has its horizon-`h`
    target at index `(split_idx - purge_gap - 1) + purge_gap = split_idx - 1`,
    strictly before `test_df.iloc[0]`.
    """
    parsed_dates = pd.to_datetime(eligible_df["Date"])
    if not parsed_dates.is_monotonic_increasing:
        raise ValueError("Eligible dataset is not sorted chronologically before splitting.")

    split_idx = int(len(eligible_df) * train_ratio)
    train_end_idx = split_idx - purge_gap
    if train_end_idx <= 0 or split_idx >= len(eligible_df):
        raise ValueError(
            f"Invalid purged split indices: train_end_idx={train_end_idx}, split_idx={split_idx}"
        )

    train_df = eligible_df.iloc[:train_end_idx].copy()
    purged_df = eligible_df.iloc[train_end_idx:split_idx].copy()
    test_df = eligible_df.iloc[split_idx:].copy()

    # Verify zero target leakage into the test period
    test_start_date = pd.to_datetime(test_df["Date"].iloc[0])
    last_train_target_date = pd.to_datetime(eligible_df["Date"].iloc[train_end_idx - 1 + purge_gap])
    if last_train_target_date >= test_start_date:
        raise AssertionError(
            f"Temporal leakage detected: last train target date {last_train_target_date} "
            f">= test start date {test_start_date}"
        )

    purge_info: dict[str, str | int] = {
        "purge_gap": purge_gap,
        "purged_rows": len(purged_df),
        "purged_start": str(purged_df["Date"].iloc[0]),
        "purged_end": str(purged_df["Date"].iloc[-1]),
        "last_train_target_date": str(last_train_target_date.strftime("%Y-%m-%d")),
        "test_start_date": str(test_df["Date"].iloc[0]),
    }
    return train_df, test_df, purge_info


def train_purged_model(
    index_key: str,
    df: pd.DataFrame,
    horizon: int,
    k: float,
    models_dir: Path,
) -> tuple[ModelRunResult, dict[str, str | int]]:
    """Train, evaluate, save, and verify one purged Random Forest model."""
    cfg = INDEX_CONFIGS[index_key]
    model_name = f"{cfg['model_prefix']}_{horizon}d"

    eligible_df, excl = engineer_targets(df, horizon=horizon, k=k)
    train_df, test_df, purge_info = purged_chronological_split(
        eligible_df, train_ratio=TRAIN_RATIO, purge_gap=horizon
    )

    missing_classes = set(CLASS_ORDER) - set(train_df["_target"].unique())
    if missing_classes:
        raise ValueError(
            f"{model_name}: Training data missing classes {sorted(missing_classes)}."
        )

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df["_target"]
    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df["_target"]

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
        "split_type": "purged_chronological",
        "purge_info": purge_info,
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
            "purged_rows": purge_info["purged_rows"],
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

    result = ModelRunResult(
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
    return result, purge_info


def build_comparison_csv(
    old_eval_path: Path, purged_eval_path: Path, comparison_path: Path
) -> pd.DataFrame:
    """Create side-by-side comparison of old vs purged evaluation metrics."""
    old_df = pd.read_csv(old_eval_path)
    purged_df = pd.read_csv(purged_eval_path)

    merged = old_df[
        ["model_name", "train_rows", "accuracy", "balanced_accuracy", "macro_f1", "weighted_f1"]
    ].merge(
        purged_df[
            ["model_name", "train_rows", "accuracy", "balanced_accuracy", "macro_f1", "weighted_f1"]
        ],
        on="model_name",
        suffixes=("_old", "_purged"),
    )
    merged["accuracy_diff"] = (merged["accuracy_purged"] - merged["accuracy_old"]).round(6)
    merged["balanced_accuracy_diff"] = (
        merged["balanced_accuracy_purged"] - merged["balanced_accuracy_old"]
    ).round(6)
    merged["macro_f1_diff"] = (merged["macro_f1_purged"] - merged["macro_f1_old"]).round(6)
    merged["weighted_f1_diff"] = (merged["weighted_f1_purged"] - merged["weighted_f1_old"]).round(6)
    merged.to_csv(comparison_path, index=False)
    return merged


def main() -> int:
    """Entry point for purged Stage 3 retraining and comparison."""
    parser = argparse.ArgumentParser(
        description="Retrain Stage 3 Random Forest models using a purged chronological split."
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Project root directory.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting existing purged outputs.",
    )
    args = parser.parse_args()

    root = args.project_root.resolve()
    processed_dir = root / "datasets" / "processed"
    purged_models_dir = root / "models" / "purged"
    outputs_dir = root / "outputs"

    purged_eval_path = outputs_dir / "model_evaluation_purged.csv"
    purged_cm_path = outputs_dir / "confusion_matrices_purged.csv"
    comparison_path = outputs_dir / "model_comparison_old_vs_purged.csv"

    if not args.overwrite:
        existing = [p for p in [purged_eval_path, purged_cm_path, comparison_path] if p.exists()]
        if purged_models_dir.exists() and any(purged_models_dir.iterdir()):
            existing.append(purged_models_dir)
        if existing:
            print(
                f"ERROR: Existing purged outputs found without --overwrite: {existing}",
                file=sys.stderr,
            )
            return 1

    try:
        purged_models_dir.mkdir(parents=True, exist_ok=True)
        outputs_dir.mkdir(parents=True, exist_ok=True)

        results: list[ModelRunResult] = []
        purge_logs: list[tuple[str, dict[str, str | int]]] = []

        for index_key, cfg in INDEX_CONFIGS.items():
            df = pd.read_csv(processed_dir / cfg["filename"])
            for horizon in HORIZONS:
                res, p_info = train_purged_model(
                    index_key=index_key,
                    df=df,
                    horizon=horizon,
                    k=DEFAULT_K,
                    models_dir=purged_models_dir,
                )
                results.append(res)
                purge_logs.append((res.model_name, p_info))

        # Write purged reports to temporary standard names via save_reports? No, write directly to *_purged.csv
        tmp_eval, tmp_cm = save_reports(results, purged_models_dir)
        tmp_eval.replace(purged_eval_path)
        tmp_cm.replace(purged_cm_path)

        comp_df = build_comparison_csv(
            outputs_dir / "model_evaluation.csv",
            purged_eval_path,
            comparison_path,
        )

        print("=== Purged Split Boundary Verification ===")
        for name, p_info in purge_logs:
            print(
                f"{name:<16}: purged={p_info['purged_rows']} ({p_info['purged_start']}..{p_info['purged_end']}), "
                f"last_train_target={p_info['last_train_target_date']} < test_start={p_info['test_start_date']}"
            )
        print("\n=== Old vs Purged Comparison ===")
        print(comp_df.to_string(index=False))
        print(f"\nPurged Eval CSV : {purged_eval_path}")
        print(f"Purged CM CSV   : {purged_cm_path}")
        print(f"Comparison CSV  : {comparison_path}")
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
