"""Stage 5.3: XGBoost Comparison Models (Purged Chronological Split).

Trains six independent XGBClassifier models for NIFTY 50 and BANK NIFTY across
1, 5, and 21 trading-session horizons using balanced sample weights computed
exclusively from y_train, reusing Stage 3 target engineering and purged splits.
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
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.utils.class_weight import compute_sample_weight
import xgboost
from xgboost import XGBClassifier

from src.train_models import (
    CLASS_ORDER,
    DEFAULT_K,
    FEATURE_COLUMNS,
    HORIZONS,
    INDEX_CONFIGS,
    RANDOM_SEED,
    TRAIN_RATIO,
    ModelRunResult,
    compute_class_distribution,
    engineer_targets,
    save_reports,
)
from src.train_models_purged import purged_chronological_split

CLASS_TO_INT: dict[str, int] = {"DOWN": 0, "SIDEWAYS": 1, "UP": 2}
INT_TO_CLASS: dict[int, str] = {0: "DOWN", 1: "SIDEWAYS", 2: "UP"}

XGB_PARAMS: dict[str, object] = {
    "objective": "multi:softprob",
    "num_class": 3,
    "n_estimators": 200,
    "max_depth": 4,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "tree_method": "hist",
    "random_state": RANDOM_SEED,
    "eval_metric": "mlogloss",
    "n_jobs": 2,
}


def verify_xgb_model(
    model_path: Path,
    X_test: pd.DataFrame,
    expected_preds: np.ndarray,
    expected_proba: np.ndarray,
) -> bool:
    """Reload saved XGBClassifier and verify schema, encoding, probabilities, and predictions."""
    loaded_model = joblib.load(model_path)

    if getattr(loaded_model, "n_features_in_", None) != len(FEATURE_COLUMNS):
        raise AssertionError(f"{model_path.name}: unexpected feature count.")
    if list(getattr(loaded_model, "feature_names_in_", [])) != FEATURE_COLUMNS:
        raise AssertionError(f"{model_path.name}: feature names mismatch.")
    if list(loaded_model.classes_) != [0, 1, 2]:
        raise AssertionError(f"{model_path.name}: unexpected classes {loaded_model.classes_}.")

    reloaded_preds_int = loaded_model.predict(X_test)
    reloaded_preds = np.array([INT_TO_CLASS[int(c)] for c in reloaded_preds_int], dtype=object)
    reloaded_proba = loaded_model.predict_proba(X_test)

    if not set(reloaded_preds).issubset(set(CLASS_ORDER)):
        raise AssertionError(f"{model_path.name}: decoded invalid classes.")
    if np.any(reloaded_proba < 0.0) or np.any(reloaded_proba > 1.0):
        raise AssertionError(f"{model_path.name}: probabilities outside [0, 1].")
    if not np.allclose(reloaded_proba.sum(axis=1), 1.0, atol=1e-6):
        raise AssertionError(f"{model_path.name}: probabilities do not sum to 1.")
    if not np.array_equal(reloaded_preds, expected_preds):
        raise AssertionError(f"{model_path.name}: predictions changed after reload.")
    if not np.allclose(reloaded_proba, expected_proba, atol=1e-6):
        raise AssertionError(f"{model_path.name}: probabilities changed after reload.")

    return True


def train_xgb_model(
    index_key: str,
    df: pd.DataFrame,
    horizon: int,
    k: float,
    models_dir: Path,
) -> ModelRunResult:
    """Train, evaluate, save, and verify one XGBoost classifier."""
    cfg = INDEX_CONFIGS[index_key]
    prefix = cfg["model_prefix"].replace("_rf", "_xgb")
    model_name = f"{prefix}_{horizon}d"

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
    y_train_str = train_df["_target"]
    y_train_enc = y_train_str.map(CLASS_TO_INT).to_numpy(dtype=np.int64)

    X_test = test_df[FEATURE_COLUMNS]
    y_test_str = test_df["_target"]

    # Balanced sample weights computed exclusively from y_train
    sample_weights = compute_sample_weight(class_weight="balanced", y=y_train_enc)

    model = XGBClassifier(**XGB_PARAMS)
    model.fit(X_train, y_train_enc, sample_weight=sample_weights)

    y_pred_enc = model.predict(X_test)
    y_pred = np.array([INT_TO_CLASS[int(c)] for c in y_pred_enc], dtype=object)
    y_proba = model.predict_proba(X_test)

    acc = float(accuracy_score(y_test_str, y_pred))
    bal_acc = float(balanced_accuracy_score(y_test_str, y_pred))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_test_str, y_pred, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_test_str, y_pred, average="weighted", zero_division=0
    )
    cls_p, cls_r, cls_f1, cls_support = precision_recall_fscore_support(
        y_test_str, y_pred, labels=CLASS_ORDER, average=None, zero_division=0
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
    cm = confusion_matrix(y_test_str, y_pred, labels=CLASS_ORDER).tolist()

    model_path = models_dir / f"{model_name}.joblib"
    metadata_path = models_dir / f"{model_name}_metadata.json"

    joblib.dump(model, model_path)
    verified = verify_xgb_model(model_path, X_test, y_pred, y_proba)

    eligible_dist = compute_class_distribution(eligible_df["_target"])
    train_dist = compute_class_distribution(y_train_str)
    test_dist = compute_class_distribution(y_test_str)

    metadata = {
        "model_name": model_name,
        "split_type": "purged_chronological",
        "purge_info": purge_info,
        "index": cfg["display_name"],
        "index_key": index_key,
        "prediction_horizon_sessions": horizon,
        "algorithm": "XGBClassifier",
        "xgb_parameters": XGB_PARAMS,
        "class_encoding": CLASS_TO_INT,
        "sample_weight_mode": "balanced (from y_train only)",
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
            "xgboost": xgboost.__version__,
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


def main() -> int:
    """Entry point for Stage 5.3 XGBoost training and evaluation."""
    parser = argparse.ArgumentParser(
        description="Stage 5.3: Train and evaluate 6 XGBoost models."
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
        help="Allow overwriting existing Stage 5.3 outputs.",
    )
    args = parser.parse_args()

    root = args.project_root.resolve()
    processed_dir = root / "datasets" / "processed"
    models_dir = root / "models" / "stage5" / "xgboost"
    outputs_dir = root / "outputs" / "stage5"

    eval_out = outputs_dir / "xgboost_evaluation.csv"
    cm_out = outputs_dir / "xgboost_confusion_matrices.csv"

    if not args.overwrite:
        existing = [p for p in [eval_out, cm_out] if p.exists()]
        if models_dir.exists() and any(models_dir.iterdir()):
            existing.append(models_dir)
        if existing:
            print(
                f"ERROR: Existing Stage 5.3 outputs found without --overwrite: {existing}",
                file=sys.stderr,
            )
            return 1

    try:
        models_dir.mkdir(parents=True, exist_ok=True)
        outputs_dir.mkdir(parents=True, exist_ok=True)

        results: list[ModelRunResult] = []
        for index_key, cfg in INDEX_CONFIGS.items():
            feature_path = processed_dir / cfg["filename"]
            if not feature_path.exists():
                raise FileNotFoundError(f"Feature dataset not found: {feature_path}")
            df = pd.read_csv(feature_path)
            for horizon in HORIZONS:
                res = train_xgb_model(
                    index_key=index_key,
                    df=df,
                    horizon=horizon,
                    k=DEFAULT_K,
                    models_dir=models_dir,
                )
                results.append(res)

        tmp_eval, tmp_cm = save_reports(results, models_dir)
        tmp_eval.replace(eval_out)
        tmp_cm.replace(cm_out)

        print(f"=== Stage 5.3 XGBoost Summary (xgboost=={xgboost.__version__}) ===")
        for res in results:
            print(
                f"{res.model_name:<18}: train={res.train_rows}, test={res.test_rows}, "
                f"acc={res.accuracy:.4f}, bal_acc={res.balanced_accuracy:.4f}, "
                f"macro_f1={res.macro_f1:.4f}, weighted_f1={res.weighted_f1:.4f}, "
                f"verified={res.verified}"
            )
            print(f"  per_class: {res.per_class_metrics}")
            print(f"  CM {CLASS_ORDER}: {res.conf_matrix}")

        print(f"\nModels dir: {models_dir}")
        print(f"Eval CSV  : {eval_out}")
        print(f"CM CSV    : {cm_out}")
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
