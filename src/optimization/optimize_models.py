"""Stage 3 (Optimization): Purged Walk-Forward Hyperparameter Tuning.

Tunes Random Forest, Logistic Regression, and XGBoost across NIFTY 50 and BANK NIFTY
(1D, 5D, 21D) and two Stage 2 feature configurations (23 vs 21 features) using
expanding-window purged walk-forward validation strictly inside the 80% training split.
The final 20% test set is never touched or evaluated in Stage 3.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import sys
import warnings
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
import xgboost
from xgboost import XGBClassifier

from src.optimization.optimize_features import OPTIMIZED_FEATURES
from src.optimization.validation import (
    compute_classification_metrics,
    engineer_targets_optimized,
    generate_purged_walk_forward_folds,
)
from src.train_models import (
    CLASS_ORDER,
    DEFAULT_K,
    HORIZONS,
    INDEX_CONFIGS,
    RANDOM_SEED,
    TRAIN_RATIO,
)
from src.train_models_purged import purged_chronological_split

CLASS_TO_INT = {"DOWN": 0, "SIDEWAYS": 1, "UP": 2}
INT_TO_CLASS = {0: "DOWN", 1: "SIDEWAYS", 2: "UP"}
MAX_ACCEPTABLE_F1_GAP = 0.25


def load_feature_configs(root: Path) -> dict[str, list[str]]:
    """Load Configuration A (23 features) and Configuration B (21 recommended features)."""
    sel_path = root / "outputs" / "optimization" / "stage2" / "feature_selection_report.csv"
    if not sel_path.exists():
        raise FileNotFoundError(f"Feature selection report not found: {sel_path}")

    sel_df = pd.read_csv(sel_path)
    rec_feats = (
        sel_df[(sel_df["index"] == "NIFTY 50") & (sel_df["recommended_for_stage3"])]["feature"]
        .tolist()
    )
    if len(rec_feats) != 21:
        raise ValueError(f"Expected 21 recommended features, found {len(rec_feats)}.")

    return {
        "config_A_23": list(OPTIMIZED_FEATURES),
        "config_B_21": rec_feats,
    }


def get_param_grids() -> dict[str, list[dict[str, object]]]:
    """Curated, N5100-friendly hyperparameter grids covering all requested axes."""
    rf_grid = [
        {"n_estimators": 200, "max_depth": 4, "min_samples_split": 20, "min_samples_leaf": 30, "max_features": "sqrt", "class_weight": "balanced"},
        {"n_estimators": 300, "max_depth": 4, "min_samples_split": 40, "min_samples_leaf": 50, "max_features": "log2", "class_weight": "balanced_subsample"},
        {"n_estimators": 200, "max_depth": 6, "min_samples_split": 10, "min_samples_leaf": 20, "max_features": "sqrt", "class_weight": "balanced"},
        {"n_estimators": 300, "max_depth": 6, "min_samples_split": 20, "min_samples_leaf": 30, "max_features": "log2", "class_weight": "balanced_subsample"},
        {"n_estimators": 300, "max_depth": 8, "min_samples_split": 20, "min_samples_leaf": 50, "max_features": "sqrt", "class_weight": "balanced_subsample"},
        {"n_estimators": 500, "max_depth": 10, "min_samples_split": 40, "min_samples_leaf": 60, "max_features": "log2", "class_weight": "balanced"},
    ]

    logreg_grid = [
        {"C": c_val, "penalty": pen}
        for c_val in (0.001, 0.01, 0.1, 1.0, 10.0)
        for pen in ("l1", "l2")
    ]

    xgb_grid = [
        {"n_estimators": 200, "max_depth": 2, "learning_rate": 0.03, "min_child_weight": 30, "subsample": 0.7, "colsample_bytree": 0.7, "reg_lambda": 10, "reg_alpha": 0.1},
        {"n_estimators": 300, "max_depth": 2, "learning_rate": 0.03, "min_child_weight": 50, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 20, "reg_alpha": 1.0},
        {"n_estimators": 200, "max_depth": 2, "learning_rate": 0.05, "min_child_weight": 20, "subsample": 0.8, "colsample_bytree": 0.7, "reg_lambda": 5, "reg_alpha": 0.0},
        {"n_estimators": 300, "max_depth": 3, "learning_rate": 0.05, "min_child_weight": 30, "subsample": 0.7, "colsample_bytree": 0.7, "reg_lambda": 20, "reg_alpha": 1.0},
        {"n_estimators": 500, "max_depth": 3, "learning_rate": 0.03, "min_child_weight": 50, "subsample": 0.7, "colsample_bytree": 0.8, "reg_lambda": 10, "reg_alpha": 0.1},
        {"n_estimators": 200, "max_depth": 4, "learning_rate": 0.10, "min_child_weight": 10, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 5, "reg_alpha": 0.0},
    ]

    return {
        "Random Forest": rf_grid,
        "Logistic Regression": logreg_grid,
        "XGBoost": xgb_grid,
    }


def build_estimator(algorithm: str, params: dict[str, object]) -> object:
    """Instantiate an estimator with deterministic seed and CPU limits."""
    if algorithm == "Random Forest":
        return RandomForestClassifier(
            **params,
            random_state=RANDOM_SEED,
            n_jobs=2,
        )
    if algorithm == "Logistic Regression":
        c_val = float(params["C"])
        l1_ratio = 1.0 if params["penalty"] == "l1" else 0.0
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        alpha=1.0 / c_val,
                        l1_ratio=l1_ratio,
                        solver="saga",
                        class_weight="balanced",
                        max_iter=2000,
                        tol=1e-3,
                        random_state=RANDOM_SEED,
                    ),
                ),
            ]
        )
    if algorithm == "XGBoost":
        return XGBClassifier(
            **params,
            objective="multi:softprob",
            num_class=3,
            tree_method="hist",
            eval_metric="mlogloss",
            random_state=RANDOM_SEED,
            n_jobs=2,
        )
    raise ValueError(f"Unknown algorithm: {algorithm}")


def fit_and_predict(
    algorithm: str,
    params: dict[str, object],
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    X_val: pd.DataFrame,
) -> tuple[object, np.ndarray, np.ndarray, int]:
    """Fit model strictly on training fold and return predictions on train and val."""
    est = build_estimator(algorithm, params)
    conv_warnings = 0

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        if algorithm == "XGBoost":
            y_tr_enc = y_tr.map(CLASS_TO_INT).to_numpy(dtype=np.int64)
            sw = compute_sample_weight("balanced", y_tr_enc)
            est.fit(X_tr, y_tr_enc, sample_weight=sw)
            tr_pred = np.array([INT_TO_CLASS[int(c)] for c in est.predict(X_tr)], dtype=object)
            val_pred = np.array([INT_TO_CLASS[int(c)] for c in est.predict(X_val)], dtype=object)
        else:
            est.fit(X_tr, y_tr)
            tr_pred = est.predict(X_tr)
            val_pred = est.predict(X_val)

        conv_warnings = sum(1 for w in caught if issubclass(w.category, ConvergenceWarning))

    return est, tr_pred, val_pred, conv_warnings


def verify_reloaded_model(
    model_path: Path, algorithm: str, feature_names: list[str], X_sample: pd.DataFrame
) -> None:
    """Reload saved model and verify feature schema and probability validity."""
    loaded = joblib.load(model_path)
    if getattr(loaded, "n_features_in_", None) != len(feature_names):
        raise AssertionError(f"{model_path.name}: feature count mismatch.")
    if list(getattr(loaded, "feature_names_in_", [])) != feature_names:
        raise AssertionError(f"{model_path.name}: feature_names_in_ mismatch.")

    probs = loaded.predict_proba(X_sample)
    if np.any(probs < 0.0) or np.any(probs > 1.0):
        raise AssertionError(f"{model_path.name}: probabilities outside [0, 1].")
    if not np.allclose(probs.sum(axis=1), 1.0, atol=1e-6):
        raise AssertionError(f"{model_path.name}: probabilities do not sum to 1.")

    preds = loaded.predict(X_sample)
    if algorithm == "XGBoost":
        preds = np.array([INT_TO_CLASS[int(c)] for c in preds], dtype=object)
    if not set(preds).issubset(set(CLASS_ORDER)):
        raise AssertionError(f"{model_path.name}: invalid predicted classes.")


def main() -> int:
    """Entry point for Stage 3 model optimization."""
    parser = argparse.ArgumentParser(
        description="Stage 3 Optimization: Purged walk-forward hyperparameter tuning."
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent.parent,
        help="Project root directory.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting existing Stage 3 optimization outputs.",
    )
    args = parser.parse_args()

    root = args.project_root.resolve()
    opt_data_dir = root / "datasets" / "optimization" / "stage2"
    models_dir = root / "models" / "optimization" / "stage3"
    out_dir = root / "outputs" / "optimization" / "stage3"

    models_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.overwrite and any(out_dir.iterdir()):
        print(
            f"ERROR: Existing Stage 3 optimization outputs found in {out_dir} without --overwrite.",
            file=sys.stderr,
        )
        return 1

    try:
        feature_configs = load_feature_configs(root)
        param_grids = get_param_grids()

        search_rows: list[dict[str, object]] = []
        fold_rows_best: list[dict[str, object]] = []
        best_config_rows: list[dict[str, object]] = []
        feat_comp_rows: list[dict[str, object]] = []
        overfit_rows: list[dict[str, object]] = []

        for index_key, cfg in INDEX_CONFIGS.items():
            in_path = opt_data_dir / f"{index_key}_optimized_features.csv"
            df = pd.read_csv(in_path)

            for horizon in HORIZONS:
                # Target engineering & 80/20 purged split (test_df is NEVER touched!)
                eligible_df = engineer_targets_optimized(
                    df, horizon=horizon, k=DEFAULT_K, feature_cols=OPTIMIZED_FEATURES
                )
                train_df, _test_df_unused, _ = purged_chronological_split(
                    eligible_df, train_ratio=TRAIN_RATIO, purge_gap=horizon
                )
                del _test_df_unused

                folds = generate_purged_walk_forward_folds(
                    train_df=train_df, eligible_df=eligible_df, horizon=horizon, n_folds=3
                )

                for algorithm, grid in param_grids.items():
                    candidates_for_algo: list[dict[str, object]] = []

                    for feat_cfg_name, feat_cols in feature_configs.items():
                        cfg_candidates: list[dict[str, object]] = []

                        for cfg_idx, params in enumerate(grid):
                            fold_records: list[dict[str, object]] = []
                            total_conv_warn = 0

                            for fold in folds:
                                X_tr = train_df.iloc[fold.train_indices][feat_cols]
                                y_tr = train_df.iloc[fold.train_indices]["_target"]
                                X_val = train_df.iloc[fold.val_indices][feat_cols]
                                y_val = train_df.iloc[fold.val_indices]["_target"]

                                _, tr_pred, val_pred, c_warn = fit_and_predict(
                                    algorithm, params, X_tr, y_tr, X_val
                                )
                                total_conv_warn += c_warn
                                tr_m = compute_classification_metrics(y_tr, tr_pred)
                                val_m = compute_classification_metrics(y_val, val_pred)

                                fold_records.append(
                                    {
                                        "index": cfg["display_name"],
                                        "horizon": horizon,
                                        "algorithm": algorithm,
                                        "feature_config": feat_cfg_name,
                                        "fold_id": fold.fold_id,
                                        "train_rows": len(X_tr),
                                        "val_rows": len(X_val),
                                        "train_end": fold.train_end,
                                        "val_start": fold.val_start,
                                        "val_end": fold.val_end,
                                        "train_accuracy": round(tr_m["accuracy"], 6),
                                        "train_macro_f1": round(tr_m["macro_f1"], 6),
                                        **{f"val_{k}": round(v, 6) for k, v in val_m.items()},
                                    }
                                )

                            f_df = pd.DataFrame(fold_records)
                            mean_tr_acc = float(f_df["train_accuracy"].mean())
                            mean_tr_f1 = float(f_df["train_macro_f1"].mean())
                            mean_val_acc = float(f_df["val_accuracy"].mean())
                            mean_val_bal = float(f_df["val_balanced_accuracy"].mean())
                            mean_val_f1 = float(f_df["val_macro_f1"].mean())
                            std_val_f1 = float(f_df["val_macro_f1"].std(ddof=1))
                            f1_gap = mean_tr_f1 - mean_val_f1
                            rejected_overfit = f1_gap > MAX_ACCEPTABLE_F1_GAP

                            summary_row = {
                                "index": cfg["display_name"],
                                "horizon": horizon,
                                "algorithm": algorithm,
                                "feature_config": feat_cfg_name,
                                "n_features": len(feat_cols),
                                "config_idx": cfg_idx,
                                "params_json": json.dumps(params, sort_keys=True),
                                "mean_train_accuracy": round(mean_tr_acc, 6),
                                "mean_train_macro_f1": round(mean_tr_f1, 6),
                                "mean_val_accuracy": round(mean_val_acc, 6),
                                "mean_val_balanced_accuracy": round(mean_val_bal, 6),
                                "mean_val_macro_f1": round(mean_val_f1, 6),
                                "std_val_macro_f1": round(std_val_f1, 6),
                                "train_val_f1_gap": round(f1_gap, 6),
                                "rejected_severe_overfit": rejected_overfit,
                                "convergence_warnings": total_conv_warn,
                                "val_down_f1": round(float(f_df["val_down_f1"].mean()), 6),
                                "val_sideways_f1": round(float(f_df["val_sideways_f1"].mean()), 6),
                                "val_up_f1": round(float(f_df["val_up_f1"].mean()), 6),
                            }
                            search_rows.append(summary_row)
                            entry = {
                                "summary": summary_row,
                                "params": params,
                                "feat_cols": feat_cols,
                                "fold_records": fold_records,
                            }
                            cfg_candidates.append(entry)
                            candidates_for_algo.append(entry)

                        # Record best per feature_config for feature_configuration_comparison.csv
                        valid_cfg = [c for c in cfg_candidates if not c["summary"]["rejected_severe_overfit"]]
                        pool_cfg = valid_cfg if valid_cfg else cfg_candidates
                        best_for_feat = max(
                            pool_cfg,
                            key=lambda c: (
                                c["summary"]["mean_val_macro_f1"],
                                -c["summary"]["std_val_macro_f1"],
                                c["summary"]["mean_val_balanced_accuracy"],
                            ),
                        )
                        feat_comp_rows.append(best_for_feat["summary"])

                    # Pick overall winner across both feature configs for (index, horizon, algorithm)
                    valid_all = [c for c in candidates_for_algo if not c["summary"]["rejected_severe_overfit"]]
                    pool_all = valid_all if valid_all else candidates_for_algo
                    winner = max(
                        pool_all,
                        key=lambda c: (
                            c["summary"]["mean_val_macro_f1"],
                            -c["summary"]["std_val_macro_f1"],
                            c["summary"]["mean_val_balanced_accuracy"],
                        ),
                    )
                    w_sum = winner["summary"]
                    w_feats = winner["feat_cols"]
                    w_params = winner["params"]
                    fold_rows_best.extend(winner["fold_records"])

                    # Refit winning configuration on FULL 80% training split (never test_df!)
                    X_full_train = train_df[w_feats]
                    y_full_train = train_df["_target"]
                    final_est, _, _, _ = fit_and_predict(
                        algorithm, w_params, X_full_train, y_full_train, X_full_train.iloc[:5]
                    )

                    algo_slug = {"Random Forest": "rf", "Logistic Regression": "logreg", "XGBoost": "xgb"}[algorithm]
                    model_name = f"{index_key.lower()}_{algo_slug}_{horizon}d_opt"
                    model_path = models_dir / f"{model_name}.joblib"
                    meta_path = models_dir / f"{model_name}_metadata.json"

                    joblib.dump(final_est, model_path)
                    verify_reloaded_model(model_path, algorithm, w_feats, X_full_train.iloc[:10])

                    metadata = {
                        "model_name": model_name,
                        "algorithm": algorithm,
                        "index": cfg["display_name"],
                        "horizon_sessions": horizon,
                        "selected_feature_config": w_sum["feature_config"],
                        "feature_names": w_feats,
                        "best_hyperparameters": w_params,
                        "validation_metrics": {
                            "mean_val_macro_f1": w_sum["mean_val_macro_f1"],
                            "std_val_macro_f1": w_sum["std_val_macro_f1"],
                            "mean_val_balanced_accuracy": w_sum["mean_val_balanced_accuracy"],
                            "mean_val_accuracy": w_sum["mean_val_accuracy"],
                            "train_val_f1_gap": w_sum["train_val_f1_gap"],
                        },
                        "train_date_range": {
                            "start": str(train_df["Date"].iloc[0]),
                            "end": str(train_df["Date"].iloc[-1]),
                            "train_rows": len(train_df),
                        },
                        "versions": {
                            "python": platform.python_version(),
                            "pandas": pd.__version__,
                            "numpy": np.__version__,
                            "scikit_learn": sklearn.__version__,
                            "xgboost": xgboost.__version__,
                            "joblib": joblib.__version__,
                        },
                    }
                    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

                    best_config_rows.append(
                        {
                            **w_sum,
                            "model_name": model_name,
                            "model_file": str(model_path.relative_to(root)),
                        }
                    )
                    overfit_rows.append(
                        {
                            "index": cfg["display_name"],
                            "horizon": horizon,
                            "algorithm": algorithm,
                            "feature_config": w_sum["feature_config"],
                            "mean_train_accuracy": w_sum["mean_train_accuracy"],
                            "mean_val_accuracy": w_sum["mean_val_accuracy"],
                            "train_val_acc_gap": round(
                                w_sum["mean_train_accuracy"] - w_sum["mean_val_accuracy"], 6
                            ),
                            "mean_train_macro_f1": w_sum["mean_train_macro_f1"],
                            "mean_val_macro_f1": w_sum["mean_val_macro_f1"],
                            "train_val_f1_gap": w_sum["train_val_f1_gap"],
                            "std_val_macro_f1": w_sum["std_val_macro_f1"],
                            "rejected_severe_overfit": w_sum["rejected_severe_overfit"],
                        }
                    )

                print(f"Completed {cfg['display_name']} H{horizon}...", flush=True)

        pd.DataFrame(search_rows).to_csv(out_dir / "hyperparameter_search_results.csv", index=False)
        pd.DataFrame(fold_rows_best).to_csv(out_dir / "walk_forward_validation_results.csv", index=False)
        best_df = pd.DataFrame(best_config_rows)
        best_df.to_csv(out_dir / "best_model_configurations.csv", index=False)
        pd.DataFrame(feat_comp_rows).to_csv(out_dir / "feature_configuration_comparison.csv", index=False)
        pd.DataFrame(overfit_rows).to_csv(out_dir / "overfitting_analysis.csv", index=False)

        # Build stage3_summary.txt
        lines = [
            "================================================================================",
            "LIQUIDITY SWEEP — STAGE 3: OPTIMIZATION & PURGED WALK-FORWARD VALIDATION SUMMARY",
            "Final 20% Test Set Status: UNTOUCHED (Never Evaluated in Stage 3)",
            "Primary Selection Metric : Mean Purged Walk-Forward Validation Macro F1",
            "================================================================================",
        ]
        for (idx_n, h), grp in best_df.groupby(["index", "horizon"], sort=False):
            lines.append(f"\n{idx_n} | Horizon {h}D")
            lines.append("-" * 80)
            for _, r in grp.iterrows():
                lines.append(
                    f"  {r['algorithm']:<20} ({r['feature_config']}): Val MacroF1={r['mean_val_macro_f1']:.4f} "
                    f"(±{r['std_val_macro_f1']:.4f}), BalAcc={r['mean_val_balanced_accuracy']*100:5.2f}%, "
                    f"Acc={r['mean_val_accuracy']*100:5.2f}%, F1Gap={r['train_val_f1_gap']:+.4f}"
                )
            top = grp.loc[grp["mean_val_macro_f1"].idxmax()]
            lines.append(f"  >> Winner: {top['algorithm']} ({top['feature_config']}) | Params: {top['params_json']}")
        lines.append("\n================================================================================")
        summary_txt = "\n".join(lines) + "\n"
        (out_dir / "stage3_summary.txt").write_text(summary_txt, encoding="utf-8")

        print(summary_txt)
        print(f"Saved 18 models in : {models_dir}")
        print(f"Saved 6 reports in : {out_dir}")
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
