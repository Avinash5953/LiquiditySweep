"""Stage 4 (Optimization): Final Untouched 20% Test-Set Evaluation.

Evaluates the six locked Stage 3 models once on the original untouched chronological
20% test set, generates confusion matrices, and compares against Stage 5 baselines
without retraining, tuning, or modifying any existing files.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from src.optimization.optimize_features import OPTIMIZED_FEATURES
from src.optimization.validation import engineer_targets_optimized
from src.train_models import CLASS_ORDER, DEFAULT_K, INDEX_CONFIGS, TRAIN_RATIO
from src.train_models_purged import purged_chronological_split

INT_TO_CLASS = {0: "DOWN", 1: "SIDEWAYS", 2: "UP"}

LOCKED_MODELS: list[str] = [
    "nifty50_rf_1d_opt",
    "nifty50_logreg_5d_opt",
    "nifty50_logreg_21d_opt",
    "banknifty_rf_1d_opt",
    "banknifty_logreg_5d_opt",
    "banknifty_logreg_21d_opt",
]

SECONDARY_21D_MODELS: list[str] = [
    "nifty50_xgb_21d_opt",
    "banknifty_xgb_21d_opt",
]


def evaluate_model_on_test(
    model_name: str,
    models_dir: Path,
    datasets: dict[str, pd.DataFrame],
) -> tuple[dict[str, object], list[dict[str, object]]]:
    """Load a locked model + metadata and evaluate it once on the untouched test set."""
    model_path = models_dir / f"{model_name}.joblib"
    meta_path = models_dir / f"{model_name}_metadata.json"

    if not model_path.exists() or not meta_path.exists():
        raise FileNotFoundError(f"Missing model or metadata for {model_name} in {models_dir}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    model = joblib.load(model_path)

    idx_disp = meta["index"]
    horizon = int(meta["horizon_sessions"])
    algorithm = meta["algorithm"]
    feature_names: list[str] = meta["feature_names"]

    if list(getattr(model, "feature_names_in_", [])) != feature_names:
        raise AssertionError(f"{model_name}: feature_names_in_ mismatch with metadata.")

    eligible_df = engineer_targets_optimized(
        datasets[idx_disp], horizon=horizon, k=DEFAULT_K, feature_cols=OPTIMIZED_FEATURES
    )
    train_df, test_df, _ = purged_chronological_split(
        eligible_df, train_ratio=TRAIN_RATIO, purge_gap=horizon
    )

    # Verify training dates match metadata
    if str(train_df["Date"].iloc[0]) != meta["train_date_range"]["start"] or str(
        train_df["Date"].iloc[-1]
    ) != meta["train_date_range"]["end"]:
        raise AssertionError(f"{model_name}: Training date range mismatch.")

    X_test = test_df[feature_names]
    y_test = test_df["_target"]

    y_pred = model.predict(X_test)
    if algorithm == "XGBoost":
        y_pred = np.array([INT_TO_CLASS[int(c)] for c in y_pred], dtype=object)

    y_proba = model.predict_proba(X_test)
    if np.any(y_proba < 0.0) or np.any(y_proba > 1.0) or not np.allclose(y_proba.sum(axis=1), 1.0, atol=1e-6):
        raise AssertionError(f"{model_name}: Invalid test probability distribution.")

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
    cm = confusion_matrix(y_test, y_pred, labels=CLASS_ORDER).tolist()

    eval_row: dict[str, object] = {
        "model_name": model_name,
        "algorithm": algorithm,
        "index": idx_disp,
        "horizon_sessions": horizon,
        "feature_config": meta["selected_feature_config"],
        "n_features": len(feature_names),
        "test_rows": len(test_df),
        "test_start": str(test_df["Date"].iloc[0]),
        "test_end": str(test_df["Date"].iloc[-1]),
        "accuracy": round(acc, 6),
        "balanced_accuracy": round(bal_acc, 6),
        "macro_precision": round(float(macro_p), 6),
        "macro_recall": round(float(macro_r), 6),
        "macro_f1": round(float(macro_f1), 6),
        "weighted_precision": round(float(weighted_p), 6),
        "weighted_recall": round(float(weighted_r), 6),
        "weighted_f1": round(float(weighted_f1), 6),
    }
    for i, cls in enumerate(CLASS_ORDER):
        key = cls.lower()
        eval_row[f"{key}_precision"] = round(float(cls_p[i]), 6)
        eval_row[f"{key}_recall"] = round(float(cls_r[i]), 6)
        eval_row[f"{key}_f1"] = round(float(cls_f1[i]), 6)
        eval_row[f"{key}_support"] = int(cls_support[i])

    cm_rows = []
    for i, actual_cls in enumerate(CLASS_ORDER):
        cm_rows.append(
            {
                "model_name": model_name,
                "algorithm": algorithm,
                "index": idx_disp,
                "horizon_sessions": horizon,
                "actual_class": actual_cls,
                "pred_DOWN": cm[i][0],
                "pred_SIDEWAYS": cm[i][1],
                "pred_UP": cm[i][2],
            }
        )

    return eval_row, cm_rows


def build_baseline_comparison(
    opt_df: pd.DataFrame, stage5_comp_path: Path
) -> pd.DataFrame:
    """Compare locked Stage 4 models against Stage 5 same-algorithm and best-for-horizon."""
    s5_df = pd.read_csv(stage5_comp_path)
    comp_rows = []

    for _, r in opt_df.iterrows():
        idx_disp = r["index"]
        h = int(r["horizon_sessions"])
        algo = r["algorithm"]

        s5_sub = s5_df[(s5_df["index"] == idx_disp) & (s5_df["horizon_sessions"] == h)]
        same_algo = s5_sub[s5_sub["algorithm"] == algo].iloc[0]
        best_f1_row = s5_sub.loc[s5_sub["macro_f1"].idxmax()]

        # Verify identical test split
        if int(r["test_rows"]) != int(same_algo["test_rows"]) or r["test_start"] != same_algo["test_start"]:
            raise AssertionError(f"Test split mismatch for {idx_disp} H{h}.")

        comp_rows.append(
            {
                "index": idx_disp,
                "horizon_sessions": h,
                "opt_model_name": r["model_name"],
                "opt_algorithm": algo,
                "opt_feature_config": r["feature_config"],
                "opt_accuracy": r["accuracy"],
                "opt_balanced_accuracy": r["balanced_accuracy"],
                "opt_macro_f1": r["macro_f1"],
                "stage5_same_algo_accuracy": same_algo["accuracy"],
                "stage5_same_algo_bal_acc": same_algo["balanced_accuracy"],
                "stage5_same_algo_macro_f1": same_algo["macro_f1"],
                "diff_vs_same_algo_acc": round(r["accuracy"] - float(same_algo["accuracy"]), 6),
                "diff_vs_same_algo_bal_acc": round(
                    r["balanced_accuracy"] - float(same_algo["balanced_accuracy"]), 6
                ),
                "diff_vs_same_algo_macro_f1": round(r["macro_f1"] - float(same_algo["macro_f1"]), 6),
                "stage5_best_macro_f1_algo": best_f1_row["algorithm"],
                "stage5_best_macro_f1": best_f1_row["macro_f1"],
                "stage5_best_macro_f1_acc": best_f1_row["accuracy"],
                "diff_vs_stage5_best_macro_f1": round(
                    r["macro_f1"] - float(best_f1_row["macro_f1"]), 6
                ),
            }
        )

    return pd.DataFrame(comp_rows)


def main() -> int:
    """Entry point for Stage 4 final untouched test-set evaluation."""
    parser = argparse.ArgumentParser(
        description="Stage 4 Optimization: Single-pass evaluation on untouched 20% test set."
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
        help="Allow overwriting existing Stage 4 outputs.",
    )
    args = parser.parse_args()

    root = args.project_root.resolve()
    opt_data_dir = root / "datasets" / "optimization" / "stage2"
    models_dir = root / "models" / "optimization" / "stage3"
    out_dir = root / "outputs" / "optimization" / "stage4"
    stage5_comp_path = root / "outputs" / "stage5" / "three_model_comparison.csv"

    out_dir.mkdir(parents=True, exist_ok=True)
    if not args.overwrite and any(out_dir.iterdir()):
        print(
            f"ERROR: Existing Stage 4 outputs found in {out_dir} without --overwrite.",
            file=sys.stderr,
        )
        return 1

    try:
        datasets = {
            cfg["display_name"]: pd.read_csv(opt_data_dir / f"{k}_optimized_features.csv")
            for k, cfg in INDEX_CONFIGS.items()
        }

        eval_rows = []
        cm_rows = []
        for mname in LOCKED_MODELS:
            er, cmr = evaluate_model_on_test(mname, models_dir, datasets)
            eval_rows.append(er)
            cm_rows.extend(cmr)

        sec_rows = []
        for mname in SECONDARY_21D_MODELS:
            er, _ = evaluate_model_on_test(mname, models_dir, datasets)
            sec_rows.append(er)

        opt_df = pd.DataFrame(eval_rows)
        cm_df = pd.DataFrame(cm_rows)
        sec_df = pd.DataFrame(sec_rows)
        comp_df = build_baseline_comparison(opt_df, stage5_comp_path)

        opt_df.to_csv(out_dir / "final_test_evaluation.csv", index=False)
        cm_df.to_csv(out_dir / "final_test_confusion_matrices.csv", index=False)
        comp_df.to_csv(out_dir / "baseline_vs_optimized_comparison.csv", index=False)
        sec_df.to_csv(out_dir / "secondary_21d_xgb_benchmark.csv", index=False)

        lines = [
            "================================================================================",
            "LIQUIDITY SWEEP — STAGE 4: FINAL UNTOUCHED 20% TEST-SET EVALUATION",
            "================================================================================",
        ]
        for _, r in opt_df.iterrows():
            c_row = comp_df[comp_df["opt_model_name"] == r["model_name"]].iloc[0]
            lines.append(
                f"\n{r['index']} | {r['horizon_sessions']}D | {r['model_name']} ({r['algorithm']}, {r['feature_config']})"
            )
            lines.append(
                f"  Test ({r['test_rows']} rows, {r['test_start']}..{r['test_end']}): "
                f"Acc={r['accuracy']*100:.2f}%, BalAcc={r['balanced_accuracy']*100:.2f}%, "
                f"MacroF1={r['macro_f1']:.4f}, WeightedF1={r['weighted_f1']:.4f}"
            )
            lines.append(
                f"  Per-Class F1 -> DOWN: {r['down_f1']:.4f}, SIDEWAYS: {r['sideways_f1']:.4f}, UP: {r['up_f1']:.4f}"
            )
            lines.append(
                f"  vs Stage 5 Same Algo : Acc {c_row['diff_vs_same_algo_acc']*100:+.2f}%, "
                f"BalAcc {c_row['diff_vs_same_algo_bal_acc']*100:+.2f}%, "
                f"MacroF1 {c_row['diff_vs_same_algo_macro_f1']:+.4f}"
            )
            lines.append(
                f"  vs Stage 5 Best F1   : {c_row['stage5_best_macro_f1_algo']} ({c_row['stage5_best_macro_f1']:.4f}) -> "
                f"Diff {c_row['diff_vs_stage5_best_macro_f1']:+.4f}"
            )

        lines.append("\n--- Secondary 21D XGBoost Benchmarks (Overfit Reference Only) ---")
        for _, r in sec_df.iterrows():
            lines.append(
                f"  {r['model_name']}: Acc={r['accuracy']*100:.2f}%, BalAcc={r['balanced_accuracy']*100:.2f}%, "
                f"MacroF1={r['macro_f1']:.4f} (DOWN={r['down_f1']:.4f}, SIDE={r['sideways_f1']:.4f}, UP={r['up_f1']:.4f})"
            )
        lines.append("================================================================================")
        report_txt = "\n".join(lines) + "\n"
        (out_dir / "stage4_final_report.txt").write_text(report_txt, encoding="utf-8")

        print(report_txt)
        print(f"Saved Stage 4 outputs in: {out_dir}")
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
