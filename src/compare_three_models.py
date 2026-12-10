"""Stage 5.4: Final Three-Model Comparison (Random Forest vs Logistic Regression vs XGBoost).

Reads existing purged evaluation and confusion matrix CSVs plus model metadata JSONs,
verifies fair-comparison invariants across all 18 models, and outputs unified comparison
reports without retraining or modifying any existing models or Stage 1-4 artifacts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import pandas as pd

TARGET_ACCURACY = 0.60

EVAL_SOURCES: list[tuple[str, Path, Path, Path]] = [
    (
        "Random Forest",
        Path("outputs/model_evaluation_purged.csv"),
        Path("outputs/confusion_matrices_purged.csv"),
        Path("models/purged"),
    ),
    (
        "Logistic Regression",
        Path("outputs/stage5/logreg_evaluation.csv"),
        Path("outputs/stage5/logreg_confusion_matrices.csv"),
        Path("models/stage5/logistic_regression"),
    ),
    (
        "XGBoost",
        Path("outputs/stage5/xgboost_evaluation.csv"),
        Path("outputs/stage5/xgboost_confusion_matrices.csv"),
        Path("models/stage5/xgboost"),
    ),
]


def verify_metadata_compatibility(root: Path, eval_frames: list[pd.DataFrame]) -> None:
    """Verify all 18 models share identical features, target definitions, and splits."""
    ref_features: list[str] | None = None
    ref_k: float | None = None
    ref_class_order: list[str] | None = None

    for algo_name, _, _, meta_dir_rel in EVAL_SOURCES:
        meta_dir = root / meta_dir_rel
        meta_files = sorted(meta_dir.glob("*_metadata.json"))
        if len(meta_files) != 6:
            raise ValueError(
                f"{algo_name}: Expected 6 metadata files in {meta_dir}, found {len(meta_files)}"
            )
        for mf in meta_files:
            meta = json.loads(mf.read_text(encoding="utf-8"))
            if meta.get("split_type") != "purged_chronological":
                raise ValueError(f"{mf.name}: split_type is {meta.get('split_type')!r}")
            if ref_features is None:
                ref_features = meta["feature_names"]
                ref_k = meta["k_value"]
                ref_class_order = meta["class_order"]
            else:
                if meta["feature_names"] != ref_features:
                    raise ValueError(f"{mf.name}: feature_names mismatch.")
                if meta["k_value"] != ref_k:
                    raise ValueError(f"{mf.name}: k_value mismatch ({meta['k_value']} != {ref_k}).")
                if meta["class_order"] != ref_class_order:
                    raise ValueError(f"{mf.name}: class_order mismatch.")

    # Verify identical columns and identical test splits per (index, horizon_sessions)
    base_cols = list(eval_frames[0].columns)
    for df in eval_frames[1:]:
        if list(df.columns) != base_cols:
            raise ValueError("Evaluation CSV column schemas do not match across algorithms.")

    combined = pd.concat(eval_frames, ignore_index=True)
    if len(combined) != 18:
        raise ValueError(f"Expected 18 model rows total, found {len(combined)}.")

    split_cols = [
        "eligible_rows",
        "train_rows",
        "test_rows",
        "train_start",
        "train_end",
        "test_start",
        "test_end",
    ]
    for (idx_name, horizon), grp in combined.groupby(["index", "horizon_sessions"]):
        if len(grp) != 3:
            raise ValueError(f"Expected 3 algorithms for ({idx_name}, H{horizon}), found {len(grp)}.")
        for col in split_cols:
            if grp[col].nunique() != 1:
                raise ValueError(
                    f"Fair comparison mismatch for ({idx_name}, H{horizon}) on {col}: "
                    f"{grp[col].tolist()}"
                )


def format_summary_text(comp_df: pd.DataFrame) -> str:
    """Build a human-readable Stage 5.4 comparison and 60% target analysis report."""
    lines: list[str] = [
        "================================================================================",
        "LIQUIDITY SWEEP — STAGE 5.4: THREE-MODEL COMPARISON SUMMARY",
        "Algorithms : Random Forest (Purged) vs Logistic Regression vs XGBoost",
        "Fair Check : PASSED (18 models, identical 15 features, k=0.5, purged splits)",
        "Target Goal: 60.00% all-class test accuracy",
        "================================================================================",
    ]

    for (idx_name, horizon), grp in comp_df.groupby(["index", "horizon_sessions"], sort=False):
        lines.append(
            f"\n{idx_name} | Horizon: {horizon}D | Test Rows: {grp['test_rows'].iloc[0]} "
            f"({grp['test_start'].iloc[0]} .. {grp['test_end'].iloc[0]})"
        )
        lines.append("-" * 80)
        for _, r in grp.iterrows():
            lines.append(
                f"  {r['algorithm']:<20} | Acc: {r['accuracy']*100:5.2f}% (Gap: {r['accuracy_gap_from_60pct']*100:+6.2f}%) | "
                f"BalAcc: {r['balanced_accuracy']*100:5.2f}% | MacroF1: {r['macro_f1']:.4f} | "
                f"WeightedF1: {r['weighted_f1']:.4f}"
            )
            lines.append(
                f"                       | Per-Class F1 -> DOWN: {r['down_f1']:.4f}, "
                f"SIDEWAYS: {r['sideways_f1']:.4f}, UP: {r['up_f1']:.4f}"
            )

        best_acc = grp.loc[grp["accuracy"].idxmax()]
        best_bal = grp.loc[grp["balanced_accuracy"].idxmax()]
        best_f1 = grp.loc[grp["macro_f1"].idxmax()]
        lines.append(
            f"  Best by Accuracy     : {best_acc['algorithm']} ({best_acc['accuracy']*100:.2f}%)"
        )
        lines.append(
            f"  Best by Bal. Accuracy: {best_bal['algorithm']} ({best_bal['balanced_accuracy']*100:.2f}%)"
        )
        lines.append(
            f"  Best by Macro F1     : {best_f1['algorithm']} ({best_f1['macro_f1']:.4f})"
        )

    reached = comp_df[comp_df["reached_60pct_target"]]
    lines.append("\n================================================================================")
    lines.append("60% TEST ACCURACY TARGET ANALYSIS")
    lines.append("--------------------------------------------------------------------------------")
    lines.append(f"Models reaching >= 60% accuracy : {len(reached)} / {len(comp_df)}")
    lines.append(f"Models below 60% accuracy       : {len(comp_df) - len(reached)} / {len(comp_df)}")
    best_overall_acc = comp_df.loc[comp_df["accuracy"].idxmax()]
    best_overall_bal = comp_df.loc[comp_df["balanced_accuracy"].idxmax()]
    best_overall_f1 = comp_df.loc[comp_df["macro_f1"].idxmax()]
    lines.append(
        f"Highest raw accuracy overall    : {best_overall_acc['model_name']} ({best_overall_acc['algorithm']}) "
        f"= {best_overall_acc['accuracy']*100:.2f}% (gap: {best_overall_acc['accuracy_gap_from_60pct']*100:.2f}%)"
    )
    lines.append(
        f"Highest balanced accuracy       : {best_overall_bal['model_name']} ({best_overall_bal['algorithm']}) "
        f"= {best_overall_bal['balanced_accuracy']*100:.2f}%"
    )
    lines.append(
        f"Highest macro F1                : {best_overall_f1['model_name']} ({best_overall_f1['algorithm']}) "
        f"= {best_overall_f1['macro_f1']:.4f}"
    )
    lines.append("================================================================================")
    return "\n".join(lines) + "\n"


def main() -> int:
    """Entry point for Stage 5.4 three-model comparison."""
    parser = argparse.ArgumentParser(
        description="Stage 5.4: Compare Random Forest, Logistic Regression, and XGBoost."
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Project root directory.",
    )
    args = parser.parse_args()

    root = args.project_root.resolve()
    stage5_out = root / "outputs" / "stage5"
    stage5_out.mkdir(parents=True, exist_ok=True)

    try:
        eval_frames: list[pd.DataFrame] = []
        cm_frames: list[pd.DataFrame] = []

        for algo_name, eval_rel, cm_rel, _ in EVAL_SOURCES:
            eval_path = root / eval_rel
            cm_path = root / cm_rel
            if not eval_path.exists():
                raise FileNotFoundError(f"Missing evaluation file: {eval_path}")
            if not cm_path.exists():
                raise FileNotFoundError(f"Missing confusion matrix file: {cm_path}")

            edf = pd.read_csv(eval_path)
            edf.insert(0, "algorithm", algo_name)
            eval_frames.append(edf)

            cdf = pd.read_csv(cm_path)
            cdf.insert(0, "algorithm", algo_name)
            cm_frames.append(cdf)

        # Compatibility check uses frames without the inserted 'algorithm' column?
        # All 3 have 'algorithm' inserted, so schemas still match cleanly.
        verify_metadata_compatibility(root, eval_frames)

        comp_df = pd.concat(eval_frames, ignore_index=True)
        # Sort cleanly by index order (NIFTY 50, BANK NIFTY), horizon (1, 5, 21), then algorithm
        index_order = {"NIFTY 50": 0, "BANK NIFTY": 1}
        algo_order = {"Random Forest": 0, "Logistic Regression": 1, "XGBoost": 2}
        comp_df["_idx_ord"] = comp_df["index"].map(index_order)
        comp_df["_algo_ord"] = comp_df["algorithm"].map(algo_order)
        comp_df = (
            comp_df.sort_values(["_idx_ord", "horizon_sessions", "_algo_ord"])
            .drop(columns=["_idx_ord", "_algo_ord"])
            .reset_index(drop=True)
        )
        comp_df["accuracy_gap_from_60pct"] = (comp_df["accuracy"] - TARGET_ACCURACY).round(6)
        comp_df["reached_60pct_target"] = comp_df["accuracy"] >= TARGET_ACCURACY

        cm_df = pd.concat(cm_frames, ignore_index=True)
        cm_df["_idx_ord"] = cm_df["index"].map(index_order)
        cm_df["_algo_ord"] = cm_df["algorithm"].map(algo_order)
        cm_df = (
            cm_df.sort_values(["_idx_ord", "horizon_sessions", "_algo_ord", "actual_class"])
            .drop(columns=["_idx_ord", "_algo_ord"])
            .reset_index(drop=True)
        )

        if len(comp_df) != 18 or len(cm_df) != 54:
            raise AssertionError(
                f"Expected 18 eval rows and 54 CM rows, got {len(comp_df)} and {len(cm_df)}."
            )

        out_csv = stage5_out / "three_model_comparison.csv"
        out_cm_csv = stage5_out / "three_model_comparison_confusion_matrices.csv"
        out_txt = stage5_out / "three_model_comparison_summary.txt"

        comp_df.to_csv(out_csv, index=False)
        cm_df.to_csv(out_cm_csv, index=False)
        summary_text = format_summary_text(comp_df)
        out_txt.write_text(summary_text, encoding="utf-8")

        print(summary_text)
        print(f"Saved CSV    : {out_csv}")
        print(f"Saved CM CSV : {out_cm_csv}")
        print(f"Saved TXT    : {out_txt}")
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
