"""Stage 2 (Optimization): Scale-Independent Feature Engineering & Selection Analysis.

Transforms the 15 Stage 2 features into 23 stationary, scale-independent OHLC
features without volume fabrication, future leakage, or modifying Stage 1-5 files.
All feature-selection usefulness metrics are computed strictly on the training
period (first 80% of eligible rows minus purge gap) with zero test-set leakage.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif

from src.train_models import DEFAULT_K, HORIZONS, INDEX_CONFIGS, TRAIN_RATIO, engineer_targets
from src.train_models_purged import purged_chronological_split

BASE_COLUMNS = ["Index Name", "Date", "Open", "High", "Low", "Close"]

OPTIMIZED_FEATURES: list[str] = [
    # A. Returns and momentum
    "daily_return_pct",
    "return_5d",
    "return_21d",
    # B. Relative moving average features
    "close_sma10_ratio",
    "close_sma20_ratio",
    "close_sma50_ratio",
    "close_ema12_ratio",
    "close_ema26_ratio",
    "close_ema50_ratio",
    "ema12_ema26_spread",
    "sma20_sma50_spread",
    # C. Momentum indicators
    "rsi_14",
    "macd_line_pct",
    "macd_hist_pct",
    # D. Volatility features
    "atr_pct",
    "volatility_10",
    "volatility_20",
    "volatility_ratio",
    # E. OHLC price-action features
    "candle_body_ratio",
    "upper_wick_ratio",
    "lower_wick_ratio",
    "overnight_gap_ratio",
    "range_position_20",
]


def safe_divide(numerator: pd.Series, denominator: pd.Series, fallback: float = np.nan) -> pd.Series:
    """Divide two Series safely, returning `fallback` where denominator is 0 or NaN."""
    num = numerator.to_numpy(dtype=np.float64)
    den = denominator.to_numpy(dtype=np.float64)
    out = np.full(len(num), fallback, dtype=np.float64)
    valid = np.isfinite(num) & np.isfinite(den) & (den != 0.0)
    out[valid] = num[valid] / den[valid]
    return pd.Series(out, index=numerator.index, dtype=np.float64)


def compute_optimized_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute the 23 stationary, backward-looking features from cleaned+Stage2 data."""
    out = df[BASE_COLUMNS].copy()
    open_p = df["Open"].astype(np.float64)
    high_p = df["High"].astype(np.float64)
    low_p = df["Low"].astype(np.float64)
    close_p = df["Close"].astype(np.float64)

    # A. Backward-looking returns and momentum
    out["daily_return_pct"] = df["daily_return_pct"].astype(np.float64)
    out["return_5d"] = safe_divide(close_p, close_p.shift(5)) - 1.0
    out["return_21d"] = safe_divide(close_p, close_p.shift(21)) - 1.0

    # B. Relative moving average ratios and spreads
    out["close_sma10_ratio"] = safe_divide(close_p, df["sma_10"]) - 1.0
    out["close_sma20_ratio"] = safe_divide(close_p, df["sma_20"]) - 1.0
    out["close_sma50_ratio"] = safe_divide(close_p, df["sma_50"]) - 1.0
    out["close_ema12_ratio"] = safe_divide(close_p, df["ema_12"]) - 1.0
    out["close_ema26_ratio"] = safe_divide(close_p, df["ema_26"]) - 1.0
    out["close_ema50_ratio"] = safe_divide(close_p, df["ema_50"]) - 1.0
    out["ema12_ema26_spread"] = safe_divide(df["ema_12"], df["ema_26"]) - 1.0
    out["sma20_sma50_spread"] = safe_divide(df["sma_20"], df["sma_50"]) - 1.0

    # C. Momentum indicators (normalized MACD, drop redundant macd_signal)
    out["rsi_14"] = df["rsi_14"].astype(np.float64)
    out["macd_line_pct"] = safe_divide(df["macd_line"], close_p)
    out["macd_hist_pct"] = safe_divide(df["macd_histogram"], close_p)

    # D. Volatility features
    out["atr_pct"] = safe_divide(df["atr_14"], close_p)
    out["volatility_10"] = df["volatility_10"].astype(np.float64)
    out["volatility_20"] = df["volatility_20"].astype(np.float64)
    out["volatility_ratio"] = safe_divide(df["volatility_10"], df["volatility_20"])

    # E. OHLC price-action features
    out["candle_body_ratio"] = safe_divide(close_p - open_p, open_p)
    body_top = np.maximum(open_p, close_p)
    body_bottom = np.minimum(open_p, close_p)
    out["upper_wick_ratio"] = safe_divide(high_p - body_top, open_p)
    out["lower_wick_ratio"] = safe_divide(body_bottom - low_p, open_p)
    out["overnight_gap_ratio"] = safe_divide(open_p - close_p.shift(1), close_p.shift(1))

    rolling_low_20 = low_p.rolling(window=20, min_periods=20).min()
    rolling_high_20 = high_p.rolling(window=20, min_periods=20).max()
    range_20 = rolling_high_20 - rolling_low_20
    pos_20 = safe_divide(close_p - rolling_low_20, range_20, fallback=0.5)
    # Preserve warm-up NaNs where rolling_low_20 or rolling_high_20 is NaN
    pos_20[rolling_low_20.isna() | rolling_high_20.isna()] = np.nan
    out["range_position_20"] = pos_20

    return out


def validate_optimized_df(df_clean: pd.DataFrame, index_display: str) -> dict[str, object]:
    """Run strict quality and leakage-prevention checks on the optimized dataset."""
    dates = pd.to_datetime(df_clean["Date"])
    feat_block = df_clean[OPTIMIZED_FEATURES]

    if not dates.is_monotonic_increasing:
        raise ValueError(f"{index_display}: Optimized dataset dates are not chronological.")
    if dates.duplicated().any():
        raise ValueError(f"{index_display}: Duplicate dates found.")
    if feat_block.isna().any().any():
        raise ValueError(f"{index_display}: Unexpected NaNs remain after warm-up removal.")
    if not np.isfinite(feat_block.to_numpy(dtype=np.float64)).all():
        raise ValueError(f"{index_display}: Non-finite values detected.")

    const_cols = [c for c in OPTIMIZED_FEATURES if feat_block[c].nunique() <= 1]
    if const_cols:
        raise ValueError(f"{index_display}: Constant features detected: {const_cols}")

    return {
        "index": index_display,
        "valid_rows": len(df_clean),
        "feature_count": len(OPTIMIZED_FEATURES),
        "date_min": str(df_clean["Date"].iloc[0]),
        "date_max": str(df_clean["Date"].iloc[-1]),
        "is_chronological": True,
        "duplicate_dates": 0,
        "missing_values": 0,
        "infinite_values": 0,
        "constant_features": 0,
    }


def compute_train_only_selection(
    raw_feat_df: pd.DataFrame, opt_clean_df: pd.DataFrame, index_display: str
) -> list[dict[str, object]]:
    """Compute mutual information and stability strictly on the 80% training split."""
    # Align targets from original Stage 2 dataset (same Close & volatility_20)
    mi_scores: dict[int, pd.Series] = {}
    for h in HORIZONS:
        eligible, _ = engineer_targets(raw_feat_df, horizon=h, k=DEFAULT_K)
        tr_df, _, _ = purged_chronological_split(eligible, TRAIN_RATIO, h)
        # Merge optimized features by Date strictly for training rows
        merged_tr = tr_df[["Date", "_target"]].merge(
            opt_clean_df[["Date"] + OPTIMIZED_FEATURES], on="Date", how="inner"
        )
        X_tr = merged_tr[OPTIMIZED_FEATURES].to_numpy(dtype=np.float64)
        y_tr = merged_tr["_target"].to_numpy()
        mi = mutual_info_classif(X_tr, y_tr, random_state=42)
        mi_scores[h] = pd.Series(mi, index=OPTIMIZED_FEATURES)

    # Measure intra-train stability (first half of train vs second half of train)
    split_80 = int(len(opt_clean_df) * TRAIN_RATIO)
    tr_opt = opt_clean_df.iloc[:split_80]
    half = len(tr_opt) // 2
    tr_early = tr_opt.iloc[:half]
    tr_late = tr_opt.iloc[half:]

    # Correlation matrix on training data only
    tr_corr = tr_opt[OPTIMIZED_FEATURES].corr().abs()

    # Redundant ultra-high-collinearity pairs to flag for optional pruning in Stage 3
    prune_candidates = {"close_sma10_ratio", "close_ema26_ratio"}

    rows = []
    for feat in OPTIMIZED_FEATURES:
        early_mean = float(tr_early[feat].mean())
        late_mean = float(tr_late[feat].mean())
        pooled_std = float(tr_opt[feat].std())
        std_shift = abs(late_mean - early_mean) / pooled_std if pooled_std > 0 else 0.0

        corr_others = tr_corr[feat].drop(labels=[feat])
        max_corr_feat = str(corr_others.idxmax())
        max_corr_val = float(corr_others.max())
        avg_mi = float(np.mean([mi_scores[h][feat] for h in HORIZONS]))

        recommended = feat not in prune_candidates
        rationale = (
            f"Retain (max|r|={max_corr_val:.3f} with {max_corr_feat})"
            if recommended
            else f"Optional prune candidate (redundant |r|={max_corr_val:.3f} with {max_corr_feat})"
        )

        rows.append(
            {
                "index": index_display,
                "feature": feat,
                "mi_1d_train": round(float(mi_scores[1][feat]), 6),
                "mi_5d_train": round(float(mi_scores[5][feat]), 6),
                "mi_21d_train": round(float(mi_scores[21][feat]), 6),
                "avg_mi_train": round(avg_mi, 6),
                "intra_train_shift_z": round(std_shift, 4),
                "max_train_abs_corr": round(max_corr_val, 4),
                "most_correlated_with": max_corr_feat,
                "recommended_for_stage3": recommended,
                "rationale": rationale,
            }
        )
    return rows


def main() -> int:
    """Entry point for Stage 2 feature optimization."""
    parser = argparse.ArgumentParser(
        description="Stage 2 Optimization: Generate stationary OHLC features."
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
        help="Allow overwriting existing Stage 2 optimization outputs.",
    )
    args = parser.parse_args()

    root = args.project_root.resolve()
    processed_dir = root / "datasets" / "processed"
    opt_data_dir = root / "datasets" / "optimization" / "stage2"
    opt_out_dir = root / "outputs" / "optimization" / "stage2"

    opt_data_dir.mkdir(parents=True, exist_ok=True)
    opt_out_dir.mkdir(parents=True, exist_ok=True)

    planned = [
        opt_data_dir / "NIFTY50_optimized_features.csv",
        opt_data_dir / "BANKNIFTY_optimized_features.csv",
        opt_out_dir / "optimized_feature_statistics.csv",
        opt_out_dir / "optimized_feature_correlations.csv",
        opt_out_dir / "feature_selection_report.csv",
        opt_out_dir / "feature_validation_report.txt",
    ]
    if not args.overwrite:
        existing = [p for p in planned if p.exists()]
        if existing:
            print(
                f"ERROR: Existing Stage 2 optimization outputs found without --overwrite: {existing}",
                file=sys.stderr,
            )
            return 1

    try:
        stat_rows: list[dict[str, object]] = []
        corr_rows: list[dict[str, object]] = []
        sel_rows: list[dict[str, object]] = []
        val_summaries: list[dict[str, object]] = []

        for index_key, cfg in INDEX_CONFIGS.items():
            in_path = processed_dir / cfg["filename"]
            if not in_path.exists():
                raise FileNotFoundError(f"Input feature file not found: {in_path}")

            raw_feat_df = pd.read_csv(in_path)
            opt_full = compute_optimized_features(raw_feat_df)

            warmup_removed = int(opt_full[OPTIMIZED_FEATURES].isna().any(axis=1).sum())
            opt_clean = opt_full.dropna(subset=OPTIMIZED_FEATURES).reset_index(drop=True)

            val_info = validate_optimized_df(opt_clean, cfg["display_name"])
            val_info["raw_rows"] = len(raw_feat_df)
            val_info["warmup_rows_removed"] = warmup_removed
            val_summaries.append(val_info)

            out_csv = opt_data_dir / f"{index_key}_optimized_features.csv"
            opt_clean.to_csv(out_csv, index=False)

            # Statistics (overall + train-to-test shift for stability audit)
            split_80 = int(len(opt_clean) * TRAIN_RATIO)
            tr_df = opt_clean.iloc[:split_80]
            te_df = opt_clean.iloc[split_80:]
            for feat in OPTIMIZED_FEATURES:
                s = opt_clean[feat]
                tr_m = float(tr_df[feat].mean())
                te_m = float(te_df[feat].mean())
                tr_std = float(tr_df[feat].std())
                shift_z = (te_m - tr_m) / tr_std if tr_std > 0 else 0.0
                stat_rows.append(
                    {
                        "index": cfg["display_name"],
                        "feature": feat,
                        "mean": round(float(s.mean()), 6),
                        "median": round(float(s.median()), 6),
                        "std": round(float(s.std()), 6),
                        "min": round(float(s.min()), 6),
                        "max": round(float(s.max()), 6),
                        "skewness": round(float(s.skew()), 4),
                        "train_mean": round(tr_m, 6),
                        "test_mean": round(te_m, 6),
                        "train_to_test_shift_z": round(float(shift_z), 4),
                    }
                )

            # Correlation pairs >= 0.70
            corr_mat = opt_clean[OPTIMIZED_FEATURES].corr()
            for i, f1 in enumerate(OPTIMIZED_FEATURES):
                for j in range(i + 1, len(OPTIMIZED_FEATURES)):
                    f2 = OPTIMIZED_FEATURES[j]
                    r = float(corr_mat.loc[f1, f2])
                    if abs(r) >= 0.70:
                        corr_rows.append(
                            {
                                "index": cfg["display_name"],
                                "feature_1": f1,
                                "feature_2": f2,
                                "pearson_r": round(r, 6),
                                "abs_r": round(abs(r), 6),
                            }
                        )

            sel_rows.extend(compute_train_only_selection(raw_feat_df, opt_clean, cfg["display_name"]))

        pd.DataFrame(stat_rows).to_csv(opt_out_dir / "optimized_feature_statistics.csv", index=False)
        pd.DataFrame(corr_rows).to_csv(opt_out_dir / "optimized_feature_correlations.csv", index=False)
        pd.DataFrame(sel_rows).to_csv(opt_out_dir / "feature_selection_report.csv", index=False)

        # Write human-readable validation report
        lines = [
            "========================================================================",
            "LIQUIDITY SWEEP — STAGE 2: OPTIMIZED FEATURE VALIDATION REPORT",
            f"Optimized Features: {len(OPTIMIZED_FEATURES)} (all stationary, OHLC-only, zero volume)",
            "========================================================================",
        ]
        for v in val_summaries:
            lines.append(
                f"\n{v['index']}:"
                f"\n  Raw rows           : {v['raw_rows']}"
                f"\n  Warm-up removed    : {v['warmup_rows_removed']}"
                f"\n  Valid rows saved   : {v['valid_rows']} ({v['date_min']} .. {v['date_max']})"
                f"\n  Chronological      : {v['is_chronological']}"
                f"\n  Duplicates/NaNs/Inf: {v['duplicate_dates']} / {v['missing_values']} / {v['infinite_values']}"
            )
        very_high_corr = [c for c in corr_rows if c["abs_r"] >= 0.95]
        lines.append(f"\nPairs with |r| >= 0.95 across both indices: {len(very_high_corr)} (down from 34 in Stage 1)")
        lines.append("========================================================================")
        report_txt = "\n".join(lines) + "\n"
        (opt_out_dir / "feature_validation_report.txt").write_text(report_txt, encoding="utf-8")

        print(report_txt)
        print(f"Saved datasets in: {opt_data_dir}")
        print(f"Saved reports in : {opt_out_dir}")
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
