"""Stage 2: Technical Indicator Feature Engineering for NIFTY 50 and BANK NIFTY.

Computes strictly backward-looking technical indicators on the complete chronological
cleaned datasets without data leakage, volume fabrication, or target labels.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ORIGINAL_COLUMNS = ["Index Name", "Date", "Open", "High", "Low", "Close"]
FEATURE_COLUMNS = [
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


@dataclass
class FeatureReport:
    """Validation and summary report for Stage 2 feature engineering."""

    index_key: str
    total_rows: int
    total_columns: int
    date_min: str
    date_max: str
    is_chronological: bool
    duplicate_dates_count: int
    ohlc_preserved: bool
    inf_counts: dict[str, int]
    nan_counts: dict[str, int]
    manual_checks_passed: bool
    output_path: Path


def wilder_smooth(values: pd.Series, period: int, start_idx: int) -> pd.Series:
    """Apply Wilder's recursive smoothing starting at `start_idx` using SMA seed.

    Indices `< start_idx` remain NaN. At `start_idx`, the value is the simple
    average of `values[start_idx - period + 1 : start_idx + 1]`. Subsequent
    values follow: `out[i] = (out[i - 1] * (period - 1) + values[i]) / period`.
    """
    result = np.full(len(values), np.nan, dtype=np.float64)
    arr = values.to_numpy(dtype=np.float64)

    if len(arr) <= start_idx:
        return pd.Series(result, index=values.index, dtype=np.float64)

    seed_slice = arr[start_idx - period + 1 : start_idx + 1]
    if np.isnan(seed_slice).any():
        return pd.Series(result, index=values.index, dtype=np.float64)

    result[start_idx] = float(np.mean(seed_slice))
    for i in range(start_idx + 1, len(arr)):
        result[i] = (result[i - 1] * (period - 1) + arr[i]) / period

    return pd.Series(result, index=values.index, dtype=np.float64)


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Compute Wilder-smoothed RSI over `period` sessions."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    # First delta is at index 1, so the first full `period` deltas end at index `period`.
    avg_gain = wilder_smooth(gain, period=period, start_idx=period)
    avg_loss = wilder_smooth(loss, period=period, start_idx=period)

    rsi = pd.Series(np.nan, index=close.index, dtype=np.float64)
    valid = avg_gain.notna() & avg_loss.notna()

    both_zero = valid & (avg_gain == 0.0) & (avg_loss == 0.0)
    zero_loss = valid & (avg_loss == 0.0) & (avg_gain > 0.0)
    normal = valid & (avg_loss > 0.0)

    rsi.loc[both_zero] = 50.0
    rsi.loc[zero_loss] = 100.0
    rs = avg_gain.loc[normal] / avg_loss.loc[normal]
    rsi.loc[normal] = 100.0 - (100.0 / (1.0 + rs))
    return rsi


def compute_atr(
    high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14
) -> pd.Series:
    """Compute Wilder-smoothed Average True Range (ATR) over `period` sessions."""
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1, skipna=False)

    # Index 0 has NaN prev_close, so first valid TR is at index 1; seed at index `period`.
    return wilder_smooth(tr, period=period, start_idx=period)


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Compute all Stage 2 technical indicators on a chronologically sorted DataFrame."""
    out = df.copy()
    close = out["Close"].astype(np.float64)
    high = out["High"].astype(np.float64)
    low = out["Low"].astype(np.float64)

    # 1. Daily Returns (percentage fractional return and log return)
    out["daily_return_pct"] = close.pct_change()
    out["daily_log_return"] = np.log(close / close.shift(1))

    # 2. Simple Moving Averages (SMA 10, 20, 50)
    for window in (10, 20, 50):
        out[f"sma_{window}"] = close.rolling(window=window, min_periods=window).mean()

    # 3. Exponential Moving Averages (EMA 12, 26, 50) with min_periods=span
    for span in (12, 26, 50):
        out[f"ema_{span}"] = close.ewm(span=span, adjust=False, min_periods=span).mean()

    # 4. Relative Strength Index (RSI 14, Wilder smoothing)
    out["rsi_14"] = compute_rsi(close, period=14)

    # 5. MACD (12, 26, 9)
    out["macd_line"] = out["ema_12"] - out["ema_26"]
    out["macd_signal"] = out["macd_line"].ewm(span=9, adjust=False, min_periods=9).mean()
    out["macd_histogram"] = out["macd_line"] - out["macd_signal"]

    # 6. Average True Range (ATR 14, Wilder smoothing)
    out["atr_14"] = compute_atr(high, low, close, period=14)

    # 7. Rolling Volatility (10 and 20 session std dev of daily percentage returns)
    for window in (10, 20):
        out[f"volatility_{window}"] = (
            out["daily_return_pct"].rolling(window=window, min_periods=window).std(ddof=1)
        )

    return out


def verify_manual_calculations(df: pd.DataFrame) -> bool:
    """Independently verify selected indicator values using explicit scalar checks."""
    # Check SMA 10 at index 9 (first valid SMA 10)
    expected_sma10 = float(df["Close"].iloc[0:10].mean())
    if not np.isclose(df["sma_10"].iloc[9], expected_sma10, rtol=1e-12, atol=1e-12):
        raise AssertionError("SMA 10 manual verification failed at index 9.")

    # Check daily returns at index 1
    c0, c1 = float(df["Close"].iloc[0]), float(df["Close"].iloc[1])
    if not np.isclose(df["daily_return_pct"].iloc[1], (c1 - c0) / c0, rtol=1e-12):
        raise AssertionError("daily_return_pct manual verification failed at index 1.")
    if not np.isclose(df["daily_log_return"].iloc[1], np.log(c1 / c0), rtol=1e-12):
        raise AssertionError("daily_log_return manual verification failed at index 1.")

    # Check MACD consistency: macd_line == ema_12 - ema_26, macd_histogram == macd_line - macd_signal
    valid_macd = df["macd_signal"].notna()
    if not np.allclose(
        df.loc[valid_macd, "macd_line"],
        df.loc[valid_macd, "ema_12"] - df.loc[valid_macd, "ema_26"],
        rtol=1e-12,
        atol=1e-12,
    ):
        raise AssertionError("macd_line consistency check failed.")
    if not np.allclose(
        df.loc[valid_macd, "macd_histogram"],
        df.loc[valid_macd, "macd_line"] - df.loc[valid_macd, "macd_signal"],
        rtol=1e-12,
        atol=1e-12,
    ):
        raise AssertionError("macd_histogram consistency check failed.")

    # Check RSI bounds [0, 100]
    valid_rsi = df["rsi_14"].dropna()
    if ((valid_rsi < 0.0) | (valid_rsi > 100.0)).any():
        raise AssertionError("RSI values out of [0, 100] bounds.")

    # Check ATR positivity
    valid_atr = df["atr_14"].dropna()
    if (valid_atr <= 0.0).any():
        raise AssertionError("ATR values must be strictly positive.")

    # Check Rolling Volatility 10 at index 10 (first valid 10-return window: indices 1..10)
    expected_vol10 = float(df["daily_return_pct"].iloc[1:11].std(ddof=1))
    if not np.isclose(df["volatility_10"].iloc[10], expected_vol10, rtol=1e-12, atol=1e-12):
        raise AssertionError("volatility_10 manual verification failed at index 10.")

    return True


def validate_features(
    original_df: pd.DataFrame, featured_df: pd.DataFrame, index_key: str, output_path: Path
) -> FeatureReport:
    """Validate feature engineering output against all Stage 2 integrity checks."""
    # 1. Original OHLC columns remain unchanged
    ohlc_preserved = original_df[ORIGINAL_COLUMNS].equals(featured_df[ORIGINAL_COLUMNS])
    if not ohlc_preserved:
        raise ValueError(f"{index_key}: Original columns were modified.")

    # 2. Expected columns exist and indicator columns are numeric
    missing_cols = [c for c in FEATURE_COLUMNS if c not in featured_df.columns]
    if missing_cols:
        raise ValueError(f"{index_key}: Missing indicator columns: {missing_cols}")

    for col in FEATURE_COLUMNS:
        if not pd.api.types.is_numeric_dtype(featured_df[col]):
            raise TypeError(f"{index_key}: Column {col} is not numeric.")

    # 3. Check infinite values
    inf_counts = {
        col: int(np.isinf(featured_df[col].to_numpy(dtype=np.float64)).sum())
        for col in FEATURE_COLUMNS
    }
    if any(v > 0 for v in inf_counts.values()):
        raise ValueError(f"{index_key}: Infinite values detected: {inf_counts}")

    # 4. Warm-up NaN counts
    nan_counts = {col: int(featured_df[col].isna().sum()) for col in FEATURE_COLUMNS}

    # 5. Chronological ordering and duplicate dates
    parsed_dates = pd.to_datetime(featured_df["Date"])
    is_chronological = bool(parsed_dates.is_monotonic_increasing)
    duplicate_dates_count = int(parsed_dates.duplicated().sum())
    if not is_chronological:
        raise ValueError(f"{index_key}: Dates are not in chronological order.")
    if duplicate_dates_count > 0:
        raise ValueError(f"{index_key}: Duplicate dates detected: {duplicate_dates_count}")

    # 6. Manual calculation verification
    manual_checks_passed = verify_manual_calculations(featured_df)

    return FeatureReport(
        index_key=index_key,
        total_rows=len(featured_df),
        total_columns=len(featured_df.columns),
        date_min=str(featured_df["Date"].iloc[0]),
        date_max=str(featured_df["Date"].iloc[-1]),
        is_chronological=is_chronological,
        duplicate_dates_count=duplicate_dates_count,
        ohlc_preserved=ohlc_preserved,
        inf_counts=inf_counts,
        nan_counts=nan_counts,
        manual_checks_passed=manual_checks_passed,
        output_path=output_path,
    )


def process_index(
    index_key: str, input_path: Path, output_path: Path, overwrite: bool = False
) -> FeatureReport:
    """Load cleaned dataset, compute Stage 2 features, validate, and save."""
    if not input_path.exists():
        raise FileNotFoundError(f"Cleaned input file not found: {input_path}")

    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"Output file already exists: {output_path}. Pass --overwrite to replace it."
        )

    df = pd.read_csv(input_path)
    if list(df.columns) != ORIGINAL_COLUMNS:
        raise ValueError(f"{index_key}: Unexpected input columns {list(df.columns)}")

    parsed_dates = pd.to_datetime(df["Date"])
    if not parsed_dates.is_monotonic_increasing:
        raise ValueError(f"{index_key}: Input dataset is not sorted chronologically.")

    featured_df = add_technical_indicators(df)
    report = validate_features(df, featured_df, index_key, output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    featured_df.to_csv(output_path, index=False)
    return report


def print_report(report: FeatureReport) -> None:
    """Print structured Stage 2 report."""
    print(f"\n=== {report.index_key} Feature Engineering Report ===")
    print(f"Total rows               : {report.total_rows}")
    print(f"Total columns            : {report.total_columns}")
    print(f"Date range               : {report.date_min} to {report.date_max}")
    print(f"Chronological order      : {report.is_chronological}")
    print(f"Duplicate dates          : {report.duplicate_dates_count}")
    print(f"Original OHLC preserved  : {report.ohlc_preserved}")
    print(f"Infinite values          : {sum(report.inf_counts.values())}")
    print(f"Manual math checks       : {'PASSED' if report.manual_checks_passed else 'FAILED'}")
    print(f"Output saved to          : {report.output_path}")
    print("Warm-up NaN counts       :")
    for col, count in report.nan_counts.items():
        print(f"  - {col:<20}: {count}")


def main() -> int:
    """Entry point for Stage 2 feature engineering."""
    parser = argparse.ArgumentParser(
        description="Stage 2: Compute technical indicators for NIFTY50 and BANKNIFTY."
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Project root directory (defaults to parent of src/).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting existing feature CSV files.",
    )
    args = parser.parse_args()

    root = args.project_root.resolve()
    jobs = [
        (
            "NIFTY50",
            root / "datasets" / "processed" / "NIFTY50_cleaned.csv",
            root / "datasets" / "processed" / "NIFTY50_features.csv",
        ),
        (
            "BANKNIFTY",
            root / "datasets" / "processed" / "BANKNIFTY_cleaned.csv",
            root / "datasets" / "processed" / "BANKNIFTY_features.csv",
        ),
    ]

    try:
        for index_key, input_path, output_path in jobs:
            report = process_index(
                index_key=index_key,
                input_path=input_path,
                output_path=output_path,
                overwrite=args.overwrite,
            )
            print_report(report)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
