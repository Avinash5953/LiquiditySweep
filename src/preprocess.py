"""Stage 1: Data Preprocessing for NIFTY 50 and BANK NIFTY historical OHLC datasets."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys
import pandas as pd

EXPECTED_COLUMNS = ["Index Name", "Date", "Open", "High", "Low", "Close"]
OHLC_COLUMNS = ["Open", "High", "Low", "Close"]


@dataclass
class IndexReport:
    """Summary of preprocessing checks and results for one index."""

    index_key: str
    files_processed: int
    total_rows_loaded: int
    final_rows_saved: int
    schema_issues: list[str]
    missing_values: dict[str, int]
    invalid_dates_count: int
    duplicate_records_count: int
    duplicate_dates_count: int
    non_numeric_ohlc_count: int
    non_positive_ohlc_count: int
    invalid_ohlc_relations_count: int
    date_min: str
    date_max: str
    output_path: Path
    unresolved_issues: list[str]


def validate_schema(df: pd.DataFrame, file_path: Path) -> list[str]:
    """Check whether a DataFrame matches the expected column schema."""
    issues: list[str] = []
    cols = list(df.columns)
    if cols != EXPECTED_COLUMNS:
        unexpected = [c for c in cols if c not in EXPECTED_COLUMNS]
        missing = [c for c in EXPECTED_COLUMNS if c not in cols]
        issues.append(
            f"{file_path.name}: schema mismatch (unexpected={unexpected}, missing={missing}, order={cols})"
        )
    return issues


def load_yearly_files(raw_dir: Path) -> tuple[pd.DataFrame, int, list[str]]:
    """Load and combine all yearly CSV files from raw_dir without modifying raw files."""
    if not raw_dir.exists() or not raw_dir.is_dir():
        raise FileNotFoundError(f"Raw dataset directory not found: {raw_dir}")

    csv_files = sorted(raw_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in: {raw_dir}")

    frames: list[pd.DataFrame] = []
    schema_issues: list[str] = []

    for csv_path in csv_files:
        try:
            df = pd.read_csv(csv_path)
        except Exception as exc:
            raise RuntimeError(f"Failed to read {csv_path}: {exc}") from exc

        schema_issues.extend(validate_schema(df, csv_path))
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)
    return combined, len(csv_files), schema_issues


def parse_dates(series: pd.Series) -> tuple[pd.Series, int]:
    """Parse date strings to datetime64[ns] and count unparseable values."""
    cleaned = series.astype(str).str.strip()
    parsed = pd.to_datetime(cleaned, format="%d %b %Y", errors="coerce")

    # Fallback for any rows not matching "%d %b %Y"
    fallback_mask = parsed.isna() & series.notna()
    if fallback_mask.any():
        parsed.loc[fallback_mask] = pd.to_datetime(
            cleaned.loc[fallback_mask], dayfirst=True, errors="coerce"
        )

    invalid_count = int((parsed.isna() & series.notna()).sum())
    return parsed, invalid_count


def convert_ohlc_numeric(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Convert OHLC columns to numeric and count values that fail conversion."""
    non_numeric_count = 0
    for col in OHLC_COLUMNS:
        raw_non_null = df[col].notna()
        df[col] = pd.to_numeric(df[col], errors="coerce")
        failed = raw_non_null & df[col].isna()
        non_numeric_count += int(failed.sum())
    return df, non_numeric_count


def count_invalid_ohlc_relations(df: pd.DataFrame) -> tuple[int, int]:
    """Check positive values and OHLC ordering invariants."""
    non_positive_mask = (df[OHLC_COLUMNS] <= 0).any(axis=1)
    invalid_rel_mask = (
        (df["High"] < df["Open"])
        | (df["High"] < df["Close"])
        | (df["Low"] > df["Open"])
        | (df["Low"] > df["Close"])
        | (df["High"] < df["Low"])
    )
    return int(non_positive_mask.sum()), int(invalid_rel_mask.sum())


def preprocess_index(
    index_key: str, raw_dir: Path, output_path: Path, overwrite: bool = False
) -> IndexReport:
    """Run Stage 1 preprocessing for a single index and save the cleaned CSV."""
    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"Output file already exists: {output_path}. Pass --overwrite to replace it."
        )

    df, files_processed, schema_issues = load_yearly_files(raw_dir)
    total_rows_loaded = len(df)

    # Trim string whitespace on text columns
    df["Index Name"] = df["Index Name"].astype(str).str.strip()

    # Parse dates
    df["Date"], invalid_dates_count = parse_dates(df["Date"])

    # Convert OHLC to numeric
    df, non_numeric_ohlc_count = convert_ohlc_numeric(df)

    # Check missing values after parsing/conversion
    missing_values = {col: int(df[col].isna().sum()) for col in EXPECTED_COLUMNS}

    # Check exact duplicate records and duplicate dates
    duplicate_records_count = int(df.duplicated().sum())
    duplicate_dates_count = int(df["Date"].duplicated().sum())

    # Validate OHLC values and relationships
    non_positive_ohlc_count, invalid_ohlc_relations_count = count_invalid_ohlc_relations(df)

    unresolved_issues: list[str] = []
    if schema_issues:
        unresolved_issues.extend(schema_issues)
    if any(v > 0 for v in missing_values.values()):
        unresolved_issues.append(f"Missing values detected: {missing_values}")
    if invalid_dates_count > 0:
        unresolved_issues.append(f"Unparseable dates: {invalid_dates_count}")
    if duplicate_records_count > 0:
        unresolved_issues.append(f"Exact duplicate records: {duplicate_records_count}")
    if duplicate_dates_count > 0:
        unresolved_issues.append(f"Duplicate dates: {duplicate_dates_count}")
    if non_numeric_ohlc_count > 0:
        unresolved_issues.append(f"Non-numeric OHLC values: {non_numeric_ohlc_count}")
    if non_positive_ohlc_count > 0:
        unresolved_issues.append(f"Non-positive OHLC values: {non_positive_ohlc_count}")
    if invalid_ohlc_relations_count > 0:
        unresolved_issues.append(
            f"OHLC relationship violations: {invalid_ohlc_relations_count}"
        )

    # Sort chronologically (oldest to newest), preserving order on ties
    df = df.sort_values("Date", ascending=True, kind="mergesort").reset_index(drop=True)

    # Format Date as ISO YYYY-MM-DD for clean downstream parsing
    valid_dates = df["Date"].dropna()
    date_min = valid_dates.min().strftime("%Y-%m-%d") if not valid_dates.empty else "N/A"
    date_max = valid_dates.max().strftime("%Y-%m-%d") if not valid_dates.empty else "N/A"
    df["Date"] = df["Date"].dt.strftime("%Y-%m-%d")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    return IndexReport(
        index_key=index_key,
        files_processed=files_processed,
        total_rows_loaded=total_rows_loaded,
        final_rows_saved=len(df),
        schema_issues=schema_issues,
        missing_values=missing_values,
        invalid_dates_count=invalid_dates_count,
        duplicate_records_count=duplicate_records_count,
        duplicate_dates_count=duplicate_dates_count,
        non_numeric_ohlc_count=non_numeric_ohlc_count,
        non_positive_ohlc_count=non_positive_ohlc_count,
        invalid_ohlc_relations_count=invalid_ohlc_relations_count,
        date_min=date_min,
        date_max=date_max,
        output_path=output_path,
        unresolved_issues=unresolved_issues,
    )


def print_report(report: IndexReport) -> None:
    """Print a structured summary of Stage 1 preprocessing for an index."""
    print(f"\n=== {report.index_key} Preprocessing Report ===")
    print(f"Input files processed        : {report.files_processed}")
    print(f"Total rows loaded            : {report.total_rows_loaded}")
    print(f"Final rows saved             : {report.final_rows_saved}")
    print(f"Missing values               : {report.missing_values}")
    print(f"Invalid/unparseable dates    : {report.invalid_dates_count}")
    print(f"Exact duplicate records      : {report.duplicate_records_count}")
    print(f"Duplicate dates              : {report.duplicate_dates_count}")
    print(f"Non-numeric OHLC values      : {report.non_numeric_ohlc_count}")
    print(f"Non-positive OHLC values     : {report.non_positive_ohlc_count}")
    print(f"Invalid OHLC relationships   : {report.invalid_ohlc_relations_count}")
    print(f"Date range                   : {report.date_min} to {report.date_max}")
    print(f"Output saved to              : {report.output_path}")
    if report.unresolved_issues:
        print("Unresolved issues            :")
        for issue in report.unresolved_issues:
            print(f"  - {issue}")
    else:
        print("Unresolved issues            : None")


def main() -> int:
    """Entry point for Stage 1 data preprocessing."""
    parser = argparse.ArgumentParser(
        description="Stage 1: Preprocess raw NIFTY50 and BANKNIFTY yearly CSV files."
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
        help="Allow overwriting existing cleaned CSV files.",
    )
    args = parser.parse_args()

    root = args.project_root.resolve()
    jobs = [
        (
            "NIFTY50",
            root / "datasets" / "raw" / "NIFTY50",
            root / "datasets" / "processed" / "NIFTY50_cleaned.csv",
        ),
        (
            "BANKNIFTY",
            root / "datasets" / "raw" / "BANKNIFTY",
            root / "datasets" / "processed" / "BANKNIFTY_cleaned.csv",
        ),
    ]

    try:
        for index_key, raw_dir, output_path in jobs:
            report = preprocess_index(
                index_key=index_key,
                raw_dir=raw_dir,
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
