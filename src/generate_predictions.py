"""Stage 4: Prediction Generation using the six approved purged Random Forest models.

Generates next 1-, 5-, and 21-trading-session direction predictions (UP / DOWN / SIDEWAYS)
for NIFTY 50 and BANK NIFTY from the latest valid feature row of each index.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import shutil
import sys
import joblib
import numpy as np
import pandas as pd

VALID_CLASSES = {"UP", "DOWN", "SIDEWAYS"}

MODEL_SPECS: list[tuple[str, str, int, str]] = [
    ("NIFTY50", "NIFTY 50", 1, "nifty50_rf_1d"),
    ("NIFTY50", "NIFTY 50", 5, "nifty50_rf_5d"),
    ("NIFTY50", "NIFTY 50", 21, "nifty50_rf_21d"),
    ("BANKNIFTY", "BANK NIFTY", 1, "banknifty_rf_1d"),
    ("BANKNIFTY", "BANK NIFTY", 5, "banknifty_rf_5d"),
    ("BANKNIFTY", "BANK NIFTY", 21, "banknifty_rf_21d"),
]

FEATURE_DATASETS: dict[str, str] = {
    "NIFTY50": "NIFTY50_features.csv",
    "BANKNIFTY": "BANKNIFTY_features.csv",
}


def classify_confidence(prob: float) -> str:
    """Map highest Random Forest class probability to a descriptive confidence tier."""
    if prob < 0.40:
        return "Low confidence"
    if prob < 0.60:
        return "Moderate confidence"
    if prob < 0.75:
        return "Relatively high confidence"
    return "High confidence"


def load_latest_valid_row(
    feature_path: Path, feature_names: list[str], index_key: str
) -> tuple[pd.Series, pd.DataFrame]:
    """Load feature CSV and return the latest chronological row with valid finite features."""
    if not feature_path.exists():
        raise FileNotFoundError(f"{index_key}: Feature dataset not found at {feature_path}")

    df = pd.read_csv(feature_path)
    if df.empty:
        raise ValueError(f"{index_key}: Feature dataset is empty: {feature_path}")

    if not pd.to_datetime(df["Date"]).is_monotonic_increasing:
        raise ValueError(f"{index_key}: Feature dataset is not sorted chronologically.")

    missing_cols = [c for c in feature_names if c not in df.columns]
    if missing_cols:
        raise ValueError(f"{index_key}: Missing required feature columns: {missing_cols}")

    feature_block = df[feature_names].apply(pd.to_numeric, errors="coerce")
    valid_mask = feature_block.notna().all(axis=1) & np.isfinite(
        feature_block.to_numpy(dtype=np.float64)
    ).all(axis=1)

    if not valid_mask.any():
        raise ValueError(f"{index_key}: No valid rows with complete finite features found.")

    latest_valid_idx = int(valid_mask[valid_mask].index[-1])
    if latest_valid_idx != len(df) - 1:
        raise ValueError(
            f"{index_key}: Latest dataset row ({df['Date'].iloc[-1]}) contains invalid or "
            f"missing feature values. Stopping rather than using stale or fabricated data."
        )

    latest_row = df.iloc[latest_valid_idx]
    X_input = df.iloc[[latest_valid_idx]][feature_names].astype(np.float64)
    return latest_row, X_input


def load_purged_model_and_metadata(
    models_dir: Path, model_name: str
) -> tuple[object, dict]:
    """Load an approved purged Random Forest model and its JSON metadata."""
    model_path = models_dir / f"{model_name}.joblib"
    metadata_path = models_dir / f"{model_name}_metadata.json"

    if not model_path.exists():
        raise FileNotFoundError(f"Approved purged model not found: {model_path}")
    if not metadata_path.exists():
        raise FileNotFoundError(f"Model metadata not found: {metadata_path}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("split_type") != "purged_chronological":
        raise ValueError(
            f"{model_name}: Expected split_type='purged_chronological', got {metadata.get('split_type')!r}"
        )

    model = joblib.load(model_path)
    feature_names = metadata.get("feature_names", [])
    if len(feature_names) != 15:
        raise ValueError(f"{model_name}: Expected 15 features in metadata, found {len(feature_names)}")

    if getattr(model, "n_features_in_", None) != 15:
        raise ValueError(f"{model_name}: Model expects {getattr(model, 'n_features_in_', None)} features, expected 15")

    if list(getattr(model, "feature_names_in_", [])) != feature_names:
        raise ValueError(f"{model_name}: Model feature_names_in_ does not match metadata feature_names")

    return model, metadata


def generate_single_prediction(
    index_key: str,
    index_display: str,
    horizon: int,
    model_name: str,
    models_dir: Path,
    processed_dir: Path,
    prediction_timestamp: str,
) -> dict[str, object]:
    """Generate and validate a single prediction from an approved purged model."""
    model, metadata = load_purged_model_and_metadata(models_dir, model_name)
    feature_names: list[str] = metadata["feature_names"]

    feature_path = processed_dir / FEATURE_DATASETS[index_key]
    latest_row, X_input = load_latest_valid_row(feature_path, feature_names, index_key)

    # Validate finite inputs and exact feature order
    if list(X_input.columns) != feature_names or X_input.shape != (1, 15):
        raise AssertionError(f"{model_name}: Input feature shape/order mismatch.")
    if not np.isfinite(X_input.to_numpy(dtype=np.float64)).all():
        raise AssertionError(f"{model_name}: Non-finite values in input features.")

    # Predict class and map probabilities using exact model.classes_ encoding
    raw_pred = str(model.predict(X_input)[0])
    raw_proba = model.predict_proba(X_input)[0]
    class_probs = {str(cls): float(prob) for cls, prob in zip(model.classes_, raw_proba)}

    for cls in VALID_CLASSES:
        if cls not in class_probs:
            raise ValueError(f"{model_name}: Missing class {cls} in model.classes_.")

    prob_up = class_probs["UP"]
    prob_down = class_probs["DOWN"]
    prob_sideways = class_probs["SIDEWAYS"]
    highest_prob = float(max(prob_up, prob_down, prob_sideways))

    # Validation checks
    if raw_pred not in VALID_CLASSES:
        raise AssertionError(f"{model_name}: Invalid predicted class {raw_pred!r}.")
    if any(p < 0.0 or p > 1.0 for p in (prob_up, prob_down, prob_sideways)):
        raise AssertionError(f"{model_name}: Class probability outside [0, 1].")
    if not np.isclose(prob_up + prob_down + prob_sideways, 1.0, atol=1e-6):
        raise AssertionError(f"{model_name}: Class probabilities do not sum to 1.0.")
    if not np.isclose(highest_prob, class_probs[raw_pred], atol=1e-12):
        raise AssertionError(
            f"{model_name}: Highest probability ({highest_prob}) does not match "
            f"predicted class probability ({class_probs[raw_pred]})."
        )

    return {
        "index_key": index_key,
        "index": index_display,
        "horizon_sessions": horizon,
        "model_name": model_name,
        "model_file": f"models/purged/{model_name}.joblib",
        "prediction_date": prediction_timestamp,
        "latest_market_data_date": str(latest_row["Date"]),
        "latest_close": float(latest_row["Close"]),
        "predicted_class": raw_pred,
        "prob_UP": round(prob_up, 6),
        "prob_DOWN": round(prob_down, 6),
        "prob_SIDEWAYS": round(prob_sideways, 6),
        "highest_probability": round(highest_prob, 6),
        "confidence_category": classify_confidence(highest_prob),
    }


def archive_existing_predictions(predictions_dir: Path, run_stamp: str) -> list[Path]:
    """Preserve any existing prediction files in a timestamped archive subfolder."""
    targets = [
        predictions_dir / "latest_predictions.csv",
        predictions_dir / "latest_predictions.json",
        predictions_dir / "prediction_summary.txt",
    ]
    archived: list[Path] = []
    existing = [p for p in targets if p.exists()]
    if not existing:
        return archived

    archive_dir = predictions_dir / "archive"
    archive_dir.mkdir(parents=True, exist_ok=True)
    for src_path in existing:
        dest_path = archive_dir / f"{run_stamp}_{src_path.name}"
        shutil.copy2(src_path, dest_path)
        archived.append(dest_path)
    return archived


def format_text_summary(records: list[dict[str, object]], run_timestamp: str) -> str:
    """Create a human-readable summary report of all six predictions."""
    lines: list[str] = [
        "====================================================================",
        "LIQUIDITY SWEEP — STAGE 4 PREDICTION SUMMARY",
        f"Generated At : {run_timestamp}",
        "Models Used  : Approved Purged Random Forest Classifiers (models/purged/)",
        "Note         : Probabilities are Random Forest class-vote proportions,",
        "               not guaranteed real-world outcomes.",
        "====================================================================",
    ]

    for index_display in ("NIFTY 50", "BANK NIFTY"):
        idx_records = [r for r in records if r["index"] == index_display]
        latest_date = idx_records[0]["latest_market_data_date"]
        latest_close = idx_records[0]["latest_close"]
        lines.append(f"\n{index_display} (Latest Market Data Date: {latest_date} | Close: {latest_close})")
        lines.append("-" * 68)
        for r in idx_records:
            lines.append(
                f"  Horizon {r['horizon_sessions']:>2}D | Direction: {r['predicted_class']:<8} | "
                f"Confidence: {r['highest_probability'] * 100:5.2f}% ({r['confidence_category']})"
            )
            lines.append(
                f"             | Probs -> UP: {r['prob_UP'] * 100:5.2f}%, "
                f"DOWN: {r['prob_DOWN'] * 100:5.2f}%, "
                f"SIDEWAYS: {r['prob_SIDEWAYS'] * 100:5.2f}%"
            )
            lines.append(f"             | Model -> {r['model_file']}")

    lines.append("\n====================================================================")
    return "\n".join(lines) + "\n"


def main() -> int:
    """Entry point for Stage 4 prediction generation."""
    parser = argparse.ArgumentParser(
        description="Stage 4: Generate latest market direction predictions from purged RF models."
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Project root directory.",
    )
    args = parser.parse_args()

    root = args.project_root.resolve()
    models_dir = root / "models" / "purged"
    processed_dir = root / "datasets" / "processed"
    predictions_dir = root / "outputs" / "predictions"

    now = datetime.now()
    prediction_timestamp = now.strftime("%Y-%m-%d %H:%M:%S")
    run_stamp = now.strftime("%Y%m%d_%H%M%S")

    try:
        predictions_dir.mkdir(parents=True, exist_ok=True)
        archived = archive_existing_predictions(predictions_dir, run_stamp)

        records: list[dict[str, object]] = []
        for index_key, index_display, horizon, model_name in MODEL_SPECS:
            rec = generate_single_prediction(
                index_key=index_key,
                index_display=index_display,
                horizon=horizon,
                model_name=model_name,
                models_dir=models_dir,
                processed_dir=processed_dir,
                prediction_timestamp=prediction_timestamp,
            )
            records.append(rec)

        if len(records) != 6:
            raise AssertionError(f"Expected 6 predictions, got {len(records)}.")

        csv_path = predictions_dir / "latest_predictions.csv"
        json_path = predictions_dir / "latest_predictions.json"
        txt_path = predictions_dir / "prediction_summary.txt"

        pd.DataFrame(records).to_csv(csv_path, index=False)
        json_payload = {
            "generated_at": prediction_timestamp,
            "model_source": "models/purged",
            "total_predictions": len(records),
            "predictions": records,
        }
        json_path.write_text(json.dumps(json_payload, indent=2), encoding="utf-8")

        summary_text = format_text_summary(records, prediction_timestamp)
        txt_path.write_text(summary_text, encoding="utf-8")

        if archived:
            print(f"Archived previous prediction files: {[str(p) for p in archived]}")
        print(summary_text)
        print(f"Saved CSV : {csv_path}")
        print(f"Saved JSON: {json_path}")
        print(f"Saved TXT : {txt_path}")
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
