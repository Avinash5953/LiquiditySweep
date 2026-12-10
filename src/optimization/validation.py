"""Purged walk-forward cross-validation and metric helpers for Stage 3 Optimization."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_recall_fscore_support,
)

from src.train_models import CLASS_ORDER


def engineer_targets_optimized(
    df: pd.DataFrame, horizon: int, k: float, feature_cols: list[str]
) -> pd.DataFrame:
    """Construct volatility-adjusted future direction targets for optimized datasets.

    Uses the exact Stage 3 formula:
      future_return_h = (Close.shift(-h) / Close - 1) * 100
      threshold_h = k * volatility_20 * sqrt(h) * 100
    """
    work = df.copy()
    future_ret = (work["Close"].shift(-horizon) / work["Close"] - 1.0) * 100.0
    threshold = k * work["volatility_20"] * np.sqrt(horizon) * 100.0

    target = pd.Series(pd.NA, index=work.index, dtype="object")
    valid_mask = future_ret.notna() & threshold.notna()
    up_mask = valid_mask & (future_ret > threshold)
    down_mask = valid_mask & (future_ret < -threshold)
    sideways_mask = valid_mask & (~up_mask) & (~down_mask)

    target.loc[up_mask] = "UP"
    target.loc[down_mask] = "DOWN"
    target.loc[sideways_mask] = "SIDEWAYS"

    work["_future_return"] = future_ret
    work["_threshold"] = threshold
    work["_target"] = target

    if work["_target"].iloc[-horizon:].notna().any():
        raise AssertionError(f"Final {horizon} rows must not have future targets.")

    eligible_mask = (
        (~work[feature_cols].isna().any(axis=1))
        & work["_future_return"].notna()
        & work["_target"].notna()
    )
    return work.loc[eligible_mask].copy().reset_index(drop=True)


@dataclass
class PurgedWalkForwardFold:
    """Represents one expanding-window purged walk-forward fold inside training data."""

    fold_id: int
    train_indices: np.ndarray
    val_indices: np.ndarray
    train_start: str
    train_end: str
    val_start: str
    val_end: str
    last_train_target_date: str


def generate_purged_walk_forward_folds(
    train_df: pd.DataFrame,
    eligible_df: pd.DataFrame,
    horizon: int,
    n_folds: int = 4,
) -> list[PurgedWalkForwardFold]:
    """Create `n_folds` expanding-window purged walk-forward folds inside `train_df`.

    Divides `train_df` into `n_folds + 1` chronological blocks. For fold k (1..n_folds),
    training uses `[0 : k * block_size - horizon]` and validation uses
    `[k * block_size : (k + 1) * block_size]`, guaranteeing a purge gap of `horizon`
    sessions so no training target references any validation-fold closing price.
    """
    n_train = len(train_df)
    if n_train < (n_folds + 1) * 50:
        raise ValueError(f"Insufficient training rows ({n_train}) for {n_folds} folds.")

    boundaries = np.linspace(0, n_train, n_folds + 2, dtype=int)
    folds: list[PurgedWalkForwardFold] = []

    for fold_idx in range(1, n_folds + 1):
        val_start_pos = int(boundaries[fold_idx])
        val_end_pos = int(boundaries[fold_idx + 1])
        train_end_pos = val_start_pos - horizon

        if train_end_pos <= 0:
            raise ValueError(f"Fold {fold_idx}: non-positive train_end_pos={train_end_pos}.")

        train_indices = np.arange(0, train_end_pos, dtype=int)
        val_indices = np.arange(val_start_pos, val_end_pos, dtype=int)

        val_start_date = str(train_df["Date"].iloc[val_start_pos])
        last_target_date = str(eligible_df["Date"].iloc[(train_end_pos - 1) + horizon])

        if pd.to_datetime(last_target_date) >= pd.to_datetime(val_start_date):
            raise AssertionError(
                f"Fold {fold_idx}: temporal leakage detected "
                f"(last_train_target_date={last_target_date} >= val_start_date={val_start_date})."
            )

        train_classes = set(train_df["_target"].iloc[train_indices].unique())
        if train_classes != set(CLASS_ORDER):
            raise ValueError(
                f"Fold {fold_idx}: missing classes in training fold: {set(CLASS_ORDER) - train_classes}"
            )

        folds.append(
            PurgedWalkForwardFold(
                fold_id=fold_idx,
                train_indices=train_indices,
                val_indices=val_indices,
                train_start=str(train_df["Date"].iloc[0]),
                train_end=str(train_df["Date"].iloc[train_end_pos - 1]),
                val_start=val_start_date,
                val_end=str(train_df["Date"].iloc[val_end_pos - 1]),
                last_train_target_date=last_target_date,
            )
        )

    return folds


def compute_classification_metrics(
    y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series
) -> dict[str, float]:
    """Compute all Stage 3 selection and per-class classification metrics."""
    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    cls_p, cls_r, cls_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=CLASS_ORDER, average=None, zero_division=0
    )

    metrics: dict[str, float] = {
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
    }
    for i, cls in enumerate(CLASS_ORDER):
        key = cls.lower()
        metrics[f"{key}_precision"] = float(cls_p[i])
        metrics[f"{key}_recall"] = float(cls_r[i])
        metrics[f"{key}_f1"] = float(cls_f1[i])
    return metrics
