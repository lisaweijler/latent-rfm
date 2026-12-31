"""Helpers shared by the two depth scorers (App. C.3): error metrics, the validity range of
ground-truth depth and the least-squares scale-and-shift fit."""

from __future__ import annotations

import numpy as np

DEPTH_METRICS = ("RMSE", "AbsRel", "Delta_1.25", "Delta_1.25^2", "Delta_1.25^3")

# Ground-truth depth is valid inside (MIN_DEPTH, MAX_DEPTH) metres.
MIN_DEPTH = 0.1
MAX_DEPTH = 1000.0


def depth_errors(pred: np.ndarray, ref: np.ndarray) -> dict:
    """The ``DEPTH_METRICS`` of ``pred`` against ``ref`` (1-D arrays of valid pixels)."""
    p, g = pred.astype(np.float64), ref.astype(np.float64)
    ratio = np.maximum(p / g, g / p)
    return {
        "RMSE": float(np.sqrt(np.mean((p - g) ** 2))),
        "AbsRel": float(np.mean(np.abs(p - g) / g)),
        "Delta_1.25": float(np.mean(ratio < 1.25)),
        "Delta_1.25^2": float(np.mean(ratio < 1.25 ** 2)),
        "Delta_1.25^3": float(np.mean(ratio < 1.25 ** 3)),
    }


def fit_scale_shift(pred: np.ndarray, gt: np.ndarray, valid: np.ndarray) -> tuple[float, float]:
    """Least-squares ``(scale, shift)`` with ``scale * pred + shift ~ gt`` on the valid pixels."""
    x = pred[valid].reshape(-1).astype(np.float64)
    y = gt[valid].reshape(-1).astype(np.float64)
    A = np.stack([x, np.ones_like(x)], axis=1)
    a, b = np.linalg.lstsq(A, y, rcond=None)[0]
    return float(a), float(b)
