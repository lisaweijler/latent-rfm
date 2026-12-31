"""Sanity check for freshly generated RGB predictions.

Guards against decoded frames in which one 14x14 tile is repeated over a large fraction of
the patches: such frames are neither NaN nor out of range, so nothing else catches them.
``presave`` scans every new RGB run before writing its manifest; a run that fails is renamed
aside (``__CORRUPT_<n>``) and presave raises, so it never reaches metrics or tables.

A run fails when BOTH hold:
  * more than 20% of the sampled frames have a blockiness ratio (mean gradient across
    14-px patch borders over the mean gradient everywhere) above 3.0, and
  * on average more than 10% of a frame's patch tiles are bit-identical copies.
"""
from pathlib import Path

import numpy as np

#: A frame is suspicious above this blockiness ratio.
BLOCKY_THRESHOLD = 3.0
#: First condition: more than this fraction of the sampled frames is suspicious.
BLOCKY_FRAME_FRACTION = 0.20
#: Second condition: more than this mean fraction of tiles duplicates another tile.
DUP_TILE_FRACTION = 0.10
#: Frames sampled per run, evenly spread over its files.
SAMPLE_N = 50


def blockiness(a: np.ndarray, patch: int = 14) -> float:
    """Mean |horizontal gradient| across patch borders over its mean everywhere, for an
    ``(H, W, 3)`` float image. Frames without patch artifacts sit near 1.0."""
    cols = a[:, patch::patch]
    prev = a[:, patch - 1::patch][:, :cols.shape[1]]
    across = np.abs(cols - prev).mean()
    overall = np.abs(np.diff(a, axis=1)).mean()
    return float(across / max(overall, 1e-6))


def duplicate_tile_fraction(a: np.ndarray, patch: int = 14) -> float:
    """Fraction of patch tiles that are bit-identical to another tile."""
    H, W = a.shape[:2]
    tiles = [a[y:y + patch, x:x + patch].tobytes()
             for y in range(0, H - patch + 1, patch) for x in range(0, W - patch + 1, patch)]
    return 1.0 - len(set(tiles)) / len(tiles)


def scan_rgb_predictions(pred_dir) -> dict:
    """Blockiness and duplicate-tile statistics of the ``*_pred_rgb.npy`` files in ``pred_dir``:
    ``{"n_files", "n_sampled", "mean", "max", "frac_over", "dup_tiles", "corrupt"}``.
    ``corrupt`` is None if there are no files."""
    files = sorted(Path(pred_dir).glob("*_pred_rgb.npy"))
    if not files:
        return {"n_files": 0, "n_sampled": 0, "mean": None, "max": None,
                "frac_over": None, "dup_tiles": None, "corrupt": None}
    idx = np.linspace(0, len(files) - 1, min(SAMPLE_N, len(files))).astype(int)
    frames = [np.clip(np.load(files[i]).astype(np.float32), 0.0, 1.0) for i in idx]
    s = np.asarray([blockiness(a) for a in frames], dtype=np.float64)
    frac = float((s > BLOCKY_THRESHOLD).mean())
    dup = float(np.mean([duplicate_tile_fraction(a) for a in frames]))
    return {
        "n_files": len(files),
        "n_sampled": int(s.size),
        "mean": float(s.mean()),
        "max": float(s.max()),
        "frac_over": frac,
        "dup_tiles": dup,
        "corrupt": bool(frac > BLOCKY_FRAME_FRACTION and dup > DUP_TILE_FRACTION),
    }


def quarantine(pred_dir) -> Path:
    """Rename a corrupt run directory to ``<name>__CORRUPT_<n>`` (kept for inspection)."""
    pred_dir = Path(pred_dir)
    n = 0
    while pred_dir.with_name(f"{pred_dir.name}__CORRUPT_{n}").exists():
        n += 1
    return pred_dir.rename(pred_dir.with_name(f"{pred_dir.name}__CORRUPT_{n}"))
