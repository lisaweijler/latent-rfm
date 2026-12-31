"""Prediction files of the RGB and depth runs, one per evaluation window:
``{scene}_src_{context ids}_tgt_{target id}_pred_{rgb|depth}.npy``."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterator


def iter_predictions(pred_dir: Path, kind: str) -> Iterator[tuple[Path, str, list[int], int]]:
    """Yield ``(path, scene, context ids, target id)`` for the ``*_pred_{kind}.npy`` files of
    ``pred_dir``, sorted by name."""
    pattern = re.compile(
        rf"^(?P<scene>[A-Za-z0-9_]+?)_src_(?P<context>[0-9_]+)_tgt_(?P<target>\d+)_pred_{kind}\.npy$")
    for path in sorted(Path(pred_dir).glob(f"*_pred_{kind}.npy")):
        match = pattern.match(path.name)
        if not match:
            print(f"[{kind}] skipping {path.name}: not a prediction file name")
            continue
        yield path, match["scene"], [int(x) for x in match["context"].split("_")], int(match["target"])
