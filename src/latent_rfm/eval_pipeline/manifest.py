"""Per-run manifest: written when a run's predictions are complete, checked to skip the run.

Each prediction directory carries a ``manifest.json`` with the run's settings, the
fingerprints of the flow and RGB-head checkpoints, the number of prediction files and the
completion time. Fingerprints are cheap (path, size and modification time), not content
hashes. The model config and the ground-truth data are not fingerprinted: after changing
either, re-generate with ``presave --force``.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
from pathlib import Path
from typing import Optional

from .runspec import RunSpec

MANIFEST_FILENAME = "manifest.json"


def file_fingerprint(path: Path) -> Optional[str]:
    """Hash of path, size and modification time; None if the file does not exist."""
    p = Path(path)
    if not p.exists():
        return None
    st = p.stat()
    h = hashlib.sha256()
    h.update(str(p.resolve()).encode())
    h.update(str(st.st_size).encode())
    h.update(str(st.st_mtime_ns).encode())
    return h.hexdigest()[:16]


def _fingerprints(run_spec: RunSpec) -> dict:
    head = run_spec.rgb_head_checkpoint_path
    return {"model_checkpoint": file_fingerprint(run_spec.model_checkpoint_path),
            "rgb_head_checkpoint": file_fingerprint(head) if head else None}


def write_manifest(pred_dir: Path, run_spec: RunSpec, npy_count: int) -> Path:
    """Write the manifest next to the prediction files; a run without predictions is "empty"."""
    body = {
        "run_id": run_spec.to_run_id(),
        "spec": run_spec.to_dict(),
        "fingerprints": _fingerprints(run_spec),
        "npy_count": npy_count,
        "finished_at": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "status": "complete" if npy_count > 0 else "empty",
    }
    out_path = Path(pred_dir) / MANIFEST_FILENAME
    out_path.write_text(json.dumps(body, indent=2))
    return out_path


def read_manifest(pred_dir: Path) -> Optional[dict]:
    """The manifest of ``pred_dir``, or None if there is none or it is unreadable."""
    p = Path(pred_dir) / MANIFEST_FILENAME
    try:
        return json.loads(p.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def count_pred_npy(pred_dir: Path, run_spec: RunSpec) -> int:
    """Number of prediction files (``*_pred_{metric}.npy``) of this run."""
    return sum(1 for _ in Path(pred_dir).glob(f"*_pred_{run_spec.metric}.npy"))


def is_complete(pred_dir: Path, run_spec: RunSpec) -> tuple[bool, str]:
    """``(complete, reason)``. A run is complete if its manifest says so, the checkpoint
    fingerprints recorded there match the current files and the number of prediction files
    on disk equals the recorded one."""
    manifest = read_manifest(pred_dir)
    if manifest is None:
        return False, "no manifest"
    if manifest.get("status") != "complete":
        return False, f"status={manifest.get('status')!r}"
    recorded = manifest.get("fingerprints", {})
    for name, current in _fingerprints(run_spec).items():
        if recorded.get(name) != current:
            return False, f"{name} changed"
    expected, actual = manifest.get("npy_count"), count_pred_npy(pred_dir, run_spec)
    if actual != expected:
        return False, f"{actual} prediction files, manifest says {expected}"
    return True, "ok"
