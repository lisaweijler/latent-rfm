"""Score presaved predictions and merge the results into one JSON per (sweep, metric).

Everything is scored on the common evaluation grid (App. C.2):

* ScanNet++ (RGB and depth): per-pixel metrics on the visible region, FID on the generated
  region composited onto the ground truth (App. C.4);
* RealEstate10K: whole-image metrics, as there is no ground-truth depth to split by. Depth
  is scored against the backbone's pseudo-depth (App. C.3).

An entry is reused while the predictions it was computed from are unchanged: same
prediction directory, same completion time in its manifest, same checkpoints. After
changing a metric, run ``metrics --force``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import torch

from . import manifest as manifest_mod
from .config import LoadedSweep
from .fid import make_fid
from .runspec import Metric, RunSpec, metrics_json_path, uses_regions


def _predictions_key(pred_dir: Path) -> Optional[dict]:
    """What identifies the predictions in ``pred_dir``; None without a manifest (never cached)."""
    m = manifest_mod.read_manifest(pred_dir)
    if m is None:
        return None
    return {"pred_dir": str(Path(pred_dir).resolve()), "finished_at": m.get("finished_at"),
            **m.get("fingerprints", {})}


def metrics_one_run(run_spec: RunSpec, loaded: LoadedSweep, device, fid, lpips_model=None) -> Optional[dict]:
    """Metrics of one run, or None if it has no predictions."""
    base = loaded.defaults.base_pred_dir
    pred_dir, gt_dir = run_spec.pred_dir(base), loaded.base_gt_dir()
    mask_dir = Path(base) / run_spec.dataset / "visibility_masks"
    regions = uses_regions(run_spec.dataset)

    if run_spec.metric == "depth":
        if regions:
            from latent_rfm.eval.depth_metrics_regions import evaluate_depth_regions

            return evaluate_depth_regions(pred_dir, gt_dir, mask_dir, device, fid)
        from latent_rfm.eval.depth_metrics_pseudo import evaluate_depth_pseudo

        return evaluate_depth_pseudo(pred_dir, gt_dir, device, fid)

    if run_spec.metric == "rgb":
        if regions:
            from latent_rfm.eval.rgb_metrics_regions import evaluate_rgb_regions

            return evaluate_rgb_regions(pred_dir, gt_dir, mask_dir, device, lpips_model, fid)
        from latent_rfm.eval.rgb_metrics import evaluate_rgb

        return evaluate_rgb(pred_dir, gt_dir, device, lpips_model, fid)

    raise ValueError(f"metric {run_spec.metric!r} has no metrics stage "
                     f"(3D: scripts/eval_scan_generation.py)")


def metrics_for_sweep(runs: list[RunSpec], loaded: LoadedSweep, metric: Metric, force: bool = False) -> Path:
    """Score all runs of one metric and write the consolidated JSON. Returns its path."""
    path = metrics_json_path(loaded.defaults.results_dir, loaded.sweep.name, metric)
    summary = json.loads(path.read_text()) if path.exists() else {"entries": {}}
    runs = [r for r in runs if r.metric == metric]
    if not runs:
        return path

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lpips_model = None
    if metric == "rgb":
        import lpips

        lpips_model = lpips.LPIPS(net="alex").to(device).eval()
    fid = make_fid(device)

    for run_spec in runs:
        run_id = run_spec.to_run_id()
        key = _predictions_key(run_spec.pred_dir(loaded.defaults.base_pred_dir))
        cached = summary["entries"].get(run_id)
        if not force and cached and key is not None and cached.get("predictions") == key:
            print(f"[metrics] skip {run_id} (cached)")
            continue
        # whatever happens below, numbers of other predictions must not stay in the summary
        summary["entries"].pop(run_id, None)
        try:
            result = metrics_one_run(run_spec, loaded, device, fid, lpips_model=lpips_model)
        except Exception as e:  # keep scoring the other runs
            print(f"[metrics] FAILED {run_id}: {type(e).__name__}: {e}")
            continue
        if result is None:
            print(f"[metrics] {run_id}: no predictions found, skipping")
            continue
        result = {k: float(v) for k, v in result.items()}
        summary["entries"][run_id] = {"metrics": result, "predictions": key, "spec": run_spec.to_dict()}
        print(f"[metrics] {run_id}: {result}")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2))
    print(f"[metrics] wrote consolidated summary -> {path}")
    return path
