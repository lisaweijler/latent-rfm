"""3D scan generation evaluation (paper Tab. 1b) of one presaved ``metric: 3d`` run.

    python scripts/eval_scan_generation.py \\
        --pred-dir <base_pred_dir>/scannetpp/pred_3d/v2/riemannian/low/context_views_2/generation_steps_20 \\
        --dataset scannetpp --gt-root /path/to/scannetpp_subsampled \\
        --config configs/train/riemannian.yaml --out results/scan_scannetpp.json

Two steps, both cached: context point maps (GPU, VGGT only, no sampling; written to
``--ctx-dir``, default ``<pred-dir>_context_pointmaps``), then scoring (CPU, open3d).
See ``latent_rfm.eval.scan_generation`` for the protocol.
"""

import argparse
import sys
from pathlib import Path

from latent_rfm.eval.scan_generation import compute_context_pointmaps, score_run, write_results


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred-dir", required=True, help="predictions of a 3D run, written by presave (metric: 3d)")
    ap.add_argument("--dataset", required=True, choices=["scannetpp", "eth3d"])
    ap.add_argument("--gt-root", required=True, help="the dataset's base_gt_dir")
    ap.add_argument("--config", required=True, help="training config of the evaluated model")
    ap.add_argument("--eval-json", default="data/splits/eth3d_eval_3d.json", help="ETH3D only: window list")
    ap.add_argument("--ctx-dir", default=None, help="default: <pred-dir>_context_pointmaps")
    ap.add_argument("--out", required=True, help="output JSON (mean + per-window rows)")
    ap.add_argument("--batch-size", type=int, default=4)
    a = ap.parse_args()

    pred_dir = Path(a.pred_dir)
    ctx_dir = Path(a.ctx_dir) if a.ctx_dir else pred_dir.parent / (pred_dir.name + "_context_pointmaps")
    written, present, no_pred = compute_context_pointmaps(
        a.config, pred_dir, ctx_dir, a.dataset, a.gt_root, eval_json=a.eval_json, batch_size=a.batch_size)
    print(f"[context] wrote {len(written)}, already present {len(present)} -> {ctx_dir}", flush=True)
    if no_pred:
        print(f"[context] {len(no_pred)} window(s) have no prediction in {pred_dir}: {no_pred}", flush=True)

    rows, mean = score_run(pred_dir, ctx_dir, a.gt_root, a.dataset)
    if not rows:
        sys.exit(f"[scan] {a.dataset}: no window could be scored in {pred_dir}")
    write_results(rows, mean, a.out)
    print(f"[scan] {a.dataset}: {mean['num_windows']} windows | Acc {mean['Acc']:.2f} cm | "
          f"Comp {mean['Comp']:.2f} cm | Chamfer {mean['Chamfer']:.2f} cm | Rel {mean['Rel%']:.2f}% -> {a.out}")


if __name__ == "__main__":
    main()
