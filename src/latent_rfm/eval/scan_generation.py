"""3D scan generation evaluation (paper Tab. 1b, Appendix C.3).

Each window has two context views (c0, c1) and two target views (t1, t2). The point cloud
fused from the point maps of all four views is compared against the ground truth
back-projected from the ground-truth depth.

Inputs, per window:
  * ``<window>_pred_3d.npy``, written by presave (``metric: 3d``): the point maps of
    [t1, t2] at 294x518. The two targets are generated in separate passes from the context
    tokens and decoded with VGGT's point head.
  * ``<window>_context_pointmaps.npy`` (``compute_context_pointmaps``): the point maps of
    [c0, c1], decoded with VGGT's point head.

Scoring (``score_run``):
  * all point maps are mapped onto the common evaluation grid (Appendix C.2);
  * one similarity transform is fitted with Umeyama on the two context point maps (pixels
    valid in both prediction and ground truth), refined once after a statistical outlier
    filter (25 neighbours, std ratio 1.25), and applied to all four frames;
  * both clouds are voxel-downsampled (5 mm) and farthest-point subsampled to at most 20k
    points; accuracy / completeness are mean nearest-neighbour distances, Chamfer their
    mean, and Rel% the Chamfer distance relative to the diagonal of the ground truth's
    bounding box.

Distances are reported in centimetres. Needs open3d and scipy.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import torch

from latent_rfm.eval import unify
from latent_rfm.eval.ground_truth import load_depth, load_depth_intrinsics, load_pose

PRED_PATTERN = re.compile(
    r"^(?P<scene>.+?)_src_(?P<context>[0-9_]+)_tgt_(?P<t1>\d+)_(?P<t2>\d+)_pred_3d\.npy$")
CTX_SUFFIX = "_context_pointmaps.npy"


# --------------------------------------------------------------------------- context maps
def compute_context_pointmaps(config_path, pred_dir, out_dir, dataset, gt_root, eval_json=None,
                              batch_size=4, num_workers=2):
    """Write ``<window>_context_pointmaps.npy``, the point maps ``(2, H, W, 3)`` of the two
    context views, for every window with a prediction in ``pred_dir``. Needs a GPU; nothing
    is sampled.

    Returns the window names as ``(written, already present, without prediction)``.
    """
    from vggt.models.vggt import VGGT

    from latent_rfm.eval import predict
    from latent_rfm.eval.evaluator_riemannian import EvaluatorRiemannian
    from latent_rfm.model.encoders import build_encoder

    pred_dir, out_dir = Path(pred_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    cfg = predict.load_config(str(config_path))
    cfg.train.batch_size = batch_size
    cfg.train.num_workers = num_workers
    cfg.dataset.mode = "low"
    cfg.train.data_dpath = str(gt_root)
    loader = predict.get_val_loader(cfg, 2, val_protocol="v2", dataset_name=dataset, use_3d_dataset=True,
                                    eval_json_path=str(eval_json) if dataset == "eth3d" else None)

    vggt = VGGT.from_pretrained("facebook/VGGT-1B").to(device).eval()
    evaluator = EvaluatorRiemannian(None, loader, build_encoder("vggt", vggt), None, cfg)

    written, present, no_pred = [], [], []
    with torch.inference_mode():
        for batch in loader:
            images = batch["processed_images"][0].to(device)      # (B, 2 context views + 2 targets, C, H, W)
            if images.shape[1] != 4:
                raise ValueError(f"expected windows of 2 context and 2 target views, got {images.shape[1]} frames")
            names = [evaluator.window_name(batch, b, n_targets=2) for b in range(images.shape[0])]
            todo = []
            for b, name in enumerate(names):
                if not (pred_dir / f"{name}_pred_3d.npy").exists():
                    no_pred.append(name)
                elif (out_dir / f"{name}{CTX_SUFFIX}").exists():
                    present.append(name)
                else:
                    todo.append(b)
            if not todo:
                continue
            with evaluator.autocast():
                tokens = evaluator.encoder.encode(images[:, [0, 1, 2]]).tokens(slice(0, 2), include_cam_token=True)
            points = evaluator.decode_pointmap(evaluator.to_latent(tokens.float()), images[:, :2])
            for b in todo:
                np.save(out_dir / f"{names[b]}{CTX_SUFFIX}", points[b].float().cpu().numpy())
                written.append(names[b])
    return written, present, no_pred


# --------------------------------------------------------------------------- ground truth
def backproject_depth_to_world(depth: torch.Tensor, K: torch.Tensor, pose_c2w: torch.Tensor) -> torch.Tensor:
    """World-space points ``(H, W, 3)`` of a depth map ``(H, W)`` with intrinsics ``K`` (3x3)
    and camera-to-world pose (4x4), all float32. Pixels without depth map to the camera
    centre; validity is tracked separately."""
    H, W = depth.shape
    v_grid, u_grid = torch.meshgrid(
        torch.arange(H, dtype=depth.dtype),
        torch.arange(W, dtype=depth.dtype),
        indexing="ij",
    )
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    x_cam = (u_grid - cx) / fx * depth
    y_cam = (v_grid - cy) / fy * depth
    cam_pts = torch.stack([x_cam, y_cam, depth], dim=-1)
    return cam_pts @ pose_c2w[:3, :3].T + pose_c2w[:3, 3]


def _load_gt(gt_root: Path, scene: str, frame: int, per_frame_intrinsics: bool):
    """Ground truth of one frame: ``(point map, validity mask)`` on the common grid, and the
    original ``(H, W)``."""
    depth = load_depth(gt_root, scene, frame)
    K = load_depth_intrinsics(gt_root, scene, frame if per_frame_intrinsics else None).astype(np.float32)
    pose = load_pose(gt_root, scene, frame).astype(np.float32)
    world = backproject_depth_to_world(torch.from_numpy(depth), torch.from_numpy(K),
                                       torch.from_numpy(pose)).numpy().astype(np.float32)
    valid = unify.unify_gt_pointmap((depth > 0).astype(np.float32)[..., None])[..., 0] > 0.5
    return unify.unify_gt_pointmap(world), valid, depth.shape


# --------------------------------------------------------------------------- scoring
def _umeyama(P, G):
    Pm, Gm = P.mean(0), G.mean(0)
    Pc, Gc = P - Pm, G - Gm
    U, _, Vt = np.linalg.svd(Pc.T @ Gc)
    V = Vt.T
    if np.linalg.det(V @ U.T) < 0:
        V[:, -1] *= -1
    R = V @ U.T
    s = np.sqrt((Gc ** 2).sum() / max((Pc ** 2).sum(), 1e-12))
    return R, Gm - s * (R @ Pm), s


def _fit_with_refit(P, G):
    import open3d as o3d

    R, t, s = _umeyama(P, G)
    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(s * (P @ R.T) + t)
    _, keep = pc.remove_statistical_outlier(nb_neighbors=25, std_ratio=1.25)
    keep = np.asarray(keep)
    if 2 < len(keep) < len(P):
        R, t, s = _umeyama(P[keep], G[keep])
    return R, t, s


def _chamfer_cm(P, G, voxel=0.005, max_points=20000):
    import open3d as o3d
    from scipy.spatial import cKDTree

    def down(X):
        d = o3d.geometry.PointCloud()
        d.points = o3d.utility.Vector3dVector(X)
        d = d.voxel_down_sample(voxel)
        if len(d.points) > max_points:
            d = d.farthest_point_down_sample(max_points)
        return np.asarray(d.points)

    Pd, Gd = down(P), down(G)
    if len(Pd) < 10 or len(Gd) < 10:
        return None
    acc = cKDTree(Gd).query(Pd)[0].mean()
    comp = cKDTree(Pd).query(Gd)[0].mean()
    ch = (acc + comp) / 2
    diag = float(np.linalg.norm(Gd.max(0) - Gd.min(0)))
    return {"Acc": acc * 100, "Comp": comp * 100, "Chamfer": ch * 100,
            "Rel%": (ch / diag) * 100 if diag > 0 else 0.0}


def score_run(pred_dir, ctx_dir, gt_root, dataset):
    """Score every window of a 3D run. Returns (per-window rows, mean over windows)."""
    pred_dir, ctx_dir, gt_root = Path(pred_dir), Path(ctx_dir), Path(gt_root)
    per_frame_intrinsics = dataset == "eth3d"

    def to_grid(a, h, w):
        q = unify.unify_pred_pointmap(a.astype(np.float32), h, w)
        v = np.isfinite(q).all(-1)
        return np.where(v[..., None], q, 0.0), v

    def apply(x, R, t, s):
        return (s * (x.reshape(-1, 3) @ R.T) + t).reshape(x.shape)

    rows = []
    for fp in sorted(pred_dir.glob("*_pred_3d.npy")):
        m = PRED_PATTERN.match(fp.name)
        if not m:
            print(f"[scan] skipping {fp.name}: not a prediction file name")
            continue
        scene = m.group("scene")
        context = [int(x) for x in m.group("context").split("_") if x]
        if len(context) != 2:
            raise ValueError(f"{fp.name}: the 3D evaluation needs exactly two context views, got {len(context)}")
        targets = [int(m.group("t1")), int(m.group("t2"))]
        frames = context + targets
        ctx_file = ctx_dir / fp.name.replace("_pred_3d.npy", CTX_SUFFIX)
        if not ctx_file.exists():
            raise FileNotFoundError(f"{ctx_file} missing -- run the context point-map step first")

        # ground truth, back-projected from depth and mapped onto the common grid
        try:
            gt = {f: _load_gt(gt_root, scene, f, per_frame_intrinsics) for f in frames}
        except FileNotFoundError as e:
            print(f"[scan] skipping {fp.name}: {e}")
            continue
        gt_pts = {f: g[0] for f, g in gt.items()}
        gt_valid = {f: g[1] for f, g in gt.items()}
        orig_h, orig_w = gt[context[0]][2]

        pred, ctx = np.load(fp), np.load(ctx_file)                # point maps of [t1, t2] and [c0, c1]
        if pred.ndim != 4 or pred.shape[0] != 2 or ctx.shape != pred.shape:
            raise ValueError(f"{fp.name}: expected two target and two context point maps (2, H, W, 3), "
                             f"got {pred.shape} and {ctx.shape}")
        pts, valid = {}, {}
        for f, a in zip(targets + context, [*pred, *ctx]):
            pts[f], valid[f] = to_grid(a, orig_h, orig_w)

        P = np.concatenate([pts[f][valid[f] & gt_valid[f]].reshape(-1, 3) for f in context])
        G = np.concatenate([gt_pts[f][valid[f] & gt_valid[f]].reshape(-1, 3) for f in context])
        R, t, s = _fit_with_refit(P, G)
        aligned = {f: apply(pts[f], R, t, s) for f in frames}

        P = np.concatenate([aligned[f][valid[f] & gt_valid[f]].reshape(-1, 3) for f in frames])
        G = np.concatenate([gt_pts[f][valid[f] & gt_valid[f]].reshape(-1, 3) for f in frames])
        res = _chamfer_cm(P, G)
        if res is None:
            print(f"[scan] skipping {fp.name}: fewer than 10 points after downsampling")
            continue
        rows.append({"scene": scene, "window": fp.name, **res})

    keys = ("Acc", "Comp", "Chamfer", "Rel%")
    mean = {k: float(np.mean([r[k] for r in rows])) for k in keys} if rows else {}
    mean["num_windows"] = len(rows)
    return rows, mean


def write_results(rows, mean, out_json):
    out_json = Path(out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({"mean": mean, "windows": rows}, indent=1))
