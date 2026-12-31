"""Render ground-truth depth for the undistorted ScanNet++ DSLR frames from the scan mesh.

For every scene of a split this writes

    <input_dir>/data/<scene>/dslr/render_depth_undistorted/<frame>.png

(16-bit PNG, millimetres, 0 = no surface), one map per image in
``dslr/resized_undistorted_images``, using the pinhole camera and the poses of
``dslr/nerfstudio/transforms_undistorted.json``. ``scannetpp_subsample.py`` picks these up.

Needs renderpy (https://github.com/liu115/renderpy), the renderer of the ScanNet++ toolkit.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import renderpy
from PIL import Image

NEAR, FAR = 0.05, 20.0  # metres


def world_to_camera(transform_matrix) -> np.ndarray:
    """World-to-camera (OpenCV axes, mesh frame) from a ScanNet++ nerfstudio camera-to-world."""
    c2w = np.array(transform_matrix, dtype=np.float64)
    c2w = c2w[[1, 0, 2, 3]]          # the nerfstudio export swaps the world x and y axes
    c2w[2] *= -1                     # and negates world z
    c2w[:, 1:3] *= -1                # OpenGL -> OpenCV camera axes
    return np.linalg.inv(c2w)


def render_scene(scene_path: Path) -> None:
    with open(scene_path / "dslr" / "nerfstudio" / "transforms_undistorted.json") as f:
        cam = json.load(f)
    poses = {fr["file_path"]: fr["transform_matrix"] for fr in cam["frames"] + cam.get("test_frames", [])}
    color_paths = sorted((scene_path / "dslr" / "resized_undistorted_images").glob("*.JPG"))
    missing = [p.name for p in color_paths if p.name not in poses]
    if missing:
        raise ValueError(f"{scene_path.name}: no pose for {missing[:3]}")

    engine = renderpy.Render()
    engine.setupMesh(str(scene_path / "scans" / "mesh_aligned_0.05.ply"))
    engine.setupCamera(cam["h"], cam["w"], cam["fl_x"], cam["fl_y"], cam["cx"], cam["cy"], "PINHOLE", np.zeros(4))

    out = scene_path / "dslr" / "render_depth_undistorted"
    out.mkdir(parents=True, exist_ok=True)
    for path in color_paths:
        _, depth, _ = engine.renderAll(world_to_camera(poses[path.name]), NEAR, FAR)
        depth_mm = (depth.astype(np.float32) * 1000).clip(0, 65535).astype(np.uint16)
        Image.fromarray(depth_mm).save(out / f"{path.stem}.png")
    print(f"{scene_path.name}: {len(color_paths)} depth maps")


def main(input_dir: Path, split: str) -> None:
    for scene_id in (input_dir / "splits" / f"{split}.txt").read_text().splitlines():
        render_scene(input_dir / "data" / scene_id)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input_dir", type=Path, required=True, help="ScanNet++ root (contains data/ and splits/)")
    parser.add_argument("--split", default="nvs_sem_val", help="scene list in <input_dir>/splits/ (default: nvs_sem_val)")
    args = parser.parse_args()
    main(args.input_dir, args.split)
