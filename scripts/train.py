"""Train a flow model. The config decides which one:

    configs/train/riemannian.yaml   Riemannian, VGGT latent (main model)
    configs/train/euclidean.yaml    Euclidean ablation (needs train.token_stats_path)
    configs/train/da3.yaml          Riemannian, Depth Anything 3 latent

    srun python scripts/train.py --config configs/train/riemannian.yaml --output_dir runs/riemannian   (or torchrun --nproc_per_node=<GPUs> ...)
"""

import argparse
import os

from latent_rfm.train.flow import main, setup_threads

if __name__ == "__main__":
    setup_threads()
    ap = argparse.ArgumentParser(description="Train a flow model")
    ap.add_argument("--config", required=True, help="training config (configs/train/*.yaml)")
    ap.add_argument("--output_dir", required=True, help="run directory")
    ap.add_argument("--checkpoint", default=None, help="resume from this checkpoint")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    main(os.path.abspath(a.config), os.path.abspath(a.output_dir),
         checkpoint_path=os.path.abspath(a.checkpoint) if a.checkpoint else None, seed=a.seed)
