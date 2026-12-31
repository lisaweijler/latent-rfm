"""Train the RGB decoder on frozen VGGT tokens (App. B.1).

    torchrun --nproc_per_node=4 scripts/train_rgb_head.py --config configs/train/rgb_head.yaml --output_dir runs/rgb_head
"""

import argparse
import os

from latent_rfm.train.flow import setup_threads
from latent_rfm.train.rgb_head import main

if __name__ == "__main__":
    setup_threads()
    ap = argparse.ArgumentParser(description="Train the RGB decoder")
    ap.add_argument("--config", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--checkpoint", default=None, help="resume from this checkpoint")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    main(os.path.abspath(a.config), os.path.abspath(a.output_dir),
         os.path.abspath(a.checkpoint) if a.checkpoint else None, a.seed)
