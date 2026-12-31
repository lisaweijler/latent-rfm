"""Per-channel mean and std of the VGGT tokens for the Euclidean flow-matching ablation.

Iterates over the training loader of a config (ScanNet++ + RealEstate10K), extracts the
tokens the trainer uses (context and target frames, per-frame layout `[camera, patches]`)
and accumulates per-channel sums in float64. The camera token gets its own statistics.
Saves

    {"mean", "std": Tensor[D] (patch tokens), "cam_mean", "cam_std": Tensor[D],
     "count", "cam_count": int, "metadata": {...}}

with D = model.input_dim (8192). Set `train.token_stats_path` to the output file.

    python scripts/precompute_token_stats_euclidean.py \\
        --config configs/train/euclidean.yaml \\
        --output /path/to/token_stats.pt \\
        [--max_batches 200] [--device cuda:0]
"""

import argparse
import logging
import os

import torch
from tqdm import tqdm

from latent_rfm.train.flow import load_config
from latent_rfm.train.loaders import get_mixed_loaders
from latent_rfm.utils.token_extraction import extract_multilayer_tokens
from vggt.models.vggt import VGGT

LOGGER = logging.getLogger("precompute_token_stats_euclidean")


@torch.inference_mode()
def _extract_tokens(vggt_model, images: torch.Tensor):
    """The token extraction of the trainer. images: (B, S, 3, H, W), the target view last.

    Returns (token_src (B, S - 1, T, D), token_tgt (B, T, D)), camera token first.
    """
    agg_tgt, ps_idx = vggt_model.aggregator(images)
    token_tgt = extract_multilayer_tokens(agg_tgt, ps_idx, -1, include_cam_token=True)
    del agg_tgt

    agg_src, ps_idx = vggt_model.aggregator(images[:, :-1, ...])
    token_src = extract_multilayer_tokens(agg_src, ps_idx, slice(None), include_cam_token=True)
    del agg_src

    return token_src, token_tgt


def _mean_std(total, total_sq, count):
    mean = total / count
    std = (total_sq / count - mean**2).clamp(min=1e-8).sqrt()
    return mean.float().cpu(), std.float().cpu()


def main():
    logging.basicConfig(
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        level=logging.INFO,
    )

    parser = argparse.ArgumentParser(
        description="Per-channel mean/std of VGGT tokens for the Euclidean flow-matching ablation."
    )
    parser.add_argument("--config", type=str, required=True, help="training config (configs/train/euclidean.yaml)")
    parser.add_argument("--output", type=str, required=True, help="output .pt file")
    parser.add_argument("--max_batches", type=int, default=None, help="use only the first N training batches")
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    cfg = load_config(args.config)
    train_loader = get_mixed_loaders(cfg, world_size=1, rank=0)[0]
    LOGGER.info("train loader: %d batches", len(train_loader))

    device = torch.device(args.device)
    vggt_model = VGGT.from_pretrained("facebook/VGGT-1B").to(device)
    vggt_model.eval()
    for p in vggt_model.parameters():
        p.requires_grad = False

    D = cfg.model.input_dim
    psum = torch.zeros(D, dtype=torch.float64, device=device)  # patch tokens
    psum_sq = torch.zeros(D, dtype=torch.float64, device=device)
    count = 0
    csum = torch.zeros(D, dtype=torch.float64, device=device)  # camera token
    csum_sq = torch.zeros(D, dtype=torch.float64, device=device)
    ccount = 0

    n_batches = (
        min(args.max_batches, len(train_loader))
        if args.max_batches is not None
        else len(train_loader)
    )
    LOGGER.info("Accumulating per-channel statistics over %d batches", n_batches)

    for i, batch in tqdm(enumerate(train_loader), total=n_batches, desc="precompute"):
        if i >= n_batches:
            break

        imgs, _mask = batch["processed_images"]
        token_src, token_tgt = _extract_tokens(vggt_model, imgs.to(device))

        # token_src: (B, S, T, D); token_tgt: (B, T, D)
        toks = [token_src, token_tgt]
        cam_flat = torch.cat([t[..., 0, :].reshape(-1, D) for t in toks], 0).to(torch.float64)
        pat_flat = torch.cat([t[..., 1:, :].reshape(-1, D) for t in toks], 0).to(torch.float64)
        csum += cam_flat.sum(dim=0)
        csum_sq += (cam_flat ** 2).sum(dim=0)
        ccount += int(cam_flat.shape[0])

        psum += pat_flat.sum(dim=0)
        psum_sq += (pat_flat ** 2).sum(dim=0)
        count += int(pat_flat.shape[0])

    if count == 0:
        raise RuntimeError("the training loader yielded no batches")

    mean, std = _mean_std(psum, psum_sq, count)
    cam_mean, cam_std = _mean_std(csum, csum_sq, ccount)
    LOGGER.info("patch tokens: %d, mean |mean| %.4f, mean std %.4f, min std %.4e, max std %.4e",
                count, float(mean.abs().mean()), float(std.mean()), float(std.min()), float(std.max()))
    LOGGER.info("camera tokens: %d, mean |mean| %.4f, mean std %.4f",
                ccount, float(cam_mean.abs().mean()), float(cam_std.mean()))

    out_path = os.path.abspath(args.output)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    payload = {"mean": mean, "std": std, "count": int(count),
               "cam_mean": cam_mean, "cam_std": cam_std, "cam_count": int(ccount),
               "metadata": {"config_path": os.path.abspath(args.config), "max_batches": args.max_batches}}
    torch.save(payload, out_path)
    LOGGER.info("Saved statistics to %s", out_path)


if __name__ == "__main__":
    main()
