"""Training of the RGB decoder: an MAE-style ViT decoder on frozen VGGT tokens with an
L1 + LPIPS + patch-GAN objective (frozen DINO ViT-S/8 discriminator; App. B.1).

The config's ``mae_rgb:`` section holds the decoder, schedule and GAN settings; the rest
(data, batch size, learning rate, EMA, intervals) comes from ``train:``. Every rank uses the
same seed.
"""

import os
import random
from dataclasses import asdict

import numpy as np
import torch
import torch.distributed as dist
import wandb
from omegaconf import OmegaConf
from torch.nn.parallel import DistributedDataParallel as DDP

from latent_rfm.engine.trainer_vggt_rgb_mae_gan import VGGTRGBMAEGANTrainer
from latent_rfm.model.mae_rgb import MAEDecoderConfig, VGGTMAERGBHead
from latent_rfm.train.flow import load_config, setup_ddp, setup_logging
from latent_rfm.train.loaders import get_mixed_loaders
from vggt.models.vggt import VGGT


def build_head(cfg) -> VGGTMAERGBHead:
    m = cfg.mae_rgb
    return VGGTMAERGBHead(MAEDecoderConfig(
        input_dim=8192, num_levels=4, hidden_size=m.hidden_size, num_layers=m.num_layers, num_heads=m.num_heads,
        mlp_dim=m.mlp_dim, patch_size=m.patch_size, base_image_size=m.base_image_size,
        layer_norm_eps=m.layer_norm_eps, dropout=m.dropout))


def main(config_path, output_dir, checkpoint_path=None, seed=42):
    local_rank, global_rank = setup_ddp()
    is_main = global_rank == 0
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cfg = load_config(config_path)
    if cfg.mae_rgb is None:
        raise ValueError("config must contain a `mae_rgb:` section")

    run_dir = output_dir
    if is_main:
        os.makedirs(run_dir, exist_ok=True)
    setup_logging(global_rank, run_dir)
    if is_main and cfg.train.use_wandb:
        id_file = os.path.join(run_dir, "wandb_id.txt")
        if os.path.exists(id_file):
            run_id = open(id_file).read().strip()
        else:
            run_id = wandb.util.generate_id()
            open(id_file, "w").write(run_id)
        wandb.init(project=cfg.wandb.project, entity=cfg.wandb.entity, group=cfg.wandb.group,
                   name=os.path.basename(run_dir), config=asdict(cfg), mode=cfg.wandb.mode, id=run_id,
                   resume="allow")
        OmegaConf.save(config=OmegaConf.create(asdict(cfg)), f=os.path.join(run_dir, "config_resolved.yaml"))

    train_loader, val_loader, train_sampler, val_loader_re10k = get_mixed_loaders(cfg, dist.get_world_size(), global_rank)
    val_loaders = {"scannetpp": val_loader, "re10k": val_loader_re10k}

    backbone = VGGT.from_pretrained("facebook/VGGT-1B").to(local_rank).eval()
    for p in backbone.parameters():
        p.requires_grad_(False)
    model = DDP(build_head(cfg).to(local_rank), device_ids=[local_rank], find_unused_parameters=False)

    trainer = VGGTRGBMAEGANTrainer(model, train_loader, val_loaders, backbone, cfg, ddp_sampler=train_sampler)
    if checkpoint_path:
        trainer.load_checkpoint(checkpoint_path)
    try:
        trainer.fit(run_dir)
    except KeyboardInterrupt:
        trainer.save_checkpoint(run_dir, f"step_{trainer.global_step}.pt")
    finally:
        if is_main and wandb.run is not None:
            wandb.finish()
        dist.destroy_process_group()
