"""Training of the flow models (Riemannian or Euclidean; VGGT or Depth Anything 3 latent).

The geometry follows the config: Euclidean configs set ``train.token_stats_path``.
Distributed via ``torchrun`` (or SLURM); a plain ``python`` call runs single-process.
"""

import logging
import os
import random
import sys
from dataclasses import asdict

import numpy as np
import torch
import torch.distributed as dist
import wandb
from dacite import from_dict
from omegaconf import OmegaConf
from torch.nn.parallel import DistributedDataParallel as DDP

from latent_rfm.configs.main_config import MainConfig
from latent_rfm.engine.trainer_flow import EuclideanFlowTrainer, RiemannianFlowTrainer
from latent_rfm.model.encoders.da3 import load_da3_large
from latent_rfm.model.flow.build import build_flow_model, is_euclidean
from latent_rfm.model.mae_rgb import load_mae_rgb_head
from latent_rfm.train.loaders import get_mixed_loaders
from vggt.models.vggt import VGGT


def setup_threads():
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", torch.get_num_threads())))


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def setup_ddp():
    if "MASTER_ADDR" in os.environ and "RANK" in os.environ:  # torchrun
        rank, local_rank = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    elif "SLURM_PROCID" in os.environ:
        rank, local_rank = int(os.environ["SLURM_PROCID"]), int(os.environ["SLURM_LOCALID"])
        os.environ.update(RANK=str(rank), LOCAL_RANK=str(local_rank),
                          WORLD_SIZE=str(os.environ.get("SLURM_NTASKS", 1)))
    else:
        rank, local_rank = 0, 0
        os.environ.update(RANK="0", LOCAL_RANK="0", WORLD_SIZE="1")
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29500")
    dist.init_process_group(backend="nccl", init_method="env://")
    torch.cuda.set_device(local_rank)
    return local_rank, rank


def setup_logging(rank, run_dir=None):
    formatter = logging.Formatter(f"%(asctime)s [%(levelname)s] [Rank {rank}] %(message)s", "%Y-%m-%d %H:%M:%S")
    handlers = [logging.StreamHandler(sys.stdout)]
    if rank == 0 and run_dir:
        os.makedirs(os.path.join(run_dir, "logs"), exist_ok=True)
        handlers.append(logging.FileHandler(os.path.join(run_dir, "logs", "training.log")))
    for h in handlers:
        h.setFormatter(formatter)
    logging.basicConfig(level=logging.INFO if rank == 0 else logging.WARNING, handlers=handlers, force=True)


def load_config(yaml_path: str) -> MainConfig:
    return from_dict(data_class=MainConfig, data=OmegaConf.to_container(OmegaConf.load(yaml_path)))


def load_token_stats(cfg):
    """Per-channel mean / std of the patch tokens and of the camera token
    (scripts/precompute_token_stats_euclidean.py)."""
    path = cfg.train.token_stats_path
    if not os.path.exists(path):
        raise FileNotFoundError(f"train.token_stats_path does not exist: {path} -- "
                                "run scripts/precompute_token_stats_euclidean.py first")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    mean, std = payload["mean"].float().flatten(), payload["std"].float().flatten()
    D = cfg.model.input_dim
    if mean.numel() != D or std.numel() != D or (std <= 0).any():
        raise ValueError(f"{path}: expected {D}-d mean/std with positive std")
    cam_mean, cam_std = payload["cam_mean"].float().flatten(), payload["cam_std"].float().flatten()
    if cam_mean.numel() != D or cam_std.numel() != D or (cam_std <= 0).any():
        raise ValueError(f"{path}: expected {D}-d cam_mean/cam_std with positive cam_std")
    return mean, std, cam_mean, cam_std


def load_backbone(cfg, device):
    """Frozen latent backbone: VGGT-1B or Depth Anything 3 Large."""
    if cfg.model.latent_backbone == "vggt":
        model = VGGT.from_pretrained("facebook/VGGT-1B").to(device)
    else:
        model = load_da3_large(device=device)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model


def main(config_path: str, output_dir: str, checkpoint_path: str = None, seed: int = 42):
    local_rank, global_rank = setup_ddp()
    is_main = global_rank == 0

    set_seed(seed)
    cfg = load_config(config_path)
    # Decorrelate the per-rank device RNG streams (flow times and noise are drawn on the GPU).
    torch.cuda.manual_seed_all(seed + global_rank)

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

    train_loader, val_loader, train_sampler, val_loader_re10k = get_mixed_loaders(cfg, dist.get_world_size(),
                                                                                  global_rank)
    backbone = load_backbone(cfg, local_rank)

    euclidean = is_euclidean(cfg)
    token_stats = load_token_stats(cfg) if euclidean else None
    model = DDP(build_flow_model(cfg, token_stats=token_stats).to(local_rank), device_ids=[local_rank],
                find_unused_parameters=True)
    if is_main:
        logging.info(f"{'Euclidean' if euclidean else 'Riemannian'} flow model, "
                     f"{sum(p.numel() for p in model.parameters()):,} parameters")

    # Optional RGB decoder, used for visualisations during training only.
    rgb_head = None
    if cfg.train.rgb_head_checkpoint_path:
        rgb_head = load_mae_rgb_head(cfg.train.rgb_head_checkpoint_path)

    Trainer = EuclideanFlowTrainer if euclidean else RiemannianFlowTrainer
    trainer = Trainer(model, train_loader, val_loader, val_loader_re10k, backbone, cfg, ddp_sampler=train_sampler,
                      rgb_head=rgb_head)
    if checkpoint_path is not None:
        trainer.load_checkpoint(checkpoint_path)

    try:
        trainer.fit(run_dir=run_dir)
    except KeyboardInterrupt:
        if is_main:
            trainer.save_checkpoint(run_dir=run_dir, name="interrupted_model.pt")
    finally:
        if is_main and wandb.run is not None:
            wandb.finish()
        dist.destroy_process_group()
