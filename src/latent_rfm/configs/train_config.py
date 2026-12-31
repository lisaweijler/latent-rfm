from dataclasses import dataclass
from typing import Optional


@dataclass
class TrainConfig:
    # data
    data_dpath: str
    scannetpp_data_dpath: Optional[str] = None
    re10k_data_dpath: Optional[str] = None
    batch_size: int = 16  # per GPU
    num_workers: int = 8
    # optimisation: AdamW, linear warmup to init_lr, cosine decay to 1e-6
    init_lr: float = 5e-4
    warmup_steps: int = 10000
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    epochs: int = 12
    use_ema: bool = True
    ema_decay: float = 0.9999
    # flow matching: t = u / (u + time_shift * (1 - u)), u ~ U(0, 1)
    time_shift: float = 6.0
    # autocast of the frozen backbone forward: "fp32" | "fp16" | "bf16" | "auto" (the flow model runs in fp32)
    token_precision_mode: str = "auto"
    # Euclidean model only: per-channel latent statistics
    # (scripts/precompute_token_stats_euclidean.py). Unset for the Riemannian models.
    token_stats_path: Optional[str] = None
    # logging, validation, checkpoints (all in optimizer steps)
    use_wandb: bool = True
    log_interval_steps: int = 50
    val_interval_steps: int = 3000
    log_vis_eval_step_freq: int = 6000  # validation visualisations; a multiple of val_interval_steps
    log_vis_freq_step: int = 3000  # training-batch visualisations
    save_interval_steps: int = 1000
    # visualisations logged during training
    rgb_head_checkpoint_path: Optional[str] = None  # RGB decoder for logged images (optional)
    vis_batch_seed: int = 1234  # fixed RNG for the visualised batches
    vis_generation_steps: int = 10
