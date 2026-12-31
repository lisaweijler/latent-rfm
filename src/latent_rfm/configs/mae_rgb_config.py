"""Config of the RGB decoder training (``mae_rgb:`` section; engine/trainer_vggt_rgb_mae_gan.py).

Data paths, batch size, learning rate, weight decay, gradient clipping, EMA and the logging /
validation / checkpoint intervals come from ``train:``. All schedule quantities are in
optimizer steps; ``max_steps`` is the training budget.
"""
from dataclasses import dataclass, field
from typing import List


@dataclass
class MAERGBConfig:
    # decoder architecture (ViT-B)
    hidden_size: int = 768
    num_layers: int = 12
    num_heads: int = 12
    mlp_dim: int = 3072
    patch_size: int = 14
    base_image_size: int = 504        # square sin-cos base grid, interpolated to 21x37 at 294x518
    layer_norm_eps: float = 1e-6
    dropout: float = 0.0

    # budget and generator schedule
    max_steps: int = 150_000
    warmup_steps: int = 5_000
    decay_end_step: int = 100_000     # cosine from train.init_lr to final_lr, then constant
    final_lr: float = 2.0e-5
    betas: List[float] = field(default_factory=lambda: [0.9, 0.95])

    # losses: L1 + LPIPS + hinge GAN
    recon_weight: float = 1.0
    lpips_weight: float = 1.0
    lpips_start_step: int = 0
    disc_weight: float = 0.75
    disc_start_step: int = 15_000         # the generator sees the adversarial term from here
    disc_update_start_step: int = 10_000  # the discriminator trains from here
    adaptive_weight: bool = True          # VQGAN gradient-norm ratio at the last decoder layer
    max_d_weight: float = 1.0e4
    disc_updates: int = 1
    disc_crop: int = 224                  # random crop fed to the discriminator
    disc_quantize_fake: bool = True       # 8-bit quantise the reconstructions for the discriminator step

    # discriminator: frozen DINO ViT-S/8 with convolutional heads
    dino_ckpt_path: str = ""
    disc_ks: int = 9
    disc_spec_norm: bool = True
    disc_lr: float = 2.0e-4
    disc_weight_decay: float = 0.0
    disc_warmup_steps: int = 2_000
    disc_decay_end_step: int = 60_000
    disc_final_lr: float = 2.0e-5
    diffaug_prob: float = 1.0

    # validation, logging, checkpoints
    val_max_batches: int = 40             # per rank and validation set
    num_vis_images: int = 4
    keep_last_checkpoints: int = 3
