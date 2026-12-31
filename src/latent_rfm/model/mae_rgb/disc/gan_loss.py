"""Adapted and modified from https://github.com/CompVis/taming-transformers"""

import torch
import torch.nn.functional as F


def hinge_d_loss(logits_real, logits_fake) -> torch.Tensor:
    """Hinge discriminator loss."""
    loss_real = torch.mean(F.relu(1.0 - logits_real))
    loss_fake = torch.mean(F.relu(1.0 + logits_fake))
    return 0.5 * (loss_real + loss_fake)


def hinge_g_loss(logits_fake) -> torch.Tensor:
    """Generator loss of the hinge GAN: ``-mean(logits)``."""
    return -torch.mean(logits_fake)
