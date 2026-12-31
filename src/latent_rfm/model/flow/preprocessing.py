"""Token preprocessing shared by the flow trainers and the evaluator."""

import torch
import torch.nn.functional as F


def apply_layerwise_ln(tokens: torch.Tensor, num_blocks: int = 4, project_to_unitsphere: bool = False) -> torch.Tensor:
    """Layer-normalise each of the ``num_blocks`` latent blocks of the tokens and optionally
    project each block onto its unit sphere.

    Accepts ``(B, P, D)`` or ``(B, S, P, D)`` and returns the same shape.
    """
    is_3d = tokens.dim() == 3
    if is_3d:
        tokens = tokens.unsqueeze(1)
    B, S, P, D = tokens.shape

    tokens_ln = F.layer_norm(
        tokens.view(B, S, P, num_blocks, D // num_blocks),
        normalized_shape=(D // num_blocks,),
    )
    if project_to_unitsphere:
        norms = torch.norm(tokens_ln, dim=-1, keepdim=True) + 1e-5
        tokens_ln = tokens_ln / norms

    out = tokens_ln.view(B, S, P, D)
    return out.squeeze(1) if is_3d else out
