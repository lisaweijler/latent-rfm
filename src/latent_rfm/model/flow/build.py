"""The one place a flow model is constructed from a config (training and evaluation)."""

from .token_encoder_euclidean import EuclideanFlowModel
from .token_encoder_riemannian import RiemannianFlowModel


def is_euclidean(cfg) -> bool:
    """Euclidean configs carry the per-channel token statistics used for standardisation."""
    return bool(cfg.train.token_stats_path)


def build_flow_model(cfg, token_stats=None):
    """Riemannian or Euclidean flow model as described by ``cfg.model``.

    ``token_stats``: Euclidean only, ``(mean, std, cam_mean, cam_std)`` from the stats file
    (training). At evaluation they are left ``None`` and filled from the checkpoint.
    """
    m = cfg.model
    kw = dict(input_dim=m.input_dim, num_patches=m.num_patches, model_dim=m.model_dim, num_heads=m.num_heads,
              num_layers=m.num_layers, num_blocks=m.num_manifolds)
    if is_euclidean(cfg):
        mean, std, cam_mean, cam_std = token_stats if token_stats is not None else (None,) * 4
        return EuclideanFlowModel(token_mean=mean, token_std=std, cam_token_mean=cam_mean, cam_token_std=cam_std,
                                  **kw)
    return RiemannianFlowModel(**kw)
