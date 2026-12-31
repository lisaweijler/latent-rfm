from dataclasses import dataclass


@dataclass
class ModelConfig:
    """Flow-model architecture. Released models: 768 wide, 8 layers (each preceded by a
    cross-attention to the context), 12 heads, 8192-d tokens in 4 latent blocks of 2048."""

    input_dim: int = 8192
    num_patches: int = 777
    model_dim: int = 768
    num_heads: int = 12
    num_layers: int = 8
    num_manifolds: int = 4  # latent blocks; each is layer-normalised and lies on its own hypersphere
    latent_backbone: str = "vggt"  # "vggt" | "da3-large"

    def __post_init__(self):
        if self.latent_backbone not in ("vggt", "da3-large"):
            raise ValueError(f"latent_backbone must be 'vggt' or 'da3-large', got {self.latent_backbone!r}")
        if self.model_dim % self.num_heads != 0:
            raise ValueError(f"model_dim ({self.model_dim}) must be divisible by num_heads ({self.num_heads})")
        if self.input_dim % self.num_manifolds != 0:
            raise ValueError(f"input_dim ({self.input_dim}) must split into {self.num_manifolds} blocks")
