from dataclasses import dataclass, field
from typing import Optional

from .dataset_config import DatasetConfig
from .mae_rgb_config import MAERGBConfig
from .model_config import ModelConfig
from .train_config import TrainConfig
from .wandb_config import WandBConfig


@dataclass
class MainConfig:
    train: TrainConfig
    dataset: DatasetConfig
    model: Optional[ModelConfig] = None  # flow-model configs
    mae_rgb: Optional[MAERGBConfig] = None  # RGB-decoder config
    experiment_name: str = "default_experiment"
    wandb: WandBConfig = field(default_factory=WandBConfig)
