from dataclasses import dataclass
from typing import Optional


@dataclass
class WandBConfig:
    entity: Optional[str] = None
    project: str = "latent-rfm"
    group: Optional[str] = None
    mode: Optional[str] = "online"
