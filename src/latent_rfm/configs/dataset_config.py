from dataclasses import dataclass, field


@dataclass
class DatasetConfig:
    seq_lens: list[int] = field(default_factory=list)  # training sequence lengths (context views + target)
    mode: str = "high"  # evaluation overlap: "high" or "low" (set per evaluation run)
    re10k_sampling_prob: float = 0.5
    canonical_img_h: int = 294
    canonical_img_w: int = 518
