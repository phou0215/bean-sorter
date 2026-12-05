"""학습 설정."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path

import yaml


@dataclass
class Config:
    name: str = "baektae"
    classes: list[str] = field(
        default_factory=lambda: ["premium", "purple_spot", "split", "reject"]
    )
    data_dir: str = "data/raw/baektae"
    output_dir: str = "models/baektae"

    img_size: int = 224
    model: str = "mobilenetv3_large_100"
    pretrained: bool = True

    epochs: int = 30
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    label_smoothing: float = 0.05

    val_frac: float = 0.15
    test_frac: float = 0.15
    seed: int = 42
    num_workers: int = 4
    device: str = "auto"

    reject_threshold: float = 0.7


def load_config(path: str | Path | None = None, **overrides) -> Config:
    data: dict = {}
    if path:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    data.update({k: v for k, v in overrides.items() if v is not None})
    unknown = set(data) - {f.name for f in fields(Config)}
    if unknown:
        raise ValueError(f"알 수 없는 설정 키: {sorted(unknown)}")
    return Config(**data)
