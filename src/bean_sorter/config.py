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

    # 과적합 방지
    drop_rate: float = 0.2          # 분류기 앞 드롭아웃
    drop_path_rate: float = 0.05    # 확률적 깊이(stochastic depth)
    aug: str = "standard"           # standard | strong
    patience: int = 8               # val 균형정확도가 이 epoch 수만큼 개선 없으면 조기 종료

    # 파인튜닝 (소량 데이터)
    init_checkpoint: str | None = None   # 이전 학습 결과(best.pt)에서 이어서 시작
    freeze_epochs: int = 0               # 처음 N epoch 은 분류기(head)만 학습
    backbone_lr_mult: float = 1.0        # 백본 학습률 = lr * 이 값 (파인튜닝은 0.1~0.3 권장)
    max_per_class: int | None = None     # 클래스당 학습 샘플 수 제한 (소량 데이터 상황 재현)
    domain_shift: bool = False           # 모든 이미지에 도메인 이동 왜곡을 적용 (시뮬레이션용)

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
