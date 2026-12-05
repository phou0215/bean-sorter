"""데이터셋: 폴더 스캔, 그룹 단위 분할, 변환."""

from __future__ import annotations

import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

Sample = tuple[Path, int]


def scan(data_dir: str | Path, classes: list[str]) -> list[Sample]:
    """<data_dir>/<class>/*.jpg 를 읽어 (경로, 클래스 인덱스) 목록을 만든다."""
    root = Path(data_dir)
    samples: list[Sample] = []
    for idx, name in enumerate(classes):
        folder = root / name
        if not folder.is_dir():
            raise FileNotFoundError(f"클래스 폴더가 없습니다: {folder}")
        files = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXTS)
        samples += [(p, idx) for p in files]
    return samples


def group_key(path: Path) -> str:
    """파일명 `<사진id>__<번호>.jpg` 에서 사진id를 그룹으로 쓴다.

    같은 사진/같은 콩에서 나온 이미지가 train과 test에 갈라져 들어가
    성능이 부풀려지는 것(누수)을 막기 위해 그룹 단위로 분할한다.
    `__`가 없으면 이미지 1장이 1그룹이다.
    """
    return path.stem.split("__")[0]


def split_samples(
    samples: list[Sample], val_frac: float, test_frac: float, seed: int
) -> dict[str, list[Sample]]:
    rng = random.Random(seed)
    out: dict[str, list[Sample]] = {"train": [], "val": [], "test": []}
    by_class: dict[int, dict[str, list[Sample]]] = defaultdict(lambda: defaultdict(list))
    for path, label in samples:
        by_class[label][group_key(path)].append((path, label))

    for label in sorted(by_class):
        groups = by_class[label]
        keys = sorted(groups)
        rng.shuffle(keys)
        n = len(keys)
        n_test, n_val = round(n * test_frac), round(n * val_frac)
        if n >= 3:
            n_test = max(1, n_test) if test_frac > 0 else 0
            n_val = max(1, n_val) if val_frac > 0 else 0
        parts = {
            "test": keys[:n_test],
            "val": keys[n_test : n_test + n_val],
            "train": keys[n_test + n_val :],
        }
        for split, ks in parts.items():
            for k in ks:
                out[split] += groups[k]
    return out


def limit_per_class(samples: list[Sample], k: int, seed: int) -> list[Sample]:
    """클래스당 최대 k 그룹만 남긴다 (소량 데이터 상황 재현용)."""
    rng = random.Random(seed)
    by_class: dict[int, dict[str, list[Sample]]] = defaultdict(lambda: defaultdict(list))
    for path, label in samples:
        by_class[label][group_key(path)].append((path, label))
    out: list[Sample] = []
    for label in sorted(by_class):
        keys = sorted(by_class[label])
        rng.shuffle(keys)
        out += [s for key in keys[:k] for s in by_class[label][key]]
    return out


def class_weights(samples: list[Sample], n_classes: int) -> np.ndarray:
    counts = np.bincount([y for _, y in samples], minlength=n_classes).astype(float)
    counts = np.maximum(counts, 1.0)
    return counts.sum() / (n_classes * counts)


def build_transforms(img_size: int, train: bool, aug: str = "standard"):
    from torchvision import transforms as T

    from .augment import AddGaussianNoise, ChannelGain

    norm = T.Normalize(MEAN, STD)
    if train and aug == "strong":
        # 소량 데이터 / 촬영 조건 변화 대비: 색온도·밝기·대비·블러·노이즈·가림을 폭넓게 흔든다.
        # hue 는 거의 건드리지 않는다 (자주무늬병은 색이 핵심 단서).
        return T.Compose(
            [
                T.RandomResizedCrop(img_size, scale=(0.6, 1.0), ratio=(0.85, 1.15)),
                T.RandomHorizontalFlip(),
                T.RandomVerticalFlip(),
                T.RandomApply(
                    [T.RandomRotation(180, interpolation=T.InterpolationMode.BILINEAR)], p=0.8
                ),
                ChannelGain(0.85, 1.15, p=0.8),
                T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.15, hue=0.02),
                T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 1.5))], p=0.3),
                T.ToTensor(),
                AddGaussianNoise(0.04, p=0.3),
                norm,
                T.RandomErasing(p=0.25, scale=(0.02, 0.08), value=0),
            ]
        )
    if train:
        # 콩은 방향이 제각각이므로 회전·뒤집기 증강. 색이 핵심 단서(자주무늬병)라
        # hue 변화는 주지 않고 밝기/대비만 약하게 흔든다.
        return T.Compose(
            [
                T.RandomResizedCrop(img_size, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
                T.RandomHorizontalFlip(),
                T.RandomVerticalFlip(),
                T.RandomApply(
                    [T.RandomRotation(180, interpolation=T.InterpolationMode.BILINEAR)],
                    p=0.8,
                ),
                T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.05, hue=0.0),
                T.ToTensor(),
                norm,
            ]
        )
    return T.Compose(
        [
            T.Resize((img_size, img_size), interpolation=T.InterpolationMode.BILINEAR),
            T.ToTensor(),
            norm,
        ]
    )


class BeanDataset(Dataset):
    def __init__(self, samples: list[Sample], transform, pre=None):
        """pre: 변환 전에 PIL 이미지에 적용할 함수 (도메인 이동/corruption 시뮬레이션용)."""
        self.samples = samples
        self.transform = transform
        self.pre = pre

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int):
        path, label = self.samples[i]
        with Image.open(path) as im:
            img = im.convert("RGB")
        if self.pre is not None:
            img = self.pre(img)
        return self.transform(img), label
