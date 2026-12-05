"""파이프라인 동작 확인용 합성 이미지 (실제 콩 데이터가 아님)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

CLASS_COLORS_BGR = {
    "premium": (215, 225, 230),
    "purple_spot": (150, 90, 130),
    "split": (180, 200, 215),
    "reject": (60, 70, 80),
}


def make_bean(color, size=80, seed=0, half=False) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((size, size, 3), 120, np.uint8)
    axes = (size // 3, size // 4 if not half else size // 8)
    cv2.ellipse(img, (size // 2, size // 2), axes, int(rng.integers(0, 180)), 0, 360, color, -1)
    noise = rng.integers(-8, 8, img.shape)
    return np.clip(img.astype(int) + noise, 0, 255).astype(np.uint8)


def make_dataset(root: Path, per_class: int = 24) -> None:
    for name, color in CLASS_COLORS_BGR.items():
        d = root / name
        d.mkdir(parents=True, exist_ok=True)
        for i in range(per_class):
            img = make_bean(color, seed=i, half=(name == "split"))
            cv2.imwrite(str(d / f"s{i:03d}__0.png"), img)


def make_photo(n: int = 5, size: int = 400) -> np.ndarray:
    """단색 배경 위에 콩 n알이 서로 떨어져 있는 사진."""
    img = np.full((size, size, 3), 120, np.uint8)
    for i in range(n):
        cx, cy = 70 + (i % 3) * 120, 90 + (i // 3) * 160
        cv2.ellipse(img, (cx, cy), (35, 22), 20 * i, 0, 360, (215, 225, 230), -1)
    return img
