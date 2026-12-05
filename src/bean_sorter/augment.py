"""데이터 증강·왜곡: 학습용 변환 부품, 촬영 조건 변화를 흉내 내는 corruption, 도메인 이동 시뮬레이션.

주의: 이 왜곡은 "다른 카메라/조명/배경" 정도를 흉내 낼 뿐, 새로운 품종·새로운 불량 형태를
만들어 주지는 못한다. 실제 한국 백태 사진으로 검증하기 전까지는 참고용 지표다.
"""

from __future__ import annotations

import io
import random
from functools import partial

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter


class ChannelGain:
    """R/G/B 채널에 서로 다른 배율을 곱해 화이트밸런스(색온도) 차이를 흉내 낸다."""

    def __init__(self, lo: float = 0.85, hi: float = 1.15, p: float = 0.8):
        self.lo, self.hi, self.p = lo, hi, p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        gains = np.array([random.uniform(self.lo, self.hi) for _ in range(3)], np.float32)
        arr = np.asarray(img, np.float32) * gains
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


class AddGaussianNoise:
    """ToTensor 이후(0~1 범위) 텐서에 가우시안 노이즈를 더한다."""

    def __init__(self, max_std: float = 0.04, p: float = 0.3):
        self.max_std, self.p = max_std, p

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if random.random() > self.p:
            return x
        return (x + torch.randn_like(x) * random.uniform(0, self.max_std)).clamp(0, 1)


# ---- 도메인 이동 / corruption (평가용, 결정적) ------------------------------------------------

def gray_background(img: Image.Image, thr: int = 10, gray: int = 128) -> Image.Image:
    """검은 원형 마스크 배경을 회색으로 바꾼다 (배경이 다른 촬영 환경 흉내)."""
    a = np.asarray(img.convert("RGB")).copy()
    a[a.max(axis=2) < thr] = gray
    return Image.fromarray(a)


def channel_gain(img: Image.Image, r: float, g: float, b: float) -> Image.Image:
    a = np.asarray(img.convert("RGB"), np.float32) * np.array([r, g, b], np.float32)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def brightness(img: Image.Image, f: float) -> Image.Image:
    return ImageEnhance.Brightness(img).enhance(f)


def contrast(img: Image.Image, f: float) -> Image.Image:
    return ImageEnhance.Contrast(img).enhance(f)


def blur(img: Image.Image, radius: float) -> Image.Image:
    return img.filter(ImageFilter.GaussianBlur(radius))


def noise(img: Image.Image, std: float) -> Image.Image:
    rng = np.random.default_rng(0)
    a = np.asarray(img.convert("RGB"), np.float32) + rng.normal(0, std, (img.height, img.width, 3))
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def jpeg(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def zoom(img: Image.Image, f: float) -> Image.Image:
    w, h = img.size
    cw, ch = int(w / f), int(h / f)
    x0, y0 = (w - cw) // 2, (h - ch) // 2
    return img.crop((x0, y0, x0 + cw, y0 + ch)).resize((w, h), Image.BILINEAR)


def domain_shift(img: Image.Image) -> Image.Image:
    """다른 카메라/조명/배경에서 찍은 것처럼 보이게 하는 복합 변환 (따뜻한 색, 저대비, 약한 블러, 회색 배경)."""
    img = gray_background(img)
    img = channel_gain(img, 1.10, 1.0, 0.85)
    img = contrast(img, 0.75)
    img = brightness(img, 1.15)
    return blur(img, 1.2)


def corruptions() -> dict:
    """이름 -> 변환 함수. (DataLoader worker 로 전달되도록 partial 사용)"""
    c: dict = {"clean": None}
    for f in (0.6, 0.8, 1.25, 1.5):
        c[f"brightness_x{f}"] = partial(brightness, f=f)
    for f in (0.6, 0.8, 1.3, 1.6):
        c[f"contrast_x{f}"] = partial(contrast, f=f)
    c["warm_light"] = partial(channel_gain, r=1.15, g=1.0, b=0.85)
    c["cool_light"] = partial(channel_gain, r=0.85, g=1.0, b=1.15)
    for r in (1.0, 2.0):
        c[f"blur_r{r}"] = partial(blur, radius=r)
    for s in (10.0, 25.0):
        c[f"noise_std{int(s)}"] = partial(noise, std=s)
    c["jpeg_q30"] = partial(jpeg, quality=30)
    c["zoom_x1.3"] = partial(zoom, f=1.3)
    c["gray_background"] = gray_background
    c["domain_shift(all)"] = domain_shift
    return c
