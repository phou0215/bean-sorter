"""단색 배경 위에 흩뿌린 콩 사진에서 콩 1알씩 크롭해 저장한다.

    python -m bean_sorter.crop --input photos --output data/raw/baektae/_unsorted --size 224

저장된 크롭을 사람이 클래스 폴더(premium/purple_spot/split/reject)로 분류하면
바로 학습 데이터가 된다. 파일명은 `<사진이름>__<번호>.jpg` 라서, 같은 사진에서 나온
콩들은 train/val/test 분할 때 한 그룹으로 묶인다.

가정: 배경이 거의 균일한 단색(테두리 색으로 배경을 추정), 콩끼리 서로 닿지 않음.
닿은 콩은 하나의 덩어리로 잡히므로 `--max-area` 로 걸러내거나 다시 펼쳐 찍는다.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def find_beans(
    img_bgr: np.ndarray,
    min_area: int = 300,
    max_area: int | None = None,
    thresh: float | None = None,
):
    """(콩 마스크 라벨 이미지, 박스 목록, 배경색)을 반환. 박스=(x, y, w, h, 라벨번호)."""
    h, w = img_bgr.shape[:2]
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    b = max(5, min(h, w) // 50)
    border = np.concatenate(
        [lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3), lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)]
    )
    bg_lab = np.median(border, axis=0)
    dist = np.linalg.norm(lab - bg_lab, axis=2)

    if thresh is None:
        d8 = np.clip(dist * 255.0 / max(float(dist.max()), 1e-6), 0, 255).astype(np.uint8)
        _, mask = cv2.threshold(d8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        mask = ((dist > thresh) * 255).astype(np.uint8)

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)

    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    boxes = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area < min_area or (max_area is not None and area > max_area):
            continue
        if x == 0 or y == 0 or x + bw >= w or y + bh >= h:  # 가장자리에 걸린 콩은 제외
            continue
        boxes.append((int(x), int(y), int(bw), int(bh), i))

    bg_bgr = cv2.cvtColor(bg_lab.reshape(1, 1, 3).astype(np.uint8), cv2.COLOR_LAB2BGR).reshape(3)
    return labels, boxes, bg_bgr


def crop_beans(
    img_bgr: np.ndarray,
    size: int = 224,
    margin: float = 0.15,
    mask_others: bool = True,
    **kw,
) -> list[np.ndarray]:
    """콩 1알씩 size x size 정사각 크롭 목록. mask_others=True 면 주변 콩은 배경색으로 지운다."""
    labels, boxes, bg_bgr = find_beans(img_bgr, **kw)
    h, w = img_bgr.shape[:2]
    out = []
    for x, y, bw, bh, i in boxes:
        src = img_bgr
        if mask_others:
            own = cv2.dilate((labels == i).astype(np.uint8), np.ones((5, 5), np.uint8))
            src = np.where(own[..., None] > 0, img_bgr, bg_bgr.reshape(1, 1, 3)).astype(np.uint8)
        side = int(max(bw, bh) * (1 + 2 * margin))
        cx, cy = x + bw // 2, y + bh // 2
        x0, y0 = cx - side // 2, cy - side // 2
        pad = side
        padded = cv2.copyMakeBorder(src, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=bg_bgr.tolist())
        crop = padded[y0 + pad : y0 + pad + side, x0 + pad : x0 + pad + side]
        out.append(cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA))
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="사진 파일 또는 폴더")
    ap.add_argument("--output", required=True)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--min-area", type=int, default=300)
    ap.add_argument("--max-area", type=int)
    ap.add_argument("--keep-neighbors", action="store_true", help="주변 콩을 지우지 않음")
    a = ap.parse_args(argv)

    src = Path(a.input)
    files = [src] if src.is_file() else sorted(p for p in src.iterdir() if p.suffix.lower() in IMG_EXTS)
    out_dir = Path(a.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    total = 0
    for f in files:
        img = cv2.imread(str(f))
        if img is None:
            print(f"건너뜀(읽기 실패): {f}")
            continue
        crops = crop_beans(
            img, a.size, mask_others=not a.keep_neighbors, min_area=a.min_area, max_area=a.max_area
        )
        for i, c in enumerate(crops):
            cv2.imwrite(str(out_dir / f"{f.stem}__{i:03d}.jpg"), c, [cv2.IMWRITE_JPEG_QUALITY, 95])
        print(f"{f.name}: {len(crops)}알")
        total += len(crops)
    print(f"합계 {total}알 -> {out_dir}")


if __name__ == "__main__":
    main()
