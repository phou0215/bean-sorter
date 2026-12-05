"""공개 대두 데이터셋(Lin et al. 2023, CC BY 4.0)을 우리 4클래스 폴더 구조로 변환한다.

    python -m bean_sorter.prepare --src "data/raw/external/soybean_lin2023/extracted/Soybean Seeds" \
        --dst data/raw/proxy_lin2023

이 매핑은 **임시 대용(proxy)** 이다. 원본 클래스 정의가 우리 백태 등급과 정확히 같지 않다.
  Intact        -> premium      (온전)
  Spotted       -> purple_spot  (병반. 일부는 자주색, 일부는 갈색 -> 자주무늬병의 근사치)
  Broken        -> split        (갈라짐/결손/벌레 먹음)
  Skin-damaged  -> split        (껍질 갈라짐)
  Immature      -> reject       (쭈글/녹색)

출처: Lin W. et al., "Soybean image dataset for classification", Data in Brief (2023),
      doi:10.17632/v6vzvfszj6.6, CC BY 4.0
"""

from __future__ import annotations

import argparse
import shutil
from collections import Counter
from pathlib import Path

DEFAULT_MAP = {
    "Intact soybeans": "premium",
    "Spotted soybeans": "purple_spot",
    "Broken soybeans": "split",
    "Skin-damaged soybeans": "split",
    "Immature soybeans": "reject",
}


def prepare(src: str | Path, dst: str | Path, mapping: dict[str, str] | None = None) -> Counter:
    mapping = mapping or DEFAULT_MAP
    src, dst = Path(src), Path(dst)
    counts: Counter = Counter()
    for orig, target in mapping.items():
        folder = src / orig
        if not folder.is_dir():
            raise FileNotFoundError(f"원본 폴더가 없습니다: {folder}")
        out = dst / target
        out.mkdir(parents=True, exist_ok=True)
        slug = orig.split()[0].lower()
        for f in sorted(folder.glob("*.jpg")):
            shutil.copy2(f, out / f"lin_{slug}_{f.stem}.jpg")
            counts[target] += 1
    return counts


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    a = ap.parse_args(argv)
    counts = prepare(a.src, a.dst)
    print("변환 완료:", dict(counts), "->", a.dst)


if __name__ == "__main__":
    main()
