# bean-sorter

콩 선별기에 들어갈 Python 코드 및 모델링 프로젝트.
첫 목표: **백태 4등급 분류기**를 학습해 Raspberry Pi에서 추론하기.

| 클래스 | 폴더명 | 용도 |
|---|---|---|
| 최상품 | `premium` | 상품 출하 |
| 자주무늬병 | `purple_spot` | 간장 공장 납품 |
| 반쪽/깨진 콩 | `split` | 두부 공장 납품 |
| 완전 불량 | `reject` | 폐기 |

## 구조

```
configs/           # 학습 설정 (baektae.yaml)
src/bean_sorter/
  crop.py          # 사진 -> 콩 1알 크롭
  data.py          # 데이터셋, 그룹 단위 분할, 증강
  models.py        # timm 백본
  train.py         # 학습/평가
  export.py        # PyTorch -> ONNX (+ 출력 일치 검증)
  infer.py         # Pi용 추론 (torch 불필요) + 지연시간 벤치마크
tests/             # 합성 데이터 기반 파이프라인 테스트
data/raw/          # 원본 데이터 (git 제외)
models/            # 학습 결과 (.pt .onnx 는 git 제외)
docs/              # 문서 (docs/dataset-baektae.md: 데이터 수집 가이드)
```

## 설치 (PC, Windows + NVIDIA GPU)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
pip install -e .
pytest
```

GTX 10xx(Pascal)처럼 구형 GPU는 CUDA 12.6 빌드(`cu126`)를 사용한다.

## 사용법

```powershell
# 1) 사진에서 콩 1알씩 크롭 -> 사람이 클래스 폴더로 분류
python -m bean_sorter.crop --input photos --output data/raw/baektae/_unsorted

# 2) 학습 (결과: models/baektae/best.pt, report.json)
python -m bean_sorter.train --config configs/baektae.yaml

# 3) ONNX 변환 (models/baektae/model.onnx, model_meta.json)
python -m bean_sorter.export --checkpoint models/baektae/best.pt

# 4) 추론 / 속도 측정 (Pi에서는 requirements-pi.txt 만 설치)
python -m bean_sorter.infer --model models/baektae/model.onnx --image bean.jpg
python -m bean_sorter.infer --model models/baektae/model.onnx --bench 200
```

신뢰도가 `reject_threshold`보다 낮은 콩은 `uncertain`(판단 보류)으로 반환한다.
