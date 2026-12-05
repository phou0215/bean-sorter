# bean-sorter

콩 선별기에 들어갈 Python 코드 및 모델링 프로젝트.

## 구조

```
src/bean_sorter/   # 패키지 소스 (이미지 처리, 모델, 선별 로직)
tests/             # pytest 테스트
notebooks/         # 실험용 노트북
models/            # 학습된 모델 (git 제외 확장자: .pt .onnx 등)
data/raw/          # 원본 데이터 (git 제외)
data/processed/    # 전처리 결과
docs/              # 문서
```

## 시작하기

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
pytest
```
