"""추론 (Raspberry Pi 용). torch 없이 onnxruntime + numpy + Pillow 만 사용한다.

    python -m bean_sorter.infer --model models/baektae/model.onnx --image bean.jpg
    python -m bean_sorter.infer --model models/baektae/model.onnx --bench 200
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

UNCERTAIN = "uncertain"


class BeanClassifier:
    def __init__(
        self,
        model_path: str | Path,
        meta_path: str | Path | None = None,
        threshold: float = 0.7,
        num_threads: int | None = None,
    ):
        import onnxruntime as ort

        model_path = Path(model_path)
        meta = json.loads(Path(meta_path or model_path.with_name("model_meta.json")).read_text(encoding="utf-8"))
        self.classes: list[str] = meta["classes"]
        self.size: int = meta["img_size"]
        self.mean = np.array(meta["mean"], dtype=np.float32).reshape(3, 1, 1)
        self.std = np.array(meta["std"], dtype=np.float32).reshape(3, 1, 1)
        self.threshold = threshold

        opts = ort.SessionOptions()
        if num_threads:
            opts.intra_op_num_threads = num_threads
        self.session = ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])

    def preprocess(self, img) -> np.ndarray:
        """PIL 이미지 또는 RGB uint8 ndarray(HxWx3) -> 정규화된 CHW float32.

        OpenCV(BGR)로 읽었다면 호출 전에 RGB로 변환해야 한다 (img[:, :, ::-1]).
        학습 때와 같은 리사이즈(PIL bilinear)를 써서 결과가 일치한다.
        """
        if not isinstance(img, Image.Image):
            img = Image.fromarray(np.asarray(img, dtype=np.uint8))
        img = img.convert("RGB").resize((self.size, self.size), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0
        return (arr - self.mean) / self.std

    def predict_batch(self, imgs: list) -> list[dict]:
        batch = np.stack([self.preprocess(i) for i in imgs]).astype(np.float32)
        logits = self.session.run(None, {"image": batch})[0]
        e = np.exp(logits - logits.max(1, keepdims=True))
        probs = e / e.sum(1, keepdims=True)
        out = []
        for p in probs:
            top = int(p.argmax())
            conf = float(p[top])
            out.append(
                {
                    "label": self.classes[top] if conf >= self.threshold else UNCERTAIN,
                    "top_label": self.classes[top],
                    "confidence": conf,
                    "probs": {c: float(v) for c, v in zip(self.classes, p)},
                }
            )
        return out

    def predict(self, img) -> dict:
        return self.predict_batch([img])[0]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/baektae/model.onnx")
    ap.add_argument("--image")
    ap.add_argument("--bench", type=int, help="랜덤 입력으로 N회 추론해 지연시간 측정")
    ap.add_argument("--threshold", type=float, default=0.7)
    ap.add_argument("--threads", type=int)
    a = ap.parse_args(argv)

    clf = BeanClassifier(a.model, threshold=a.threshold, num_threads=a.threads)
    if a.image:
        print(json.dumps(clf.predict(Image.open(a.image)), indent=2, ensure_ascii=False))
    if a.bench:
        img = np.random.randint(0, 255, (clf.size, clf.size, 3), dtype=np.uint8)
        for _ in range(10):  # warm-up
            clf.predict(img)
        ts = []
        for _ in range(a.bench):
            t = time.perf_counter()
            clf.predict(img)
            ts.append((time.perf_counter() - t) * 1000)
        ts = np.array(ts)
        print(
            f"batch=1 latency ms: mean={ts.mean():.1f} p50={np.percentile(ts, 50):.1f} "
            f"p95={np.percentile(ts, 95):.1f} max={ts.max():.1f}  ({1000 / ts.mean():.1f} beans/s)"
        )


if __name__ == "__main__":
    main()
