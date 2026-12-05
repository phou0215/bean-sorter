"""체크포인트(best.pt) -> ONNX 변환 + 원본과 출력 일치 검증.

    python -m bean_sorter.export --checkpoint models/baektae/best.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .models import create_model


def export(checkpoint: str | Path, out_dir: str | Path | None = None, opset: int = 17) -> Path:
    import onnx
    import onnxruntime as ort

    checkpoint = Path(checkpoint)
    out_dir = Path(out_dir) if out_dir else checkpoint.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    classes, size = ckpt["classes"], ckpt["img_size"]
    model = create_model(ckpt["model"], len(classes), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    onnx_path = out_dir / "model.onnx"
    dummy = torch.randn(1, 3, size, size)
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=opset,
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(onnx_path)))

    # PyTorch 와 ONNX Runtime 출력 비교
    x = torch.randn(4, 3, size, size)
    with torch.no_grad():
        ref = model(x).numpy()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    got = sess.run(None, {"image": x.numpy()})[0]
    diff = float(np.abs(ref - got).max())
    if diff > 1e-3:
        raise RuntimeError(f"ONNX 출력이 원본과 다릅니다 (max abs diff={diff:.2e})")

    meta = {"classes": classes, "img_size": size, "mean": ckpt["mean"], "std": ckpt["std"]}
    (out_dir / "model_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"ONNX 저장: {onnx_path}  (max abs diff={diff:.2e}, {onnx_path.stat().st_size / 1e6:.1f} MB)")
    return onnx_path


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="models/baektae/best.pt")
    ap.add_argument("--out-dir")
    a = ap.parse_args(argv)
    export(a.checkpoint, a.out_dir)


if __name__ == "__main__":
    main()
