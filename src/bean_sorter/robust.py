"""촬영 조건 변화(밝기, 색온도, 블러, 노이즈, 배경 등)에 대한 강건성 평가.

    python -m bean_sorter.robust --config configs/proxy_lin2023.yaml --checkpoint models/proxy_lin2023/best.pt

test 분할 이미지에 왜곡을 가해 균형정확도가 얼마나 떨어지는지 표로 보여준다.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .augment import corruptions
from .config import load_config
from .data import BeanDataset, build_transforms, scan, split_samples
from .metrics import summarize
from .models import create_model
from .train import pick_device, predict_probs


def evaluate(cfg, checkpoint: str | Path, names: list[str] | None = None) -> dict:
    device = pick_device(cfg.device)
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = create_model(ckpt["model"], len(ckpt["classes"]), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()

    splits = split_samples(scan(cfg.data_dir, ckpt["classes"]), cfg.val_frac, cfg.test_frac, cfg.seed)
    test = splits["test"]
    tf = build_transforms(ckpt["img_size"], train=False)

    results: dict = {}
    for name, fn in corruptions().items():
        if names and name not in names:
            continue
        loader = DataLoader(
            BeanDataset(test, tf, fn), batch_size=cfg.batch_size, num_workers=min(2, cfg.num_workers)
        )
        probs, targets = predict_probs(model, loader, device)
        s = summarize(probs, targets, ckpt["classes"], cfg.reject_threshold)
        results[name] = {"accuracy": s["accuracy"], "balanced_accuracy": s["balanced_accuracy"]}
    return results


def format_table(results: dict) -> str:
    base = results.get("clean", {}).get("balanced_accuracy")
    lines = [f"{'corruption':<22}{'bal_acc':>9}{'drop':>9}"]
    for name, r in results.items():
        drop = "" if base is None or name == "clean" else f"{r['balanced_accuracy'] - base:+.3f}"
        lines.append(f"{name:<22}{r['balanced_accuracy']:>9.3f}{drop:>9}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--num-workers", type=int)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, num_workers=a.num_workers)
    res = evaluate(cfg, a.checkpoint)
    print(format_table(res))
    out = Path(a.out) if a.out else Path(a.checkpoint).with_name("robustness.json")
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"저장: {out}")


if __name__ == "__main__":
    main()
