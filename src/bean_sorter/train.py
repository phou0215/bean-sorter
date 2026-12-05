"""학습 스크립트.

    python -m bean_sorter.train --config configs/baektae.yaml
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .config import Config, load_config
from .data import (
    MEAN,
    STD,
    BeanDataset,
    build_transforms,
    class_weights,
    scan,
    split_samples,
)
from .metrics import format_report, summarize
from .models import create_model


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


@torch.no_grad()
def predict_probs(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs, targets = [], []
    for x, y in loader:
        probs.append(torch.softmax(model(x.to(device)), 1).cpu().numpy())
        targets.append(y.numpy())
    return np.concatenate(probs), np.concatenate(targets)


def run(cfg: Config) -> dict:
    set_seed(cfg.seed)
    device = pick_device(cfg.device)
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    samples = scan(cfg.data_dir, cfg.classes)
    if not samples:
        raise RuntimeError(f"이미지가 없습니다: {cfg.data_dir}")
    splits = split_samples(samples, cfg.val_frac, cfg.test_frac, cfg.seed)
    for name, items in splits.items():
        cnt = Counter(y for _, y in items)
        print(f"[{name}] {len(items)}장  " + "  ".join(f"{c}={cnt.get(i, 0)}" for i, c in enumerate(cfg.classes)))
    if not splits["train"] or not splits["val"]:
        raise RuntimeError("train/val 이 비었습니다. 데이터를 더 모으거나 분할 비율을 조정하세요.")

    pin = device.type == "cuda"
    loaders = {
        split: DataLoader(
            BeanDataset(items, build_transforms(cfg.img_size, train=(split == "train"))),
            batch_size=cfg.batch_size,
            shuffle=(split == "train"),
            num_workers=cfg.num_workers,
            pin_memory=pin,
            persistent_workers=cfg.num_workers > 0,
        )
        for split, items in splits.items()
        if items
    }

    model = create_model(cfg.model, len(cfg.classes), cfg.pretrained).to(device)
    weights = torch.tensor(class_weights(splits["train"], len(cfg.classes)), dtype=torch.float32)
    criterion = nn.CrossEntropyLoss(weight=weights.to(device), label_smoothing=cfg.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    ckpt_path = out_dir / "best.pt"
    best, history = -1.0, []
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total, n = 0.0, 0
        for x, y in loaders["train"]:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(y)
            n += len(y)
        scheduler.step()

        probs, targets = predict_probs(model, loaders["val"], device)
        val = summarize(probs, targets, cfg.classes, cfg.reject_threshold)
        history.append(
            {"epoch": epoch, "train_loss": total / n, "val_acc": val["accuracy"], "val_bal_acc": val["balanced_accuracy"]}
        )
        mark = ""
        if val["balanced_accuracy"] > best:
            best = val["balanced_accuracy"]
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "model": cfg.model,
                    "classes": cfg.classes,
                    "img_size": cfg.img_size,
                    "mean": list(MEAN),
                    "std": list(STD),
                    "epoch": epoch,
                },
                ckpt_path,
            )
            mark = "  * best"
        print(
            f"epoch {epoch:>3}/{cfg.epochs}  loss={total / n:.4f}  "
            f"val_acc={val['accuracy']:.3f}  val_bal_acc={val['balanced_accuracy']:.3f}{mark}"
        )

    # 최고 성능 체크포인트로 val/test 최종 평가
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["state_dict"])
    report: dict = {"best_epoch": ckpt["epoch"]}
    for split in ("val", "test"):
        if split in loaders:
            probs, targets = predict_probs(model, loaders[split], device)
            report[split] = summarize(probs, targets, cfg.classes, cfg.reject_threshold)
            print(f"\n=== {split} ===\n" + format_report(report[split], cfg.classes))

    (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "classes.json").write_text(json.dumps(cfg.classes, ensure_ascii=False), encoding="utf-8")
    print(f"\n저장: {out_dir}")
    return report


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="콩 등급 분류기 학습")
    ap.add_argument("--config", default="configs/baektae.yaml")
    ap.add_argument("--data-dir")
    ap.add_argument("--output-dir")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--model")
    ap.add_argument("--device")
    ap.add_argument("--num-workers", type=int)
    ap.add_argument("--no-pretrained", action="store_true")
    a = ap.parse_args(argv)
    cfg = load_config(
        a.config,
        data_dir=a.data_dir,
        output_dir=a.output_dir,
        epochs=a.epochs,
        batch_size=a.batch_size,
        model=a.model,
        device=a.device,
        num_workers=a.num_workers,
        pretrained=False if a.no_pretrained else None,
    )
    run(cfg)


if __name__ == "__main__":
    main()
