"""학습 스크립트.

    python -m bean_sorter.train --config configs/proxy_lin2023.yaml

파인튜닝 예 (이전 학습 결과에서 이어서, 처음 3epoch 은 head 만, 백본은 낮은 lr):
    python -m bean_sorter.train --config configs/finetune.yaml --init-checkpoint models/x/best.pt
"""

from __future__ import annotations

import argparse
import gc
import json
import random
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .augment import domain_shift
from .config import Config, load_config
from .data import (
    MEAN,
    STD,
    BeanDataset,
    build_transforms,
    class_weights,
    limit_per_class,
    scan,
    split_samples,
)
from .metrics import diagnose, format_report, plot_history, summarize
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


def load_init(model: nn.Module, path: str | Path) -> None:
    """이전 체크포인트에서 가중치를 불러온다. 모양이 다른 층(예: 클래스 수가 다른 head)은 건너뛴다."""
    sd = torch.load(path, map_location="cpu", weights_only=True)["state_dict"]
    own = model.state_dict()
    ok = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
    skipped = [k for k in sd if k not in ok]
    model.load_state_dict(ok, strict=False)
    print(f"init 체크포인트 로드: {len(ok)}개 텐서 적용, {len(skipped)}개 건너뜀 ({path})")


def set_backbone_frozen(model: nn.Module, frozen: bool) -> None:
    head = model.get_classifier()
    head_ids = {id(p) for p in head.parameters()}
    for p in model.parameters():
        p.requires_grad = (id(p) in head_ids) or not frozen


def build_optimizer(model: nn.Module, cfg: Config) -> torch.optim.Optimizer:
    head = model.get_classifier()
    head_ids = {id(p) for p in head.parameters()}
    backbone = [p for p in model.parameters() if id(p) not in head_ids]
    return torch.optim.AdamW(
        [
            {"params": backbone, "lr": cfg.lr * cfg.backbone_lr_mult},
            {"params": list(head.parameters()), "lr": cfg.lr},
        ],
        weight_decay=cfg.weight_decay,
    )


def set_train_mode(model: nn.Module, frozen: bool) -> None:
    """frozen 이면 백본은 eval 모드로 둬서 BatchNorm 통계가 소량 데이터에 오염되지 않게 한다."""
    model.train()
    if frozen:
        head_mods = {id(m) for m in model.get_classifier().modules()}
        for m in model.modules():
            if id(m) not in head_mods:
                m.eval()


def run(cfg: Config) -> dict:
    set_seed(cfg.seed)
    device = pick_device(cfg.device)
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    samples = scan(cfg.data_dir, cfg.classes)
    if not samples:
        raise RuntimeError(f"이미지가 없습니다: {cfg.data_dir}")
    splits = split_samples(samples, cfg.val_frac, cfg.test_frac, cfg.seed)
    if cfg.max_per_class:
        splits["train"] = limit_per_class(splits["train"], cfg.max_per_class, cfg.seed)
    for name, items in splits.items():
        cnt = Counter(y for _, y in items)
        print(f"[{name}] {len(items)}장  " + "  ".join(f"{c}={cnt.get(i, 0)}" for i, c in enumerate(cfg.classes)))
    if not splits["train"] or not splits["val"]:
        raise RuntimeError("train/val 이 비었습니다. 데이터를 더 모으거나 분할 비율을 조정하세요.")

    pre = domain_shift if cfg.domain_shift else None
    pin = device.type == "cuda"
    loaders = {
        split: DataLoader(
            BeanDataset(items, build_transforms(cfg.img_size, train=(split == "train"), aug=cfg.aug), pre),
            batch_size=cfg.batch_size,
            shuffle=(split == "train"),
            # Windows 는 워커마다 공유 메모리를 잡아서 로더가 많으면 페이징 파일 부족(오류 1455)이 난다.
            # 학습 로더만 워커를 유지하고, val/test 는 워커 수를 줄여 매번 새로 띄운다.
            num_workers=cfg.num_workers if split == "train" else min(2, cfg.num_workers),
            pin_memory=pin,
            persistent_workers=(split == "train" and cfg.num_workers > 0),
        )
        for split, items in splits.items()
        if items
    }

    model = create_model(cfg.model, len(cfg.classes), cfg.pretrained, cfg.drop_rate, cfg.drop_path_rate)
    if cfg.init_checkpoint:
        load_init(model, cfg.init_checkpoint)
    model.to(device)

    weights = torch.tensor(class_weights(splits["train"], len(cfg.classes)), dtype=torch.float32)
    criterion = nn.CrossEntropyLoss(weight=weights.to(device), label_smoothing=cfg.label_smoothing)
    optimizer = build_optimizer(model, cfg)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    ckpt_path = out_dir / "best.pt"
    best, bad, history = -1.0, 0, []
    for epoch in range(1, cfg.epochs + 1):
        frozen = epoch <= cfg.freeze_epochs
        set_backbone_frozen(model, frozen)
        set_train_mode(model, frozen)

        total, correct, n = 0.0, 0, 0
        for x, y in loaders["train"]:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            n += len(y)
        scheduler.step()

        probs, targets = predict_probs(model, loaders["val"], device)
        val = summarize(probs, targets, cfg.classes, cfg.reject_threshold)
        val_loss = float(-np.log(probs[np.arange(len(targets)), targets] + 1e-9).mean())
        history.append(
            {
                "epoch": epoch,
                "train_loss": total / n,
                "train_acc": correct / n,
                "val_loss": val_loss,
                "val_acc": val["accuracy"],
                "val_bal_acc": val["balanced_accuracy"],
                "frozen": frozen,
            }
        )

        mark = ""
        if val["balanced_accuracy"] > best:
            best, bad = val["balanced_accuracy"], 0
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
        else:
            bad += 1
        print(
            f"epoch {epoch:>3}/{cfg.epochs}{' [head only]' if frozen else ''}  "
            f"loss={total / n:.4f} train_acc={correct / n:.3f}  "
            f"val_loss={val_loss:.4f} val_acc={val['accuracy']:.3f} val_bal={val['balanced_accuracy']:.3f}{mark}"
        )
        if bad >= cfg.patience and not frozen:
            print(f"조기 종료: {cfg.patience}epoch 동안 val 개선 없음")
            break

    # 최고 성능 체크포인트로 val/test 최종 평가 (학습 로더 워커는 먼저 정리)
    del loaders["train"]
    gc.collect()
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["state_dict"])
    report: dict = {"best_epoch": ckpt["epoch"]}
    for split in ("val", "test"):
        if split in loaders:
            probs, targets = predict_probs(model, loaders[split], device)
            report[split] = summarize(probs, targets, cfg.classes, cfg.reject_threshold)
            print(f"\n=== {split} ===\n" + format_report(report[split], cfg.classes))
    report["diagnosis"] = diagnose(history)
    print("\n=== 진단 ===\n" + "\n".join(f"- {s}" for s in report["diagnosis"]))

    (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "classes.json").write_text(json.dumps(cfg.classes, ensure_ascii=False), encoding="utf-8")
    (out_dir / "config_used.json").write_text(json.dumps(asdict(cfg), indent=2, ensure_ascii=False), encoding="utf-8")
    plot_history(history, out_dir / "curves.png")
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
    ap.add_argument("--lr", type=float)
    ap.add_argument("--aug", choices=["standard", "strong"])
    ap.add_argument("--init-checkpoint")
    ap.add_argument("--freeze-epochs", type=int)
    ap.add_argument("--backbone-lr-mult", type=float)
    ap.add_argument("--max-per-class", type=int)
    ap.add_argument("--domain-shift", action="store_true", default=None)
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
        lr=a.lr,
        aug=a.aug,
        init_checkpoint=a.init_checkpoint,
        freeze_epochs=a.freeze_epochs,
        backbone_lr_mult=a.backbone_lr_mult,
        max_per_class=a.max_per_class,
        domain_shift=a.domain_shift,
        pretrained=False if a.no_pretrained else None,
    )
    run(cfg)


if __name__ == "__main__":
    main()
