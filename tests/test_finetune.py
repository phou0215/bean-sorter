"""파인튜닝(init/freeze/소량), 강한 증강, 강건성 평가, 진단 로직 확인."""

import numpy as np
import torch
from PIL import Image

from bean_sorter import augment
from bean_sorter.config import Config
from bean_sorter.data import build_transforms, limit_per_class, scan
from bean_sorter.metrics import diagnose
from bean_sorter.robust import evaluate
from bean_sorter.train import run
from synthetic import make_dataset


def _cfg(tmp_path, **kw) -> Config:
    base = dict(
        data_dir=str(tmp_path / "data"),
        output_dir=str(tmp_path / "out"),
        img_size=64,
        model="mobilenetv3_small_050",
        pretrained=False,
        epochs=3,
        batch_size=16,
        num_workers=0,
        device="cpu",
        val_frac=0.2,
        test_frac=0.2,
    )
    base.update(kw)
    return Config(**base)


def test_strong_aug_shape_and_finite():
    img = Image.new("RGB", (80, 80), (200, 190, 150))
    x = build_transforms(64, train=True, aug="strong")(img)
    assert x.shape == (3, 64, 64) and torch.isfinite(x).all()


def test_corruptions_keep_size_and_domain_shift_removes_black():
    im = Image.fromarray(np.zeros((40, 40, 3), np.uint8))  # 전부 검정
    for name, fn in augment.corruptions().items():
        out = im if fn is None else fn(im)
        assert out.size == (40, 40), name
    assert np.asarray(augment.gray_background(im)).min() == 128


def test_limit_per_class(tmp_path):
    make_dataset(tmp_path / "data", per_class=20)
    cfg = _cfg(tmp_path)
    lim = limit_per_class(scan(cfg.data_dir, cfg.classes), 5, seed=0)
    counts = np.bincount([y for _, y in lim])
    assert counts.tolist() == [5, 5, 5, 5]


def test_finetune_from_checkpoint_with_freeze_and_few_shot(tmp_path):
    make_dataset(tmp_path / "data")
    run(_cfg(tmp_path, output_dir=str(tmp_path / "base")))

    cfg = _cfg(
        tmp_path,
        output_dir=str(tmp_path / "ft"),
        init_checkpoint=str(tmp_path / "base" / "best.pt"),
        freeze_epochs=1,
        backbone_lr_mult=0.1,
        max_per_class=6,
        aug="strong",
        domain_shift=True,
    )
    report = run(cfg)
    assert (tmp_path / "ft" / "curves.png").exists()
    assert report["diagnosis"]


def test_robustness_table(tmp_path):
    make_dataset(tmp_path / "data")
    cfg = _cfg(tmp_path)
    run(cfg)
    res = evaluate(cfg, tmp_path / "out" / "best.pt", names=["clean", "domain_shift(all)", "blur_r2.0"])
    assert set(res) == {"clean", "domain_shift(all)", "blur_r2.0"}
    assert all(0.0 <= r["balanced_accuracy"] <= 1.0 for r in res.values())


def _h(i, tl, ta, vl, va):
    return {"epoch": i, "train_loss": tl, "train_acc": ta, "val_loss": vl, "val_acc": va, "val_bal_acc": va}


def test_diagnose_flags_overfit_and_underfit():
    over = [_h(i, 0.5 - i * 0.04, 0.80 + i * 0.02, 0.6, 0.70) for i in range(1, 8)]
    assert any("과적합" in s for s in diagnose(over))
    under = [_h(i, 1.2, 0.45, 1.25, 0.44) for i in range(1, 8)]
    assert any("과소적합" in s for s in diagnose(under))
    ok = [_h(i, 0.3, 0.93, 0.3, 0.92) for i in range(1, 8)]
    assert any("뚜렷한" in s for s in diagnose(ok))
