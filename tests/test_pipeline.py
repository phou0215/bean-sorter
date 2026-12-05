"""합성 데이터로 학습 -> 평가 -> ONNX -> 추론 -> 크롭 전 과정을 확인한다."""

import json

import numpy as np
from PIL import Image

from bean_sorter.config import Config
from bean_sorter.crop import crop_beans
from bean_sorter.data import group_key, scan, split_samples
from bean_sorter.export import export
from bean_sorter.infer import UNCERTAIN, BeanClassifier
from bean_sorter.train import run
from synthetic import make_dataset, make_photo


def _cfg(tmp_path) -> Config:
    return Config(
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


def test_split_is_grouped_and_disjoint(tmp_path):
    make_dataset(tmp_path / "data", per_class=20)
    cfg = _cfg(tmp_path)
    sp = split_samples(scan(cfg.data_dir, cfg.classes), 0.2, 0.2, seed=1)
    keys = {k: {(y, group_key(p)) for p, y in v} for k, v in sp.items()}
    assert not (keys["train"] & keys["val"]) and not (keys["train"] & keys["test"])
    assert not (keys["val"] & keys["test"])
    assert all(sp[k] for k in sp)


def test_train_export_infer(tmp_path):
    make_dataset(tmp_path / "data")
    cfg = _cfg(tmp_path)
    report = run(cfg)
    out = tmp_path / "out"
    for f in ("best.pt", "report.json", "history.json", "classes.json"):
        assert (out / f).exists()
    assert report["test"]["accuracy"] >= 0.0

    onnx_path = export(out / "best.pt")
    meta = json.loads((out / "model_meta.json").read_text(encoding="utf-8"))
    assert meta["classes"] == cfg.classes

    clf = BeanClassifier(onnx_path, threshold=0.0)
    res = clf.predict(Image.new("RGB", (100, 100), (200, 210, 220)))
    assert res["label"] in cfg.classes
    assert abs(sum(res["probs"].values()) - 1.0) < 1e-4

    strict = BeanClassifier(onnx_path, threshold=1.01)  # 어떤 신뢰도도 통과 못 함
    assert strict.predict(np.zeros((64, 64, 3), np.uint8))["label"] == UNCERTAIN


def test_crop_finds_each_bean():
    crops = crop_beans(make_photo(5), size=96)
    assert len(crops) == 5
    assert all(c.shape == (96, 96, 3) for c in crops)
