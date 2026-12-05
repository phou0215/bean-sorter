"""평가 지표: 혼동행렬, 클래스별 재현율/정밀도, 판단 보류(reject) 효과."""

from __future__ import annotations

import numpy as np


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n: int) -> np.ndarray:
    cm = np.zeros((n, n), dtype=int)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def summarize(
    probs: np.ndarray, targets: np.ndarray, classes: list[str], threshold: float
) -> dict:
    n = len(classes)
    pred = probs.argmax(1)
    conf = probs.max(1)
    cm = confusion_matrix(targets, pred, n)
    support = cm.sum(1)
    pred_count = cm.sum(0)
    diag = np.diag(cm)
    recall = np.divide(diag, support, out=np.zeros(n), where=support > 0)
    precision = np.divide(diag, pred_count, out=np.zeros(n), where=pred_count > 0)
    present = support > 0

    accepted = conf >= threshold
    acc_on_accepted = (
        float((pred[accepted] == targets[accepted]).mean()) if accepted.any() else 0.0
    )
    return {
        "accuracy": float((pred == targets).mean()),
        "balanced_accuracy": float(recall[present].mean()) if present.any() else 0.0,
        "confusion_matrix": cm.tolist(),
        "per_class": {
            c: {
                "recall": float(recall[i]),
                "precision": float(precision[i]),
                "support": int(support[i]),
            }
            for i, c in enumerate(classes)
        },
        "with_reject": {
            "threshold": threshold,
            "coverage": float(accepted.mean()),
            "accuracy_on_accepted": acc_on_accepted,
            "rejected": int((~accepted).sum()),
        },
    }


def diagnose(history: list[dict]) -> list[str]:
    """학습 곡선으로 과적합/과소적합 징후를 점검하고 조치 힌트를 돌려준다.

    train_acc 는 증강+드롭아웃이 켜진 상태에서 측정되므로 실제보다 낮게 나온다.
    그래서 격차 기준은 보수적으로 잡았고, 확정이 아닌 '징후'로만 읽어야 한다.
    """
    if len(history) < 3:
        return ["epoch 수가 적어 진단하지 않음"]
    last = history[-3:]
    tr = float(np.mean([h["train_acc"] for h in last]))
    va = float(np.mean([h["val_acc"] for h in last]))
    best = max(history, key=lambda h: h["val_bal_acc"])
    notes = [f"최근 3epoch 평균: train_acc={tr:.3f} val_acc={va:.3f} (격차 {tr - va:+.3f})"]

    if tr < 0.80 and va < 0.80:
        notes.append(
            "과소적합 징후: train/val 모두 낮음 -> epoch 늘리기, lr 조정, 더 큰 모델(예: efficientnet_b0), "
            "증강을 standard 로 약화, 라벨 노이즈 점검"
        )
    if tr - va > 0.10:
        notes.append(
            "과적합 징후: train 이 val 보다 크게 높음 -> aug: strong, drop_rate↑, 데이터 추가, "
            "backbone_lr_mult↓ / freeze_epochs↑, 더 작은 모델"
        )
    vl = [h["val_loss"] for h in history]
    if len(vl) >= 6 and min(vl) < vl[-1] - 0.05 and history[-1]["train_loss"] < history[len(vl) // 2]["train_loss"]:
        notes.append(
            f"val_loss 가 {vl.index(min(vl)) + 1}epoch 이후 다시 상승 -> 과적합 시작. best epoch({best['epoch']}) 체크포인트 사용"
        )
    if len(notes) == 1:
        notes.append("뚜렷한 과적합/과소적합 징후 없음")
    return notes


def plot_history(history: list[dict], path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot(ep, [h["train_loss"] for h in history], label="train")
    ax[0].plot(ep, [h["val_loss"] for h in history], label="val")
    ax[0].set(title="loss", xlabel="epoch")
    ax[0].legend()
    ax[1].plot(ep, [h["train_acc"] for h in history], label="train (augmented)")
    ax[1].plot(ep, [h["val_acc"] for h in history], label="val")
    ax[1].plot(ep, [h["val_bal_acc"] for h in history], label="val balanced")
    ax[1].set(title="accuracy", xlabel="epoch", ylim=(0, 1.02))
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def format_report(summary: dict, classes: list[str]) -> str:
    cm = np.array(summary["confusion_matrix"])
    w = max(len(c) for c in classes) + 2
    lines = [
        f"accuracy={summary['accuracy']:.3f}  balanced_acc={summary['balanced_accuracy']:.3f}",
        "confusion (행=정답, 열=예측)",
        " " * w + "".join(f"{c[:w - 1]:>{w}}" for c in classes),
    ]
    for i, c in enumerate(classes):
        lines.append(f"{c:<{w}}" + "".join(f"{v:>{w}}" for v in cm[i]))
    for c, m in summary["per_class"].items():
        lines.append(
            f"  {c:<{w}} recall={m['recall']:.3f} precision={m['precision']:.3f} n={m['support']}"
        )
    r = summary["with_reject"]
    lines.append(
        f"reject(thr={r['threshold']}): coverage={r['coverage']:.3f} "
        f"acc_on_accepted={r['accuracy_on_accepted']:.3f} rejected={r['rejected']}"
    )
    return "\n".join(lines)
