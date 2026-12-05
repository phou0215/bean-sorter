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
