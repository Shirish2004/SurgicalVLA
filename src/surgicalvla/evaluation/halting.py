from __future__ import annotations

import numpy as np


def halting_metrics(p_done: np.ndarray, success_step: int | None, length: int, threshold: float = 0.5,
                    halted: np.ndarray | None = None) -> dict:
    p = np.asarray(p_done, dtype=float)[: max(length, 0) + 1]
    fired = p > threshold if halted is None else np.asarray(halted, dtype=bool)[: len(p)]
    pre = fired[: success_step] if success_step is not None else fired[:length]
    post = fired[success_step:] if success_step is not None else np.zeros(0, bool)
    return {
        "premature_halt": bool(pre.any()) if success_step is not None else bool(fired.any()),
        "first_halt_step": int(np.argmax(fired)) if fired.any() else None,
        "post_success_steps": int(len(post)),
        "false_continuation": bool(len(post) > 0 and not post.all()),
        "p_done_at_success": float(p[success_step]) if success_step is not None and success_step < len(p) else None,
        "p_done_mean_pre": float(p[: success_step or length].mean()) if (success_step or length) else None,
    }


def subgoal_prf(pred_next: np.ndarray, true_next: np.ndarray, threshold: float = 0.5) -> dict:
    yp = np.asarray(pred_next, dtype=float) > threshold
    yt = np.asarray(true_next, dtype=bool)
    tp, fp, fn = int((yp & yt).sum()), int((yp & ~yt).sum()), int((~yp & yt).sum())
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if tp and prec + rec else 0.0
    return {"precision": prec, "recall": rec, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


__all__ = ["halting_metrics", "subgoal_prf"]
