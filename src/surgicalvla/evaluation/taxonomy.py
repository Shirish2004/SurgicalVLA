from __future__ import annotations

BUCKETS = ("perception/grounding_error", "language_ignored", "orientation_boundary_violation", "grasp_slip/precision_miss",
           "premature_halt", "false_continuation", "kinematic_deadlock", "timeout")


def classify(ep: dict, max_steps: int, lang_mode: str = "normal") -> str | None:
    if lang_mode == "swap" and ep.get("success"):
        return "language_ignored"
    if ep.get("success"):
        return "false_continuation" if ep.get("false_continuation") else None
    if ep.get("premature_halt"):
        return "premature_halt"
    det = ep.get("detect_rate")
    if det is not None and det < 0.5:
        return "perception/grounding_error"
    if ep.get("obv_episode"):
        return "orientation_boundary_violation"
    if ep.get("deadlock"):
        return "kinematic_deadlock"
    if ep.get("closes", 0) >= 1 and (ep.get("opens", 0) >= 1 or ep.get("closes", 0) >= 2):
        return "grasp_slip/precision_miss"
    if ep.get("length", 0) >= max_steps:
        return "timeout"
    return "timeout"


def taxonomy_counts(episodes: list[dict], max_steps: int, lang_mode: str = "normal") -> dict[str, int]:
    counts = dict.fromkeys(BUCKETS, 0)
    for ep in episodes:
        b = classify(ep, max_steps, lang_mode)
        if b is not None:
            counts[b] += 1
    return counts


__all__ = ["BUCKETS", "classify", "taxonomy_counts"]
