"""
scan_check.py — "Is this really the right kind of scan?" check, run BEFORE a result is shown
===========================================================================================
Each analyzer's own ResNet50 already computes a 2048-number description of the
image (the pooled last-conv features that also drive the CAM heatmap). A small
logistic-regression head on those features says what the image looks like:

    bone X-ray | brain MRI | kidney CT | chest X-ray | eye fundus | mammogram | skin/photo

and the analyzer only answers when the image looks like its own scan type.

Trained on ~1,650 images (plus ~500 correct scans from more hospitals for fracture
and kidney) and tested on ~980 held-out images (see docs/scan_check_report.md).
Weights: scan_check.npz (~0.2 MB). No extra model pass is needed, so it adds
almost no time or memory.

Decision (per analyzer, P = probability of "its own" scan type):
    P >= PASS_AT           -> passed
    reject_below <= P < PASS_AT -> passed with a warning (borderline, e.g. shoulder films)
    P <  reject_below      -> rejected   (0.1 fracture, 0.3 brain/kidney), with what the image looks like instead
"""
from __future__ import annotations

import os
from typing import Any, Dict, Optional

import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(BASE_DIR, "scan_check.npz")
ENABLED = os.getenv("SCAN_CHECK", "1") != "0"
PASS_AT = float(os.getenv("SCAN_CHECK_PASS_AT", "0.5"))
# Reject threshold per analyzer. Held-out brain and kidney scans score >= 0.5
# (except about 4% of one kidney source), so a stricter 0.3 costs little there.
# Bone X-rays keep the lenient 0.1 because shoulder films partly look like chest
# X-rays (see docs/scan_check_report.md).
_REJECT_DEFAULT = {"fracture": 0.1, "brain": 0.3, "kidney": 0.3}
_REJECT_ENV = os.getenv("SCAN_CHECK_REJECT_BELOW")


def reject_below(model_type: str) -> float:
    return float(_REJECT_ENV) if _REJECT_ENV else _REJECT_DEFAULT.get(model_type, 0.1)

OWN = {"fracture": "bone", "brain": "brain", "kidney": "kidney"}
NICE = {
    "bone": "a bone X-ray", "brain": "a brain MRI", "kidney": "a kidney CT scan",
    "chest": "a chest X-ray", "fundus": "an eye (retina) photo", "mammo": "a mammogram",
    "skin": "a skin / regular photo",
}
ANALYZER_FOR = {"bone": "Fracture Detection", "brain": "Brain Tumor", "kidney": "Kidney Disease"}

_W: Dict[str, Any] = {}


def _load() -> bool:
    if _W:
        return True
    if not (ENABLED and os.path.exists(PATH)):
        return False
    z = np.load(PATH, allow_pickle=False)
    _W["classes"] = [str(c) for c in z["classes"]]
    for m in OWN:
        _W[m] = (z[f"{m}__mu"], z[f"{m}__sd"], z[f"{m}__W"], z[f"{m}__b"])
    return True


def available() -> bool:
    try:
        return _load()
    except Exception as e:  # pragma: no cover
        print(f"[warn] scan_check load failed: {e}")
        return False


def probabilities(model_type: str, pooled: np.ndarray) -> Optional[Dict[str, float]]:
    """pooled: [2048] mean of the last conv map (same model the user picked)."""
    if not available() or model_type not in OWN:
        return None
    mu, sd, W, b = _W[model_type]
    z = (np.log1p(np.maximum(pooled.astype(np.float32), 0)) - mu) / sd
    s = W @ z + b
    s = s - s.max()
    p = np.exp(s) / np.exp(s).sum()
    return {c: float(v) for c, v in zip(_W["classes"], p)}


def check(model_type: str, pooled: np.ndarray, scan_name: str) -> Optional[Dict[str, Any]]:
    probs = probabilities(model_type, pooled)
    if probs is None:
        return None
    own = OWN[model_type]
    p_own = probs[own]
    looks_like = max(probs, key=probs.get)
    out = {"p_own": round(p_own, 4), "looks_like": looks_like, "status": "passed",
           "message": None, "warning": None}
    if p_own >= PASS_AT:
        return out
    hint = ""
    if looks_like in ANALYZER_FOR and looks_like != own:
        hint = f" Please use the {ANALYZER_FOR[looks_like]} analyzer instead."
    if p_own < reject_below(model_type):
        out["status"] = "rejected"
        out["message"] = (
            f"This image does not look like {NICE[own]} — it looks more like "
            f"{NICE[looks_like]}. The {scan_name} analyzer needs {NICE[own]}, "
            f"so no result was produced.{hint}"
        )
    else:
        out["status"] = "warned"
        out["warning"] = (
            f"Heads-up: this image only partly looks like {NICE[own]} "
            f"(it may be {NICE[looks_like]}). Treat the result with extra caution.{hint}"
        )
    return out
