"""
gate.py — Modality gate (is this a medical scan, and the right kind?)
====================================================================
Same logic that used to live inline in main.py's /predict, moved here so the
Kaggle evaluation notebook can measure exactly what production does.

run_gate(image, expected_modality, scan_name) returns:
  {"status": "rejected" | "warned" | "passed",
   "message": str | None,      # reason shown to the user when rejected
   "warning": str | None,      # wrong-modality heads-up (result still returned)
   "label": str | None,        # CNN label: xray | mri | ct | photo | other
   "score": float, "source": str}

Policy (documented for the report, item #73):
  - colourful photos and random noise  -> REJECTED
  - CNN confidently says photo/other   -> REJECTED (grayscale images exempt)
  - CNN confidently (>= 0.90) says a different scan type -> WARNED, not blocked
"""
from __future__ import annotations

import os
from typing import Any, Dict, Optional

import numpy as np
from PIL import Image

from modality import check_image
from scan_type_classifier import classify_scan_type, saturation_stats

PHOTO_REJECT_CONF = 0.65     # CNN photo/other confidence needed to reject
MISMATCH_WARN_CONF = 0.90    # CNN confidence needed to warn about wrong scan type
# Fully grayscale images are never rejected as photo/other while this is on.
# Turn off (GATE_GRAYSCALE_EXEMPT=0) after deploying the retrained gate, which
# learned chest X-rays / mammograms as "other" (see evaluation notebook, #66).
GRAYSCALE_EXEMPT = os.getenv("GATE_GRAYSCALE_EXEMPT", "1") != "0"


def _laplacian_energy(image: Image.Image) -> float:
    a = np.asarray(image.convert("L").resize((256, 256)), dtype=np.float32) / 255.0
    return float(np.abs(
        4 * a[1:-1, 1:-1] - a[:-2, 1:-1] - a[2:, 1:-1] - a[1:-1, :-2] - a[1:-1, 2:]
    ).mean())


def run_gate(image: Image.Image, expected_modality: Optional[str], scan_name: str = "",
             use_cnn: bool = True) -> Dict[str, Any]:
    """use_cnn=False: only the colour-photo / noise guard runs (the scan-type
    decision is then made by scan_check.py on the analyzer's own features)."""
    image = image.convert("RGB")
    scan_cls = classify_scan_type(image)
    s_stats = saturation_stats(image)
    lap_energy = _laplacian_energy(image)

    # 1) Colour photo guard. Coloured medical overlays (e.g. glioma MRI) have a
    #    small coloured area; real photos have bright colour spread everywhere.
    colored_noise = False
    if s_stats["mean_sat"] >= 0.15 and s_stats["gray_ratio"] < 0.20 and lap_energy > 0.05:
        rgb = np.asarray(image.resize((256, 256)), dtype=np.float32) / 255.0
        sat = (rgb.max(-1) - rgb.min(-1)) / (rgb.max(-1) + 1e-6)
        mask = sat >= 0.15
        bright_colored = float(rgb[..., 0][mask].mean() + rgb[..., 1][mask].mean()
                               + rgb[..., 2][mask].mean()) / 3 if mask.any() else 0.0
        if bright_colored > 0.30:
            colored_noise = True
    # 2) High-frequency speckle (random noise): scans ~0.02-0.11, noise ~0.43
    speckle_noise = lap_energy > 0.20
    if colored_noise or speckle_noise:
        return {
            "status": "rejected",
            "message": (
                "This looks like a regular color photo, not a medical scan. "
                "Please upload a grayscale X-ray, MRI, or CT image."
                if colored_noise else
                "This image looks like noise, not a medical scan. "
                "Please upload a clear X-ray, MRI, or CT image."
            ),
            "warning": None, "label": scan_cls.get("label"),
            "score": 0.0, "source": "color_noise_guard",
        }

    if not use_cnn:
        return {"status": "passed", "message": None, "warning": None, "label": None,
                "score": 1.0, "source": "color_noise_guard"}

    if scan_cls.get("available"):
        label = scan_cls["label"]
        conf = float(scan_cls["confidence"])
        # Only CONFIDENT photo/other is rejected. Fully grayscale images are
        # exempt (white-background X-rays confused the CNN in the MURA eval).
        is_grayscale_img = GRAYSCALE_EXEMPT and s_stats["mean_sat"] < 0.05
        if label in ("photo", "other") and conf >= PHOTO_REJECT_CONF and not is_grayscale_img:
            return {
                "status": "rejected",
                "message": ("This image does not look like a medical scan. "
                            "Please upload an X-ray, MRI, or CT scan image."),
                "warning": None, "label": label,
                "score": conf, "source": "cnn_classifier",
            }
        warning = None
        if expected_modality and label != expected_modality and conf >= MISMATCH_WARN_CONF:
            warning = (
                f"Heads-up: this image looks like a {label.upper()}, but the "
                f"{scan_name} analyzer was selected. Result may be unreliable "
                f"— consider switching to the correct analyzer."
            )
        return {
            "status": "warned" if warning else "passed",
            "message": None, "warning": warning, "label": label,
            "score": round(conf, 4), "source": "cnn_classifier",
        }

    # Fallback: old logistic-regression heuristic gate (only if CNN weights missing)
    g = check_image(image)
    if not g["passed"]:
        return {"status": "rejected", "message": g["reason"], "warning": None, "label": None,
                "score": g["score"], "source": g["source"]}
    return {"status": "passed", "message": None, "warning": None, "label": None,
            "score": g["score"], "source": g["source"]}
