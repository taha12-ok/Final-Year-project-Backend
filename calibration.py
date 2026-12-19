"""
calibration.py — Confidence Gate (Temperature Scaling)
=======================================================
Problem jo ye solve karta hai:
  Purane models har cheez pe 100% confidence dete the — chahe image random
  photo ho. Ye overconfidence galat calibration ki wajah se hota hai.

Solution:
  1. Temperature scaling — logits ko ek learned temperature T se divide karke
     softmax lagate hain. T > 1 => probabilities flatten (zyada honest).
     T Kaggle notebook ke validation set pe tune hota hai aur
     temperature.json me save hota hai.
  2. Decision rules:
     - confidence >= LOW_CONFIDENCE_THRESHOLD  => normal result
     - confidence <  LOW_CONFIDENCE_THRESHOLD  => "inconclusive" flag,
       UI warning, aur report me extra note.

Ye file backend ke run_inference se call hoti hai.

IMPORTANT — current status (Dec 2026 audit):
  The Kaggle notebook learned T < 1 for all three models (fracture 0.47,
  brain 0.59, kidney 0.29). T < 1 SHARPENS confidence; it comes from training
  with label_smoothing=0.05, which makes the raw softmax under-confident on the
  validation set. Because sharpening makes out-of-domain images look even more
  certain, production applies a floor of T = 1.0 by default — which means the
  deployed confidence is the RAW softmax (no calibration).

  CALIBRATION_MODE env:
    "floor"   (default) T = max(1, learned)  → effectively uncalibrated today
    "learned" T = learned value (0.05–5)     → true temperature scaling
    "off"     T = 1.0
  The honest fix is to retrain without label smoothing (or keep it and use
  "learned") and report ECE before/after. Until then, do not call the
  confidence "calibrated".
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional

import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Per-model temperature file: temperature.json
# Format: {"fracture": {"temperature": 1.42}, "brain": {...}, "kidney": {...}}
TEMP_FILE = os.path.join(BASE_DIR, "temperature.json")

# Tumhari performance vs honesty ka balance:
# Is se neeche confidence => result "inconclusive" mark hoga.
LOW_CONFIDENCE_THRESHOLD = 60.0   # percent

_temp_cache: Optional[Dict[str, Any]] = None


def load_temperatures(force: bool = False) -> Dict[str, Any]:
    global _temp_cache
    if _temp_cache is not None and not force:
        return _temp_cache
    if os.path.exists(TEMP_FILE):
        try:
            with open(TEMP_FILE, "r") as f:
                _temp_cache = json.load(f)
        except Exception:
            _temp_cache = None
    return _temp_cache or {}


CALIBRATION_MODE = os.getenv("CALIBRATION_MODE", "floor").strip().lower()


def get_learned_temperature(model_type: str) -> float:
    """Temperature exactly as learned in the notebook (1.0 if missing)."""
    data = load_temperatures()
    entry = data.get(model_type) or {}
    try:
        return float(entry.get("temperature", 1.0))
    except (TypeError, ValueError):
        return 1.0


def get_temperature(model_type: str) -> float:
    """Temperature actually APPLIED at inference — see CALIBRATION_MODE above."""
    t = get_learned_temperature(model_type)
    if CALIBRATION_MODE == "off":
        return 1.0
    if CALIBRATION_MODE == "learned":
        return max(0.05, min(5.0, t))
    # "floor": never sharpen (T < 1 would make OOD images look more certain)
    return max(1.0, min(5.0, t))


def calibration_info(model_type: str) -> Dict[str, Any]:
    """What the API reports about calibration — honest about what was applied."""
    applied = get_temperature(model_type)
    learned = get_learned_temperature(model_type)
    return {
        "temperature": applied,
        "learned_temperature": learned,
        "mode": CALIBRATION_MODE,
        "calibrated": abs(applied - 1.0) > 1e-6,
    }


def calibrated_softmax(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Temperature-scaled softmax — numerically stable."""
    z = logits.astype(np.float64) / max(temperature, 1e-6)
    z -= z.max()
    e = np.exp(z)
    return e / e.sum()


def evaluate_confidence(confidence_percent: float) -> Dict[str, Any]:
    """
    Confidence ke hisab se verdict deta hai.
    Backend response me 'reliability' block ke roop me jata hai.
    """
    c = float(confidence_percent)
    if c >= LOW_CONFIDENCE_THRESHOLD:
        return {
            "status": "ok",
            "inconclusive": False,
            "message": "",
        }
    return {
        "status": "inconclusive",
        "inconclusive": True,
        "message": (
            "Model is not confident enough for a reliable screening result. "
            "Please try a clearer, properly-exposed scan image — "
            "and confirm with a qualified doctor regardless."
        ),
    }
