import numpy as np
from PIL import Image

from gate import run_gate


def test_noise_rejected():
    rng = np.random.default_rng(3)
    img = Image.fromarray(rng.integers(0, 255, (256, 256, 3), dtype=np.uint8), "RGB")
    g = run_gate(img, "xray", "X-ray")
    assert g["status"] == "rejected" and g["source"] == "color_noise_guard"


def test_colourful_photo_rejected():
    yy, xx = np.mgrid[0:256, 0:256] / 255.0
    rgb = np.stack([0.9 * xx + 0.1, 0.8 * yy + 0.1, 0.6 * (1 - xx) + 0.2], -1)
    rgb += np.random.default_rng(4).normal(0, 0.08, rgb.shape)
    img = Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8), "RGB")
    assert run_gate(img, "xray", "X-ray")["status"] == "rejected"


def test_result_shape():
    yy, xx = np.mgrid[0:256, 0:256]
    blob = np.exp(-(((xx - 128) / 50.0) ** 2 + ((yy - 128) / 90.0) ** 2))
    img = Image.fromarray((blob * 220).astype(np.uint8), "L")
    g = run_gate(img, "xray", "X-ray")
    assert g["status"] in ("passed", "warned", "rejected")
    assert {"status", "message", "warning", "label", "score", "source"} <= set(g)
