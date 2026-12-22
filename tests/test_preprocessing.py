import numpy as np
from PIL import Image

import onnx_engine


def _colour_image():
    rng = np.random.default_rng(0)
    return Image.fromarray(rng.integers(0, 255, (300, 260, 3), dtype=np.uint8), "RGB")


def test_preprocess_shape_and_dtype():
    arr = onnx_engine.preprocess(_colour_image())
    assert arr.shape == (1, 3, 224, 224)
    assert arr.dtype == np.float32
    assert arr.flags["C_CONTIGUOUS"]


def test_each_model_gets_its_trained_input_size():
    """The input tensor must have the side length the ONNX file was exported with."""
    for name in onnx_engine.MODELS:
        shape = onnx_engine.get_session(name).get_inputs()[0].shape
        arr = onnx_engine.preprocess(_colour_image(), onnx_engine.input_size(name))
        assert list(arr.shape[2:]) == shape[2:], name


def test_logits_are_sane_on_this_cpu():
    """Some int8 weight formats give logits of -100,000 on some CPUs (tools/evaluation/signed_weights.py)."""
    for name in onnx_engine.MODELS:
        logits = onnx_engine.forward_with_features(name, _colour_image())["logits"]
        assert np.abs(logits).max() < 100, (name, logits)


def test_preprocess_matches_training_grayscale():
    """Training used Grayscale(3): a colour image must give the same tensor as its gray version."""
    img = _colour_image()
    a = onnx_engine.preprocess(img)
    b = onnx_engine.preprocess(img.convert("L"))
    np.testing.assert_allclose(a, b, atol=1e-6)


def test_preprocess_channels_identical_before_normalisation():
    arr = onnx_engine.preprocess(_colour_image())[0]
    raw = arr * onnx_engine.IMAGENET_STD[:, None, None] + onnx_engine.IMAGENET_MEAN[:, None, None]
    np.testing.assert_allclose(raw[0], raw[1], atol=1e-5)
    np.testing.assert_allclose(raw[1], raw[2], atol=1e-5)
