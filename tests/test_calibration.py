import importlib

import calibration


def test_floor_mode_never_sharpens(monkeypatch):
    monkeypatch.setenv("CALIBRATION_MODE", "floor")
    importlib.reload(calibration)
    for m in ("fracture", "brain", "kidney"):
        assert calibration.get_temperature(m) >= 1.0
    for m in ("fracture", "brain"):
        info = calibration.calibration_info(m)
        assert info["learned_temperature"] < 1.0      # what the notebook produced
        assert info["calibrated"] is False            # honest: nothing applied


def test_floor_mode_applies_learned_t_above_one(monkeypatch):
    monkeypatch.setenv("CALIBRATION_MODE", "floor")
    importlib.reload(calibration)
    assert calibration.get_temperature("kidney") == calibration.get_learned_temperature("kidney") > 1.0
    assert calibration.calibration_info("kidney")["calibrated"] is True


def test_learned_mode_applies_learned_t(monkeypatch):
    monkeypatch.setenv("CALIBRATION_MODE", "learned")
    importlib.reload(calibration)
    assert calibration.get_temperature("kidney") == calibration.get_learned_temperature("kidney")
    assert calibration.calibration_info("kidney")["calibrated"] is True
    monkeypatch.setenv("CALIBRATION_MODE", "floor")
    importlib.reload(calibration)


def test_inconclusive_threshold():
    assert calibration.evaluate_confidence(59.9)["inconclusive"] is True
    assert calibration.evaluate_confidence(60.0)["inconclusive"] is False
