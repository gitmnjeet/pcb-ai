"""
Tiled-inference merge behaviour, tested against a fake YOLO model so it runs
without ultralytics/torch installed.

Regression: predict_tiled() merged cross-tile duplicates at a hard-coded
IoU of 0.5, so the user's IoU setting never reached the final suppression.
"""

import importlib
import sys
import types

import cv2
import numpy as np
import pytest


class _Scalar:
    def __init__(self, v):
        self._v = v

    def item(self):
        return self._v


class _Box:
    def __init__(self, cls, conf, xyxy):
        self.cls, self.conf, self.xyxy = _Scalar(cls), _Scalar(conf), [xyxy]


class _Result:
    def __init__(self, boxes):
        self.boxes = boxes


class FakeModel:
    """Whole-image call (a path) finds defect A. The first tile call (an array)
    finds the SAME defect slightly shifted: IoU(A, B) ~= 0.4545."""

    names = {0: "spur"}

    def __init__(self):
        self.tile_calls = 0

    def predict(self, source, **kwargs):
        if isinstance(source, str):
            return [_Result([_Box(0, 0.90, (100, 100, 140, 140))])]
        self.tile_calls += 1
        if self.tile_calls == 1:
            return [_Result([_Box(0, 0.80, (115, 100, 155, 140))])]
        return [_Result([])]


@pytest.fixture
def detector_cls(monkeypatch):
    fake = types.ModuleType("ultralytics")
    fake.YOLO = lambda *a, **k: FakeModel()
    monkeypatch.setitem(sys.modules, "ultralytics", fake)
    sys.modules.pop("training.inference", None)
    module = importlib.import_module("training.inference")
    yield module.PCBDetector
    sys.modules.pop("training.inference", None)


@pytest.fixture
def big_image(tmp_path):
    path = tmp_path / "big.png"
    cv2.imwrite(str(path), np.zeros((2000, 2000, 3), dtype=np.uint8))
    return path


def _detector(detector_cls):
    det = detector_cls.__new__(detector_cls)  # skip loading real weights
    det.model = FakeModel()
    det.model_path = "fake.pt"
    return det


def test_iou_setting_collapses_cross_tile_duplicates(detector_cls, big_image):
    # IoU 0.4545 >= 0.40, so the duplicate must be merged away.
    found = _detector(detector_cls).predict_tiled(big_image, iou=0.40)
    assert len(found) == 1
    assert found[0]["confidence"] == 0.9


def test_higher_iou_setting_keeps_both_boxes(detector_cls, big_image):
    # The same pair is NOT a duplicate at a 0.6 threshold: the setting matters.
    found = _detector(detector_cls).predict_tiled(big_image, iou=0.60)
    assert len(found) == 2


def test_old_hardcoded_half_would_have_kept_the_duplicate(detector_cls, big_image):
    # Documents the bug: at a fixed 0.5 the 0.4545-IoU duplicate survives,
    # even though the user asked for 0.40.
    found = _detector(detector_cls).predict_tiled(big_image, iou=0.40, merge_iou=0.5)
    assert len(found) == 2


def test_explicit_merge_iou_overrides_iou(detector_cls, big_image):
    found = _detector(detector_cls).predict_tiled(big_image, iou=0.90, merge_iou=0.40)
    assert len(found) == 1


def test_small_image_skips_tiling(detector_cls, tmp_path):
    path = tmp_path / "small.png"
    cv2.imwrite(str(path), np.zeros((500, 500, 3), dtype=np.uint8))
    det = _detector(detector_cls)
    det.predict_tiled(path, iou=0.4)
    assert det.model.tile_calls == 0
