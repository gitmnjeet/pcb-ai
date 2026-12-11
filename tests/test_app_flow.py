"""
Integration tests that run the REAL app.py through Streamlit's AppTest
harness, with a fake detector/explainer so no model, GPU or API key is
needed.

The regression this exists for: inspection results are cached across
sessions, and the uploaded image used to be written to disk from INSIDE
the cached function. A second session uploading the same board got a
cache hit, the write never ran for that session, and rendering crashed on
the missing file.
"""

import sys
import types
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
APP = str(ROOT / "app.py")


# ---------------------------------------------------------------------
# Test doubles
# ---------------------------------------------------------------------

class FakeUpload:
    """Just enough of Streamlit's UploadedFile for app.py."""

    def __init__(self, name: str, data: bytes):
        self.name = name
        self._data = data

    def getvalue(self) -> bytes:
        return self._data


class FakePipeline:
    """Reads the image from disk exactly like the real pipeline does, so a
    missing file fails here the same way it would in production."""

    instances: list = []

    def __init__(self):
        self.calls = 0
        self.detector = types.SimpleNamespace(
            model_path="fake-model.pt",
            model=types.SimpleNamespace(names={0: "short", 1: "spur"}),
        )
        self.severity = "Critical"
        self.ai_defect_type = "short"
        FakePipeline.instances.append(self)

    def inspect(self, image_path, **settings):
        self.calls += 1
        image_path = Path(image_path)
        assert image_path.exists(), f"pipeline was handed a missing file: {image_path}"
        assert cv2.imread(str(image_path)) is not None

        return {
            "image": image_path.name,
            "total_defects": 1,
            "detections": [{
                "id": 1,
                "class": "spur",
                "confidence": 0.93,
                "bbox": {"x1": 10, "y1": 10, "x2": 60, "y2": 60},
                "explanation": {
                    "defect_type": self.ai_defect_type,
                    "explanation": "e", "root_cause": "r",
                    "severity": self.severity,
                    "recommended_fix": "f", "prevention": "p",
                    "ai_generated": True,
                },
            }],
            "scan_settings": dict(settings),
            "pipeline_time_sec": 0.1,
        }


def _jpeg_bytes(seed: int = 0) -> bytes:
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 255, (800, 800, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


@pytest.fixture
def app_env(tmp_path, monkeypatch):
    """Swaps the heavy modules for fakes and clears Streamlit's global caches,
    so each test starts cold but multiple sessions inside one test share a
    cache exactly as real users of one server do."""
    import streamlit as st

    model_file = tmp_path / "best.pt"
    model_file.write_bytes(b"x")

    fake_inference = types.ModuleType("training.inference")
    fake_inference.DEFAULT_MODEL_PATH = model_file
    fake_inference.MODELS_DIR = tmp_path
    fake_inference.RUNS_DIR = tmp_path / "runs"

    fake_pipeline = types.ModuleType("services.pipeline")
    fake_pipeline.PCBInspectionPipeline = FakePipeline

    monkeypatch.setitem(sys.modules, "training.inference", fake_inference)
    monkeypatch.setitem(sys.modules, "services.pipeline", fake_pipeline)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path / "tmp"), raising=False)

    FakePipeline.instances.clear()
    st.cache_data.clear()
    st.cache_resource.clear()
    yield
    st.cache_data.clear()
    st.cache_resource.clear()


def _run_session(uploads, app_path=APP):
    """One independent user session: a fresh AppTest has a fresh
    st.session_state, hence its own session id and session folder."""
    fake_uploader = mock.Mock(return_value=uploads)
    with mock.patch("streamlit.file_uploader", fake_uploader):
        at = AppTest.from_file(app_path, default_timeout=30)
        at.run()
    return at


# ---------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------

def test_single_upload_renders(app_env):
    at = _run_session([FakeUpload("board.jpg", _jpeg_bytes())])

    assert not at.exception, [e.value for e in at.exception]
    assert FakePipeline.instances[0].calls == 1


def test_cache_hit_in_a_new_session_still_renders(app_env):
    """THE regression. Session B hits session A's cached result, so the
    pipeline is not re-run and nothing inside the cached function executes,
    yet session B must still render without a missing-image crash."""
    data = _jpeg_bytes()

    session_a = _run_session([FakeUpload("board.jpg", data)])
    assert not session_a.exception, [e.value for e in session_a.exception]

    session_b = _run_session([FakeUpload("board.jpg", data)])
    assert not session_b.exception, [e.value for e in session_b.exception]

    pipeline = FakePipeline.instances[0]
    assert pipeline.calls == 1, "second session should have been served from cache"


def test_same_filename_different_content_is_not_confused(app_env):
    first = _run_session([FakeUpload("board.jpg", _jpeg_bytes(1))])
    second = _run_session([FakeUpload("board.jpg", _jpeg_bytes(2))])

    assert not first.exception and not second.exception
    assert FakePipeline.instances[0].calls == 2  # different content -> different cache keys


def test_unreadable_upload_is_reported_not_crashed(app_env):
    at = _run_session([FakeUpload("broken.jpg", b"this is not an image")])

    assert not at.exception, [e.value for e in at.exception]
    assert any("Could not read" in e.value for e in at.error)


def test_unknown_severity_shows_manual_review_never_pass(app_env):
    """End-to-end for the verdict bug: a malformed severity must surface
    as a HOLD, never a PASS, in what the user actually sees."""

    class UnknownSeverityPipeline(FakePipeline):
        def __init__(self):
            super().__init__()
            self.severity = "banana"

    with mock.patch.object(sys.modules["services.pipeline"], "PCBInspectionPipeline", UnknownSeverityPipeline):
        at = _run_session([FakeUpload("board.jpg", _jpeg_bytes())])

    assert not at.exception, [e.value for e in at.exception]
    page = " ".join(m.value for m in at.markdown)
    assert "HOLD — MANUAL REVIEW REQUIRED" in page
    assert "PASS" not in page.replace("PASS/", "")


def test_ai_class_disagreement_is_displayed_alongside_yolo_class(app_env):
    class DisagreeingPipeline(FakePipeline):
        def __init__(self):
            super().__init__()
            self.ai_defect_type = "mouse_bite"  # YOLO said "spur"

    with mock.patch.object(sys.modules["services.pipeline"], "PCBInspectionPipeline", DisagreeingPipeline):
        at = _run_session([FakeUpload("board.jpg", _jpeg_bytes())])

    assert not at.exception, [e.value for e in at.exception]
    warnings = " ".join(w.value for w in at.warning)
    assert "Spur" in warnings and "Mouse Bite" in warnings
