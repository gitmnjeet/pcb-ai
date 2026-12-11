"""
Drives training/train_yolo.py against fake torch/ultralytics modules that
record exactly what would have been loaded and trained.

Regression: --resume loaded the BASE checkpoint (yolo11s.pt). Ultralytics
does not treat that as resumable, so it logs a warning and silently starts a
brand-new run from epoch 0.
"""

import importlib
import os
import sys
import time
import types
from types import SimpleNamespace

import pytest

RESUMABLE = {"epoch": 12, "optimizer": {"state": 1}}
FINISHED = {"epoch": -1, "optimizer": None}  # what strip_optimizer leaves behind


class FakeYOLO:
    loaded: list = []
    trained: list = []
    ckpts: dict = {}   # path -> ckpt dict
    train_error: Exception | None = None

    def __init__(self, path, *a, **k):
        self.path = str(path)
        self.ckpt = FakeYOLO.ckpts.get(self.path)
        self.trainer = SimpleNamespace(save_dir=None)
        FakeYOLO.loaded.append(self.path)

    def train(self, **kwargs):
        if FakeYOLO.train_error:
            raise FakeYOLO.train_error
        FakeYOLO.trained.append((self.path, kwargs))
        self.trainer.save_dir = kwargs.get("save_dir") or "runs/new"

    def val(self, **kwargs):
        return None


@pytest.fixture
def ty(tmp_path, monkeypatch):
    FakeYOLO.loaded, FakeYOLO.trained, FakeYOLO.ckpts, FakeYOLO.train_error = [], [], {}, None

    torch = types.ModuleType("torch")
    torch.cuda = SimpleNamespace(is_available=lambda: False)

    ul = types.ModuleType("ultralytics")
    ul.YOLO = FakeYOLO
    ul.__version__ = "0.0-test"
    ul_cfg = types.ModuleType("ultralytics.cfg")
    ul_cfg.DEFAULT_CFG_DICT = {"multi_scale": 0.0}   # modern: float fraction
    ul.cfg = ul_cfg

    for name, mod in [("torch", torch), ("ultralytics", ul), ("ultralytics.cfg", ul_cfg)]:
        monkeypatch.setitem(sys.modules, name, mod)
    sys.modules.pop("training.train_yolo", None)

    module = importlib.import_module("training.train_yolo")
    monkeypatch.setattr(module, "OUTPUT", tmp_path / "runs")
    monkeypatch.setattr(module, "MODELS_DIR", tmp_path / "models")
    yield module
    sys.modules.pop("training.train_yolo", None)


def _args(**over):
    base = dict(dataset=__import__("pathlib").Path("/nonexistent/data.yaml"), model="yolo11s.pt",
                epochs=100, imgsz=640, batch=8, workers=2, patience=20, run_name="pcb_detector",
                device="cpu", resume=None, no_promote=True)
    base.update(over)
    return SimpleNamespace(**base)


def _last(ty, name="pcb_detector", ckpt=RESUMABLE, age=0):
    p = ty.OUTPUT / name / "weights" / "last.pt"
    p.parent.mkdir(parents=True)
    p.write_bytes(b"x")
    t = time.time() - age
    os.utime(p, (t, t))
    FakeYOLO.ckpts[str(p)] = ckpt
    return p


class TestResume:
    def test_resumes_from_last_pt_never_from_the_base_checkpoint(self, ty):
        last = _last(ty)

        run_dir = ty.train(_args(resume="auto"))

        assert FakeYOLO.loaded == [str(last)]
        assert "yolo11s.pt" not in FakeYOLO.loaded
        (path, kwargs), = FakeYOLO.trained
        assert path == str(last)
        assert kwargs["resume"] is True
        assert kwargs["save_dir"] == str(last.parent.parent)
        assert run_dir == last.parent.parent

    def test_does_not_forward_fresh_run_settings(self, ty):
        _last(ty)
        ty.train(_args(resume="auto", epochs=999, imgsz=1920))
        _, kwargs = FakeYOLO.trained[0]
        assert "epochs" not in kwargs and "imgsz" not in kwargs  # checkpoint's own are used

    def test_finished_run_is_refused_not_silently_restarted(self, ty):
        _last(ty, ckpt=FINISHED)
        with pytest.raises(SystemExit) as exc:
            ty.train(_args(resume="auto"))
        assert "Nothing to resume" in str(exc.value)
        assert FakeYOLO.trained == []

    def test_falls_back_to_an_older_resumable_run(self, ty):
        old = _last(ty, "pcb_detector", RESUMABLE, age=1000)
        _last(ty, "pcb_detector2", FINISHED, age=5)
        ty.train(_args(resume="auto"))
        assert FakeYOLO.trained[0][0] == str(old)

    def test_explicit_checkpoint_path(self, ty, tmp_path):
        f = tmp_path / "elsewhere" / "last.pt"
        f.parent.mkdir()
        f.write_bytes(b"x")
        FakeYOLO.ckpts[str(f)] = RESUMABLE
        ty.train(_args(resume=str(f)))
        assert FakeYOLO.trained[0][0] == str(f)

    def test_nothing_to_resume_raises_file_not_found(self, ty):
        with pytest.raises(FileNotFoundError):
            ty.train(_args(resume="auto"))

    def test_existing_dataset_is_forwarded_so_foreign_paths_are_replaced(self, ty, tmp_path):
        _last(ty)
        data = tmp_path / "data.yaml"
        data.write_text("x")
        ty.train(_args(resume="auto", dataset=data))
        assert FakeYOLO.trained[0][1]["data"] == str(data)


class TestFreshRun:
    def test_multi_scale_is_the_half_fraction_on_modern_ultralytics(self, ty):
        ty.train(_args())
        (path, kwargs), = FakeYOLO.trained
        assert path == "yolo11s.pt"
        assert kwargs["multi_scale"] == 0.5 and kwargs["multi_scale"] is not True
        assert "resume" not in kwargs

    def test_legacy_ultralytics_gets_a_bool(self, ty, monkeypatch):
        monkeypatch.setitem(sys.modules, "ultralytics.cfg",
                            types.SimpleNamespace(DEFAULT_CFG_DICT={"multi_scale": False}))
        ty.train(_args())
        assert FakeYOLO.trained[0][1]["multi_scale"] is True

    def test_unsupported_version_omits_it(self, ty, monkeypatch):
        monkeypatch.setitem(sys.modules, "ultralytics.cfg", types.SimpleNamespace(DEFAULT_CFG_DICT={}))
        ty.train(_args())
        assert "multi_scale" not in FakeYOLO.trained[0][1]

    def test_unrelated_type_error_is_not_swallowed_into_a_silent_restart(self, ty):
        FakeYOLO.train_error = TypeError("a genuine bug mid-training")
        with pytest.raises(TypeError, match="genuine bug"):
            ty.train(_args())
        assert FakeYOLO.trained == []  # and crucially no second, different training run
