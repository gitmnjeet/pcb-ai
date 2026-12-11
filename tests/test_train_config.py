import os
import time
from types import SimpleNamespace

import pytest

from training.train_config import (
    DEFAULT_MULTI_SCALE_FRACTION,
    build_train_kwargs,
    find_resume_candidates,
    is_resumable_checkpoint,
    multi_scale_kwargs,
    resolve_resume_candidates,
)


class TestMultiScaleKwargs:
    """Regression: multi_scale=True is a bool, but modern Ultralytics treats
    the argument as a float fraction, so True == 1.0 and training sampled
    image sizes from 32px up to 2x imgsz instead of +/-50%."""

    def test_modern_ultralytics_gets_a_half_fraction_not_a_bool(self):
        # 8.4.x default.yaml: `multi_scale: 0.0  # (float) fraction of imgsz`
        out = multi_scale_kwargs({"multi_scale": 0.0})
        assert out == {"multi_scale": 0.5}
        assert out["multi_scale"] is not True
        assert isinstance(out["multi_scale"], float)

    def test_legacy_ultralytics_gets_a_bool(self):
        # Older default.yaml: `multi_scale: False  # (bool)`; True meant +/-50%.
        assert multi_scale_kwargs({"multi_scale": False}) == {"multi_scale": True}

    def test_unsupported_version_gets_nothing(self):
        assert multi_scale_kwargs({"epochs": 100}) == {}
        assert multi_scale_kwargs({}) == {}
        assert multi_scale_kwargs(None) == {}

    def test_custom_fraction(self):
        assert multi_scale_kwargs({"multi_scale": 0.0}, fraction=0.25) == {"multi_scale": 0.25}

    @pytest.mark.parametrize("bad", [0, 0.0, -0.1, 1.5])
    def test_rejects_out_of_range_fraction(self, bad):
        with pytest.raises(ValueError):
            multi_scale_kwargs({"multi_scale": 0.0}, fraction=bad)

    def test_the_project_default_is_half(self):
        assert DEFAULT_MULTI_SCALE_FRACTION == 0.5

    def test_resulting_size_range_matches_the_documented_intent(self):
        # Mirrors Ultralytics' sampler (models/yolo/detect/train.py):
        #   sz = randrange(max(stride, int(imgsz*(1-f))), int(imgsz*(1+f)+stride)) // stride * stride
        imgsz, stride = 640, 32

        def extremes(f):
            lo = max(stride, int(imgsz * (1 - f))) // stride * stride
            hi = (int(imgsz * (1 + f) + stride) - 1) // stride * stride  # randrange's upper bound is exclusive
            return lo, hi

        assert extremes(0.5) == (320, 960)    # what the project documents: +/-50%
        assert extremes(1.0) == (32, 1280)    # what multi_scale=True actually did (True == 1.0)
        assert extremes(multi_scale_kwargs({"multi_scale": 0.0})["multi_scale"]) == (320, 960)


class TestIsResumableCheckpoint:
    def test_mid_training_checkpoint_is_resumable(self):
        assert is_resumable_checkpoint({"epoch": 37, "optimizer": {"state": 1}})
        assert is_resumable_checkpoint({"epoch": 0, "optimizer": {"state": 1}})

    def test_stripped_weights_are_not(self):
        # Shapes observed in the real models/best.pt: epoch -1, optimizer None.
        assert not is_resumable_checkpoint({"epoch": -1, "optimizer": None})
        assert not is_resumable_checkpoint({"epoch": 99, "optimizer": None})
        assert not is_resumable_checkpoint({"epoch": -1, "optimizer": {"state": 1}})

    def test_garbage_is_not(self):
        for bad in [None, {}, [], "x", {"epoch": "3", "optimizer": {}}, {"optimizer": {}}]:
            assert not is_resumable_checkpoint(bad)


def _make_run(runs, name, age=0):
    last = runs / name / "weights" / "last.pt"
    last.parent.mkdir(parents=True)
    last.write_bytes(b"x")
    t = time.time() - age
    os.utime(last, (t, t))
    return last


class TestFindResumeCandidates:
    def test_newest_first_and_numbered_runs_match(self, tmp_path):
        old = _make_run(tmp_path, "pcb_detector", age=500)
        new = _make_run(tmp_path, "pcb_detector2", age=10)
        assert find_resume_candidates(tmp_path, "pcb_detector") == [new, old]

    def test_unrelated_prefix_runs_are_not_matched(self, tmp_path):
        mine = _make_run(tmp_path, "pcb_detector")
        _make_run(tmp_path, "pcb_detector_v2")
        _make_run(tmp_path, "other")
        assert find_resume_candidates(tmp_path, "pcb_detector") == [mine]

    def test_run_name_with_regex_chars_is_literal(self, tmp_path):
        _make_run(tmp_path, "abc")
        assert find_resume_candidates(tmp_path, "a.c") == []

    def test_runs_without_last_pt_are_skipped(self, tmp_path):
        (tmp_path / "pcb_detector" / "weights").mkdir(parents=True)
        assert find_resume_candidates(tmp_path, "pcb_detector") == []

    def test_missing_runs_dir(self, tmp_path):
        assert find_resume_candidates(tmp_path / "nope", "pcb_detector") == []


class TestResolveResumeCandidates:
    def test_auto_finds_latest(self, tmp_path):
        last = _make_run(tmp_path, "pcb_detector")
        assert resolve_resume_candidates("auto", tmp_path, "pcb_detector") == [last]

    def test_auto_with_nothing_raises_actionable_error(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="--resume path/to/last.pt"):
            resolve_resume_candidates("auto", tmp_path, "pcb_detector")

    def test_explicit_path_used_verbatim(self, tmp_path):
        f = tmp_path / "somewhere" / "last.pt"
        f.parent.mkdir()
        f.write_bytes(b"x")
        assert resolve_resume_candidates(str(f), tmp_path, "pcb_detector") == [f]

    def test_explicit_missing_path_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="does not exist"):
            resolve_resume_candidates(str(tmp_path / "nope.pt"), tmp_path, "pcb_detector")


class TestBuildTrainKwargs:
    def _args(self):
        return SimpleNamespace(dataset="d/data.yaml", epochs=7, imgsz=800, batch=4,
                               workers=2, device="cpu", run_name="r", patience=5)

    def test_values_come_from_args(self, tmp_path):
        kw = build_train_kwargs(self._args(), tmp_path)
        assert kw["epochs"] == 7 and kw["imgsz"] == 800 and kw["batch"] == 4
        assert kw["name"] == "r" and kw["project"] == str(tmp_path)

    def test_does_not_set_resume_or_multi_scale(self, tmp_path):
        # resume is a separate code path; multi_scale's TYPE depends on the
        # installed Ultralytics and is added by multi_scale_kwargs().
        kw = build_train_kwargs(self._args(), tmp_path)
        assert "resume" not in kw and "multi_scale" not in kw
