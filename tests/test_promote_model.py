"""
Regression: promote_model.py read the LAST row of results.csv, but best.pt is
the BEST epoch. A run that early-stops keeps training for `patience` epochs
past its peak, so the reported metrics (and auto-selection) described a
different model from the file being promoted.
"""

import json
import sys
import types

import pytest

import scripts.promote_model as pm

# Ultralytics pads every header cell with leading spaces and decorates names.
HEADER = ("                  epoch,         train/box_loss,   metrics/precision(B),      metrics/recall(B),"
          "       metrics/mAP50(B),    metrics/mAP50-95(B),           val/box_loss\n")


def _write_results(run_dir, rows):
    """rows: [(epoch, precision, recall, map50, map50_95), ...]"""
    run_dir.mkdir(parents=True, exist_ok=True)
    lines = [HEADER]
    for epoch, p, r, m50, m in rows:
        lines.append(f"{epoch:>20},{1.0:>22},{p:>22},{r:>22},{m50:>22},{m:>22},{0.5:>22}\n")
    (run_dir / "results.csv").write_text("".join(lines))


def _make_run(root, name, rows, with_weights=True):
    run = root / name
    _write_results(run, rows)
    if with_weights:
        (run / "weights").mkdir(parents=True, exist_ok=True)
        (run / "weights" / "best.pt").write_bytes(b"weights-" + name.encode())
    return run


# epoch 3 is the peak; the run kept going (patience) and finished slightly worse.
PEAKED = [(1, .60, .50, .70, .30), (2, .80, .70, .90, .50), (3, .90, .85, .95, .60),
          (4, .88, .83, .94, .57), (5, .87, .80, .93, .55)]


class TestReadBestEpochMetrics:
    def test_uses_the_best_epoch_not_the_last_row(self, tmp_path):
        m = pm.read_best_epoch_metrics(_make_run(tmp_path, "r", PEAKED))
        assert m["map50_95"] == 0.60          # was 0.55 when reading the last row
        assert m["map50"] == 0.95
        assert m["precision"] == 0.90 and m["recall"] == 0.85
        assert m["best_epoch"] == 3 and m["epochs_trained"] == 5

    def test_map50_95_is_not_confused_with_map50(self, tmp_path):
        m = pm.read_best_epoch_metrics(_make_run(tmp_path, "r", PEAKED))
        assert m["map50"] != m["map50_95"]

    def test_map50_breaks_ties(self, tmp_path):
        rows = [(1, .9, .9, .80, .60), (2, .9, .9, .95, .60)]
        assert pm.read_best_epoch_metrics(_make_run(tmp_path, "r", rows))["best_epoch"] == 2

    def test_skips_nan_and_blank_rows(self, tmp_path):
        run = _make_run(tmp_path, "r", PEAKED[:2])
        with open(run / "results.csv", "a") as f:
            f.write("3,1,nan,nan,nan,nan,0.5\n")
        assert pm.read_best_epoch_metrics(run)["best_epoch"] == 2

    def test_missing_or_empty_results_csv(self, tmp_path):
        assert pm.read_best_epoch_metrics(tmp_path) == {}
        (tmp_path / "results.csv").write_text(HEADER)
        assert pm.read_best_epoch_metrics(tmp_path) == {}

    def test_csv_without_a_map_column_is_unusable_not_a_crash(self, tmp_path):
        (tmp_path / "results.csv").write_text("epoch,loss\n1,0.5\n")
        assert pm.read_best_epoch_metrics(tmp_path) == {}


class TestSelectBest:
    def test_picks_highest_map50_95(self):
        runs = {"a": {"map50_95": 0.4}, "b": {"map50_95": 0.7}, "c": {"map50_95": 0.5}}
        assert pm.select_best(runs) == "b"

    def test_unmeasured_run_never_beats_a_measured_one(self):
        assert pm.select_best({"a": {}, "b": {"map50_95": 0.1}}) == "b"

    def test_nothing_measurable_returns_none(self):
        assert pm.select_best({"a": {}, "b": {}}) is None
        assert pm.select_best({}) is None

    def test_selection_follows_peak_not_final_epoch(self, tmp_path):
        # Run A peaks high but ends lower; run B ends higher than A's FINAL but peaks lower.
        a = _make_run(tmp_path, "a", [(1, .9, .9, .9, .50), (2, .9, .9, .9, .70), (3, .9, .9, .9, .40)])
        b = _make_run(tmp_path, "b", [(1, .9, .9, .9, .45), (2, .9, .9, .9, .60)])
        metrics = {r: pm.read_best_epoch_metrics(r) for r in (a, b)}
        assert pm.select_best(metrics) == a        # last-row logic would have picked b (0.60 > 0.40)


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setattr(pm, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(pm, "MODELS_DIR", tmp_path / "models")
    return tmp_path


class TestPromoteAndMain:
    def test_promote_copies_weights_and_writes_manifest(self, project):
        run = _make_run(project / "runs", "r", PEAKED)
        assert pm.promote(run) is True
        assert (project / "models" / "best.pt").read_bytes() == b"weights-r"
        manifest = json.loads((project / "models" / "MANIFEST.json").read_text())
        assert manifest["metrics"]["map50_95"] == 0.60
        assert "held-out" in manifest["metrics_note"]

    def test_promote_without_weights_fails_cleanly(self, project):
        run = _make_run(project / "runs", "r", PEAKED, with_weights=False)
        assert pm.promote(run) is False
        assert not (project / "models" / "best.pt").exists()

    def test_main_auto_selects_and_promotes_the_best(self, project, monkeypatch):
        _make_run(project / "runs", "weak", [(1, .5, .5, .5, .30)])
        _make_run(project / "runs", "strong", PEAKED)
        monkeypatch.setattr(sys, "argv", ["promote_model.py"])
        assert pm.main() == 0
        assert (project / "models" / "best.pt").read_bytes() == b"weights-strong"

    def test_list_promotes_nothing(self, project, monkeypatch):
        _make_run(project / "runs", "r", PEAKED)
        monkeypatch.setattr(sys, "argv", ["promote_model.py", "--list"])
        assert pm.main() == 0
        assert not (project / "models").exists()

    def test_unknown_run_is_an_error(self, project, monkeypatch):
        _make_run(project / "runs", "r", PEAKED)
        monkeypatch.setattr(sys, "argv", ["promote_model.py", "--run", "nope"])
        assert pm.main() == 1

    def test_no_runs_is_an_error_unless_just_listing(self, project, monkeypatch):
        monkeypatch.setattr(sys, "argv", ["promote_model.py"])
        assert pm.main() == 1
        monkeypatch.setattr(sys, "argv", ["promote_model.py", "--list"])
        assert pm.main() == 0

    def test_no_usable_metrics_requires_explicit_run(self, project, monkeypatch):
        run = project / "runs" / "r"
        (run / "weights").mkdir(parents=True)
        (run / "weights" / "best.pt").write_bytes(b"w")
        monkeypatch.setattr(sys, "argv", ["promote_model.py"])
        assert pm.main() == 1
        monkeypatch.setattr(sys, "argv", ["promote_model.py", "--run", "r"])
        assert pm.main() == 0


class TestRevalidate:
    def test_remeasures_best_pt_via_ultralytics_val(self, tmp_path, monkeypatch):
        seen = {}

        class FakeYOLO:
            def __init__(self, path):
                seen["weights"] = path

            def val(self, **kw):
                seen["kw"] = kw
                box = types.SimpleNamespace(map=0.5, map50=0.9, mp=0.8, mr=0.7)
                return types.SimpleNamespace(box=box)

        monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=FakeYOLO))
        m = pm.revalidate(tmp_path / "run", tmp_path / "data.yaml", "val")

        assert seen["weights"].endswith("best.pt")
        assert seen["kw"]["data"].endswith("data.yaml") and seen["kw"]["split"] == "val"
        assert m["map50_95"] == 0.5 and "model.val()" in m["source"]
