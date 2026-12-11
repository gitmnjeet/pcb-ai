import types

import numpy as np
import pytest
import yaml
from PIL import Image

import scripts.evaluate_model as ev

NAMES = {0: "missing_hole", 1: "mouse_bite", 2: "open_circuit", 3: "short", 4: "spur", 5: "spurious_copper"}


class FakeBox:
    """Shaped like ultralytics' Metric. Class 5 has no ground truth in the split."""
    mp, mr, map50, map = 0.95, 0.91, 0.96, 0.56
    ap_class_index = [0, 1, 2, 3, 4]
    _rows = [(0.99, 0.97, 0.99, 0.80), (0.90, 0.70, 0.88, 0.40), (0.95, 0.92, 0.97, 0.60),
             (0.96, 0.95, 0.98, 0.70), (0.93, 0.85, 0.94, 0.50)]

    def class_result(self, i):
        return self._rows[i]


def _metrics(nt=(100, 50, 80, 90, 10, 0)):
    return types.SimpleNamespace(
        names=NAMES, box=FakeBox(), nt_per_class=np.array(nt),
        confusion_matrix=types.SimpleNamespace(matrix=np.arange(49).reshape(7, 7)),
    )


class TestExtraction:
    def test_overall(self):
        assert ev.extract_overall(_metrics()) == {"precision": 0.95, "recall": 0.91, "map50": 0.96, "map50_95": 0.56}

    def test_per_class_rows_cover_every_class(self):
        rows = ev.extract_per_class(_metrics())
        assert [r["class"] for r in rows] == list(NAMES.values())
        short = rows[3]
        assert (short["precision"], short["recall"], short["ap50"], short["ap50_95"]) == (0.96, 0.95, 0.98, 0.70)
        assert short["instances"] == 90

    def test_class_absent_from_the_split_is_reported_not_dropped_or_zeroed(self):
        absent = ev.extract_per_class(_metrics())[5]
        assert absent["instances"] == 0
        assert absent["ap50_95"] is None and absent["recall"] is None

    def test_class_indices_are_matched_by_id_not_by_position(self):
        # Only classes 1 and 3 were scored, so box.class_result(0) belongs to class 1.
        m = _metrics()
        m.box.ap_class_index = [1, 3]
        m.box._rows = [(0.5, 0.5, 0.5, 0.5), (0.9, 0.9, 0.9, 0.9)]
        rows = ev.extract_per_class(m)
        assert rows[1]["ap50_95"] == 0.5 and rows[3]["ap50_95"] == 0.9
        assert rows[0]["ap50_95"] is None

    def test_confusion_matrix_is_exported_with_labels(self):
        cm = ev.extract_confusion(_metrics())
        assert cm["labels"][-1] == "background" and len(cm["labels"]) == 7
        assert len(cm["matrix"]) == 7 and "predicted" in cm["orientation"]

    def test_missing_confusion_matrix_is_tolerated(self):
        m = _metrics()
        m.confusion_matrix = None
        assert ev.extract_confusion(m) is None


class TestFindings:
    def _findings(self):
        m = _metrics()
        return ev.build_findings(ev.extract_overall(m), ev.extract_per_class(m))

    def test_flags_the_localisation_gap_this_model_actually_has(self):
        # The shipped checkpoint reports mAP50 0.96 vs mAP50-95 0.56.
        assert any("loose" in f for f in self._findings())

    def test_names_weakest_and_strongest_class(self):
        text = " ".join(self._findings())
        assert "Weakest class: mouse_bite" in text and "strongest: missing_hole" in text

    def test_flags_low_recall_class(self):
        assert any(f.startswith("mouse_bite: recall 0.700") for f in self._findings())

    def test_flags_unevaluated_and_tiny_classes(self):
        text = " ".join(self._findings())
        assert "spurious_copper: NO examples" in text
        assert "spur: only 10 example(s)" in text

    def test_no_gap_note_for_a_tight_model(self):
        overall = {"map50": 0.9, "map50_95": 0.8, "precision": 1, "recall": 1}
        assert not any("loose" in f for f in ev.build_findings(overall, []))


class TestTable:
    def test_renders_every_class_and_dashes_for_missing(self):
        m = _metrics()
        table = ev.format_table(ev.extract_per_class(m), ev.extract_overall(m))
        for name in NAMES.values():
            assert name in table
        assert "—" in table and "ALL (mean)" in table


def _dataset(tmp_path, with_test=True, test_images=2, absolute_stale_path=False):
    for split, n in [("train", 2), ("valid", 2), ("test", test_images if with_test else 0)]:
        d = tmp_path / split / "images"
        d.mkdir(parents=True)
        for i in range(n):
            Image.new("RGB", (8, 8)).save(d / f"{i}.png")
    data = {"train": "train/images", "val": "valid/images", "names": ["a"]}
    if with_test:
        data["test"] = "test/images"
    if absolute_stale_path:
        data["path"] = "/content/not/here"
    (tmp_path / "data.yaml").write_text(yaml.dump(data))
    return tmp_path / "data.yaml"


class TestSplitChecks:
    def test_test_split_is_held_out(self, tmp_path):
        assert ev.check_split(_dataset(tmp_path), "test") == ("test", True, 2)

    def test_val_split_is_not_held_out(self, tmp_path):
        key, held_out, _ = ev.check_split(_dataset(tmp_path), "val")
        assert (key, held_out) == ("val", False)
        assert ev.check_split(tmp_path / "data.yaml", "valid")[0] == "val"

    def test_missing_test_split_refuses_instead_of_substituting_val(self, tmp_path):
        with pytest.raises(SystemExit, match="no usable TEST split"):
            ev.check_split(_dataset(tmp_path, with_test=False), "test")

    def test_empty_test_folder_refuses(self, tmp_path):
        with pytest.raises(SystemExit, match="TEST split"):
            ev.check_split(_dataset(tmp_path, test_images=0), "test")

    def test_stale_absolute_path_falls_back_to_the_yaml_folder(self, tmp_path):
        yaml_path = _dataset(tmp_path, absolute_stale_path=True)
        assert ev.check_split(yaml_path, "test")[2] == 2

    def test_missing_yaml(self, tmp_path):
        with pytest.raises(SystemExit, match="not found"):
            ev.check_split(tmp_path / "nope.yaml", "test")

    def test_rejects_unknown_split(self, tmp_path):
        with pytest.raises(SystemExit):
            ev.check_split(_dataset(tmp_path), "train")


def test_fingerprint_is_a_stable_hash(tmp_path):
    f = tmp_path / "m.pt"
    f.write_bytes(b"abc")
    fp = ev.fingerprint(f)
    assert fp["size_bytes"] == 3
    assert fp["sha256"] == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
