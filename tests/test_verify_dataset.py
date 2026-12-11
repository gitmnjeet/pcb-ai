"""
Regression: scripts/verify_dataset.verify() used to return True ("Dataset
looks clean") for an EMPTY directory, because every check only looked at
whatever it happened to find. Nothing found is not the same as nothing wrong.
"""

import sys

import pytest
import yaml
from PIL import Image

import scripts.verify_dataset as vd
from scripts.verify_dataset import verify

NAMES = ["missing_hole", "mouse_bite", "open_circuit", "short", "spur", "spurious_copper"]


def _write_image(path, shade):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 32), (shade, shade, 255 - shade)).save(path)


def _write_split(root, split, n=2, label="0 0.5 0.5 0.2 0.2\n", start=0):
    for i in range(n):
        shade = start + i * 7 + {"train": 0, "valid": 100, "test": 200}[split]
        _write_image(root / split / "images" / f"{split}_{i}.png", shade % 250)
        lbl = root / split / "labels" / f"{split}_{i}.txt"
        lbl.parent.mkdir(parents=True, exist_ok=True)
        lbl.write_text(label)


def _write_yaml(root, **over):
    data = {"train": "train/images", "val": "valid/images", "test": "test/images", "names": NAMES}
    data.update(over)
    data = {k: v for k, v in data.items() if v is not None}
    (root / "data.yaml").write_text(yaml.dump(data, sort_keys=False))


@pytest.fixture
def good(tmp_path):
    for split in ("train", "valid", "test"):
        _write_split(tmp_path, split)
    _write_yaml(tmp_path)
    return tmp_path


class TestAGoodDatasetStillPasses:
    def test_complete_dataset_is_ok(self, good, capsys):
        assert verify(good) is True
        assert "looks clean" in capsys.readouterr().out

    def test_missing_test_split_is_only_a_warning(self, good, capsys):
        import shutil
        shutil.rmtree(good / "test")
        assert verify(good) is True
        out = capsys.readouterr().out
        assert "held-out" in out  # but it is called out loudly


class TestNothingThereIsNotClean:
    def test_empty_directory_fails(self, tmp_path):
        assert verify(tmp_path) is False

    def test_missing_directory_fails(self, tmp_path):
        assert verify(tmp_path / "does-not-exist") is False

    def test_missing_data_yaml_fails(self, good):
        (good / "data.yaml").unlink()
        assert verify(good) is False

    def test_empty_data_yaml_fails(self, good):
        (good / "data.yaml").write_text("")
        assert verify(good) is False

    def test_unparseable_data_yaml_fails(self, good):
        (good / "data.yaml").write_text("names: [unclosed")
        assert verify(good) is False

    def test_yaml_without_names_fails(self, good):
        _write_yaml(good, names=None)
        assert verify(good) is False

    @pytest.mark.parametrize("key", ["train", "val"])
    def test_yaml_missing_required_split_entry_fails(self, good, key):
        _write_yaml(good, **{key: None})
        assert verify(good) is False

    @pytest.mark.parametrize("split", ["train", "valid"])
    def test_missing_required_split_fails(self, good, split):
        import shutil
        shutil.rmtree(good / split)
        assert verify(good) is False

    @pytest.mark.parametrize("split", ["train", "valid"])
    def test_empty_required_split_fails(self, good, split):
        for f in (good / split / "images").iterdir():
            f.unlink()
        for f in (good / split / "labels").iterdir():
            f.unlink()
        assert verify(good) is False

    def test_labels_with_no_objects_fail(self, tmp_path):
        for split in ("train", "valid", "test"):
            _write_split(tmp_path, split, label="")
        _write_yaml(tmp_path)
        assert verify(tmp_path) is False

    def test_images_without_a_labels_directory_fail(self, good):
        import shutil
        shutil.rmtree(good / "train" / "labels")
        assert verify(good) is False


class TestStillCatchesTheOriginalProblems:
    def test_class_id_out_of_range(self, good):
        (good / "train" / "labels" / "train_0.txt").write_text("99 0.5 0.5 0.2 0.2\n")
        assert verify(good) is False

    def test_missing_label_file(self, good):
        (good / "train" / "labels" / "train_0.txt").unlink()
        assert verify(good) is False

    def test_corrupt_image(self, good):
        (good / "valid" / "images" / "valid_0.png").write_bytes(b"not a png")
        assert verify(good) is False

    def test_cross_split_duplicate_image(self, good):
        import shutil
        shutil.copy(good / "train" / "images" / "train_0.png", good / "valid" / "images" / "leak.png")
        (good / "valid" / "labels" / "leak.txt").write_text("0 0.5 0.5 0.2 0.2\n")
        assert verify(good) is False

    def test_stale_absolute_path_in_yaml_warns_but_does_not_block(self, good, capsys):
        _write_yaml(good, path="/content/does/not/exist/PCB_Combined")
        assert verify(good) is True
        assert "does not exist on this machine" in capsys.readouterr().out


class TestExitStatus:
    def test_main_exits_nonzero_on_a_bad_dataset(self, tmp_path, monkeypatch):
        monkeypatch.setattr(sys, "argv", ["verify_dataset.py", "--dataset", str(tmp_path)])
        with pytest.raises(SystemExit) as exc:
            vd.main()
        assert exc.value.code == 1

    def test_main_exits_zero_on_a_good_dataset(self, good, monkeypatch):
        monkeypatch.setattr(sys, "argv", ["verify_dataset.py", "--dataset", str(good)])
        with pytest.raises(SystemExit) as exc:
            vd.main()
        assert exc.value.code == 0
