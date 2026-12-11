import os
import time

from services.uploads import (
    content_hash,
    persist_upload,
    prune_old_sessions,
)


class TestPersistUpload:
    def test_writes_file_and_returns_hash(self, tmp_path):
        path, digest = persist_upload(tmp_path / "s", b"image-bytes", "board.jpg")
        assert path.read_bytes() == b"image-bytes"
        assert digest == content_hash(b"image-bytes")
        assert path.suffix == ".jpg"

    def test_is_idempotent_and_does_not_rewrite(self, tmp_path):
        path, _ = persist_upload(tmp_path, b"abc", "a.png")
        first_mtime = path.stat().st_mtime_ns
        path2, _ = persist_upload(tmp_path, b"abc", "a.png")
        assert path2 == path
        assert path.stat().st_mtime_ns == first_mtime

    def test_heals_when_file_or_folder_was_deleted(self, tmp_path):
        """The cache-hit scenario: file is gone but the caller still needs it."""
        session = tmp_path / "s"
        path, _ = persist_upload(session, b"abc", "a.png")
        path.unlink()
        again, _ = persist_upload(session, b"abc", "a.png")
        assert again.read_bytes() == b"abc"

        import shutil
        shutil.rmtree(session)
        again, _ = persist_upload(session, b"abc", "a.png")
        assert again.read_bytes() == b"abc"

    def test_repairs_truncated_file(self, tmp_path):
        path, _ = persist_upload(tmp_path, b"full-content", "a.png")
        path.write_bytes(b"trunc")
        persist_upload(tmp_path, b"full-content", "a.png")
        assert path.read_bytes() == b"full-content"

    def test_same_name_different_content_does_not_collide(self, tmp_path):
        a, _ = persist_upload(tmp_path, b"first", "board.jpg")
        b, _ = persist_upload(tmp_path, b"second", "board.jpg")
        assert a != b
        assert a.read_bytes() == b"first" and b.read_bytes() == b"second"

    def test_same_content_different_name_is_deduplicated(self, tmp_path):
        a, _ = persist_upload(tmp_path, b"same", "one.jpg")
        b, _ = persist_upload(tmp_path, b"same", "two.jpg")
        assert a == b

    def test_hostile_filename_cannot_escape_session_dir(self, tmp_path):
        session = tmp_path / "s"
        for name in ["../../evil.jpg", "/etc/passwd", "..\\..\\x.png", "a/b/c.jpg", None, ""]:
            path, _ = persist_upload(session, b"x" + str(name).encode(), name)
            assert path.parent == session
            assert path.resolve().is_relative_to(session.resolve())

    def test_unknown_extension_falls_back_to_png(self, tmp_path):
        path, _ = persist_upload(tmp_path, b"x", "weird.exe")
        assert path.suffix == ".png"

    def test_no_temp_files_left_behind(self, tmp_path):
        persist_upload(tmp_path, b"abc", "a.png")
        assert not list(tmp_path.glob("*.tmp"))


class TestPruneOldSessions:
    def _session(self, root, name, age_sec):
        d = root / name
        d.mkdir(parents=True)
        (d / "f.png").write_bytes(b"x")
        t = time.time() - age_sec
        os.utime(d, (t, t))
        return d

    def test_removes_only_old_sessions(self, tmp_path):
        old = self._session(tmp_path, "old", 3 * 86400)
        fresh = self._session(tmp_path, "fresh", 60)
        assert prune_old_sessions(tmp_path, max_age_sec=86400) == 1
        assert not old.exists() and fresh.exists()

    def test_never_removes_the_kept_session(self, tmp_path):
        mine = self._session(tmp_path, "mine", 10 * 86400)
        assert prune_old_sessions(tmp_path, max_age_sec=86400, keep=mine) == 0
        assert mine.exists()

    def test_missing_root_is_fine(self, tmp_path):
        assert prune_old_sessions(tmp_path / "nope") == 0

    def test_ignores_stray_files(self, tmp_path):
        (tmp_path / "stray.txt").write_text("x")
        assert prune_old_sessions(tmp_path, max_age_sec=0) == 0
        assert (tmp_path / "stray.txt").exists()
