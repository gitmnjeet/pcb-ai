"""
=========================================================
Upload Persistence

Purpose
-------
The inspection pipeline reads images from disk, so an uploaded
file has to be written somewhere first. This module owns that
step, and it is deliberately NOT part of any cached function.

Bug this fixes
--------------
The file used to be written inside a function decorated with
@st.cache_data. On a cache hit Streamlit returns the stored
result WITHOUT running the function body, so the write never
happened for the current session. Two users uploading the same
board (or one user after "Clear session data") then got a valid
cached result but no image on disk, and rendering crashed.

Rules that make it safe
-----------------------
- persist_upload() is idempotent and cheap: call it on every
  Streamlit rerun and it only writes when the file is missing or
  the wrong size, so a deleted or cleaned-up temp dir heals
  itself on the next rerun.
- Files are named by content hash, never by the user's filename.
  Same-named uploads with different content cannot collide, and
  a hostile filename ("../../x") can never become a path. Only
  the extension is kept, and only if it is a known image type.
- Writes go to a temp file and are moved into place atomically,
  so a concurrent reader never sees a half-written image.

Pure standard library — no Streamlit, no cv2 — so it is
unit-testable in isolation.
=========================================================
"""

from __future__ import annotations

import hashlib
import os
import shutil
import time
from pathlib import Path

ALLOWED_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
DEFAULT_SUFFIX = ".png"  # cv2 sniffs the real format from content, not the extension

# Session folders older than this are removed when a new session starts.
DEFAULT_MAX_SESSION_AGE_SEC = 24 * 3600


def content_hash(data: bytes) -> str:
    """Stable identity of an upload; used for both the filename and
    the inspection cache key."""
    return hashlib.sha256(data).hexdigest()


def _safe_suffix(filename: str | None) -> str:
    suffix = Path(filename or "").suffix.lower()
    return suffix if suffix in ALLOWED_SUFFIXES else DEFAULT_SUFFIX


def persist_upload(session_dir, data: bytes, filename: str | None = None) -> tuple[Path, str]:
    """Ensures `data` exists on disk under `session_dir` and returns
    (path, content_hash). Safe to call on every rerun."""

    session_dir = Path(session_dir)
    session_dir.mkdir(parents=True, exist_ok=True)

    digest = content_hash(data)
    dest = session_dir / f"{digest[:32]}{_safe_suffix(filename)}"

    try:
        if dest.stat().st_size == len(data):
            return dest, digest
    except FileNotFoundError:
        pass

    tmp = dest.with_name(f"{dest.name}.{os.getpid()}.tmp")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)

    return dest, digest


def prune_old_sessions(
    sessions_root,
    max_age_sec: float = DEFAULT_MAX_SESSION_AGE_SEC,
    keep=None,
    now: float | None = None,
) -> int:
    """Deletes session folders under `sessions_root` that have not
    been touched for `max_age_sec`, so a long-running server doesn't
    fill its temp disk. Returns how many were removed.

    Safe even if it removes a session that is technically still open:
    persist_upload() recreates whatever that session needs on its
    next rerun.
    """

    root = Path(sessions_root)
    if not root.is_dir():
        return 0

    now = time.time() if now is None else now
    keep_path = Path(keep).resolve() if keep else None
    removed = 0

    for child in root.iterdir():
        if not child.is_dir():
            continue
        if keep_path is not None and child.resolve() == keep_path:
            continue
        try:
            if now - child.stat().st_mtime > max_age_sec:
                shutil.rmtree(child, ignore_errors=True)
                removed += 1
        except OSError:
            continue

    return removed
