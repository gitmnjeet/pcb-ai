"""
=========================================================
Training Configuration Helpers

Purpose
-------
Pure, dependency-free (no torch / ultralytics) building blocks
for training/train_yolo.py, split out so the logic that has
already gone wrong once can be unit-tested without a GPU.

Bugs fixed here
---------------
1. multi_scale=True was NOT "+/-50% image size".
   In current Ultralytics (verified against 8.4.227, the version
   that trained models/best.pt) `multi_scale` is a float: the
   fraction of imgsz to vary by. A bool is read as 1.0, so
   training sampled image sizes from one stride (32px) all the way
   up to 2 x imgsz — 32px to 1312px at imgsz=640 — instead of the
   documented 320-960px. Older Ultralytics versions treated the
   argument as a bool meaning +/-50%. multi_scale_kwargs() looks at
   the INSTALLED version's default config and passes the right
   type, instead of guessing. (The old code also wrapped the whole
   training run in `except TypeError`, which would have silently
   restarted a long run without multi_scale on any unrelated
   TypeError.)

2. --resume did not resume.
   It loaded the base checkpoint (yolo11s.pt) and set resume=True.
   Ultralytics only resumes from a *training* checkpoint that still
   holds epoch + optimizer state (runs/<name>/weights/last.pt) and,
   given anything else, logs a warning and quietly STARTS A NEW RUN
   FROM EPOCH 0. find_resume_candidates() locates last.pt, and
   is_resumable_checkpoint() lets the caller refuse loudly instead.
   Note a run that completed normally has its optimizer stripped
   from last.pt as well, so it cannot be resumed either.
=========================================================
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Mapping

# Documented intent of the project: vary training image size by +/-50%.
DEFAULT_MULTI_SCALE_FRACTION = 0.5


# ==========================================================
# multi_scale
# ==========================================================

def multi_scale_kwargs(
    default_cfg: Mapping | None,
    fraction: float = DEFAULT_MULTI_SCALE_FRACTION,
) -> dict:
    """Returns the `multi_scale` training kwarg in the form the installed
    Ultralytics expects, or {} if it has no such argument.

    default_cfg: ultralytics.cfg.DEFAULT_CFG_DICT (or any mapping of the
    default training arguments). Its default value reveals the type:
      float (0.0) -> modern: a fraction of imgsz   -> pass `fraction`
      bool (False) -> legacy: on/off meaning +/-50% -> pass True
      missing      -> unsupported                   -> pass nothing
    """

    if not 0.0 < fraction <= 1.0:
        raise ValueError(f"multi_scale fraction must be in (0, 1], got {fraction}")

    if not default_cfg or "multi_scale" not in default_cfg:
        return {}

    default = default_cfg["multi_scale"]
    if isinstance(default, bool):  # bool must be checked first: bool is an int subclass
        return {"multi_scale": True}
    return {"multi_scale": float(fraction)}


def installed_default_cfg() -> Mapping | None:
    """The installed Ultralytics' default training arguments, or None if
    it can't be imported (callers then simply omit multi_scale)."""
    try:
        from ultralytics.cfg import DEFAULT_CFG_DICT
        return DEFAULT_CFG_DICT
    except Exception:
        return None


# ==========================================================
# resume
# ==========================================================

def is_resumable_checkpoint(ckpt) -> bool:
    """True only for a checkpoint that still carries training state.
    Stripped weights (best.pt, a finished run's last.pt, pretrained
    yolo11s.pt) have epoch == -1 and no optimizer, and cannot be resumed."""
    if not isinstance(ckpt, dict):
        return False
    epoch = ckpt.get("epoch")
    return isinstance(epoch, int) and epoch >= 0 and ckpt.get("optimizer") is not None


def find_resume_candidates(runs_dir: Path, run_name: str) -> list[Path]:
    """All runs/<run_name>[N]/weights/last.pt, newest first.

    Ultralytics auto-numbers repeat runs (pcb_detector, pcb_detector2,
    ...), so match the bare name or the name plus digits — but not
    unrelated runs that merely share a prefix (pcb_detector_v2)."""

    runs_dir = Path(runs_dir)
    if not runs_dir.is_dir():
        return []

    pattern = re.compile(rf"^{re.escape(run_name)}\d*$")
    found = [
        d / "weights" / "last.pt"
        for d in runs_dir.iterdir()
        if d.is_dir() and pattern.match(d.name) and (d / "weights" / "last.pt").is_file()
    ]
    return sorted(found, key=lambda p: p.stat().st_mtime, reverse=True)


def resolve_resume_candidates(resume, runs_dir: Path, run_name: str) -> list[Path]:
    """`resume` is what the CLI gave --resume:
       "auto"          -> search runs_dir for this run name's last.pt files
       a path to .pt   -> exactly that file
    Raises FileNotFoundError with an actionable message if nothing matches."""

    if resume and resume != "auto":
        explicit = Path(resume)
        if not explicit.is_file():
            raise FileNotFoundError(f"--resume checkpoint does not exist: {explicit}")
        return [explicit]

    candidates = find_resume_candidates(runs_dir, run_name)
    if not candidates:
        raise FileNotFoundError(
            f"No resumable checkpoint found: looked for {Path(runs_dir) / (run_name + '*') / 'weights' / 'last.pt'}.\n"
            "Pass a specific file with `--resume path/to/last.pt`, or start a new run "
            "without --resume."
        )
    return candidates


# ==========================================================
# Training kwargs
# ==========================================================

def build_train_kwargs(args, output_dir: Path) -> dict:
    """Everything passed to model.train() for a fresh run, except
    multi_scale (see multi_scale_kwargs)."""

    return dict(
        data=str(args.dataset),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        project=str(output_dir),
        name=args.run_name,
        patience=args.patience,
        pretrained=True,
        optimizer="auto",
        lr0=0.01,
        cos_lr=True,
        cache=True,
        amp=True,
        plots=True,
        save=True,
        save_period=10,
        val=True,
        verbose=True,

        # ---- Augmentation, tuned for small-object PCB defects ----
        # Defects (mouse bites, spurs, pin-holes) are tiny relative
        # to the board, so scale variance during training matters
        # more than usual — keep it on. Shear/perspective are left
        # at 0: PCB photos are flat, rigid boards, so these would
        # just teach the model to expect distortions that don't
        # occur in real inspection photos.
        scale=0.5,
        degrees=5.0,       # small tolerance for camera tilt
        translate=0.1,
        shear=0.0,
        perspective=0.0,
        flipud=0.5,        # copper-trace patterns are meaningful
        fliplr=0.5,        # both ways up/mirrored; silkscreen text
                            # orientation doesn't matter for this task
        mixup=0.0,          # blending two boards tends to hurt tiny
                            # defect boundaries more than it helps
        copy_paste=0.0,     # ultralytics' copy_paste targets
                            # instance-segmentation masks; not a good
                            # fit for bbox-only detection labels here
    )
