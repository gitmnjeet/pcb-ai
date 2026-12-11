"""
=========================================================
PCB Defect Detection

File : train_yolo.py

Purpose
-------
Train YOLO11 for PCB Defect Detection.

Input
-----
PCB_Combined Dataset

Output
------
Best YOLO Model
Training Metrics
Loss Curves
Evaluation Results
models/best.pt  — auto-promoted "production" copy + MANIFEST.json

Bug fixed here (read before touching validate())
---------------------------------------------------
validate() used to reconstruct the run directory as a hardcoded
guess: OUTPUT / RUN_NAME / "weights" / "best.pt". That is only
correct the FIRST time you ever train with a given run name.
Ultralytics auto-increments the folder (pcb_detector2,
pcb_detector3, ...) whenever the name already exists, so on any
retrain this guess silently points at a stale, older run's
weights instead of the one that just finished — while looking
like it worked, because the old file is still right there. This
is almost certainly how training/inference.py ended up with
"pcb_detector-3" hardcoded as its own guess: someone trained
three times and had to work out the real path by hand each time.

Fixed by reading the actual save directory back from the
trainer object instead of reconstructing it, and by having this
script auto-promote the result to a stable models/best.pt so
inference and validate() never need to guess a run folder name
again (see training/inference.py's resolve_model_path()).

Resume + multi_scale (see training/train_config.py for the details)
-------------------------------------------------------------------
--resume now finds runs/<run-name>*/weights/last.pt and resumes THAT. It
used to load the base checkpoint, which Ultralytics does not treat as
resumable — it logged a warning and quietly started over from epoch 0.
If the run it finds already finished (or can't be resumed), it now says
so and exits instead of silently training something else.

multi_scale is passed in the type the installed Ultralytics expects (a
0.5 fraction on current versions). A bare True is read as 1.0 there,
which sampled training image sizes from 32px up to 2x imgsz.

Usage
-----
    python training/train_yolo.py
    python training/train_yolo.py --epochs 150 --imgsz 800 --batch 8
    python training/train_yolo.py --resume                       # latest interrupted run
    python training/train_yolo.py --resume runs/pcb_detector/weights/last.pt

Author : Jasmeen
=========================================================
"""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import torch
import ultralytics
from ultralytics import YOLO

try:  # `python -m training.train_yolo` / imported as a package
    from training.train_config import (
        build_train_kwargs,
        installed_default_cfg,
        is_resumable_checkpoint,
        multi_scale_kwargs,
        resolve_resume_candidates,
    )
except ImportError:  # `python training/train_yolo.py` puts training/ itself on sys.path
    from train_config import (
        build_train_kwargs,
        installed_default_cfg,
        is_resumable_checkpoint,
        multi_scale_kwargs,
        resolve_resume_candidates,
    )

# ==========================================================
# Paths
# ==========================================================

ROOT = Path(__file__).resolve().parent.parent

DEFAULT_DATASET = ROOT / "dataset" / "PCB_Combined" / "data.yaml"
DEFAULT_MODEL = "yolo11s.pt"
OUTPUT = ROOT / "runs"
MODELS_DIR = ROOT / "models"
DEFAULT_RUN_NAME = "pcb_detector"

DEFAULT_DEVICE = 0 if torch.cuda.is_available() else "cpu"


# ==========================================================


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL,
                         help="Base checkpoint to fine-tune from, or a .pt to resume/continue training.")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--run-name", type=str, default=DEFAULT_RUN_NAME)
    parser.add_argument("--device", default=DEFAULT_DEVICE)
    parser.add_argument(
        "--resume", nargs="?", const="auto", default=None, metavar="LAST_PT",
        help=(
            "Resume an interrupted run. With no value, resumes the most recent "
            "resumable runs/<run-name>*/weights/last.pt; or pass the path to a "
            "specific last.pt. Other training flags are ignored when resuming "
            "(the checkpoint's own settings are used)."
        ),
    )
    parser.add_argument("--no-promote", action="store_true",
                         help="Skip copying the result to models/best.pt after training.")
    return parser.parse_args()


def print_configuration(args):
    print("=" * 60)
    print("PCB DEFECT DETECTOR TRAINING")
    print("=" * 60)
    print(f"Dataset   : {args.dataset}")
    print(f"Model     : {args.model}")
    print(f"Epochs    : {args.epochs}")
    print(f"ImageSize : {args.imgsz}")
    print(f"BatchSize : {args.batch}")
    print(f"Workers   : {args.workers}")
    print(f"Device    : {args.device}")
    print(f"Run name  : {args.run_name}")
    if args.resume:
        print(f"Resume    : {'latest last.pt' if args.resume == 'auto' else args.resume}")
    print("=" * 60)


# ==========================================================


def _save_dir_of(model, fallback: Path) -> Path:
    save_dir = getattr(getattr(model, "trainer", None), "save_dir", None)
    return Path(save_dir) if save_dir is not None else fallback


def resume_training(args) -> Path:
    """Resumes from a real training checkpoint, or exits with a clear
    reason. Never falls through to starting a different run."""

    candidates = resolve_resume_candidates(args.resume, OUTPUT, args.run_name)

    skipped = []
    for last in candidates:
        model = YOLO(str(last))

        # model.ckpt is what Ultralytics itself inspects to decide whether
        # a resume is possible; None means this version doesn't expose it,
        # in which case let Ultralytics decide.
        ckpt = getattr(model, "ckpt", None)
        if ckpt is not None and not is_resumable_checkpoint(ckpt):
            skipped.append(last)
            continue

        run_dir = last.parent.parent
        print(f"Resuming interrupted run from {last}")

        resume_kwargs = dict(
            resume=True,
            # The checkpoint stores absolute paths from the machine that
            # trained it (e.g. Colab's /content/...). Point the run back
            # at this checkout's folders.
            save_dir=str(run_dir),
            device=args.device,
            workers=args.workers,
        )
        if Path(args.dataset).exists():
            resume_kwargs["data"] = str(args.dataset)

        model.train(**resume_kwargs)
        return _save_dir_of(model, run_dir)

    listing = "\n".join(f"  - {p}" for p in skipped)
    raise SystemExit(
        "Nothing to resume: every matching checkpoint is already finished or "
        "has no optimizer state, so Ultralytics could only start a NEW run "
        "(which is not what --resume means).\n"
        f"{listing}\n"
        "Start a fresh run without --resume, or fine-tune from a finished run "
        "with `--model path/to/best.pt`."
    )


def train(args) -> Path:
    """Returns the actual save_dir Ultralytics used for this run
    (not a reconstructed guess — see module docstring)."""

    if args.resume:
        return resume_training(args)

    model = YOLO(args.model)

    train_kwargs = build_train_kwargs(args, OUTPUT)

    # multi_scale's type differs between Ultralytics versions (float fraction
    # now, bool before); pass whichever the installed version expects, or
    # nothing if it has no such argument. No blanket `except TypeError`
    # around the run: that would restart a long training run on any
    # unrelated TypeError.
    train_kwargs.update(multi_scale_kwargs(installed_default_cfg()))
    print(f"multi_scale: {train_kwargs.get('multi_scale', 'not supported by installed ultralytics')}")

    model.train(**train_kwargs)

    save_dir = getattr(getattr(model, "trainer", None), "save_dir", None)
    if save_dir is None:
        # Fallback for older/newer API shapes — still better than a
        # hardcoded guess, since we at least search for what was
        # actually just written on disk.
        candidates = sorted(
            (OUTPUT).glob(f"{args.run_name}*/weights/best.pt"),
            key=lambda p: p.stat().st_mtime, reverse=True,
        )
        save_dir = candidates[0].parent.parent if candidates else OUTPUT / args.run_name

    return Path(save_dir)


# ==========================================================


def validate(run_dir: Path, dataset: Path | None = None):
    print("\nRunning Validation...\n")

    weights = run_dir / "weights" / "best.pt"
    if not weights.exists():
        print(f"⚠ Expected weights at {weights} but they don't exist — skipping validation.")
        return None

    model = YOLO(weights)

    # Name the dataset explicitly. Without it Ultralytics reuses the path
    # baked into the checkpoint, which breaks when the run was trained on
    # another machine (e.g. Colab).
    val_kwargs = {}
    if dataset is not None and Path(dataset).exists():
        val_kwargs["data"] = str(dataset)
    metrics = model.val(**val_kwargs)

    print("\nValidation Complete\n")
    print(metrics)
    return metrics


# ==========================================================


def promote(run_dir: Path, args, metrics) -> None:
    """Copies the freshly trained best.pt to the stable
    models/best.pt location that training/inference.py's
    resolve_model_path() checks first, and writes a manifest so
    it's clear later which run/dataset/metrics produced it —
    without this, picking the right runs/*/weights/best.pt by
    hand is exactly the error-prone step that caused the
    hardcoded-path bug this script fixes elsewhere."""

    weights = run_dir / "weights" / "best.pt"
    if not weights.exists():
        print(f"⚠ No weights found at {weights} — nothing to promote.")
        return

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    dest = MODELS_DIR / "best.pt"
    shutil.copy2(weights, dest)

    metric_summary = {}
    if metrics is not None:
        try:
            box = metrics.box
            metric_summary = {
                "map50": round(float(box.map50), 4),
                "map50_95": round(float(box.map), 4),
                "precision": round(float(box.mp), 4),
                "recall": round(float(box.mr), 4),
            }
        except Exception:
            metric_summary = {"note": "metrics available but not in the expected shape; see runs dir directly."}

    manifest = {
        "promoted_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_run_dir": str(run_dir),
        "dataset": str(args.dataset),
        "base_model": args.model,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "ultralytics_version": getattr(ultralytics, "__version__", "unknown"),
        "resumed": bool(args.resume),
        "metrics": metric_summary,
        "metrics_note": (
            "Measured by model.val() on the dataset's validation split. "
            "This is NOT a held-out test score; run scripts/evaluate_model.py "
            "for per-class results on the test split."
        ),
    }
    (MODELS_DIR / "MANIFEST.json").write_text(json.dumps(manifest, indent=2))

    print(f"\n✅ Promoted {weights} -> {dest}")
    print(f"   Manifest written to {MODELS_DIR / 'MANIFEST.json'}")


# ==========================================================


def main():
    args = parse_args()
    print_configuration(args)

    run_dir = train(args)
    metrics = validate(run_dir, args.dataset)

    if not args.no_promote:
        promote(run_dir, args, metrics)

    print("\nTraining Finished Successfully.")
    print(f"Run directory: {run_dir}")


if __name__ == "__main__":
    main()
