"""
=========================================================
PCB Model Evaluation

Purpose
-------
Measure a trained detector the way a quality claim needs to be
backed up: per-class precision, recall, AP50 and AP50-95, a
confusion matrix, and a score on a HELD-OUT split.

Why this exists
---------------
The numbers stored in a checkpoint (and shown by promote_model.py)
come from the validation split — the same split early stopping and
"which epoch is best" were decided on — and are a single
class-averaged figure. Two things follow:

  * They are optimistic, because the model was selected on them.
  * An average hides the weak class. A model can post a high mAP50
    while one defect type is barely detected.

This script evaluates on the TEST split by default and refuses to
quietly substitute another split: if there is no test split it stops
and says so. --split val is available but is labelled "NOT held out"
in every output.

A held-out score is only honest if the test images are genuinely
independent of the training images. Run scripts/verify_dataset.py
first — it reports exact-duplicate images that appear in more than
one split, which silently inflate any score.

Reading the output
------------------
  mAP50      detection quality when a box only has to overlap the
             defect by 50% (IoU >= 0.50).
  mAP50-95   the same averaged over IoU 0.50-0.95, so it also rewards
             tight boxes. A large gap between the two means defects are
             being found but boxes are loose — fine for flagging a
             region, a concern if box position/size is relied on.
  Confusion  rows = predicted class, columns = ground truth,
  matrix     plus a "background" row/column for missed / spurious boxes.

Usage
-----
    python scripts/evaluate_model.py
    python scripts/evaluate_model.py --model models/best.pt --split test
    python scripts/evaluate_model.py --split val        # NOT held out
=========================================================
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = ROOT / "models" / "best.pt"
DEFAULT_DATA = ROOT / "dataset" / "PCB_Combined" / "data.yaml"
DEFAULT_OUT = ROOT / "evaluation"

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

# Heuristics used only to decide what to point out in the summary.
LARGE_LOCALIZATION_GAP = 0.30     # mAP50 - mAP50-95
LOW_RECALL = 0.80
FEW_INSTANCES = 30                # fewer ground-truth boxes than this = shaky estimate


# ==========================================================
# Split resolution
# ==========================================================

def resolve_split_dir(data: dict, yaml_path: Path, key: str) -> Path | None:
    """Where the images of `key` ('train' / 'val' / 'test') live, or None
    if data.yaml does not define it. Follows Ultralytics' rule (entries are
    relative to `path:`), but falls back to the yaml's own folder when an
    absolute `path:` no longer exists — a dataset built on another machine
    (e.g. Colab) and moved here still resolves."""

    entry = data.get(key)
    if not entry:
        return None
    if isinstance(entry, (list, tuple)):
        entry = entry[0]

    entry_path = Path(str(entry))
    if entry_path.is_absolute():
        return entry_path

    root = data.get("path")
    if root and Path(str(root)).is_absolute() and Path(str(root)).exists():
        return Path(str(root)) / entry_path
    return yaml_path.resolve().parent / entry_path


def count_images(directory: Path | None) -> int:
    if directory is None or not directory.is_dir():
        return 0
    return sum(1 for p in directory.iterdir() if p.suffix.lower() in IMG_EXTS)


def check_split(yaml_path: Path, split: str) -> tuple[str, bool, int]:
    """Returns (ultralytics_split_key, held_out, image_count) or raises
    SystemExit with an explanation. Never substitutes a different split."""

    if not yaml_path.is_file():
        raise SystemExit(f"data.yaml not found: {yaml_path}")
    with open(yaml_path, "r") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise SystemExit(f"{yaml_path} is empty or not a YAML mapping")

    key = {"valid": "val"}.get(split, split)
    if key not in ("val", "test"):
        raise SystemExit(f"--split must be 'test' or 'val', got '{split}'")

    directory = resolve_split_dir(data, yaml_path, key)
    n = count_images(directory)

    if n == 0:
        if key == "test":
            raise SystemExit(
                "There is no usable TEST split (no `test:` entry in data.yaml, or the "
                f"folder is missing/empty: {directory}).\n"
                "A held-out score needs images the model never trained on or was "
                "selected with. Add a test split (scripts/merge_datasets.py builds "
                "one if the sources have it), or pass --split val to evaluate on the "
                "validation split — that result is NOT held out and will be labelled so."
            )
        raise SystemExit(f"The '{key}' split has no images: {directory}")

    return key, key == "test", n


# ==========================================================
# Metrics extraction (pure — works on any object shaped like
# Ultralytics' DetMetrics, so it is unit-testable without it)
# ==========================================================

def _f(value) -> float:
    return round(float(value), 4)


def extract_overall(metrics) -> dict:
    box = metrics.box
    return {
        "precision": _f(box.mp),
        "recall": _f(box.mr),
        "map50": _f(box.map50),
        "map50_95": _f(box.map),
    }


def extract_per_class(metrics) -> list[dict]:
    """One row for EVERY class in the dataset. A class with no ground-truth
    boxes in the evaluated split has no AP at all; it is reported as such
    instead of being silently omitted (or shown as a misleading 0)."""

    names = dict(metrics.names)
    box = metrics.box
    nt = getattr(metrics, "nt_per_class", None)
    position_of = {int(cls_id): i for i, cls_id in enumerate(box.ap_class_index)}

    rows = []
    for cls_id in sorted(names):
        instances = int(nt[cls_id]) if nt is not None and cls_id < len(nt) else None
        row = {"class_id": int(cls_id), "class": names[cls_id], "instances": instances,
               "precision": None, "recall": None, "ap50": None, "ap50_95": None}
        if cls_id in position_of:
            p, r, ap50, ap = box.class_result(position_of[cls_id])
            row.update(precision=_f(p), recall=_f(r), ap50=_f(ap50), ap50_95=_f(ap))
        rows.append(row)
    return rows


def extract_confusion(metrics) -> dict | None:
    cm = getattr(metrics, "confusion_matrix", None)
    matrix = getattr(cm, "matrix", None)
    if matrix is None:
        return None
    names = [metrics.names[i] for i in sorted(metrics.names)]
    return {
        "labels": names + ["background"],
        "orientation": "rows = predicted class, columns = ground-truth class",
        "matrix": [[int(v) for v in row] for row in matrix.tolist()],
    }


def build_findings(overall: dict, rows: list[dict]) -> list[str]:
    """Plain-language observations worth acting on. Observations, not verdicts."""

    out = []

    gap = overall["map50"] - overall["map50_95"]
    if gap > LARGE_LOCALIZATION_GAP:
        out.append(
            f"mAP50 ({overall['map50']:.3f}) is {gap:.2f} above mAP50-95 ({overall['map50_95']:.3f}): "
            "defects are mostly found, but boxes are loose at stricter IoU. Check box "
            "localisation (label quality, input size) before relying on exact positions."
        )

    scored = [r for r in rows if r["ap50_95"] is not None]
    if scored:
        weakest = min(scored, key=lambda r: r["ap50_95"])
        best = max(scored, key=lambda r: r["ap50_95"])
        if weakest is not best:
            out.append(
                f"Weakest class: {weakest['class']} (AP50-95 {weakest['ap50_95']:.3f}, "
                f"recall {weakest['recall']:.3f}); strongest: {best['class']} "
                f"(AP50-95 {best['ap50_95']:.3f}). The overall average hides this spread."
            )

    for r in scored:
        if r["recall"] < LOW_RECALL:
            out.append(f"{r['class']}: recall {r['recall']:.3f} — roughly "
                       f"{(1 - r['recall']) * 100:.0f}% of these defects are missed at the evaluation threshold.")

    for r in rows:
        if r["instances"] == 0:
            out.append(f"{r['class']}: NO examples in this split, so it was not evaluated at all.")
        elif r["instances"] is not None and r["instances"] < FEW_INSTANCES:
            out.append(f"{r['class']}: only {r['instances']} example(s) in this split — "
                       "its scores are a shaky estimate.")
    return out


def format_table(rows: list[dict], overall: dict) -> str:
    def cell(v, width=9):
        return f"{'—':>{width}}" if v is None else f"{v:>{width}.3f}"

    lines = [
        f"{'Class':<18}{'Instances':>10}{'Precision':>11}{'Recall':>9}{'AP50':>9}{'AP50-95':>10}",
        "-" * 67,
    ]
    for r in rows:
        inst = "—" if r["instances"] is None else str(r["instances"])
        lines.append(f"{r['class']:<18}{inst:>10}{cell(r['precision'], 11)}{cell(r['recall'])}"
                     f"{cell(r['ap50'])}{cell(r['ap50_95'], 10)}")
    lines.append("-" * 67)
    lines.append(f"{'ALL (mean)':<18}{'':>10}{overall['precision']:>11.3f}{overall['recall']:>9.3f}"
                 f"{overall['map50']:>9.3f}{overall['map50_95']:>10.3f}")
    return "\n".join(lines)


def fingerprint(path: Path) -> dict:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return {"path": str(path), "sha256": h.hexdigest(), "size_bytes": path.stat().st_size}


# ==========================================================
# CLI
# ==========================================================

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--split", default="test", choices=["test", "val", "valid"],
                        help="'test' (default, held out) or 'val' (NOT held out).")
    parser.add_argument("--imgsz", type=int, default=640, help="Evaluation size (default: the training size).")
    parser.add_argument("--conf", type=float, default=0.001,
                        help="Confidence floor. Keep it low: mAP is computed over the whole PR curve.")
    parser.add_argument("--iou", type=float, default=0.6, help="NMS IoU used while evaluating.")
    parser.add_argument("--device", default=None)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    if not args.model.is_file():
        raise SystemExit(f"Model not found: {args.model}")

    split_key, held_out, n_images = check_split(args.data, args.split)

    print("=" * 67)
    print("PCB MODEL EVALUATION")
    print("=" * 67)
    print(f"Model   : {args.model}")
    print(f"Split   : {split_key} ({n_images} images)")
    if held_out:
        print("Held out: yes (test split)")
    else:
        print("Held out: NO — this is the validation split the model was selected on;")
        print("          treat the numbers as optimistic.")
    print()

    from ultralytics import YOLO  # lazy: the helpers above need no ML stack

    model = YOLO(str(args.model))
    val_kwargs = dict(data=str(args.data), split=split_key, imgsz=args.imgsz, conf=args.conf,
                      iou=args.iou, plots=True, project=str(args.out), name=f"{args.model.stem}_{split_key}")
    if args.device is not None:
        val_kwargs["device"] = args.device
    metrics = model.val(**val_kwargs)

    overall = extract_overall(metrics)
    rows = extract_per_class(metrics)
    findings = build_findings(overall, rows)

    print("\n" + format_table(rows, overall))
    if findings:
        print("\nWorth a look:")
        for line in findings:
            print(f"  - {line}")

    save_dir = Path(getattr(metrics, "save_dir", args.out))
    report = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": fingerprint(args.model),
        "data": str(args.data),
        "split": split_key,
        "held_out": held_out,
        "images": n_images,
        "settings": {"imgsz": args.imgsz, "conf": args.conf, "iou": args.iou},
        "overall": overall,
        "per_class": rows,
        "confusion_matrix": extract_confusion(metrics),
        "findings": findings,
        "plots_dir": str(save_dir),
    }
    save_dir.mkdir(parents=True, exist_ok=True)
    report_path = save_dir / "evaluation.json"
    report_path.write_text(json.dumps(report, indent=2))

    print(f"\nReport        : {report_path}")
    print(f"Confusion plot: {save_dir / 'confusion_matrix.png'} (and PR/F1 curves alongside)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
