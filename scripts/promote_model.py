"""
=========================================================
PCB Model Promoter

Purpose
-------
List every past training run under runs/, show its validation
metrics, and copy a chosen run's best.pt to the stable
models/best.pt location that training/inference.py's
resolve_model_path() checks first.

Bug fixed: which metrics were being shown
-----------------------------------------
This used to read the LAST row of results.csv. But best.pt is not
the last epoch — Ultralytics saves it from the epoch with the best
fitness (in current versions, exactly mAP50-95), and a run that
stops on patience keeps training for up to `patience` more epochs
past that peak. So the numbers displayed, and the auto-selection
built on them, described a different model from the file being
promoted, and a run could rank above or below another for the wrong
reason.

Now:
  - By default the metrics come from the results.csv row of the
    BEST epoch (highest mAP50-95, mAP50 as tie-break) — the epoch
    best.pt was saved from.
  - --revalidate re-measures each run's actual best.pt with
    model.val() instead of trusting results.csv. Slower (loads the
    model, runs the validation split) but independent of the CSV.

Either way these are VALIDATION-split numbers, the same split that
early stopping and checkpoint choice already used, so they are
optimistic. For an honest score, run scripts/evaluate_model.py on the
held-out test split.

Usage
-----
    python scripts/promote_model.py                 # list runs, auto-picks best mAP50-95
    python scripts/promote_model.py --list           # list only, promote nothing
    python scripts/promote_model.py --run pcb_detector3
    python scripts/promote_model.py --revalidate     # re-measure each best.pt (slow)
=========================================================
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = ROOT / "runs"
MODELS_DIR = ROOT / "models"
DEFAULT_DATA = ROOT / "dataset" / "PCB_Combined" / "data.yaml"

NOT_MEASURED = -1.0


def find_runs() -> list[Path]:
    if not RUNS_DIR.exists():
        return []
    return sorted(
        (p.parent.parent for p in RUNS_DIR.glob("*/weights/best.pt")),
        key=lambda p: (p / "weights" / "best.pt").stat().st_mtime,
        reverse=True,
    )


def _to_float(value) -> float | None:
    try:
        number = float(str(value).strip())
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _classify_columns(header: list[str]) -> dict[str, str]:
    """Maps our metric names to this results.csv's actual column names
    (Ultralytics pads headers with spaces and decorates them: ' metrics/mAP50-95(B)')."""

    columns: dict[str, str] = {}
    for raw in header:
        low = raw.strip().lower()
        if low.startswith("val/") or "loss" in low:
            continue
        if "map50-95" in low or "map50_95" in low:
            columns.setdefault("map50_95", raw)
        elif "map50" in low:
            columns.setdefault("map50", raw)
        elif "precision" in low:
            columns.setdefault("precision", raw)
        elif "recall" in low:
            columns.setdefault("recall", raw)
        elif low == "epoch":
            columns.setdefault("epoch", raw)
    return columns


def read_best_epoch_metrics(run_dir: Path) -> dict:
    """Metrics from the results.csv row of the epoch best.pt was saved from:
    highest mAP50-95, with mAP50 breaking ties. Returns {} if there is no
    usable results.csv."""

    csv_path = run_dir / "results.csv"
    if not csv_path.exists():
        return {}

    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        header = reader.fieldnames or []
    if not rows:
        return {}

    columns = _classify_columns(header)
    if "map50_95" not in columns:
        return {}

    def score(row):
        m = _to_float(row.get(columns["map50_95"]))
        m50 = _to_float(row.get(columns.get("map50", ""), None))
        return (m if m is not None else NOT_MEASURED, m50 if m50 is not None else NOT_MEASURED)

    best_row = max(rows, key=score)
    if score(best_row)[0] == NOT_MEASURED:
        return {}

    out = {"source": "results.csv, best epoch"}
    for name in ("map50_95", "map50", "precision", "recall"):
        if name in columns:
            value = _to_float(best_row.get(columns[name]))
            if value is not None:
                out[name] = round(value, 4)
    if "epoch" in columns:
        epoch = _to_float(best_row.get(columns["epoch"]))
        if epoch is not None:
            out["best_epoch"] = int(epoch)
    out["epochs_trained"] = len(rows)
    return out


def revalidate(run_dir: Path, data: Path, split: str = "val") -> dict:
    """Re-measures the run's actual best.pt with Ultralytics instead of
    trusting results.csv. Imported lazily so the rest of this script
    needs no ML stack."""

    from ultralytics import YOLO

    model = YOLO(str(run_dir / "weights" / "best.pt"))
    metrics = model.val(data=str(data), split=split, plots=False, verbose=False)
    box = metrics.box
    return {
        "source": f"model.val() on best.pt, split={split}",
        "map50_95": round(float(box.map), 4),
        "map50": round(float(box.map50), 4),
        "precision": round(float(box.mp), 4),
        "recall": round(float(box.mr), 4),
    }


def map_value(metrics: dict) -> float:
    value = metrics.get("map50_95")
    return float(value) if isinstance(value, (int, float)) else NOT_MEASURED


def select_best(run_metrics: dict[Path, dict]) -> Path | None:
    """The run with the highest mAP50-95. Runs with no usable metrics are
    never chosen over a run that has some; None if nothing was measurable."""

    measured = {run: map_value(m) for run, m in run_metrics.items() if map_value(m) > NOT_MEASURED}
    if not measured:
        return None
    return max(measured, key=measured.get)


def promote(run_dir: Path, metrics: dict | None = None, promoted_via: str = "scripts/promote_model.py (manual)"):
    weights = run_dir / "weights" / "best.pt"
    if not weights.exists():
        print(f"⚠ No weights at {weights}")
        return False

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    dest = MODELS_DIR / "best.pt"
    shutil.copy2(weights, dest)

    manifest = {
        "promoted_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_run_dir": str(run_dir),
        "metrics": metrics if metrics is not None else read_best_epoch_metrics(run_dir),
        "metrics_note": (
            "Validation-split numbers (the split used for early stopping and "
            "checkpoint choice), so optimistic. Run scripts/evaluate_model.py "
            "for held-out test-split results."
        ),
        "promoted_via": promoted_via,
    }
    (MODELS_DIR / "MANIFEST.json").write_text(json.dumps(manifest, indent=2))

    print(f"✅ Promoted {weights} -> {dest}")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=str, default=None, help="Run folder name under runs/, e.g. pcb_detector3")
    parser.add_argument("--list", action="store_true", help="List runs and exit without promoting anything.")
    parser.add_argument("--revalidate", action="store_true",
                        help="Re-measure each run's best.pt with model.val() instead of reading results.csv (slow).")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="data.yaml used by --revalidate.")
    parser.add_argument("--split", default="val", help="Dataset split used by --revalidate (default: val).")
    args = parser.parse_args()

    runs = find_runs()
    if not runs:
        print(f"No runs with weights/best.pt found under {RUNS_DIR}")
        return 0 if args.list else 1

    run_metrics: dict[Path, dict] = {}
    for run in runs:
        if args.revalidate:
            try:
                run_metrics[run] = revalidate(run, args.data, args.split)
            except Exception as e:  # one broken run must not stop the listing
                print(f"⚠ Could not re-validate {run.name}: {e}")
                run_metrics[run] = {}
        else:
            run_metrics[run] = read_best_epoch_metrics(run)

    print("\nAvailable runs (most recent first):\n")
    for run in runs:
        m = run_metrics[run]
        shown = {k: v for k, v in m.items() if k != "source"}
        metrics_str = ", ".join(f"{k}={v}" for k, v in shown.items()) or "no usable metrics"
        print(f"  {run.name:<20} {metrics_str}")
    print("\n(Validation-split numbers — optimistic; use scripts/evaluate_model.py for a held-out score.)")

    if args.list:
        return 0

    if args.run:
        chosen = next((r for r in runs if r.name == args.run), None)
        if chosen is None:
            print(f"\n⚠ Run '{args.run}' not found under {RUNS_DIR}")
            return 1
    else:
        chosen = select_best(run_metrics)
        if chosen is None:
            print("\n⚠ None of the runs has usable metrics, so none can be auto-selected. "
                  "Pick one explicitly with --run NAME.")
            return 1
        print(f"\nNo --run given — auto-selecting best mAP50-95: {chosen.name}")

    print()
    ok = promote(chosen, run_metrics[chosen] or None,
                 "scripts/promote_model.py (manual, revalidated)" if args.revalidate else "scripts/promote_model.py (manual)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
