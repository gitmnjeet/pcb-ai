# PCB Defect Inspector

AI-assisted visual inspection for printed circuit boards. Upload a board
photo, and the app finds copper-trace defects with a YOLO11 detector, then
uses Gemini Vision to explain each one in plain language — what's wrong,
why it probably happened, how severe it is, and how to fix it.

Detects six standard defect classes: `missing_hole`, `mouse_bite`,
`open_circuit`, `short`, `spur`, `spurious_copper`.

## Architecture

```
Board photo
    │
    ▼
YOLO11 detector (training/inference.py)
    │  single-pass, or tiled sliding-window for max recall
    ▼
Defect crops (services/crop_defects.py)
    │  contrast boost + upscale + sharpen
    ▼
Gemini Vision explanation (services/explanation_engine.py)
    │  falls back to services/defect_knowledge.py per-defect
    │  if a Gemini call fails — detections are never lost
    ▼
Streamlit UI (app.py) — annotated image, verdict, JSON/Markdown reports
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt -c constraints.txt   # constraints = the versions the tests ran against

cp .env.example .env
# edit .env and set GEMINI_API_KEY (https://aistudio.google.com/apikey)
```

You also need a trained model. Either:

- Train your own (see [Training](#training-a-model) below), or
- Drop an existing `best.pt` at `models/best.pt`, or point the
  `PCB_MODEL_PATH` environment variable at one.

Run the app:

```bash
streamlit run app.py
```

## Detection modes

The sidebar offers three scan modes, trading speed for recall:

| Mode | What it does | When to use it |
|---|---|---|
| **Balanced** | Single pass at 1280px | Good default |
| **Thorough** | 1536px + test-time augmentation (multi-view, ~2-3x slower) | Faint/uncertain defects |
| **Maximum recall (tiled scan)** | Splits large images into overlapping tiles, scans each at full detail, merges with NMS (slowest) | Tiny defects (mouse bites, spurs, pin-holes) on high-resolution photos where a whole-image resize would shrink them past recognition |

The **IoU** slider controls duplicate suppression everywhere, including the
final merge across tiles in tiled mode (it used to be fixed at 0.5 there).

## Dataset preparation

This project trains on a merge of DeepPCB + a standard 6-class PCB Defects
dataset. Expected layout:

```
dataset/
  DeepPCB.v1i.yolov11/{train,valid,test}/{images,labels}/ + data.yaml
  PCB Defects.v1i.yolov11/{train,valid,test}/{images,labels}/ + data.yaml
```

```bash
# 1. Confirm both datasets' class lists before merging
python scripts/check_classes.py

# 2. Merge into dataset/PCB_Combined, remapping DeepPCB's class ids to
#    the standard 6-class scheme. Refuses to proceed if either
#    dataset's actual class order doesn't match what the remap table
#    assumes, rather than silently mislabeling everything.
#    Each run rebuilds the output from scratch (so files dropped from a
#    source dataset don't linger); pass --no-clean to append instead.
python scripts/merge_datasets.py

# 3. Sanity-check the result: corrupt/missing/malformed labels, class
#    balance, and duplicate images leaking across train/valid/test.
python scripts/verify_dataset.py
```

`verify_dataset.py` exits `1` if anything is wrong, including a dataset that
isn't really there (missing folder or `data.yaml`, empty or missing `train`/
`valid` split, labels containing no objects). A missing `test` split is a
warning, but a loud one: without it there's no held-out evaluation.

## Training a model

```bash
python training/train_yolo.py
```

Useful flags: `--epochs`, `--imgsz`, `--batch`, `--model` (base checkpoint),
`--run-name`, `--resume`. Run `--help` for the full list.

**Resuming.** `--resume` continues the most recent interrupted
`runs/<run-name>*/weights/last.pt`; `--resume path/to/last.pt` picks one
explicitly. If the run already finished (a completed run's `last.pt` has its
optimizer state stripped) it stops and says so, rather than silently starting
over from epoch 0 as Ultralytics would. Other training flags are ignored when
resuming; the checkpoint's own settings are used.

**Multi-scale training** varies image size by ±50% (`multi_scale=0.5`). The
argument's type differs between Ultralytics versions and the old code passed a
bare `True`, which current versions read as `1.0` (sizes from 32px to 2×`imgsz`).
`training/train_config.py` passes whichever form the installed version expects.

Training auto-promotes the result to `models/best.pt` plus a
`models/MANIFEST.json` recording the dataset, config, and validation
metrics used — this is the file `training/inference.py` looks for first,
so the app always uses your latest trained model with no path editing.

Already have several past runs under `runs/` and want to pick a different
one without retraining?

```bash
python scripts/promote_model.py            # lists runs + their metrics, auto-picks best mAP50-95
python scripts/promote_model.py --run pcb_detector3
python scripts/promote_model.py --revalidate   # re-measure each best.pt instead of reading results.csv (slow)
```

The listed metrics come from each run's **best epoch** (the one `best.pt` was
saved from), not its last: a run that stops on patience trains on past its peak.

### Evaluating a model

The numbers recorded during training are validation-split averages. The
validation split is also what picked the best epoch, so they're optimistic,
and one average hides weak classes. For a result you can quote:

```bash
python scripts/evaluate_model.py                 # held-out TEST split (refuses if there isn't one)
python scripts/evaluate_model.py --split val     # allowed, but labelled "NOT held out"
```

It prints per-class precision / recall / AP50 / AP50-95, flags weak or
under-represented classes, and saves `evaluation.json` plus the confusion matrix
and PR curves under `evaluation/`. A held-out score is only meaningful if the
test images are independent of the training images, so run
`verify_dataset.py` first (it catches duplicates across splits).

### Model resolution order

`training/inference.py` looks for weights in this order: an explicit path
→ the `PCB_MODEL_PATH` env var → `models/best.pt` → the most recently
modified `runs/*/weights/best.pt`. You should rarely need to think about
this — it's mentioned here mainly so it's clear why the app doesn't need a
hardcoded run-folder name (an earlier version did, which broke every time
the project was retrained).

## Testing

```bash
pytest
```

Runs the full automated suite (~275 tests; no GPU, API key or dataset required).
Network calls are mocked, and the YOLO/torch layers are replaced by stand-ins
that follow the real API. `tests/test_app_flow.py` drives the real `app.py`
through Streamlit's `AppTest` harness, including a two-session cache-hit
regression test. `tests/test_pipeline.py` is
a separate **live** smoke test against real weights + a real Gemini call;
it's skipped automatically by `pytest` unless `ultralytics` is installed,
and can be run directly:

```bash
python tests/test_pipeline.py   # needs models/best.pt + GEMINI_API_KEY + test_images/test_img.jpg
```

## Project layout

```
app.py                       Streamlit UI
services/
  pipeline.py                 Orchestrates detection -> crop -> explanation
  crop_defects.py              Crops + enhances defect regions
  prompt_builder.py            Builds the Gemini prompt (interleaved text+images)
  gemini_service.py            Gemini API wrapper (retries, timeouts, JSON parsing)
  explanation_engine.py        Ties Gemini output to detections, with fallback
  defect_knowledge.py          Static per-class reference used for fallback + prompt hints
  image_quality.py             Blur/resolution/exposure pre-checks
  report_utils.py              Severity rules, verdict logic, YOLO-vs-AI class review, Markdown report
  uploads.py                   Cache-independent, content-addressed upload storage
training/
  inference.py                 YOLO detector, single-pass + tiled inference
  tiling.py                    Tile generation + class-aware NMS (pure, no ML deps)
  model_paths.py                Model path resolution (pure, no ML deps)
  train_config.py               Resume + multi_scale + kwargs helpers (pure, no ML deps)
  train_yolo.py                 Training entry point
scripts/
  check_classes.py              Compare class lists across dataset yamls
  merge_datasets.py             Merge + remap datasets into the standard scheme
  verify_dataset.py             Dataset integrity + leakage checks
  promote_model.py              Promote a past run's weights without retraining
  evaluate_model.py             Per-class metrics + confusion matrix on a held-out split
tests/                         Automated unit tests (pytest) + one live smoke test
```

## Notes on defect explanations

Every defect's explanation carries an `ai_generated` flag. If Gemini is
unavailable or returns something malformed for a specific defect, that
defect still shows up in the report — with standard reference guidance
from `services/defect_knowledge.py` instead of a live Gemini review, and
a small note in the UI saying so. A detection found by the YOLO model is
never dropped just because the explanation step had a bad moment.

### Verdict rules

The overall verdict is conservative: **uncertainty is never treated as safe.**

| Worst severity present | Verdict |
|---|---|
| none | PASS |
| Low only | PASS — MINOR ISSUES |
| Medium / High | HOLD — REVIEW REQUIRED |
| **Unknown** (missing or unrecognised) | **HOLD — MANUAL REVIEW REQUIRED** |
| Critical | FAIL |

### YOLO class vs. AI-reviewed type

Gemini is asked to correct the detector's class when the cropped image clearly
shows another defect. Both are kept and shown, so a report is traceable to what
the detector said and what the reviewer concluded: the UI and Markdown report
show each one, the JSON carries a `class_review` object
(`confirmed` / `corrected` / `unreviewed`), and a disagreement raises a
"verify manually" notice. `unreviewed` (fallback guidance, no AI type) is never
counted as agreement. The detection's own `class` field is never overwritten.

## Status and limitations

This is a solid prototype, **not a validated industrial QC system**.

- The model's recorded scores (`models/MANIFEST.json`) are validation-split
  figures that were not independently reproduced. mAP50 (0.96) is far above
  mAP50-95 (0.56), which points to loose boxes at stricter IoU.
- There are no per-class metrics or held-out test score on record. Run
  `scripts/evaluate_model.py` before quoting accuracy.
- `best.pt` was trained with the old `multi_scale=True`, which sampled image
  sizes far outside the intended range; retraining with the fixed script is
  likely worth comparing.
- Gemini's explanations are advisory. A detection never depends on them.

## Configuration reference

See `.env.example`. In short:

- `GEMINI_API_KEY` — required.
- `GEMINI_MODEL` — optional, overrides the default Gemini model (`gemini-3.8-flash`).
- `GEMINI_FALLBACK_MODEL` — optional; used once if the model id is rejected as
  not found (default `gemini-3.6-flash`; set empty to disable).
- `PCB_MODEL_PATH` — optional, points at a specific `.pt` file.
