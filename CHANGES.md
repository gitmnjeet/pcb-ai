# Changes — stability pass

Fixes for the issues in the project review, in the review's priority order.
Each fix has regression tests. I ran the new tests against the *original* source to
confirm they catch the old bugs (e.g. 17 of 23 verifier tests, 4 of 6 app-flow tests and
the cross-tile merge test fail there); tests that describe already-correct behaviour pass on both.

**Test suite:** 275 passed, 1 skipped (the live YOLO + Gemini smoke test, which
needs weights, a key and an image). Before this pass: 105 passed, 1 skipped.

## The eight items

| # | Issue | Fix | Where |
|---|---|---|---|
| 1 | Unknown severity produced **PASS** | Unknown now gives `HOLD — MANUAL REVIEW REQUIRED`, alone or mixed with Low/Medium/High; only Critical outranks it. Severities are normalised inside `overall_verdict()`, so an un-normalised or malformed result can't slip through either. `Unknown` is also counted in the UI summary (it was silently omitted). | `services/report_utils.py` |
| 2 | Cached function wrote the upload to disk | The write moved out of the `@st.cache_data` function into `persist_upload()`, called on every rerun. Files are named by content hash (no same-name collisions, no filename-as-path), written atomically, and self-heal if the temp dir is cleaned. Rendering now uses the already-decoded array, not a disk read. Old session folders are pruned. | `services/uploads.py`, `app.py` |
| 3 | Gemini's corrected class was ignored | UI, annotated image, Markdown and JSON show **both** the YOLO class and the AI-reviewed type with a `confirmed` / `corrected` / `unreviewed` status. Nothing overwrites `class`. Aliases ("short circuit" = `short`) don't cause false disagreement; fallback guidance counts as *unreviewed*, never as agreement. | `report_utils.py`, `defect_knowledge.py`, `pipeline.py`, `app.py` |
| 4 | Empty dataset verified "clean" | Missing dir / `data.yaml`, no class names, missing or empty `train`/`valid`, no labelled objects are blocking errors. Missing `test` is a loud warning. `main()` now exits `1` on failure (it always exited `0`). | `scripts/verify_dataset.py` |
| 5 | `--resume` and `multi_scale` | `--resume` now finds `runs/<name>*/weights/last.pt` (or takes a path) and refuses loudly if the run is finished. `multi_scale` is passed in the type the installed Ultralytics expects (`0.5`). The blanket `except TypeError` around the whole training run is gone. | `training/train_config.py`, `train_yolo.py` |
| 6 | Tiled NMS ignored the IoU setting | `merge_iou` defaults to the caller's `iou`; an explicit value still wins. | `training/inference.py` |
| 7 | Model selection / evaluation | `promote_model.py` uses the **best epoch's** metrics, with an opt-in `--revalidate`. New `evaluate_model.py` gives per-class P/R/AP, a confusion matrix and a held-out test score, and refuses to silently substitute the val split. | `scripts/` |
| 8 | Gemini config, repo hygiene | Default `gemini-3.8-flash` (verified GA in Google's docs) with a one-shot 404 fallback to `gemini-3.6-flash`; nested retries removed; `.env.example`, fixed `.gitignore`, `.gitattributes`, bounded `requirements.txt`, `constraints.txt`, `models/MANIFEST.json`; `.venv`/`.pytest_cache` dropped. | various |

Also fixed (found while doing the above): `merge_datasets.py` left stale files on
re-runs and copied non-image files; `google-genai` older than ~1.30 crashed at
startup (`HttpRetryOptions` missing, and the declared floor was `>=1.0.0`);
`use_container_width` is deprecated in current Streamlit (a version-tolerant
helper replaces it); a bad upload or failed model load now shows an error instead of a traceback.

## Findings worth knowing about

- **`multi_scale=True` was worse than the review described.** In Ultralytics
  8.4.227 (the version that trained `best.pt`) the argument is a float fraction, so
  `True` is read as `1.0`: training image sizes were sampled from 32px up to
  ~1280px instead of ±50% (320–960px). Verified against that release's source.
  `best.pt` records `multi_scale: True`. Retraining with the fix is worth a
  comparison; I have not done it, and I'm not claiming it explains the
  mAP50 0.96 vs mAP50-95 0.56 gap.
- **`--resume` didn't fail, it silently restarted.** On a non-resumable
  checkpoint Ultralytics logs a warning and trains a new run from epoch 0.
- **The checkpoint's own history confirms the `promote_model` bug.** `best.pt`
  stopped at epoch 81 of 100; its best epoch was 61 (mAP50-95 **0.565**), while
  the last epoch scored **0.497**. The old logic would have reported 0.497 for
  a model that scores 0.565.
- **`models/MANIFEST.json` is reconstructed** from metadata inside `best.pt`
  and says so. Its metrics are the same unreproduced validation figures.

## Behaviour changes to be aware of

- Tiled mode: the final merge now uses your IoU setting (default 0.40) instead of 0.5, so slightly more near-duplicates collapse.
- `merge_datasets.py` rebuilds `dataset/PCB_Combined` from scratch each run (`--no-clean` to append).
- `verify_dataset.py` exits non-zero on problems.
- `--resume` is now `--resume [LAST_PT]`.
- Default Gemini model changed; set `GEMINI_MODEL` to pin another.

## What was and wasn't verified

**Verified by running:** the full test suite; the real `app.py` under Streamlit's
`AppTest` (the original `app.py` crashes with `FileNotFoundError` on a second
session's cache hit, the fixed one doesn't); the real `google-genai` SDK types and
`APIError`; `.gitignore` rules in a scratch git repo; requirements/constraints
resolve under pip; the promote fix against the checkpoint's real 81-epoch history.

**Not verified here — please check on your machine:**

- Real YOLO inference, training, resume and `evaluate_model.py` against a real
  dataset. `torch` could not be installed in the review sandbox (disk), so
  those tests use stand-ins shaped from the Ultralytics 8.4.227 source.
- Live Gemini calls. No API key was available, so I could not check
  `gemini-3.8-flash`'s explanation quality on PCB crops, as the review suggested.
- The Windows / Python 3.14 environment you develop on.

**Not changed:** `models/best.pt` itself, the detection thresholds, the prompt, and the UI layout.

Still open: results (including Gemini fallbacks) are cached per image and
settings until the server restarts or "Clear session data" is pressed.
