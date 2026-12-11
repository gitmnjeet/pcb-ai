"""
=========================================================
PCB Report Utilities

Purpose
-------
Pure, Streamlit-free logic shared by the UI layer:
severity normalization, verdict/sorting logic, and the
Markdown report builder.

Why this file exists
---------------------
This logic used to live inline in app.py. That made it
untestable without booting a full Streamlit session (importing
app.py runs st.set_page_config() at import time) and meant the
same severity rules could drift from what the annotator draws.
Extracting it here means:

  - app.py and any future UI (CLI, API) share one source of
    truth for severity handling.
  - tests/test_report_utils.py can exercise it directly.

Author : Manjeet
=========================================================
"""

from __future__ import annotations

from collections import Counter, defaultdict

from services.defect_knowledge import canonical_class

SEVERITY_ORDER = ["Critical", "High", "Medium", "Low"]
SEVERITY_RANK = {s: i for i, s in enumerate(SEVERITY_ORDER)}
SEVERITY_RANK["Unknown"] = len(SEVERITY_ORDER)

# Every severity a defect can end up with, worst first, including the
# "we could not tell" bucket. UI code that counts or lists severities
# should iterate this, not SEVERITY_ORDER, or Unknown defects vanish
# from the summary.
ALL_SEVERITIES = SEVERITY_ORDER + ["Unknown"]

# Verdict labels (shared by the UI and the Markdown report).
VERDICT_PASS = "PASS"
VERDICT_PASS_MINOR = "PASS — MINOR ISSUES"
VERDICT_HOLD = "HOLD — REVIEW REQUIRED"
VERDICT_HOLD_MANUAL = "HOLD — MANUAL REVIEW REQUIRED"
VERDICT_FAIL = "FAIL"

# How the AI review of a detection's class compares to YOLO's class.
CLASS_CONFIRMED = "confirmed"
CLASS_CORRECTED = "corrected"
CLASS_UNREVIEWED = "unreviewed"

# Synonyms the model might drift into despite the prompt's constraint —
# normalized defensively so the UI never silently breaks on an
# unexpected string.
_SEVERITY_SYNONYMS = {
    "critical": "Critical", "severe": "Critical", "blocker": "Critical",
    "high": "High", "major": "High",
    "medium": "Medium", "moderate": "Medium",
    "low": "Low", "minor": "Low", "cosmetic": "Low",
}


def normalize_severity(raw) -> str:
    if not raw:
        return "Unknown"
    key = str(raw).strip().lower()
    if key in ("critical", "high", "medium", "low"):
        return key.capitalize()
    return _SEVERITY_SYNONYMS.get(key, "Unknown")


def pretty_class(name) -> str:
    """'mouse_bite' -> 'Mouse Bite' for display."""
    return str(name).replace("_", " ").title() if name else "—"


def _explanation_of(det) -> dict:
    exp = det.get("explanation") if isinstance(det, dict) else None
    return exp if isinstance(exp, dict) else {}


def severity_of(det) -> str:
    """A detection's severity, always one of ALL_SEVERITIES. Anything
    missing, malformed or unrecognised is 'Unknown' — never a guess."""
    return normalize_severity(_explanation_of(det).get("severity"))


def class_review(det: dict) -> dict:
    """Compares the YOLO-predicted class with the class Gemini reported
    after looking at the cropped image, WITHOUT replacing either.

    The prompt tells Gemini to correct the YOLO class when the image
    clearly shows something else, so the two can legitimately differ.
    Both are kept so a report is traceable to what the detector said
    and what the reviewer concluded.

    status:
      confirmed  - the AI-reviewed type matches the YOLO class
      corrected  - the AI-reviewed type differs; a human should check
      unreviewed - no AI review (fallback guidance, or Gemini gave no
                   usable type); this is NOT agreement
    """

    yolo_class = det.get("class") if isinstance(det, dict) else None
    review = {"yolo_class": yolo_class, "ai_class": None, "status": CLASS_UNREVIEWED}

    exp = _explanation_of(det)
    if not exp.get("ai_generated", True):
        return review

    ai_class = canonical_class(exp.get("defect_type"))
    if ai_class is None:
        return review

    review["ai_class"] = ai_class
    review["status"] = CLASS_CONFIRMED if ai_class == canonical_class(yolo_class) else CLASS_CORRECTED
    return review


def normalize_result(result: dict) -> dict:
    """Idempotent. Normalises every severity and records the YOLO-vs-AI
    class comparison on each detection, so the JSON report carries both."""
    for det in result.get("detections") or []:
        exp = _explanation_of(det)
        exp["severity"] = normalize_severity(exp.get("severity"))
        det["explanation"] = exp
        det["class_review"] = class_review(det)
    return result


def severity_counts(detections: list) -> Counter:
    return Counter(severity_of(d) for d in detections)


def overall_verdict(detections: list) -> tuple[str, str, str]:
    """Returns (label, color, message).

    Rule of thumb: uncertainty is never proof of safety. A defect whose
    severity is missing or unrecognised ("Unknown") blocks an automatic
    PASS and sends the board to manual review. Severities are normalised
    here rather than trusted, so a result that skipped normalize_result()
    cannot be waved through either.
    """
    if not detections:
        return VERDICT_PASS, "#2e8b57", "No defects detected on this board."

    counts = severity_counts(detections)

    if counts["Critical"]:
        return VERDICT_FAIL, "#c0392b", "Critical defect(s) found — do not release without rework."

    if counts["Unknown"]:
        n = counts["Unknown"]
        msg = (
            f"{n} defect(s) have a missing or unrecognised severity, so this board "
            "cannot be cleared automatically — inspect manually before release."
        )
        if counts["High"]:
            msg += f" {counts['High']} high-severity defect(s) also present."
        return VERDICT_HOLD_MANUAL, "#d9822b", msg

    if counts["High"]:
        return VERDICT_HOLD, "#d9822b", "High-severity defect(s) found — inspect before release."
    if counts["Medium"]:
        return VERDICT_HOLD, "#b8960c", "Medium-severity defect(s) found — recommended rework."
    return VERDICT_PASS_MINOR, "#2e8b57", "Only low-severity / cosmetic defects found."


def sorted_by_severity(detections: list) -> list:
    return sorted(detections, key=lambda d: SEVERITY_RANK.get(severity_of(d), 99))


def dedupe_labels(names: list) -> list:
    """Turns repeated filenames into unique, still-readable labels
    (e.g. two uploads named board.jpg -> 'board.jpg' and 'board.jpg (2)')."""
    counts = Counter(names)
    seen = defaultdict(int)
    labels = []
    for name in names:
        seen[name] += 1
        labels.append(name if counts[name] == 1 else f"{name} ({seen[name]})")
    return labels


def _class_review_line(review: dict) -> str:
    if review["status"] == CLASS_CONFIRMED:
        return f"{pretty_class(review['ai_class'])} — matches the YOLO prediction"
    if review["status"] == CLASS_CORRECTED:
        return (
            f"{pretty_class(review['ai_class'])} — ⚠ differs from the YOLO prediction; "
            "verify manually"
        )
    return "Not reviewed (AI review unavailable for this defect)"


def build_markdown_report(result: dict) -> str:
    detections = result.get("detections") or []
    label, _, message = overall_verdict(detections)
    settings = result.get("scan_settings", {})

    lines = [
        f"# PCB Inspection Report — {result.get('image', 'unknown')}",
        "",
        f"**Verdict:** {label} — {message}",
        f"**Total defects:** {result.get('total_defects', len(detections))}",
        f"**Processing time:** {result.get('pipeline_time_sec', '—')}s",
        f"**Scan settings:** {settings.get('imgsz', '—')}px"
        + (" · thorough (multi-view)" if settings.get("augment") else " · balanced")
        + (" · tiled" if settings.get("tiled") else "")
        + f" · confidence ≥ {settings.get('confidence', '—')} · IoU {settings.get('iou', '—')}",
        "",
    ]

    for det in sorted_by_severity(detections):
        exp = _explanation_of(det)
        review = class_review(det)
        severity = severity_of(det)
        ai_note = "" if exp.get("ai_generated", True) else " _(standard guidance — AI review unavailable for this defect)_"
        severity_text = (
            "Unknown — manual review required" if severity == "Unknown" else severity
        )
        lines += [
            f"## Defect #{det.get('id', '?')} — {pretty_class(det.get('class'))}{ai_note}",
            f"- **YOLO-predicted class:** {pretty_class(review['yolo_class'])}",
            f"- **AI-reviewed defect type:** {_class_review_line(review)}",
            f"- **Severity:** {severity_text}",
            f"- **Confidence:** {det.get('confidence', 0):.1%}",
            f"- **What's wrong:** {exp.get('explanation', 'N/A')}",
            f"- **Likely cause:** {exp.get('root_cause', 'N/A')}",
            f"- **Recommended fix:** {exp.get('recommended_fix', 'N/A')}",
            f"- **Prevention:** {exp.get('prevention', 'N/A')}",
            "",
        ]

    if not detections:
        lines.append("_No defects detected — board passed inspection._")

    return "\n".join(lines)
