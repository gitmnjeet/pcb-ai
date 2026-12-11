from services.report_utils import (
    ALL_SEVERITIES,
    CLASS_CONFIRMED,
    CLASS_CORRECTED,
    CLASS_UNREVIEWED,
    class_review,
    normalize_severity,
    normalize_result,
    overall_verdict,
    pretty_class,
    severity_counts,
    sorted_by_severity,
    dedupe_labels,
    build_markdown_report,
)


def _det(id_, cls, conf, severity, ai_generated=True):
    return {
        "id": id_,
        "class": cls,
        "confidence": conf,
        "bbox": {"x1": 0, "y1": 0, "x2": 10, "y2": 10},
        "explanation": {
            "severity": severity,
            "explanation": "e", "root_cause": "r",
            "recommended_fix": "f", "prevention": "p",
            "ai_generated": ai_generated,
        },
    }


class TestNormalizeSeverity:
    def test_exact_matches(self):
        assert normalize_severity("Critical") == "Critical"
        assert normalize_severity("high") == "High"
        assert normalize_severity("MEDIUM") == "Medium"
        assert normalize_severity("low") == "Low"

    def test_synonyms(self):
        assert normalize_severity("severe") == "Critical"
        assert normalize_severity("major") == "High"
        assert normalize_severity("moderate") == "Medium"
        assert normalize_severity("cosmetic") == "Low"

    def test_unknown_and_empty(self):
        assert normalize_severity(None) == "Unknown"
        assert normalize_severity("") == "Unknown"
        assert normalize_severity("banana") == "Unknown"


class TestNormalizeResult:
    def test_normalizes_all_detections_in_place(self):
        result = {"detections": [_det(1, "spur", 0.9, "severe"), _det(2, "short", 0.8, "blocker")]}
        out = normalize_result(result)
        assert out["detections"][0]["explanation"]["severity"] == "Critical"
        assert out["detections"][1]["explanation"]["severity"] == "Critical"

    def test_handles_missing_explanation(self):
        result = {"detections": [{"id": 1, "class": "spur", "confidence": 0.5, "bbox": {}}]}
        out = normalize_result(result)
        assert out["detections"][0]["explanation"]["severity"] == "Unknown"


class TestOverallVerdict:
    def test_no_detections_is_pass(self):
        label, color, msg = overall_verdict([])
        assert label == "PASS"

    def test_critical_dominates(self):
        dets = [_det(1, "short", 0.9, "Low"), _det(2, "open_circuit", 0.9, "Critical")]
        label, _, _ = overall_verdict(dets)
        assert label == "FAIL"

    def test_high_without_critical(self):
        dets = [_det(1, "short", 0.9, "High"), _det(2, "spur", 0.9, "Low")]
        label, _, _ = overall_verdict(dets)
        assert "HOLD" in label

    def test_only_low_passes_with_note(self):
        dets = [_det(1, "spur", 0.9, "Low")]
        label, _, _ = overall_verdict(dets)
        assert label == "PASS — MINOR ISSUES"


class TestUnknownSeverityNeverPasses:
    """Regression: an Unknown severity used to fall through every check and
    come out as 'PASS — MINOR ISSUES'. Uncertainty is not proof of safety."""

    def test_only_unknown_requires_manual_review(self):
        label, _, msg = overall_verdict([_det(1, "short", 0.9, "Unknown")])
        assert label == "HOLD — MANUAL REVIEW REQUIRED"
        assert "PASS" not in label
        assert "manually" in msg

    def test_low_plus_unknown_is_not_a_pass(self):
        dets = [_det(1, "spur", 0.9, "Low"), _det(2, "short", 0.9, "Unknown")]
        label, _, _ = overall_verdict(dets)
        assert label == "HOLD — MANUAL REVIEW REQUIRED"

    def test_medium_plus_unknown_needs_manual_review(self):
        dets = [_det(1, "spur", 0.9, "Medium"), _det(2, "short", 0.9, "Unknown")]
        assert overall_verdict(dets)[0] == "HOLD — MANUAL REVIEW REQUIRED"

    def test_high_plus_unknown_mentions_both(self):
        dets = [_det(1, "spur", 0.9, "High"), _det(2, "short", 0.9, "Unknown")]
        label, _, msg = overall_verdict(dets)
        assert label == "HOLD — MANUAL REVIEW REQUIRED"
        assert "high-severity" in msg

    def test_critical_still_outranks_unknown(self):
        dets = [_det(1, "short", 0.9, "Unknown"), _det(2, "short", 0.9, "Critical")]
        assert overall_verdict(dets)[0] == "FAIL"

    def test_unnormalized_garbage_severity_is_treated_as_unknown(self):
        # A result that never went through normalize_result() must not slip
        # past as safe just because nobody normalised it first.
        for raw in ["banana", "N/A", "", None, 3, "  "]:
            dets = [_det(1, "spur", 0.9, raw)]
            assert overall_verdict(dets)[0] == "HOLD — MANUAL REVIEW REQUIRED", raw

    def test_missing_or_null_explanation_is_treated_as_unknown(self):
        for det in [{"id": 1, "class": "spur"}, {"id": 1, "class": "spur", "explanation": None}, "junk"]:
            assert overall_verdict([det])[0] == "HOLD — MANUAL REVIEW REQUIRED"

    def test_synonyms_are_still_understood_without_normalization(self):
        assert overall_verdict([_det(1, "x", 0.9, "severe")])[0] == "FAIL"
        assert overall_verdict([_det(1, "x", 0.9, "cosmetic")])[0] == "PASS — MINOR ISSUES"

    def test_genuinely_clean_results_still_pass(self):
        assert overall_verdict([])[0] == "PASS"
        assert overall_verdict([_det(1, "spur", 0.9, "Low")])[0] == "PASS — MINOR ISSUES"


class TestSeverityCounts:
    def test_unknown_is_counted_and_listed_last(self):
        dets = [_det(1, "a", 0.9, "Low"), _det(2, "b", 0.9, "banana"), _det(3, "c", 0.9, "Low")]
        counts = severity_counts(dets)
        assert counts["Low"] == 2 and counts["Unknown"] == 1
        assert ALL_SEVERITIES[-1] == "Unknown"
        assert sum(counts[s] for s in ALL_SEVERITIES) == len(dets)  # nothing uncounted


class TestClassReview:
    """Regression: Gemini's corrected defect_type was stored but never
    shown. Both classes must be reported and neither may overwrite the other."""

    def _with_type(self, yolo, ai, ai_generated=True):
        det = _det(1, yolo, 0.9, "High", ai_generated=ai_generated)
        det["explanation"]["defect_type"] = ai
        return det

    def test_confirmed_when_same(self):
        r = class_review(self._with_type("short", "short"))
        assert r == {"yolo_class": "short", "ai_class": "short", "status": CLASS_CONFIRMED}

    def test_corrected_when_different_keeps_both(self):
        r = class_review(self._with_type("mouse_bite", "spur"))
        assert r["status"] == CLASS_CORRECTED
        assert r["yolo_class"] == "mouse_bite"  # original prediction preserved
        assert r["ai_class"] == "spur"

    def test_formatting_and_aliases_do_not_cause_false_disagreement(self):
        for yolo, ai in [("mouse_bite", "Mouse Bite"), ("short", "Short circuit"),
                         ("open_circuit", "open"), ("missing_hole", "pin-hole"),
                         ("spurious_copper", "Spurious Copper")]:
            assert class_review(self._with_type(yolo, ai))["status"] == CLASS_CONFIRMED, (yolo, ai)

    def test_fallback_guidance_is_unreviewed_not_agreement(self):
        r = class_review(self._with_type("short", "short", ai_generated=False))
        assert r["status"] == CLASS_UNREVIEWED and r["ai_class"] is None

    def test_missing_or_na_defect_type_is_unreviewed(self):
        for ai in [None, "", "N/A", "unknown"]:
            assert class_review(self._with_type("short", ai))["status"] == CLASS_UNREVIEWED, ai

    def test_never_raises_on_malformed_detection(self):
        assert class_review({})["status"] == CLASS_UNREVIEWED
        assert class_review({"class": "short", "explanation": None})["status"] == CLASS_UNREVIEWED

    def test_normalize_result_records_review_and_keeps_original_class(self):
        det = self._with_type("mouse_bite", "spur")
        out = normalize_result({"detections": [det]})
        d = out["detections"][0]
        assert d["class"] == "mouse_bite"
        assert d["explanation"]["defect_type"] == "spur"
        assert d["class_review"]["status"] == CLASS_CORRECTED

    def test_normalize_result_is_idempotent(self):
        result = {"detections": [self._with_type("mouse_bite", "spur")]}
        once = normalize_result(result)
        snapshot = repr(once)
        assert repr(normalize_result(once)) == snapshot

    def test_pretty_class(self):
        assert pretty_class("mouse_bite") == "Mouse Bite"
        assert pretty_class(None) == "—"


class TestMarkdownShowsBothClasses:
    def _result(self, yolo, ai, severity="High", ai_generated=True):
        det = _det(1, yolo, 0.9, severity, ai_generated=ai_generated)
        det["explanation"]["defect_type"] = ai
        return {"image": "b.jpg", "total_defects": 1, "pipeline_time_sec": 1,
                "scan_settings": {}, "detections": [det]}

    def test_disagreement_is_flagged_with_both_names(self):
        md = build_markdown_report(self._result("mouse_bite", "spur"))
        assert "YOLO-predicted class:** Mouse Bite" in md
        assert "AI-reviewed defect type:** Spur" in md
        assert "differs from the YOLO prediction" in md

    def test_agreement(self):
        md = build_markdown_report(self._result("short", "short"))
        assert "matches the YOLO prediction" in md

    def test_unreviewed(self):
        md = build_markdown_report(self._result("short", "short", ai_generated=False))
        assert "Not reviewed" in md

    def test_unknown_severity_is_explicit_and_verdict_is_hold(self):
        md = build_markdown_report(self._result("short", "short", severity="banana"))
        assert "HOLD — MANUAL REVIEW REQUIRED" in md
        assert "Unknown — manual review required" in md
        assert "**Verdict:** PASS" not in md

    def test_tolerates_missing_keys(self):
        md = build_markdown_report({"detections": []})
        assert "No defects detected" in md


class TestSortedBySeverity:
    def test_critical_first(self):
        dets = [_det(1, "spur", 0.9, "Low"), _det(2, "short", 0.9, "Critical"), _det(3, "x", 0.9, "Medium")]
        ordered = sorted_by_severity(dets)
        assert [d["id"] for d in ordered] == [2, 3, 1]

    def test_unknown_sorts_last(self):
        dets = [_det(1, "x", 0.9, "Unknown"), _det(2, "y", 0.9, "Low")]
        ordered = sorted_by_severity(dets)
        assert ordered[-1]["id"] == 1


class TestDedupeLabels:
    def test_unique_names_untouched(self):
        assert dedupe_labels(["a.jpg", "b.jpg"]) == ["a.jpg", "b.jpg"]

    def test_repeated_names_get_suffixed(self):
        # Every occurrence of a name that appears more than once is
        # numbered (including the first) so all copies are equally
        # distinguishable in the UI's tab labels.
        assert dedupe_labels(["a.jpg", "a.jpg", "a.jpg"]) == ["a.jpg (1)", "a.jpg (2)", "a.jpg (3)"]

    def test_mixed(self):
        assert dedupe_labels(["a.jpg", "b.jpg", "a.jpg"]) == ["a.jpg (1)", "b.jpg", "a.jpg (2)"]


class TestBuildMarkdownReport:
    def test_includes_key_sections(self):
        result = {
            "image": "board1.jpg",
            "total_defects": 1,
            "pipeline_time_sec": 1.23,
            "scan_settings": {"imgsz": 1280, "augment": False, "tiled": False, "confidence": 0.5, "iou": 0.4},
            "detections": [_det(1, "short", 0.91, "Critical")],
        }
        md = build_markdown_report(result)
        assert "board1.jpg" in md
        assert "FAIL" in md
        assert "Defect #1" in md
        assert "Short" in md

    def test_no_detections(self):
        result = {
            "image": "board2.jpg", "total_defects": 0, "pipeline_time_sec": 0.5,
            "scan_settings": {}, "detections": [],
        }
        md = build_markdown_report(result)
        assert "No defects detected" in md

    def test_fallback_note_shown_for_non_ai_generated(self):
        result = {
            "image": "board3.jpg", "total_defects": 1, "pipeline_time_sec": 0.5,
            "scan_settings": {}, "detections": [_det(1, "spur", 0.6, "Low", ai_generated=False)],
        }
        md = build_markdown_report(result)
        assert "standard guidance" in md.lower()
