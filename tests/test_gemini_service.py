import os
from unittest.mock import MagicMock

import pytest
from google.genai.errors import APIError

os.environ.setdefault("GEMINI_API_KEY", "test-key-for-unit-tests")

from services.gemini_service import GeminiService  # noqa: E402


class FakeResponse:
    def __init__(self, text):
        self.text = text


def _service(monkeypatch, max_attempts=3, **service_kwargs):
    # Isolate from whatever GEMINI_* the developer has in .env or their shell.
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.delenv("GEMINI_FALLBACK_MODEL", raising=False)
    monkeypatch.setattr("services.gemini_service.time.sleep", lambda *_: None)
    svc = GeminiService(max_attempts=max_attempts, **service_kwargs)
    svc.client.models.generate_content = MagicMock()
    return svc


VALID_JSON = '[{"id": 1, "defect_type": "short", "explanation": "e", "root_cause": "r", "severity": "Critical", "recommended_fix": "f", "prevention": "p"}]'


class TestGeminiServiceHappyPath:
    def test_returns_parsed_list_on_first_success(self, monkeypatch):
        svc = _service(monkeypatch)
        svc.client.models.generate_content.return_value = FakeResponse(VALID_JSON)

        result = svc.generate(["some prompt text"])

        assert isinstance(result, list)
        assert result[0]["id"] == 1
        assert svc.client.models.generate_content.call_count == 1

    def test_strips_markdown_fences(self, monkeypatch):
        svc = _service(monkeypatch)
        fenced = "```json\n" + VALID_JSON + "\n```"
        svc.client.models.generate_content.return_value = FakeResponse(fenced)

        result = svc.generate(["prompt"])
        assert result[0]["id"] == 1


class TestGeminiServiceJsonRetry:
    def test_retries_on_malformed_json_then_succeeds(self, monkeypatch):
        svc = _service(monkeypatch)
        svc.client.models.generate_content.side_effect = [
            FakeResponse("not json at all"),
            FakeResponse(VALID_JSON),
        ]

        result = svc.generate(["prompt"])
        assert result[0]["id"] == 1
        assert svc.client.models.generate_content.call_count == 2

    def test_retries_on_non_list_json(self, monkeypatch):
        svc = _service(monkeypatch)
        svc.client.models.generate_content.side_effect = [
            FakeResponse('{"not": "a list"}'),
            FakeResponse(VALID_JSON),
        ]
        result = svc.generate(["prompt"])
        assert result[0]["id"] == 1

    def test_raises_after_exhausting_attempts_on_bad_json(self, monkeypatch):
        svc = _service(monkeypatch, max_attempts=2)
        svc.client.models.generate_content.return_value = FakeResponse("still not json")

        with pytest.raises(RuntimeError):
            svc.generate(["prompt"])
        assert svc.client.models.generate_content.call_count == 2

    def test_retries_on_empty_response_text(self, monkeypatch):
        svc = _service(monkeypatch)
        svc.client.models.generate_content.side_effect = [
            FakeResponse(""),
            FakeResponse(VALID_JSON),
        ]
        result = svc.generate(["prompt"])
        assert result[0]["id"] == 1


def _api_error(code):
    return APIError(code=code, response_json={"error": {"message": f"http {code}"}})


class TestGeminiServiceApiErrorHandling:
    """Regression: APIError used to be retried by this loop AND by the SDK's
    own HttpRetryOptions — up to 3 x 3 = 9 requests with 5-30s sleeps for one
    persistent 503. The SDK owns transport retries; this loop owns only
    logical (empty / invalid JSON) retries."""

    def test_sdk_retry_is_configured_by_default(self, monkeypatch):
        assert _service(monkeypatch)._sdk_retries is True

    def test_api_error_is_not_retried_again_when_sdk_already_retries(self, monkeypatch):
        svc = _service(monkeypatch, max_attempts=3)
        svc.client.models.generate_content.side_effect = _api_error(503)

        with pytest.raises(RuntimeError, match="503"):
            svc.generate(["prompt"])

        assert svc.client.models.generate_content.call_count == 1  # was 3 (x3 more in the SDK)

    def test_does_not_sleep_between_api_error_attempts(self, monkeypatch):
        sleeps = []
        svc = _service(monkeypatch)
        monkeypatch.setattr("services.gemini_service.time.sleep", sleeps.append)
        svc.client.models.generate_content.side_effect = _api_error(503)

        with pytest.raises(RuntimeError):
            svc.generate(["prompt"])
        assert sleeps == []

    def test_auth_errors_fail_fast(self, monkeypatch):
        for code in (400, 401, 403):
            svc = _service(monkeypatch)
            svc.client.models.generate_content.side_effect = _api_error(code)
            with pytest.raises(RuntimeError):
                svc.generate(["prompt"])
            assert svc.client.models.generate_content.call_count == 1, code

    def test_logical_retry_still_works_after_a_successful_http_call(self, monkeypatch):
        svc = _service(monkeypatch)
        svc.client.models.generate_content.side_effect = [FakeResponse("garbage"), FakeResponse(VALID_JSON)]
        assert svc.generate(["prompt"])[0]["id"] == 1
        assert svc.client.models.generate_content.call_count == 2


class TestGeminiServiceWithoutSdkRetry:
    """If the installed SDK can't take retry options, nothing else is
    retrying transport errors, so this loop must — for retryable codes only."""

    def _no_sdk_retry_service(self, monkeypatch, max_attempts=3):
        svc = _service(monkeypatch, max_attempts=max_attempts)
        svc._sdk_retries = False
        return svc

    def test_client_falls_back_and_flags_missing_sdk_retries(self, monkeypatch):
        from google import genai

        real_client = genai.Client

        def picky_client(*, api_key, http_options=None):
            if http_options is not None:
                raise TypeError("unsupported http_options")
            return real_client(api_key=api_key)

        monkeypatch.setattr("services.gemini_service.genai.Client", picky_client)
        assert GeminiService()._sdk_retries is False

    def test_sdk_without_http_retry_options_does_not_crash_startup(self, monkeypatch):
        """Older google-genai releases have no types.HttpRetryOptions. Building
        it sat outside the try/except, so this raised AttributeError at startup."""
        from google.genai import types

        monkeypatch.delattr(types, "HttpRetryOptions")
        svc = GeminiService()
        assert svc._sdk_retries is False   # so generate() takes over transport retries

        svc.client.models.generate_content = MagicMock(
            side_effect=[_api_error(503), FakeResponse(VALID_JSON)]
        )
        monkeypatch.setattr("services.gemini_service.time.sleep", lambda *_: None)
        assert svc.generate(["prompt"])[0]["id"] == 1

    def test_retries_retryable_error_then_succeeds(self, monkeypatch):
        svc = self._no_sdk_retry_service(monkeypatch)
        svc.client.models.generate_content.side_effect = [_api_error(503), FakeResponse(VALID_JSON)]

        assert svc.generate(["prompt"])[0]["id"] == 1
        assert svc.client.models.generate_content.call_count == 2

    def test_gives_up_after_max_attempts(self, monkeypatch):
        svc = self._no_sdk_retry_service(monkeypatch, max_attempts=2)
        svc.client.models.generate_content.side_effect = [_api_error(503), _api_error(503)]

        with pytest.raises(RuntimeError):
            svc.generate(["prompt"])
        assert svc.client.models.generate_content.call_count == 2

    def test_non_retryable_error_still_fails_fast(self, monkeypatch):
        svc = self._no_sdk_retry_service(monkeypatch)
        svc.client.models.generate_content.side_effect = _api_error(401)

        with pytest.raises(RuntimeError):
            svc.generate(["prompt"])
        assert svc.client.models.generate_content.call_count == 1


class TestGeminiServiceModelFallback:
    def _models_used(self, svc):
        return [c.kwargs["model"] for c in svc.client.models.generate_content.call_args_list]

    def test_default_model_is_the_current_ga_flash(self, monkeypatch):
        monkeypatch.delenv("GEMINI_MODEL", raising=False)
        monkeypatch.delenv("GEMINI_FALLBACK_MODEL", raising=False)
        svc = GeminiService()
        assert svc.model == "gemini-3.8-flash"
        assert svc.fallback_model == "gemini-3.6-flash"

    def test_model_not_found_switches_to_fallback_within_the_same_attempt(self, monkeypatch):
        monkeypatch.delenv("GEMINI_MODEL", raising=False)
        svc = _service(monkeypatch, max_attempts=1)  # even with ONE attempt it must recover
        svc.client.models.generate_content.side_effect = [_api_error(404), FakeResponse(VALID_JSON)]

        result = svc.generate(["prompt"])

        assert result[0]["id"] == 1
        assert self._models_used(svc) == ["gemini-3.8-flash", "gemini-3.6-flash"]
        assert svc.model == "gemini-3.6-flash"  # sticky: don't 404 on every later call

    def test_fallback_is_used_only_once(self, monkeypatch):
        svc = _service(monkeypatch)
        svc.client.models.generate_content.side_effect = _api_error(404)

        with pytest.raises(RuntimeError):
            svc.generate(["prompt"])
        assert svc.client.models.generate_content.call_count == 2  # primary + fallback, then stop

    def test_no_fallback_when_disabled(self, monkeypatch):
        svc = _service(monkeypatch, fallback_model="")
        assert svc.fallback_model is None
        svc.client.models.generate_content.side_effect = _api_error(404)

        with pytest.raises(RuntimeError):
            svc.generate(["prompt"])
        assert svc.client.models.generate_content.call_count == 1

    def test_fallback_can_be_disabled_through_the_environment(self, monkeypatch):
        monkeypatch.setenv("GEMINI_FALLBACK_MODEL", "")
        assert GeminiService().fallback_model is None

    def test_no_pointless_fallback_to_the_same_model(self, monkeypatch):
        monkeypatch.setenv("GEMINI_MODEL", "gemini-3.6-flash")
        monkeypatch.delenv("GEMINI_FALLBACK_MODEL", raising=False)
        assert GeminiService().fallback_model is None

    def test_other_errors_never_trigger_fallback(self, monkeypatch):
        svc = _service(monkeypatch)
        svc.client.models.generate_content.side_effect = _api_error(500)
        with pytest.raises(RuntimeError):
            svc.generate(["prompt"])
        assert svc.model == "gemini-3.8-flash"


class TestGeminiServiceContentConversion:
    def test_accepts_mixed_text_and_image_contents(self, monkeypatch):
        import numpy as np
        svc = _service(monkeypatch)
        svc.client.models.generate_content.return_value = FakeResponse(VALID_JSON)

        img = np.zeros((10, 10, 3), dtype="uint8")
        result = svc.generate(["intro text", "label 1", img])
        assert result[0]["id"] == 1

    def test_rejects_unsupported_content_type(self, monkeypatch):
        svc = _service(monkeypatch)
        with pytest.raises(TypeError):
            svc.generate([object()])


class TestGeminiServiceInit:
    def test_raises_without_api_key(self, monkeypatch):
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        with pytest.raises(ValueError):
            GeminiService()

    def test_model_env_override(self, monkeypatch):
        monkeypatch.setenv("GEMINI_MODEL", "gemini-custom-test-model")
        svc = GeminiService()
        assert svc.model == "gemini-custom-test-model"
