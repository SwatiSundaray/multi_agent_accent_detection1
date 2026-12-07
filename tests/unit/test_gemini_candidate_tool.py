import json
from types import SimpleNamespace
from typing import Any

import pytest

from models.linguistic_models import (
    LinguisticCandidateRequest,
)
from models.transcription_models import (
    TranscriptSegment,
    TranscriptWord,
)
from tools.linguistic import (
    gemini_candidate_tool,
)


MODEL_NAME = "gemini-2.5-flash"


class FakeGeminiResponse:
    """Mock Gemini generate-content response."""

    def __init__(
        self,
        *,
        response_data: dict[str, Any] | None = None,
        response_text: str | None = None,
    ) -> None:
        if response_text is not None:
            self.text = response_text

        elif response_data is not None:
            self.text = json.dumps(
                response_data
            )

        else:
            self.text = json.dumps(
                _valid_response_data()
            )


class FakeModelsClient:
    """Mock Gemini Models API."""

    def __init__(
        self,
        *,
        response_data: dict[str, Any] | None = None,
        response_text: str | None = None,
        generate_error: Exception | None = None,
    ) -> None:
        self.response_data = response_data
        self.response_text = response_text
        self.generate_error = generate_error

        self.generate_calls: list[
            dict[str, Any]
        ] = []

    def generate_content(
        self,
        **kwargs: Any,
    ) -> FakeGeminiResponse:
        """Return a controlled Gemini response."""

        self.generate_calls.append(kwargs)

        if self.generate_error is not None:
            raise self.generate_error

        return FakeGeminiResponse(
            response_data=self.response_data,
            response_text=self.response_text,
        )


class FakeGeminiClient:
    """Mock Gemini client."""

    def __init__(
        self,
        *,
        models_client: FakeModelsClient | None = None,
    ) -> None:
        self.models = (
            models_client
            if models_client is not None
            else FakeModelsClient()
        )


class FakeGeminiError(Exception):
    """Mock Gemini SDK error with an HTTP status."""

    def __init__(
        self,
        message: str,
        status_code: int,
    ) -> None:
        super().__init__(message)

        self.status_code = status_code


def _configure_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Provide controlled Agent 3 settings."""

    fake_settings = SimpleNamespace(
        gemini_linguistic_model=MODEL_NAME,
        gemini_api_version="v1beta",
        linguistic_analysis_timeout_seconds=120,
        maximum_linguistic_candidates=20,
        get_gemini_api_key=(
            lambda: "test-api-key"
        ),
    )

    monkeypatch.setattr(
        gemini_candidate_tool,
        "get_settings",
        lambda: fake_settings,
    )


def _configure_fake_client(
    monkeypatch: pytest.MonkeyPatch,
    client: FakeGeminiClient,
) -> None:
    """Configure the tool to use a fake Gemini client."""

    monkeypatch.setattr(
        gemini_candidate_tool,
        "_create_gemini_client",
        lambda: client,
    )


def _create_segment(
    *,
    segment_id: str = "segment_1",
    text: str = (
        "You know, our menu now has some "
        "new entries."
    ),
    start_seconds: float = 10.0,
    end_seconds: float = 14.0,
) -> TranscriptSegment:
    """Create one timestamped transcript segment."""

    words = [
        TranscriptWord(
            word_id=(
                f"{segment_id}_word_1"
            ),
            text="You",
            start_seconds=start_seconds,
            end_seconds=(
                start_seconds + 0.2
            ),
            language_code="en",
            speaker_label=None,
            confidence=None,
        ),
        TranscriptWord(
            word_id=(
                f"{segment_id}_word_2"
            ),
            text="know,",
            start_seconds=(
                start_seconds + 0.2
            ),
            end_seconds=(
                start_seconds + 0.5
            ),
            language_code="en",
            speaker_label=None,
            confidence=None,
        ),
    ]

    return TranscriptSegment(
        segment_id=segment_id,
        start_seconds=start_seconds,
        end_seconds=end_seconds,
        text=text,
        language_code="en",
        speaker_label=None,
        confidence=None,
        words=words,
    )


def _create_request(
    *,
    segments: list[TranscriptSegment] | None = None,
    content_context: str = "unknown",
    maximum_candidates: int = 20,
) -> LinguisticCandidateRequest:
    """Create a valid candidate-extraction request."""

    return LinguisticCandidateRequest(
        request_id="request_123",
        segments=(
            segments
            if segments is not None
            else [
                _create_segment(),
            ]
        ),
        content_context=content_context,
        maximum_candidates=(
            maximum_candidates
        ),
    )


def _candidate_data(
    *,
    candidate_id: str = "candidate_1",
    evidence_type: str = "discourse_pattern",
    transcript_text: str = "You know",
    segment_id: str = "segment_1",
    suggested_varieties: list[str] | None = None,
) -> dict[str, Any]:
    """Return one valid Gemini candidate payload."""

    return {
        "candidate_id": candidate_id,
        "evidence_type": evidence_type,
        "observation": (
            "The speaker uses a discourse marker."
        ),
        "transcript_text": transcript_text,
        "segment_id": segment_id,
        "suggested_varieties": (
            suggested_varieties
            if suggested_varieties is not None
            else []
        ),
        "explanation": (
            "The expression may be useful for "
            "later contextual verification."
        ),
        "is_quoted_or_scripted": False,
        "possible_transcription_error": False,
        "is_generic_expression": False,
    }


def _valid_response_data() -> dict[str, Any]:
    """Return a valid structured Gemini response."""

    return {
        "detected_content_context": (
            "scripted_dialogue"
        ),
        "context_explanation": (
            "The speaker appears to be reading "
            "prepared instructional dialogue."
        ),
        "candidates": [
            _candidate_data(),
        ],
        "warnings": [],
    }


def test_candidate_extraction_succeeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A valid Gemini response should succeed."""

    _configure_settings(monkeypatch)

    client = FakeGeminiClient()

    _configure_fake_client(
        monkeypatch,
        client,
    )

    result = (
        gemini_candidate_tool
        .extract_linguistic_candidates(
            _create_request()
        )
    )

    assert result.status == "success"
    assert result.provider == "gemini"
    assert result.model_name == MODEL_NAME
    assert result.error is None

    assert len(result.candidates) == 1

    candidate = result.candidates[0]

    assert candidate.candidate_id == (
        "candidate_1"
    )
    assert candidate.evidence_type == (
        "discourse_pattern"
    )
    assert candidate.transcript_text == (
        "You know"
    )
    assert candidate.segment_id == (
        "segment_1"
    )

    assert (
        result.detected_content_context
        == "scripted_dialogue"
    )

    assert result.context_explanation


def test_generate_content_uses_configured_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The configured linguistic model should be used."""

    _configure_settings(monkeypatch)

    models_client = FakeModelsClient()

    client = FakeGeminiClient(
        models_client=models_client,
    )

    _configure_fake_client(
        monkeypatch,
        client,
    )

    result = (
        gemini_candidate_tool
        .extract_linguistic_candidates(
            _create_request()
        )
    )

    assert result.status == "success"

    assert len(
        models_client.generate_calls
    ) == 1

    call = models_client.generate_calls[0]

    assert call["model"] == MODEL_NAME

    assert isinstance(
        call["contents"],
        str,
    )

    assert "segment_1" in call["contents"]
    assert "You know" in call["contents"]

    assert call["config"] is not None


def test_prompt_contains_only_supplied_segments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only supplied eligible segments should enter the prompt."""

    _configure_settings(monkeypatch)

    response_data = {
        "detected_content_context": "unknown",
        "context_explanation": None,
        "candidates": [],
        "warnings": [],
    }

    models_client = FakeModelsClient(
        response_data=response_data
    )

    client = FakeGeminiClient(
        models_client=models_client,
    )

    _configure_fake_client(
        monkeypatch,
        client,
    )

    segments = [
        _create_segment(
            segment_id="segment_10",
            text=(
                "This is eligible English speech."
            ),
        ),
    ]

    result = (
        gemini_candidate_tool
        .extract_linguistic_candidates(
            _create_request(
                segments=segments
            )
        )
    )

    assert result.status == "success"

    prompt = (
        models_client
        .generate_calls[0]["contents"]
    )

    assert (
        '"segment_id":"segment_10"'
        in prompt
    )

    assert (
        "This is eligible English speech."
        in prompt
    )

    assert (
        '"segment_id":"segment_1"'
        not in prompt
    )


def test_empty_candidate_list_is_successful(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No useful candidate is a valid successful result."""

    _configure_settings(monkeypatch)

    response_data = {
        "detected_content_context": "unknown",
        "context_explanation": (
            "No useful linguistic patterns were found."
        ),
        "candidates": [],
        "warnings": [],
    }

    client = FakeGeminiClient(
        models_client=FakeModelsClient(
            response_data=response_data
        )
    )

    _configure_fake_client(
        monkeypatch,
        client,
    )

    result = (
        gemini_candidate_tool
        .extract_linguistic_candidates(
            _create_request()
        )
    )

    assert result.status == "success"
    assert result.candidates == []
    assert result.error is None


def test_unknown_segment_candidate_is_removed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A candidate referencing an unknown segment is removed."""

    _configure_settings(monkeypatch)

    response_data = _valid_response_data()

    response_data["candidates"] = [
        _candidate_data(
            segment_id="segment_999"
        )
    ]

    client = FakeGeminiClient(
        models_client=FakeModelsClient(
            response_data=response_data
        )
    )

    _configure_fake_client(
        monkeypatch,
        client,
    )

    result = (
        gemini_candidate_tool
        .extract_linguistic_candidates(
            _create_request()
        )
    )

    assert result.status == "success"
    assert result.candidates == []

    assert any(
        "unknown segment"
        in warning.lower()
        for warning in result.warnings
    )


def test_inexact_transcript_quote_is_removed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A fabricated transcript quotation should be removed."""

    _configure_settings(monkeypatch)

    response_data = _valid_response_data()

    response_data["candidates"] = [
        _candidate_data(
            transcript_text=(
                "This quotation is not in the transcript."
            )
        )
    ]

    client = FakeGeminiClient(
        models_client=FakeModelsClient(
            response_data=response_data
        )
    )

    _configure_fake_client(
        monkeypatch,
        client,
    )

    result = (
        gemini_candidate_tool
        .extract_linguistic_candidates(
            _create_request()
        )
    )

    assert result.status == "success"
    assert result.candidates == []

    assert any(
        "did not quote"
        in warning.lower()
        for warning in result.warnings
    )


def test_duplicate_candidate_ids_are_removed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Duplicate candidate identifiers should be removed."""

    _configure_settings(monkeypatch)

    response_data = _valid_response_data()

    response_data["candidates"] = [
        _candidate_data(
            candidate_id="candidate_1",
        ),
        _candidate_data(
            candidate_id="candidate_1",
            transcript_text="our menu",
        ),
    ]

    client = FakeGeminiClient(
        models_client=FakeModelsClient(
            response_data=response_data
        )
    )

    _configure_fake_client(
        monkeypatch,
        client,
    )

    result = (
        gemini_candidate_tool
        .extract_linguistic_candidates(
            _create_request()
        )
    )

    assert result.status == "success"

    assert len(result.candidates) == 1
    assert (
        result.candidates[0].candidate_id
        == "candidate_1"
    )


def test_duplicate_observations_are_removed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Semantically duplicate quotations should be removed."""

    _configure_settings(monkeypatch)

    response_data = _valid_response_data()

    response_data["candidates"] = [
        _candidate_data(
            candidate_id="candidate_1",
        ),
        _candidate_data(
            candidate_id="candidate_2",
        ),
    ]

    client = FakeGeminiClient(
        models_client=FakeModelsClient(
            response_data=response_data
        )
    )

    _configure_fake_client(
        monkeypatch,
        client,
    )

    result = (
        gemini_candidate_tool
        .extract_linguistic_candidates(
            _create_request()
        )
    )

    assert result.status == "success"
    assert len(result.candidates) == 1


def test_candidate_count_is_limited(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The configured candidate maximum should be enforced."""

    _configure_settings(monkeypatch)

    segment = _create_segment(
        text=(
            "First phrase. Second phrase. "
            "Third phrase."
        )
    )

    response_data = {
        "detected_content_context": "unknown",
        "context_explanation": None,
        "candidates": [
            _candidate_data(
                candidate_id="candidate_1",
                transcript_text="First phrase",
            ),
            _candidate_data(
                candidate_id="candidate_2",
                transcript_text="Second phrase",
            ),
            _candidate_data(
                candidate_id="candidate_3",
                transcript_text="Third phrase",
            ),
        ],
        "warnings": [],
    }

    client = FakeGeminiClient(
        models_client=FakeModelsClient(
            response_data=response_data
        )
    )

    _configure_fake_client(
        monkeypatch,
        client,
    )

    result = (
        gemini_candidate_tool
        .extract_linguistic_candidates(
            _create_request(
                segments=[segment],
                maximum_candidates=2,
            )
        )
    )

    assert result.status == "success"
    assert len(result.candidates) == 2

    assert [
        candidate.candidate_id
        for candidate in result.candidates
    ] == [
        "candidate_1",
        "candidate_2",
    ]


def test_scripted_candidate_flags_are_preserved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Gemini context and uncertainty flags should be preserved."""

    _configure_settings(monkeypatch)

    response_data = _valid_response_data()

    candidate = _candidate_data()

    candidate["is_quoted_or_scripted"] = True
    candidate["possible_transcription_error"] = True
    candidate["is_generic_expression"] = True

    response_data["candidates"] = [
        candidate
    ]

    client = FakeGeminiClient(
        models_client=FakeModelsClient(
            response_data=response_data
        )
    )

    _configure_fake_client(
        monkeypatch,
        client,
    )

    result = (
        gemini_candidate_tool
        .extract_linguistic_candidates(
            _create_request(
                content_context=(
                    "scripted_dialogue"
                )
            )
        )
    )

    assert result.status == "success"

    returned_candidate = (
        result.candidates[0]
    )

    assert (
        returned_candidate
        .is_quoted_or_scripted
        is True
    )

    assert (
        returned_candidate
        .possible_transcription_error
        is True
    )

    assert (
        returned_candidate
        .is_generic_expression
        is True
    )


def test_invalid_json_response_is_retryable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Malformed Gemini output should be retryable."""

    _configure_settings(monkeypatch)

    client = FakeGeminiClient(
        models_client=FakeModelsClient(
            response_text=(
                "This is not valid JSON."
            )
        )
    )

    _configure_fake_client(
        monkeypatch,
        client,
    )

    result = (
        gemini_candidate_tool
        .extract_linguistic_candidates(
            _create_request()
        )
    )

    assert result.status == (
        "retryable_failure"
    )

    assert result.error is not None

    assert (
        result.error.error_code
        == "LINGUISTIC_RESPONSE_PARSING_FAILED"
    )

    assert result.error.retryable is True


def test_empty_response_is_retryable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Empty Gemini output should be retryable."""

    _configure_settings(monkeypatch)

    client = FakeGeminiClient(
        models_client=FakeModelsClient(
            response_text=""
        )
    )

    _configure_fake_client(
        monkeypatch,
        client,
    )

    result = (
        gemini_candidate_tool
        .extract_linguistic_candidates(
            _create_request()
        )
    )

    assert result.status == (
        "retryable_failure"
    )

    assert result.error is not None

    assert (
        result.error.error_code
        == "INVALID_LINGUISTIC_RESPONSE"
    )

    assert result.error.retryable is True


@pytest.mark.parametrize(
    (
        "status_code",
        "expected_error_code",
        "expected_retryable",
    ),
    [
        (
            400,
            "INVALID_REQUEST",
            False,
        ),
        (
            401,
            "AUTHENTICATION_FAILED",
            False,
        ),
        (
            403,
            "PERMISSION_DENIED",
            False,
        ),
        (
            404,
            "LINGUISTIC_MODEL_UNAVAILABLE",
            False,
        ),
        (
            429,
            "LINGUISTIC_ANALYSIS_RATE_LIMITED",
            True,
        ),
        (
            500,
            "LINGUISTIC_API_FAILED",
            True,
        ),
        (
            503,
            "LINGUISTIC_API_FAILED",
            True,
        ),
    ],
)
def test_gemini_errors_are_classified(
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
    expected_error_code: str,
    expected_retryable: bool,
) -> None:
    """Gemini API errors should be classified."""

    _configure_settings(monkeypatch)

    client = FakeGeminiClient(
        models_client=FakeModelsClient(
            generate_error=FakeGeminiError(
                message=(
                    f"Gemini failed with "
                    f"HTTP {status_code}"
                ),
                status_code=status_code,
            )
        )
    )

    _configure_fake_client(
        monkeypatch,
        client,
    )

    result = (
        gemini_candidate_tool
        .extract_linguistic_candidates(
            _create_request()
        )
    )

    expected_status = (
        "retryable_failure"
        if expected_retryable
        else "terminal_failure"
    )

    assert result.status == expected_status
    assert result.error is not None

    assert (
        result.error.error_code
        == expected_error_code
    )

    assert (
        result.error.retryable
        is expected_retryable
    )


def test_missing_api_key_is_terminal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A missing Gemini key should be terminal."""

    _configure_settings(monkeypatch)

    def raise_missing_key() -> None:
        raise ValueError(
            "GEMINI_API_KEY is not configured."
        )

    monkeypatch.setattr(
        gemini_candidate_tool,
        "_create_gemini_client",
        raise_missing_key,
    )

    result = (
        gemini_candidate_tool
        .extract_linguistic_candidates(
            _create_request()
        )
    )

    assert result.status == (
        "terminal_failure"
    )

    assert result.error is not None

    assert (
        result.error.error_code
        == "GEMINI_API_KEY_MISSING"
    )

    assert result.error.retryable is False