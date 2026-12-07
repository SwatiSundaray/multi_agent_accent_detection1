from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from agents import speech_to_text_agent
from models.error_models import (
    TranscriptionErrorCode,
    create_transcription_error,
)
from models.transcription_models import (
    RawTranscriptSegment,
    SpeechRecognitionResult,
    SpeechToTextRequest,
    TranscriptQualityResult,
)


MODEL_NAME = "gemini-3.5-transcribe"


def _configure_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Provide controlled Agent 2 settings."""

    fake_settings = SimpleNamespace(
        gemini_transcription_model=MODEL_NAME,
        maximum_transcription_attempts=2,
        minimum_usable_speech_seconds=10.0,
        normal_english_ratio_threshold=0.80,
        minimum_english_ratio_threshold=0.60,
        maximum_repeated_segment_ratio=0.30,
    )

    monkeypatch.setattr(
        speech_to_text_agent,
        "get_settings",
        lambda: fake_settings,
    )


def _create_request(
    tmp_path: Path,
) -> SpeechToTextRequest:
    """Create a valid Agent 2 request."""

    audio_path = (
        tmp_path / "normalized_audio.wav"
    )

    audio_path.write_bytes(
        b"mock normalized audio"
    )

    return SpeechToTextRequest(
        request_id="request_123",
        audio_path=audio_path,
        audio_duration_seconds=30.0,
        expected_language="en",
    )


def _english_segments() -> list[RawTranscriptSegment]:
    """Return valid English transcript segments."""

    return [
        RawTranscriptSegment(
            segment_id="segment_1",
            start_seconds=0.0,
            end_seconds=6.0,
            text=(
                "Hello and welcome to this "
                "project demonstration."
            ),
            language_code="en",
            speaker_label=None,
            confidence=None,
            words=[],
        ),
        RawTranscriptSegment(
            segment_id="segment_2",
            start_seconds=6.5,
            end_seconds=13.0,
            text=(
                "Today I will explain the complete "
                "workflow."
            ),
            language_code="en",
            speaker_label=None,
            confidence=None,
            words=[],
        ),
    ]


def _successful_recognition_result(
) -> SpeechRecognitionResult:
    """Return successful Gemini recognition output."""

    return SpeechRecognitionResult(
        status="success",
        provider="gemini",
        model_name=MODEL_NAME,
        primary_language="en",
        primary_language_confidence=None,
        english_probability=None,
        transcript=(
            "Hello and welcome to this project "
            "demonstration. Today I will explain "
            "the complete workflow."
        ),
        segments=_english_segments(),
        code_switching_detected=False,
        detected_language_codes=[
            "en",
        ],
        warnings=[],
    )


def _valid_quality_result(
) -> TranscriptQualityResult:
    """Return a valid transcript-quality result."""

    return TranscriptQualityResult(
        status="valid",
        quality_score=0.95,
        usable_speech_seconds=12.5,
        english_speech_seconds=12.5,
        english_speech_ratio=1.0,
        total_segment_count=2,
        english_segment_count=2,
        non_english_segment_count=0,
        empty_segment_count=0,
        repeated_segment_ratio=0.0,
        timestamp_errors=[],
        english_segment_ids=[
            "segment_1",
            "segment_2",
        ],
        excluded_segment_ids=[],
        code_switching_detected=False,
        warnings=[],
        limitations=[],
    )


def _limited_quality_result(
) -> TranscriptQualityResult:
    """Return a usable but limited quality result."""

    return TranscriptQualityResult(
        status="limited",
        quality_score=0.72,
        usable_speech_seconds=15.0,
        english_speech_seconds=10.0,
        english_speech_ratio=0.6667,
        total_segment_count=2,
        english_segment_count=1,
        non_english_segment_count=1,
        empty_segment_count=0,
        repeated_segment_ratio=0.0,
        timestamp_errors=[],
        english_segment_ids=[
            "segment_1",
        ],
        excluded_segment_ids=[
            "segment_2",
        ],
        code_switching_detected=True,
        warnings=[
            (
                "Non-English transcript segments "
                "were detected."
            ),
        ],
        limitations=[
            (
                "Code-switching was detected. Agent 3 "
                "should analyze only the selected English "
                "segments."
            ),
        ],
    )


def _unusable_non_english_quality_result(
) -> TranscriptQualityResult:
    """Return a primarily non-English quality result."""

    return TranscriptQualityResult(
        status="unusable",
        quality_score=0.30,
        usable_speech_seconds=15.0,
        english_speech_seconds=0.0,
        english_speech_ratio=0.0,
        total_segment_count=2,
        english_segment_count=0,
        non_english_segment_count=2,
        empty_segment_count=0,
        repeated_segment_ratio=0.0,
        timestamp_errors=[],
        english_segment_ids=[],
        excluded_segment_ids=[
            "segment_1",
            "segment_2",
        ],
        code_switching_detected=False,
        warnings=[
            "Non-English transcript segments were detected.",
        ],
        limitations=[
            "No English transcript segments were available.",
        ],
    )


def _insufficient_quality_result(
) -> TranscriptQualityResult:
    """Return an insufficient-speech quality result."""

    return TranscriptQualityResult(
        status="unusable",
        quality_score=0.40,
        usable_speech_seconds=4.0,
        english_speech_seconds=4.0,
        english_speech_ratio=1.0,
        total_segment_count=1,
        english_segment_count=1,
        non_english_segment_count=0,
        empty_segment_count=0,
        repeated_segment_ratio=0.0,
        timestamp_errors=[],
        english_segment_ids=[
            "segment_1",
        ],
        excluded_segment_ids=[],
        code_switching_detected=False,
        warnings=[
            "The transcript contains insufficient usable speech.",
        ],
        limitations=[
            (
                "Usable speech is below the configured "
                "10-second minimum."
            ),
        ],
    )


def _invalid_quality_result(
) -> TranscriptQualityResult:
    """Return a structurally invalid transcript result."""

    return TranscriptQualityResult(
        status="invalid",
        quality_score=0.20,
        usable_speech_seconds=12.0,
        english_speech_seconds=12.0,
        english_speech_ratio=1.0,
        total_segment_count=2,
        english_segment_count=2,
        non_english_segment_count=0,
        empty_segment_count=0,
        repeated_segment_ratio=0.0,
        timestamp_errors=[
            (
                "Segment 'segment_2' overlaps the "
                "previous segment."
            ),
        ],
        english_segment_ids=[
            "segment_1",
            "segment_2",
        ],
        excluded_segment_ids=[],
        code_switching_detected=False,
        warnings=[],
        limitations=[
            (
                "The transcript contains invalid or "
                "overlapping timestamps."
            ),
        ],
    )


def _create_failure_error(
    *,
    error_code: TranscriptionErrorCode,
    retryable: bool,
):
    """Create an Agent 2 tool error."""

    return create_transcription_error(
        component="mock_gemini_tool",
        error_code=error_code,
        message="Mock transcription failure.",
        user_message=(
            "The mocked transcription operation failed."
        ),
        retryable=retryable,
    )


def test_speech_to_text_agent_succeeds(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Valid English transcription should succeed."""

    _configure_settings(monkeypatch)

    monkeypatch.setattr(
        speech_to_text_agent,
        "recognize_speech",
        lambda request: (
            _successful_recognition_result()
        ),
    )

    monkeypatch.setattr(
        speech_to_text_agent,
        "validate_transcript_quality",
        lambda request: _valid_quality_result(),
    )

    result = (
        speech_to_text_agent
        .run_speech_to_text_agent(
            _create_request(tmp_path)
        )
    )
    print(result.model_dump_json(indent=2))
    assert result.status == "success"
    assert result.request_id == "request_123"
    assert result.provider == "gemini"
    assert result.model_name == MODEL_NAME

    assert result.language_code == "en"
    assert result.transcript
    assert len(result.segments) == 2

    assert result.usable_speech_seconds == 12.5
    assert result.quality_score == 0.95

    assert result.english_segment_ids == [
        "segment_1",
        "segment_2",
    ]
    assert result.excluded_segment_ids == []

    assert result.code_switching_detected is False
    assert result.error is None


def test_agent_calls_tools_in_correct_order(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Agent 2 should call recognition before validation."""

    _configure_settings(monkeypatch)

    calls: list[str] = []

    def mock_recognition(
        request: Any,
    ) -> SpeechRecognitionResult:
        calls.append("speech_recognition")
        return _successful_recognition_result()

    def mock_quality_validation(
        request: Any,
    ) -> TranscriptQualityResult:
        calls.append("quality_validation")
        return _valid_quality_result()

    monkeypatch.setattr(
        speech_to_text_agent,
        "recognize_speech",
        mock_recognition,
    )

    monkeypatch.setattr(
        speech_to_text_agent,
        "validate_transcript_quality",
        mock_quality_validation,
    )

    result = (
        speech_to_text_agent
        .run_speech_to_text_agent(
            _create_request(tmp_path)
        )
    )

    assert result.status == "success"
    assert calls == [
        "speech_recognition",
        "quality_validation",
    ]


def test_recognition_request_contains_agent_input(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Agent 2 should pass the correct fields to Gemini."""

    _configure_settings(monkeypatch)

    captured_request: dict[str, Any] = {}

    def mock_recognition(
        request: Any,
    ) -> SpeechRecognitionResult:
        captured_request.update(
            request.model_dump()
        )

        return _successful_recognition_result()

    monkeypatch.setattr(
        speech_to_text_agent,
        "recognize_speech",
        mock_recognition,
    )

    monkeypatch.setattr(
        speech_to_text_agent,
        "validate_transcript_quality",
        lambda request: _valid_quality_result(),
    )

    request = _create_request(tmp_path)

    result = (
        speech_to_text_agent
        .run_speech_to_text_agent(request)
    )

    assert result.status == "success"

    assert captured_request["request_id"] == (
        "request_123"
    )
    assert captured_request["audio_path"] == (
        request.audio_path
    )
    assert (
        captured_request[
            "audio_duration_seconds"
        ]
        == 30.0
    )
    assert captured_request[
        "expected_language"
    ] == "en"

    assert captured_request[
        "include_word_timestamps"
    ] is True

    assert captured_request[
        "enable_speaker_diarization"
    ] is False

    assert captured_request[
        "preserve_code_switching"
    ] is True


def test_limited_transcript_returns_limited_status(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Usable code-switched transcript should be limited."""

    _configure_settings(monkeypatch)

    recognition_result = (
        _successful_recognition_result()
    )

    recognition_result.code_switching_detected = True
    recognition_result.detected_language_codes = [
        "en",
        "hi",
    ]

    monkeypatch.setattr(
        speech_to_text_agent,
        "recognize_speech",
        lambda request: recognition_result,
    )

    monkeypatch.setattr(
        speech_to_text_agent,
        "validate_transcript_quality",
        lambda request: _limited_quality_result(),
    )

    result = (
        speech_to_text_agent
        .run_speech_to_text_agent(
            _create_request(tmp_path)
        )
    )

    assert result.status == "limited"
    assert result.code_switching_detected is True

    assert result.english_segment_ids == [
        "segment_1",
    ]
    assert result.excluded_segment_ids == [
        "segment_2",
    ]

    assert result.quality_score == 0.72
    assert result.warnings
    assert result.limitations
    assert result.error is None


def test_non_english_transcript_returns_controlled_outcome(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Primarily non-English audio should not be a system error."""

    _configure_settings(monkeypatch)

    non_english_segments = [
        RawTranscriptSegment(
            segment_id="segment_1",
            start_seconds=0.0,
            end_seconds=7.0,
            text="नमस्ते, आप कैसे हैं?",
            language_code="hi",
            words=[],
        ),
        RawTranscriptSegment(
            segment_id="segment_2",
            start_seconds=7.5,
            end_seconds=15.0,
            text="आज हम इस विषय पर चर्चा करेंगे।",
            language_code="hi",
            words=[],
        ),
    ]

    recognition_result = SpeechRecognitionResult(
        status="success",
        provider="gemini",
        model_name=MODEL_NAME,
        primary_language="hi",
        primary_language_confidence=None,
        english_probability=None,
        transcript=(
            "नमस्ते, आप कैसे हैं? "
            "आज हम इस विषय पर चर्चा करेंगे।"
        ),
        segments=non_english_segments,
        code_switching_detected=False,
        detected_language_codes=["hi"],
        warnings=[],
    )

    monkeypatch.setattr(
        speech_to_text_agent,
        "recognize_speech",
        lambda request: recognition_result,
    )

    monkeypatch.setattr(
        speech_to_text_agent,
        "validate_transcript_quality",
        lambda request: (
            _unusable_non_english_quality_result()
        ),
    )

    result = (
        speech_to_text_agent
        .run_speech_to_text_agent(
            _create_request(tmp_path)
        )
    )

    assert result.status == "non_english"
    assert result.language_code == "hi"

    assert result.english_segment_ids == []
    assert result.excluded_segment_ids == [
        "segment_1",
        "segment_2",
    ]

    assert result.error is None
    assert result.warnings
    assert result.limitations


def test_insufficient_speech_returns_controlled_outcome(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Short usable speech should return insufficient evidence."""

    _configure_settings(monkeypatch)

    short_recognition_result = (
        _successful_recognition_result()
    )

    short_recognition_result.segments = [
        RawTranscriptSegment(
            segment_id="segment_1",
            start_seconds=0.0,
            end_seconds=4.0,
            text="This sample is too short.",
            language_code="en",
            words=[],
        ),
    ]

    short_recognition_result.transcript = (
        "This sample is too short."
    )

    monkeypatch.setattr(
        speech_to_text_agent,
        "recognize_speech",
        lambda request: (
            short_recognition_result
        ),
    )

    monkeypatch.setattr(
        speech_to_text_agent,
        "validate_transcript_quality",
        lambda request: (
            _insufficient_quality_result()
        ),
    )

    result = (
        speech_to_text_agent
        .run_speech_to_text_agent(
            _create_request(tmp_path)
        )
    )

    assert result.status == (
        "insufficient_evidence"
    )
    assert result.usable_speech_seconds == 4.0
    assert result.error is None
    assert result.warnings


def test_invalid_timestamps_return_insufficient_evidence(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Structurally invalid transcript should not reach Agent 3."""

    _configure_settings(monkeypatch)

    monkeypatch.setattr(
        speech_to_text_agent,
        "recognize_speech",
        lambda request: (
            _successful_recognition_result()
        ),
    )

    monkeypatch.setattr(
        speech_to_text_agent,
        "validate_transcript_quality",
        lambda request: (
            _invalid_quality_result()
        ),
    )

    result = (
        speech_to_text_agent
        .run_speech_to_text_agent(
            _create_request(tmp_path)
        )
    )

    assert result.status == (
        "insufficient_evidence"
    )

    assert any(
        "timestamp"
        in limitation.lower()
        for limitation in result.limitations
    )

    assert result.error is None


def test_retryable_recognition_failure_is_retried(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A temporary Gemini failure should be retried once."""

    _configure_settings(monkeypatch)

    retryable_error = _create_failure_error(
        error_code=(
            TranscriptionErrorCode
            .TRANSCRIPTION_TIMEOUT
        ),
        retryable=True,
    )

    recognition_calls = 0

    def mock_recognition(
        request: Any,
    ) -> SpeechRecognitionResult:
        nonlocal recognition_calls
        recognition_calls += 1

        if recognition_calls == 1:
            return SpeechRecognitionResult(
                status="retryable_failure",
                provider="gemini",
                model_name=MODEL_NAME,
                error=retryable_error,
            )

        return _successful_recognition_result()

    monkeypatch.setattr(
        speech_to_text_agent,
        "recognize_speech",
        mock_recognition,
    )

    monkeypatch.setattr(
        speech_to_text_agent,
        "validate_transcript_quality",
        lambda request: _valid_quality_result(),
    )

    result = (
        speech_to_text_agent
        .run_speech_to_text_agent(
            _create_request(tmp_path)
        )
    )

    assert recognition_calls == 2
    assert result.status == "success"
    assert result.error is None


def test_retryable_failure_after_limit_is_returned(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Exhausted Gemini retries should remain retryable failure."""

    _configure_settings(monkeypatch)

    retryable_error = _create_failure_error(
        error_code=(
            TranscriptionErrorCode
            .TRANSCRIPTION_RATE_LIMITED
        ),
        retryable=True,
    )

    recognition_calls = 0

    def mock_recognition(
        request: Any,
    ) -> SpeechRecognitionResult:
        nonlocal recognition_calls
        recognition_calls += 1

        return SpeechRecognitionResult(
            status="retryable_failure",
            provider="gemini",
            model_name=MODEL_NAME,
            error=retryable_error,
        )

    monkeypatch.setattr(
        speech_to_text_agent,
        "recognize_speech",
        mock_recognition,
    )

    quality_called = False

    def mock_quality(
        request: Any,
    ) -> TranscriptQualityResult:
        nonlocal quality_called
        quality_called = True
        return _valid_quality_result()

    monkeypatch.setattr(
        speech_to_text_agent,
        "validate_transcript_quality",
        mock_quality,
    )

    result = (
        speech_to_text_agent
        .run_speech_to_text_agent(
            _create_request(tmp_path)
        )
    )

    assert recognition_calls == 2
    assert quality_called is False

    assert result.status == "retryable_failure"
    assert result.error is not None
    assert (
        result.error.error_code
        == "TRANSCRIPTION_RATE_LIMITED"
    )
    assert result.error.retryable is True


def test_terminal_recognition_failure_is_not_retried(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Permanent Gemini failure should stop immediately."""

    _configure_settings(monkeypatch)

    terminal_error = _create_failure_error(
        error_code=(
            TranscriptionErrorCode
            .AUTHENTICATION_FAILED
        ),
        retryable=False,
    )

    recognition_calls = 0

    def mock_recognition(
        request: Any,
    ) -> SpeechRecognitionResult:
        nonlocal recognition_calls
        recognition_calls += 1

        return SpeechRecognitionResult(
            status="terminal_failure",
            provider="gemini",
            model_name=MODEL_NAME,
            error=terminal_error,
        )

    monkeypatch.setattr(
        speech_to_text_agent,
        "recognize_speech",
        mock_recognition,
    )

    result = (
        speech_to_text_agent
        .run_speech_to_text_agent(
            _create_request(tmp_path)
        )
    )

    assert recognition_calls == 1

    assert result.status == "terminal_failure"
    assert result.error is not None
    assert (
        result.error.error_code
        == "AUTHENTICATION_FAILED"
    )
    assert result.error.retryable is False


def test_quality_validation_is_not_retried(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Deterministic quality validation should run once."""

    _configure_settings(monkeypatch)

    monkeypatch.setattr(
        speech_to_text_agent,
        "recognize_speech",
        lambda request: (
            _successful_recognition_result()
        ),
    )

    quality_calls = 0

    def mock_quality(
        request: Any,
    ) -> TranscriptQualityResult:
        nonlocal quality_calls
        quality_calls += 1
        return _invalid_quality_result()

    monkeypatch.setattr(
        speech_to_text_agent,
        "validate_transcript_quality",
        mock_quality,
    )

    result = (
        speech_to_text_agent
        .run_speech_to_text_agent(
            _create_request(tmp_path)
        )
    )

    assert quality_calls == 1
    assert result.status == (
        "insufficient_evidence"
    )


def test_recognition_failure_without_error_is_controlled(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A malformed failed result should become terminal failure."""

    _configure_settings(monkeypatch)

    invalid_result = (
        SpeechRecognitionResult.model_construct(
            status="terminal_failure",
            provider="gemini",
            model_name=MODEL_NAME,
            primary_language=None,
            primary_language_confidence=None,
            english_probability=None,
            transcript="",
            segments=[],
            code_switching_detected=False,
            detected_language_codes=[],
            uploaded_file_name=None,
            warnings=[],
            error=None,
        )
    )

    monkeypatch.setattr(
        speech_to_text_agent,
        "recognize_speech",
        lambda request: invalid_result,
    )

    result = (
        speech_to_text_agent
        .run_speech_to_text_agent(
            _create_request(tmp_path)
        )
    )

    assert result.status == "terminal_failure"
    assert result.error is not None
    assert (
        result.error.error_code
        == "UNEXPECTED_TRANSCRIPTION_ERROR"
    )


def test_recognition_warnings_are_preserved(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Provider warnings should be included in final output."""

    _configure_settings(monkeypatch)

    recognition_result = (
        _successful_recognition_result()
    )

    recognition_result.warnings = [
        "Some words could not be identified reliably.",
    ]

    monkeypatch.setattr(
        speech_to_text_agent,
        "recognize_speech",
        lambda request: recognition_result,
    )

    monkeypatch.setattr(
        speech_to_text_agent,
        "validate_transcript_quality",
        lambda request: _valid_quality_result(),
    )

    result = (
        speech_to_text_agent
        .run_speech_to_text_agent(
            _create_request(tmp_path)
        )
    )

    assert result.status == "success"
    assert (
        "Some words could not be identified reliably."
        in result.warnings
    )


def test_agent_does_not_duplicate_messages(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Duplicate warnings and limitations should be removed."""

    _configure_settings(monkeypatch)

    recognition_result = (
        _successful_recognition_result()
    )

    duplicate_warning = (
        "Non-English transcript segments were detected."
    )

    recognition_result.warnings = [
        duplicate_warning,
    ]

    quality_result = _limited_quality_result()
    quality_result.warnings = [
        duplicate_warning,
    ]

    monkeypatch.setattr(
        speech_to_text_agent,
        "recognize_speech",
        lambda request: recognition_result,
    )

    monkeypatch.setattr(
        speech_to_text_agent,
        "validate_transcript_quality",
        lambda request: quality_result,
    )

    result = (
        speech_to_text_agent
        .run_speech_to_text_agent(
            _create_request(tmp_path)
        )
    )

    assert result.status == "limited"
    assert (
        result.warnings.count(
            duplicate_warning
        )
        == 1
    )