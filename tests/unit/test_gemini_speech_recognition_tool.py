
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from models.transcription_models import (
    SpeechRecognitionRequest,
)
from tools.transcription import (
    gemini_speech_recognition_tool,
)


MODEL_NAME = "gemini-3.5-transcribe"


class FakeInteractionResponse:
    """Mock Gemini response containing native word annotations."""

    def __init__(
        self,
        *,
        output_text: str = (
            "Hello, this is a transcription test."
        ),
        annotations: list[dict[str, Any]] | None = None,
    ) -> None:
        self.output_text = output_text

        self.annotations = (
            annotations
            if annotations is not None
            else [
                {
                    "type": "word_info",
                    "text": "Hello,",
                    "start_offset": "0.000s",
                    "end_offset": "0.500s",
                },
                {
                    "type": "word_info",
                    "text": "this",
                    "start_offset": "0.600s",
                    "end_offset": "0.900s",
                },
                {
                    "type": "word_info",
                    "text": "is",
                    "start_offset": "1.000s",
                    "end_offset": "1.200s",
                },
                {
                    "type": "word_info",
                    "text": "a",
                    "start_offset": "1.300s",
                    "end_offset": "1.400s",
                },
                {
                    "type": "word_info",
                    "text": "transcription",
                    "start_offset": "1.500s",
                    "end_offset": "2.300s",
                },
                {
                    "type": "word_info",
                    "text": "test.",
                    "start_offset": "2.400s",
                    "end_offset": "3.000s",
                },
            ]
        )

    def model_dump(
        self,
        *,
        mode: str = "python",
        exclude_none: bool = False,
    ) -> dict[str, Any]:
        """Return the native Gemini response structure."""

        return {
            "status": "completed",
            "model": MODEL_NAME,
            "output_text": self.output_text,
            "steps": [
                {
                    "content": [
                        {
                            "text": self.output_text,
                            "annotations": (
                                self.annotations
                            ),
                        }
                    ]
                }
            ],
        }


class FakeUploadedFile:
    """Mock Gemini uploaded-file response."""

    name = "files/test-audio"
    uri = "https://example.test/files/test-audio"
    mime_type = "audio/wav"


class FakeFilesClient:
    """Mock Gemini Files API."""

    def __init__(
        self,
        *,
        upload_error: Exception | None = None,
        delete_error: Exception | None = None,
        uploaded_file: Any = None,
    ) -> None:
        self.upload_error = upload_error
        self.delete_error = delete_error

        self.uploaded_file = (
            uploaded_file
            if uploaded_file is not None
            else FakeUploadedFile()
        )

        self.upload_calls: list[
            dict[str, Any]
        ] = []

        self.deleted_names: list[str] = []

    def upload(
        self,
        *,
        file: str,
        config: dict[str, Any] | None = None,
    ) -> Any:
        """Mock audio upload."""

        self.upload_calls.append(
            {
                "file": file,
                "config": config,
            }
        )

        if self.upload_error is not None:
            raise self.upload_error

        return self.uploaded_file

    def delete(
        self,
        *,
        name: str,
    ) -> None:
        """Mock remote-file deletion."""

        self.deleted_names.append(name)

        if self.delete_error is not None:
            raise self.delete_error


class FakeInteractionsClient:
    """Mock Gemini Interactions API."""

    def __init__(
        self,
        *,
        output_text: str | None = None,
        annotations: (
            list[dict[str, Any]] | None
        ) = None,
        create_error: Exception | None = None,
    ) -> None:
        self.output_text = (
            output_text
            if output_text is not None
            else (
                "Hello, this is a "
                "transcription test."
            )
        )

        self.annotations = annotations
        self.create_error = create_error

        self.create_calls: list[
            dict[str, Any]
        ] = []

    def create(
        self,
        **kwargs: Any,
    ) -> FakeInteractionResponse:
        """Return a native Gemini-like response."""

        self.create_calls.append(kwargs)

        if self.create_error is not None:
            raise self.create_error

        return FakeInteractionResponse(
            output_text=self.output_text,
            annotations=self.annotations,
        )


class FakeGeminiClient:
    """Mock Gemini client with Files and Interactions APIs."""

    def __init__(
        self,
        *,
        files_client: FakeFilesClient | None = None,
        interactions_client: (
            FakeInteractionsClient | None
        ) = None,
    ) -> None:
        self.files = (
            files_client
            if files_client is not None
            else FakeFilesClient()
        )

        self.interactions = (
            interactions_client
            if interactions_client is not None
            else FakeInteractionsClient()
        )


class FakeGeminiError(Exception):
    """Mock Gemini SDK exception with an HTTP status code."""

    def __init__(
        self,
        message: str,
        status_code: int,
    ) -> None:
        super().__init__(message)

        self.status_code = status_code


def _allow_test_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Allow pytest temporary paths in unit tests."""

    monkeypatch.setattr(
        gemini_speech_recognition_tool,
        "validate_temporary_path",
        lambda path: Path(path).resolve(
            strict=False
        ),
    )


def _configure_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Provide settings required by the Gemini tool."""

    fake_settings = SimpleNamespace(
        gemini_transcription_model=MODEL_NAME,
        gemini_api_version="v1beta",
        transcription_timeout_seconds=300,
        maximum_media_duration_seconds=900,
        get_gemini_api_key=(
            lambda: "test-api-key"
        ),
    )

    monkeypatch.setattr(
        gemini_speech_recognition_tool,
        "get_settings",
        lambda: fake_settings,
    )


def _configure_fake_client(
    monkeypatch: pytest.MonkeyPatch,
    client: FakeGeminiClient,
) -> None:
    """Configure the tool to return a fake Gemini client."""

    monkeypatch.setattr(
        gemini_speech_recognition_tool,
        "_create_gemini_client",
        lambda: client,
    )


def _create_audio_file(
    tmp_path: Path,
) -> Path:
    """Create a non-empty mock WAV file."""

    audio_path = (
        tmp_path / "normalized_audio.wav"
    )

    audio_path.write_bytes(
        b"mock wav content"
    )

    return audio_path


def _create_request(
    audio_path: Path,
    *,
    audio_duration_seconds: float = 30.0,
    include_word_timestamps: bool = True,
) -> SpeechRecognitionRequest:
    """Create a valid speech-recognition request."""

    return SpeechRecognitionRequest(
        request_id="request_123",
        audio_path=audio_path,
        audio_duration_seconds=(
            audio_duration_seconds
        ),
        expected_language="en",
        include_word_timestamps=(
            include_word_timestamps
        ),
        enable_speaker_diarization=False,
        preserve_code_switching=True,
        custom_vocabulary=[],
    )


def test_speech_recognition_succeeds(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A valid native Gemini response should succeed."""

    _allow_test_paths(monkeypatch)
    _configure_settings(monkeypatch)

    audio_path = _create_audio_file(
        tmp_path
    )

    client = FakeGeminiClient()

    _configure_fake_client(
        monkeypatch,
        client,
    )

    result = (
        gemini_speech_recognition_tool
        .recognize_speech(
            _create_request(audio_path)
        )
    )

    assert result.status == "success"
    assert result.provider == "gemini"
    assert result.model_name == MODEL_NAME

    assert result.primary_language == "en"
    assert result.english_probability is None

    assert result.transcript == (
        "Hello, this is a transcription test."
    )

    assert len(result.segments) == 1

    first_segment = result.segments[0]

    assert first_segment.segment_id == (
        "segment_1"
    )
    assert first_segment.language_code == "en"
    assert len(first_segment.words) == 6

    assert result.code_switching_detected is False
    assert result.detected_language_codes == [
        "en",
    ]
    assert result.error is None


def test_audio_is_uploaded_as_wav(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Normalized audio should upload as audio/wav."""

    _allow_test_paths(monkeypatch)
    _configure_settings(monkeypatch)

    audio_path = _create_audio_file(
        tmp_path
    )

    files_client = FakeFilesClient()

    client = FakeGeminiClient(
        files_client=files_client,
    )

    _configure_fake_client(
        monkeypatch,
        client,
    )

    result = (
        gemini_speech_recognition_tool
        .recognize_speech(
            _create_request(audio_path)
        )
    )

    assert result.status == "success"
    assert len(files_client.upload_calls) == 1

    upload_call = files_client.upload_calls[0]

    assert upload_call["file"] == str(
        audio_path.resolve()
    )

    assert upload_call["config"] == {
        "mime_type": "audio/wav",
    }


def test_transcription_request_uses_audio_uri(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Transcription request should use the uploaded URI."""

    _allow_test_paths(monkeypatch)
    _configure_settings(monkeypatch)

    audio_path = _create_audio_file(
        tmp_path
    )

    interactions_client = (
        FakeInteractionsClient()
    )

    client = FakeGeminiClient(
        interactions_client=(
            interactions_client
        ),
    )

    _configure_fake_client(
        monkeypatch,
        client,
    )

    result = (
        gemini_speech_recognition_tool
        .recognize_speech(
            _create_request(audio_path)
        )
    )

    assert result.status == "success"
    assert len(
        interactions_client.create_calls
    ) == 1

    create_call = (
        interactions_client.create_calls[0]
    )

    assert create_call["model"] == MODEL_NAME

    audio_inputs = [
        item
        for item in create_call["input"]
        if item.get("type") == "audio"
    ]

    assert len(audio_inputs) == 1

    assert audio_inputs[0]["uri"] == (
        FakeUploadedFile.uri
    )

    assert audio_inputs[0]["mime_type"] == (
        "audio/wav"
    )

    transcription_config = (
        create_call["generation_config"]
        ["transcription_config"]
    )

    transcription_mode = (
        transcription_config["mode"]
    )

    assert transcription_mode["type"] == (
        "verbatim"
    )

    assert (
        transcription_mode[
            "timestamp_granularities"
        ]
        == ["word"]
    )


def test_remote_file_is_deleted_after_success(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Uploaded Gemini audio should be deleted."""

    _allow_test_paths(monkeypatch)
    _configure_settings(monkeypatch)

    audio_path = _create_audio_file(
        tmp_path
    )

    files_client = FakeFilesClient()

    client = FakeGeminiClient(
        files_client=files_client,
    )

    _configure_fake_client(
        monkeypatch,
        client,
    )

    result = (
        gemini_speech_recognition_tool
        .recognize_speech(
            _create_request(audio_path)
        )
    )

    assert result.status == "success"

    assert files_client.deleted_names == [
        "files/test-audio",
    ]


def test_native_word_timestamps_are_extracted(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Native Gemini annotations should become words."""

    _allow_test_paths(monkeypatch)
    _configure_settings(monkeypatch)

    audio_path = _create_audio_file(
        tmp_path
    )

    client = FakeGeminiClient()

    _configure_fake_client(
        monkeypatch,
        client,
    )

    result = (
        gemini_speech_recognition_tool
        .recognize_speech(
            _create_request(audio_path)
        )
    )

    assert result.status == "success"
    assert result.segments

    words = result.segments[0].words

    assert len(words) == 6

    assert words[0].text == "Hello,"
    assert words[0].start_seconds == 0.0
    assert words[0].end_seconds == 0.5

    assert words[-1].text == "test."
    assert words[-1].start_seconds == 2.4
    assert words[-1].end_seconds == 3.0


def test_expected_language_is_used_as_fallback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Expected language should label unlabelled words."""

    _allow_test_paths(monkeypatch)
    _configure_settings(monkeypatch)

    audio_path = _create_audio_file(
        tmp_path
    )

    client = FakeGeminiClient()

    _configure_fake_client(
        monkeypatch,
        client,
    )

    result = (
        gemini_speech_recognition_tool
        .recognize_speech(
            _create_request(audio_path)
        )
    )

    assert result.status == "success"
    assert result.primary_language == "en"

    assert result.detected_language_codes == [
        "en",
    ]

    assert result.code_switching_detected is False

    assert all(
        segment.language_code == "en"
        for segment in result.segments
    )

    assert all(
        word.language_code == "en"
        for segment in result.segments
        for word in segment.words
    )

    assert result.warnings


def test_missing_audio_file_is_terminal(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A missing WAV file should not be uploaded."""

    _allow_test_paths(monkeypatch)
    _configure_settings(monkeypatch)

    audio_path = (
        tmp_path / "missing_audio.wav"
    )

    result = (
        gemini_speech_recognition_tool
        .recognize_speech(
            _create_request(audio_path)
        )
    )

    assert result.status == "terminal_failure"
    assert result.error is not None

    assert (
        result.error.error_code
        == "AUDIO_FILE_NOT_FOUND"
    )

    assert result.error.retryable is False

def test_empty_audio_file_is_terminal(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """An empty audio file should not be uploaded."""

    _allow_test_paths(monkeypatch)
    _configure_settings(monkeypatch)

    audio_path = (
        tmp_path / "normalized_audio.wav"
    )

    audio_path.touch()

    result = (
        gemini_speech_recognition_tool
        .recognize_speech(
            _create_request(audio_path)
        )
    )

    assert result.status == "terminal_failure"
    assert result.error is not None

    assert (
        result.error.error_code
        == "AUDIO_FILE_EMPTY"
    )


def test_audio_duration_above_limit_is_terminal(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Audio exceeding the configured limit should fail."""

    _allow_test_paths(monkeypatch)
    _configure_settings(monkeypatch)

    audio_path = _create_audio_file(
        tmp_path
    )

    result = (
        gemini_speech_recognition_tool
        .recognize_speech(
            _create_request(
                audio_path,
                audio_duration_seconds=901.0,
            )
        )
    )

    assert result.status == "terminal_failure"
    assert result.error is not None

    assert (
        result.error.error_code
        == "INVALID_AUDIO_DURATION"
    )


def test_missing_api_key_is_terminal(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Missing Gemini API key should fail."""

    _allow_test_paths(monkeypatch)
    _configure_settings(monkeypatch)

    audio_path = _create_audio_file(
        tmp_path
    )

    def raise_missing_key() -> None:
        raise ValueError(
            "GEMINI_API_KEY is not configured."
        )

    monkeypatch.setattr(
        gemini_speech_recognition_tool,
        "_create_gemini_client",
        raise_missing_key,
    )

    result = (
        gemini_speech_recognition_tool
        .recognize_speech(
            _create_request(audio_path)
        )
    )

    assert result.status == "terminal_failure"
    assert result.error is not None

    assert (
        result.error.error_code
        == "GEMINI_API_KEY_MISSING"
    )


@pytest.mark.parametrize(
    (
        "status_code",
        "expected_error_code",
        "expected_retryable",
    ),
    [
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
            "TRANSCRIPTION_MODEL_UNAVAILABLE",
            False,
        ),
        (
            429,
            "TRANSCRIPTION_RATE_LIMITED",
            True,
        ),
        (
            500,
            "TRANSCRIPTION_API_FAILED",
            True,
        ),
        (
            503,
            "TRANSCRIPTION_API_FAILED",
            True,
        ),
    ],
)
def test_transcription_api_errors_are_classified(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    status_code: int,
    expected_error_code: str,
    expected_retryable: bool,
) -> None:
    """Gemini API errors should be classified."""

    _allow_test_paths(monkeypatch)
    _configure_settings(monkeypatch)

    audio_path = _create_audio_file(
        tmp_path
    )

    interactions_client = (
        FakeInteractionsClient(
            create_error=FakeGeminiError(
                message=(
                    f"Gemini failed with "
                    f"HTTP {status_code}"
                ),
                status_code=status_code,
            )
        )
    )

    files_client = FakeFilesClient()

    client = FakeGeminiClient(
        files_client=files_client,
        interactions_client=(
            interactions_client
        ),
    )

    _configure_fake_client(
        monkeypatch,
        client,
    )

    result = (
        gemini_speech_recognition_tool
        .recognize_speech(
            _create_request(audio_path)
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

    assert files_client.deleted_names == [
        "files/test-audio",
    ]


def test_upload_failure_is_classified(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A permanent upload failure should be controlled."""

    _allow_test_paths(monkeypatch)
    _configure_settings(monkeypatch)

    audio_path = _create_audio_file(
        tmp_path
    )

    files_client = FakeFilesClient(
        upload_error=RuntimeError(
            "Upload failed"
        )
    )

    client = FakeGeminiClient(
        files_client=files_client,
    )

    _configure_fake_client(
        monkeypatch,
        client,
    )

    result = (
        gemini_speech_recognition_tool
        .recognize_speech(
            _create_request(audio_path)
        )
    )

    assert result.status == "terminal_failure"
    assert result.error is not None

    assert (
        result.error.error_code
        == "AUDIO_UPLOAD_FAILED"
    )


def test_upload_rate_limit_is_retryable(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """An upload rate limit should permit retry."""

    _allow_test_paths(monkeypatch)
    _configure_settings(monkeypatch)

    audio_path = _create_audio_file(
        tmp_path
    )

    files_client = FakeFilesClient(
        upload_error=FakeGeminiError(
            message="HTTP 429 rate limited",
            status_code=429,
        )
    )

    client = FakeGeminiClient(
        files_client=files_client,
    )

    _configure_fake_client(
        monkeypatch,
        client,
    )

    result = (
        gemini_speech_recognition_tool
        .recognize_speech(
            _create_request(audio_path)
        )
    )

    assert result.status == "retryable_failure"
    assert result.error is not None

    assert (
        result.error.error_code
        == "TRANSCRIPTION_RATE_LIMITED"
    )


def test_empty_transcript_is_terminal(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """An empty Gemini transcript should be terminal."""

    _allow_test_paths(monkeypatch)
    _configure_settings(monkeypatch)

    audio_path = _create_audio_file(
        tmp_path
    )

    client = FakeGeminiClient(
        interactions_client=(
            FakeInteractionsClient(
                output_text="",
                annotations=[],
            )
        ),
    )

    _configure_fake_client(
        monkeypatch,
        client,
    )

    result = (
        gemini_speech_recognition_tool
        .recognize_speech(
            _create_request(audio_path)
        )
    )

    assert result.status == "terminal_failure"
    assert result.error is not None

    assert (
        result.error.error_code
        == "EMPTY_TRANSCRIPT"
    )

    assert result.error.retryable is False


def test_missing_word_timestamps_is_terminal(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Transcript without native timestamps should fail."""

    _allow_test_paths(monkeypatch)
    _configure_settings(monkeypatch)

    audio_path = _create_audio_file(
        tmp_path
    )

    client = FakeGeminiClient(
        interactions_client=(
            FakeInteractionsClient(
                output_text=(
                    "A valid transcript without timestamps."
                ),
                annotations=[],
            )
        ),
    )

    _configure_fake_client(
        monkeypatch,
        client,
    )

    result = (
        gemini_speech_recognition_tool
        .recognize_speech(
            _create_request(audio_path)
        )
    )

    assert result.status == "terminal_failure"
    assert result.error is not None

    assert (
        result.error.error_code
        == "INVALID_TRANSCRIPTION_RESPONSE"
    )

    assert result.error.retryable is False


def test_invalid_word_annotations_are_skipped(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Malformed word annotations should be ignored."""

    _allow_test_paths(monkeypatch)
    _configure_settings(monkeypatch)

    audio_path = _create_audio_file(
        tmp_path
    )

    annotations = [
        {
            "type": "word_info",
            "text": "invalid",
            "start_offset": "bad-value",
            "end_offset": "1.000s",
        },
        {
            "type": "word_info",
            "text": "Valid",
            "start_offset": "1.100s",
            "end_offset": "1.600s",
        },
    ]

    client = FakeGeminiClient(
        interactions_client=(
            FakeInteractionsClient(
                output_text="Valid",
                annotations=annotations,
            )
        ),
    )

    _configure_fake_client(
        monkeypatch,
        client,
    )

    result = (
        gemini_speech_recognition_tool
        .recognize_speech(
            _create_request(audio_path)
        )
    )

    assert result.status == "success"
    assert len(result.segments) == 1
    assert len(result.segments[0].words) == 1

    assert (
        result.segments[0].words[0].text
        == "Valid"
    )


def test_duplicate_word_annotations_are_removed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Exact duplicate timestamp records should be removed."""

    _allow_test_paths(monkeypatch)
    _configure_settings(monkeypatch)

    audio_path = _create_audio_file(
        tmp_path
    )

    duplicate_annotation = {
        "type": "word_info",
        "text": "Hello",
        "start_offset": "0.000s",
        "end_offset": "0.500s",
    }

    client = FakeGeminiClient(
        interactions_client=(
            FakeInteractionsClient(
                output_text="Hello",
                annotations=[
                    duplicate_annotation,
                    dict(duplicate_annotation),
                ],
            )
        ),
    )

    _configure_fake_client(
        monkeypatch,
        client,
    )

    result = (
        gemini_speech_recognition_tool
        .recognize_speech(
            _create_request(audio_path)
        )
    )

    assert result.status == "success"
    assert len(result.segments) == 1

    assert len(
        result.segments[0].words
    ) == 1


def test_large_silence_gap_starts_new_segment(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A large gap should create another segment."""

    _allow_test_paths(monkeypatch)
    _configure_settings(monkeypatch)

    audio_path = _create_audio_file(
        tmp_path
    )

    annotations = [
        {
            "type": "word_info",
            "text": "First.",
            "start_offset": "0.000s",
            "end_offset": "0.500s",
        },
        {
            "type": "word_info",
            "text": "Second.",
            "start_offset": "2.000s",
            "end_offset": "2.500s",
        },
    ]

    client = FakeGeminiClient(
        interactions_client=(
            FakeInteractionsClient(
                output_text="First. Second.",
                annotations=annotations,
            )
        ),
    )

    _configure_fake_client(
        monkeypatch,
        client,
    )

    result = (
        gemini_speech_recognition_tool
        .recognize_speech(
            _create_request(audio_path)
        )
    )

    assert result.status == "success"
    assert len(result.segments) == 2

    assert (
        result.segments[0].text == "First."
    )

    assert (
        result.segments[1].text == "Second."
    )


def test_cleanup_failure_does_not_replace_success(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """
    Remote cleanup failure should not discard a valid
    transcription result.
    """

    _allow_test_paths(monkeypatch)
    _configure_settings(monkeypatch)

    audio_path = _create_audio_file(
        tmp_path
    )

    files_client = FakeFilesClient(
        delete_error=RuntimeError(
            "Remote deletion failed"
        )
    )

    client = FakeGeminiClient(
        files_client=files_client,
    )

    _configure_fake_client(
        monkeypatch,
        client,
    )

    result = (
        gemini_speech_recognition_tool
        .recognize_speech(
            _create_request(audio_path)
        )
    )

    assert result.status == "success"
    assert result.transcript
    assert result.error is None

    assert files_client.deleted_names == [
        "files/test-audio",
    ]
    #assert result.error.retryable is False
def test_missing_word_timestamps_is_terminal(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Plain transcript without native timestamps should fail."""

    _allow_test_paths(monkeypatch)
    _configure_settings(monkeypatch)

    audio_path = _create_audio_file(
        tmp_path
    )

    client = FakeGeminiClient(
        interactions_client=(
            FakeInteractionsClient(
                output_text=(
                    "A valid transcript without timestamps."
                ),
                annotations=[],
            )
        ),
    )

    _configure_fake_client(
        monkeypatch,
        client,
    )

    result = (
        gemini_speech_recognition_tool
        .recognize_speech(
            _create_request(audio_path)
        )
    )

    assert result.status == "terminal_failure"
    assert result.error is not None
    assert (
        result.error.error_code
        == "INVALID_TRANSCRIPTION_RESPONSE"
    )
    assert result.error.retryable is False    
def test_native_word_timestamps_are_extracted(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Native Gemini annotations should become words."""

    _allow_test_paths(monkeypatch)
    _configure_settings(monkeypatch)

    audio_path = _create_audio_file(
        tmp_path
    )

    client = FakeGeminiClient()

    _configure_fake_client(
        monkeypatch,
        client,
    )

    result = (
        gemini_speech_recognition_tool
        .recognize_speech(
            _create_request(audio_path)
        )
    )

    assert result.status == "success"
    assert result.segments

    words = result.segments[0].words

    assert len(words) == 6

    assert words[0].text == "Hello,"
    assert words[0].start_seconds == 0.0
    assert words[0].end_seconds == 0.5

    assert words[-1].text == "test."
    assert words[-1].start_seconds == 2.4
    assert words[-1].end_seconds == 3.0