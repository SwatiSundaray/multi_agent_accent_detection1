from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from agents import video_processing_agent
from models.error_models import (
    VideoProcessingErrorCode,
    create_video_processing_error,
)
from models.video_models import (
    AudioConversionResult,
    AudioValidationResult,
    MediaDownloadResult,
    MediaMetadataResult,
    MediaSourceType,
    ToolStatus,
    URLValidationResult,
    VideoProcessingRequest,
)


SUCCESS = ToolStatus.SUCCESS.value
RETRYABLE_FAILURE = (
    ToolStatus.RETRYABLE_FAILURE.value
)
TERMINAL_FAILURE = (
    ToolStatus.TERMINAL_FAILURE.value
)


def _configure_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Provide controlled Agent 1 settings."""

    fake_settings = SimpleNamespace(
        maximum_metadata_attempts=2,
        maximum_download_attempts=2,
        maximum_conversion_attempts=2,
        maximum_download_size_bytes=(
            500 * 1024 * 1024
        ),
        download_timeout_seconds=300,
        conversion_timeout_seconds=300,
        probe_timeout_seconds=30,
        minimum_media_duration_seconds=10,
        maximum_media_duration_seconds=900,
        target_sample_rate_hz=16000,
        target_channels=1,
        target_audio_codec="pcm_s16le",
    )

    monkeypatch.setattr(
        video_processing_agent,
        "get_settings",
        lambda: fake_settings,
    )


def _create_request() -> VideoProcessingRequest:
    """Create a valid Agent 1 request."""

    return VideoProcessingRequest(
        request_id="request_123",
        video_url=(
            "https://www.youtube.com/watch?v=test123"
        ),
    )


def _create_temporary_paths(
    tmp_path: Path,
) -> SimpleNamespace:
    """Create controlled temporary paths."""

    request_directory = tmp_path / "request_123"
    request_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    return SimpleNamespace(
        request_directory=request_directory,
        downloaded_media_base_path=(
            request_directory / "source_media"
        ),
        normalized_audio_path=(
            request_directory
            / "normalized_audio.wav"
        ),
    )


def _successful_url_result() -> URLValidationResult:
    """Return a successful URL-validation result."""

    return URLValidationResult(
        status=ToolStatus.SUCCESS,
        normalized_url=(
            "https://www.youtube.com/watch?v=test123"
        ),
        source_type=MediaSourceType.YOUTUBE,
        hostname="www.youtube.com",
        resolved_ip_addresses=[
            "142.250.183.206",
        ],
        redirect_chain=[],
    )


def _successful_metadata_result() -> MediaMetadataResult:
    """Return successful media metadata."""

    return MediaMetadataResult(
        status=ToolStatus.SUCCESS,
        source_type=MediaSourceType.YOUTUBE,
        source_id="test123",
        title="Accent Test Video",
        duration_seconds=120.0,
        webpage_url=(
            "https://www.youtube.com/watch?v=test123"
        ),
        has_audio=True,
        is_playlist=False,
        is_live=False,
        audio_format_id="audio_high",
        audio_extension="webm",
        estimated_size_bytes=2_000_000,
    )


def _successful_download_result(
    downloaded_file: Path,
) -> MediaDownloadResult:
    """Return a successful media-download result."""

    downloaded_file.write_bytes(
        b"mock downloaded media"
    )

    return MediaDownloadResult(
        status=ToolStatus.SUCCESS,
        downloaded_file_path=downloaded_file,
        file_size_bytes=(
            downloaded_file.stat().st_size
        ),
        media_extension=".webm",
    )


def _successful_conversion_result(
    normalized_audio: Path,
) -> AudioConversionResult:
    """Return a successful conversion result."""

    normalized_audio.write_bytes(
        b"mock normalized audio"
    )

    return AudioConversionResult(
        status=ToolStatus.SUCCESS,
        audio_file_path=normalized_audio,
        file_size_bytes=(
            normalized_audio.stat().st_size
        ),
    )


def _successful_validation_result(
    normalized_audio: Path,
) -> AudioValidationResult:
    """Return a successful audio-validation result."""

    return AudioValidationResult(
        status=ToolStatus.SUCCESS,
        audio_file_path=normalized_audio,
        codec="pcm_s16le",
        sample_rate_hz=16000,
        channels=1,
        duration_seconds=120.0,
        file_size_bytes=(
            normalized_audio.stat().st_size
        ),
        audio_stream_count=1,
    )


def _create_failure_error(
    *,
    error_code: VideoProcessingErrorCode,
    retryable: bool,
):
    """Create a controlled failure for mocked tools."""

    return create_video_processing_error(
        component="mock_tool",
        error_code=error_code,
        message="Mock tool failure.",
        user_message=(
            "The mocked operation failed."
        ),
        retryable=retryable,
    )


def _mock_successful_agent_dependencies(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> tuple[Path, Path]:
    """Mock every Agent 1 dependency for success."""

    _configure_settings(monkeypatch)

    temporary_paths = _create_temporary_paths(
        tmp_path
    )

    downloaded_file = (
        temporary_paths.request_directory
        / "source_media.webm"
    )

    normalized_audio = (
        temporary_paths.normalized_audio_path
    )

    monkeypatch.setattr(
        video_processing_agent,
        "validate_media_url",
        lambda request: _successful_url_result(),
    )

    monkeypatch.setattr(
        video_processing_agent,
        "get_media_metadata",
        lambda request: (
            _successful_metadata_result()
        ),
    )

    monkeypatch.setattr(
        video_processing_agent,
        "get_temporary_file_paths",
        lambda request_id: temporary_paths,
    )

    monkeypatch.setattr(
        video_processing_agent,
        "download_media",
        lambda request: (
            _successful_download_result(
                downloaded_file
            )
        ),
    )

    monkeypatch.setattr(
        video_processing_agent,
        "convert_audio",
        lambda request: (
            _successful_conversion_result(
                normalized_audio
            )
        ),
    )

    monkeypatch.setattr(
        video_processing_agent,
        "validate_audio_output",
        lambda request: (
            _successful_validation_result(
                normalized_audio
            )
        ),
    )

    monkeypatch.setattr(
        video_processing_agent,
        "delete_file",
        lambda request_id, file_path: (
            file_path.unlink(
                missing_ok=True
            )
        ),
    )

    return downloaded_file, normalized_audio


def test_video_processing_agent_succeeds(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Agent 1 should return validated normalized audio."""

    downloaded_file, normalized_audio = (
        _mock_successful_agent_dependencies(
            monkeypatch,
            tmp_path,
        )
    )

    result = (
        video_processing_agent
        .run_video_processing_agent(
            _create_request()
        )
    )

    assert result.status == SUCCESS
    assert result.request_id == "request_123"
    assert result.source_type == "youtube"
    assert result.source_id == "test123"
    assert result.audio_path == normalized_audio
    assert result.duration_seconds == 120.0
    assert result.sample_rate_hz == 16000
    assert result.channels == 1
    assert result.codec == "pcm_s16le"
    assert result.file_size_bytes == (
        normalized_audio.stat().st_size
    )
    assert result.error is None

    assert normalized_audio.exists()
    assert downloaded_file.exists() is False


def test_agent_calls_tools_in_correct_order(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Agent 1 should invoke tools in the required order."""

    _configure_settings(monkeypatch)

    temporary_paths = _create_temporary_paths(
        tmp_path
    )

    downloaded_file = (
        temporary_paths.request_directory
        / "source_media.webm"
    )

    normalized_audio = (
        temporary_paths.normalized_audio_path
    )

    calls: list[str] = []

    def mock_url_validation(
        request: Any,
    ) -> URLValidationResult:
        calls.append("url_validation")
        return _successful_url_result()

    def mock_metadata(
        request: Any,
    ) -> MediaMetadataResult:
        calls.append("metadata")
        return _successful_metadata_result()

    def mock_paths(
        request_id: str,
    ) -> SimpleNamespace:
        calls.append("temporary_paths")
        return temporary_paths

    def mock_download(
        request: Any,
    ) -> MediaDownloadResult:
        calls.append("download")
        return _successful_download_result(
            downloaded_file
        )

    def mock_conversion(
        request: Any,
    ) -> AudioConversionResult:
        calls.append("conversion")
        return _successful_conversion_result(
            normalized_audio
        )

    def mock_validation(
        request: Any,
    ) -> AudioValidationResult:
        calls.append("audio_validation")
        return _successful_validation_result(
            normalized_audio
        )

    def mock_delete(
        request_id: str,
        file_path: Path,
    ) -> None:
        calls.append("source_cleanup")
        file_path.unlink(
            missing_ok=True
        )

    monkeypatch.setattr(
        video_processing_agent,
        "validate_media_url",
        mock_url_validation,
    )
    monkeypatch.setattr(
        video_processing_agent,
        "get_media_metadata",
        mock_metadata,
    )
    monkeypatch.setattr(
        video_processing_agent,
        "get_temporary_file_paths",
        mock_paths,
    )
    monkeypatch.setattr(
        video_processing_agent,
        "download_media",
        mock_download,
    )
    monkeypatch.setattr(
        video_processing_agent,
        "convert_audio",
        mock_conversion,
    )
    monkeypatch.setattr(
        video_processing_agent,
        "validate_audio_output",
        mock_validation,
    )
    monkeypatch.setattr(
        video_processing_agent,
        "delete_file",
        mock_delete,
    )

    result = (
        video_processing_agent
        .run_video_processing_agent(
            _create_request()
        )
    )

    assert result.status == SUCCESS
    assert calls == [
        "url_validation",
        "metadata",
        "temporary_paths",
        "download",
        "conversion",
        "audio_validation",
        "source_cleanup",
    ]


def test_terminal_url_failure_stops_agent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The agent should stop immediately for an unsafe URL."""

    _configure_settings(monkeypatch)

    error = _create_failure_error(
        error_code=(
            VideoProcessingErrorCode
            .UNSAFE_DESTINATION
        ),
        retryable=False,
    )

    monkeypatch.setattr(
        video_processing_agent,
        "validate_media_url",
        lambda request: URLValidationResult(
            status=ToolStatus.TERMINAL_FAILURE,
            error=error,
        ),
    )

    metadata_called = False

    def mock_metadata(
        request: Any,
    ) -> MediaMetadataResult:
        nonlocal metadata_called
        metadata_called = True
        return _successful_metadata_result()

    monkeypatch.setattr(
        video_processing_agent,
        "get_media_metadata",
        mock_metadata,
    )

    result = (
        video_processing_agent
        .run_video_processing_agent(
            _create_request()
        )
    )

    assert result.status == TERMINAL_FAILURE
    assert result.error is not None
    assert (
        result.error.error_code
        == "UNSAFE_DESTINATION"
    )
    assert metadata_called is False


def test_retryable_metadata_failure_is_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Metadata retrieval should retry according to settings."""

    _configure_settings(monkeypatch)

    monkeypatch.setattr(
        video_processing_agent,
        "validate_media_url",
        lambda request: _successful_url_result(),
    )

    retryable_error = _create_failure_error(
        error_code=(
            VideoProcessingErrorCode
            .METADATA_EXTRACTION_FAILED
        ),
        retryable=True,
    )

    metadata_calls = 0

    def mock_metadata(
        request: Any,
    ) -> MediaMetadataResult:
        nonlocal metadata_calls
        metadata_calls += 1

        return MediaMetadataResult(
            status=ToolStatus.RETRYABLE_FAILURE,
            error=retryable_error,
        )

    monkeypatch.setattr(
        video_processing_agent,
        "get_media_metadata",
        mock_metadata,
    )

    result = (
        video_processing_agent
        .run_video_processing_agent(
            _create_request()
        )
    )

    assert metadata_calls == 2
    assert result.status == RETRYABLE_FAILURE
    assert result.error is not None
    assert (
        result.error.error_code
        == "METADATA_EXTRACTION_FAILED"
    )


def test_metadata_succeeds_on_second_attempt(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Agent 1 should continue when metadata retry succeeds."""

    _, normalized_audio = (
        _mock_successful_agent_dependencies(
            monkeypatch,
            tmp_path,
        )
    )

    retryable_error = _create_failure_error(
        error_code=(
            VideoProcessingErrorCode
            .METADATA_EXTRACTION_FAILED
        ),
        retryable=True,
    )

    metadata_calls = 0

    def mock_metadata(
        request: Any,
    ) -> MediaMetadataResult:
        nonlocal metadata_calls
        metadata_calls += 1

        if metadata_calls == 1:
            return MediaMetadataResult(
                status=ToolStatus.RETRYABLE_FAILURE,
                error=retryable_error,
            )

        return _successful_metadata_result()

    monkeypatch.setattr(
        video_processing_agent,
        "get_media_metadata",
        mock_metadata,
    )

    result = (
        video_processing_agent
        .run_video_processing_agent(
            _create_request()
        )
    )

    assert metadata_calls == 2
    assert result.status == SUCCESS
    assert result.audio_path == normalized_audio


def test_terminal_metadata_failure_is_not_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Permanent metadata failures should stop immediately."""

    _configure_settings(monkeypatch)

    monkeypatch.setattr(
        video_processing_agent,
        "validate_media_url",
        lambda request: _successful_url_result(),
    )

    terminal_error = _create_failure_error(
        error_code=(
            VideoProcessingErrorCode.PRIVATE_MEDIA
        ),
        retryable=False,
    )

    metadata_calls = 0

    def mock_metadata(
        request: Any,
    ) -> MediaMetadataResult:
        nonlocal metadata_calls
        metadata_calls += 1

        return MediaMetadataResult(
            status=ToolStatus.TERMINAL_FAILURE,
            error=terminal_error,
        )

    monkeypatch.setattr(
        video_processing_agent,
        "get_media_metadata",
        mock_metadata,
    )

    result = (
        video_processing_agent
        .run_video_processing_agent(
            _create_request()
        )
    )

    assert metadata_calls == 1
    assert result.status == TERMINAL_FAILURE
    assert result.error is not None
    assert result.error.error_code == "PRIVATE_MEDIA"


def test_retryable_download_failure_is_retried(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Download should retry when the failure is temporary."""

    _configure_settings(monkeypatch)

    temporary_paths = _create_temporary_paths(
        tmp_path
    )

    monkeypatch.setattr(
        video_processing_agent,
        "validate_media_url",
        lambda request: _successful_url_result(),
    )
    monkeypatch.setattr(
        video_processing_agent,
        "get_media_metadata",
        lambda request: (
            _successful_metadata_result()
        ),
    )
    monkeypatch.setattr(
        video_processing_agent,
        "get_temporary_file_paths",
        lambda request_id: temporary_paths,
    )

    retryable_error = _create_failure_error(
        error_code=(
            VideoProcessingErrorCode.DOWNLOAD_TIMEOUT
        ),
        retryable=True,
    )

    download_calls = 0

    def mock_download(
        request: Any,
    ) -> MediaDownloadResult:
        nonlocal download_calls
        download_calls += 1

        return MediaDownloadResult(
            status=ToolStatus.RETRYABLE_FAILURE,
            error=retryable_error,
        )

    monkeypatch.setattr(
        video_processing_agent,
        "download_media",
        mock_download,
    )

    result = (
        video_processing_agent
        .run_video_processing_agent(
            _create_request()
        )
    )

    assert download_calls == 2
    assert result.status == RETRYABLE_FAILURE
    assert result.error is not None
    assert result.error.error_code == "DOWNLOAD_TIMEOUT"


def test_conversion_failure_retries_once(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Retryable conversion failure should retry conversion."""

    _configure_settings(monkeypatch)

    temporary_paths = _create_temporary_paths(
        tmp_path
    )

    downloaded_file = (
        temporary_paths.request_directory
        / "source_media.webm"
    )

    monkeypatch.setattr(
        video_processing_agent,
        "validate_media_url",
        lambda request: _successful_url_result(),
    )
    monkeypatch.setattr(
        video_processing_agent,
        "get_media_metadata",
        lambda request: (
            _successful_metadata_result()
        ),
    )
    monkeypatch.setattr(
        video_processing_agent,
        "get_temporary_file_paths",
        lambda request_id: temporary_paths,
    )
    monkeypatch.setattr(
        video_processing_agent,
        "download_media",
        lambda request: (
            _successful_download_result(
                downloaded_file
            )
        ),
    )

    retryable_error = _create_failure_error(
        error_code=(
            VideoProcessingErrorCode
            .CONVERSION_TIMEOUT
        ),
        retryable=True,
    )

    conversion_calls = 0

    def mock_conversion(
        request: Any,
    ) -> AudioConversionResult:
        nonlocal conversion_calls
        conversion_calls += 1

        return AudioConversionResult(
            status=ToolStatus.RETRYABLE_FAILURE,
            error=retryable_error,
        )

    monkeypatch.setattr(
        video_processing_agent,
        "convert_audio",
        mock_conversion,
    )

    result = (
        video_processing_agent
        .run_video_processing_agent(
            _create_request()
        )
    )

    assert conversion_calls == 2
    assert result.status == RETRYABLE_FAILURE
    assert result.error is not None
    assert (
        result.error.error_code
        == "CONVERSION_TIMEOUT"
    )


def test_invalid_audio_output_repeats_conversion(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Retryable validation failure should repeat conversion."""

    _configure_settings(monkeypatch)

    temporary_paths = _create_temporary_paths(
        tmp_path
    )

    downloaded_file = (
        temporary_paths.request_directory
        / "source_media.webm"
    )

    normalized_audio = (
        temporary_paths.normalized_audio_path
    )

    monkeypatch.setattr(
        video_processing_agent,
        "validate_media_url",
        lambda request: _successful_url_result(),
    )
    monkeypatch.setattr(
        video_processing_agent,
        "get_media_metadata",
        lambda request: (
            _successful_metadata_result()
        ),
    )
    monkeypatch.setattr(
        video_processing_agent,
        "get_temporary_file_paths",
        lambda request_id: temporary_paths,
    )
    monkeypatch.setattr(
        video_processing_agent,
        "download_media",
        lambda request: (
            _successful_download_result(
                downloaded_file
            )
        ),
    )
    monkeypatch.setattr(
        video_processing_agent,
        "convert_audio",
        lambda request: (
            _successful_conversion_result(
                normalized_audio
            )
        ),
    )
    monkeypatch.setattr(
        video_processing_agent,
        "delete_file",
        lambda request_id, file_path: (
            file_path.unlink(
                missing_ok=True
            )
        ),
    )

    validation_calls = 0

    validation_error = _create_failure_error(
        error_code=(
            VideoProcessingErrorCode
            .INVALID_SAMPLE_RATE
        ),
        retryable=True,
    )

    def mock_validation(
        request: Any,
    ) -> AudioValidationResult:
        nonlocal validation_calls
        validation_calls += 1

        if validation_calls == 1:
            return AudioValidationResult(
                status=ToolStatus.RETRYABLE_FAILURE,
                error=validation_error,
            )

        return _successful_validation_result(
            normalized_audio
        )

    monkeypatch.setattr(
        video_processing_agent,
        "validate_audio_output",
        mock_validation,
    )

    result = (
        video_processing_agent
        .run_video_processing_agent(
            _create_request()
        )
    )

    assert validation_calls == 2
    assert result.status == SUCCESS


def test_source_cleanup_failure_does_not_fail_agent(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """
    Source cleanup failure should not invalidate valid audio.
    """

    _, normalized_audio = (
        _mock_successful_agent_dependencies(
            monkeypatch,
            tmp_path,
        )
    )

    def failing_delete(
        request_id: str,
        file_path: Path,
    ) -> None:
        raise OSError(
            "Mock cleanup failure"
        )

    monkeypatch.setattr(
        video_processing_agent,
        "delete_file",
        failing_delete,
    )

    result = (
        video_processing_agent
        .run_video_processing_agent(
            _create_request()
        )
    )

    assert result.status == SUCCESS
    assert result.audio_path == normalized_audio
    assert result.error is None