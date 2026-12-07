import subprocess
from pathlib import Path
from typing import Any

import pytest

from models.video_models import (
    AudioConversionRequest,
    ToolStatus,
)
from tools.video import audio_conversion_tool


def _allow_test_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Allow pytest temporary paths for conversion unit tests.

    Temporary-path security is tested separately in the
    temporary-file-service tests.
    """

    def allow_path(
        path: Path,
    ) -> Path:
        return Path(path).expanduser().resolve(
            strict=False
        )

    monkeypatch.setattr(
        audio_conversion_tool,
        "validate_temporary_path",
        allow_path,
    )


def _create_request(
    *,
    input_file_path: Path,
    output_file_path: Path,
    timeout_seconds: int = 30,
) -> AudioConversionRequest:
    """Create a valid audio-conversion request."""

    return AudioConversionRequest(
        input_file_path=input_file_path,
        output_file_path=output_file_path,
        sample_rate_hz=16000,
        channels=1,
        codec="pcm_s16le",
        timeout_seconds=timeout_seconds,
    )


def test_temporary_path_validation_is_mocked(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Confirm pytest temporary paths are accepted."""

    original_validator = (
        audio_conversion_tool.validate_temporary_path
    )

    _allow_test_paths(monkeypatch)

    patched_validator = (
        audio_conversion_tool.validate_temporary_path
    )

    assert patched_validator is not original_validator

    test_path = tmp_path / "test.wav"

    validated_path = patched_validator(test_path)

    assert validated_path == test_path.resolve(
        strict=False
    )


def test_audio_conversion_succeeds(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Valid FFmpeg conversion should return success."""

    _allow_test_paths(monkeypatch)

    input_file = tmp_path / "source_media.webm"
    output_file = tmp_path / "normalized_audio.wav"

    input_file.write_bytes(
        b"mock media content"
    )

    output_content = b"mock normalized wav content"

    def fake_subprocess_run(
        command: list[str],
        **kwargs: Any,
    ) -> subprocess.CompletedProcess[str]:
        output_file.write_bytes(output_content)

        return subprocess.CompletedProcess(
            args=command,
            returncode=0,
            stdout="",
            stderr="",
        )

    monkeypatch.setattr(
        audio_conversion_tool.subprocess,
        "run",
        fake_subprocess_run,
    )

    result = audio_conversion_tool.convert_audio(
        _create_request(
            input_file_path=input_file,
            output_file_path=output_file,
        )
    )

    assert result.status == ToolStatus.SUCCESS.value
    assert result.audio_file_path == output_file.resolve()
    assert result.file_size_bytes == len(output_content)
    assert result.error is None


def test_ffmpeg_command_uses_required_audio_format(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """FFmpeg must produce mono, 16 kHz, PCM 16-bit WAV."""

    _allow_test_paths(monkeypatch)

    input_file = tmp_path / "source_media.mp4"
    output_file = tmp_path / "normalized_audio.wav"

    input_file.write_bytes(
        b"mock mp4 content"
    )

    captured_command: list[str] = []

    def fake_subprocess_run(
        command: list[str],
        **kwargs: Any,
    ) -> subprocess.CompletedProcess[str]:
        captured_command.extend(command)

        output_file.write_bytes(
            b"mock wav content"
        )

        return subprocess.CompletedProcess(
            args=command,
            returncode=0,
            stdout="",
            stderr="",
        )

    monkeypatch.setattr(
        audio_conversion_tool.subprocess,
        "run",
        fake_subprocess_run,
    )

    result = audio_conversion_tool.convert_audio(
        _create_request(
            input_file_path=input_file,
            output_file_path=output_file,
        )
    )

    assert result.status == ToolStatus.SUCCESS.value

    assert "-map" in captured_command
    assert "0:a:0" in captured_command
    assert "-vn" in captured_command
    assert "-sn" in captured_command
    assert "-dn" in captured_command
    assert "-acodec" in captured_command
    assert "pcm_s16le" in captured_command
    assert "-ar" in captured_command
    assert "16000" in captured_command
    assert "-ac" in captured_command
    assert "1" in captured_command
    assert "-f" in captured_command
    assert "wav" in captured_command
    assert "-nostdin" in captured_command
    assert "-y" in captured_command


def test_subprocess_uses_shell_false(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """FFmpeg must run without a shell."""

    _allow_test_paths(monkeypatch)

    input_file = tmp_path / "source_media.mp4"
    output_file = tmp_path / "normalized_audio.wav"

    input_file.write_bytes(
        b"mock media content"
    )

    captured_arguments: dict[str, Any] = {}

    def fake_subprocess_run(
        command: list[str],
        **kwargs: Any,
    ) -> subprocess.CompletedProcess[str]:
        captured_arguments.update(kwargs)

        output_file.write_bytes(
            b"mock wav content"
        )

        return subprocess.CompletedProcess(
            args=command,
            returncode=0,
            stdout="",
            stderr="",
        )

    monkeypatch.setattr(
        audio_conversion_tool.subprocess,
        "run",
        fake_subprocess_run,
    )

    result = audio_conversion_tool.convert_audio(
        _create_request(
            input_file_path=input_file,
            output_file_path=output_file,
        )
    )

    assert result.status == ToolStatus.SUCCESS.value
    assert captured_arguments["shell"] is False
    assert captured_arguments["check"] is False
    assert captured_arguments["capture_output"] is True
    assert captured_arguments["text"] is True
    assert captured_arguments["timeout"] == 30


def test_missing_input_file_is_retryable(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Missing downloaded media should be retryable."""

    _allow_test_paths(monkeypatch)

    input_file = tmp_path / "missing_source.mp4"
    output_file = tmp_path / "normalized_audio.wav"

    result = audio_conversion_tool.convert_audio(
        _create_request(
            input_file_path=input_file,
            output_file_path=output_file,
        )
    )

    assert (
        result.status
        == ToolStatus.RETRYABLE_FAILURE.value
    )
    assert result.error is not None
    assert (
        result.error.error_code
        == "DOWNLOADED_FILE_MISSING"
    )
    assert result.error.retryable is True


def test_empty_input_file_is_retryable(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """An empty source file should not be sent to FFmpeg."""

    _allow_test_paths(monkeypatch)

    input_file = tmp_path / "source_media.mp4"
    output_file = tmp_path / "normalized_audio.wav"

    input_file.touch()

    result = audio_conversion_tool.convert_audio(
        _create_request(
            input_file_path=input_file,
            output_file_path=output_file,
        )
    )

    assert (
        result.status
        == ToolStatus.RETRYABLE_FAILURE.value
    )
    assert result.error is not None
    assert (
        result.error.error_code
        == "DOWNLOADED_FILE_EMPTY"
    )
    assert result.error.retryable is True


def test_ffmpeg_not_found_is_terminal(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Missing FFmpeg installation should be terminal."""

    _allow_test_paths(monkeypatch)

    input_file = tmp_path / "source_media.mp4"
    output_file = tmp_path / "normalized_audio.wav"

    input_file.write_bytes(
        b"mock media content"
    )

    def fake_subprocess_run(
        command: list[str],
        **kwargs: Any,
    ) -> subprocess.CompletedProcess:
        raise FileNotFoundError(
            "ffmpeg executable was not found"
        )

    monkeypatch.setattr(
        audio_conversion_tool.subprocess,
        "run",
        fake_subprocess_run,
    )

    result = audio_conversion_tool.convert_audio(
        _create_request(
            input_file_path=input_file,
            output_file_path=output_file,
        )
    )

    assert (
        result.status
        == ToolStatus.TERMINAL_FAILURE.value
    )
    assert result.error is not None
    assert (
        result.error.error_code
        == "FFMPEG_NOT_FOUND"
    )
    assert result.error.retryable is False

def test_conversion_timeout_is_retryable(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """An FFmpeg timeout should permit a conversion retry."""

    _allow_test_paths(monkeypatch)

    input_file = tmp_path / "source_media.mp4"
    output_file = tmp_path / "normalized_audio.wav"

    input_file.write_bytes(
        b"mock media content"
    )
    output_file.write_bytes(
        b"partial wav content"
    )

    def fake_subprocess_run(
        command: list[str],
        **kwargs: Any,
    ) -> subprocess.CompletedProcess:
        raise subprocess.TimeoutExpired(
            cmd=command,
            timeout=30,
        )

    monkeypatch.setattr(
        audio_conversion_tool.subprocess,
        "run",
        fake_subprocess_run,
    )

    result = audio_conversion_tool.convert_audio(
        _create_request(
            input_file_path=input_file,
            output_file_path=output_file,
        )
    )

    assert (
        result.status
        == ToolStatus.RETRYABLE_FAILURE.value
    )
    assert result.error is not None
    assert (
        result.error.error_code
        == "CONVERSION_TIMEOUT"
    )
    assert result.error.retryable is True
    assert output_file.exists() is False


def test_media_without_audio_stream_is_terminal(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """FFmpeg no-audio-stream errors should be terminal."""

    _allow_test_paths(monkeypatch)

    input_file = tmp_path / "source_media.mp4"
    output_file = tmp_path / "normalized_audio.wav"

    input_file.write_bytes(
        b"mock video-only content"
    )

    def fake_subprocess_run(
        command: list[str],
        **kwargs: Any,
    ) -> subprocess.CompletedProcess:
        return subprocess.CompletedProcess(
            args=command,
            returncode=1,
            stdout="",
            stderr=(
                "Stream map '0:a:0' matches no streams."
            ),
        )

    monkeypatch.setattr(
        audio_conversion_tool.subprocess,
        "run",
        fake_subprocess_run,
    )

    result = audio_conversion_tool.convert_audio(
        _create_request(
            input_file_path=input_file,
            output_file_path=output_file,
        )
    )

    assert (
        result.status
        == ToolStatus.TERMINAL_FAILURE.value
    )
    assert result.error is not None
    assert result.error.error_code == "NO_AUDIO_STREAM"
    assert result.error.retryable is False


@pytest.mark.parametrize(
    "ffmpeg_error",
    [
        "Invalid data found when processing input",
        "moov atom not found",
        "Could not find codec parameters",
        "Error opening input file",
    ],
)
def test_corrupted_input_media_is_terminal(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    ffmpeg_error: str,
) -> None:
    """Corrupted or unreadable source media should fail."""

    _allow_test_paths(monkeypatch)

    input_file = tmp_path / "source_media.mp4"
    output_file = tmp_path / "normalized_audio.wav"

    input_file.write_bytes(
        b"corrupted media content"
    )

    def fake_subprocess_run(
        command: list[str],
        **kwargs: Any,
    ) -> subprocess.CompletedProcess:
        return subprocess.CompletedProcess(
            args=command,
            returncode=1,
            stdout="",
            stderr=ffmpeg_error,
        )

    monkeypatch.setattr(
        audio_conversion_tool.subprocess,
        "run",
        fake_subprocess_run,
    )

    result = audio_conversion_tool.convert_audio(
        _create_request(
            input_file_path=input_file,
            output_file_path=output_file,
        )
    )

    assert (
        result.status
        == ToolStatus.TERMINAL_FAILURE.value
    )
    assert result.error is not None
    assert (
        result.error.error_code
        == "CORRUPTED_AUDIO_OUTPUT"
    )
    assert result.error.retryable is False


def test_general_ffmpeg_failure_is_terminal(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """An unrecognized FFmpeg failure should be terminal."""

    _allow_test_paths(monkeypatch)

    input_file = tmp_path / "source_media.webm"
    output_file = tmp_path / "normalized_audio.wav"

    input_file.write_bytes(
        b"mock media content"
    )

    def fake_subprocess_run(
        command: list[str],
        **kwargs: Any,
    ) -> subprocess.CompletedProcess:
        return subprocess.CompletedProcess(
            args=command,
            returncode=1,
            stdout="",
            stderr="Unknown FFmpeg processing failure",
        )

    monkeypatch.setattr(
        audio_conversion_tool.subprocess,
        "run",
        fake_subprocess_run,
    )

    result = audio_conversion_tool.convert_audio(
        _create_request(
            input_file_path=input_file,
            output_file_path=output_file,
        )
    )

    assert (
        result.status
        == ToolStatus.TERMINAL_FAILURE.value
    )
    assert result.error is not None
    assert (
        result.error.error_code
        == "CONVERSION_FAILED"
    )
    assert result.error.retryable is False


def test_success_without_output_file_is_retryable(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """FFmpeg returning zero without output should fail."""

    _allow_test_paths(monkeypatch)

    input_file = tmp_path / "source_media.webm"
    output_file = tmp_path / "normalized_audio.wav"

    input_file.write_bytes(
        b"mock media content"
    )

    def fake_subprocess_run(
        command: list[str],
        **kwargs: Any,
    ) -> subprocess.CompletedProcess:
        return subprocess.CompletedProcess(
            args=command,
            returncode=0,
            stdout="",
            stderr="",
        )

    monkeypatch.setattr(
        audio_conversion_tool.subprocess,
        "run",
        fake_subprocess_run,
    )

    result = audio_conversion_tool.convert_audio(
        _create_request(
            input_file_path=input_file,
            output_file_path=output_file,
        )
    )

    assert (
        result.status
        == ToolStatus.RETRYABLE_FAILURE.value
    )
    assert result.error is not None
    assert (
        result.error.error_code
        == "CORRUPTED_AUDIO_OUTPUT"
    )
    assert result.error.retryable is True


def test_empty_output_file_is_retryable_and_removed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """An empty WAV output should be removed and retried."""

    _allow_test_paths(monkeypatch)

    input_file = tmp_path / "source_media.webm"
    output_file = tmp_path / "normalized_audio.wav"

    input_file.write_bytes(
        b"mock media content"
    )

    def fake_subprocess_run(
        command: list[str],
        **kwargs: Any,
    ) -> subprocess.CompletedProcess:
        output_file.touch()

        return subprocess.CompletedProcess(
            args=command,
            returncode=0,
            stdout="",
            stderr="",
        )

    monkeypatch.setattr(
        audio_conversion_tool.subprocess,
        "run",
        fake_subprocess_run,
    )

    result = audio_conversion_tool.convert_audio(
        _create_request(
            input_file_path=input_file,
            output_file_path=output_file,
        )
    )

    assert (
        result.status
        == ToolStatus.RETRYABLE_FAILURE.value
    )
    assert result.error is not None
    assert (
        result.error.error_code
        == "CORRUPTED_AUDIO_OUTPUT"
    )
    assert result.error.retryable is True
    assert output_file.exists() is False


def test_existing_output_is_replaced(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """An output left by an earlier attempt should be replaced."""

    _allow_test_paths(monkeypatch)

    input_file = tmp_path / "source_media.mp4"
    output_file = tmp_path / "normalized_audio.wav"

    input_file.write_bytes(
        b"mock media content"
    )
    output_file.write_bytes(
        b"old incomplete output"
    )

    new_content = b"new normalized wav content"

    def fake_subprocess_run(
        command: list[str],
        **kwargs: Any,
    ) -> subprocess.CompletedProcess:
        assert output_file.exists() is False

        output_file.write_bytes(new_content)

        return subprocess.CompletedProcess(
            args=command,
            returncode=0,
            stdout="",
            stderr="",
        )

    monkeypatch.setattr(
        audio_conversion_tool.subprocess,
        "run",
        fake_subprocess_run,
    )

    result = audio_conversion_tool.convert_audio(
        _create_request(
            input_file_path=input_file,
            output_file_path=output_file,
        )
    )

    assert result.status == ToolStatus.SUCCESS.value
    assert output_file.read_bytes() == new_content
    assert result.file_size_bytes == len(new_content)