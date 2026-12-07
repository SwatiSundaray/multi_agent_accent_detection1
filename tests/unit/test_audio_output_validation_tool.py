import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from models.video_models import (
    AudioValidationRequest,
    ToolStatus,
)
from services import temporary_file_service
from tools.video import audio_output_validation_tool


def _configure_test_storage(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Use pytest's temporary directory as the allowed root."""

    fake_settings = SimpleNamespace(
        temporary_storage_root=tmp_path,
        ffprobe_executable="ffprobe",
    )

    monkeypatch.setattr(
        temporary_file_service,
        "get_settings",
        lambda: fake_settings,
    )

    monkeypatch.setattr(
        audio_output_validation_tool,
        "get_settings",
        lambda: fake_settings,
    )


def _create_request(
    *,
    audio_file_path: Path,
    timeout_seconds: int = 30,
) -> AudioValidationRequest:
    """Create a valid audio-validation request."""

    return AudioValidationRequest(
        audio_file_path=audio_file_path,
        expected_codec="pcm_s16le",
        expected_sample_rate_hz=16000,
        expected_channels=1,
        minimum_duration_seconds=10,
        maximum_duration_seconds=900,
        timeout_seconds=timeout_seconds,
    )


def _valid_probe_output(
    *,
    codec: str = "pcm_s16le",
    sample_rate: str = "16000",
    channels: int = 1,
    duration: str = "120.50",
    size: str = "4096",
) -> dict[str, Any]:
    """Return valid mocked ffprobe JSON output."""

    return {
        "streams": [
            {
                "index": 0,
                "codec_name": codec,
                "codec_type": "audio",
                "sample_rate": sample_rate,
                "channels": channels,
            }
        ],
        "format": {
            "duration": duration,
            "size": size,
        },
    }


def _mock_successful_probe(
    monkeypatch: pytest.MonkeyPatch,
    probe_output: dict[str, Any],
) -> None:
    """Mock a successful ffprobe subprocess execution."""

    def fake_subprocess_run(
        command: list[str],
        **kwargs: Any,
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            args=command,
            returncode=0,
            stdout=json.dumps(probe_output),
            stderr="",
        )

    monkeypatch.setattr(
        audio_output_validation_tool.subprocess,
        "run",
        fake_subprocess_run,
    )


def test_valid_audio_output_succeeds(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Valid mono, 16 kHz, PCM WAV should succeed."""

    _configure_test_storage(
        monkeypatch,
        tmp_path,
    )

    audio_file = tmp_path / "normalized_audio.wav"
    audio_file.write_bytes(b"mock wav content")

    _mock_successful_probe(
        monkeypatch,
        _valid_probe_output(
            size=str(audio_file.stat().st_size),
        ),
    )

    result = (
        audio_output_validation_tool
        .validate_audio_output(
            _create_request(
                audio_file_path=audio_file,
            )
        )
    )

    assert result.status == ToolStatus.SUCCESS.value
    assert result.audio_file_path == audio_file.resolve()
    assert result.codec == "pcm_s16le"
    assert result.sample_rate_hz == 16000
    assert result.channels == 1
    assert result.duration_seconds == 120.5
    assert result.audio_stream_count == 1
    assert result.error is None


def test_ffprobe_command_is_correct(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The tool should request JSON audio metadata."""

    _configure_test_storage(
        monkeypatch,
        tmp_path,
    )

    audio_file = tmp_path / "normalized_audio.wav"
    audio_file.write_bytes(b"mock wav content")

    captured_command: list[str] = []
    captured_arguments: dict[str, Any] = {}

    def fake_subprocess_run(
        command: list[str],
        **kwargs: Any,
    ) -> subprocess.CompletedProcess[str]:
        captured_command.extend(command)
        captured_arguments.update(kwargs)

        return subprocess.CompletedProcess(
            args=command,
            returncode=0,
            stdout=json.dumps(
                _valid_probe_output()
            ),
            stderr="",
        )

    monkeypatch.setattr(
        audio_output_validation_tool.subprocess,
        "run",
        fake_subprocess_run,
    )

    result = (
        audio_output_validation_tool
        .validate_audio_output(
            _create_request(
                audio_file_path=audio_file,
            )
        )
    )

    assert result.status == ToolStatus.SUCCESS.value

    assert captured_command[0] == "ffprobe"
    assert "-select_streams" in captured_command
    assert "a" in captured_command
    assert "-show_entries" in captured_command
    assert "-of" in captured_command
    assert "json" in captured_command
    assert str(audio_file.resolve()) in captured_command

    assert captured_arguments["shell"] is False
    assert captured_arguments["check"] is False
    assert captured_arguments["capture_output"] is True
    assert captured_arguments["text"] is True
    assert captured_arguments["timeout"] == 30


def test_missing_audio_file_is_retryable(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A missing converted file should be retryable."""

    _configure_test_storage(
        monkeypatch,
        tmp_path,
    )

    audio_file = tmp_path / "missing_audio.wav"

    result = (
        audio_output_validation_tool
        .validate_audio_output(
            _create_request(
                audio_file_path=audio_file,
            )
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


def test_empty_audio_file_is_retryable(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """An empty converted file should be retryable."""

    _configure_test_storage(
        monkeypatch,
        tmp_path,
    )

    audio_file = tmp_path / "normalized_audio.wav"
    audio_file.touch()

    result = (
        audio_output_validation_tool
        .validate_audio_output(
            _create_request(
                audio_file_path=audio_file,
            )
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


def test_ffprobe_not_found_is_terminal(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Missing ffprobe installation should be terminal."""

    _configure_test_storage(
        monkeypatch,
        tmp_path,
    )

    audio_file = tmp_path / "normalized_audio.wav"
    audio_file.write_bytes(b"mock wav content")

    def fake_subprocess_run(
        command: list[str],
        **kwargs: Any,
    ) -> subprocess.CompletedProcess[str]:
        raise FileNotFoundError(
            "ffprobe executable was not found"
        )

    monkeypatch.setattr(
        audio_output_validation_tool.subprocess,
        "run",
        fake_subprocess_run,
    )

    result = (
        audio_output_validation_tool
        .validate_audio_output(
            _create_request(
                audio_file_path=audio_file,
            )
        )
    )

    assert (
        result.status
        == ToolStatus.TERMINAL_FAILURE.value
    )
    assert result.error is not None
    assert result.error.error_code == "FFPROBE_NOT_FOUND"
    assert result.error.retryable is False


def test_ffprobe_timeout_is_retryable(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """An ffprobe timeout should allow a retry."""

    _configure_test_storage(
        monkeypatch,
        tmp_path,
    )

    audio_file = tmp_path / "normalized_audio.wav"
    audio_file.write_bytes(b"mock wav content")
    def fake_subprocess_run(
        command: list[str],
        **kwargs: Any,
    ) -> subprocess.CompletedProcess:
        raise subprocess.TimeoutExpired(
            cmd=command,
            timeout=30,
        )

    monkeypatch.setattr(
        audio_output_validation_tool.subprocess,
        "run",
        fake_subprocess_run,
    )

    result = (
        audio_output_validation_tool
        .validate_audio_output(
            _create_request(
                audio_file_path=audio_file,
            )
        )
    )

    assert (
        result.status
        == ToolStatus.RETRYABLE_FAILURE.value
    )
    assert result.error is not None
    assert (
        result.error.error_code
        == "AUDIO_VALIDATION_FAILED"
    )
    assert result.error.retryable is True


def test_ffprobe_nonzero_return_is_retryable(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Unreadable audio should return a controlled failure."""

    _configure_test_storage(
        monkeypatch,
        tmp_path,
    )

    audio_file = tmp_path / "normalized_audio.wav"
    audio_file.write_bytes(b"corrupted wav content")

    def fake_subprocess_run(
        command: list[str],
        **kwargs: Any,
    ) -> subprocess.CompletedProcess:
        return subprocess.CompletedProcess(
            args=command,
            returncode=1,
            stdout="",
            stderr="Invalid data found when processing input",
        )

    monkeypatch.setattr(
        audio_output_validation_tool.subprocess,
        "run",
        fake_subprocess_run,
    )

    result = (
        audio_output_validation_tool
        .validate_audio_output(
            _create_request(
                audio_file_path=audio_file,
            )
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


def test_invalid_ffprobe_json_is_retryable(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Invalid ffprobe JSON should produce retryable failure."""

    _configure_test_storage(
        monkeypatch,
        tmp_path,
    )

    audio_file = tmp_path / "normalized_audio.wav"
    audio_file.write_bytes(b"mock wav content")

    def fake_subprocess_run(
        command: list[str],
        **kwargs: Any,
    ) -> subprocess.CompletedProcess:
        return subprocess.CompletedProcess(
            args=command,
            returncode=0,
            stdout="{invalid JSON",
            stderr="",
        )

    monkeypatch.setattr(
        audio_output_validation_tool.subprocess,
        "run",
        fake_subprocess_run,
    )

    result = (
        audio_output_validation_tool
        .validate_audio_output(
            _create_request(
                audio_file_path=audio_file,
            )
        )
    )

    assert (
        result.status
        == ToolStatus.RETRYABLE_FAILURE.value
    )
    assert result.error is not None
    assert (
        result.error.error_code
        == "AUDIO_VALIDATION_FAILED"
    )


def test_no_audio_stream_is_retryable(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Output without an audio stream should fail validation."""

    _configure_test_storage(
        monkeypatch,
        tmp_path,
    )

    audio_file = tmp_path / "normalized_audio.wav"
    audio_file.write_bytes(b"mock content")

    probe_output = {
        "streams": [],
        "format": {
            "duration": "120.0",
            "size": "4096",
        },
    }

    _mock_successful_probe(
        monkeypatch,
        probe_output,
    )

    result = (
        audio_output_validation_tool
        .validate_audio_output(
            _create_request(
                audio_file_path=audio_file,
            )
        )
    )

    assert (
        result.status
        == ToolStatus.RETRYABLE_FAILURE.value
    )
    assert result.error is not None
    assert (
        result.error.error_code
        == "AUDIO_VALIDATION_FAILED"
    )


def test_multiple_audio_streams_are_rejected(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Normalized output must contain exactly one stream."""

    _configure_test_storage(
        monkeypatch,
        tmp_path,
    )

    audio_file = tmp_path / "normalized_audio.wav"
    audio_file.write_bytes(b"mock content")

    probe_output = _valid_probe_output()
    probe_output["streams"].append(
        {
            "index": 1,
            "codec_name": "pcm_s16le",
            "codec_type": "audio",
            "sample_rate": "16000",
            "channels": 1,
        }
    )

    _mock_successful_probe(
        monkeypatch,
        probe_output,
    )

    result = (
        audio_output_validation_tool
        .validate_audio_output(
            _create_request(
                audio_file_path=audio_file,
            )
        )
    )

    assert (
        result.status
        == ToolStatus.RETRYABLE_FAILURE.value
    )
    assert result.error is not None
    assert (
        result.error.error_code
        == "AUDIO_VALIDATION_FAILED"
    )


def test_invalid_codec_is_retryable(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Unexpected codec should cause reconversion."""

    _configure_test_storage(
        monkeypatch,
        tmp_path,
    )

    audio_file = tmp_path / "normalized_audio.wav"
    audio_file.write_bytes(b"mock wav content")

    _mock_successful_probe(
        monkeypatch,
        _valid_probe_output(
            codec="aac",
        ),
    )

    result = (
        audio_output_validation_tool
        .validate_audio_output(
            _create_request(
                audio_file_path=audio_file,
            )
        )
    )

    assert (
        result.status
        == ToolStatus.RETRYABLE_FAILURE.value
    )
    assert result.error is not None
    assert (
        result.error.error_code
        == "INVALID_AUDIO_CODEC"
    )


def test_invalid_sample_rate_is_retryable(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Unexpected sample rate should cause reconversion."""

    _configure_test_storage(
        monkeypatch,
        tmp_path,
    )

    audio_file = tmp_path / "normalized_audio.wav"
    audio_file.write_bytes(b"mock wav content")

    _mock_successful_probe(
        monkeypatch,
        _valid_probe_output(
            sample_rate="44100",
        ),
    )

    result = (
        audio_output_validation_tool
        .validate_audio_output(
            _create_request(
                audio_file_path=audio_file,
            )
        )
    )

    assert (
        result.status
        == ToolStatus.RETRYABLE_FAILURE.value
    )
    assert result.error is not None
    assert (
        result.error.error_code
        == "INVALID_SAMPLE_RATE"
    )


def test_invalid_channel_count_is_retryable(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Stereo output should cause reconversion."""

    _configure_test_storage(
        monkeypatch,
        tmp_path,
    )

    audio_file = tmp_path / "normalized_audio.wav"
    audio_file.write_bytes(b"mock wav content")

    _mock_successful_probe(
        monkeypatch,
        _valid_probe_output(
            channels=2,
        ),
    )

    result = (
        audio_output_validation_tool
        .validate_audio_output(
            _create_request(
                audio_file_path=audio_file,
            )
        )
    )

    assert (
        result.status
        == ToolStatus.RETRYABLE_FAILURE.value
    )
    assert result.error is not None
    assert (
        result.error.error_code
        == "INVALID_CHANNEL_COUNT"
    )


@pytest.mark.parametrize(
    ("duration", "expected_message"),
    [
        ("5.0", "too short"),
        ("1000.0", "exceeds"),
    ],
)
def test_invalid_audio_duration_is_terminal(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    duration: str,
    expected_message: str,
) -> None:
    """Audio outside configured duration limits should fail."""

    _configure_test_storage(
        monkeypatch,
        tmp_path,
    )

    audio_file = tmp_path / "normalized_audio.wav"
    audio_file.write_bytes(b"mock wav content")

    _mock_successful_probe(
        monkeypatch,
        _valid_probe_output(
            duration=duration,
        ),
    )

    result = (
        audio_output_validation_tool
        .validate_audio_output(
            _create_request(
                audio_file_path=audio_file,
            )
        )
    )

    assert (
        result.status
        == ToolStatus.TERMINAL_FAILURE.value
    )
    assert result.error is not None
    assert (
        result.error.error_code
        == "INVALID_AUDIO_DURATION"
    )
    assert result.error.retryable is False
    assert expected_message in (
        result.error.user_message.lower()
        or result.error.message.lower()
    )


@pytest.mark.parametrize(
    "invalid_value",
    [
        "unknown",
        "NaN",
        "Infinity",
        "-1",
        "0",
    ],
)
def test_invalid_duration_metadata_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    invalid_value: str,
) -> None:
    """Invalid ffprobe duration values should be rejected."""

    _configure_test_storage(
        monkeypatch,
        tmp_path,
    )

    audio_file = tmp_path / "normalized_audio.wav"
    audio_file.write_bytes(b"mock wav content")

    _mock_successful_probe(
        monkeypatch,
        _valid_probe_output(
            duration=invalid_value,
        ),
    )

    result = (
        audio_output_validation_tool
        .validate_audio_output(
            _create_request(
                audio_file_path=audio_file,
            )
        )
    )

    assert (
        result.status
        == ToolStatus.RETRYABLE_FAILURE.value
    )
    assert result.error is not None
    assert (
        result.error.error_code
        == "AUDIO_VALIDATION_FAILED"
    )