import json
import logging
import subprocess
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from config.settings import get_settings
from models.error_models import (
    VideoProcessingErrorCode,
    create_video_processing_error,
)
from models.video_models import (
    AudioValidationRequest,
    AudioValidationResult,
    ToolStatus,
)
from services.temporary_file_service import (
    validate_temporary_path,
)


logger = logging.getLogger(__name__)


COMPONENT_NAME = "audio_output_validation_tool"


def _failure_result(
    *,
    error_code: VideoProcessingErrorCode,
    message: str,
    user_message: str,
    retryable: bool = False,
    details: dict[str, Any] | None = None,
) -> AudioValidationResult:
    """Create a consistent audio-validation failure result."""

    status = (
        ToolStatus.RETRYABLE_FAILURE
        if retryable
        else ToolStatus.TERMINAL_FAILURE
    )

    error = create_video_processing_error(
        component=COMPONENT_NAME,
        error_code=error_code,
        message=message,
        user_message=user_message,
        retryable=retryable,
        details=details,
    )

    return AudioValidationResult(
        status=status,
        error=error,
    )


def _validate_audio_file(
    audio_file_path: Path,
) -> AudioValidationResult | None:
    """Validate the audio file before running ffprobe."""

    if not audio_file_path.exists():
        return _failure_result(
            error_code=(
                VideoProcessingErrorCode
                .CORRUPTED_AUDIO_OUTPUT
            ),
            message=(
                "The converted audio file does not exist."
            ),
            user_message=(
                "The converted audio file could not be found."
            ),
            retryable=True,
        )

    if not audio_file_path.is_file():
        return _failure_result(
            error_code=(
                VideoProcessingErrorCode
                .CORRUPTED_AUDIO_OUTPUT
            ),
            message=(
                "The converted audio path is not a file."
            ),
            user_message=(
                "The converted audio output is invalid."
            ),
            retryable=False,
        )

    try:
        file_size_bytes = (
            audio_file_path.stat().st_size
        )

    except OSError as exc:
        return _failure_result(
            error_code=(
                VideoProcessingErrorCode
                .AUDIO_VALIDATION_FAILED
            ),
            message=(
                "The converted audio file could not be "
                f"inspected: {exc}"
            ),
            user_message=(
                "The converted audio could not be validated."
            ),
            retryable=True,
        )

    if file_size_bytes <= 0:
        return _failure_result(
            error_code=(
                VideoProcessingErrorCode
                .CORRUPTED_AUDIO_OUTPUT
            ),
            message=(
                "The converted audio file is empty."
            ),
            user_message=(
                "The converted audio file contains no data."
            ),
            retryable=True,
        )

    return None


def _build_ffprobe_command(
    *,
    ffprobe_executable: str,
    audio_file_path: Path,
) -> list[str]:
    """Build the controlled ffprobe command."""

    return [
        ffprobe_executable,
        "-v",
        "error",
        "-select_streams",
        "a",
        "-show_entries",
        (
            "stream=index,codec_name,"
            "sample_rate,channels,codec_type:"
            "format=duration,size"
        ),
        "-of",
        "json",
        str(audio_file_path),
    ]


def _sanitize_probe_error(
    stderr: str,
    maximum_length: int = 1000,
) -> str:
    """Limit ffprobe output stored in an error."""

    normalized_error = stderr.strip()

    if not normalized_error:
        return "ffprobe returned no error details."

    if len(normalized_error) > maximum_length:
        return (
            normalized_error[:maximum_length]
            + "... [truncated]"
        )

    return normalized_error


def _parse_positive_integer(
    value: Any,
    field_name: str,
) -> int:
    """Parse a positive integer from ffprobe output."""

    try:
        parsed_value = int(value)

    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"ffprobe returned an invalid {field_name}: "
            f"{value!r}."
        ) from exc

    if parsed_value <= 0:
        raise ValueError(
            f"ffprobe returned a non-positive "
            f"{field_name}: {parsed_value}."
        )

    return parsed_value


def _parse_positive_float(
    value: Any,
    field_name: str,
) -> float:
    """Parse a finite positive float from ffprobe output."""

    try:
        parsed_value = float(value)

    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"ffprobe returned an invalid {field_name}: "
            f"{value!r}."
        ) from exc

    if (
        parsed_value <= 0
        or parsed_value != parsed_value
        or parsed_value in {
            float("inf"),
            float("-inf"),
        }
    ):
        raise ValueError(
            f"ffprobe returned an invalid "
            f"{field_name}: {parsed_value}."
        )

    return parsed_value


def _extract_probe_data(
    probe_output: dict[str, Any],
    actual_file_size_bytes: int,
) -> tuple[str, int, int, float, int, int]:
    """
    Extract normalized audio metadata from ffprobe output.

    Returns:
        codec,
        sample rate,
        channels,
        duration,
        file size,
        audio stream count.
    """

    streams = probe_output.get("streams")

    if not isinstance(streams, list):
        raise ValueError(
            "ffprobe output does not contain a streams list."
        )

    audio_streams = [
        stream
        for stream in streams
        if (
            isinstance(stream, dict)
            and stream.get("codec_type") == "audio"
        )
    ]

    audio_stream_count = len(audio_streams)

    if audio_stream_count == 0:
        raise ValueError(
            "The converted file contains no audio stream."
        )

    if audio_stream_count != 1:
        raise ValueError(
            "The converted file must contain exactly one "
            f"audio stream; found {audio_stream_count}."
        )

    audio_stream = audio_streams[0]

    codec = str(
        audio_stream.get("codec_name") or ""
    ).strip().lower()

    if not codec:
        raise ValueError(
            "ffprobe did not return the audio codec."
        )

    sample_rate_hz = _parse_positive_integer(
        audio_stream.get("sample_rate"),
        "sample rate",
    )

    channels = _parse_positive_integer(
        audio_stream.get("channels"),
        "channel count",
    )

    format_information = probe_output.get("format")

    if not isinstance(format_information, dict):
        raise ValueError(
            "ffprobe output does not contain format metadata."
        )

    duration_seconds = _parse_positive_float(
        format_information.get("duration"),
        "duration",
    )

    reported_size = format_information.get("size")

    if reported_size is None:
        file_size_bytes = actual_file_size_bytes
    else:
        file_size_bytes = _parse_positive_integer(
            reported_size,
            "file size",
        )

    return (
        codec,
        sample_rate_hz,
        channels,
        duration_seconds,
        file_size_bytes,
        audio_stream_count,
    )


def validate_audio_output(
    request: AudioValidationRequest,
) -> AudioValidationResult:
    """
    Validate normalized audio using ffprobe.

    The output must contain:
    - one audio stream
    - PCM signed 16-bit little-endian audio
    - 16 kHz sample rate
    - one channel
    - duration within the configured range
    """

    logger.info(
        "Audio Output Validation Tool started"
    )

    try:
        validated_request = (
            AudioValidationRequest.model_validate(
                request
            )
        )

    except ValidationError as exc:
        return _failure_result(
            error_code=(
                VideoProcessingErrorCode.INVALID_REQUEST
            ),
            message=(
                "The audio-validation request failed "
                f"Pydantic validation: {exc}"
            ),
            user_message=(
                "The audio-validation request is invalid."
            ),
            retryable=False,
        )

    settings = get_settings()

    try:
        audio_file_path = validate_temporary_path(
            validated_request.audio_file_path
        )

    except Exception as exc:
        return _failure_result(
            error_code=(
                VideoProcessingErrorCode
                .INVALID_TEMPORARY_PATH
            ),
            message=(
                "The audio-validation path failed temporary "
                f"storage validation: {exc}"
            ),
            user_message=(
                "The converted audio file path is invalid."
            ),
            retryable=False,
        )

    file_validation_failure = _validate_audio_file(
        audio_file_path
    )

    if file_validation_failure is not None:
        return file_validation_failure

    try:
        actual_file_size_bytes = (
            audio_file_path.stat().st_size
        )

    except OSError as exc:
        return _failure_result(
            error_code=(
                VideoProcessingErrorCode
                .AUDIO_VALIDATION_FAILED
            ),
            message=(
                "The audio file size could not be read: "
                f"{exc}"
            ),
            user_message=(
                "The converted audio could not be validated."
            ),
            retryable=True,
        )

    command = _build_ffprobe_command(
        ffprobe_executable=(
            settings.ffprobe_executable
        ),
        audio_file_path=audio_file_path,
    )

    try:
        completed_process = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=validated_request.timeout_seconds,
            check=False,
            shell=False,
        )

    except FileNotFoundError as exc:
        return _failure_result(
            error_code=(
                VideoProcessingErrorCode.FFPROBE_NOT_FOUND
            ),
            message=(
                "The ffprobe executable could not be "
                f"found: {exc}"
            ),
            user_message=(
                "ffprobe is not installed or is not "
                "available in the system PATH."
            ),
            retryable=False,
        )

    except subprocess.TimeoutExpired as exc:
        return _failure_result(
            error_code=(
                VideoProcessingErrorCode
                .AUDIO_VALIDATION_FAILED
            ),
            message=(
                "ffprobe exceeded the configured "
                f"{validated_request.timeout_seconds}-second "
                f"timeout: {exc}"
            ),
            user_message=(
                "Audio validation timed out. "
                "The operation can be retried."
            ),
            retryable=True,
            details={
                "timeout_seconds": (
                    validated_request.timeout_seconds
                ),
            },
        )

    except OSError as exc:
        return _failure_result(
            error_code=(
                VideoProcessingErrorCode
                .AUDIO_VALIDATION_FAILED
            ),
            message=(
                "ffprobe could not be started: "
                f"{exc}"
            ),
            user_message=(
                "Audio validation could not be started."
            ),
            retryable=False,
        )

    except Exception as exc:
        logger.exception(
            "Unexpected audio-validation failure"
        )

        return _failure_result(
            error_code=(
                VideoProcessingErrorCode
                .AUDIO_VALIDATION_FAILED
            ),
            message=(
                "Unexpected audio-validation failure: "
                f"{exc}"
            ),
            user_message=(
                "The converted audio could not be validated."
            ),
            retryable=False,
        )

    if completed_process.returncode != 0:
        probe_error = _sanitize_probe_error(
            completed_process.stderr
        )

        return _failure_result(
            error_code=(
                VideoProcessingErrorCode
                .CORRUPTED_AUDIO_OUTPUT
            ),
            message=(
                "ffprobe could not read the converted audio: "
                f"{probe_error}"
            ),
            user_message=(
                "The converted audio file is corrupted or "
                "unreadable."
            ),
            retryable=True,
            details={
                "return_code": (
                    completed_process.returncode
                ),
            },
        )

    try:
        probe_output = json.loads(
            completed_process.stdout
        )

    except json.JSONDecodeError as exc:
        return _failure_result(
            error_code=(
                VideoProcessingErrorCode
                .AUDIO_VALIDATION_FAILED
            ),
            message=(
                "ffprobe returned invalid JSON output: "
                f"{exc}"
            ),
            user_message=(
                "The converted audio metadata could not "
                "be read."
            ),
            retryable=True,
        )

    if not isinstance(probe_output, dict):
        return _failure_result(
            error_code=(
                VideoProcessingErrorCode
                .AUDIO_VALIDATION_FAILED
            ),
            message=(
                "ffprobe returned an unexpected output "
                f"type: {type(probe_output).__name__}."
            ),
            user_message=(
                "The converted audio metadata is invalid."
            ),
            retryable=True,
        )

    try:
        (
            codec,
            sample_rate_hz,
            channels,
            duration_seconds,
            file_size_bytes,
            audio_stream_count,
        ) = _extract_probe_data(
            probe_output=probe_output,
            actual_file_size_bytes=(
                actual_file_size_bytes
            ),
        )

    except ValueError as exc:
        return _failure_result(
            error_code=(
                VideoProcessingErrorCode
                .AUDIO_VALIDATION_FAILED
            ),
            message=str(exc),
            user_message=(
                "The converted audio does not contain "
                "valid technical metadata."
            ),
            retryable=True,
        )

    if codec != validated_request.expected_codec:
        return _failure_result(
            error_code=(
                VideoProcessingErrorCode.INVALID_AUDIO_CODEC
            ),
            message=(
                f"Expected codec "
                f"'{validated_request.expected_codec}', "
                f"but ffprobe reported '{codec}'."
            ),
            user_message=(
                "The converted audio uses an unexpected codec."
            ),
            retryable=True,
            details={
                "expected_codec": (
                    validated_request.expected_codec
                ),
                "actual_codec": codec,
            },
        )

    if (
        sample_rate_hz
        != validated_request.expected_sample_rate_hz
    ):
        return _failure_result(
            error_code=(
                VideoProcessingErrorCode.INVALID_SAMPLE_RATE
            ),
            message=(
                "Expected sample rate "
                f"{validated_request.expected_sample_rate_hz} "
                f"Hz, but ffprobe reported "
                f"{sample_rate_hz} Hz."
            ),
            user_message=(
                "The converted audio uses an unexpected "
                "sample rate."
            ),
            retryable=True,
            details={
                "expected_sample_rate_hz": (
                    validated_request
                    .expected_sample_rate_hz
                ),
                "actual_sample_rate_hz": (
                    sample_rate_hz
                ),
            },
        )

    if (
        channels
        != validated_request.expected_channels
    ):
        return _failure_result(
            error_code=(
                VideoProcessingErrorCode
                .INVALID_CHANNEL_COUNT
            ),
            message=(
                f"Expected "
                f"{validated_request.expected_channels} "
                f"audio channel, but ffprobe reported "
                f"{channels}."
            ),
            user_message=(
                "The converted audio uses an unexpected "
                "channel configuration."
            ),
            retryable=True,
            details={
                "expected_channels": (
                    validated_request.expected_channels
                ),
                "actual_channels": channels,
            },
        )

    if (
        duration_seconds
        < validated_request.minimum_duration_seconds
    ):
        return _failure_result(
            error_code=(
                VideoProcessingErrorCode
                .INVALID_AUDIO_DURATION
            ),
            message=(
                f"Audio duration {duration_seconds:.2f} "
                "seconds is below the minimum of "
                f"{validated_request.minimum_duration_seconds} "
                "seconds."
            ),
            user_message=(
                "The converted audio is too short for "
                "accent analysis."
            ),
            retryable=False,
            details={
                "duration_seconds": duration_seconds,
                "minimum_duration_seconds": (
                    validated_request
                    .minimum_duration_seconds
                ),
            },
        )

    if (
        duration_seconds
        > validated_request.maximum_duration_seconds
    ):
        return _failure_result(
            error_code=(
                VideoProcessingErrorCode
                .INVALID_AUDIO_DURATION
            ),
            message=(
                f"Audio duration {duration_seconds:.2f} "
                "seconds exceeds the maximum of "
                f"{validated_request.maximum_duration_seconds} "
                "seconds."
            ),
            user_message=(
                "The converted audio exceeds the maximum "
                "supported duration."
            ),
            retryable=False,
            details={
                "duration_seconds": duration_seconds,
                "maximum_duration_seconds": (
                    validated_request
                    .maximum_duration_seconds
                ),
            },
        )

    logger.info(
        "Audio output validation completed: "
        "codec=%s, sample_rate=%s, channels=%s, "
        "duration=%.2f seconds",
        codec,
        sample_rate_hz,
        channels,
        duration_seconds,
    )

    return AudioValidationResult(
        status=ToolStatus.SUCCESS,
        audio_file_path=audio_file_path,
        codec=codec,
        sample_rate_hz=sample_rate_hz,
        channels=channels,
        duration_seconds=duration_seconds,
        file_size_bytes=file_size_bytes,
        audio_stream_count=audio_stream_count,
    )