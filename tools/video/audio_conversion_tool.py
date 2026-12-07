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
    AudioConversionRequest,
    AudioConversionResult,
    ToolStatus,
)
from services.temporary_file_service import (
    validate_temporary_path,
)


logger = logging.getLogger(__name__)


COMPONENT_NAME = "audio_conversion_tool"


def _failure_result(
    *,
    error_code: VideoProcessingErrorCode,
    message: str,
    user_message: str,
    retryable: bool = False,
    details: dict[str, Any] | None = None,
) -> AudioConversionResult:
    """Create a consistent audio-conversion failure result."""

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

    return AudioConversionResult(
        status=status,
        error=error,
    )


def _remove_incomplete_output(
    output_file_path: Path,
) -> None:
    """Remove an incomplete conversion output."""

    try:
        if (
            output_file_path.exists()
            and output_file_path.is_file()
        ):
            output_file_path.unlink()

    except OSError:
        logger.exception(
            "Could not remove incomplete audio output: %s",
            output_file_path,
        )


def _validate_input_file(
    input_file_path: Path,
) -> AudioConversionResult | None:
    """Validate the downloaded media file before conversion."""

    if not input_file_path.exists():
        return _failure_result(
            error_code=(
                VideoProcessingErrorCode
                .DOWNLOADED_FILE_MISSING
            ),
            message=(
                "The downloaded media file does not exist."
            ),
            user_message=(
                "The downloaded media file could not be found."
            ),
            retryable=True,
        )

    if not input_file_path.is_file():
        return _failure_result(
            error_code=(
                VideoProcessingErrorCode
                .DOWNLOADED_FILE_MISSING
            ),
            message=(
                "The downloaded media path is not a file."
            ),
            user_message=(
                "The downloaded media output is invalid."
            ),
            retryable=False,
        )

    try:
        file_size_bytes = input_file_path.stat().st_size

    except OSError as exc:
        return _failure_result(
            error_code=(
                VideoProcessingErrorCode.CONVERSION_FAILED
            ),
            message=(
                "The downloaded media file could not be "
                f"inspected before conversion: {exc}"
            ),
            user_message=(
                "The downloaded media could not be prepared "
                "for audio conversion."
            ),
            retryable=False,
        )

    if file_size_bytes <= 0:
        return _failure_result(
            error_code=(
                VideoProcessingErrorCode
                .DOWNLOADED_FILE_EMPTY
            ),
            message=(
                "The downloaded media file is empty."
            ),
            user_message=(
                "The downloaded media file contains no data."
            ),
            retryable=True,
        )

    return None


def _build_ffmpeg_command(
    *,
    ffmpeg_executable: str,
    request: AudioConversionRequest,
    input_file_path: Path,
    output_file_path: Path,
) -> list[str]:
    """Build the controlled FFmpeg command."""

    return [
        ffmpeg_executable,
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-y",
        "-i",
        str(input_file_path),
        "-map",
        "0:a:0",
        "-vn",
        "-sn",
        "-dn",
        "-acodec",
        request.codec,
        "-ar",
        str(request.sample_rate_hz),
        "-ac",
        str(request.channels),
        "-f",
        "wav",
        str(output_file_path),
    ]


def _sanitize_ffmpeg_error(
    stderr: str,
    maximum_length: int = 1000,
) -> str:
    """Limit FFmpeg output stored in the structured error."""

    normalized_error = stderr.strip()

    if not normalized_error:
        return "FFmpeg returned no error details."

    if len(normalized_error) > maximum_length:
        return (
            normalized_error[:maximum_length]
            + "... [truncated]"
        )

    return normalized_error


def convert_audio(
    request: AudioConversionRequest,
) -> AudioConversionResult:
    """
    Extract and standardize audio using FFmpeg.

    Output format:
    - WAV
    - PCM signed 16-bit little-endian
    - 16 kHz sample rate
    - Mono
    """

    logger.info("Audio Conversion Tool started")

    try:
        validated_request = (
            AudioConversionRequest.model_validate(
                request
            )
        )

    except ValidationError as exc:
        return _failure_result(
            error_code=(
                VideoProcessingErrorCode.INVALID_REQUEST
            ),
            message=(
                "The audio-conversion request failed "
                f"Pydantic validation: {exc}"
            ),
            user_message=(
                "The audio-conversion request is invalid."
            ),
            retryable=False,
        )

    settings = get_settings()

    try:
        input_file_path = validate_temporary_path(
            validated_request.input_file_path
        )

        output_file_path = validate_temporary_path(
            validated_request.output_file_path       )

    except Exception as exc:
        return _failure_result(
            error_code=(
                VideoProcessingErrorCode
                .INVALID_TEMPORARY_PATH
            ),
            message=(
                "An audio-conversion path failed temporary "
                f"storage validation: {exc}"
            ),
            user_message=(
                "The audio file path is invalid."
            ),
            retryable=False,
        )

    input_validation_failure = _validate_input_file(
        input_file_path
    )

    if input_validation_failure is not None:
        return input_validation_failure

    try:
        output_file_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

    except OSError as exc:
        return _failure_result(
            error_code=(
                VideoProcessingErrorCode
                .TEMPORARY_DIRECTORY_FAILED
            ),
            message=(
                "The audio-output directory could not be "
                f"created: {exc}"
            ),
            user_message=(
                "Temporary storage for the converted audio "
                "could not be prepared."
            ),
            retryable=False,
        )

    _remove_incomplete_output(
        output_file_path
    )

    command = _build_ffmpeg_command(
        ffmpeg_executable=(
            settings.ffmpeg_executable
        ),
        request=validated_request,
        input_file_path=input_file_path,
        output_file_path=output_file_path,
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
                VideoProcessingErrorCode.FFMPEG_NOT_FOUND
            ),
            message=(
                "The FFmpeg executable could not be found: "
                f"{exc}"
            ),
            user_message=(
                "FFmpeg is not installed or is not available "
                "in the system PATH."
            ),
            retryable=False,
        )

    except subprocess.TimeoutExpired as exc:
        _remove_incomplete_output(
            output_file_path
        )

        return _failure_result(
            error_code=(
                VideoProcessingErrorCode.CONVERSION_TIMEOUT
            ),
            message=(
                "Audio conversion exceeded the configured "
                f"{validated_request.timeout_seconds}-second "
                f"timeout: {exc}"
            ),
            user_message=(
                "Audio conversion timed out. "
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
        _remove_incomplete_output(
            output_file_path
        )

        return _failure_result(
            error_code=(
                VideoProcessingErrorCode.CONVERSION_FAILED
            ),
            message=(
                "FFmpeg could not be started: "
                f"{exc}"
            ),
            user_message=(
                "Audio conversion could not be started."
            ),
            retryable=False,
        )

    except Exception as exc:
        _remove_incomplete_output(
            output_file_path
        )

        logger.exception(
            "Unexpected audio-conversion failure"
        )

        return _failure_result(
            error_code=(
                VideoProcessingErrorCode.CONVERSION_FAILED
            ),
            message=(
                "Unexpected audio-conversion failure: "
                f"{exc}"
            ),
            user_message=(
                "The audio could not be converted."
            ),
            retryable=False,
        )

    if completed_process.returncode != 0:
        _remove_incomplete_output(
            output_file_path
        )

        ffmpeg_error = _sanitize_ffmpeg_error(
            completed_process.stderr
        )

        normalized_error = ffmpeg_error.lower()

        if any(
            phrase in normalized_error
            for phrase in (
                "stream map '0:a:0' matches no streams",
                "does not contain any stream",
                "output file does not contain any stream",
            )
        ):
            return _failure_result(
                error_code=(
                    VideoProcessingErrorCode.NO_AUDIO_STREAM
                ),
                message=ffmpeg_error,
                user_message=(
                    "The downloaded media does not contain "
                    "a usable audio track."
                ),
                retryable=False,
            )

        if any(
            phrase in normalized_error
            for phrase in (
                "invalid data found when processing input",
                "moov atom not found",
                "error opening input",
                "could not find codec parameters",
            )
        ):
            return _failure_result(
                error_code=(
                    VideoProcessingErrorCode
                    .CORRUPTED_AUDIO_OUTPUT
                ),
                message=ffmpeg_error,
                user_message=(
                    "The downloaded media is corrupted or "
                    "uses an unsupported format."
                ),
                retryable=False,
            )

        return _failure_result(
            error_code=(
                VideoProcessingErrorCode.CONVERSION_FAILED
            ),
            message=(
                "FFmpeg audio conversion failed: "
                f"{ffmpeg_error}"
            ),
            user_message=(
                "The audio could not be extracted from "
                "the media."
            ),
            retryable=False,
            details={
                "return_code": (
                    completed_process.returncode
                ),
            },
        )

    if not output_file_path.exists():
        return _failure_result(
            error_code=(
                VideoProcessingErrorCode
                .CORRUPTED_AUDIO_OUTPUT
            ),
            message=(
                "FFmpeg completed successfully but did not "
                "create the output WAV file."
            ),
            user_message=(
                "The converted audio file could not be found."
            ),
            retryable=True,
        )

    if not output_file_path.is_file():
        return _failure_result(
            error_code=(
                VideoProcessingErrorCode
                .CORRUPTED_AUDIO_OUTPUT
            ),
            message=(
                "The FFmpeg output path is not a file."
            ),
            user_message=(
                "The converted audio output is invalid."
            ),
            retryable=False,
        )

    try:
        output_size_bytes = (
            output_file_path.stat().st_size
        )

    except OSError as exc:
        _remove_incomplete_output(
            output_file_path
        )

        return _failure_result(
            error_code=(
                VideoProcessingErrorCode
                .AUDIO_VALIDATION_FAILED
            ),
            message=(
                "The converted audio file size could not "
                f"be determined: {exc}"
            ),
            user_message=(
                "The converted audio could not be validated."
            ),
            retryable=True,
        )

    if output_size_bytes <= 0:
        _remove_incomplete_output(
            output_file_path
        )

        return _failure_result(
            error_code=(
                VideoProcessingErrorCode
                .CORRUPTED_AUDIO_OUTPUT
            ),
            message=(
                "FFmpeg created an empty WAV file."
            ),
            user_message=(
                "The converted audio file contains no data."
            ),
            retryable=True,
        )

    logger.info(
        "Audio conversion completed: path=%s, size=%s bytes",
        output_file_path,
        output_size_bytes,
    )

    return AudioConversionResult(
        status=ToolStatus.SUCCESS,
        audio_file_path=output_file_path,
        file_size_bytes=output_size_bytes,
    )