import logging
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from pydantic import ValidationError

from models.acoustic_models import (
    SelectedAudioRequest,
    SelectedAudioResult,
)
from models.error_models import (
    AcousticAnalysisErrorCode,
    create_acoustic_analysis_error,
)


logger = logging.getLogger(__name__)


COMPONENT_NAME = "selected_audio_tool"


def _build_failure_result(
    *,
    error_code: AcousticAnalysisErrorCode,
    message: str,
    user_message: str,
    retryable: bool,
    details: dict[str, Any] | None = None,
) -> SelectedAudioResult:
    """Create a controlled selected-audio failure."""

    error = create_acoustic_analysis_error(
        component=COMPONENT_NAME,
        error_code=error_code,
        message=message,
        user_message=user_message,
        retryable=retryable,
        details=details,
    )

    return SelectedAudioResult(
        status=(
            "retryable_failure"
            if retryable
            else "terminal_failure"
        ),
        selected_audio_path=None,
        selected_segment_ids=[],
        source_speech_seconds=0.0,
        separator_seconds=0.0,
        separator_count=0,
        output_duration_seconds=0.0,
        sample_rate_hz=0,
        warnings=[],
        limitations=[],
        error=error,
    )


def create_selected_speech_audio(
    request: SelectedAudioRequest,
) -> SelectedAudioResult:
    """
    Create a speech-only WAV from VAD-selected intervals.

    A short silence separator is inserted between disconnected
    segments. The tool does not modify the source audio.
    """

    logger.info(
        "Selected Audio Tool started"
    )

    try:
        validated_request = (
            SelectedAudioRequest.model_validate(
                request
            )
        )

    except ValidationError as exc:
        return _build_failure_result(
            error_code=(
                AcousticAnalysisErrorCode
                .INVALID_REQUEST
            ),
            message=(
                "Selected-audio request validation "
                f"failed: {exc}"
            ),
            user_message=(
                "The selected-audio request is invalid."
            ),
            retryable=False,
            details={
                "validation_error": str(exc),
            },
        )

    audio_path = validated_request.audio_path

    if not audio_path.is_file():
        return _build_failure_result(
            error_code=(
                AcousticAnalysisErrorCode
                .AUDIO_FILE_NOT_FOUND
            ),
            message=(
                "The normalized audio file does not exist: "
                f"{audio_path}"
            ),
            user_message=(
                "The normalized audio file could not be "
                "found."
            ),
            retryable=False,
            details={
                "audio_path": str(audio_path),
            },
        )

    try:
        audio_data, sample_rate_hz = sf.read(
            str(audio_path),
            dtype="float32",
            always_2d=True,
        )

    except (
        RuntimeError,
        OSError,
        ValueError,
    ) as exc:
        return _build_failure_result(
            error_code=(
                AcousticAnalysisErrorCode
                .AUDIO_DECODE_FAILED
            ),
            message=(
                "The normalized audio could not be read: "
                f"{exc}"
            ),
            user_message=(
                "The selected speech audio could not be "
                "prepared."
            ),
            retryable=False,
            details={
                "audio_path": str(audio_path),
                "exception_type": (
                    type(exc).__name__
                ),
            },
        )

    if audio_data.shape[1] != 1:
        return _build_failure_result(
            error_code=(
                AcousticAnalysisErrorCode
                .INVALID_CHANNEL_COUNT
            ),
            message=(
                "The Selected Audio Tool requires mono "
                "audio."
            ),
            user_message=(
                "The normalized audio must be mono."
            ),
            retryable=False,
            details={
                "actual_channels": int(
                    audio_data.shape[1]
                ),
            },
        )

    if (
        sample_rate_hz
        != validated_request.sample_rate_hz
    ):
        return _build_failure_result(
            error_code=(
                AcousticAnalysisErrorCode
                .INVALID_SAMPLE_RATE
            ),
            message=(
                "The decoded sample rate does not match "
                "the selected-audio request."
            ),
            user_message=(
                "The normalized audio sample rate is "
                "invalid."
            ),
            retryable=False,
            details={
                "expected_sample_rate_hz": (
                    validated_request
                    .sample_rate_hz
                ),
                "actual_sample_rate_hz": int(
                    sample_rate_hz
                ),
            },
        )

    mono_audio = np.asarray(
        audio_data[:, 0],
        dtype=np.float32,
    )

    if not np.all(
        np.isfinite(
            mono_audio
        )
    ):
        return _build_failure_result(
            error_code=(
                AcousticAnalysisErrorCode
                .NON_FINITE_AUDIO_SAMPLES
            ),
            message=(
                "The normalized audio contains "
                "non-finite sample values."
            ),
            user_message=(
                "The normalized audio contains invalid "
                "samples."
            ),
            retryable=False,
        )

    ordered_segments = sorted(
        validated_request.selected_segments,
        key=lambda segment: (
            segment.start_seconds,
            segment.end_seconds,
        ),
    )

    separator_sample_count = int(
        round(
            validated_request.separator_seconds
            * sample_rate_hz
        )
    )

    separator = np.zeros(
        separator_sample_count,
        dtype=np.float32,
    )

    audio_parts: list[np.ndarray] = []
    selected_segment_ids: list[str] = []
    source_speech_seconds = 0.0

    for index, segment in enumerate(
        ordered_segments
    ):
        start_sample = max(
            0,
            int(
                round(
                    segment.start_seconds
                    * sample_rate_hz
                )
            ),
        )

        end_sample = min(
            len(mono_audio),
            int(
                round(
                    segment.end_seconds
                    * sample_rate_hz
                )
            ),
        )

        if end_sample <= start_sample:
            return _build_failure_result(
                error_code=(
                    AcousticAnalysisErrorCode
                    .AUDIO_SEGMENT_EXTRACTION_FAILED
                ),
                message=(
                    "A selected speech segment produced "
                    "an invalid sample interval: "
                    f"{segment.segment_id}"
                ),
                user_message=(
                    "A selected speech segment could not "
                    "be extracted."
                ),
                retryable=False,
                details={
                    "segment_id": (
                        segment.segment_id
                    ),
                },
            )

        segment_audio = mono_audio[
            start_sample:end_sample
        ]

        audio_parts.append(
            segment_audio
        )

        selected_segment_ids.append(
            segment.segment_id
        )

        source_speech_seconds += (
            len(segment_audio)
            / float(sample_rate_hz)
        )

        if (
            index
            < len(ordered_segments) - 1
            and separator_sample_count > 0
        ):
            audio_parts.append(
                separator
            )

    if not audio_parts:
        return _build_failure_result(
            error_code=(
                AcousticAnalysisErrorCode
                .INSUFFICIENT_ACOUSTIC_EVIDENCE
            ),
            message=(
                "No selected speech audio was produced."
            ),
            user_message=(
                "No usable speech could be prepared."
            ),
            retryable=False,
        )

    selected_audio = np.concatenate(
        audio_parts
    ).astype(
        np.float32,
        copy=False,
    )

    output_directory = (
        validated_request.output_directory
    )

    try:
        output_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        selected_audio_path = (
            output_directory
            / validated_request.output_filename
        )

        sf.write(
            str(selected_audio_path),
            selected_audio,
            sample_rate_hz,
            subtype="PCM_16",
        )

    except (
        OSError,
        RuntimeError,
        ValueError,
    ) as exc:
        return _build_failure_result(
            error_code=(
                AcousticAnalysisErrorCode
                .FEATURE_ARTIFACT_WRITE_FAILED
            ),
            message=(
                "The selected speech WAV could not be "
                f"saved: {exc}"
            ),
            user_message=(
                "The selected speech audio could not be "
                "saved."
            ),
            retryable=True,
            details={
                "output_directory": str(
                    output_directory
                ),
                "exception_type": (
                    type(exc).__name__
                ),
            },
        )

    if (
        not selected_audio_path.is_file()
        or selected_audio_path.stat().st_size <= 0
    ):
        return _build_failure_result(
            error_code=(
                AcousticAnalysisErrorCode
                .FEATURE_ARTIFACT_WRITE_FAILED
            ),
            message=(
                "The selected speech WAV was not created "
                "successfully."
            ),
            user_message=(
                "The selected speech audio could not be "
                "saved."
            ),
            retryable=True,
        )

    separator_count = max(
        0,
        len(ordered_segments) - 1,
    )

    output_duration_seconds = (
        len(selected_audio)
        / float(sample_rate_hz)
    )

    result = SelectedAudioResult(
        status="success",
        selected_audio_path=(
            selected_audio_path
        ),
        selected_segment_ids=(
            selected_segment_ids
        ),
        source_speech_seconds=round(
            source_speech_seconds,
            6,
        ),
        separator_seconds=(
            validated_request.separator_seconds
        ),
        separator_count=separator_count,
        output_duration_seconds=round(
            output_duration_seconds,
            6,
        ),
        sample_rate_hz=int(
            sample_rate_hz
        ),
        warnings=[],
        limitations=[],
        error=None,
    )

    logger.info(
        "Selected Audio Tool completed: "
        "segments=%s, source_speech=%.3f, "
        "output_duration=%.3f",
        len(result.selected_segment_ids),
        result.source_speech_seconds,
        result.output_duration_seconds,
    )

    return result