import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from pydantic import ValidationError

from models.acoustic_models import (
    AudioQualityRequest,
    AudioQualityResult,
)
from models.error_models import (
    AcousticAnalysisErrorCode,
    create_acoustic_analysis_error,
)


logger = logging.getLogger(__name__)


COMPONENT_NAME = "audio_quality_tool"

MINIMUM_AMPLITUDE = 1e-12


def _build_failure_result(
    *,
    error_code: AcousticAnalysisErrorCode,
    message: str,
    user_message: str,
    retryable: bool = False,
    details: dict[str, Any] | None = None,
    audio_path: Path | None = None,
) -> AudioQualityResult:
    """Create a controlled failed audio-quality result."""

    error = create_acoustic_analysis_error(
        component=COMPONENT_NAME,
        error_code=error_code,
        message=message,
        user_message=user_message,
        retryable=retryable,
        details=details,
    )

    return AudioQualityResult(
        status="terminal_failure",
        audio_path=audio_path,
        duration_seconds=0.0,
        sample_rate_hz=0,
        channels=0,
        sample_count=0,
        rms_dbfs=None,
        peak_dbfs=None,
        clipping_ratio=0.0,
        dc_offset=0.0,
        non_finite_sample_count=0,
        quality_score=0.0,
        warnings=[],
        limitations=[],
        error=error,
    )


def _calculate_dbfs(
    amplitude: float,
) -> float | None:
    """
    Convert a linear amplitude to dBFS.

    Return None for silence rather than negative infinity
    because structured results must not contain non-finite
    values.
    """

    if (
        not math.isfinite(amplitude)
        or amplitude <= MINIMUM_AMPLITUDE
    ):
        return None

    return float(
        20.0 * math.log10(amplitude)
    )


def _calculate_quality_score(
    *,
    duration_seconds: float,
    minimum_duration_seconds: float,
    rms_dbfs: float | None,
    minimum_rms_dbfs: float,
    clipping_ratio: float,
    maximum_clipping_ratio: float,
    hard_failure_clipping_ratio: float,
    dc_offset: float,
    maximum_absolute_dc_offset: float,
    format_matches: bool,
) -> float:
    """
    Calculate a deterministic technical-quality score.

    Components:
    - duration sufficiency: 25%
    - signal level: 30%
    - clipping condition: 25%
    - DC-offset condition: 10%
    - normalized-format compliance: 10%

    This score measures technical usability. It is not an
    accent probability or accent-classification confidence.
    """

    duration_score = min(
        duration_seconds
        / minimum_duration_seconds,
        1.0,
    )

    if rms_dbfs is None:
        signal_score = 0.0

    elif rms_dbfs >= minimum_rms_dbfs:
        signal_score = 1.0

    else:
        signal_score = max(
            0.0,
            1.0
            - (
                minimum_rms_dbfs
                - rms_dbfs
            )
            / 20.0,
        )

    if clipping_ratio <= maximum_clipping_ratio:
        clipping_score = 1.0

    elif (
        clipping_ratio
        >= hard_failure_clipping_ratio
    ):
        clipping_score = 0.0

    else:
        clipping_range = (
            hard_failure_clipping_ratio
            - maximum_clipping_ratio
        )

        clipping_score = (
            1.0
            - (
                clipping_ratio
                - maximum_clipping_ratio
            )
            / clipping_range
        )

    absolute_dc_offset = abs(
        dc_offset
    )

    if (
        absolute_dc_offset
        <= maximum_absolute_dc_offset
    ):
        dc_offset_score = 1.0

    else:
        dc_offset_score = max(
            0.0,
            1.0
            - (
                absolute_dc_offset
                - maximum_absolute_dc_offset
            )
            / max(
                1.0
                - maximum_absolute_dc_offset,
                MINIMUM_AMPLITUDE,
            ),
        )

    format_score = (
        1.0
        if format_matches
        else 0.0
    )

    quality_score = (
        duration_score * 0.25
        + signal_score * 0.30
        + clipping_score * 0.25
        + dc_offset_score * 0.10
        + format_score * 0.10
    )

    return round(
        max(
            0.0,
            min(
                1.0,
                quality_score,
            ),
        ),
        4,
    )


def _validate_audio_file(
    audio_path: Path,
) -> AudioQualityResult | None:
    """Validate the audio path before decoding."""

    if not audio_path.exists():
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
                "The normalized audio file could not be found."
            ),
            retryable=False,
            details={
                "audio_path": str(
                    audio_path
                ),
            },
            audio_path=audio_path,
        )

    if not audio_path.is_file():
        return _build_failure_result(
            error_code=(
                AcousticAnalysisErrorCode
                .INVALID_AUDIO_PATH
            ),
            message=(
                "The configured audio path is not a file: "
                f"{audio_path}"
            ),
            user_message=(
                "The normalized audio path is invalid."
            ),
            retryable=False,
            details={
                "audio_path": str(
                    audio_path
                ),
            },
            audio_path=audio_path,
        )

    try:
        file_size_bytes = (
            audio_path.stat().st_size
        )

    except OSError as exc:
        return _build_failure_result(
            error_code=(
                AcousticAnalysisErrorCode
                .INVALID_AUDIO_PATH
            ),
            message=(
                "The normalized audio file metadata could "
                f"not be read: {exc}"
            ),
            user_message=(
                "The normalized audio file could not be "
                "accessed."
            ),
            retryable=False,
            details={
                "audio_path": str(
                    audio_path
                ),
                "exception_type": (
                    type(exc).__name__
                ),
            },
            audio_path=audio_path,
        )

    if file_size_bytes <= 0:
        return _build_failure_result(
            error_code=(
                AcousticAnalysisErrorCode
                .AUDIO_FILE_EMPTY
            ),
            message=(
                "The normalized audio file is empty: "
                f"{audio_path}"
            ),
            user_message=(
                "The normalized audio file is empty."
            ),
            retryable=False,
            details={
                "audio_path": str(
                    audio_path
                ),
                "file_size_bytes": (
                    file_size_bytes
                ),
            },
            audio_path=audio_path,
        )

    return None


def assess_audio_quality(
    request: AudioQualityRequest,
) -> AudioQualityResult:
    """
    Assess the normalized audio's technical quality.

    The tool:
    - validates the structured request,
    - confirms that the WAV file exists,
    - decodes the complete audio as float32,
    - validates sample rate and channel count,
    - detects non-finite samples,
    - calculates RMS and peak dBFS,
    - calculates clipping ratio and DC offset,
    - calculates a deterministic technical-quality score,
    - returns controlled warnings and limitations.

    The tool does not:
    - modify or normalize the audio,
    - detect speech,
    - estimate speakers,
    - extract accent features,
    - predict an accent.
    """

    logger.info(
        "Audio Quality Tool started"
    )

    try:
        validated_request = (
            AudioQualityRequest
            .model_validate(request)
        )

    except ValidationError as exc:
        return _build_failure_result(
            error_code=(
                AcousticAnalysisErrorCode
                .INVALID_REQUEST
            ),
            message=(
                "The audio-quality request failed "
                f"Pydantic validation: {exc}"
            ),
            user_message=(
                "The audio-quality request is invalid."
            ),
            retryable=False,
            details={
                "validation_error": str(
                    exc
                ),
            },
        )

    audio_path = (
        validated_request.audio_path
    )

    path_failure = _validate_audio_file(
        audio_path
    )

    if path_failure is not None:
        return path_failure

    try:
        audio_info = sf.info(
            str(audio_path)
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
                "SoundFile could not inspect the audio "
                f"file: {exc}"
            ),
            user_message=(
                "The normalized audio file could not be "
                "decoded."
            ),
            retryable=False,
            details={
                "audio_path": str(
                    audio_path
                ),
                "exception_type": (
                    type(exc).__name__
                ),
            },
            audio_path=audio_path,
        )

    if (
        audio_info.frames <= 0
        or audio_info.samplerate <= 0
        or audio_info.channels <= 0
    ):
        return _build_failure_result(
            error_code=(
                AcousticAnalysisErrorCode
                .AUDIO_FORMAT_INVALID
            ),
            message=(
                "The audio metadata contains invalid "
                "frame, sample-rate, or channel-count "
                "values."
            ),
            user_message=(
                "The normalized audio format is invalid."
            ),
            retryable=False,
            details={
                "frames": (
                    audio_info.frames
                ),
                "sample_rate_hz": (
                    audio_info.samplerate
                ),
                "channels": (
                    audio_info.channels
                ),
                "format": (
                    audio_info.format
                ),
                "subtype": (
                    audio_info.subtype
                ),
            },
            audio_path=audio_path,
        )

    try:
        audio_data, sample_rate_hz = (
            sf.read(
                str(audio_path),
                dtype="float32",
                always_2d=True,
            )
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
                "SoundFile could not read the audio "
                f"samples: {exc}"
            ),
            user_message=(
                "The normalized audio samples could not "
                "be read."
            ),
            retryable=False,
            details={
                "audio_path": str(
                    audio_path
                ),
                "exception_type": (
                    type(exc).__name__
                ),
            },
            audio_path=audio_path,
        )

    sample_count = int(
        audio_data.shape[0]
    )

    channels = int(
        audio_data.shape[1]
    )

    if sample_count <= 0:
        return _build_failure_result(
            error_code=(
                AcousticAnalysisErrorCode
                .AUDIO_FILE_EMPTY
            ),
            message=(
                "The decoded audio contains no samples."
            ),
            user_message=(
                "The normalized audio contains no samples."
            ),
            retryable=False,
            details={
                "audio_path": str(
                    audio_path
                ),
            },
            audio_path=audio_path,
        )

    duration_seconds = (
        sample_count
        / float(sample_rate_hz)
    )

    finite_mask = np.isfinite(
        audio_data
    )

    non_finite_sample_count = int(
        audio_data.size
        - np.count_nonzero(
            finite_mask
        )
    )

    if non_finite_sample_count > 0:
        return _build_failure_result(
            error_code=(
                AcousticAnalysisErrorCode
                .NON_FINITE_AUDIO_SAMPLES
            ),
            message=(
                "The decoded audio contains "
                f"{non_finite_sample_count} non-finite "
                "sample value(s)."
            ),
            user_message=(
                "The normalized audio contains invalid "
                "samples."
            ),
            retryable=False,
            details={
                "audio_path": str(
                    audio_path
                ),
                "non_finite_sample_count": (
                    non_finite_sample_count
                ),
            },
            audio_path=audio_path,
        )

    flattened_audio = np.asarray(
        audio_data,
        dtype=np.float64,
    ).reshape(-1)

    absolute_audio = np.abs(
        flattened_audio
    )

    peak_amplitude = float(
        np.max(
            absolute_audio
        )
    )

    rms_amplitude = float(
        np.sqrt(
            np.mean(
                np.square(
                    flattened_audio
                )
            )
        )
    )

    peak_dbfs = _calculate_dbfs(
        peak_amplitude
    )

    rms_dbfs = _calculate_dbfs(
        rms_amplitude
    )

    clipping_ratio = float(
        np.mean(
            absolute_audio
            >= validated_request
            .clipping_amplitude_threshold
        )
    )

    dc_offset = float(
        np.mean(
            flattened_audio
        )
    )

    sample_rate_matches = (
        sample_rate_hz
        == validated_request
        .expected_sample_rate_hz
    )

    channel_count_matches = (
        channels
        == validated_request
        .expected_channels
    )

    format_matches = bool(
        sample_rate_matches
        and channel_count_matches
    )

    if not sample_rate_matches:
        return _build_failure_result(
            error_code=(
                AcousticAnalysisErrorCode
                .INVALID_SAMPLE_RATE
            ),
            message=(
                "The normalized audio sample rate does "
                "not match the Agent 4 contract. "
                f"Expected "
                f"{validated_request.expected_sample_rate_hz} "
                f"Hz, received {sample_rate_hz} Hz."
            ),
            user_message=(
                "The normalized audio uses an unsupported "
                "sample rate."
            ),
            retryable=False,
            details={
                "expected_sample_rate_hz": (
                    validated_request
                    .expected_sample_rate_hz
                ),
                "actual_sample_rate_hz": (
                    sample_rate_hz
                ),
                "audio_path": str(
                    audio_path
                ),
            },
            audio_path=audio_path,
        )

    if not channel_count_matches:
        return _build_failure_result(
            error_code=(
                AcousticAnalysisErrorCode
                .INVALID_CHANNEL_COUNT
            ),
            message=(
                "The normalized audio channel count does "
                "not match the Agent 4 contract. "
                f"Expected "
                f"{validated_request.expected_channels}, "
                f"received {channels}."
            ),
            user_message=(
                "The normalized audio uses an unsupported "
                "channel configuration."
            ),
            retryable=False,
            details={
                "expected_channels": (
                    validated_request
                    .expected_channels
                ),
                "actual_channels": (
                    channels
                ),
                "audio_path": str(
                    audio_path
                ),
            },
            audio_path=audio_path,
        )

    warnings: list[str] = []
    limitations: list[str] = []

    if (
        duration_seconds
        < validated_request
        .minimum_audio_duration_seconds
    ):
        limitations.append(
            "The normalized audio is shorter than the "
            "minimum duration required for acoustic "
            "analysis."
        )

    if rms_dbfs is None:
        limitations.append(
            "The normalized audio is effectively silent."
        )

    elif (
        rms_dbfs
        < validated_request.minimum_rms_dbfs
    ):
        limitations.append(
            "The normalized audio signal level is below "
            "the preferred minimum."
        )

    if (
        clipping_ratio
        > validated_request
        .maximum_clipping_ratio
    ):
        warnings.append(
            "The audio contains more clipped samples "
            "than the preferred maximum."
        )

    if (
        abs(dc_offset)
        > validated_request
        .maximum_absolute_dc_offset
    ):
        warnings.append(
            "The audio contains a DC offset above the "
            "preferred maximum."
        )

    quality_score = _calculate_quality_score(
        duration_seconds=(
            duration_seconds
        ),
        minimum_duration_seconds=(
            validated_request
            .minimum_audio_duration_seconds
        ),
        rms_dbfs=rms_dbfs,
        minimum_rms_dbfs=(
            validated_request
            .minimum_rms_dbfs
        ),
        clipping_ratio=(
            clipping_ratio
        ),
        maximum_clipping_ratio=(
            validated_request
            .maximum_clipping_ratio
        ),
        hard_failure_clipping_ratio=(
            validated_request
            .hard_failure_clipping_ratio
        ),
        dc_offset=dc_offset,
        maximum_absolute_dc_offset=(
            validated_request
            .maximum_absolute_dc_offset
        ),
        format_matches=format_matches,
    )

    if (
        duration_seconds
        < validated_request
        .minimum_audio_duration_seconds
    ):
        status = "insufficient_audio"

    elif rms_dbfs is None:
        status = "insufficient_audio"

    elif (
        clipping_ratio
        >= validated_request
        .hard_failure_clipping_ratio
    ):
        status = "insufficient_audio"

        limitations.append(
            "The clipping ratio exceeds the hard "
            "audio-quality limit."
        )

    elif (
        rms_dbfs
        < validated_request.minimum_rms_dbfs
    ):
        status = "limited"

    elif (
        clipping_ratio
        > validated_request
        .maximum_clipping_ratio
        or abs(dc_offset)
        > validated_request
        .maximum_absolute_dc_offset
    ):
        status = "limited"

    else:
        status = "success"

    warnings = list(
        dict.fromkeys(
            warnings
        )
    )

    limitations = list(
        dict.fromkeys(
            limitations
        )
    )

    result = AudioQualityResult(
        status=status,
        audio_path=audio_path,
        duration_seconds=round(
            duration_seconds,
            6,
        ),
        sample_rate_hz=int(
            sample_rate_hz
        ),
        channels=channels,
        sample_count=sample_count,
        rms_dbfs=(
            round(
                rms_dbfs,
                4,
            )
            if rms_dbfs is not None
            else None
        ),
        peak_dbfs=(
            round(
                peak_dbfs,
                4,
            )
            if peak_dbfs is not None
            else None
        ),
        clipping_ratio=round(
            clipping_ratio,
            8,
        ),
        dc_offset=round(
            dc_offset,
            8,
        ),
        non_finite_sample_count=(
            non_finite_sample_count
        ),
        quality_score=quality_score,
        warnings=warnings,
        limitations=limitations,
        error=None,
    )

    logger.info(
        "Audio Quality Tool completed: "
        "status=%s, duration=%.3f, "
        "rms_dbfs=%s, clipping_ratio=%.6f, "
        "quality_score=%.4f",
        result.status,
        result.duration_seconds,
        result.rms_dbfs,
        result.clipping_ratio,
        result.quality_score,
    )

    return result