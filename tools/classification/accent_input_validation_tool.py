import logging
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from pydantic import ValidationError

from models.accent_classification_models import (
    AccentEvidenceReference,
    AccentInputValidationRequest,
    AccentInputValidationResult,
)
from models.error_models import (
    AccentClassificationErrorCode,
    create_accent_classification_error,
)


logger = logging.getLogger(__name__)


COMPONENT_NAME = (
    "accent_input_validation_tool"
)

EXPECTED_AUDIO_SAMPLE_RATE_HZ = 16_000
EXPECTED_AUDIO_CHANNELS = 1

USABLE_ACOUSTIC_STATUSES = {
    "success",
    "limited",
}

SUPPORTED_LINGUISTIC_STATUSES = {
    "success",
    "limited",
    "no_useful_indicators",
    "non_english",
    "insufficient_evidence",
}


def _normalize_messages(
    *message_groups: list[str],
) -> list[str]:
    """Normalize and deduplicate diagnostic messages."""

    return list(
        dict.fromkeys(
            message.strip()
            for group in message_groups
            for message in group
            if (
                isinstance(
                    message,
                    str,
                )
                and message.strip()
            )
        )
    )


def _build_terminal_failure(
    *,
    error_code: AccentClassificationErrorCode,
    message: str,
    user_message: str,
    details: dict[str, Any] | None = None,
) -> AccentInputValidationResult:
    """Create a controlled terminal validation failure."""

    error = create_accent_classification_error(
        component=COMPONENT_NAME,
        error_code=error_code,
        message=message,
        user_message=user_message,
        retryable=False,
        details=details,
    )

    return AccentInputValidationResult(
        status="terminal_failure",
        selected_audio_path=None,
        selected_audio_duration_seconds=0.0,
        selected_audio_sample_rate_hz=0,
        selected_audio_channels=0,
        validated_evidence_ids=[],
        acoustic_evidence_ids=[],
        linguistic_evidence_ids=[],
        linguistic_evidence_available=False,
        warnings=[],
        limitations=[],
        error=error,
    )


def _build_insufficient_evidence_result(
    *,
    request: AccentInputValidationRequest,
    limitations: list[str],
    selected_audio_path: Path | None = None,
    selected_audio_duration_seconds: float = 0.0,
    selected_audio_sample_rate_hz: int = 0,
    selected_audio_channels: int = 0,
    validated_evidence_ids: list[str] | None = None,
    acoustic_evidence_ids: list[str] | None = None,
    linguistic_evidence_ids: list[str] | None = None,
    warnings: list[str] | None = None,
) -> AccentInputValidationResult:
    """Create a valid but insufficient-evidence outcome."""

    resolved_linguistic_ids = (
        linguistic_evidence_ids
        or []
    )

    return AccentInputValidationResult(
        status="insufficient_evidence",
        selected_audio_path=selected_audio_path,
        selected_audio_duration_seconds=(
            max(
                0.0,
                selected_audio_duration_seconds,
            )
        ),
        selected_audio_sample_rate_hz=max(
            0,
            selected_audio_sample_rate_hz,
        ),
        selected_audio_channels=max(
            0,
            selected_audio_channels,
        ),
        validated_evidence_ids=(
            validated_evidence_ids
            or []
        ),
        acoustic_evidence_ids=(
            acoustic_evidence_ids
            or []
        ),
        linguistic_evidence_ids=(
            resolved_linguistic_ids
        ),
        linguistic_evidence_available=bool(
            resolved_linguistic_ids
        ),
        warnings=_normalize_messages(
            request.warnings,
            warnings or [],
        ),
        limitations=_normalize_messages(
            request.limitations,
            limitations,
        ),
        error=None,
    )


def _validate_audio_path(
    audio_path: Path,
) -> AccentInputValidationResult | None:
    """Validate the selected-audio path and file metadata."""

    if not audio_path.exists():
        return _build_terminal_failure(
            error_code=(
                AccentClassificationErrorCode
                .SELECTED_AUDIO_NOT_FOUND
            ),
            message=(
                "The selected-speech audio file does not "
                f"exist: {audio_path}"
            ),
            user_message=(
                "The selected speech audio could not be "
                "found."
            ),
            details={
                "selected_audio_path": str(
                    audio_path
                ),
            },
        )

    if not audio_path.is_file():
        return _build_terminal_failure(
            error_code=(
                AccentClassificationErrorCode
                .SELECTED_AUDIO_PATH_INVALID
            ),
            message=(
                "The selected-audio path is not a file: "
                f"{audio_path}"
            ),
            user_message=(
                "The selected speech audio path is "
                "invalid."
            ),
            details={
                "selected_audio_path": str(
                    audio_path
                ),
            },
        )

    if audio_path.suffix.lower() != ".wav":
        return _build_terminal_failure(
            error_code=(
                AccentClassificationErrorCode
                .SELECTED_AUDIO_FORMAT_INVALID
            ),
            message=(
                "Agent 5 requires selected speech in WAV "
                f"format, but received: {audio_path.suffix}"
            ),
            user_message=(
                "The selected speech audio has an "
                "unsupported format."
            ),
            details={
                "selected_audio_path": str(
                    audio_path
                ),
                "actual_extension": (
                    audio_path.suffix.lower()
                ),
                "expected_extension": ".wav",
            },
        )

    try:
        file_size_bytes = (
            audio_path.stat().st_size
        )

    except OSError as exc:
        return _build_terminal_failure(
            error_code=(
                AccentClassificationErrorCode
                .SELECTED_AUDIO_PATH_INVALID
            ),
            message=(
                "The selected-audio file metadata could "
                f"not be read: {exc}"
            ),
            user_message=(
                "The selected speech audio could not be "
                "accessed."
            ),
            details={
                "selected_audio_path": str(
                    audio_path
                ),
                "exception_type": (
                    type(exc).__name__
                ),
            },
        )

    if file_size_bytes <= 0:
        return _build_terminal_failure(
            error_code=(
                AccentClassificationErrorCode
                .SELECTED_AUDIO_EMPTY
            ),
            message=(
                "The selected-audio file is empty: "
                f"{audio_path}"
            ),
            user_message=(
                "The selected speech audio is empty."
            ),
            details={
                "selected_audio_path": str(
                    audio_path
                ),
                "file_size_bytes": (
                    file_size_bytes
                ),
            },
        )

    return None


def _inspect_selected_audio(
    audio_path: Path,
) -> (
    tuple[
        np.ndarray,
        float,
        int,
        int,
    ]
    | AccentInputValidationResult
):
    """Decode and inspect selected_speech.wav."""

    try:
        audio_data, sample_rate_hz = sf.read(
            str(
                audio_path
            ),
            dtype="float32",
            always_2d=True,
        )

    except (
        RuntimeError,
        OSError,
        ValueError,
    ) as exc:
        return _build_terminal_failure(
            error_code=(
                AccentClassificationErrorCode
                .SELECTED_AUDIO_DECODE_FAILED
            ),
            message=(
                "SoundFile could not decode the selected "
                f"speech audio: {exc}"
            ),
            user_message=(
                "The selected speech audio could not be "
                "decoded."
            ),
            details={
                "selected_audio_path": str(
                    audio_path
                ),
                "exception_type": (
                    type(exc).__name__
                ),
            },
        )

    if (
        audio_data.ndim != 2
        or audio_data.shape[0] <= 0
    ):
        return _build_terminal_failure(
            error_code=(
                AccentClassificationErrorCode
                .SELECTED_AUDIO_EMPTY
            ),
            message=(
                "The decoded selected-speech audio "
                "contains no samples."
            ),
            user_message=(
                "The selected speech audio contains no "
                "usable samples."
            ),
            details={
                "selected_audio_path": str(
                    audio_path
                ),
                "audio_shape": list(
                    audio_data.shape
                ),
            },
        )

    sample_rate_hz = int(
        sample_rate_hz
    )

    channel_count = int(
        audio_data.shape[1]
    )

    duration_seconds = (
        audio_data.shape[0]
        / float(
            sample_rate_hz
        )
        if sample_rate_hz > 0
        else 0.0
    )

    if (
        not np.isfinite(
            duration_seconds
        )
        or duration_seconds <= 0.0
    ):
        return _build_terminal_failure(
            error_code=(
                AccentClassificationErrorCode
                .SELECTED_AUDIO_DURATION_INVALID
            ),
            message=(
                "The selected-speech audio has an "
                "invalid decoded duration."
            ),
            user_message=(
                "The selected speech audio duration is "
                "invalid."
            ),
            details={
                "selected_audio_path": str(
                    audio_path
                ),
                "duration_seconds": (
                    float(
                        duration_seconds
                    )
                    if np.isfinite(
                        duration_seconds
                    )
                    else None
                ),
            },
        )

    if (
        sample_rate_hz
        != EXPECTED_AUDIO_SAMPLE_RATE_HZ
    ):
        return _build_terminal_failure(
            error_code=(
                AccentClassificationErrorCode
                .SELECTED_AUDIO_SAMPLE_RATE_INVALID
            ),
            message=(
                "Agent 5 requires selected speech at "
                f"{EXPECTED_AUDIO_SAMPLE_RATE_HZ} Hz, "
                f"but received {sample_rate_hz} Hz."
            ),
            user_message=(
                "The selected speech audio uses an "
                "unsupported sample rate."
            ),
            details={
                "selected_audio_path": str(
                    audio_path
                ),
                "expected_sample_rate_hz": (
                    EXPECTED_AUDIO_SAMPLE_RATE_HZ
                ),
                "actual_sample_rate_hz": (
                    sample_rate_hz
                ),
            },
        )

    if (
        channel_count
        != EXPECTED_AUDIO_CHANNELS
    ):
        return _build_terminal_failure(
            error_code=(
                AccentClassificationErrorCode
                .SELECTED_AUDIO_CHANNEL_COUNT_INVALID
            ),
            message=(
                "Agent 5 requires mono selected speech, "
                f"but received {channel_count} channels."
            ),
            user_message=(
                "The selected speech audio must be mono."
            ),
            details={
                "selected_audio_path": str(
                    audio_path
                ),
                "expected_channels": (
                    EXPECTED_AUDIO_CHANNELS
                ),
                "actual_channels": (
                    channel_count
                ),
            },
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
        return _build_terminal_failure(
            error_code=(
                AccentClassificationErrorCode
                .SELECTED_AUDIO_NON_FINITE
            ),
            message=(
                "The selected speech audio contains "
                f"{non_finite_sample_count} non-finite "
                "sample value(s)."
            ),
            user_message=(
                "The selected speech audio contains "
                "invalid sample values."
            ),
            details={
                "selected_audio_path": str(
                    audio_path
                ),
                "non_finite_sample_count": (
                    non_finite_sample_count
                ),
            },
        )

    return (
        np.asarray(
            audio_data,
            dtype=np.float32,
        ),
        float(
            duration_seconds
        ),
        sample_rate_hz,
        channel_count,
    )


def _separate_evidence_ids(
    available_evidence: list[
        AccentEvidenceReference
    ],
) -> tuple[
    list[str],
    list[str],
    list[str],
]:
    """Separate evidence IDs by source."""

    all_evidence_ids = [
        evidence.evidence_id
        for evidence
        in available_evidence
    ]

    acoustic_evidence_ids = [
        evidence.evidence_id
        for evidence
        in available_evidence
        if evidence.source == "acoustic"
    ]

    linguistic_evidence_ids = [
        evidence.evidence_id
        for evidence
        in available_evidence
        if evidence.source == "linguistic"
    ]

    return (
        all_evidence_ids,
        acoustic_evidence_ids,
        linguistic_evidence_ids,
    )


def validate_accent_classification_input(
    request: AccentInputValidationRequest,
) -> AccentInputValidationResult:
    """
    Validate Agent 5 input before calling Gemini.

    This tool performs deterministic checks for:

    - parallel-join completion,
    - controlled Agent 3 and Agent 4 statuses,
    - selected_speech.wav existence and format,
    - decoded sample rate, channel count, and duration,
    - finite audio samples,
    - usable speech duration,
    - audio-quality and acoustic-reliability thresholds,
    - single-speaker readiness,
    - acoustic and linguistic evidence inventories.

    Valid but weak evidence returns `insufficient_evidence`.
    Broken workflow state or invalid artifacts return
    `terminal_failure`.
    """

    logger.info(
        "Accent Input Validation Tool started"
    )

    try:
        validated_request = (
            AccentInputValidationRequest
            .model_validate(
                request
            )
        )

    except ValidationError as exc:
        return _build_terminal_failure(
            error_code=(
                AccentClassificationErrorCode
                .INVALID_REQUEST
            ),
            message=(
                "The Agent 5 input-validation request "
                f"failed Pydantic validation: {exc}"
            ),
            user_message=(
                "The accent-classification input is "
                "invalid."
            ),
            details={
                "validation_error": str(
                    exc
                ),
            },
        )

    if (
        not validated_request
        .parallel_join_complete
    ):
        return _build_terminal_failure(
            error_code=(
                AccentClassificationErrorCode
                .JOIN_NOT_COMPLETE
            ),
            message=(
                "Agent 5 was called before the parallel "
                "Agent 3 and Agent 4 join completed."
            ),
            user_message=(
                "The analysis branches have not finished."
            ),
            details={
                "request_id": (
                    validated_request.request_id
                ),
                "parallel_join_complete": False,
            },
        )

    if (
        not validated_request
        .joined_evidence_ready
    ):
        return _build_insufficient_evidence_result(
            request=validated_request,
            limitations=[
                (
                    "The parallel join completed, but the "
                    "joined evidence is not ready for "
                    "accent estimation."
                )
            ],
        )

    if (
        validated_request
        .acoustic_analysis_status
        not in USABLE_ACOUSTIC_STATUSES
    ):
        return _build_insufficient_evidence_result(
            request=validated_request,
            limitations=[
                (
                    "Agent 4 did not produce usable "
                    "acoustic evidence. Received status: "
                    f"{validated_request.acoustic_analysis_status}."
                )
            ],
        )

    if (
        validated_request
        .linguistic_analysis_status
        not in SUPPORTED_LINGUISTIC_STATUSES
    ):
        return _build_terminal_failure(
            error_code=(
                AccentClassificationErrorCode
                .INVALID_LINGUISTIC_STATUS
            ),
            message=(
                "Agent 5 received an unsupported "
                "linguistic-analysis status: "
                f"{validated_request.linguistic_analysis_status!r}."
            ),
            user_message=(
                "The linguistic-analysis result is "
                "invalid."
            ),
            details={
                "request_id": (
                    validated_request.request_id
                ),
                "linguistic_analysis_status": (
                    validated_request
                    .linguistic_analysis_status
                ),
            },
        )

    selected_audio_path = (
        validated_request
        .selected_audio_path
    )

    if selected_audio_path is None:
        return _build_terminal_failure(
            error_code=(
                AccentClassificationErrorCode
                .SELECTED_AUDIO_PATH_MISSING
            ),
            message=(
                "Agent 5 did not receive "
                "selected_audio_path."
            ),
            user_message=(
                "The selected speech audio is missing."
            ),
            details={
                "request_id": (
                    validated_request.request_id
                ),
            },
        )

    path_failure = _validate_audio_path(
        selected_audio_path
    )

    if path_failure is not None:
        return path_failure

    audio_inspection = (
        _inspect_selected_audio(
            selected_audio_path
        )
    )

    if isinstance(
        audio_inspection,
        AccentInputValidationResult,
    ):
        return audio_inspection

    (
        _,
        selected_audio_duration_seconds,
        selected_audio_sample_rate_hz,
        selected_audio_channels,
    ) = audio_inspection

    (
        validated_evidence_ids,
        acoustic_evidence_ids,
        linguistic_evidence_ids,
    ) = _separate_evidence_ids(
        validated_request.available_evidence
    )

    evidence_limitations: list[str] = []
    evidence_warnings: list[str] = []

    if not acoustic_evidence_ids:
        evidence_limitations.append(
            "No acoustic evidence records were supplied "
            "to Agent 5."
        )

    if not linguistic_evidence_ids:
        if (
            validated_request
            .linguistic_analysis_status
            in {
                "success",
                "limited",
            }
        ):
            evidence_warnings.append(
                "Agent 3 reported a usable status but no "
                "linguistic evidence records were supplied."
            )

        else:
            evidence_warnings.append(
                "Accent estimation will use acoustic "
                "evidence without linguistic evidence."
            )

    if (
        not validated_request
        .selected_segment_ids
    ):
        evidence_limitations.append(
            "No selected Agent 4 speech-segment IDs were "
            "supplied."
        )

    if (
        validated_request
        .usable_speech_seconds
        < validated_request
        .minimum_usable_speech_seconds
    ):
        evidence_limitations.append(
            "Usable source speech is below the Agent 5 "
            "minimum: "
            f"{validated_request.usable_speech_seconds:.3f} "
            "seconds available; "
            f"{validated_request.minimum_usable_speech_seconds:.3f} "
            "seconds required."
        )

    if (
        validated_request
        .audio_quality_score
        < validated_request
        .minimum_audio_quality_score
    ):
        evidence_limitations.append(
            "The audio-quality score is below the Agent 5 "
            "minimum: "
            f"{validated_request.audio_quality_score:.3f} "
            "available; "
            f"{validated_request.minimum_audio_quality_score:.3f} "
            "required."
        )

    if (
        validated_request
        .acoustic_reliability
        < validated_request
        .minimum_acoustic_reliability
    ):
        evidence_limitations.append(
            "The acoustic-reliability score is below the "
            "Agent 5 minimum: "
            f"{validated_request.acoustic_reliability:.3f} "
            "available; "
            f"{validated_request.minimum_acoustic_reliability:.3f} "
            "required."
        )

    if (
        validated_request.speaker_status
        != "single_speaker"
    ):
        evidence_limitations.append(
            "Agent 5 requires confirmed single-speaker "
            "audio, but the speaker status is "
            f"{validated_request.speaker_status!r}."
        )

    if (
        selected_audio_duration_seconds
        < validated_request
        .minimum_usable_speech_seconds
    ):
        evidence_limitations.append(
            "The decoded selected-speech WAV is shorter "
            "than the Agent 5 minimum duration: "
            f"{selected_audio_duration_seconds:.3f} "
            "seconds available; "
            f"{validated_request.minimum_usable_speech_seconds:.3f} "
            "seconds required."
        )

    if evidence_limitations:
        result = (
            _build_insufficient_evidence_result(
                request=validated_request,
                selected_audio_path=(
                    selected_audio_path
                ),
                selected_audio_duration_seconds=(
                    selected_audio_duration_seconds
                ),
                selected_audio_sample_rate_hz=(
                    selected_audio_sample_rate_hz
                ),
                selected_audio_channels=(
                    selected_audio_channels
                ),
                validated_evidence_ids=(
                    validated_evidence_ids
                ),
                acoustic_evidence_ids=(
                    acoustic_evidence_ids
                ),
                linguistic_evidence_ids=(
                    linguistic_evidence_ids
                ),
                warnings=(
                    evidence_warnings
                ),
                limitations=(
                    evidence_limitations
                ),
            )
        )

        logger.info(
            "Accent Input Validation Tool completed with "
            "insufficient evidence: request_id=%s",
            validated_request.request_id,
        )

        return result

    result = AccentInputValidationResult(
        status="success",
        selected_audio_path=(
            selected_audio_path
        ),
        selected_audio_duration_seconds=round(
            selected_audio_duration_seconds,
            6,
        ),
        selected_audio_sample_rate_hz=(
            selected_audio_sample_rate_hz
        ),
        selected_audio_channels=(
            selected_audio_channels
        ),
        validated_evidence_ids=(
            validated_evidence_ids
        ),
        acoustic_evidence_ids=(
            acoustic_evidence_ids
        ),
        linguistic_evidence_ids=(
            linguistic_evidence_ids
        ),
        linguistic_evidence_available=bool(
            linguistic_evidence_ids
        ),
        warnings=_normalize_messages(
            validated_request.warnings,
            evidence_warnings,
        ),
        limitations=_normalize_messages(
            validated_request.limitations
        ),
        error=None,
    )

    logger.info(
        "Accent Input Validation Tool completed: "
        "request_id=%s, audio_duration=%.3f, "
        "acoustic_evidence=%s, linguistic_evidence=%s",
        validated_request.request_id,
        result.selected_audio_duration_seconds,
        len(
            result.acoustic_evidence_ids
        ),
        len(
            result.linguistic_evidence_ids
        ),
    )

    return result