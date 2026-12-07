import logging
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

from pydantic import ValidationError

from config.settings import get_settings
from models.acoustic_models import (
    AcousticAnalysisRequest,
    AcousticAnalysisResult,
    AcousticEvidenceValidationRequest,
    AcousticFeatureRequest,
    AudioQualityRequest,
    SelectedAudioRequest,
    VadRequest,
)
from models.error_models import (
    AcousticAnalysisError,
    AcousticAnalysisErrorCode,
    create_acoustic_analysis_error,
)
from tools.acoustic.acoustic_evidence_validation_tool import (
    validate_acoustic_evidence,
)
from tools.acoustic.acoustic_feature_tool import (
    extract_acoustic_features,
)
from tools.acoustic.audio_quality_tool import (
    assess_audio_quality,
)
from tools.acoustic.selected_audio_tool import (
    create_selected_speech_audio,
)
from tools.acoustic.vad_tool import (
    detect_speech_segments,
)


logger = logging.getLogger(__name__)


COMPONENT_NAME = "acoustic_analysis_agent"

ToolResultType = TypeVar(
    "ToolResultType"
)


def _normalize_messages(
    *message_groups: list[str],
) -> list[str]:
    """Combine, normalize, and deduplicate messages."""

    return list(
        dict.fromkeys(
            message.strip()
            for group in message_groups
            for message in group
            if message.strip()
        )
    )


def _create_failure_result(
    *,
    request_id: str,
    error: AcousticAnalysisError,
    total_audio_seconds: float = 0.0,
    expected_single_speaker: bool = True,
    speaker_status: str = "uncertain",
) -> AcousticAnalysisResult:
    """Create a failed Agent 4 result."""

    status = (
        "retryable_failure"
        if error.retryable
        else "terminal_failure"
    )

    return AcousticAnalysisResult(
        status=status,
        request_id=request_id,
        total_audio_seconds=max(
            0.0,
            total_audio_seconds,
        ),
        usable_speech_seconds=0.0,
        speech_ratio=0.0,
        audio_quality_score=0.0,
        expected_single_speaker=(
            expected_single_speaker
        ),
        speaker_status=speaker_status,
        selected_segments=[],
        selected_segment_ids=[],
        selected_audio_path=None,
        feature_schema_version=None,
        feature_names=[],
        feature_values=[],
        feature_artifact_path=None,
        feature_metadata_path=None,
        acoustic_evidence=[],
        reliability_score=0.0,
        warnings=[],
        limitations=[],
        error=error,
    )


def _create_unexpected_failure(
    *,
    request_id: str,
    message: str,
    total_audio_seconds: float = 0.0,
    expected_single_speaker: bool = True,
    speaker_status: str = "uncertain",
) -> AcousticAnalysisResult:
    """Create a controlled unexpected Agent 4 failure."""

    error = create_acoustic_analysis_error(
        component=COMPONENT_NAME,
        error_code=(
            AcousticAnalysisErrorCode
            .UNEXPECTED_ACOUSTIC_ERROR
        ),
        message=message,
        user_message=(
            "Acoustic analysis could not be completed "
            "because of an unexpected error."
        ),
        retryable=False,
    )

    return _create_failure_result(
        request_id=request_id,
        error=error,
        total_audio_seconds=(
            total_audio_seconds
        ),
        expected_single_speaker=(
            expected_single_speaker
        ),
        speaker_status=speaker_status,
    )


def _run_with_retries(
    *,
    operation_name: str,
    operation: Callable[
        [],
        ToolResultType,
    ],
    maximum_attempts: int,
) -> ToolResultType:
    """Retry a tool only when it returns a retryable failure."""

    last_result: ToolResultType | None = None

    for attempt in range(
        1,
        maximum_attempts + 1,
    ):
        logger.info(
            "%s attempt %s of %s",
            operation_name,
            attempt,
            maximum_attempts,
        )

        result = operation()
        last_result = result

        status = getattr(
            result,
            "status",
            None,
        )

        if status != "retryable_failure":
            return result

        error = getattr(
            result,
            "error",
            None,
        )

        retryable = bool(
            error is not None
            and error.retryable
        )

        if not retryable:
            return result

        if attempt >= maximum_attempts:
            logger.warning(
                "%s reached its retry limit",
                operation_name,
            )

            return result

        logger.warning(
            "%s failed temporarily and will be retried",
            operation_name,
        )

    if last_result is None:
        raise RuntimeError(
            f"{operation_name} produced no result."
        )

    return last_result


def _create_output_directory(
    *,
    request_id: str,
) -> Path:
    """Create and validate the Agent 4 artifact directory."""

    settings = get_settings()

    output_directory = (
        settings.temporary_storage_root
        / request_id
        / "agent4"
    )

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not output_directory.is_dir():
        raise OSError(
            "The Agent 4 artifact path is not a directory."
        )

    return output_directory


def _controlled_audio_outcome(
    *,
    request: AcousticAnalysisRequest,
    status: str,
    audio_quality_score: float,
    warnings: list[str],
    limitations: list[str],
) -> AcousticAnalysisResult:
    """Return a controlled result for unusable audio."""

    return AcousticAnalysisResult(
        status=status,
        request_id=request.request_id,
        total_audio_seconds=(
            request.audio_duration_seconds
        ),
        usable_speech_seconds=0.0,
        speech_ratio=0.0,
        audio_quality_score=(
            audio_quality_score
        ),
        expected_single_speaker=(
            request.expected_single_speaker
        ),
        speaker_status=(
            request.speaker_status
        ),
        selected_segments=[],
        selected_segment_ids=[],
        selected_audio_path=None,
        feature_schema_version=None,
        feature_names=[],
        feature_values=[],
        feature_artifact_path=None,
        feature_metadata_path=None,
        acoustic_evidence=[],
        reliability_score=0.0,
        warnings=_normalize_messages(
            warnings
        ),
        limitations=_normalize_messages(
            limitations
        ),
        error=None,
    )


def _controlled_vad_outcome(
    *,
    request: AcousticAnalysisRequest,
    audio_quality_score: float,
    vad_segments: list,
    usable_speech_seconds: float,
    speech_ratio: float,
    warnings: list[str],
    limitations: list[str],
) -> AcousticAnalysisResult:
    """Return a controlled insufficient-speech result."""

    return AcousticAnalysisResult(
        status="insufficient_evidence",
        request_id=request.request_id,
        total_audio_seconds=(
            request.audio_duration_seconds
        ),
        usable_speech_seconds=(
            usable_speech_seconds
        ),
        speech_ratio=speech_ratio,
        audio_quality_score=(
            audio_quality_score
        ),
        expected_single_speaker=(
            request.expected_single_speaker
        ),
        speaker_status=(
            request.speaker_status
        ),
        selected_segments=vad_segments,
        selected_segment_ids=[
            segment.segment_id
            for segment in vad_segments
            if segment.selected
        ],
        selected_audio_path=None,
        feature_schema_version=None,
        feature_names=[],
        feature_values=[],
        feature_artifact_path=None,
        feature_metadata_path=None,
        acoustic_evidence=[],
   ility_score=0.0,
        warnings=_normalize_messages(
            warnings
        ),
        limitations=_normalize_messages(
            limitations
        ),
        error=None,
    )


def run_acoustic_analysis(
    request: AcousticAnalysisRequest,
) -> AcousticAnalysisResult:
    """
    Run the complete Acoustic Analysis Agent.

    Processing order:
    1. Validate Agent 4 input.
    2. Assess normalized-audio quality.
    3. Detect and select speech with Silero VAD.
    4. Enforce the phase-one single-speaker policy.
    5. Create selected_speech.wav for Gemini Agent 5.
    6. Extract acoustic features.
    7. Validate acoustic evidence and reliability.
    8. Return validated Agent 4 output.

    Agent 4 does not predict an accent.
    """

    logger.info(
        "Acoustic Analysis Agent started"
    )

    settings = get_settings()

    try:
        validated_request = (
            AcousticAnalysisRequest
            .model_validate(request)
        )

    except ValidationError as exc:
        request_id = getattr(
            request,
            "request_id",
            "unknown_request",
        )

        error = create_acoustic_analysis_error(
            component=COMPONENT_NAME,
            error_code=(
                AcousticAnalysisErrorCode
                .INVALID_REQUEST
            ),
            message=(
                "The Acoustic Analysis Agent request "
                f"failed Pydantic validation: {exc}"
            ),
            user_message=(
                "The acoustic-analysis request is invalid."
            ),
            retryable=False,
            details={
                "validation_error": str(
                    exc
                ),
            },
        )

        return _create_failure_result(
            request_id=request_id,
            error=error,
        )

    request_id = (
        validated_request.request_id
    )

    try:
        # -----------------------------------------------------
        # Audio-quality assessment
        # -----------------------------------------------------

        audio_quality_result = (
            assess_audio_quality(
                AudioQualityRequest(
                    audio_path=(
                        validated_request.audio_path
                    ),
                    expected_sample_rate_hz=(
                        settings
                        .acoustic_expected_sample_rate_hz
                    ),
                    expected_channels=(
                        settings
                        .acoustic_expected_channels
                    ),
                    minimum_audio_duration_seconds=(
                        settings
                        .acoustic_minimum_audio_duration_seconds
                    ),
                    clipping_amplitude_threshold=(
                        settings
                        .acoustic_clipping_amplitude_threshold
                    ),
                    maximum_clipping_ratio=(
                        settings
                        .acoustic_maximum_clipping_ratio
                    ),
                    hard_failure_clipping_ratio=(
                        settings
                        .acoustic_hard_failure_clipping_ratio
                    ),
                    maximum_absolute_dc_offset=(
                        settings
                        .acoustic_maximum_absolute_dc_offset
                    ),
                    minimum_rms_dbfs=(
                        settings
                        .acoustic_minimum_rms_dbfs
                    ),
                )
            )
        )

        if (
            audio_quality_result.status
            == "terminal_failure"
        ):
            if audio_quality_result.error is None:
                return _create_unexpected_failure(
                    request_id=request_id,
                    message=(
                        "The Audio Quality Tool returned "
                        "terminal_failure without an error."
                    ),
                    total_audio_seconds=(
                        validated_request
                        .audio_duration_seconds
                    ),
                    expected_single_speaker=(
                        validated_request
                        .expected_single_speaker
                    ),
                    speaker_status=(
                        validated_request
                        .speaker_status
                    ),
                )

            return _create_failure_result(
                request_id=request_id,
                error=audio_quality_result.error,
                total_audio_seconds=(
                    validated_request
                    .audio_duration_seconds
                ),
                expected_single_speaker=(
                    validated_request
                    .expected_single_speaker
                ),
                speaker_status=(
                    validated_request
                    .speaker_status
                ),
            )

        if (
            audio_quality_result.status
            == "insufficient_audio"
        ):
            return _controlled_audio_outcome(
                request=validated_request,
                status="insufficient_evidence",
                audio_quality_score=(
                    audio_quality_result
                    .quality_score
                ),
                warnings=(
                    audio_quality_result.warnings
                ),
                limitations=_normalize_messages(
                    audio_quality_result.limitations,
                    [
                        (
                            "The audio did not meet the "
                            "minimum technical requirements "
                            "for acoustic analysis."
                        )
                    ],
                ),
            )

        # -----------------------------------------------------
        # Voice-activity detection
        # -----------------------------------------------------

        vad_result = _run_with_retries(
            operation_name="silero_vad",
            maximum_attempts=(
                settings
                .maximum_acoustic_analysis_attempts
            ),
            operation=lambda: (
                detect_speech_segments(
                    VadRequest(
                        audio_path=(
                            validated_request
                            .audio_path
                        ),
                        sample_rate_hz=(
                            validated_request
                            .sample_rate_hz
                        ),
                        audio_duration_seconds=(
                            validated_request
                            .audio_duration_seconds
                        ),
                        minimum_raw_speech_seconds=(
                            settings
                            .acoustic_minimum_raw_speech_seconds
                        ),
                        minimum_selected_segment_seconds=(
                            settings
                            .acoustic_minimum_selected_segment_seconds
                        ),
                        maximum_selected_segment_seconds=(
                            settings
                            .acoustic_maximum_selected_segment_seconds
                        ),
                        merge_gap_seconds=(
                            settings
                            .acoustic_vad_merge_gap_seconds
                        ),
                        minimum_usable_speech_seconds=(
                            validated_request
                            .minimum_usable_speech_seconds
                        ),
                        target_usable_speech_seconds=(
                            validated_request
                            .target_usable_speech_seconds
                        ),
                        maximum_analyzed_speech_seconds=(
                            validated_request
                            .maximum_analyzed_speech_seconds
                        ),
                    )
                )
            ),
        )

        if vad_result.status in {
            "retryable_failure",
            "terminal_failure",
        }:
            if vad_result.error is None:
                return _create_unexpected_failure(
                    request_id=request_id,
                    message=(
                        "The VAD Tool returned a failed "
                        "status without an error."
                    ),
                    total_audio_seconds=(
                        audio_quality_result
                        .duration_seconds
                    ),
                    expected_single_speaker=(
                        validated_request
                        .expected_single_speaker
                    ),
                    speaker_status=(
                        validated_request
                        .speaker_status
                    ),
                )

            return _create_failure_result(
                request_id=request_id,
                error=vad_result.error,
                total_audio_seconds=(
                    audio_quality_result
                    .duration_seconds
                ),
                expected_single_speaker=(
                    validated_request
                    .expected_single_speaker
                ),
                speaker_status=(
                    validated_request
                    .speaker_status
                ),
            )

        combined_warnings = _normalize_messages(
            audio_quality_result.warnings,
            vad_result.warnings,
        )

        combined_limitations = (
            _normalize_messages(
                audio_quality_result.limitations,
                vad_result.limitations,
            )
        )

        if (
            vad_result.status
            == "insufficient_speech"
        ):
            return _controlled_vad_outcome(
                request=validated_request,
                audio_quality_score=(
                    audio_quality_result
                    .quality_score
                ),
                vad_segments=(
                    vad_result.segments
                ),
                usable_speech_seconds=(
                    vad_result
                    .usable_speech_seconds
                ),
                speech_ratio=(
                    vad_result.speech_ratio
                ),
                warnings=combined_warnings,
                limitations=_normalize_messages(
                    combined_limitations,
                    [
                        (
                            "Insufficient usable speech "
                            "was available for acoustic "
                            "analysis."
                        )
                    ],
                ),
            )

        # -----------------------------------------------------
        # Phase-one speaker policy
        # -----------------------------------------------------

        if (
            validated_request
            .expected_single_speaker
            and validated_request
            .speaker_status
            in {
                "multiple_speakers",
                "uncertain",
            }
        ):
            speaker_limitation = (
                "Multiple speakers are not supported "
                "without diarization."
                if (
                    validated_request
                    .speaker_status
                    == "multiple_speakers"
                )
                else (
                    "Single-speaker status could not be "
                    "confirmed."
                )
            )

            return AcousticAnalysisResult(
                status="review_required",
                request_id=request_id,
                total_audio_seconds=(
                    audio_quality_result
                    .duration_seconds
                ),
                usable_speech_seconds=(
                    vad_result
                    .usable_speech_seconds
                ),
                speech_ratio=(
                    vad_result.speech_ratio
                ),
                audio_quality_score=(
                    audio_quality_result
                    .quality_score
                ),
                expected_single_speaker=(
                    validated_request
                    .expected_single_speaker
                ),
                speaker_status=(
                    validated_request
                    .speaker_status
                ),
                selected_segments=(
                    vad_result.segments
                ),
                selected_segment_ids=(
                    vad_result
                    .selected_segment_ids
                ),
                selected_audio_path=None,
                feature_schema_version=None,
                feature_names=[],
                feature_values=[],
                feature_artifact_path=None,
                feature_metadata_path=None,
                acoustic_evidence=[],
                reliability_score=0.0,
                warnings=combined_warnings,
                limitations=_normalize_messages(
                    combined_limitations,
                    [
                        speaker_limitation,
                    ],
                ),
                error=None,
            )

        # -----------------------------------------------------
        # Output directory and selected segments
        # -----------------------------------------------------

        output_directory = (
            _create_output_directory(
                request_id=request_id,
            )
        )

        selected_segments = [
            segment
            for segment in vad_result.segments
            if segment.selected
        ]

        if not selected_segments:
            return _controlled_vad_outcome(
                request=validated_request,
                audio_quality_score=(
                    audio_quality_result
                    .quality_score
                ),
                vad_segments=(
                    vad_result.segments
                ),
                usable_speech_seconds=0.0,
                speech_ratio=0.0,
                warnings=combined_warnings,
                limitations=_normalize_messages(
                    combined_limitations,
                    [
                        (
                            "No selected speech segments "
                            "were available for downstream "
                            "analysis."
                        )
                    ],
                ),
            )

        expected_selected_segment_ids = [
            segment.segment_id
            for segment in selected_segments
        ]

        # -----------------------------------------------------
        # Selected speech artifact for Gemini Agent 5
        # -----------------------------------------------------

        selected_audio_result = (
            _run_with_retries(
                operation_name=(
                    "selected_audio_creation"
                ),
                maximum_attempts=(
                    settings
                    .maximum_acoustic_analysis_attempts
                ),
                operation=lambda: (
                    create_selected_speech_audio(
                        SelectedAudioRequest(
                            audio_path=(
                                validated_request
                                .audio_path
                            ),
                            sample_rate_hz=(
                                validated_request
                                .sample_rate_hz
                            ),
                            audio_duration_seconds=(
                                audio_quality_result
                                .duration_seconds
                            ),
                            selected_segments=(
                                selected_segments
                            ),
                            output_directory=(
                                output_directory
                            ),
                            separator_seconds=(
                                settings
                                .acoustic_selected_audio_separator_seconds
                            ),
                            output_filename=(
                                "selected_speech.wav"
                            ),
                        )
                    )
                ),
            )
        )

        if selected_audio_result.status in {
            "retryable_failure",
            "terminal_failure",
        }:
            if (
                selected_audio_result.error
                is None
            ):
                return _create_unexpected_failure(
                    request_id=request_id,
                    message=(
                        "The Selected Audio Tool returned "
                        "a failed status without an error."
                    ),
                    total_audio_seconds=(
                        audio_quality_result
                        .duration_seconds
                    ),
                    expected_single_speaker=(
                        validated_request
                        .expected_single_speaker
                    ),
                    speaker_status=(
                        validated_request
                        .speaker_status
                    ),
                )

            return _create_failure_result(
                request_id=request_id,
                error=(
                    selected_audio_result.error
                ),
                total_audio_seconds=(
                    audio_quality_result
                    .duration_seconds
                ),
                expected_single_speaker=(
                    validated_request
                    .expected_single_speaker
                ),
                speaker_status=(
                    validated_request
                    .speaker_status
                ),
            )

        if (
            selected_audio_result
            .selected_audio_path
            is None
        ):
            return _create_unexpected_failure(
                request_id=request_id,
                message=(
                    "The Selected Audio Tool reported "
                    "success without an output path."
                ),
                total_audio_seconds=(
                    audio_quality_result
                    .duration_seconds
                ),
                expected_single_speaker=(
                    validated_request
                    .expected_single_speaker
                ),
                speaker_status=(
                    validated_request
                    .speaker_status
                ),
            )

        if (
            selected_audio_result
            .selected_segment_ids
            != expected_selected_segment_ids
        ):
            return _create_unexpected_failure(
                request_id=request_id,
                message=(
                    "The selected-speech artifact segment "
                    "IDs do not match the VAD-selected "
                    "segments."
                ),
                total_audio_seconds=(
                    audio_quality_result
                    .duration_seconds
                ),
                expected_single_speaker=(
                    validated_request
                    .expected_single_speaker
                ),
                speaker_status=(
                    validated_request
                    .speaker_status
                ),
            )

        # -----------------------------------------------------
        # Acoustic feature extraction
        # -----------------------------------------------------

        feature_request = (
            AcousticFeatureRequest(
                request_id=request_id,
                audio_path=(
                    validated_request.audio_path
                ),
                sample_rate_hz=(
                    validated_request
                    .sample_rate_hz
                ),
                audio_duration_seconds=(
                    audio_quality_result
                    .duration_seconds
                ),
                selected_segments=(
                    selected_segments
                ),
                feature_schema_version=(
                    validated_request
                    .feature_schema_version
                ),
                output_directory=(
                    output_directory
                ),
            )
        )

        feature_result = _run_with_retries(
            operation_name=(
                "acoustic_feature_extraction"
            ),
            maximum_attempts=(
                settings
                .maximum_acoustic_analysis_attempts
            ),
            operation=lambda: (
                extract_acoustic_features(
                    feature_request
                )
            ),
        )

        if feature_result.status in {
            "retryable_failure",
            "terminal_failure",
        }:
            if feature_result.error is None:
                return _create_unexpected_failure(
                    request_id=request_id,
                    message=(
                        "The Acoustic Feature Tool "
                        "returned a failed status without "
                        "an error."
                    ),
                    total_audio_seconds=(
                        audio_quality_result
                        .duration_seconds
                    ),
                    expected_single_speaker=(
                        validated_request
                        .expected_single_speaker
                    ),
                    speaker_status=(
                        validated_request
                        .speaker_status
                    ),
                )

            return _create_failure_result(
                request_id=request_id,
                error=feature_result.error,
                total_audio_seconds=(
                    audio_quality_result
                    .duration_seconds
                ),
                expected_single_speaker=(
                    validated_request
                    .expected_single_speaker
                ),
                speaker_status=(
                    validated_request
                    .speaker_status
                ),
            )

        # -----------------------------------------------------
        # Deterministic evidence validation
        # -----------------------------------------------------

        validation_result = (
            validate_acoustic_evidence(
                AcousticEvidenceValidationRequest(
                    audio_duration_seconds=(
                        audio_quality_result
                        .duration_seconds
                    ),
                    usable_speech_seconds=(
                        vad_result
                        .usable_speech_seconds
                    ),
                    minimum_usable_speech_seconds=(
                        validated_request
                        .minimum_usable_speech_seconds
                    ),
                    target_usable_speech_seconds=(
                        validated_request
                        .target_usable_speech_seconds
                    ),
                    audio_quality_score=(
                        audio_quality_result
                        .quality_score
                    ),
                    speaker_status=(
                        validated_request
                        .speaker_status
                    ),
                    expected_single_speaker=(
                        validated_request
                        .expected_single_speaker
                    ),
                    selected_segments=(
                        selected_segments
                    ),
                    feature_result=feature_result,
                    expected_feature_schema_version=(
                        validated_request
                        .feature_schema_version
                    ),
                    # Gemini Agent 5 does not use a trained
                    # fixed SVM feature-name schema.
                    expected_feature_names=[],
                )
            )
        )

        if (
            validation_result.status
            == "terminal_failure"
        ):
            if validation_result.error is None:
                return _create_unexpected_failure(
                    request_id=request_id,
                    message=(
                        "The Acoustic Evidence Validation "
                        "Tool returned terminal_failure "
                        "without an error."
                    ),
                    total_audio_seconds=(
                        audio_quality_result
                        .duration_seconds
                    ),
                    expected_single_speaker=(
                        validated_request
                        .expected_single_speaker
                    ),
                    speaker_status=(
                        validated_request
                        .speaker_status
                    ),
                )

            return _create_failure_result(
                request_id=request_id,
                error=validation_result.error,
                total_audio_seconds=(
                    audio_quality_result
                    .duration_seconds
                ),
                expected_single_speaker=(
                    validated_request
                    .expected_single_speaker
                ),
                speaker_status=(
                    validated_request
                    .speaker_status
                ),
            )

        final_warnings = _normalize_messages(
            combined_warnings,
            selected_audio_result.warnings,
            feature_result.warnings,
            validation_result.warnings,
        )

        final_limitations = (
            _normalize_messages(
                combined_limitations,
                selected_audio_result.limitations,
                feature_result.limitations,
                validation_result.limitations,
            )
        )

        # Any limited upstream stage keeps Agent 4 limited,
        # even if final evidence validation otherwise succeeds.
        if (
            validation_result.status
            == "success"
            and (
                audio_quality_result.status
                == "limited"
                or vad_result.status
                == "limited"
                or feature_result.status
                == "limited"
            )
        ):
            final_status = "limited"

            final_limitations = (
                _normalize_messages(
                    final_limitations,
                    [
                        (
                            "At least one Agent 4 "
                            "processing stage completed "
                            "with reduced reliability."
                        )
                    ],
                )
            )

        else:
            final_status = (
                validation_result.status
            )

        if final_status in {
            "insufficient_evidence",
            "review_required",
        }:
            return AcousticAnalysisResult(
                status=final_status,
                request_id=request_id,
                total_audio_seconds=(
                    audio_quality_result
                    .duration_seconds
                ),
                usable_speech_seconds=(
                    vad_result
                    .usable_speech_seconds
                ),
                speech_ratio=(
                    vad_result.speech_ratio
                ),
                audio_quality_score=(
                    audio_quality_result
                    .quality_score
                ),
                expected_single_speaker=(
                    validated_request
                    .expected_single_speaker
                ),
                speaker_status=(
                    validated_request
                    .speaker_status
                ),
                selected_segments=(
                    selected_segments
                ),
                selected_segment_ids=(
                    vad_result
                    .selected_segment_ids
                ),
                selected_audio_path=(
                    selected_audio_result
                    .selected_audio_path
                ),
                feature_schema_version=(
                    feature_result
                    .feature_schema_version
                ),
                feature_names=(
                    feature_result.feature_names
                ),
                feature_values=(
                    feature_result.feature_values
                ),
                feature_artifact_path=(
                    feature_result
                    .feature_artifact_path
                ),
                feature_metadata_path=(
                    feature_result
                    .feature_metadata_path
                ),
                acoustic_evidence=[],
                reliability_score=(
                    validation_result
                    .reliability_score
                ),
                warnings=final_warnings,
                limitations=final_limitations,
                error=None,
            )

        result = AcousticAnalysisResult(
            status=final_status,
            request_id=request_id,
            total_audio_seconds=(
                audio_quality_result
                .duration_seconds
            ),
            usable_speech_seconds=(
                vad_result.usable_speech_seconds
            ),
            speech_ratio=(
                vad_result.speech_ratio
            ),
            audio_quality_score=(
                audio_quality_result
                .quality_score
            ),
            expected_single_speaker=(
                validated_request
                .expected_single_speaker
            ),
            speaker_status=(
                validated_request
                .speaker_status
            ),
            selected_segments=(
                selected_segments
            ),
            selected_segment_ids=(
                validation_result
                .validated_segment_ids
            ),
            selected_audio_path=(
                selected_audio_result
                .selected_audio_path
            ),
            feature_schema_version=(
                feature_result
                .feature_schema_version
            ),
            feature_names=(
                feature_result.feature_names
            ),
            feature_values=(
                feature_result.feature_values
            ),
            feature_artifact_path=(
                feature_result
                .feature_artifact_path
            ),
            feature_metadata_path=(
                feature_result
                .feature_metadata_path
            ),
            acoustic_evidence=(
                validation_result
                .acoustic_evidence
            ),
            reliability_score=(
                validation_result
                .reliability_score
            ),
            warnings=final_warnings,
            limitations=final_limitations,
            error=None,
        )

        logger.info(
            "Acoustic Analysis Agent completed: "
            "status=%s, quality=%.4f, "
            "usable_speech=%.3f, reliability=%.4f, "
            "features=%s, evidence_groups=%s, "
            "selected_audio=%s",
            result.status,
            result.audio_quality_score,
            result.usable_speech_seconds,
            result.reliability_score,
            len(result.feature_names),
            len(result.acoustic_evidence),
            result.selected_audio_path,
        )

        return result

    except ValidationError as exc:
        return _create_unexpected_failure(
            request_id=request_id,
            message=(
                "Agent 4 produced an invalid structured "
                f"result: {exc}"
            ),
            total_audio_seconds=(
                validated_request
                .audio_duration_seconds
            ),
            expected_single_speaker=(
                validated_request
                .expected_single_speaker
            ),
            speaker_status=(
                validated_request
                .speaker_status
            ),
        )

    except Exception as exc:
        logger.exception(
            "Unexpected Acoustic Analysis Agent failure"
        )

        return _create_unexpected_failure(
            request_id=request_id,
            message=(
                "Unexpected Acoustic Analysis Agent "
                f"failure: {exc}"
            ),
            total_audio_seconds=(
                validated_request
                .audio_duration_seconds
            ),
            expected_single_speaker=(
                validated_request
                .expected_single_speaker
            ),
            speaker_status=(
                validated_request
                .speaker_status
            ),
        )