import logging
import math
from typing import Any

import numpy as np
from pydantic import ValidationError

from config.settings import get_settings
from models.acoustic_models import (
    AcousticEvidence,
    AcousticEvidenceValidationRequest,
    AcousticEvidenceValidationResult,
    AcousticFeatureResult,
    AcousticSpeechSegment,
)
from models.error_models import (
    AcousticAnalysisErrorCode,
    create_acoustic_analysis_error,
)


logger = logging.getLogger(__name__)


COMPONENT_NAME = (
    "acoustic_evidence_validation_tool"
)


FEATURE_GROUP_PREFIXES: dict[
    str,
    tuple[str, ...],
] = {
    "mfcc": (
        "mfcc_",
        "mfcc_delta_",
        "mfcc_delta2_",
    ),
    "pitch": (
        "pitch_",
    ),
    "energy": (
        "energy_",
    ),
    "timing": (
        "timing_",
    ),
    "spectral": (
        "spectral_",
    ),
}


def _build_failure_result(
    *,
    feature_schema_version: str,
    error_code: AcousticAnalysisErrorCode,
    message: str,
    user_message: str,
    retryable: bool = False,
    details: dict[str, Any] | None = None,
) -> AcousticEvidenceValidationResult:
    """Create a controlled failed validation result."""

    error = create_acoustic_analysis_error(
        component=COMPONENT_NAME,
        error_code=error_code,
        message=message,
        user_message=user_message,
        retryable=retryable,
        details=details,
    )

    return AcousticEvidenceValidationResult(
        status="terminal_failure",
        validated_segment_ids=[],
        feature_schema_version=(
            feature_schema_version
        ),
        validated_feature_count=0,
        reliability_score=0.0,
        acoustic_evidence=[],
        warnings=[],
        limitations=[],
        error=error,
    )


def _normalize_messages(
    messages: list[str],
) -> list[str]:
    """Normalize and deduplicate text messages."""

    return list(
        dict.fromkeys(
            message.strip()
            for message in messages
            if message.strip()
        )
    )


def _validate_selected_segments(
    *,
    selected_segments: list[
        AcousticSpeechSegment
    ],
    audio_duration_seconds: float,
) -> tuple[
    list[str],
    list[str],
    list[str],
    bool,
]:
    """Validate selected segment IDs and timestamp boundaries."""

    warnings: list[str] = []
    limitations: list[str] = []

    selected_only = [
        segment
        for segment in selected_segments
        if segment.selected
    ]

    if not selected_only:
        limitations.append(
            "No selected speech segments were available "
            "for acoustic-evidence validation."
        )

        return (
            [],
            warnings,
            limitations,
            False,
        )

    segment_ids = [
        segment.segment_id
        for segment in selected_only
    ]

    if len(segment_ids) != len(
        set(segment_ids)
    ):
        limitations.append(
            "Selected acoustic segment IDs are not unique."
        )

        return (
            [],
            warnings,
            limitations,
            False,
        )

    ordered_segments = sorted(
        selected_only,
        key=lambda segment: (
            segment.start_seconds,
            segment.end_seconds,
        ),
    )

    ordered_segment_ids = [
        segment.segment_id
        for segment in ordered_segments
    ]

    if segment_ids != ordered_segment_ids:
        warnings.append(
            "Selected acoustic segments were not supplied "
            "in chronological order."
        )

    segment_consistent = True
    previous_end_seconds: float | None = None

    for segment in ordered_segments:
        if segment.start_seconds < 0.0:
            limitations.append(
                f"Segment '{segment.segment_id}' starts "
                "before the beginning of the audio."
            )

            segment_consistent = False

        if (
            segment.end_seconds
            > audio_duration_seconds + 0.05
        ):
            limitations.append(
                f"Segment '{segment.segment_id}' extends "
                "beyond the audio duration."
            )

            segment_consistent = False

        if (
            segment.end_seconds
            <= segment.start_seconds
        ):
            limitations.append(
                f"Segment '{segment.segment_id}' has an "
                "invalid timestamp interval."
            )

            segment_consistent = False

        expected_duration = (
            segment.end_seconds
            - segment.start_seconds
        )

        if abs(
            segment.duration_seconds
            - expected_duration
        ) > 0.05:
            limitations.append(
                f"Segment '{segment.segment_id}' has an "
                "inconsistent duration."
            )

            segment_consistent = False

        if (
            previous_end_seconds is not None
            and segment.start_seconds
            < previous_end_seconds - 0.05
        ):
            limitations.append(
                f"Segment '{segment.segment_id}' overlaps "
                "a previously selected speech segment."
            )

            segment_consistent = False

        if previous_end_seconds is None:
            previous_end_seconds = (
                segment.end_seconds
            )
        else:
            previous_end_seconds = max(
                previous_end_seconds,
                segment.end_seconds,
            )

    validated_ids = (
        ordered_segment_ids
        if segment_consistent
        else []
    )

    return (
        validated_ids,
        _normalize_messages(warnings),
        _normalize_messages(limitations),
        segment_consistent,
    )


def _validate_feature_artifacts(
    feature_result: AcousticFeatureResult,
) -> tuple[
    list[str],
    list[str],
    bool,
]:
    """
    Validate the acoustic feature artifact and metadata files.

    The NPZ artifact is mandatory and must:
    - exist,
    - be a regular file,
    - use the .npz extension,
    - be non-empty,
    - be readable with pickle disabled,
    - contain all required arrays,
    - match the structured feature result.

    The JSON metadata file is optional. Problems with it produce
    warnings instead of invalidating an otherwise valid artifact.
    """

    warnings: list[str] = []
    limitations: list[str] = []

    artifact_path = (
        feature_result.feature_artifact_path
    )

    metadata_path = (
        feature_result.feature_metadata_path
    )

    if artifact_path is None:
        limitations.append(
            "The acoustic feature artifact path is missing."
        )

        return (
            warnings,
            limitations,
            False,
        )

    if not artifact_path.exists():
        limitations.append(
            "The acoustic feature artifact does not exist: "
            f"{artifact_path}"
        )

        return (
            warnings,
            limitations,
            False,
        )

    if not artifact_path.is_file():
        limitations.append(
            "The acoustic feature artifact path is not a "
            "file."
        )

        return (
            warnings,
            limitations,
            False,
        )

    if artifact_path.suffix.lower() != ".npz":
        limitations.append(
            "The acoustic feature artifact must use the "
            "NPZ format."
        )

        return (
            warnings,
            limitations,
            False,
        )

    try:
        artifact_size_bytes = (
            artifact_path.stat().st_size
        )

    except OSError as exc:
        limitations.append(
            "The acoustic feature artifact could not be "
            f"inspected: {exc}"
        )

        return (
            warnings,
            limitations,
            False,
        )

    if artifact_size_bytes <= 0:
        limitations.append(
            "The acoustic feature artifact is empty."
        )

        return (
            warnings,
            limitations,
            False,
        )

    required_artifact_keys = {
        "feature_names",
        "feature_values",
        "selected_segment_ids",
        "feature_schema_version",
        "sample_rate_hz",
    }

    try:
        with np.load(
            artifact_path,
            allow_pickle=False,
        ) as artifact_data:
            available_keys = set(
                artifact_data.files
            )

            missing_keys = (
                required_artifact_keys
                - available_keys
            )

            if missing_keys:
                limitations.append(
                    "The acoustic feature artifact is "
                    "missing required arrays: "
                    f"{sorted(missing_keys)}"
                )

                return (
                    warnings,
                    limitations,
                    False,
                )

            artifact_feature_names = (
                np.asarray(
                    artifact_data[
                        "feature_names"
                    ]
                )
                .astype(str)
                .reshape(-1)
                .tolist()
            )

            artifact_feature_values = (
                np.asarray(
                    artifact_data[
                        "feature_values"
                    ],
                    dtype=np.float64,
                )
                .reshape(-1)
            )

            artifact_segment_ids = (
                np.asarray(
                    artifact_data[
                        "selected_segment_ids"
                    ]
                )
                .astype(str)
                .reshape(-1)
                .tolist()
            )

            artifact_schema_values = (
                np.asarray(
                    artifact_data[
                        "feature_schema_version"
                    ]
                )
                .astype(str)
                .reshape(-1)
                .tolist()
            )

            artifact_sample_rates = (
                np.asarray(
                    artifact_data[
                        "sample_rate_hz"
                    ]
                )
                .reshape(-1)
            )

    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
    ) as exc:
        limitations.append(
            "The acoustic feature artifact could not be "
            f"loaded as a valid NPZ file: {exc}"
        )

        return (
            warnings,
            limitations,
            False,
        )

    if not artifact_feature_names:
        limitations.append(
            "The acoustic feature artifact contains no "
            "feature names."
        )

        return (
            warnings,
            limitations,
            False,
        )

    if artifact_feature_values.size <= 0:
        limitations.append(
            "The acoustic feature artifact contains no "
            "feature values."
        )

        return (
            warnings,
            limitations,
            False,
        )

    if (
        len(artifact_feature_names)
        != artifact_feature_values.size
    ):
        limitations.append(
            "The feature-name and feature-value arrays "
            "inside the NPZ artifact have different "
            "lengths."
        )

        return (
            warnings,
            limitations,
            False,
        )

    if len(artifact_feature_names) != len(
        set(artifact_feature_names)
    ):
        limitations.append(
            "The NPZ artifact contains duplicate feature "
            "names."
        )

        return (
            warnings,
            limitations,
            False,
        )

    if not np.all(
        np.isfinite(
            artifact_feature_values
        )
    ):
        limitations.append(
            "The NPZ artifact contains non-finite "
            "feature values."
        )

        return (
            warnings,
            limitations,
            False,
        )

    if not artifact_segment_ids:
        limitations.append(
            "The NPZ artifact contains no selected "
            "segment IDs."
        )

        return (
            warnings,
            limitations,
            False,
        )

    if len(artifact_segment_ids) != len(
        set(artifact_segment_ids)
    ):
        limitations.append(
            "The NPZ artifact contains duplicate selected "
            "segment IDs."
        )

        return (
            warnings,
            limitations,
            False,
        )

    if len(artifact_schema_values) != 1:
        limitations.append(
            "The NPZ artifact must contain exactly one "
            "feature schema version."
        )

        return (
            warnings,
            limitations,
            False,
        )

    artifact_schema_version = (
        artifact_schema_values[0].strip()
    )

    if not artifact_schema_version:
        limitations.append(
            "The feature schema version stored in the "
            "NPZ artifact is empty."
        )

        return (
            warnings,
            limitations,
            False,
        )

    if artifact_sample_rates.size != 1:
        limitations.append(
            "The NPZ artifact must contain exactly one "
            "sample-rate value."
        )

        return (
            warnings,
            limitations,
            False,
        )

    try:
        sample_rate_value = float(
            artifact_sample_rates[0]
        )

    except (
        TypeError,
        ValueError,
        OverflowError,
    ):
        limitations.append(
            "The sample rate stored in the NPZ artifact "
            "is invalid."
        )

        return (
            warnings,
            limitations,
            False,
        )

    if (
        not np.isfinite(sample_rate_value)
        or not sample_rate_value.is_integer()
    ):
        limitations.append(
            "The sample rate stored in the NPZ artifact "
            "must be a finite integer."
        )

        return (
            warnings,
            limitations,
            False,
        )

    artifact_sample_rate_hz = int(
        sample_rate_value
    )

    if artifact_sample_rate_hz <= 0:
        limitations.append(
            "The sample rate stored in the NPZ artifact "
            "must be positive."
        )

        return (
            warnings,
            limitations,
            False,
        )

    if (
        artifact_feature_names
        != feature_result.feature_names
    ):
        limitations.append(
            "The feature names stored in the NPZ artifact "
            "do not match the structured feature result."
        )

        return (
            warnings,
            limitations,
            False,
        )

    try:
        result_feature_values = np.asarray(
            feature_result.feature_values,
            dtype=np.float64,
        ).reshape(-1)

    except (
        TypeError,
        ValueError,
    ) as exc:
        limitations.append(
            "The structured feature values could not be "
            f"converted to a numeric array: {exc}"
        )

        return (
            warnings,
            limitations,
            False,
        )

    if not np.all(
        np.isfinite(
            result_feature_values
        )
    ):
        limitations.append(
            "The structured feature result contains "
            "non-finite feature values."
        )

        return (
            warnings,
            limitations,
            False,
        )

    if (
        artifact_feature_values.shape
        != result_feature_values.shape
    ):
        limitations.append(
            "The feature values stored in the NPZ artifact "
            "do not match the structured feature-result "
            "shape."
        )

        return (
            warnings,
            limitations,
            False,
        )

    if not np.allclose(
        artifact_feature_values,
        result_feature_values,
        rtol=1e-7,
        atol=1e-9,
    ):
        limitations.append(
            "The feature values stored in the NPZ artifact "
            "do not match the structured feature result."
        )

        return (
            warnings,
            limitations,
            False,
        )

    if (
        artifact_segment_ids
        != feature_result.selected_segment_ids
    ):
        limitations.append(
            "The selected segment IDs stored in the NPZ "
            "artifact do not match the structured feature "
            "result."
        )

        return (
            warnings,
            limitations,
            False,
        )

    if (
        artifact_schema_version
        != feature_result.feature_schema_version
    ):
        limitations.append(
            "The feature schema version stored in the NPZ "
            "artifact does not match the structured "
            "feature result."
        )

        return (
            warnings,
            limitations,
            False,
        )

    if metadata_path is None:
        warnings.append(
            "The readable acoustic feature metadata path "
            "is missing."
        )

    elif not metadata_path.exists():
        warnings.append(
            "The readable acoustic feature metadata file "
            "does not exist."
        )

    elif not metadata_path.is_file():
        warnings.append(
            "The readable acoustic feature metadata path "
            "is not a file."
        )

    elif metadata_path.suffix.lower() != ".json":
        warnings.append(
            "The readable acoustic feature metadata file "
            "does not use the JSON format."
        )

    else:
        try:
            metadata_size_bytes = (
                metadata_path.stat().st_size
            )

        except OSError as exc:
            warnings.append(
                "The readable acoustic feature metadata "
                f"file could not be inspected: {exc}"
            )

        else:
            if metadata_size_bytes <= 0:
                warnings.append(
                    "The readable acoustic feature "
                    "metadata file is empty."
                )

    return (
        _normalize_messages(
            warnings
        ),
        _normalize_messages(
            limitations
        ),
        True,
    )

def _validate_feature_values(
    feature_result: AcousticFeatureResult,
) -> tuple[
    list[str],
    list[str],
    bool,
]:
    """Validate names, values, and feature counts."""

    warnings: list[str] = []
    limitations: list[str] = []

    feature_names = (
        feature_result.feature_names
    )

    feature_values = (
        feature_result.feature_values
    )

    feature_valid = True

    if not feature_names:
        limitations.append(
            "No acoustic feature names were supplied."
        )

        feature_valid = False

    if not feature_values:
        limitations.append(
            "No acoustic feature values were supplied."
        )

        feature_valid = False

    if len(feature_names) != len(
        feature_values
    ):
        limitations.append(
            "The acoustic feature-name and value counts "
            "do not match."
        )

        feature_valid = False

    if len(feature_names) != len(
        set(feature_names)
    ):
        limitations.append(
            "The acoustic feature names are not unique."
        )

        feature_valid = False

    if (
        feature_result.feature_count
        != len(feature_names)
    ):
        limitations.append(
            "The declared feature count does not match "
            "the feature vector."
        )

        feature_valid = False

    if (
        feature_result.valid_feature_count
        + feature_result.missing_feature_count
        != feature_result.feature_count
    ):
        limitations.append(
            "The valid and missing feature counts do not "
            "equal the declared feature count."
        )

        feature_valid = False

    non_finite_names: list[str] = []

    for feature_name, feature_value in zip(
        feature_names,
        feature_values,
    ):
        if isinstance(feature_value, bool):
            non_finite_names.append(
                feature_name
            )

            continue

        if not isinstance(
            feature_value,
            (int, float, np.number),
        ):
            non_finite_names.append(
                feature_name
            )

            continue

        if not math.isfinite(
            float(feature_value)
        ):
            non_finite_names.append(
                feature_name
            )

    if non_finite_names:
        limitations.append(
            "The acoustic feature vector contains invalid "
            "or non-finite values: "
            f"{non_finite_names[:10]}"
        )

        feature_valid = False

    if feature_result.missing_feature_count > 0:
        warnings.append(
            f"{feature_result.missing_feature_count} "
            "acoustic feature value(s) are marked missing."
        )

    return (
        _normalize_messages(warnings),
        _normalize_messages(limitations),
        feature_valid,
    )


def _validate_feature_schema(
    *,
    feature_result: AcousticFeatureResult,
    expected_schema_version: str,
    expected_feature_names: list[str],
) -> tuple[
    list[str],
    list[str],
    bool,
]:
    """Validate schema version, groups, and feature order."""

    warnings: list[str] = []
    limitations: list[str] = []

    schema_valid = True

    if (
        feature_result.feature_schema_version
        != expected_schema_version
    ):
        limitations.append(
            "The acoustic feature schema version does not "
            "match the expected classifier schema."
        )

        schema_valid = False

    if expected_feature_names:
        if (
            feature_result.feature_names
            != expected_feature_names
        ):
            limitations.append(
                "The acoustic feature names or ordering "
                "do not match the expected classifier "
                "schema."
            )

            schema_valid = False

    else:
        warnings.append(
            "No fixed classifier feature-name schema was "
            "provided. Validation used the schema version "
            "and feature-group checks."
        )

    for group_name, prefixes in (
        FEATURE_GROUP_PREFIXES.items()
    ):
        group_present = any(
            feature_name.startswith(
                prefixes
            )
            for feature_name
            in feature_result.feature_names
        )

        if not group_present:
            limitations.append(
                f"The required '{group_name}' feature "
                "group is missing."
            )

            schema_valid = False

    declared_groups = set(
        feature_result.feature_group_names
    )

    required_groups = set(
        FEATURE_GROUP_PREFIXES
    )

    missing_declared_groups = (
        required_groups
        - declared_groups
    )

    if missing_declared_groups:
        limitations.append(
            "The acoustic feature result does not declare "
            "all required feature groups: "
            f"{sorted(missing_declared_groups)}"
        )

        schema_valid = False

    return (
        _normalize_messages(warnings),
        _normalize_messages(limitations),
        schema_valid,
    )


def _calculate_usable_speech_score(
    *,
    usable_speech_seconds: float,
    minimum_usable_speech_seconds: float,
    target_usable_speech_seconds: float,
) -> float:
    """Calculate usable-speech sufficiency from zero to one."""

    if (
        usable_speech_seconds
        < minimum_usable_speech_seconds
    ):
        return max(
            0.0,
            min(
                0.49,
                (
                    usable_speech_seconds
                    / minimum_usable_speech_seconds
                    * 0.49
                ),
            ),
        )

    if (
        target_usable_speech_seconds
        <= minimum_usable_speech_seconds
    ):
        return 1.0

    if (
        usable_speech_seconds
        >= target_usable_speech_seconds
    ):
        return 1.0

    progress = (
        (
            usable_speech_seconds
            - minimum_usable_speech_seconds
        )
        / (
            target_usable_speech_seconds
            - minimum_usable_speech_seconds
        )
    )

    return (
        0.50
        + progress * 0.50
    )


def _calculate_feature_completeness_score(
    feature_result: AcousticFeatureResult,
) -> float:
    """Calculate finite feature-vector completeness."""

    if feature_result.feature_count <= 0:
        return 0.0

    return max(
        0.0,
        min(
            1.0,
            (
                feature_result
                .valid_feature_count
                / feature_result.feature_count
            ),
        ),
    )


def _calculate_segment_consistency_score(
    *,
    segment_consistent: bool,
    selected_segment_count: int,
) -> float:
    """Calculate deterministic segment consistency."""

    if (
        not segment_consistent
        or selected_segment_count <= 0
    ):
        return 0.0

    if selected_segment_count == 1:
        return 0.70

    if selected_segment_count == 2:
        return 0.85

    return 1.0


def _calculate_reliability_score(
    *,
    usable_speech_score: float,
    audio_quality_score: float,
    feature_completeness_score: float,
    segment_consistency_score: float,
    speaker_status: str,
    pitch_available: bool,
) -> float:
    """Calculate deterministic acoustic reliability."""

    reliability_score = (
        usable_speech_score * 0.35
        + audio_quality_score * 0.30
        + feature_completeness_score * 0.20
        + segment_consistency_score * 0.15
    )

    if speaker_status == "uncertain":
        reliability_score *= 0.75

    if not pitch_available:
        reliability_score *= 0.90

    return round(
        max(
            0.0,
            min(
                1.0,
                reliability_score,
            ),
        ),
        4,
    )


def _pitch_is_available(
    feature_result: AcousticFeatureResult,
) -> bool:
    """Read the explicit pitch-availability feature."""

    feature_map = dict(
        zip(
            feature_result.feature_names,
            feature_result.feature_values,
            strict=True,
        )
    )

    pitch_available_value = feature_map.get(
        "pitch_available",
        0.0,
    )

    return bool(
        math.isfinite(
            float(pitch_available_value)
        )
        and float(pitch_available_value) >= 0.5
    )


def _features_for_group(
    *,
    feature_names: list[str],
    group_name: str,
) -> list:
    """Return feature names belonging to one group."""

    prefixes = FEATURE_GROUP_PREFIXES[
        group_name
    ]

    return [
        feature_name
        for feature_name in feature_names
        if feature_name.startswith(
            prefixes
        )
    ]


def _build_acoustic_evidence(
    *,
    feature_result: AcousticFeatureResult,
    validated_segment_ids: list[str],
    reliability_score: float,
    audio_quality_score: float,
    warnings: list[str],
    limitations: list[str],
) -> list:
    """Build one evidence record per feature group."""

    warning_text = " ".join(
        warnings
    ).lower()

    noise_affected = bool(
        audio_quality_score < 0.70
        or any(
            keyword in warning_text
            for keyword in (
                "clipping",
                "signal level",
                "noise",
            )
        )
    )

    evidence_items: list[
        AcousticEvidence
    ] = []

    pitch_available = _pitch_is_available(
        feature_result
    )

    for evidence_index, group_name in enumerate(
        FEATURE_GROUP_PREFIXES,
        start=1,
    ):
        group_feature_names = (
            _features_for_group(
                feature_names=(
                    feature_result.feature_names
                ),
                group_name=group_name,
            )
        )

        if not group_feature_names:
            continue

        group_limitations = list(
            limitations
        )

        group_reliability = (
            reliability_score
        )

        if (
            group_name == "pitch"
            and not pitch_available
        ):
            group_reliability = 0.0

            group_limitations.append(
                "Pitch evidence is unavailable."
            )

        evidence_items.append(
            AcousticEvidence(
                evidence_id=(
                    "acoustic_evidence_"
                    f"{evidence_index}"
                ),
                evidence_type=group_name,
                segment_ids=list(
                    validated_segment_ids
                ),
                feature_names=(
                    group_feature_names
                ),
                reliability=round(
                    group_reliability,
                    4,
                ),
                noise_affected=(
                    noise_affected
                ),
                limitations=(
                    _normalize_messages(
                        group_limitations
                    )
                ),
            )
        )

    return evidence_items


def validate_acoustic_evidence(
    request: AcousticEvidenceValidationRequest,
) -> AcousticEvidenceValidationResult:
    """Validate Agent 4 acoustic evidence deterministically."""

    logger.info(
        "Acoustic Evidence Validation Tool started"
    )

    settings = get_settings()

    try:
        validated_request = (
            AcousticEvidenceValidationRequest
            .model_validate(request)
        )

    except ValidationError as exc:
        schema_version = getattr(
            request,
            "expected_feature_schema_version",
            settings.acoustic_feature_schema_version,
        )

        return _build_failure_result(
            feature_schema_version=str(
                schema_version
            ),
            error_code=(
                AcousticAnalysisErrorCode
                .INVALID_REQUEST
            ),
            message=(
                "The acoustic-evidence validation request "
                f"failed Pydantic validation: {exc}"
            ),
            user_message=(
                "The acoustic-evidence validation request "
                "is invalid."
            ),
            retryable=False,
            details={
                "validation_error": str(exc),
            },
        )

    feature_result = (
        validated_request.feature_result
    )

    if feature_result.status not in {
        "success",
        "limited",
    }:
        return _build_failure_result(
            feature_schema_version=(
                validated_request
                .expected_feature_schema_version
            ),
            error_code=(
                AcousticAnalysisErrorCode
                .FEATURE_VALIDATION_FAILED
            ),
            message=(
                "The Acoustic Feature Tool did not return "
                "a usable feature result."
            ),
            user_message=(
                "No usable acoustic features were "
                "available for validation."
            ),
            retryable=False,
            details={
                "feature_status": (
                    feature_result.status
                ),
            },
        )

    warnings = list(
        feature_result.warnings
    )

    limitations = list(
        feature_result.limitations
    )

    (
        validated_segment_ids,
        segment_warnings,
        segment_limitations,
        segment_consistent,
    ) = _validate_selected_segments(
        selected_segments=(
            validated_request
            .selected_segments
        ),
        audio_duration_seconds=(
            validated_request
            .audio_duration_seconds
        ),
    )

    warnings.extend(segment_warnings)
    limitations.extend(segment_limitations)

    (
        artifact_warnings,
        artifact_limitations,
        artifacts_valid,
    ) = _validate_feature_artifacts(
        feature_result
    )

    warnings.extend(artifact_warnings)
    limitations.extend(artifact_limitations)

    (
        value_warnings,
        value_limitations,
        feature_values_valid,
    ) = _validate_feature_values(
        feature_result
    )

    warnings.extend(value_warnings)
    limitations.extend(value_limitations)

    (
        schema_warnings,
        schema_limitations,
        schema_valid,
    ) = _validate_feature_schema(
        feature_result=feature_result,
        expected_schema_version=(
            validated_request
            .expected_feature_schema_version
        ),
        expected_feature_names=(
            validated_request
            .expected_feature_names
        ),
    )

    warnings.extend(schema_warnings)
    limitations.extend(schema_limitations)

    feature_segment_ids_match = (
        feature_result.selected_segment_ids
        == validated_segment_ids
    )

    if not feature_segment_ids_match:
        limitations.append(
            "The feature-result segment IDs do not match "
            "the validated speech-segment IDs."
        )

    usable_speech_score = (
        _calculate_usable_speech_score(
            usable_speech_seconds=(
                validated_request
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
        )
    )

    feature_completeness_score = (
        _calculate_feature_completeness_score(
            feature_result
        )
    )

    segment_consistency_score = (
        _calculate_segment_consistency_score(
            segment_consistent=(
                segment_consistent
                and feature_segment_ids_match
            ),
            selected_segment_count=len(
                validated_segment_ids
            ),
        )
    )

    pitch_available = _pitch_is_available(
        feature_result
    )

    reliability_score = (
        _calculate_reliability_score(
            usable_speech_score=(
                usable_speech_score
            ),
            audio_quality_score=(
                validated_request
                .audio_quality_score
            ),
            feature_completeness_score=(
                feature_completeness_score
            ),
            segment_consistency_score=(
                segment_consistency_score
            ),
            speaker_status=(
                validated_request.speaker_status
            ),
            pitch_available=(
                pitch_available
            ),
        )
    )

    if (
        validated_request.expected_single_speaker
        and validated_request.speaker_status
        == "multiple_speakers"
    ):
        status = "review_required"

        limitations.append(
            "Multiple speakers were identified, but "
            "speaker-separated acoustic analysis is not "
            "supported in the current version."
        )

    elif (
        validated_request.expected_single_speaker
        and validated_request.speaker_status
        == "uncertain"
    ):
        status = "review_required"

        limitations.append(
            "Single-speaker status could not be confirmed."
        )

    elif (
        validated_request.usable_speech_seconds
        < validated_request
        .minimum_usable_speech_seconds
    ):
        status = "insufficient_evidence"

        limitations.append(
            "Usable speech is below the minimum required "
            "for acoustic classification."
        )

    elif not validated_segment_ids:
        status = "insufficient_evidence"

    elif (
        not artifacts_valid
        or not feature_values_valid
        or not schema_valid
        or not feature_segment_ids_match
    ):
        status = "terminal_failure"

    elif (
        reliability_score
        < settings.minimum_acoustic_reliability
    ):
        status = "insufficient_evidence"

        limitations.append(
            "The acoustic-evidence reliability is below "
            "the configured minimum."
        )

    elif (
        reliability_score
        < settings.strong_acoustic_reliability
        or feature_result.status == "limited"
        or not pitch_available
    ):
        status = "limited"

        limitations.append(
            "The acoustic evidence is usable with reduced "
            "reliability."
        )

    else:
        status = "success"

    warnings = _normalize_messages(
        warnings
    )

    limitations = _normalize_messages(
        limitations
    )

    if status == "terminal_failure":
        return _build_failure_result(
            feature_schema_version=(
                validated_request
                .expected_feature_schema_version
            ),
            error_code=(
                AcousticAnalysisErrorCode
                .FEATURE_VALIDATION_FAILED
            ),
            message=(
                "Acoustic evidence failed deterministic "
                f"validation: {limitations}"
            ),
            user_message=(
                "The extracted acoustic evidence could "
                "not be validated."
            ),
            retryable=False,
            details={
                "artifacts_valid": artifacts_valid,
                "feature_values_valid": (
                    feature_values_valid
                ),
                "schema_valid": schema_valid,
                "segment_consistent": (
                    segment_consistent
                ),
                "feature_segment_ids_match": (
                    feature_segment_ids_match
                ),
                "limitations": limitations,
            },
        )

    acoustic_evidence: list[
        AcousticEvidence
    ] = []

    if status in {
        "success",
        "limited",
    }:
        acoustic_evidence = (
            _build_acoustic_evidence(
                feature_result=feature_result,
                validated_segment_ids=(
                    validated_segment_ids
                ),
                reliability_score=(
                    reliability_score
                ),
                audio_quality_score=(
                    validated_request
                    .audio_quality_score
                ),
                warnings=warnings,
                limitations=limitations,
            )
        )

        if not acoustic_evidence:
            return _build_failure_result(
                feature_schema_version=(
                    validated_request
                    .expected_feature_schema_version
                ),
                error_code=(
                    AcousticAnalysisErrorCode
                    .INSUFFICIENT_ACOUSTIC_EVIDENCE
                ),
                message=(
                    "No acoustic evidence groups could be "
                    "constructed from the validated "
                    "feature vector."
                ),
                user_message=(
                    "No usable acoustic evidence could be "
                    "prepared."
                ),
                retryable=False,
            )

    result = AcousticEvidenceValidationResult(
        status=status,
        validated_segment_ids=(
            validated_segment_ids
            if status
            in {
                "success",
                "limited",
            }
            else []
        ),
        feature_schema_version=(
            validated_request
            .expected_feature_schema_version
        ),
        validated_feature_count=(
            feature_result.feature_count
            if status
            in {
                "success",
                "limited",
            }
            else 0
        ),
        reliability_score=(
            reliability_score
        ),
        acoustic_evidence=(
            acoustic_evidence
        ),
        warnings=warnings,
        limitations=limitations,
        error=None,
    )

    logger.info(
        "Acoustic Evidence Validation Tool completed: "
        "status=%s, reliability=%.4f, segments=%s, "
        "features=%s, evidence_groups=%s",
        result.status,
        result.reliability_score,
        len(result.validated_segment_ids),
        result.validated_feature_count,
        len(result.acoustic_evidence),
    )

    return result