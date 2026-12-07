from pathlib import Path
from typing import Literal,Any

import numpy as np
import pytest

from models.acoustic_models import (
    AcousticEvidenceValidationRequest,
    AcousticFeatureResult,
    AcousticSpeechSegment,
)
from tools.acoustic.acoustic_evidence_validation_tool import (
    _calculate_feature_completeness_score,
    _calculate_reliability_score,
    _calculate_segment_consistency_score,
    _calculate_usable_speech_score,
    _features_for_group,
    _pitch_is_available,
    _validate_feature_artifacts,
    _validate_feature_schema,
    _validate_feature_values,
    _validate_selected_segments,
    validate_acoustic_evidence,
)


FEATURE_SCHEMA_VERSION = "acoustic_features_v1"
SAMPLE_RATE_HZ = 16_000
AUDIO_DURATION_SECONDS = 120.0


def _create_selected_segments(
) -> list[AcousticSpeechSegment]:
    """Create valid, selected, non-overlapping segments."""

    return [
        AcousticSpeechSegment(
            segment_id="acoustic_segment_1",
            start_seconds=1.0,
            end_seconds=11.0,
            duration_seconds=10.0,
            speech_probability=None,
            selected=True,
            rejection_reasons=[],
        ),
        AcousticSpeechSegment(
            segment_id="acoustic_segment_2",
            start_seconds=20.0,
            end_seconds=30.0,
            duration_seconds=10.0,
            speech_probability=None,
            selected=True,
            rejection_reasons=[],
        ),
        AcousticSpeechSegment(
            segment_id="acoustic_segment_3",
            start_seconds=40.0,
            end_seconds=50.0,
            duration_seconds=10.0,
            speech_probability=None,
            selected=True,
            rejection_reasons=[],
        ),
    ]


def _create_feature_map(
    *,
    pitch_available: float = 1.0,
) -> dict[str, float]:
    """Create features for every required acoustic group."""

    return {
        "mfcc_01_mean": 1.25,
        "mfcc_delta_01_mean": 0.15,
        "mfcc_delta2_01_mean": 0.05,
        "pitch_f0_hz_mean": (
            210.0
            if pitch_available >= 0.5
            else 0.0
        ),
        "pitch_available": pitch_available,
        "energy_rms_mean": 0.20,
        "timing_usable_speech_seconds": 30.0,
        "spectral_centroid_hz_mean": 1800.0,
    }


def _write_feature_artifacts(
    *,
    output_directory: Path,
    feature_names: list[str],
    feature_values: list[float],
    selected_segment_ids: list[str],
    feature_schema_version: str = (
        FEATURE_SCHEMA_VERSION
    ),
    sample_rate_hz: int = SAMPLE_RATE_HZ,
) -> tuple[Path, Path]:
    """Write valid NPZ and JSON feature artifacts."""

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    artifact_path = (
        output_directory
        / "acoustic_features.npz"
    )

    metadata_path = (
        output_directory
        / "acoustic_features.json"
    )

    np.savez_compressed(
        artifact_path,
        feature_names=np.asarray(
            feature_names,
            dtype=np.str_,
        ),
        feature_values=np.asarray(
            feature_values,
            dtype=np.float64,
        ),
        selected_segment_ids=np.asarray(
            selected_segment_ids,
            dtype=np.str_,
        ),
        feature_schema_version=np.asarray(
            [feature_schema_version],
            dtype=np.str_,
        ),
        sample_rate_hz=np.asarray(
            [sample_rate_hz],
            dtype=np.int64,
        ),
    )

    metadata_path.write_text(
        "{}",
        encoding="utf-8",
    )

    return (
        artifact_path,
        metadata_path,
    )


def _create_feature_result(
    *,
    tmp_path: Path,
    status: Literal[
        "success",
        "limited",
    ] = "success",
    pitch_available: float = 1.0,
    feature_map: (
        dict[str, float] | None
    ) = None,
    selected_segment_ids: (
        list[str] | None
    ) = None,
    feature_schema_version: str = (
        FEATURE_SCHEMA_VERSION
    ),
    create_artifacts: bool = True,
    declared_groups: (
        list[str] | None
    ) = None,
    limitations: list[str] | None = None,
    warnings: list[str] | None = None,
) -> AcousticFeatureResult:
    """Create a configurable usable Acoustic Feature result."""

    resolved_feature_map = (
        feature_map
        if feature_map is not None
        else _create_feature_map(
            pitch_available=(
                pitch_available
            )
        )
    )

    feature_names = list(
        resolved_feature_map
    )

    feature_values = [
        float(
            resolved_feature_map[
                feature_name
            ]
        )
        for feature_name in feature_names
    ]

    resolved_segment_ids = (
        selected_segment_ids
        if selected_segment_ids is not None
        else [
            "acoustic_segment_1",
            "acoustic_segment_2",
            "acoustic_segment_3",
        ]
    )

    artifact_directory = (
        tmp_path
        / "feature_artifacts"
    )

    if create_artifacts:
        (
            artifact_path,
            metadata_path,
        ) = _write_feature_artifacts(
            output_directory=(
                artifact_directory
            ),
            feature_names=feature_names,
            feature_values=feature_values,
            selected_segment_ids=(
                resolved_segment_ids
            ),
            feature_schema_version=(
                feature_schema_version
            ),
        )

    else:
        # A success/limited AcousticFeatureResult requires
        # a non-None artifact path. These paths deliberately
        # do not exist so the validation tool can test the
        # missing-artifact condition.
        artifact_path = (
            artifact_directory
            / "missing_features.npz"
        )

        metadata_path = (
            artifact_directory
            / "missing_features.json"
        )

    return AcousticFeatureResult(
        status=status,
        feature_schema_version=(
            feature_schema_version
        ),
        feature_names=feature_names,
        feature_values=feature_values,
        selected_segment_ids=(
            resolved_segment_ids
        ),
        feature_count=len(
            feature_names
        ),
        valid_feature_count=len(
            feature_names
        ),
        missing_feature_count=0,
        feature_artifact_path=(
            artifact_path
        ),
        feature_metadata_path=(
            metadata_path
        ),
        feature_group_names=(
            declared_groups
            if declared_groups is not None
            else [
                "mfcc",
                "pitch",
                "energy",
                "timing",
                "spectral",
            ]
        ),
        warnings=warnings or [],
        limitations=limitations or [],
        error=None,
    )


def _create_validation_request(
    *,
    tmp_path: Path,
    feature_result: (
        AcousticFeatureResult | None
    ) = None,
    selected_segments: (
        list[AcousticSpeechSegment] | None
    ) = None,
    **overrides: object,
) -> AcousticEvidenceValidationRequest:
    """Create a valid evidence-validation request."""

    resolved_feature_result = (
        feature_result
        if feature_result is not None
        else _create_feature_result(
            tmp_path=tmp_path
        )
    )

    request_data: dict[str, object] = {
        "audio_duration_seconds": (
            AUDIO_DURATION_SECONDS
        ),
        "usable_speech_seconds": 30.0,
        "minimum_usable_speech_seconds": 10.0,
        "target_usable_speech_seconds": 30.0,
        "audio_quality_score": 0.90,
        "speaker_status": "single_speaker",
        "expected_single_speaker": True,
        "selected_segments": (
            selected_segments
            if selected_segments is not None
            else _create_selected_segments()
        ),
        "feature_result": (
            resolved_feature_result
        ),
        "expected_feature_schema_version": (
            FEATURE_SCHEMA_VERSION
        ),
        "expected_feature_names": (
            resolved_feature_result
            .feature_names
        ),
    }

    request_data.update(
        overrides
    )

    return AcousticEvidenceValidationRequest(
        **request_data
    )


def test_valid_acoustic_evidence_returns_success(
    tmp_path: Path,
) -> None:
    """Complete valid acoustic evidence should succeed."""

    result = validate_acoustic_evidence(
        _create_validation_request(
            tmp_path=tmp_path
        )
    )

    assert result.status == "success"
    assert result.error is None

    assert result.validated_segment_ids == [
        "acoustic_segment_1",
        "acoustic_segment_2",
        "acoustic_segment_3",
    ]

    assert result.validated_feature_count == 8

    # 1.0 * 0.35 + 0.9 * 0.30
    # + 1.0 * 0.20 + 1.0 * 0.15 = 0.97.
    assert result.reliability_score == pytest.approx(
        0.97,
        abs=0.001,
    )

    assert len(
        result.acoustic_evidence
    ) == 5

    assert [
        evidence.evidence_type
        for evidence
        in result.acoustic_evidence
    ] == [
        "mfcc",
        "pitch",
        "energy",
        "timing",
        "spectral",
    ]

    assert all(
        evidence.reliability
        == pytest.approx(
            result.reliability_score
        )
        for evidence
        in result.acoustic_evidence
    )


def test_limited_feature_result_keeps_validation_limited(
    tmp_path: Path,
) -> None:
    """A limited feature result should remain limited."""

    feature_result = _create_feature_result(
        tmp_path=tmp_path,
        status="limited",
        limitations=[
            "Pitch extraction was limited."
        ],
    )

    result = validate_acoustic_evidence(
        _create_validation_request(
            tmp_path=tmp_path,
            feature_result=feature_result,
        )
    )

    assert result.status == "limited"
    assert result.error is None
    assert result.acoustic_evidence

    assert any(
        "reduced reliability"
        in limitation
        for limitation
        in result.limitations
    )


def test_unavailable_pitch_returns_limited(
    tmp_path: Path,
) -> None:
    """Missing pitch should reduce but not destroy evidence."""

    feature_result = _create_feature_result(
        tmp_path=tmp_path,
        status="limited",
        pitch_available=0.0,
        limitations=[
            "Pitch evidence is unavailable."
        ],
    )

    result = validate_acoustic_evidence(
        _create_validation_request(
            tmp_path=tmp_path,
            feature_result=feature_result,
        )
    )

    assert result.status == "limited"
    assert result.error is None

    pitch_evidence = next(
        evidence
        for evidence
        in result.acoustic_evidence
        if evidence.evidence_type == "pitch"
    )

    assert pitch_evidence.reliability == 0.0

    non_pitch_evidence = [
        evidence
        for evidence
        in result.acoustic_evidence
        if evidence.evidence_type
        != "pitch"
    ]

    assert all(
        evidence.reliability > 0.0
        for evidence
        in non_pitch_evidence
    )


def test_usable_speech_below_minimum_is_insufficient(
    tmp_path: Path,
) -> None:
    """Speech below the minimum should be insufficient."""

    result = validate_acoustic_evidence(
        _create_validation_request(
            tmp_path=tmp_path,
            usable_speech_seconds=5.0,
        )
    )

    assert (
        result.status
        == "insufficient_evidence"
    )

    assert result.error is None
    assert result.validated_segment_ids == []
    assert result.validated_feature_count == 0
    assert result.acoustic_evidence == []

    assert any(
        "below the minimum required"
        in limitation
        for limitation
        in result.limitations
    )


def test_multiple_speakers_require_review(
    tmp_path: Path,
) -> None:
    """Known multiple speakers should require review."""

    result = validate_acoustic_evidence(
        _create_validation_request(
            tmp_path=tmp_path,
            speaker_status=(
                "multiple_speakers"
            ),
        )
    )

    assert result.status == "review_required"
    assert result.error is None
    assert result.acoustic_evidence == []

    assert any(
        "Multiple speakers were identified"
        in limitation
        for limitation
        in result.limitations
    )


def test_uncertain_speaker_requires_review(
    tmp_path: Path,
) -> None:
    """Unconfirmed single-speaker status should require review."""

    result = validate_acoustic_evidence(
        _create_validation_request(
            tmp_path=tmp_path,
            speaker_status="uncertain",
        )
    )

    assert result.status == "review_required"
    assert result.error is None
    assert result.acoustic_evidence == []

    assert any(
        "Single-speaker status could not be confirmed"
        in limitation
        for limitation
        in result.limitations
    )


def test_uncertain_speaker_allowed_when_not_required(
    tmp_path: Path,
) -> None:
    """Uncertain status can continue under a relaxed policy."""

    result = validate_acoustic_evidence(
        _create_validation_request(
            tmp_path=tmp_path,
            expected_single_speaker=False,
            speaker_status="uncertain",
        )
    )

    assert result.status == "success"
    assert result.error is None

    # Base score 0.97, followed by uncertain-speaker
    # penalty: 0.97 * 0.75 = 0.7275.
    assert result.reliability_score == pytest.approx(
        0.7275,
        abs=0.001,
    )


def test_missing_feature_artifact_returns_terminal_failure(
    tmp_path: Path,
) -> None:
    """The NPZ feature artifact is mandatory."""

    feature_result = _create_feature_result(
        tmp_path=tmp_path,
        create_artifacts=False,
    )

    result = validate_acoustic_evidence(
        _create_validation_request(
            tmp_path=tmp_path,
            feature_result=feature_result,
        )
    )

    assert result.status == "terminal_failure"
    assert result.error is not None

    assert (
        result.error.error_code
        == "FEATURE_VALIDATION_FAILED"
    )

    assert (
        result.error.details[
            "artifacts_valid"
        ]
        is False
    )


def test_missing_optional_metadata_adds_warning(
    tmp_path: Path,
) -> None:
    """Missing JSON metadata should not invalidate the NPZ."""

    feature_result = _create_feature_result(
        tmp_path=tmp_path
    )

    assert (
        feature_result
        .feature_metadata_path
        is not None
    )

    feature_result.feature_metadata_path.unlink()

    result = validate_acoustic_evidence(
        _create_validation_request(
            tmp_path=tmp_path,
            feature_result=feature_result,
        )
    )

    assert result.status == "success"
    assert result.error is None

    assert any(
        "metadata file does not exist"
        in warning
        for warning
        in result.warnings
    )


def test_corrupt_npz_returns_terminal_failure(
    tmp_path: Path,
) -> None:
    """A corrupt NPZ should fail deterministic validation."""

    feature_result = _create_feature_result(
        tmp_path=tmp_path
    )

    assert (
        feature_result
        .feature_artifact_path
        is not None
    )

    feature_result.feature_artifact_path.write_bytes(
        b"This is not a valid NPZ file."
    )

    result = validate_acoustic_evidence(
        _create_validation_request(
            tmp_path=tmp_path,
            feature_result=feature_result,
        )
    )

    assert result.status == "terminal_failure"
    assert result.error is not None

    assert (
        result.error.error_code
        == "FEATURE_VALIDATION_FAILED"
    )

    assert (
        result.error.details[
            "artifacts_valid"
        ]
        is False
    )


def test_npz_missing_required_array_returns_terminal_failure(
    tmp_path: Path,
) -> None:
    """An incomplete NPZ should fail artifact validation."""

    feature_result = _create_feature_result(
        tmp_path=tmp_path
    )

    assert (
        feature_result
        .feature_artifact_path
        is not None
    )

    np.savez_compressed(
        feature_result.feature_artifact_path,
        feature_names=np.asarray(
            feature_result.feature_names,
            dtype=np.str_,
        ),
        feature_values=np.asarray(
            feature_result.feature_values,
            dtype=np.float64,
        ),
    )

    result = validate_acoustic_evidence(
        _create_validation_request(
            tmp_path=tmp_path,
            feature_result=feature_result,
        )
    )

    assert result.status == "terminal_failure"
    assert result.error is not None

    assert (
        result.error.details[
            "artifacts_valid"
        ]
        is False
    )


def test_npz_values_must_match_structured_result(
    tmp_path: Path,
) -> None:
    """Artifact values must match the Pydantic result."""

    feature_result = _create_feature_result(
        tmp_path=tmp_path
    )

    assert (
        feature_result
        .feature_artifact_path
        is not None
    )

    changed_values = np.asarray(
        feature_result.feature_values,
        dtype=np.float64,
    )

    changed_values[0] += 10.0

    np.savez_compressed(
        feature_result.feature_artifact_path,
        feature_names=np.asarray(
            feature_result.feature_names,
            dtype=np.str_,
        ),
        feature_values=changed_values,
        selected_segment_ids=np.asarray(
            feature_result.selected_segment_ids,
            dtype=np.str_,
        ),
        feature_schema_version=np.asarray(
            [FEATURE_SCHEMA_VERSION],
            dtype=np.str_,
        ),
        sample_rate_hz=np.asarray(
            [SAMPLE_RATE_HZ],
            dtype=np.int64,
        ),
    )

    result = validate_acoustic_evidence(
        _create_validation_request(
            tmp_path=tmp_path,
            feature_result=feature_result,
        )
    )

    assert result.status == "terminal_failure"
    assert result.error is not None

    assert (
        result.error.details[
            "artifacts_valid"
        ]
        is False
    )


def test_npz_feature_names_must_match_result(
    tmp_path: Path,
) -> None:
    """Artifact feature names must match the structured result."""

    feature_result = _create_feature_result(
        tmp_path=tmp_path
    )

    assert (
        feature_result
        .feature_artifact_path
        is not None
    )

    changed_names = list(
        feature_result.feature_names
    )

    changed_names[0] = (
        "changed_feature_name"
    )

    np.savez_compressed(
        feature_result.feature_artifact_path,
        feature_names=np.asarray(
            changed_names,
            dtype=np.str_,
        ),
        feature_values=np.asarray(
            feature_result.feature_values,
            dtype=np.float64,
        ),
        selected_segment_ids=np.asarray(
            feature_result.selected_segment_ids,
            dtype=np.str_,
        ),
        feature_schema_version=np.asarray(
            [FEATURE_SCHEMA_VERSION],
            dtype=np.str_,
        ),
        sample_rate_hz=np.asarray(
            [SAMPLE_RATE_HZ],
            dtype=np.int64,
        ),
    )

    result = validate_acoustic_evidence(
        _create_validation_request(
            tmp_path=tmp_path,
            feature_result=feature_result,
        )
    )

    assert result.status == "terminal_failure"
    assert result.error is not None

    assert (
        result.error.details[
            "artifacts_valid"
        ]
        is False
    )


def test_npz_segment_ids_must_match_result(
    tmp_path: Path,
) -> None:
    """Artifact segment IDs must match the structured result."""

    feature_result = _create_feature_result(
        tmp_path=tmp_path
    )

    assert (
        feature_result
        .feature_artifact_path
        is not None
    )

    np.savez_compressed(
        feature_result.feature_artifact_path,
        feature_names=np.asarray(
            feature_result.feature_names,
            dtype=np.str_,
        ),
        feature_values=np.asarray(
            feature_result.feature_values,
            dtype=np.float64,
        ),
        selected_segment_ids=np.asarray(
            [
                "wrong_segment_id",
            ],
            dtype=np.str_,
        ),
        feature_schema_version=np.asarray(
            [FEATURE_SCHEMA_VERSION],
            dtype=np.str_,
        ),
        sample_rate_hz=np.asarray(
            [SAMPLE_RATE_HZ],
            dtype=np.int64,
        ),
    )

    result = validate_acoustic_evidence(
        _create_validation_request(
            tmp_path=tmp_path,
            feature_result=feature_result,
        )
    )

    assert result.status == "terminal_failure"
    assert result.error is not None

    assert (
        result.error.details[
            "artifacts_valid"
        ]
        is False
    )


def test_feature_schema_version_mismatch_is_terminal(
    tmp_path: Path,
) -> None:
    """Feature schema version must match Agent 5's schema."""

    result = validate_acoustic_evidence(
        _create_validation_request(
            tmp_path=tmp_path,
            expected_feature_schema_version=(
                "acoustic_features_v2"
            ),
        )
    )

    assert result.status == "terminal_failure"
    assert result.error is not None

    assert (
        result.error.details[
            "schema_valid"
        ]
        is False
    )


def test_feature_order_mismatch_is_terminal(
    tmp_path: Path,
) -> None:
    """Feature names must match the expected order exactly."""

    feature_result = _create_feature_result(
        tmp_path=tmp_path
    )

    reversed_names = list(
        reversed(
            feature_result.feature_names
        )
    )

    result = validate_acoustic_evidence(
        _create_validation_request(
            tmp_path=tmp_path,
            feature_result=feature_result,
            expected_feature_names=reversed_names,
        )
    )

    assert result.status == "terminal_failure"
    assert result.error is not None

    assert (
        result.error.details[
            "schema_valid"
        ]
        is False
    )


def test_missing_feature_group_is_terminal(
    tmp_path: Path,
) -> None:
    """All required feature groups must exist."""

    incomplete_feature_map = {
        "mfcc_01_mean": 1.0,
        "pitch_f0_hz_mean": 200.0,
        "pitch_available": 1.0,
        "energy_rms_mean": 0.20,
        "timing_usable_speech_seconds": 30.0,
    }

    feature_result = _create_feature_result(
        tmp_path=tmp_path,
        feature_map=incomplete_feature_map,
    )

    result = validate_acoustic_evidence(
        _create_validation_request(
            tmp_path=tmp_path,
            feature_result=feature_result,
        )
    )

    assert result.status == "terminal_failure"
    assert result.error is not None

    assert any(
        "spectral"
        in limitation
        for limitation
        in result.error.details[
            "limitations"
        ]
    )


def test_missing_declared_group_is_terminal(
    tmp_path: Path,
) -> None:
    """Required feature groups must also be declared."""

    feature_result = _create_feature_result(
        tmp_path=tmp_path,
        declared_groups=[
            "mfcc",
            "pitch",
            "energy",
            "timing",
        ],
    )

    result = validate_acoustic_evidence(
        _create_validation_request(
            tmp_path=tmp_path,
            feature_result=feature_result,
        )
    )

    assert result.status == "terminal_failure"
    assert result.error is not None

    assert (
        result.error.details[
            "schema_valid"
        ]
        is False
    )


def test_feature_segment_ids_must_match(
    tmp_path: Path,
) -> None:
    """Feature segment IDs must match validated segments."""

    feature_result = _create_feature_result(
        tmp_path=tmp_path,
        selected_segment_ids=[
            "acoustic_segment_1",
            "acoustic_segment_2",
        ],
    )

    result = validate_acoustic_evidence(
        _create_validation_request(
            tmp_path=tmp_path,
            feature_result=feature_result,
        )
    )

    assert result.status == "terminal_failure"
    assert result.error is not None

    assert (
        result.error.details[
            "feature_segment_ids_match"
        ]
        is False
    )


def test_overlapping_segments_are_insufficient(
    tmp_path: Path,
) -> None:
    """Overlapping selected segments should not be accepted."""

    segments = [
        AcousticSpeechSegment(
            segment_id="acoustic_segment_1",
            start_seconds=1.0,
            end_seconds=11.0,
            duration_seconds=10.0,
            selected=True,
            rejection_reasons=[],
        ),
        AcousticSpeechSegment(
            segment_id="acoustic_segment_2",
            start_seconds=10.0,
            end_seconds=20.0,
            duration_seconds=10.0,
            selected=True,
            rejection_reasons=[],
        ),
    ]

    feature_result = _create_feature_result(
        tmp_path=tmp_path,
        selected_segment_ids=[
            "acoustic_segment_1",
            "acoustic_segment_2",
        ],
    )

    result = validate_acoustic_evidence(
        _create_validation_request(
            tmp_path=tmp_path,
            feature_result=feature_result,
            selected_segments=segments,
            usable_speech_seconds=20.0,
        )
    )

    assert (
        result.status
        == "insufficient_evidence"
    )

    assert result.error is None
    assert result.validated_segment_ids == []

    assert any(
        "overlaps"
        in limitation
        for limitation
        in result.limitations
    )


def test_segment_outside_audio_is_insufficient(
    tmp_path: Path,
) -> None:
    """A selected segment outside audio duration is invalid."""

    segments = [
        AcousticSpeechSegment(
            segment_id="acoustic_segment_1",
            start_seconds=115.0,
            end_seconds=125.0,
            duration_seconds=10.0,
            selected=True,
            rejection_reasons=[],
        ),
    ]

    feature_result = _create_feature_result(
        tmp_path=tmp_path,
        selected_segment_ids=[
            "acoustic_segment_1",
        ],
    )

    result = validate_acoustic_evidence(
        _create_validation_request(
            tmp_path=tmp_path,
            feature_result=feature_result,
            selected_segments=segments,
            usable_speech_seconds=10.0,
        )
    )

    assert (
        result.status
        == "insufficient_evidence"
    )

    assert result.error is None

    assert any(
        "beyond the audio duration"
        in limitation
        for limitation
        in result.limitations
    )


def test_segments_not_in_chronological_order_add_warning(
    tmp_path: Path,
) -> None:
    """Unordered valid segments should be sorted with a warning."""

    segments = list(
        reversed(
            _create_selected_segments()
        )
    )

    feature_result = _create_feature_result(
        tmp_path=tmp_path,
        selected_segment_ids=[
            "acoustic_segment_1",
            "acoustic_segment_2",
            "acoustic_segment_3",
        ],
    )

    result = validate_acoustic_evidence(
        _create_validation_request(
            tmp_path=tmp_path,
            feature_result=feature_result,
            selected_segments=segments,
        )
    )

    assert result.status == "success"

    assert any(
        "not supplied in chronological order"
        in warning
        for warning
        in result.warnings
    )


def test_low_audio_quality_marks_evidence_noise_affected(
    tmp_path: Path,
) -> None:
    """Low audio quality should mark evidence as noise affected."""

    result = validate_acoustic_evidence(
        _create_validation_request(
            tmp_path=tmp_path,
            audio_quality_score=0.40,
        )
    )

    # 0.35 + 0.12 + 0.20 + 0.15 = 0.82.
    assert result.status == "success"

    assert result.reliability_score == pytest.approx(
        0.82,
        abs=0.001,
    )

    assert all(
        evidence.noise_affected
        for evidence
        in result.acoustic_evidence
    )


def test_very_low_quality_reduces_reliability(
    tmp_path: Path,
) -> None:
    """Very low signal quality should reduce reliability."""

    result = validate_acoustic_evidence(
        _create_validation_request(
            tmp_path=tmp_path,
            audio_quality_score=0.0,
            usable_speech_seconds=10.0,
        )
    )

    assert result.status in {
        "limited",
        "insufficient_evidence",
    }

    assert (
        result.reliability_score
        < 0.70
    )


def test_no_expected_feature_names_adds_warning(
    tmp_path: Path,
) -> None:
    """Validation can run before Agent 5 fixes its schema."""

    result = validate_acoustic_evidence(
        _create_validation_request(
            tmp_path=tmp_path,
            expected_feature_names=[],
        )
    )

    assert result.status == "success"

    assert any(
        "No fixed classifier feature-name schema"
        in warning
        for warning
        in result.warnings
    )


def test_failed_feature_result_is_rejected(
    tmp_path: Path,
) -> None:
    """
    A malformed failed feature result must be rejected when the
    validation request is constructed.
    """

    usable_feature_result = (
        _create_feature_result(
            tmp_path=tmp_path
        )
    )

    # model_copy(update=...) bypasses immediate validation,
    # but the nested result is revalidated when the parent
    # AcousticEvidenceValidationRequest is constructed.
    broken_feature_result = (
        usable_feature_result.model_copy(
            update={
                "status": "terminal_failure",
                "error": None,
            }
        )
    )

    with pytest.raises(
        ValueError,
        match=(
            "Failed feature results must contain "
            "a structured error"
        ),
    ):
        _create_validation_request(
            tmp_path=tmp_path,
            feature_result=(
                broken_feature_result
            ),
        )


def test_validate_selected_segments_success() -> None:
    """The segment helper should accept valid intervals."""

    (
        validated_ids,
        warnings,
        limitations,
        segment_consistent,
    ) = _validate_selected_segments(
        selected_segments=(
            _create_selected_segments()
        ),
        audio_duration_seconds=(
            AUDIO_DURATION_SECONDS
        ),
    )

    assert validated_ids == [
        "acoustic_segment_1",
        "acoustic_segment_2",
        "acoustic_segment_3",
    ]

    assert warnings == []
    assert limitations == []
    assert segment_consistent is True


def test_validate_selected_segments_without_selection() -> None:
    """The segment helper should reject an empty selection."""

    (
        validated_ids,
        warnings,
        limitations,
        segment_consistent,
    ) = _validate_selected_segments(
        selected_segments=[],
        audio_duration_seconds=(
            AUDIO_DURATION_SECONDS
        ),
    )

    assert validated_ids == []
    assert warnings == []
    assert limitations
    assert segment_consistent is False


def test_validate_feature_artifacts_success(
    tmp_path: Path,
) -> None:
    """The artifact helper should accept matching NPZ data."""

    feature_result = _create_feature_result(
        tmp_path=tmp_path
    )

    (
        warnings,
        limitations,
        artifact_valid,
    ) = _validate_feature_artifacts(
        feature_result
    )

    assert artifact_valid is True
    assert warnings == []
    assert limitations == []


def test_validate_feature_values_success(
    tmp_path: Path,
) -> None:
    """The value helper should accept finite matched data."""

    feature_result = _create_feature_result(
        tmp_path=tmp_path
    )

    (
        warnings,
        limitations,
        feature_valid,
    ) = _validate_feature_values(
        feature_result
    )

    assert feature_valid is True
    assert warnings == []
    assert limitations == []


def test_validate_feature_schema_success(
    tmp_path: Path,
) -> None:
    """The schema helper should accept all required groups."""

    feature_result = _create_feature_result(
        tmp_path=tmp_path
    )

    (
        warnings,
        limitations,
        schema_valid,
    ) = _validate_feature_schema(
        feature_result=feature_result,
        expected_schema_version=(
            FEATURE_SCHEMA_VERSION
        ),
        expected_feature_names=(
            feature_result.feature_names
        ),
    )

    assert schema_valid is True
    assert warnings == []
    assert limitations == []


@pytest.mark.parametrize(
    (
        "usable_speech_seconds",
        "expected_score",
    ),
    [
        (
            0.0,
            0.0,
        ),
        (
            5.0,
            0.245,
        ),
        (
            10.0,
            0.50,
        ),
        (
            20.0,
            0.75,
        ),
        (
            30.0,
            1.0,
        ),
        (
            60.0,
            1.0,
        ),
    ],
)
def test_usable_speech_score(
    usable_speech_seconds: float,
    expected_score: float,
) -> None:
    """Speech sufficiency should follow configured thresholds."""

    result = _calculate_usable_speech_score(
        usable_speech_seconds=(
            usable_speech_seconds
        ),
        minimum_usable_speech_seconds=10.0,
        target_usable_speech_seconds=30.0,
    )

    assert result == pytest.approx(
        expected_score,
        abs=1e-6,
    )


@pytest.mark.parametrize(
    (
        "segment_count",
        "expected_score",
    ),
    [
        (
            0,
            0.0,
        ),
        (
            1,
            0.70,
        ),
        (
            2,
            0.85,
        ),
        (
            3,
            1.0,
        ),
    ],
)
def test_segment_consistency_score(
    segment_count: int,
    expected_score: float,
) -> None:
    """Segment count affects consistency scoring."""

    result = _calculate_segment_consistency_score(
        segment_consistent=(
            segment_count > 0
        ),
        selected_segment_count=(
            segment_count
        ),
    )

    assert result == pytest.approx(
        expected_score
    )


def test_inconsistent_segments_receive_zero_score() -> None:
    """Invalid segment structure should receive zero."""

    result = _calculate_segment_consistency_score(
        segment_consistent=False,
        selected_segment_count=3,
    )

    assert result == 0.0

def test_feature_completeness_score(
    tmp_path: Path,
) -> None:
    """Completeness should use valid versus total features."""

    feature_result = _create_feature_result(
        tmp_path=tmp_path
    )

    feature_count = (
        feature_result.feature_count
    )

    missing_feature_count = 2

    result_data = feature_result.model_dump()

    result_data.update(
        {
            "valid_feature_count": (
                feature_count
                - missing_feature_count
            ),
            "missing_feature_count": (
                missing_feature_count
            ),
        }
    )

    partially_complete_result = (
        AcousticFeatureResult.model_validate(
            result_data
        )
    )

    result = (
        _calculate_feature_completeness_score(
            partially_complete_result
        )
    )

    assert result == pytest.approx(
        (
            feature_count
            - missing_feature_count
        )
        / feature_count
    )


def test_reliability_score_without_penalties() -> None:
    """Strong component scores should produce full reliability."""

    result = _calculate_reliability_score(
        usable_speech_score=1.0,
        audio_quality_score=1.0,
        feature_completeness_score=1.0,
        segment_consistency_score=1.0,
        speaker_status="single_speaker",
        pitch_available=True,
    )

    assert result == 1.0


def test_reliability_score_applies_penalties() -> None:
    """Uncertain speaker and absent pitch should reduce score."""

    result = _calculate_reliability_score(
        usable_speech_score=1.0,
        audio_quality_score=1.0,
        feature_completeness_score=1.0,
        segment_consistency_score=1.0,
        speaker_status="uncertain",
        pitch_available=False,
    )

    assert result == pytest.approx(
        0.675,
        abs=1e-4,
    )


def test_pitch_is_available(
    tmp_path: Path,
) -> None:
    """The pitch helper should read the explicit flag."""

    available_result = _create_feature_result(
        tmp_path=(
            tmp_path
            / "available"
        ),
        pitch_available=1.0,
    )

    unavailable_result = _create_feature_result(
        tmp_path=(
            tmp_path
            / "unavailable"
        ),
        pitch_available=0.0,
    )

    assert (
        _pitch_is_available(
            available_result
        )
        is True
    )

    assert (
        _pitch_is_available(
            unavailable_result
        )
        is False
    )


def test_features_for_group(
    tmp_path: Path,
) -> None:
    """Feature grouping should use registered prefixes."""

    feature_result = _create_feature_result(
        tmp_path=tmp_path
    )

    mfcc_features = _features_for_group(
        feature_names=(
            feature_result.feature_names
        ),
        group_name="mfcc",
    )

    assert mfcc_features == [
        "mfcc_01_mean",
        "mfcc_delta_01_mean",
        "mfcc_delta2_01_mean",
    ]