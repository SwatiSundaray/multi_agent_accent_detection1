from pathlib import Path
from unittest.mock import (
    MagicMock,
    call,
    patch,
)

import pytest

from agents.acoustic_analysis_agent import (
    run_acoustic_analysis,
)
from models.acoustic_models import (
    AcousticAnalysisRequest,
    AcousticAnalysisResult,
    AcousticEvidence,
    AcousticEvidenceValidationResult,
    AcousticFeatureResult,
    AcousticSpeechSegment,
    AudioQualityResult,
    VadResult,
)
from models.error_models import (
    AcousticAnalysisErrorCode,
    create_acoustic_analysis_error,
)


REQUEST_ID = "agent4_unit_test"
AUDIO_DURATION_SECONDS = 120.0
SAMPLE_RATE_HZ = 16_000
FEATURE_SCHEMA_VERSION = "acoustic_features_v1"


def _create_audio_file(
    tmp_path: Path,
) -> Path:
    """
    Create a placeholder WAV path.

    The Agent 4 tools are mocked, so this file does not need
    to contain valid audio.
    """

    audio_path = (
        tmp_path
        / "normalized_audio.wav"
    )

    audio_path.write_bytes(
        b"mock-agent4-audio"
    )

    return audio_path


def _create_agent_request(
    *,
    tmp_path: Path,
    speaker_status: str = "single_speaker",
    expected_single_speaker: bool = True,
    **overrides: object,
) -> AcousticAnalysisRequest:
    """Create a valid Agent 4 request."""

    request_data: dict[str, object] = {
        "request_id": REQUEST_ID,
        "audio_path": _create_audio_file(
            tmp_path
        ),
        "audio_duration_seconds": (
            AUDIO_DURATION_SECONDS
        ),
        "sample_rate_hz": SAMPLE_RATE_HZ,
        "channels": 1,
        "expected_single_speaker": (
            expected_single_speaker
        ),
        "speaker_status": speaker_status,
        "minimum_usable_speech_seconds": 10.0,
        "target_usable_speech_seconds": 30.0,
        "maximum_analyzed_speech_seconds": 60.0,
        "feature_schema_version": (
            FEATURE_SCHEMA_VERSION
        ),
    }

    request_data.update(
        overrides
    )

    return AcousticAnalysisRequest(
        **request_data
    )


def _create_selected_segments(
) -> list[AcousticSpeechSegment]:
    """Create valid selected VAD segments."""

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


def _create_audio_quality_result(
    *,
    status: str = "success",
    quality_score: float = 0.90,
    warnings: list[str] | None = None,
    limitations: list[str] | None = None,
) -> AudioQualityResult:
    """Create a controlled audio-quality result."""

    return AudioQualityResult(
        status=status,
        audio_path=Path(
            "normalized_audio.wav"
        ),
        duration_seconds=(
            AUDIO_DURATION_SECONDS
        ),
        sample_rate_hz=SAMPLE_RATE_HZ,
        channels=1,
        sample_count=(
            int(
                AUDIO_DURATION_SECONDS
                * SAMPLE_RATE_HZ
            )
        ),
        rms_dbfs=-18.0,
        peak_dbfs=-6.0,
        clipping_ratio=0.0,
        dc_offset=0.0,
        non_finite_sample_count=0,
        quality_score=quality_score,
        warnings=warnings or [],
        limitations=limitations or [],
        error=None,
    )


def _create_vad_result(
    *,
    status: str = "success",
    usable_speech_seconds: float = 30.0,
    speech_ratio: float = 0.25,
    warnings: list[str] | None = None,
    limitations: list[str] | None = None,
) -> VadResult:
    """Create a controlled usable VAD result."""

    if usable_speech_seconds <= 0.0:
        raise ValueError(
            "usable_speech_seconds must be positive "
            "for a usable VAD result."
        )

    segment_count = 3

    duration_per_segment = (
        usable_speech_seconds
        / segment_count
    )

    segments: list[
        AcousticSpeechSegment
    ] = []

    for index in range(
        segment_count
    ):
        start_seconds = (
            1.0
            + index * 20.0
        )

        end_seconds = (
            start_seconds
            + duration_per_segment
        )

        segments.append(
            AcousticSpeechSegment(
                segment_id=(
                    f"acoustic_segment_{index + 1}"
                ),
                start_seconds=(
                    start_seconds
                ),
                end_seconds=(
                    end_seconds
                ),
                duration_seconds=(
                    duration_per_segment
                ),
                speech_probability=None,
                selected=True,
                rejection_reasons=[],
            )
        )

    return VadResult(
        status=status,
        model_name="silero_vad",
        segments=segments,
        selected_segment_ids=[
            segment.segment_id
            for segment in segments
        ],
        usable_speech_seconds=(
            usable_speech_seconds
        ),
        speech_ratio=speech_ratio,
        warnings=warnings or [],
        limitations=limitations or [],
        error=None,
    )
def _create_selected_audio_path(
    tmp_path: Path,
) -> Path:
    """Create a placeholder selected-speech WAV path."""

    selected_audio_path = (
        tmp_path
        / "selected_speech.wav"
    )

    selected_audio_path.write_bytes(
        b"mock-selected-speech"
    )

    return selected_audio_path

def _create_feature_names(
) -> list[str]:
    """Create one feature for every required group."""

    return [
        "mfcc_01_mean",
        "pitch_f0_hz_mean",
        "pitch_available",
        "energy_rms_mean",
        "timing_usable_speech_seconds",
        "spectral_centroid_hz_mean",
    ]


def _create_feature_values(
) -> list[float]:
    """Create finite values for the test feature vector."""

    return [
        1.25,
        210.0,
        1.0,
        0.20,
        30.0,
        1800.0,
    ]


def _create_feature_result(
    *,
    tmp_path: Path,
    status: str = "success",
    warnings: list[str] | None = None,
    limitations: list[str] | None = None,
) -> AcousticFeatureResult:
    """Create a usable feature-extraction result."""

    artifact_path = (
        tmp_path
        / "acoustic_features.npz"
    )

    metadata_path = (
        tmp_path
        / "acoustic_features.json"
    )

    artifact_path.write_bytes(
        b"mock-npz-artifact"
    )

    metadata_path.write_text(
        "{}",
        encoding="utf-8",
    )

    feature_names = _create_feature_names()
    feature_values = _create_feature_values()

    return AcousticFeatureResult(
        status=status,
        feature_schema_version=(
            FEATURE_SCHEMA_VERSION
        ),
        feature_names=feature_names,
        feature_values=feature_values,
        selected_segment_ids=[
            "acoustic_segment_1",
            "acoustic_segment_2",
            "acoustic_segment_3",
        ],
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
        feature_group_names=[
            "mfcc",
            "pitch",
            "energy",
            "timing",
            "spectral",
        ],
        warnings=warnings or [],
        limitations=limitations or [],
        error=None,
    )


def _create_acoustic_evidence(
    reliability: float = 0.97,
) -> list[AcousticEvidence]:
    """Create one accepted evidence item per feature group."""

    segment_ids = [
        "acoustic_segment_1",
        "acoustic_segment_2",
        "acoustic_segment_3",
    ]

    return [
        AcousticEvidence(
            evidence_id="acoustic_evidence_1",
            evidence_type="mfcc",
            segment_ids=segment_ids,
            feature_names=[
                "mfcc_01_mean",
            ],
            reliability=reliability,
            noise_affected=False,
            limitations=[],
        ),
        AcousticEvidence(
            evidence_id="acoustic_evidence_2",
            evidence_type="pitch",
            segment_ids=segment_ids,
            feature_names=[
                "pitch_f0_hz_mean",
                "pitch_available",
            ],
            reliability=reliability,
            noise_affected=False,
            limitations=[],
        ),
        AcousticEvidence(
            evidence_id="acoustic_evidence_3",
            evidence_type="energy",
            segment_ids=segment_ids,
            feature_names=[
                "energy_rms_mean",
            ],
            reliability=reliability,
            noise_affected=False,
            limitations=[],
        ),
        AcousticEvidence(
            evidence_id="acoustic_evidence_4",
            evidence_type="timing",
            segment_ids=segment_ids,
            feature_names=[
                "timing_usable_speech_seconds",
            ],
            reliability=reliability,
            noise_affected=False,
            limitations=[],
        ),
        AcousticEvidence(
            evidence_id="acoustic_evidence_5",
            evidence_type="spectral",
            segment_ids=segment_ids,
            feature_names=[
                "spectral_centroid_hz_mean",
            ],
            reliability=reliability,
            noise_affected=False,
            limitations=[],
        ),
    ]


def _create_validation_result(
    *,
    status: str = "success",
    reliability_score: float = 0.97,
    warnings: list[str] | None = None,
    limitations: list[str] | None = None,
) -> AcousticEvidenceValidationResult:
    """Create a controlled evidence-validation result."""

    usable_statuses = {
        "success",
        "limited",
    }

    return AcousticEvidenceValidationResult(
        status=status,
        validated_segment_ids=(
            [
                "acoustic_segment_1",
                "acoustic_segment_2",
                "acoustic_segment_3",
            ]
            if status in usable_statuses
            else []
        ),
        feature_schema_version=(
            FEATURE_SCHEMA_VERSION
        ),
        validated_feature_count=(
            6
            if status in usable_statuses
            else 0
        ),
        reliability_score=(
            reliability_score
        ),
        acoustic_evidence=(
            _create_acoustic_evidence(
                reliability=(
                    reliability_score
                )
            )
            if status in usable_statuses
            else []
        ),
        warnings=warnings or [],
        limitations=limitations or [],
        error=None,
    )


def _create_tool_error(
    *,
    error_code: (
        AcousticAnalysisErrorCode
    ),
    retryable: bool,
):
    """Create a structured Agent 4 test error."""

    return create_acoustic_analysis_error(
        component="test_component",
        error_code=error_code,
        message="Synthetic Agent 4 tool failure.",
        user_message=(
            "Synthetic Agent 4 tool failure."
        ),
        retryable=retryable,
    )


def test_agent_returns_success(
    tmp_path: Path,
) -> None:
    """All successful tools should produce a successful result."""

    request = _create_agent_request(
        tmp_path=tmp_path
    )

    audio_result = (
        _create_audio_quality_result()
    )

    vad_result = (
        _create_vad_result()
    )

    feature_result = (
        _create_feature_result(
            tmp_path=tmp_path
        )
    )

    validation_result = (
        _create_validation_result()
    )

    with (
        patch(
            (
                "agents.acoustic_analysis_agent"
                ".assess_audio_quality"
            ),
            return_value=audio_result,
        ) as audio_mock,
        patch(
            (
                "agents.acoustic_analysis_agent"
                ".detect_speech_segments"
            ),
            return_value=vad_result,
        ) as vad_mock,
        patch(
            (
                "agents.acoustic_analysis_agent"
                ".extract_acoustic_features"
            ),
            return_value=feature_result,
        ) as feature_mock,
        patch(
            (
                "agents.acoustic_analysis_agent"
                ".validate_acoustic_evidence"
            ),
            return_value=validation_result,
        ) as validation_mock,
    ):
        result = run_acoustic_analysis(
            request
        )

    assert result.status == "success"
    assert result.error is None
    assert result.request_id == REQUEST_ID

    assert (
        result.total_audio_seconds
        == pytest.approx(
            AUDIO_DURATION_SECONDS
        )
    )

    assert (
        result.usable_speech_seconds
        == pytest.approx(
            30.0
        )
    )

    assert (
        result.speech_ratio
        == pytest.approx(
            0.25
        )
    )

    assert (
        result.audio_quality_score
        == pytest.approx(
            0.90
        )
    )

    assert (
        result.reliability_score
        == pytest.approx(
            0.97
        )
    )

    assert result.selected_segment_ids == [
        "acoustic_segment_1",
        "acoustic_segment_2",
        "acoustic_segment_3",
    ]

    assert len(
        result.selected_segments
    ) == 3

    assert len(
        result.feature_names
    ) == 6

    assert len(
        result.feature_values
    ) == 6

    assert len(
        result.acoustic_evidence
    ) == 5

    assert (
        result.feature_schema_version
        == FEATURE_SCHEMA_VERSION
    )

    assert (
        result.feature_artifact_path
        == feature_result.feature_artifact_path
    )

    assert (
        result.feature_metadata_path
        == feature_result.feature_metadata_path
    )

    assert result.warnings == []
    assert result.limitations == []

    audio_mock.assert_called_once()
    vad_mock.assert_called_once()
    feature_mock.assert_called_once()
    validation_mock.assert_called_once()

def test_agent_calls_tools_in_required_order(
    tmp_path: Path,
) -> None:
    """Agent 4 must preserve the required processing order."""

    execution_order: list[str] = []

    def audio_side_effect(request):
        execution_order.append("audio")
        return _create_audio_quality_result()

    def vad_side_effect(request):
        execution_order.append("vad")
        return _create_vad_result()

    def feature_side_effect(request):
        execution_order.append("features")
        return _create_feature_result(
            tmp_path=tmp_path
        )

    def validation_side_effect(request):
        execution_order.append("validation")
        return _create_validation_result()

    with (
        patch(
            (
                "agents.acoustic_analysis_agent"
                ".assess_audio_quality"
            ),
            side_effect=audio_side_effect,
        ),
        patch(
            (
                "agents.acoustic_analysis_agent"
                ".detect_speech_segments"
            ),
            side_effect=vad_side_effect,
        ),
        patch(
            (
                "agents.acoustic_analysis_agent"
                ".extract_acoustic_features"
            ),
            side_effect=feature_side_effect,
        ),
        patch(
            (
                "agents.acoustic_analysis_agent"
                ".validate_acoustic_evidence"
            ),
            side_effect=validation_side_effect,
        ),
    ):
        result = run_acoustic_analysis(
            _create_agent_request(
                tmp_path=tmp_path
            )
        )

    assert result.status == "success"

    assert execution_order == [
        "audio",
        "vad",
        "features",
        "validation",
    ]
def test_insufficient_audio_stops_pipeline(
    tmp_path: Path,
) -> None:
    """Technically unusable audio must stop before VAD."""

    request = _create_agent_request(
        tmp_path=tmp_path
    )

    audio_result = (
        _create_audio_quality_result(
            status="insufficient_audio",
            quality_score=0.20,
            limitations=[
                "The audio is effectively silent."
            ],
        )
    )

    with (
        patch(
            (
                "agents.acoustic_analysis_agent"
                ".assess_audio_quality"
            ),
            return_value=audio_result,
        ),
        patch(
            (
                "agents.acoustic_analysis_agent"
                ".detect_speech_segments"
            )
        ) as vad_mock,
        patch(
            (
                "agents.acoustic_analysis_agent"
                ".extract_acoustic_features"
            )
        ) as feature_mock,
    ):
        result = run_acoustic_analysis(
            request
        )

    assert (
        result.status
        == "insufficient_evidence"
    )

    assert result.error is None
    assert result.acoustic_evidence == []
    assert result.reliability_score == 0.0

    assert any(
        "effectively silent"
        in limitation
        for limitation
        in result.limitations
    )

    vad_mock.assert_not_called()
    feature_mock.assert_not_called()


def test_insufficient_speech_stops_before_features(
    tmp_path: Path,
) -> None:
    """Insufficient VAD speech must stop feature extraction."""

    request = _create_agent_request(
        tmp_path=tmp_path
    )

    segments = [
        AcousticSpeechSegment(
            segment_id="acoustic_segment_1",
            start_seconds=1.0,
            end_seconds=5.0,
            duration_seconds=4.0,
            selected=True,
            rejection_reasons=[],
        ),
    ]

    vad_result = VadResult(
        status="insufficient_speech",
        model_name="silero_vad",
        segments=segments,
        selected_segment_ids=[
            "acoustic_segment_1",
        ],
        usable_speech_seconds=4.0,
        speech_ratio=0.033333,
        warnings=[],
        limitations=[
            (
                "The selected speech duration is below "
                "the minimum required."
            )
        ],
        error=None,
    )

    with (
        patch(
            (
                "agents.acoustic_analysis_agent"
                ".assess_audio_quality"
            ),
            return_value=(
                _create_audio_quality_result()
            ),
        ),
        patch(
            (
                "agents.acoustic_analysis_agent"
                ".detect_speech_segments"
            ),
            return_value=vad_result,
        ),
        patch(
            (
                "agents.acoustic_analysis_agent"
                ".extract_acoustic_features"
            )
        ) as feature_mock,
    ):
        result = run_acoustic_analysis(
            request
        )

    assert (
        result.status
        == "insufficient_evidence"
    )

    assert result.error is None
    assert result.usable_speech_seconds == 4.0
    assert result.acoustic_evidence == []

    feature_mock.assert_not_called()


@pytest.mark.parametrize(
    "speaker_status",
    [
        "multiple_speakers",
        "uncertain",
    ],
)
def test_unresolved_speaker_status_requires_review(
    tmp_path: Path,
    speaker_status: str,
) -> None:
    """Unresolved speakers must stop before feature extraction."""

    request = _create_agent_request(
        tmp_path=tmp_path,
        speaker_status=speaker_status,
        expected_single_speaker=True,
    )

    with (
        patch(
            (
                "agents.acoustic_analysis_agent"
                ".assess_audio_quality"
            ),
            return_value=(
                _create_audio_quality_result()
            ),
        ),
        patch(
            (
                "agents.acoustic_analysis_agent"
                ".detect_speech_segments"
            ),
            return_value=(
                _create_vad_result()
            ),
        ),
        patch(
            (
                "agents.acoustic_analysis_agent"
                ".extract_acoustic_features"
            )
        ) as feature_mock,
    ):
        result = run_acoustic_analysis(
            request
        )

    assert result.status == "review_required"
    assert result.error is None
    assert result.acoustic_evidence == []
    assert result.limitations

    feature_mock.assert_not_called()


def test_limited_vad_keeps_final_result_limited(
    tmp_path: Path,
) -> None:
    """A limited VAD result must propagate to Agent 4."""

    request = _create_agent_request(
        tmp_path=tmp_path
    )

    vad_result = _create_vad_result(
        status="limited",
        usable_speech_seconds=20.0,
        speech_ratio=0.166667,
        limitations=[
            (
                "Usable speech is below the preferred "
                "target."
            )
        ],
    )

    validation_result = (
        _create_validation_result(
            status="success",
            reliability_score=0.85,
        )
    )

    with (
        patch(
            (
                "agents.acoustic_analysis_agent"
                ".assess_audio_quality"
            ),
            return_value=(
                _create_audio_quality_result()
            ),
        ),
        patch(
            (
                "agents.acoustic_analysis_agent"
                ".detect_speech_segments"
            ),
            return_value=vad_result,
        ),
        patch(
            (
                "agents.acoustic_analysis_agent"
                ".extract_acoustic_features"
            ),
            return_value=(
                _create_feature_result(
                    tmp_path=tmp_path
                )
            ),
        ),
        patch(
            (
                "agents.acoustic_analysis_agent"
                ".validate_acoustic_evidence"
            ),
            return_value=validation_result,
        ),
    ):
        result = run_acoustic_analysis(
            request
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


def test_limited_feature_result_keeps_agent_limited(
    tmp_path: Path,
) -> None:
    """Limited feature extraction must propagate to Agent 4."""

    request = _create_agent_request(
        tmp_path=tmp_path
    )

    feature_result = _create_feature_result(
        tmp_path=tmp_path,
        status="limited",
        limitations=[
            "Pitch evidence is unavailable."
        ],
    )

    validation_result = (
        _create_validation_result(
            status="limited",
            reliability_score=0.70,
            limitations=[
                (
                    "The acoustic evidence is usable "
                    "with reduced reliability."
                )
            ],
        )
    )

    with (
        patch(
            (
                "agents.acoustic_analysis_agent"
                ".assess_audio_quality"
            ),
            return_value=(
                _create_audio_quality_result()
            ),
        ),
        patch(
            (
                "agents.acoustic_analysis_agent"
                ".detect_speech_segments"
            ),
            return_value=(
                _create_vad_result()
            ),
        ),
        patch(
            (
                "agents.acoustic_analysis_agent"
                ".extract_acoustic_features"
            ),
            return_value=feature_result,
        ),
        patch(
            (
                "agents.acoustic_analysis_agent"
                ".validate_acoustic_evidence"
            ),
            return_value=validation_result,
        ),
    ):
        result = run_acoustic_analysis(
            request
        )

    assert result.status == "limited"
    assert result.error is None

    assert any(
        "Pitch evidence is unavailable"
        in limitation
        for limitation
        in result.limitations
    )


def test_feature_extraction_retries_once(
    tmp_path: Path,
) -> None:
    """Retryable feature failure should be retried once."""

    request = _create_agent_request(
        tmp_path=tmp_path
    )

    retry_error = _create_tool_error(
        error_code=(
            AcousticAnalysisErrorCode
            .FEATURE_ARTIFACT_WRITE_FAILED
        ),
        retryable=True,
    )

    retryable_result = (
        AcousticFeatureResult(
            status="retryable_failure",
            feature_schema_version=(
                FEATURE_SCHEMA_VERSION
            ),
            feature_names=[],
            feature_values=[],
            selected_segment_ids=[],
            feature_count=0,
            valid_feature_count=0,
            missing_feature_count=0,
            feature_artifact_path=None,
            feature_metadata_path=None,
            feature_group_names=[],
            warnings=[],
            limitations=[],
            error=retry_error,
        )
    )

    successful_result = (
        _create_feature_result(
            tmp_path=tmp_path
        )
    )

    with (
        patch(
            (
                "agents.acoustic_analysis_agent"
                ".assess_audio_quality"
            ),
            return_value=(
                _create_audio_quality_result()
            ),
        ),
        patch(
            (
                "agents.acoustic_analysis_agent"
                ".detect_speech_segments"
            ),
            return_value=(
                _create_vad_result()
            ),
        ),
        patch(
            (
                "agents.acoustic_analysis_agent"
                ".extract_acoustic_features"
            ),
            side_effect=[
                retryable_result,
                successful_result,
            ],
        ) as feature_mock,
        patch(
            (
                "agents.acoustic_analysis_agent"
                ".validate_acoustic_evidence"
            ),
            return_value=(
                _create_validation_result()
            ),
        ),
    ):
        result = run_acoustic_analysis(
            request
        )

    assert result.status == "success"
    assert feature_mock.call_count == 2


def test_feature_retry_exhaustion_returns_retryable_failure(
    tmp_path: Path,
) -> None:
    """Agent 4 should return failure after retry exhaustion."""

    request = _create_agent_request(
        tmp_path=tmp_path
    )

    retry_error = _create_tool_error(
        error_code=(
            AcousticAnalysisErrorCode
            .FEATURE_ARTIFACT_WRITE_FAILED
        ),
        retryable=True,
    )

    retryable_result = (
        AcousticFeatureResult(
            status="retryable_failure",
            feature_schema_version=(
                FEATURE_SCHEMA_VERSION
            ),
            feature_names=[],
            feature_values=[],
            selected_segment_ids=[],
            feature_count=0,
            valid_feature_count=0,
            missing_feature_count=0,
            feature_artifact_path=None,
            feature_metadata_path=None,
            feature_group_names=[],
            warnings=[],
            limitations=[],
            error=retry_error,
        )
    )

    with (
        patch(
            (
                "agents.acoustic_analysis_agent"
                ".assess_audio_quality"
            ),
            return_value=(
                _create_audio_quality_result()
            ),
        ),
        patch(
            (
                "agents.acoustic_analysis_agent"
                ".detect_speech_segments"
            ),
            return_value=(
                _create_vad_result()
            ),
        ),
        patch(
            (
                "agents.acoustic_analysis_agent"
                ".extract_acoustic_features"
            ),
            return_value=retryable_result,
        ) as feature_mock,
    ):
        result = run_acoustic_analysis(
            request
        )

    assert result.status == "retryable_failure"
    assert result.error is not None
    assert result.error.retryable is True
    assert feature_mock.call_count == 2


def test_vad_retryable_failure_is_retried(
    tmp_path: Path,
) -> None:
    """Retryable VAD inference failure should be retried."""

    request = _create_agent_request(
        tmp_path=tmp_path
    )

    retry_error = _create_tool_error(
        error_code=(
            AcousticAnalysisErrorCode
            .VAD_PROCESSING_FAILED
        ),
        retryable=True,
    )

    retryable_vad_result = VadResult(
        status="retryable_failure",
        model_name="silero_vad",
        segments=[],
        selected_segment_ids=[],
        usable_speech_seconds=0.0,
        speech_ratio=0.0,
        warnings=[],
        limitations=[],
        error=retry_error,
    )

    with (
        patch(
            (
                "agents.acoustic_analysis_agent"
                ".assess_audio_quality"
            ),
            return_value=(
                _create_audio_quality_result()
            ),
        ),
        patch(
            (
                "agents.acoustic_analysis_agent"
                ".detect_speech_segments"
            ),
            side_effect=[
                retryable_vad_result,
                _create_vad_result(),
            ],
        ) as vad_mock,
        patch(
            (
                "agents.acoustic_analysis_agent"
                ".extract_acoustic_features"
            ),
            return_value=(
                _create_feature_result(
                    tmp_path=tmp_path
                )
            ),
        ),
        patch(
            (
                "agents.acoustic_analysis_agent"
                ".validate_acoustic_evidence"
            ),
            return_value=(
                _create_validation_result()
            ),
        ),
    ):
        result = run_acoustic_analysis(
            request
        )

    assert result.status == "success"
    assert vad_mock.call_count == 2


def test_audio_quality_terminal_failure_propagates(
    tmp_path: Path,
) -> None:
    """Structured Audio Quality Tool failure should propagate."""

    request = _create_agent_request(
        tmp_path=tmp_path
    )

    error = _create_tool_error(
        error_code=(
            AcousticAnalysisErrorCode
            .AUDIO_DECODE_FAILED
        ),
        retryable=False,
    )

    audio_result = AudioQualityResult(
        status="terminal_failure",
        audio_path=request.audio_path,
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

    with (
        patch(
            (
                "agents.acoustic_analysis_agent"
                ".assess_audio_quality"
            ),
            return_value=audio_result,
        ),
        patch(
            (
                "agents.acoustic_analysis_agent"
                ".detect_speech_segments"
            )
        ) as vad_mock,
    ):
        result = run_acoustic_analysis(
            request
        )

    assert result.status == "terminal_failure"
    assert result.error is not None

    assert (
        result.error.error_code
        == "AUDIO_DECODE_FAILED"
    )

    vad_mock.assert_not_called()


def test_validation_terminal_failure_propagates(
    tmp_path: Path,
) -> None:
    """Final evidence-validation failure should propagate."""

    request = _create_agent_request(
        tmp_path=tmp_path
    )

    validation_error = _create_tool_error(
        error_code=(
            AcousticAnalysisErrorCode
            .FEATURE_VALIDATION_FAILED
        ),
        retryable=False,
    )

    validation_result = (
        AcousticEvidenceValidationResult(
            status="terminal_failure",
            validated_segment_ids=[],
            feature_schema_version=(
                FEATURE_SCHEMA_VERSION
            ),
            validated_feature_count=0,
            reliability_score=0.0,
            acoustic_evidence=[],
            warnings=[],
            limitations=[],
            error=validation_error,
        )
    )

    with (
        patch(
            (
                "agents.acoustic_analysis_agent"
                ".assess_audio_quality"
            ),
            return_value=(
                _create_audio_quality_result()
            ),
        ),
        patch(
            (
                "agents.acoustic_analysis_agent"
                ".detect_speech_segments"
            ),
            return_value=(
                _create_vad_result()
            ),
        ),
        patch(
            (
                "agents.acoustic_analysis_agent"
                ".extract_acoustic_features"
            ),
            return_value=(
                _create_feature_result(
                    tmp_path=tmp_path
                )
            ),
        ),
        patch(
            (
                "agents.acoustic_analysis_agent"
                ".validate_acoustic_evidence"
            ),
            return_value=validation_result,
        ),
    ):
        result = run_acoustic_analysis(
            request
        )

    assert result.status == "terminal_failure"
    assert result.error is not None

    assert (
        result.error.error_code
        == "FEATURE_VALIDATION_FAILED"
    )


def test_unexpected_tool_exception_becomes_controlled_failure(
    tmp_path: Path,
) -> None:
    """Unexpected exceptions should not escape Agent 4."""

    request = _create_agent_request(
        tmp_path=tmp_path
    )

    with patch(
        (
            "agents.acoustic_analysis_agent"
            ".assess_audio_quality"
        ),
        side_effect=RuntimeError(
            "Synthetic unexpected failure."
        ),
    ):
        result = run_acoustic_analysis(
            request
        )

    assert result.status == "terminal_failure"
    assert result.error is not None

    assert (
        result.error.error_code
        == "UNEXPECTED_ACOUSTIC_ERROR"
    )

    assert result.error.retryable is False


def test_validation_insufficient_evidence_is_controlled(
    tmp_path: Path,
) -> None:
    """Low validated reliability should remain controlled."""

    request = _create_agent_request(
        tmp_path=tmp_path
    )

    validation_result = (
        _create_validation_result(
            status="insufficient_evidence",
            reliability_score=0.40,
            limitations=[
                (
                    "The acoustic-evidence reliability "
                    "is below the configured minimum."
                )
            ],
        )
    )

    with (
        patch(
            (
                "agents.acoustic_analysis_agent"
                ".assess_audio_quality"
            ),
            return_value=(
                _create_audio_quality_result()
            ),
        ),
        patch(
            (
                "agents.acoustic_analysis_agent"
                ".detect_speech_segments"
            ),
            return_value=(
                _create_vad_result()
            ),
        ),
        patch(
            (
                "agents.acoustic_analysis_agent"
                ".extract_acoustic_features"
            ),
            return_value=(
                _create_feature_result(
                    tmp_path=tmp_path
                )
            ),
        ),
        patch(
            (
                "agents.acoustic_analysis_agent"
                ".validate_acoustic_evidence"
            ),
            return_value=validation_result,
        ),
    ):
        result = run_acoustic_analysis(
            request
        )

    assert (
        result.status
        == "insufficient_evidence"
    )

    assert result.error is None
    assert result.acoustic_evidence == []
    assert result.reliability_score == pytest.approx(
        0.40
    )


def test_duplicate_warnings_and_limitations_are_removed(
    tmp_path: Path,
) -> None:
    """Messages from multiple tools should be deduplicated."""

    request = _create_agent_request(
        tmp_path=tmp_path
    )

    duplicate_warning = (
        "Synthetic shared warning."
    )

    duplicate_limitation = (
        "Synthetic shared limitation."
    )

    with (
        patch(
            (
                "agents.acoustic_analysis_agent"
                ".assess_audio_quality"
            ),
            return_value=(
                _create_audio_quality_result(
                    warnings=[
                        duplicate_warning,
                    ],
                    limitations=[
                        duplicate_limitation,
                    ],
                )
            ),
        ),
        patch(
            (
                "agents.acoustic_analysis_agent"
                ".detect_speech_segments"
            ),
            return_value=(
                _create_vad_result(
                    warnings=[
                        duplicate_warning,
                    ],
                    limitations=[
                        duplicate_limitation,
                    ],
                )
            ),
        ),
        patch(
            (
                "agents.acoustic_analysis_agent"
                ".extract_acoustic_features"
            ),
            return_value=(
                _create_feature_result(
                    tmp_path=tmp_path,
                    warnings=[
                        duplicate_warning,
                    ],
                    limitations=[
                        duplicate_limitation,
                    ],
                )
            ),
        ),
        patch(
            (
                "agents.acoustic_analysis_agent"
                ".validate_acoustic_evidence"
            ),
            return_value=(
                _create_validation_result(
                    status="limited",
                    reliability_score=0.70,
                    warnings=[
                        duplicate_warning,
                    ],
                    limitations=[
                        duplicate_limitation,
                    ],
                )
            ),
        ),
    ):
        result = run_acoustic_analysis(
            request
        )

    assert (
        result.warnings.count(
            duplicate_warning
        )
        == 1
    )

    assert (
        result.limitations.count(
            duplicate_limitation
        )
        == 1
    )


def test_agent_result_is_pydantic_serializable(
    tmp_path: Path,
) -> None:
    """The final result should serialize cleanly for graph state."""

    request = _create_agent_request(
        tmp_path=tmp_path
    )

    with (
        patch(
            (
                "agents.acoustic_analysis_agent"
                ".assess_audio_quality"
            ),
            return_value=(
                _create_audio_quality_result()
            ),
        ),
        patch(
            (
                "agents.acoustic_analysis_agent"
                ".detect_speech_segments"
            ),
            return_value=(
                _create_vad_result()
            ),
        ),
        patch(
            (
                "agents.acoustic_analysis_agent"
                ".extract_acoustic_features"
            ),
            return_value=(
                _create_feature_result(
                    tmp_path=tmp_path
                )
            ),
        ),
        patch(
            (
                "agents.acoustic_analysis_agent"
                ".validate_acoustic_evidence"
            ),
            return_value=(
                _create_validation_result()
            ),
        ),
    ):
        result = run_acoustic_analysis(
            request
        )

    serialized = result.model_dump(
        mode="json"
    )

    rebuilt = (
        AcousticAnalysisResult
        .model_validate(
            serialized
        )
    )

    assert rebuilt == result