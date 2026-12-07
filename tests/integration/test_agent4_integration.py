import json
import os
from pathlib import Path
from uuid import uuid4
import numpy as np
import pytest
import soundfile as sf

from agents.acoustic_analysis_agent import (
    run_acoustic_analysis,
)
from config.settings import (
    PROJECT_ROOT,
    get_settings,
)
from models.acoustic_models import (
    AcousticAnalysisRequest,
    AcousticAnalysisResult,
)


INTEGRATION_AUDIO_ENVIRONMENT_VARIABLE = (
    "AGENT4_INTEGRATION_AUDIO_PATH"
)

EXPECTED_SAMPLE_RATE_HZ = 16_000
EXPECTED_CHANNELS = 1

USABLE_AGENT_STATUSES = {
    "success",
    "limited",
}

CONTROLLED_AGENT_STATUSES = {
    "success",
    "limited",
    "insufficient_evidence",
    "review_required",
}


def _find_normalized_audio() -> Path:
    """
    Locate normalized audio for Agent 4 integration testing.

    Resolution order:
    1. AGENT4_INTEGRATION_AUDIO_PATH environment variable.
    2. Most recently modified normalized_audio.wav under
       storage/temp.
    """

    configured_path = os.getenv(
        INTEGRATION_AUDIO_ENVIRONMENT_VARIABLE,
        "",
    ).strip()

    if configured_path:
        audio_path = Path(
            configured_path
        ).expanduser()

        if not audio_path.is_absolute():
            audio_path = (
                PROJECT_ROOT
                / audio_path
            )

        audio_path = audio_path.resolve()

        if not audio_path.is_file():
            raise FileNotFoundError(
                "The configured Agent 4 integration audio "
                "file does not exist: "
                f"{audio_path}"
            )

        return audio_path

    temporary_storage_root = (
        get_settings()
        .temporary_storage_root
    )

    candidate_paths = [
        candidate.resolve()
        for candidate
        in temporary_storage_root.rglob(
            "normalized_audio.wav"
        )
        if (
             candidate.is_file()
             and not any(
                part.startswith(
                  "agent4_integration_"
                )
                for part in candidate.parts
            
         ) )   
    ]

    if not candidate_paths:
        raise FileNotFoundError(
            "No normalized_audio.wav file was found under "
            f"{temporary_storage_root}. Set "
            f"{INTEGRATION_AUDIO_ENVIRONMENT_VARIABLE} "
            "to an existing normalized WAV path."
        )

    return max(
        candidate_paths,
        key=lambda candidate: (
            candidate.stat().st_mtime
        ),
    )


def _inspect_audio(
    audio_path: Path,
) -> tuple[
    float,
    int,
    int,
]:
    """Read the real audio metadata required by Agent 4."""

    audio_info = sf.info(
        str(audio_path)
    )

    duration_seconds = float(
        audio_info.duration
    )

    sample_rate_hz = int(
        audio_info.samplerate
    )

    channels = int(
        audio_info.channels
    )

    if duration_seconds <= 0.0:
        raise ValueError(
            "The integration audio duration must be "
            "positive."
        )

    if sample_rate_hz != EXPECTED_SAMPLE_RATE_HZ:
        raise ValueError(
            "The Agent 4 integration audio must use "
            f"{EXPECTED_SAMPLE_RATE_HZ} Hz. Received "
            f"{sample_rate_hz} Hz."
        )

    if channels != EXPECTED_CHANNELS:
        raise ValueError(
            "The Agent 4 integration audio must be mono. "
            f"Received {channels} channels."
        )

    return (
        duration_seconds,
        sample_rate_hz,
        channels,
    )


def _write_json(
    *,
    output_path: Path,
    payload: object,
) -> None:
    """Write strict readable JSON without NaN or infinity."""

    output_path.write_text(
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
            default=str,
        ),
        encoding="utf-8",
    )


def _assert_finite_feature_values(
    result: AcousticAnalysisResult,
) -> None:
    """Require every returned feature value to be finite."""

    feature_values = np.asarray(
        result.feature_values,
        dtype=np.float64,
    )

    assert feature_values.ndim == 1

    assert np.all(
        np.isfinite(
            feature_values
        )
    )


def _assert_feature_artifact(
    result: AcousticAnalysisResult,
) -> None:
    """Validate the final NPZ artifact against Agent 4 output."""

    artifact_path = (
        result.feature_artifact_path
    )

    assert artifact_path is not None
    assert artifact_path.is_file()
    assert artifact_path.suffix.lower() == ".npz"
    assert artifact_path.stat().st_size > 0

    with np.load(
        artifact_path,
        allow_pickle=False,
    ) as artifact_data:
        required_keys = {
            "feature_names",
            "feature_values",
            "selected_segment_ids",
            "feature_schema_version",
            "sample_rate_hz",
        }

        assert required_keys.issubset(
            set(
                artifact_data.files
            )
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

        artifact_schema_versions = (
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
            .tolist()
        )

    assert (
        artifact_feature_names
        == result.feature_names
    )

    assert artifact_feature_values.shape == (
        len(result.feature_values),
    )

    assert np.all(
        np.isfinite(
            artifact_feature_values
        )
    )

    assert np.allclose(
        artifact_feature_values,
        np.asarray(
            result.feature_values,
            dtype=np.float64,
        ),
        rtol=1e-7,
        atol=1e-9,
    )

    assert (
        artifact_segment_ids
        == result.selected_segment_ids
    )

    assert artifact_schema_versions == [
        result.feature_schema_version
    ]

    assert artifact_sample_rates == [
        EXPECTED_SAMPLE_RATE_HZ
    ]


def _assert_feature_metadata(
    result: AcousticAnalysisResult,
) -> None:
    """Validate readable acoustic feature metadata."""

    metadata_path = (
        result.feature_metadata_path
    )

    assert metadata_path is not None
    assert metadata_path.is_file()
    assert metadata_path.suffix.lower() == ".json"
    assert metadata_path.stat().st_size > 0

    metadata = json.loads(
        metadata_path.read_text(
            encoding="utf-8"
        )
    )

    assert (
        metadata[
            "feature_schema_version"
        ]
        == result.feature_schema_version
    )

    assert (
        metadata["feature_count"]
        == len(result.feature_names)
    )

    assert (
        metadata["selected_segment_ids"]
        == result.selected_segment_ids
    )

    metadata_features = (
        metadata["features"]
    )

    assert isinstance(
        metadata_features,
        dict,
    )

    assert (
        list(metadata_features)
        == result.feature_names
    )


def _assert_selected_segments(
    result: AcousticAnalysisResult,
) -> None:
    """Validate selected timestamps and total selected duration."""

    assert result.selected_segments
    assert result.selected_segment_ids

    selected_ids = [
        segment.segment_id
        for segment in result.selected_segments
        if segment.selected
    ]

    assert (
        result.selected_segment_ids
        == selected_ids
    )

    assert len(
        result.selected_segment_ids
    ) == len(
        set(
            result.selected_segment_ids
        )
    )

    selected_duration = sum(
        segment.duration_seconds
        for segment
        in result.selected_segments
        if segment.selected
    )

    assert (
        result.usable_speech_seconds
        == pytest.approx(
            selected_duration,
            abs=0.10,
        )
    )

    for segment in result.selected_segments:
        assert segment.selected is True
        assert segment.rejection_reasons == []

        assert (
            0.0
            <= segment.start_seconds
            < segment.end_seconds
            <= result.total_audio_seconds
            + 0.05
        )

        assert (
            segment.duration_seconds
            == pytest.approx(
                (
                    segment.end_seconds
                    - segment.start_seconds
                ),
                abs=0.05,
            )
        )
def _assert_selected_audio_artifact(
    result: AcousticAnalysisResult,
) -> None:
    """
    Validate the selected_speech.wav artifact created for Agent 5.
    """

    selected_audio_path = (
        result.selected_audio_path
    )

    assert selected_audio_path is not None
    assert selected_audio_path.is_file()

    assert (
        selected_audio_path.name
        == "selected_speech.wav"
    )

    assert (
        selected_audio_path.suffix.lower()
        == ".wav"
    )

    assert (
        selected_audio_path.stat().st_size
        > 0
    )

    selected_audio_info = sf.info(
        str(selected_audio_path)
    )

    assert (
        selected_audio_info.samplerate
        == EXPECTED_SAMPLE_RATE_HZ
    )

    assert (
        selected_audio_info.channels
        == EXPECTED_CHANNELS
    )

    assert (
        selected_audio_info.frames
        > 0
    )

    assert (
        selected_audio_info.duration
        > 0.0
    )

    selected_audio, sample_rate_hz = sf.read(
        str(selected_audio_path),
        dtype="float32",
        always_2d=True,
    )

    assert (
        sample_rate_hz
        == EXPECTED_SAMPLE_RATE_HZ
    )

    assert selected_audio.ndim == 2

    assert (
        selected_audio.shape[1]
        == EXPECTED_CHANNELS
    )

    assert (
        selected_audio.shape[0]
        > 0
    )

    assert np.all(
        np.isfinite(
            selected_audio
        )
    )

    expected_separator_seconds = (
        get_settings()
        .acoustic_selected_audio_separator_seconds
    )

    expected_separator_count = max(
        0,
        len(result.selected_segment_ids) - 1,
    )

    expected_output_duration_seconds = (
        result.usable_speech_seconds
        + (
            expected_separator_count
            * expected_separator_seconds
        )
    )

    # selected_speech.wav contains all selected speech plus
    # one silence separator between consecutive segments.
    assert (
        selected_audio_info.duration
        == pytest.approx(
            expected_output_duration_seconds,
            abs=0.15,
        )
    )

def _assert_acoustic_evidence(
    result: AcousticAnalysisResult,
) -> None:
    """Validate accepted acoustic evidence groups."""

    assert result.acoustic_evidence

    evidence_types = {
        evidence.evidence_type
        for evidence
        in result.acoustic_evidence
    }

    assert evidence_types == {
        "mfcc",
        "pitch",
        "energy",
        "timing",
        "spectral",
    }

    evidence_ids = [
        evidence.evidence_id
        for evidence
        in result.acoustic_evidence
    ]

    assert len(evidence_ids) == len(
        set(evidence_ids)
    )

    feature_name_set = set(
        result.feature_names
    )

    selected_segment_id_set = set(
        result.selected_segment_ids
    )

    for evidence in result.acoustic_evidence:
        assert (
            0.0
            <= evidence.reliability
            <= 1.0
        )

        assert set(
            evidence.feature_names
        ).issubset(
            feature_name_set
        )

        assert set(
            evidence.segment_ids
        ).issubset(
            selected_segment_id_set
        )

        assert evidence.feature_names
        assert evidence.segment_ids


@pytest.mark.integration
def test_agent4_real_audio_integration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Run Agent 4 against real normalized audio.

    This test uses:
    - SoundFile audio inspection,
    - real Audio Quality Tool processing,
    - the real locally accessible Silero VAD model,
    - real librosa acoustic feature extraction,
    - real NPZ and JSON artifact validation.

    The test does not call Gemini, Hugging Face, or Agent 5.
    """

    try:
        audio_path = (
            _find_normalized_audio()
        )

        (
            duration_seconds,
            sample_rate_hz,
            channels,
        ) = _inspect_audio(
            audio_path
        )

    except (
        FileNotFoundError,
        RuntimeError,
        OSError,
        ValueError,
    ) as exc:
        pytest.skip(
            "Agent 4 integration audio is unavailable "
            f"or invalid: {exc}"
        )

    integration_request_id = (
    "agent4_integration_"
    f"{uuid4().hex}"
)

    integration_storage_root = (
    PROJECT_ROOT
    / "storage"
    / "temp"
    )
    # Agent 4 creates:
    # <temporary_storage_root>/<request_id>/agent4/
    monkeypatch.setenv(
        "TEMPORARY_STORAGE_ROOT",
        str(
            integration_storage_root
        ),
    )

    # Settings are cached. Clear them so the environment
    # override above is applied for this test.
    get_settings.cache_clear()

    try:
        request = AcousticAnalysisRequest(
            request_id=(
                integration_request_id
            ),
            audio_path=audio_path,
            audio_duration_seconds=(
                duration_seconds
            ),
            sample_rate_hz=(
                sample_rate_hz
            ),
            channels=channels,
            expected_single_speaker=True,
            # Phase 1 has no diarization. Use this only
            # because this integration fixture is expected
            # to contain one target speaker.
            speaker_status="single_speaker",
            minimum_usable_speech_seconds=10.0,
            target_usable_speech_seconds=30.0,
            maximum_analyzed_speech_seconds=60.0,
            feature_schema_version=(
                "acoustic_features_v1"
            ),
        )

        result = run_acoustic_analysis(
            request
        )

        output_directory = (
            integration_storage_root
            / integration_request_id
            / "agent4"
        )

        output_directory.mkdir(
            parents=True,
            exist_ok=True,
        )
        assert output_directory.is_dir()
        result_path = (
            output_directory
            / "agent4_acoustic_analysis_result.json"
        )

        _write_json(
            output_path=result_path,
            payload=result.model_dump(
                mode="json"
            ),
        )

        assert result_path.is_file()
        assert result_path.stat().st_size > 0
        expected_output_files = {
           "selected_speech.wav",
           "acoustic_features.npz",
           "acoustic_features.json",
           "agent4_acoustic_analysis_result.json",
        }
        actual_output_files = {
    path.name
    for path in output_directory.iterdir()
    if path.is_file()
}
        assert expected_output_files.issubset(
    actual_output_files
)
        assert (
            result.request_id
            == integration_request_id
        )

        assert result.status in (
            CONTROLLED_AGENT_STATUSES
            | {
                "retryable_failure",
                "terminal_failure",
            }
        )

        assert (
            result.total_audio_seconds
            == pytest.approx(
                duration_seconds,
                abs=0.10,
            )
        )

        assert (
            0.0
            <= result.audio_quality_score
            <= 1.0
        )

        assert (
            0.0
            <= result.reliability_score
            <= 1.0
        )

        if result.status in {
            "retryable_failure",
            "terminal_failure",
        }:
            pytest.fail(
                "Agent 4 returned a processing failure "
                "for the real normalized integration "
                "audio:\n"
                f"{result.model_dump_json(indent=2)}"
            )

        if result.status in {
            "insufficient_evidence",
            "review_required",
        }:
            assert result.error is None
            assert result.limitations
            assert result.acoustic_evidence == []

            pytest.fail(
                "The configured Agent 4 integration "
                "fixture did not produce usable acoustic "
                "evidence:\n"
                f"{result.model_dump_json(indent=2)}"
            )

        assert (
            result.status
            in USABLE_AGENT_STATUSES
        )

        assert result.error is None
        assert result.selected_audio_path is not None
        assert (
    result.selected_audio_path
    == (
        output_directory
        / "selected_speech.wav"
    )
)
        
        assert result.selected_audio_path.is_file()
        assert (
            result.feature_schema_version
            == "acoustic_features_v1"
        )

        assert result.feature_names
        assert result.feature_values

        assert len(
            result.feature_names
        ) == len(
            result.feature_values
        )

        assert len(
            result.feature_names
        ) == len(
            set(
                result.feature_names
            )
        )

        assert result.usable_speech_seconds >= (
            request.minimum_usable_speech_seconds
        )

        assert (
            result.usable_speech_seconds
            <= (
                request
                .maximum_analyzed_speech_seconds
                + 0.10
            )
        )

        assert (
            0.0
            < result.speech_ratio
            <= 1.0
        )

        assert result.reliability_score > 0.0

        _assert_finite_feature_values(
            result
        )

        _assert_selected_segments(
            result
        )
        _assert_selected_audio_artifact(
            result
        )
        _assert_feature_artifact(
            result
        )

        _assert_feature_metadata(
            result
        )

        _assert_acoustic_evidence(
            result
        )

        # Confirm that final serialization can be reconstructed
        # through the strict Pydantic result model.
        reconstructed_result = (
            AcousticAnalysisResult
            .model_validate(
                json.loads(
                    result_path.read_text(
                        encoding="utf-8"
                    )
                )
            )
        )

        assert (
            reconstructed_result
            == result
        )

    finally:
        get_settings.cache_clear()