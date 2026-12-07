import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf

from models.acoustic_models import (
    AcousticFeatureRequest,
    AcousticSpeechSegment,
)
from tools.acoustic.acoustic_feature_tool import (
    _add_summary_features,
    _finite_values,
    _summarize_values,
    extract_acoustic_features,
)


SAMPLE_RATE_HZ = 16_000
AUDIO_DURATION_SECONDS = 12.0
FEATURE_SCHEMA_VERSION = "acoustic_features_v1"


def _create_sine_wave(
    *,
    duration_seconds: float = AUDIO_DURATION_SECONDS,
    sample_rate_hz: int = SAMPLE_RATE_HZ,
    frequency_hz: float = 220.0,
    amplitude: float = 0.20,
) -> np.ndarray:
    """Create deterministic mono sine-wave audio."""

    sample_count = int(
        duration_seconds
        * sample_rate_hz
    )

    time_values = (
        np.arange(
            sample_count,
            dtype=np.float64,
        )
        / float(sample_rate_hz)
    )

    audio_data = (
        amplitude
        * np.sin(
            2.0
            * np.pi
            * frequency_hz
            * time_values
        )
    )

    return np.asarray(
        audio_data,
        dtype=np.float32,
    )


def _write_wav(
    *,
    output_path: Path,
    audio_data: np.ndarray,
    sample_rate_hz: int = SAMPLE_RATE_HZ,
) -> Path:
    """Write deterministic floating-point WAV audio."""

    sf.write(
        file=output_path,
        data=np.asarray(
            audio_data,
            dtype=np.float32,
        ),
        samplerate=sample_rate_hz,
        subtype="FLOAT",
    )

    return output_path


def _create_segment(
    *,
    segment_id: str,
    start_seconds: float,
    end_seconds: float,
) -> AcousticSpeechSegment:
    """Create one selected speech segment."""

    return AcousticSpeechSegment(
        segment_id=segment_id,
        start_seconds=start_seconds,
        end_seconds=end_seconds,
        duration_seconds=(
            end_seconds
            - start_seconds
        ),
        speech_probability=None,
        selected=True,
        rejection_reasons=[],
    )


def _create_selected_segments(
) -> list[AcousticSpeechSegment]:
    """Create valid non-overlapping selected segments."""

    return [
        _create_segment(
            segment_id="acoustic_segment_1",
            start_seconds=0.0,
            end_seconds=4.0,
        ),
        _create_segment(
            segment_id="acoustic_segment_2",
            start_seconds=5.0,
            end_seconds=9.0,
        ),
        _create_segment(
            segment_id="acoustic_segment_3",
            start_seconds=10.0,
            end_seconds=12.0,
        ),
    ]


def _create_request(
    *,
    audio_path: Path,
    output_directory: Path,
    selected_segments: (
        list[AcousticSpeechSegment] | None
    ) = None,
    **overrides: object,
) -> AcousticFeatureRequest:
    """Create a valid acoustic-feature request."""

    request_data: dict[str, object] = {
        "request_id": "agent4_feature_test",
        "audio_path": audio_path,
        "sample_rate_hz": SAMPLE_RATE_HZ,
        "audio_duration_seconds": (
            AUDIO_DURATION_SECONDS
        ),
        "selected_segments": (
            selected_segments
            if selected_segments is not None
            else _create_selected_segments()
        ),
        "feature_schema_version": (
            FEATURE_SCHEMA_VERSION
        ),
        "output_directory": (
            output_directory
        ),
    }

    request_data.update(
        overrides
    )

    return AcousticFeatureRequest(
        **request_data
    )


def _mock_pitch_result(
    frame_count: int = 100,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Create deterministic librosa.pyin output."""

    f0 = np.linspace(
        180.0,
        240.0,
        num=frame_count,
        dtype=np.float64,
    )

    voiced_flag = np.ones(
        frame_count,
        dtype=bool,
    )

    voiced_probability = np.full(
        frame_count,
        0.95,
        dtype=np.float64,
    )

    return (
        f0,
        voiced_flag,
        voiced_probability,
    )


def test_successful_feature_extraction(
    tmp_path: Path,
) -> None:
    """Valid selected speech should produce all feature groups."""

    audio_path = _write_wav(
        output_path=(
            tmp_path
            / "valid_audio.wav"
        ),
        audio_data=_create_sine_wave(),
    )

    output_directory = (
        tmp_path
        / "features"
    )

    with patch(
        (
            "tools.acoustic.acoustic_feature_tool"
            ".librosa.pyin"
        ),
        return_value=_mock_pitch_result(),
    ):
        result = extract_acoustic_features(
            _create_request(
                audio_path=audio_path,
                output_directory=(
                    output_directory
                ),
            )
        )

    assert result.status == "success"
    assert result.error is None

    assert (
        result.feature_schema_version
        == FEATURE_SCHEMA_VERSION
    )

    assert result.feature_count > 0

    assert (
        result.feature_count
        == len(result.feature_names)
    )

    assert (
        result.feature_count
        == len(result.feature_values)
    )

    assert (
        result.valid_feature_count
        == result.feature_count
    )

    assert result.missing_feature_count == 0

    assert result.feature_group_names == [
        "mfcc",
        "pitch",
        "energy",
        "timing",
        "spectral",
    ]

    assert result.selected_segment_ids == [
        "acoustic_segment_1",
        "acoustic_segment_2",
        "acoustic_segment_3",
    ]

    assert result.feature_artifact_path is not None
    assert result.feature_metadata_path is not None

    assert result.feature_artifact_path.is_file()
    assert result.feature_metadata_path.is_file()

    assert all(
        np.isfinite(
            result.feature_values
        )
    )

    assert len(result.feature_names) == len(
        set(result.feature_names)
    )


def test_feature_names_are_in_stable_order(
    tmp_path: Path,
) -> None:
    """Repeated extraction should preserve feature ordering."""

    audio_path = _write_wav(
        output_path=(
            tmp_path
            / "stable_audio.wav"
        ),
        audio_data=_create_sine_wave(),
    )

    with patch(
        (
            "tools.acoustic.acoustic_feature_tool"
            ".librosa.pyin"
        ),
        return_value=_mock_pitch_result(),
    ):
        first_result = extract_acoustic_features(
            _create_request(
                audio_path=audio_path,
                output_directory=(
                    tmp_path
                    / "first"
                ),
            )
        )

        second_result = extract_acoustic_features(
            _create_request(
                audio_path=audio_path,
                output_directory=(
                    tmp_path
                    / "second"
                ),
            )
        )

    assert first_result.status == "success"
    assert second_result.status == "success"

    assert (
        first_result.feature_names
        == second_result.feature_names
    )

    assert (
        first_result.feature_count
        == second_result.feature_count
    )


def test_mfcc_feature_schema_contains_required_families(
    tmp_path: Path,
) -> None:
    """MFCC, delta, and delta-delta features should exist."""

    audio_path = _write_wav(
        output_path=(
            tmp_path
            / "mfcc_audio.wav"
        ),
        audio_data=_create_sine_wave(),
    )

    with patch(
        (
            "tools.acoustic.acoustic_feature_tool"
            ".librosa.pyin"
        ),
        return_value=_mock_pitch_result(),
    ):
        result = extract_acoustic_features(
            _create_request(
                audio_path=audio_path,
                output_directory=(
                    tmp_path
                    / "mfcc_features"
                ),
            )
        )

    assert result.status == "success"

    feature_names = set(
        result.feature_names
    )

    assert "mfcc_01_mean" in feature_names
    assert "mfcc_13_p95" in feature_names

    assert (
        "mfcc_delta_01_mean"
        in feature_names
    )

    assert (
        "mfcc_delta_13_p95"
        in feature_names
    )

    assert (
        "mfcc_delta2_01_mean"
        in feature_names
    )

    assert (
        "mfcc_delta2_13_p95"
        in feature_names
    )


def test_pitch_features_are_recorded(
    tmp_path: Path,
) -> None:
    """Successful F0 extraction should mark pitch available."""

    audio_path = _write_wav(
        output_path=(
            tmp_path
            / "pitch_audio.wav"
        ),
        audio_data=_create_sine_wave(),
    )

    with patch(
        (
            "tools.acoustic.acoustic_feature_tool"
            ".librosa.pyin"
        ),
        return_value=_mock_pitch_result(),
    ):
        result = extract_acoustic_features(
            _create_request(
                audio_path=audio_path,
                output_directory=(
                    tmp_path
                    / "pitch_features"
                ),
            )
        )

    feature_map = dict(
        zip(
            result.feature_names,
            result.feature_values,
            strict=True,
        )
    )

    assert result.status == "success"

    assert (
        feature_map["pitch_available"]
        == 1.0
    )

    assert (
        feature_map[
            "pitch_voiced_frame_ratio"
        ]
        == pytest.approx(
            1.0,
            abs=1e-8,
        )
    )

    assert (
        feature_map[
            "pitch_mean_voiced_probability"
        ]
        == pytest.approx(
            0.95,
            abs=1e-8,
        )
    )

    assert (
        feature_map["pitch_f0_hz_mean"]
        == pytest.approx(
            210.0,
            abs=0.1,
        )
    )


def test_unavailable_pitch_returns_limited(
    tmp_path: Path,
) -> None:
    """No voiced F0 frames should produce a limited result."""

    audio_path = _write_wav(
        output_path=(
            tmp_path
            / "no_pitch_audio.wav"
        ),
        audio_data=_create_sine_wave(),
    )

    frame_count = 100

    with patch(
        (
            "tools.acoustic.acoustic_feature_tool"
            ".librosa.pyin"
        ),
        return_value=(
            np.full(
                frame_count,
                np.nan,
                dtype=np.float64,
            ),
            np.zeros(
                frame_count,
                dtype=bool,
            ),
            np.zeros(
                frame_count,
                dtype=np.float64,
            ),
        ),
    ):
        result = extract_acoustic_features(
            _create_request(
                audio_path=audio_path,
                output_directory=(
                    tmp_path
                    / "no_pitch_features"
                ),
            )
        )

    assert result.status == "limited"
    assert result.error is None

    feature_map = dict(
        zip(
            result.feature_names,
            result.feature_values,
            strict=True,
        )
    )

    assert (
        feature_map["pitch_available"]
        == 0.0
    )

    assert (
        feature_map["pitch_f0_hz_mean"]
        == 0.0
    )

    assert (
        feature_map["pitch_f0_hz_std"]
        == 0.0
    )

    assert (
        feature_map["pitch_f0_hz_range"]
        == 0.0
    )

    assert (
        feature_map[
            "pitch_voiced_frame_ratio"
        ]
        == 0.0
    )

    assert (
        feature_map[
            "pitch_mean_voiced_probability"
        ]
        == 0.0
    )

    assert any(
        "No reliable voiced F0 frames"
        in limitation
        for limitation
        in result.limitations
    )

    assert any(
        "pitch evidence is unavailable"
        in limitation.lower()
        for limitation
        in result.limitations
    )

    assert all(
        np.isfinite(
            result.feature_values
        )
    )
def test_pitch_extraction_failure_uses_fallback(
    tmp_path: Path,
) -> None:
    """A pyin failure should preserve other acoustic features."""

    audio_path = _write_wav(
        output_path=(
            tmp_path
            / "pitch_failure_audio.wav"
        ),
        audio_data=_create_sine_wave(),
    )

    with patch(
        (
            "tools.acoustic.acoustic_feature_tool"
            ".librosa.pyin"
        ),
        side_effect=ValueError(
            "Synthetic pitch failure."
        ),
    ):
        result = extract_acoustic_features(
            _create_request(
                audio_path=audio_path,
                output_directory=(
                    tmp_path
                    / "pitch_failure_features"
                ),
            )
        )

    assert result.status == "limited"
    assert result.error is None

    feature_map = dict(
        zip(
            result.feature_names,
            result.feature_values,
            strict=True,
        )
    )

    assert (
        feature_map["pitch_available"]
        == 0.0
    )

    assert any(
        "Pitch extraction failed"
        in warning
        for warning
        in result.warnings
    )


def test_npz_artifact_matches_structured_result(
    tmp_path: Path,
) -> None:
    """Saved NPZ data should match the returned feature result."""

    audio_path = _write_wav(
        output_path=(
            tmp_path
            / "npz_audio.wav"
        ),
        audio_data=_create_sine_wave(),
    )

    with patch(
        (
            "tools.acoustic.acoustic_feature_tool"
            ".librosa.pyin"
        ),
        return_value=_mock_pitch_result(),
    ):
        result = extract_acoustic_features(
            _create_request(
                audio_path=audio_path,
                output_directory=(
                    tmp_path
                    / "npz_features"
                ),
            )
        )

    assert result.feature_artifact_path is not None

    with np.load(
        result.feature_artifact_path,
        allow_pickle=False,
    ) as artifact:
        artifact_names = (
            artifact["feature_names"]
            .astype(str)
            .reshape(-1)
            .tolist()
        )

        artifact_values = np.asarray(
            artifact["feature_values"],
            dtype=np.float64,
        ).reshape(-1)

        artifact_segment_ids = (
            artifact["selected_segment_ids"]
            .astype(str)
            .reshape(-1)
            .tolist()
        )

        artifact_schema = (
            artifact[
                "feature_schema_version"
            ]
            .astype(str)
            .reshape(-1)
            .tolist()
        )

        artifact_sample_rate = (
            np.asarray(
                artifact["sample_rate_hz"]
            )
            .reshape(-1)
            .tolist()
        )

    assert (
        artifact_names
        == result.feature_names
    )

    assert np.allclose(
        artifact_values,
        np.asarray(
            result.feature_values,
            dtype=np.float64,
        ),
    )

    assert (
        artifact_segment_ids
        == result.selected_segment_ids
    )

    assert artifact_schema == [
        FEATURE_SCHEMA_VERSION
    ]

    assert artifact_sample_rate == [
        SAMPLE_RATE_HZ
    ]


def test_json_metadata_matches_result(
    tmp_path: Path,
) -> None:
    """Readable metadata should match the returned feature result."""

    audio_path = _write_wav(
        output_path=(
            tmp_path
            / "json_audio.wav"
        ),
        audio_data=_create_sine_wave(),
    )

    with patch(
        (
            "tools.acoustic.acoustic_feature_tool"
            ".librosa.pyin"
        ),
        return_value=_mock_pitch_result(),
    ):
        result = extract_acoustic_features(
            _create_request(
                audio_path=audio_path,
                output_directory=(
                    tmp_path
                    / "json_features"
                ),
            )
        )

    assert result.feature_metadata_path is not None

    metadata = json.loads(
        result.feature_metadata_path.read_text(
            encoding="utf-8"
        )
    )

    assert (
        metadata["request_id"]
        == "agent4_feature_test"
    )

    assert (
        metadata[
            "feature_schema_version"
        ]
        == FEATURE_SCHEMA_VERSION
    )

    assert (
        metadata["feature_count"]
        == result.feature_count
    )

    assert (
        metadata["selected_segment_ids"]
        == result.selected_segment_ids
    )

    assert (
        list(metadata["features"])
        == result.feature_names
    )


def test_timing_features_use_selected_segments(
    tmp_path: Path,
) -> None:
    """Timing summaries should reflect VAD-selected intervals."""

    audio_path = _write_wav(
        output_path=(
            tmp_path
            / "timing_audio.wav"
        ),
        audio_data=_create_sine_wave(),
    )

    with patch(
        (
            "tools.acoustic.acoustic_feature_tool"
            ".librosa.pyin"
        ),
        return_value=_mock_pitch_result(),
    ):
        result = extract_acoustic_features(
            _create_request(
                audio_path=audio_path,
                output_directory=(
                    tmp_path
                    / "timing_features"
                ),
            )
        )

    feature_map = dict(
        zip(
            result.feature_names,
            result.feature_values,
            strict=True,
        )
    )

    assert (
        feature_map[
            "timing_usable_speech_seconds"
        ]
        == pytest.approx(
            10.0,
            abs=0.01,
        )
    )

    assert (
        feature_map[
            "timing_selected_segment_count"
        ]
        == 3.0
    )

    assert (
        feature_map[
            "timing_pause_count"
        ]
        == 2.0
    )

    assert (
        feature_map[
            "timing_total_pause_seconds"
        ]
        == pytest.approx(
            2.0,
            abs=0.01,
        )
    )


def test_missing_audio_returns_terminal_failure(
    tmp_path: Path,
) -> None:
    """A missing WAV file should return a controlled error."""

    result = extract_acoustic_features(
        _create_request(
            audio_path=(
                tmp_path
                / "missing.wav"
            ),
            output_directory=(
                tmp_path
                / "missing_features"
            ),
        )
    )

    assert result.status == "terminal_failure"
    assert result.error is not None

    assert (
        result.error.error_code
        == "AUDIO_FILE_NOT_FOUND"
    )


def test_empty_audio_file_returns_terminal_failure(
    tmp_path: Path,
) -> None:
    """An empty WAV file should return AUDIO_FILE_EMPTY."""

    audio_path = (
        tmp_path
        / "empty.wav"
    )

    audio_path.write_bytes(
        b""
    )

    result = extract_acoustic_features(
        _create_request(
            audio_path=audio_path,
            output_directory=(
                tmp_path
                / "empty_features"
            ),
        )
    )

    assert result.status == "terminal_failure"
    assert result.error is not None

    assert (
        result.error.error_code
        == "AUDIO_FILE_EMPTY"
    )


def test_corrupted_audio_returns_decode_failure(
    tmp_path: Path,
) -> None:
    """A corrupted WAV should return AUDIO_DECODE_FAILED."""

    audio_path = (
        tmp_path
        / "corrupted.wav"
    )

    audio_path.write_bytes(
        b"This is not a valid WAV file."
    )

    result = extract_acoustic_features(
        _create_request(
            audio_path=audio_path,
            output_directory=(
                tmp_path
                / "corrupted_features"
            ),
        )
    )

    assert result.status == "terminal_failure"
    assert result.error is not None

    assert (
        result.error.error_code
        == "AUDIO_DECODE_FAILED"
    )


def test_wrong_sample_rate_returns_terminal_failure(
    tmp_path: Path,
) -> None:
    """The tool should enforce the 16 kHz audio contract."""

    audio_path = _write_wav(
        output_path=(
            tmp_path
            / "wrong_rate.wav"
        ),
        audio_data=_create_sine_wave(
            sample_rate_hz=8_000,
        ),
        sample_rate_hz=8_000,
    )

    result = extract_acoustic_features(
        _create_request(
            audio_path=audio_path,
            output_directory=(
                tmp_path
                / "wrong_rate_features"
            ),
        )
    )

    assert result.status == "terminal_failure"
    assert result.error is not None

    assert (
        result.error.error_code
        == "INVALID_SAMPLE_RATE"
    )


def test_stereo_audio_returns_terminal_failure(
    tmp_path: Path,
) -> None:
    """Stereo input should violate the mono-audio contract."""

    audio_path = (
        tmp_path
        / "stereo.wav"
    )

    mono_audio = _create_sine_wave()

    stereo_audio = np.column_stack(
        (
            mono_audio,
            mono_audio,
        )
    ).astype(
        np.float32
    )

    _write_wav(
        output_path=audio_path,
        audio_data=stereo_audio,
    )

    result = extract_acoustic_features(
        _create_request(
            audio_path=audio_path,
            output_directory=(
                tmp_path
                / "stereo_features"
            ),
        )
    )

    assert result.status == "terminal_failure"
    assert result.error is not None

    assert (
        result.error.error_code
        == "INVALID_CHANNEL_COUNT"
    )


def test_non_finite_audio_returns_terminal_failure(
    tmp_path: Path,
) -> None:
    """NaN and infinity should be rejected before extraction."""

    audio_path = _write_wav(
        output_path=(
            tmp_path
            / "non_finite.wav"
        ),
        audio_data=_create_sine_wave(),
    )

    invalid_audio = (
        _create_sine_wave()
        .reshape(-1, 1)
    )

    invalid_audio[10, 0] = np.nan
    invalid_audio[20, 0] = np.inf

    with patch(
        (
            "tools.acoustic.acoustic_feature_tool"
            ".sf.read"
        ),
        return_value=(
            invalid_audio,
            SAMPLE_RATE_HZ,
        ),
    ):
        result = extract_acoustic_features(
            _create_request(
                audio_path=audio_path,
                output_directory=(
                    tmp_path
                    / "non_finite_features"
                ),
            )
        )

    assert result.status == "terminal_failure"
    assert result.error is not None

    assert (
        result.error.error_code
        == "NON_FINITE_AUDIO_SAMPLES"
    )


def test_segment_outside_audio_is_rejected_by_request_model(
    tmp_path: Path,
) -> None:
    """Segments cannot extend beyond the declared audio."""

    audio_path = (
        tmp_path
        / "audio.wav"
    )

    invalid_segment = _create_segment(
        segment_id="outside_segment",
        start_seconds=11.0,
        end_seconds=13.0,
    )

    with pytest.raises(
        ValueError,
        match="outside the audio duration",
    ):
        _create_request(
            audio_path=audio_path,
            output_directory=(
                tmp_path
                / "features"
            ),
            selected_segments=[
                invalid_segment
            ],
        )


def test_duplicate_segment_ids_are_rejected(
    tmp_path: Path,
) -> None:
    """Selected segment IDs must be unique."""

    audio_path = (
        tmp_path
        / "audio.wav"
    )

    segments = [
        _create_segment(
            segment_id="duplicate_segment",
            start_seconds=0.0,
            end_seconds=2.0,
        ),
        _create_segment(
            segment_id="duplicate_segment",
            start_seconds=3.0,
            end_seconds=5.0,
        ),
    ]

    with pytest.raises(
        ValueError,
        match="segment IDs must be unique",
    ):
        _create_request(
            audio_path=audio_path,
            output_directory=(
                tmp_path
                / "features"
            ),
            selected_segments=segments,
        )


def test_mfcc_failure_returns_terminal_failure(
    tmp_path: Path,
) -> None:
    """Required MFCC failure should stop feature extraction."""

    audio_path = _write_wav(
        output_path=(
            tmp_path
            / "mfcc_failure.wav"
        ),
        audio_data=_create_sine_wave(),
    )

    with patch(
        (
            "tools.acoustic.acoustic_feature_tool"
            "._extract_mfcc_features"
        ),
        side_effect=ValueError(
            "Synthetic MFCC failure."
        ),
    ):
        result = extract_acoustic_features(
            _create_request(
                audio_path=audio_path,
                output_directory=(
                    tmp_path
                    / "mfcc_failure_features"
                ),
            )
        )

    assert result.status == "terminal_failure"
    assert result.error is not None

    assert (
        result.error.error_code
        == "MFCC_EXTRACTION_FAILED"
    )


def test_energy_failure_returns_terminal_failure(
    tmp_path: Path,
) -> None:
    """Required energy failure should stop extraction."""

    audio_path = _write_wav(
        output_path=(
            tmp_path
            / "energy_failure.wav"
        ),
        audio_data=_create_sine_wave(),
    )

    with (
        patch(
            (
                "tools.acoustic.acoustic_feature_tool"
                ".librosa.pyin"
            ),
            return_value=_mock_pitch_result(),
        ),
        patch(
            (
                "tools.acoustic.acoustic_feature_tool"
                "._extract_energy_features"
            ),
            side_effect=ValueError(
                "Synthetic energy failure."
            ),
        ),
    ):
        result = extract_acoustic_features(
            _create_request(
                audio_path=audio_path,
                output_directory=(
                    tmp_path
                    / "energy_failure_features"
                ),
            )
        )

    assert result.status == "terminal_failure"
    assert result.error is not None

    assert (
        result.error.error_code
        == "ENERGY_EXTRACTION_FAILED"
    )


def test_timing_failure_returns_terminal_failure(
    tmp_path: Path,
) -> None:
    """Required timing failure should stop extraction."""

    audio_path = _write_wav(
        output_path=(
            tmp_path
            / "timing_failure.wav"
        ),
        audio_data=_create_sine_wave(),
    )

    with (
        patch(
            (
                "tools.acoustic.acoustic_feature_tool"
                ".librosa.pyin"
            ),
            return_value=_mock_pitch_result(),
        ),
        patch(
            (
                "tools.acoustic.acoustic_feature_tool"
                "._extract_timing_features"
            ),
            side_effect=ValueError(
                "Synthetic timing failure."
            ),
        ),
    ):
        result = extract_acoustic_features(
            _create_request(
                audio_path=audio_path,
                output_directory=(
                    tmp_path
                    / "timing_failure_features"
                ),
            )
        )

    assert result.status == "terminal_failure"
    assert result.error is not None

    assert (
        result.error.error_code
        == "TIMING_EXTRACTION_FAILED"
    )


def test_spectral_failure_returns_terminal_failure(
    tmp_path: Path,
) -> None:
    """Required spectral failure should stop extraction."""

    audio_path = _write_wav(
        output_path=(
            tmp_path
            / "spectral_failure.wav"
        ),
        audio_data=_create_sine_wave(),
    )

    with (
        patch(
            (
                "tools.acoustic.acoustic_feature_tool"
                ".librosa.pyin"
            ),
            return_value=_mock_pitch_result(),
        ),
        patch(
            (
                "tools.acoustic.acoustic_feature_tool"
                "._extract_spectral_features"
            ),
            side_effect=ValueError(
                "Synthetic spectral failure."
            ),
        ),
    ):
        result = extract_acoustic_features(
            _create_request(
                audio_path=audio_path,
                output_directory=(
                    tmp_path
                    / "spectral_failure_features"
                ),
            )
        )

    assert result.status == "terminal_failure"
    assert result.error is not None

    assert (
        result.error.error_code
        == "SPECTRAL_EXTRACTION_FAILED"
    )


def test_artifact_write_failure_is_retryable(
    tmp_path: Path,
) -> None:
    """Temporary artifact-write failure should be retryable."""

    audio_path = _write_wav(
        output_path=(
            tmp_path
            / "artifact_failure.wav"
        ),
        audio_data=_create_sine_wave(),
    )

    with (
        patch(
            (
                "tools.acoustic.acoustic_feature_tool"
                ".librosa.pyin"
            ),
            return_value=_mock_pitch_result(),
        ),
        patch(
            (
                "tools.acoustic.acoustic_feature_tool"
                "._write_feature_artifacts"
            ),
            side_effect=OSError(
                "Synthetic artifact failure."
            ),
        ),
    ):
        result = extract_acoustic_features(
            _create_request(
                audio_path=audio_path,
                output_directory=(
                    tmp_path
                    / "artifact_failure_features"
                ),
            )
        )

    assert result.status == "retryable_failure"
    assert result.error is not None

    assert (
        result.error.error_code
        == "FEATURE_ARTIFACT_WRITE_FAILED"
    )

    assert result.error.retryable is True


def test_finite_values_filters_nan_and_infinity() -> None:
    """The finite-value helper should remove invalid numbers."""

    result = _finite_values(
        np.asarray(
            [
                1.0,
                np.nan,
                2.0,
                np.inf,
                -np.inf,
                3.0,
            ],
            dtype=np.float64,
        )
    )

    assert result.tolist() == [
        1.0,
        2.0,
        3.0,
    ]


def test_summarize_values_returns_expected_statistics() -> None:
    """The summary helper should calculate stable statistics."""

    summary = _summarize_values(
        np.asarray(
            [
                1.0,
                2.0,
                3.0,
                4.0,
                5.0,
            ],
            dtype=np.float64,
        )
    )

    assert summary is not None

    assert summary["mean"] == pytest.approx(
        3.0
    )

    assert summary["median"] == pytest.approx(
        3.0
    )

    assert summary["std"] == pytest.approx(
        np.std(
            [
                1.0,
                2.0,
                3.0,
                4.0,
                5.0,
            ]
        )
    )

    assert summary["p05"] == pytest.approx(
        1.2
    )

    assert summary["p95"] == pytest.approx(
        4.8
    )


def test_summarize_values_returns_none_without_finite_values(
) -> None:
    """A completely invalid array should have no summary."""

    result = _summarize_values(
        np.asarray(
            [
                np.nan,
                np.inf,
                -np.inf,
            ],
            dtype=np.float64,
        )
    )

    assert result is None


def test_add_summary_features_preserves_order() -> None:
    """Summary features should follow the registered order."""

    feature_map: dict[str, float] = {}

    added = _add_summary_features(
        feature_map=feature_map,
        prefix="test_feature",
        values=np.asarray(
            [
                1.0,
                2.0,
                3.0,
            ],
            dtype=np.float64,
        ),
    )

    assert added is True

    assert list(feature_map) == [
        "test_feature_mean",
        "test_feature_std",
        "test_feature_median",
        "test_feature_p05",
        "test_feature_p95",
    ]