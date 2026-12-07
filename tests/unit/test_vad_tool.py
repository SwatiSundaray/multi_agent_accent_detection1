from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import soundfile as sf

from models.acoustic_models import (
    VadRequest,
)
from tools.acoustic.vad_tool import (
    _build_segments,
    _calculate_temporal_coverage,
    _merge_close_intervals,
    _normalize_raw_intervals,
    _split_long_interval,
    detect_speech_segments,
)

SAMPLE_RATE_HZ = 16_000
AUDIO_DURATION_SECONDS = 120.0


def _write_wav(
    *,
    output_path: Path,
    duration_seconds: float = AUDIO_DURATION_SECONDS,
    sample_rate_hz: int = SAMPLE_RATE_HZ,
    channels: int = 1,
    amplitude: float = 0.20,
) -> Path:
    """Write deterministic WAV audio for a unit test."""

    sample_count = int(
        duration_seconds
        * sample_rate_hz
    )

    time_values = (
        np.arange(
            sample_count,
            dtype=np.float64,
        )
        / sample_rate_hz
    )

    mono_audio = (
        amplitude
        * np.sin(
            2.0
            * np.pi
            * 220.0
            * time_values
        )
    ).astype(
        np.float32
    )

    if channels == 1:
        audio_data = mono_audio

    elif channels == 2:
        audio_data = np.column_stack(
            (
                mono_audio,
                mono_audio,
            )
        ).astype(
            np.float32
        )

    else:
        raise ValueError(
            "Test helper supports only one or two channels."
        )

    sf.write(
        file=output_path,
        data=audio_data,
        samplerate=sample_rate_hz,
        subtype="FLOAT",
    )

    return output_path


def _create_request(
    audio_path: Path,
    **overrides: object,
) -> VadRequest:
    """Create a valid VAD request."""

    request_data: dict[str, object] = {
        "audio_path": audio_path,
        "sample_rate_hz": SAMPLE_RATE_HZ,
        "audio_duration_seconds": (
            AUDIO_DURATION_SECONDS
        ),
        "minimum_raw_speech_seconds": 0.50,
        "minimum_selected_segment_seconds": 1.50,
        "maximum_selected_segment_seconds": 15.0,
        "merge_gap_seconds": 0.25,
        "minimum_usable_speech_seconds": 10.0,
        "target_usable_speech_seconds": 30.0,
        "maximum_analyzed_speech_seconds": 60.0,
    }

    request_data.update(
        overrides
    )

    return VadRequest(
        **request_data
    )


def _run_with_mocked_timestamps(
    *,
    request: VadRequest,
    raw_timestamps: list[
        dict[str, float]
    ],
):
    """Run the VAD tool with mocked Silero output."""

    fake_model = MagicMock(
        name="silero_vad_model"
    )

    with patch(
        "tools.acoustic.vad_tool._load_vad_model",
        return_value=fake_model,
    ):
        with patch(
            (
                "tools.acoustic.vad_tool"
                ".get_speech_timestamps"
            ),
            return_value=raw_timestamps,
        ) as timestamp_mock:
            result = detect_speech_segments(
                request
            )

    return (
        result,
        timestamp_mock,
    )


def test_success_with_target_speech_duration(
    tmp_path: Path,
) -> None:
    """At least 30 seconds of selected speech should succeed."""

    audio_path = _write_wav(
        output_path=(
            tmp_path
            / "success_audio.wav"
        )
    )

    raw_timestamps = [
        {
            "start": 2.0,
            "end": 12.0,
        },
        {
            "start": 20.0,
            "end": 30.0,
        },
        {
            "start": 40.0,
            "end": 50.0,
        },
    ]

    result, timestamp_mock = (
        _run_with_mocked_timestamps(
            request=_create_request(
                audio_path
            ),
            raw_timestamps=raw_timestamps,
        )
    )

    assert result.status == "success"
    assert result.error is None

    assert result.usable_speech_seconds == pytest.approx(
        30.0,
        abs=0.01,
    )

    assert result.speech_ratio == pytest.approx(
        0.25,
        abs=0.001,
    )

    assert len(
        result.selected_segment_ids
    ) == 3

    assert all(
        segment.selected
        for segment in result.segments
    )

    timestamp_mock.assert_called_once()

    call_arguments = (
        timestamp_mock.call_args.kwargs
    )

    assert (
        call_arguments["sampling_rate"]
        == SAMPLE_RATE_HZ
    )

    assert (
        call_arguments["return_seconds"]
        is True
    )


def test_limited_when_speech_is_below_target(
    tmp_path: Path,
) -> None:
    """Speech above minimum but below target should be limited."""

    audio_path = _write_wav(
        output_path=(
            tmp_path
            / "limited_audio.wav"
        )
    )

    result, _ = _run_with_mocked_timestamps(
        request=_create_request(
            audio_path
        ),
        raw_timestamps=[
            {
                "start": 2.0,
                "end": 8.0,
            },
            {
                "start": 15.0,
                "end": 21.0,
            },
        ],
    )

    assert result.status == "limited"
    assert result.error is None

    assert result.usable_speech_seconds == pytest.approx(
        12.0,
        abs=0.01,
    )

    assert any(
        "below the preferred target"
        in limitation
        for limitation
        in result.limitations
    )


def test_insufficient_when_speech_is_below_minimum(
    tmp_path: Path,
) -> None:
    """Speech below ten seconds should be insufficient."""

    audio_path = _write_wav(
        output_path=(
            tmp_path
            / "insufficient_audio.wav"
        )
    )

    result, _ = _run_with_mocked_timestamps(
        request=_create_request(
            audio_path
        ),
        raw_timestamps=[
            {
                "start": 2.0,
                "end": 6.0,
            },
            {
                "start": 10.0,
                "end": 14.0,
            },
        ],
    )

    assert (
        result.status
        == "insufficient_speech"
    )

    assert result.error is None

    assert result.usable_speech_seconds == pytest.approx(
        8.0,
        abs=0.01,
    )

    assert any(
        "below the minimum required"
        in limitation
        for limitation
        in result.limitations
    )


def test_no_detected_speech_returns_insufficient(
    tmp_path: Path,
) -> None:
    """An empty Silero result should be controlled."""

    audio_path = _write_wav(
        output_path=(
            tmp_path
            / "no_speech_audio.wav"
        )
    )

    result, _ = _run_with_mocked_timestamps(
        request=_create_request(
            audio_path
        ),
        raw_timestamps=[],
    )

    assert (
        result.status
        == "insufficient_speech"
    )

    assert result.error is None
    assert result.segments == []
    assert result.selected_segment_ids == []
    assert result.usable_speech_seconds == 0.0
    assert result.speech_ratio == 0.0

    assert any(
        "did not detect usable speech"
        in limitation
        for limitation
        in result.limitations
    )


def test_short_fragments_are_rejected(
    tmp_path: Path,
) -> None:
    """Intervals below 1.5 seconds should not be selected."""

    audio_path = _write_wav(
        output_path=(
            tmp_path
            / "short_fragments.wav"
        )
    )

    result, _ = _run_with_mocked_timestamps(
        request=_create_request(
            audio_path,
            minimum_usable_speech_seconds=2.0,
            target_usable_speech_seconds=4.0,
        ),
        raw_timestamps=[
            {
                "start": 2.0,
                "end": 2.8,
            },
            {
                "start": 10.0,
                "end": 11.2,
            },
            {
                "start": 20.0,
                "end": 23.0,
            },
        ],
    )

    rejected_segments = [
        segment
        for segment in result.segments
        if not segment.selected
    ]

    selected_segments = [
        segment
        for segment in result.segments
        if segment.selected
    ]

    assert len(rejected_segments) == 2
    assert len(selected_segments) == 1

    assert all(
        segment.rejection_reasons
        for segment in rejected_segments
    )

    assert any(
        "too short"
        in reason
        for segment in rejected_segments
        for reason in segment.rejection_reasons
    )


def test_close_intervals_are_merged(
    tmp_path: Path,
) -> None:
    """Intervals separated by 0.25 seconds or less should merge."""

    audio_path = _write_wav(
        output_path=(
            tmp_path
            / "merged_intervals.wav"
        )
    )

    result, _ = _run_with_mocked_timestamps(
        request=_create_request(
            audio_path,
            minimum_usable_speech_seconds=5.0,
            target_usable_speech_seconds=10.0,
        ),
        raw_timestamps=[
            {
                "start": 2.0,
                "end": 5.0,
            },
            {
                "start": 5.20,
                "end": 9.0,
            },
        ],
    )

    assert len(result.segments) == 1

    segment = result.segments[0]

    assert segment.start_seconds == pytest.approx(
        2.0,
        abs=0.01,
    )

    assert segment.end_seconds == pytest.approx(
        9.0,
        abs=0.01,
    )

    assert segment.duration_seconds == pytest.approx(
        7.0,
        abs=0.01,
    )


def test_intervals_outside_merge_gap_remain_separate(
    tmp_path: Path,
) -> None:
    """Intervals separated by more than the gap should remain separate."""

    audio_path = _write_wav(
        output_path=(
            tmp_path
            / "separate_intervals.wav"
        )
    )

    result, _ = _run_with_mocked_timestamps(
        request=_create_request(
            audio_path,
            minimum_usable_speech_seconds=5.0,
            target_usable_speech_seconds=10.0,
        ),
        raw_timestamps=[
            {
                "start": 2.0,
                "end": 5.0,
            },
            {
                "start": 5.50,
                "end": 9.0,
            },
        ],
    )

    assert len(result.segments) == 2


def test_long_interval_is_split(
    tmp_path: Path,
) -> None:
    """An interval longer than 15 seconds should be split."""

    audio_path = _write_wav(
        output_path=(
            tmp_path
            / "long_interval.wav"
        )
    )

    result, _ = _run_with_mocked_timestamps(
        request=_create_request(
            audio_path,
            minimum_usable_speech_seconds=20.0,
            target_usable_speech_seconds=30.0,
        ),
        raw_timestamps=[
            {
                "start": 10.0,
                "end": 45.0,
            },
        ],
    )

    selected_segments = [
        segment
        for segment in result.segments
        if segment.selected
    ]

    assert len(selected_segments) == 3

    durations = [
        segment.duration_seconds
        for segment in selected_segments
    ]

    assert durations == pytest.approx(
        [
            15.0,
            15.0,
            5.0,
        ],
        abs=0.01,
    )


def test_selection_is_capped_at_maximum_duration(
    tmp_path: Path,
) -> None:
    """Selected speech must not exceed the 60-second budget."""

    audio_path = _write_wav(
        output_path=(
            tmp_path
            / "budget_audio.wav"
        )
    )

    raw_timestamps = [
        {
            "start": float(
                interval_index * 10
            ),
            "end": float(
                interval_index * 10 + 8
            ),
        }
        for interval_index in range(10)
    ]

    result, _ = _run_with_mocked_timestamps(
        request=_create_request(
            audio_path,
            maximum_analyzed_speech_seconds=60.0,
        ),
        raw_timestamps=raw_timestamps,
    )

    assert result.status == "success"

    assert (
        result.usable_speech_seconds
        == pytest.approx(
            60.0,
            abs=0.01,
        )
    )

    assert (
        result.usable_speech_seconds
        <= 60.0
    )

    assert any(
        "maximum analyzed-speech duration"
        in warning
        for warning in result.warnings
    )

    rejected_reasons = [
        reason
        for segment in result.segments
        if not segment.selected
        for reason in segment.rejection_reasons
    ]

    assert any(
        (
            "distributed temporal policy"
            in reason
            and (
                "analyzed-speech budget was reached"
                in reason
            )
        )
        for reason in rejected_reasons
    )


def test_final_segment_may_be_truncated_to_budget(
    tmp_path: Path,
) -> None:
    """A segment may be shortened to consume remaining budget."""

    audio_path = _write_wav(
        output_path=(
            tmp_path
            / "truncated_budget_audio.wav"
        )
    )

    result, _ = _run_with_mocked_timestamps(
        request=_create_request(
            audio_path,
            maximum_analyzed_speech_seconds=20.0,
            target_usable_speech_seconds=20.0,
            minimum_usable_speech_seconds=10.0,
        ),
        raw_timestamps=[
            {
                "start": 0.0,
                "end": 15.0,
            },
            {
                "start": 20.0,
                "end": 30.0,
            },
        ],
    )

    assert result.usable_speech_seconds == pytest.approx(
        20.0,
        abs=0.01,
    )

    selected_segments = [
        segment
        for segment in result.segments
        if segment.selected
    ]

    assert len(selected_segments) == 2

    assert (
        selected_segments[1]
        .duration_seconds
        == pytest.approx(
            5.0,
            abs=0.01,
        )
    )

    assert (
        selected_segments[1]
        .end_seconds
        == pytest.approx(
            25.0,
            abs=0.01,
        )
    )

def test_normalize_raw_intervals_rejects_non_finite_values() -> None:
    """NaN and infinity must not produce VAD intervals."""

    result = _normalize_raw_intervals(
        [
            {
                "start": float("nan"),
                "end": 5.0,
            },
            {
                "start": 2.0,
                "end": float("inf"),
            },
            {
                "start": 6.0,
                "end": 10.0,
            },
        ],
        sample_rate_hz=SAMPLE_RATE_HZ,
        audio_duration_seconds=20.0,
    )

    assert result == [
        (
            6.0,
            10.0,
        )
    ]



def test_invalid_timestamps_return_terminal_failure(
    tmp_path: Path,
) -> None:
    """Malformed timestamps should be rejected."""

    audio_path = _write_wav(
        output_path=(
            tmp_path
            / "invalid_timestamps.wav"
        )
    )

    result, _ = _run_with_mocked_timestamps(
        request=_create_request(
            audio_path
        ),
        raw_timestamps=[
            {
                "start": 10.0,
                "end": 5.0,
            },
            {
                "start": -4.0,
                "end": -1.0,
            },
        ],
    )

    assert result.status == "terminal_failure"
    assert result.error is not None

    assert (
        result.error.error_code
        == "INVALID_SPEECH_TIMESTAMPS"
    )


def test_malformed_timestamp_items_are_ignored(
    tmp_path: Path,
) -> None:
    """Malformed entries should be ignored when a valid one remains."""

    audio_path = _write_wav(
        output_path=(
            tmp_path
            / "mixed_timestamps.wav"
        )
    )

    raw_timestamps = [
        {
            "start": 2.0,
            "end": 12.0,
        },
        {
            "start": 15.0,
        },
        {
            "start": True,
            "end": 20.0,
        },
    ]

    result, _ = _run_with_mocked_timestamps(
        request=_create_request(
            audio_path,
            minimum_usable_speech_seconds=5.0,
            target_usable_speech_seconds=10.0,
        ),
        raw_timestamps=raw_timestamps,
    )

    assert result.status == "success"
    assert len(result.segments) == 1


def test_missing_audio_returns_terminal_failure(
    tmp_path: Path,
) -> None:
    """A missing WAV file should return a controlled error."""

    audio_path = (
        tmp_path
        / "missing.wav"
    )

    result = detect_speech_segments(
        _create_request(
            audio_path
        )
    )

    assert result.status == "terminal_failure"
    assert result.error is not None

    assert (
        result.error.error_code
        == "AUDIO_FILE_NOT_FOUND"
    )


def test_directory_path_returns_terminal_failure(
    tmp_path: Path,
) -> None:
    """A directory should not be accepted as audio."""

    audio_path = (
        tmp_path
        / "directory.wav"
    )

    audio_path.mkdir()

    result = detect_speech_segments(
        _create_request(
            audio_path
        )
    )

    assert result.status == "terminal_failure"
    assert result.error is not None

    assert (
        result.error.error_code
        == "INVALID_AUDIO_PATH"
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

    result = detect_speech_segments(
        _create_request(
            audio_path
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

    result = detect_speech_segments(
        _create_request(
            audio_path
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
    """A non-16 kHz file should violate the VAD contract."""

    audio_path = _write_wav(
        output_path=(
            tmp_path
            / "wrong_rate.wav"
        ),
        sample_rate_hz=8_000,
    )

    result = detect_speech_segments(
        _create_request(
            audio_path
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
    """Stereo input should violate the mono VAD contract."""

    audio_path = _write_wav(
        output_path=(
            tmp_path
            / "stereo.wav"
        ),
        channels=2,
    )

    result = detect_speech_segments(
        _create_request(
            audio_path
        )
    )

    assert result.status == "terminal_failure"
    assert result.error is not None

    assert (
        result.error.error_code
        == "INVALID_CHANNEL_COUNT"
    )


def test_non_finite_samples_return_terminal_failure(
    tmp_path: Path,
) -> None:
    """Non-finite samples should be rejected before inference."""

    audio_path = _write_wav(
        output_path=(
            tmp_path
            / "non_finite.wav"
        )
    )

    sample_count = int(
        AUDIO_DURATION_SECONDS
        * SAMPLE_RATE_HZ
    )

    invalid_audio = np.zeros(
        (
            sample_count,
            1,
        ),
        dtype=np.float32,
    )

    invalid_audio[10, 0] = np.nan
    invalid_audio[20, 0] = np.inf

    with patch(
        "tools.acoustic.vad_tool.sf.read",
        return_value=(
            invalid_audio,
            SAMPLE_RATE_HZ,
        ),
    ):
        result = detect_speech_segments(
            _create_request(
                audio_path
            )
        )

    assert result.status == "terminal_failure"
    assert result.error is not None

    assert (
        result.error.error_code
        == "NON_FINITE_AUDIO_SAMPLES"
    )

    assert (
        result.error.details[
            "non_finite_sample_count"
        ]
        == 2
    )


def test_soundfile_read_failure_returns_decode_error(
    tmp_path: Path,
) -> None:
    """A SoundFile read exception should be controlled."""

    audio_path = _write_wav(
        output_path=(
            tmp_path
            / "read_failure.wav"
        )
    )

    with patch(
        "tools.acoustic.vad_tool.sf.read",
        side_effect=RuntimeError(
            "Synthetic SoundFile failure."
        ),
    ):
        result = detect_speech_segments(
            _create_request(
                audio_path
            )
        )

    assert result.status == "terminal_failure"
    assert result.error is not None

    assert (
        result.error.error_code
        == "AUDIO_DECODE_FAILED"
    )


def test_model_load_failure_returns_terminal_failure(
    tmp_path: Path,
) -> None:
    """A Silero model-load failure should be controlled."""

    audio_path = _write_wav(
        output_path=(
            tmp_path
            / "model_failure.wav"
        )
    )

    with patch(
        "tools.acoustic.vad_tool._load_vad_model",
        side_effect=RuntimeError(
            "The Silero VAD model could not be loaded."
        ),
    ):
        result = detect_speech_segments(
            _create_request(
                audio_path
            )
        )

    assert result.status == "terminal_failure"
    assert result.error is not None

    assert (
        result.error.error_code
        == "VAD_MODEL_LOAD_FAILED"
    )


def test_missing_silero_package_returns_terminal_failure(
    tmp_path: Path,
) -> None:
    """A missing Silero package should use its specific code."""

    audio_path = _write_wav(
        output_path=(
            tmp_path
            / "missing_package.wav"
        )
    )

    with patch(
        "tools.acoustic.vad_tool._load_vad_model",
        side_effect=RuntimeError(
            "The silero-vad package is not available."
        ),
    ):
        result = detect_speech_segments(
            _create_request(
                audio_path
            )
        )

    assert result.status == "terminal_failure"
    assert result.error is not None

    assert (
        result.error.error_code
        == "SILERO_VAD_NOT_AVAILABLE"
    )


def test_vad_processing_failure_is_retryable(
    tmp_path: Path,
) -> None:
    """A temporary inference error should be retryable."""

    audio_path = _write_wav(
        output_path=(
            tmp_path
            / "processing_failure.wav"
        )
    )

    with patch(
        "tools.acoustic.vad_tool._load_vad_model",
        return_value=MagicMock(),
    ):
        with patch(
            (
                "tools.acoustic.vad_tool"
                ".get_speech_timestamps"
            ),
            side_effect=RuntimeError(
                "Synthetic inference failure."
            ),
        ):
            result = detect_speech_segments(
                _create_request(
                    audio_path
                )
            )

    assert result.status == "retryable_failure"
    assert result.error is not None

    assert (
        result.error.error_code
        == "VAD_PROCESSING_FAILED"
    )

    assert result.error.retryable is True


def test_decoded_duration_difference_adds_warning(
    tmp_path: Path,
) -> None:
    """A mismatched declared duration should add a warning."""

    audio_path = _write_wav(
        output_path=(
            tmp_path
            / "duration_warning.wav"
        ),
        duration_seconds=120.0,
    )

    result, _ = _run_with_mocked_timestamps(
        request=_create_request(
            audio_path,
            audio_duration_seconds=100.0,
            minimum_usable_speech_seconds=5.0,
            target_usable_speech_seconds=10.0,
        ),
        raw_timestamps=[
            {
                "start": 2.0,
                "end": 12.0,
            },
        ],
    )

    assert any(
        "supplied audio duration differed"
        in warning
        for warning in result.warnings
    )


def test_merge_close_intervals_helper() -> None:
    """The merge helper should combine only close intervals."""

    result = _merge_close_intervals(
        [
            (
                1.0,
                3.0,
            ),
            (
                3.2,
                5.0,
            ),
            (
                6.0,
                8.0,
            ),
        ],
        merge_gap_seconds=0.25,
    )

    assert result == [
        (
            1.0,
            5.0,
        ),
        (
            6.0,
            8.0,
        ),
    ]


def test_merge_close_intervals_empty_input() -> None:
    """The merge helper should support empty input."""

    result = _merge_close_intervals(
        [],
        merge_gap_seconds=0.25,
    )

    assert result == []


def test_split_long_interval_helper() -> None:
    """The split helper should preserve the full interval."""

    result = _split_long_interval(
        start_seconds=10.0,
        end_seconds=43.0,
        maximum_segment_seconds=15.0,
    )

    assert result == [
        (
            10.0,
            25.0,
        ),
        (
            25.0,
            40.0,
        ),
        (
            40.0,
            43.0,
        ),
    ]


def test_normalize_raw_intervals_ignores_invalid_items() -> None:
    """Malformed raw entries should not produce intervals."""

    result = _normalize_raw_intervals(
        [
            {
                "start": 2.0,
                "end": 5.0,
            },
            {
                "start": 6.0,
            },
            {
                "start": "invalid",
                "end": 8.0,
            },
            {
                "start": True,
                "end": 9.0,
            },
            {
                "start": 12.0,
                "end": 10.0,
            },
        ],
        sample_rate_hz=SAMPLE_RATE_HZ,
        audio_duration_seconds=20.0,
    )

    assert result == [
        (
            2.0,
            5.0,
        )
    ]


def test_normalize_raw_intervals_clamps_audio_boundary() -> None:
    """Intervals should be clamped to the audio duration."""

    result = _normalize_raw_intervals(
        [
            {
                "start": -1.0,
                "end": 5.0,
            },
            {
                "start": 18.0,
                "end": 25.0,
            },
        ],
        sample_rate_hz=SAMPLE_RATE_HZ,
        audio_duration_seconds=20.0,
    )

    assert result == [
        (
            0.0,
            5.0,
        ),
        (
            18.0,
            20.0,
        ),
    ]


def test_build_segments_rejects_short_interval() -> None:
    """The segment builder should explain short rejection."""

    segments = _build_segments(
        [
            (
                1.0,
                2.0,
            ),
            (
                5.0,
                8.0,
            ),
        ],
        minimum_raw_speech_seconds=0.5,
        minimum_selected_segment_seconds=1.5,
        maximum_analyzed_speech_seconds=60.0,
    )

    assert len(segments) == 2

    assert segments[0].selected is False
    assert segments[0].rejection_reasons

    assert segments[1].selected is True
    assert segments[1].rejection_reasons == []


def test_build_segments_rejects_short_interval() -> None:
    """The segment builder should explain short rejection."""

    segments = _build_segments(
        [
            (
                1.0,
                2.0,
            ),
            (
                5.0,
                8.0,
            ),
        ],
        audio_duration_seconds=120.0,
        minimum_raw_speech_seconds=0.5,
        minimum_selected_segment_seconds=1.5,
        maximum_analyzed_speech_seconds=60.0,
    )

    rejected_segments = [
        segment
        for segment in segments
        if not segment.selected
    ]

    selected_segments = [
        segment
        for segment in segments
        if segment.selected
    ]

    assert len(rejected_segments) == 1
    assert len(selected_segments) == 1

    rejected_segment = (
        rejected_segments[0]
    )

    assert (
        rejected_segment.start_seconds
        == pytest.approx(
            1.0,
            abs=0.001,
        )
    )

    assert (
        rejected_segment.end_seconds
        == pytest.approx(
            2.0,
            abs=0.001,
        )
    )

    assert any(
        "too short for acoustic analysis"
        in reason
        for reason
        in rejected_segment.rejection_reasons
    )

    selected_segment = (
        selected_segments[0]
    )

    assert (
        selected_segment.start_seconds
        == pytest.approx(
            5.0,
            abs=0.001,
        )
    )

    assert (
        selected_segment.end_seconds
        == pytest.approx(
            8.0,
            abs=0.001,
        )
    )

    assert (
        selected_segment.rejection_reasons
        == []
    )


def test_request_rejects_non_wav_path(
    tmp_path: Path,
) -> None:
    """VadRequest should require a WAV path."""

    with pytest.raises(
        ValueError,
        match="VAD Tool requires a WAV",
    ):
        VadRequest(
            audio_path=(
                tmp_path
                / "audio.mp3"
            ),
            audio_duration_seconds=10.0,
        )


def test_request_rejects_invalid_segment_thresholds(
    tmp_path: Path,
) -> None:
    """Minimum segment length cannot exceed maximum."""

    with pytest.raises(
        ValueError,
        match=(
            "minimum_selected_segment_seconds "
            "cannot exceed"
        ),
    ):
        VadRequest(
            audio_path=(
                tmp_path
                / "audio.wav"
            ),
            audio_duration_seconds=30.0,
            minimum_raw_speech_seconds=0.5,
            minimum_selected_segment_seconds=20.0,
            maximum_selected_segment_seconds=15.0,
        )


def test_request_rejects_invalid_speech_thresholds(
    tmp_path: Path,
) -> None:
    """Minimum usable speech cannot exceed target speech."""

    with pytest.raises(
        ValueError,
        match=(
            "minimum_usable_speech_seconds "
            "cannot exceed"
        ),
    ):
        VadRequest(
            audio_path=(
                tmp_path
                / "audio.wav"
            ),
            audio_duration_seconds=30.0,
            minimum_usable_speech_seconds=20.0,
            target_usable_speech_seconds=10.0,
        )
def test_build_segments_rejects_after_budget_reached() -> None:
    """Speech beyond the global budget should be rejected."""

    segments = _build_segments(
        [
            (
                0.0,
                10.0,
            ),
            (
                20.0,
                30.0,
            ),
        ],
        audio_duration_seconds=120.0,
        minimum_raw_speech_seconds=0.5,
        minimum_selected_segment_seconds=1.5,
        maximum_analyzed_speech_seconds=10.0,
    )

    selected_segments = [
        segment
        for segment in segments
        if segment.selected
    ]

    rejected_segments = [
        segment
        for segment in segments
        if not segment.selected
    ]

    selected_duration = sum(
        segment.duration_seconds
        for segment in selected_segments
    )

    assert selected_duration == pytest.approx(
        10.0,
        abs=0.01,
    )

    assert rejected_segments

    assert any(
        (
            "distributed temporal policy"
            in reason
            and (
                "analyzed-speech budget was reached"
                in reason
            )
        )
        for segment in rejected_segments
        for reason in segment.rejection_reasons
    )  
def test_build_segments_selects_all_temporal_regions() -> None:
    """Speech should be selected from all temporal thirds."""

    segments = _build_segments(
        [
            (
                10.0,
                25.0,
            ),
            (
                30.0,
                45.0,
            ),
            (
                230.0,
                245.0,
            ),
            (
                250.0,
                265.0,
            ),
            (
                450.0,
                465.0,
            ),
            (
                500.0,
                515.0,
            ),
        ],
        audio_duration_seconds=600.0,
        minimum_raw_speech_seconds=0.5,
        minimum_selected_segment_seconds=1.5,
        maximum_analyzed_speech_seconds=60.0,
    )

    selected_segments = [
        segment
        for segment in segments
        if segment.selected
    ]

    selected_duration = sum(
        segment.duration_seconds
        for segment in selected_segments
    )

    assert selected_duration == pytest.approx(
        60.0,
        abs=0.01,
    )

    (
        covered_region_count,
        covered_region_names,
    ) = _calculate_temporal_coverage(
        selected_segments=selected_segments,
        audio_duration_seconds=600.0,
    )

    assert covered_region_count == 3

    assert covered_region_names == [
        "early",
        "middle",
        "final",
    ]    
def test_build_segments_redistributes_unused_budget() -> None:
    """Unused regional budget should move to other regions."""

    segments = _build_segments(
        [
            (
                10.0,
                20.0,
            ),
            (
                220.0,
                250.0,
            ),
            (
                450.0,
                480.0,
            ),
        ],
        audio_duration_seconds=600.0,
        minimum_raw_speech_seconds=0.5,
        minimum_selected_segment_seconds=1.5,
        maximum_analyzed_speech_seconds=60.0,
    )

    selected_duration = sum(
        segment.duration_seconds
        for segment in segments
        if segment.selected
    )

    assert selected_duration == pytest.approx(
        60.0,
        abs=0.01,
    )          