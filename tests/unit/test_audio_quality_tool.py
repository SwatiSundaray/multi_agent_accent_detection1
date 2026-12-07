from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf

from models.acoustic_models import (
    AudioQualityRequest,
)
from tools.acoustic.audio_quality_tool import (
    assess_audio_quality,
)


SAMPLE_RATE_HZ = 16_000
AUDIO_DURATION_SECONDS = 12.0


def _write_wav(
    *,
    output_path: Path,
    audio_data: np.ndarray,
    sample_rate_hz: int = SAMPLE_RATE_HZ,
) -> Path:
    """Write a test WAV file using floating-point samples."""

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
        / sample_rate_hz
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


def _create_request(
    audio_path: Path,
    **overrides: object,
) -> AudioQualityRequest:
    """Create a valid Audio Quality Tool request."""

    request_data: dict[str, object] = {
        "audio_path": audio_path,
        "expected_sample_rate_hz": (
            SAMPLE_RATE_HZ
        ),
        "expected_channels": 1,
        "minimum_audio_duration_seconds": 10.0,
        "clipping_amplitude_threshold": 0.99,
        "maximum_clipping_ratio": 0.01,
        "hard_failure_clipping_ratio": 0.05,
        "maximum_absolute_dc_offset": 0.05,
        "minimum_rms_dbfs": -50.0,
    }

    request_data.update(
        overrides
    )

    return AudioQualityRequest(
        **request_data
    )


def test_valid_normalized_audio_returns_success(
    tmp_path: Path,
) -> None:
    """A valid 16 kHz mono WAV should pass quality checks."""

    audio_path = (
        tmp_path
        / "valid_audio.wav"
    )

    audio_data = _create_sine_wave(
        amplitude=0.20,
    )

    _write_wav(
        output_path=audio_path,
        audio_data=audio_data,
    )

    result = assess_audio_quality(
        _create_request(
            audio_path
        )
    )

    assert result.status == "success"
    assert result.error is None

    assert result.audio_path == audio_path

    assert result.duration_seconds == pytest.approx(
        AUDIO_DURATION_SECONDS,
        abs=0.01,
    )

    assert result.sample_rate_hz == SAMPLE_RATE_HZ
    assert result.channels == 1

    assert result.sample_count == (
        int(
            AUDIO_DURATION_SECONDS
            * SAMPLE_RATE_HZ
        )
    )

    assert result.rms_dbfs is not None
    assert result.peak_dbfs is not None

    # A sine wave with amplitude 0.20 has peak level
    # approximately 20*log10(0.20) = -13.98 dBFS.
    assert result.peak_dbfs == pytest.approx(
        -13.9794,
        abs=0.1,
    )

    # Sine-wave RMS is amplitude / sqrt(2), which is
    # approximately -16.99 dBFS for amplitude 0.20.
    assert result.rms_dbfs == pytest.approx(
        -16.9897,
        abs=0.1,
    )

    assert result.clipping_ratio == pytest.approx(
        0.0,
        abs=1e-8,
    )

    assert result.dc_offset == pytest.approx(
        0.0,
        abs=1e-5,
    )

    assert result.non_finite_sample_count == 0

    assert (
        0.0
        <= result.quality_score
        <= 1.0
    )

    assert result.quality_score == pytest.approx(
        1.0,
        abs=1e-4,
    )

    assert result.warnings == []
    assert result.limitations == []


def test_missing_audio_file_returns_terminal_failure(
    tmp_path: Path,
) -> None:
    """A missing WAV file should return a controlled error."""

    audio_path = (
        tmp_path
        / "missing_audio.wav"
    )

    result = assess_audio_quality(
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

    assert result.error.retryable is False
    assert result.quality_score == 0.0
    assert result.sample_count == 0


def test_directory_path_returns_terminal_failure(
    tmp_path: Path,
) -> None:
    """A directory with a WAV-like name is not an audio file."""

    directory_path = (
        tmp_path
        / "directory.wav"
    )

    directory_path.mkdir()

    result = assess_audio_quality(
        _create_request(
            directory_path
        )
    )

    assert result.status == "terminal_failure"
    assert result.error is not None

    assert (
        result.error.error_code
        == "INVALID_AUDIO_PATH"
    )
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf

from models.acoustic_models import (
    AudioQualityRequest,
)
from tools.acoustic.audio_quality_tool import (
    assess_audio_quality,
)


SAMPLE_RATE_HZ = 16_000
AUDIO_DURATION_SECONDS = 12.0


def _write_wav(
    *,
    output_path: Path,
    audio_data: np.ndarray,
    sample_rate_hz: int = SAMPLE_RATE_HZ,
) -> Path:
    """Write a test WAV file using floating-point samples."""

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
        / sample_rate_hz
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


def _create_request(
    audio_path: Path,
    **overrides: object,
) -> AudioQualityRequest:
    """Create a valid Audio Quality Tool request."""

    request_data: dict[str, object] = {
        "audio_path": audio_path,
        "expected_sample_rate_hz": (
            SAMPLE_RATE_HZ
        ),
        "expected_channels": 1,
        "minimum_audio_duration_seconds": 10.0,
        "clipping_amplitude_threshold": 0.99,
        "maximum_clipping_ratio": 0.01,
        "hard_failure_clipping_ratio": 0.05,
        "maximum_absolute_dc_offset": 0.05,
        "minimum_rms_dbfs": -50.0,
    }

    request_data.update(
        overrides
    )

    return AudioQualityRequest(
        **request_data
    )


def test_valid_normalized_audio_returns_success(
    tmp_path: Path,
) -> None:
    """A valid 16 kHz mono WAV should pass quality checks."""

    audio_path = (
        tmp_path
        / "valid_audio.wav"
    )

    audio_data = _create_sine_wave(
        amplitude=0.20,
    )

    _write_wav(
        output_path=audio_path,
        audio_data=audio_data,
    )

    result = assess_audio_quality(
        _create_request(
            audio_path
        )
    )

    assert result.status == "success"
    assert result.error is None
    assert result.audio_path == audio_path

    assert result.duration_seconds == pytest.approx(
        AUDIO_DURATION_SECONDS,
        abs=0.01,
    )

    assert result.sample_rate_hz == SAMPLE_RATE_HZ
    assert result.channels == 1

    assert result.sample_count == int(
        AUDIO_DURATION_SECONDS
        * SAMPLE_RATE_HZ
    )

    assert result.rms_dbfs is not None
    assert result.peak_dbfs is not None

    # Peak of a 0.20-amplitude sine wave:
    # 20 * log10(0.20) = approximately -13.98 dBFS.
    assert result.peak_dbfs == pytest.approx(
        -13.9794,
        abs=0.1,
    )

    # RMS of a sine wave is amplitude / sqrt(2).
    assert result.rms_dbfs == pytest.approx(
        -16.9897,
        abs=0.1,
    )

    assert result.clipping_ratio == pytest.approx(
        0.0,
        abs=1e-8,
    )

    assert result.dc_offset == pytest.approx(
        0.0,
        abs=1e-5,
    )

    assert result.non_finite_sample_count == 0

    assert (
        0.0
        <= result.quality_score
        <= 1.0
    )

    assert result.quality_score == pytest.approx(
        1.0,
        abs=1e-4,
    )

    assert result.warnings == []
    assert result.limitations == []


def test_missing_audio_file_returns_terminal_failure(
    tmp_path: Path,
) -> None:
    """A missing WAV file should return a controlled error."""

    audio_path = (
        tmp_path
        / "missing_audio.wav"
    )

    result = assess_audio_quality(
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

    assert result.error.retryable is False
    assert result.quality_score == 0.0
    assert result.sample_count == 0


def test_directory_path_returns_terminal_failure(
    tmp_path: Path,
) -> None:
    """A directory with a WAV suffix is not an audio file."""

    directory_path = (
        tmp_path
        / "directory.wav"
    )

    directory_path.mkdir()

    result = assess_audio_quality(
        _create_request(
            directory_path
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
    """An empty file should return AUDIO_FILE_EMPTY."""

    audio_path = (
        tmp_path
        / "empty_audio.wav"
    )

    audio_path.write_bytes(
        b""
    )

    result = assess_audio_quality(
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


def test_corrupted_wav_returns_decode_failure(
    tmp_path: Path,
) -> None:
    """A non-WAV payload with a WAV suffix should be rejected."""

    audio_path = (
        tmp_path
        / "corrupted_audio.wav"
    )

    audio_path.write_bytes(
        b"This is not a valid WAV file."
    )

    result = assess_audio_quality(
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


def test_short_audio_returns_insufficient_audio(
    tmp_path: Path,
) -> None:
    """Audio shorter than the minimum duration is controlled."""

    audio_path = (
        tmp_path
        / "short_audio.wav"
    )

    audio_data = _create_sine_wave(
        duration_seconds=5.0,
        amplitude=0.20,
    )

    _write_wav(
        output_path=audio_path,
        audio_data=audio_data,
    )

    result = assess_audio_quality(
        _create_request(
            audio_path,
            minimum_audio_duration_seconds=10.0,
        )
    )

    assert result.status == "insufficient_audio"
    assert result.error is None

    assert result.duration_seconds == pytest.approx(
        5.0,
        abs=0.01,
    )

    assert result.quality_score < 1.0

    assert any(
        "shorter than the minimum duration"
        in limitation
        for limitation
        in result.limitations
    )


def test_silent_audio_returns_insufficient_audio(
    tmp_path: Path,
) -> None:
    """Complete silence should not produce usable audio."""

    audio_path = (
        tmp_path
        / "silent_audio.wav"
    )

    sample_count = int(
        AUDIO_DURATION_SECONDS
        * SAMPLE_RATE_HZ
    )

    audio_data = np.zeros(
        sample_count,
        dtype=np.float32,
    )

    _write_wav(
        output_path=audio_path,
        audio_data=audio_data,
    )

    result = assess_audio_quality(
        _create_request(
            audio_path
        )
    )

    assert result.status == "insufficient_audio"
    assert result.error is None

    assert result.rms_dbfs is None
    assert result.peak_dbfs is None
    assert result.quality_score < 1.0

    assert any(
        "effectively silent"
        in limitation
        for limitation
        in result.limitations
    )


def test_low_signal_audio_returns_limited(
    tmp_path: Path,
) -> None:
    """Low but non-zero audio should return limited."""

    audio_path = (
        tmp_path
        / "low_signal_audio.wav"
    )

    # The RMS is approximately -63 dBFS, below the
    # configured preferred minimum of -50 dBFS.
    audio_data = _create_sine_wave(
        amplitude=0.001,
    )

    _write_wav(
        output_path=audio_path,
        audio_data=audio_data,
    )

    result = assess_audio_quality(
        _create_request(
            audio_path
        )
    )

    assert result.status == "limited"
    assert result.error is None

    assert result.rms_dbfs is not None
    assert result.rms_dbfs < -50.0
    assert result.quality_score < 1.0

    assert any(
        "signal level is below"
        in limitation
        for limitation
        in result.limitations
    )


def test_moderate_clipping_returns_limited(
    tmp_path: Path,
) -> None:
    """
    Clipping above the preferred ratio but below the hard limit
    should return limited.
    """

    audio_path = (
        tmp_path
        / "moderately_clipped_audio.wav"
    )

    audio_data = _create_sine_wave(
        amplitude=0.20,
    )

    clipped_sample_count = int(
        audio_data.size
        * 0.02
    )

    audio_data[
        :clipped_sample_count
    ] = 1.0

    _write_wav(
        output_path=audio_path,
        audio_data=audio_data,
    )

    result = assess_audio_quality(
        _create_request(
            audio_path
        )
    )

    assert result.status == "limited"
    assert result.error is None

    assert result.clipping_ratio > 0.01
    assert result.clipping_ratio < 0.05

    assert any(
        "clipped samples"
        in warning
        for warning
        in result.warnings
    )


def test_severe_clipping_returns_insufficient_audio(
    tmp_path: Path,
) -> None:
    """Clipping above the hard limit should reject the audio."""

    audio_path = (
        tmp_path
        / "severely_clipped_audio.wav"
    )

    audio_data = _create_sine_wave(
        amplitude=0.20,
    )

    clipped_sample_count = int(
        audio_data.size
        * 0.10
    )

    audio_data[
        :clipped_sample_count
    ] = 1.0

    _write_wav(
        output_path=audio_path,
        audio_data=audio_data,
    )

    result = assess_audio_quality(
        _create_request(
            audio_path
        )
    )

    assert result.status == "insufficient_audio"
    assert result.error is None
    assert result.clipping_ratio >= 0.05

    assert any(
        "hard audio-quality limit"
        in limitation
        for limitation
        in result.limitations
    )


def test_excessive_dc_offset_returns_limited(
    tmp_path: Path,
) -> None:
    """A significant DC offset should reduce audio usability."""

    audio_path = (
        tmp_path
        / "dc_offset_audio.wav"
    )

    audio_data = (
        _create_sine_wave(
            amplitude=0.10,
        )
        + 0.10
    ).astype(
        np.float32
    )

    _write_wav(
        output_path=audio_path,
        audio_data=audio_data,
    )

    result = assess_audio_quality(
        _create_request(
            audio_path
        )
    )

    assert result.status == "limited"
    assert result.error is None

    assert abs(
        result.dc_offset
    ) > 0.05

    assert any(
        "DC offset"
        in warning
        for warning
        in result.warnings
    )


def test_wrong_sample_rate_returns_terminal_failure(
    tmp_path: Path,
) -> None:
    """Agent 4 should enforce its 16 kHz audio contract."""

    audio_path = (
        tmp_path
        / "wrong_sample_rate.wav"
    )

    actual_sample_rate_hz = 8_000

    audio_data = _create_sine_wave(
        duration_seconds=(
            AUDIO_DURATION_SECONDS
        ),
        sample_rate_hz=(
            actual_sample_rate_hz
        ),
        amplitude=0.20,
    )

    _write_wav(
        output_path=audio_path,
        audio_data=audio_data,
        sample_rate_hz=(
            actual_sample_rate_hz
        ),
    )

    result = assess_audio_quality(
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

    assert (
        result.error.details[
            "expected_sample_rate_hz"
        ]
        == SAMPLE_RATE_HZ
    )

    assert (
        result.error.details[
            "actual_sample_rate_hz"
        ]
        == actual_sample_rate_hz
    )


def test_stereo_audio_returns_terminal_failure(
    tmp_path: Path,
) -> None:
    """Agent 4 should reject audio outside the mono contract."""

    audio_path = (
        tmp_path
        / "stereo_audio.wav"
    )

    mono_audio = _create_sine_wave(
        amplitude=0.20,
    )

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

    result = assess_audio_quality(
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

    assert (
        result.error.details[
            "expected_channels"
        ]
        == 1
    )

    assert (
        result.error.details[
            "actual_channels"
        ]
        == 2
    )


def test_non_finite_samples_return_terminal_failure(
    tmp_path: Path,
) -> None:
    """
    Non-finite decoded samples should return a controlled error.

    SoundFile may reject or normalize NaN and infinity during
    writing. Therefore, sf.read is mocked after a valid temporary
    WAV file is created.
    """

    audio_path = (
        tmp_path
        / "non_finite_audio.wav"
    )

    valid_audio = _create_sine_wave(
        amplitude=0.20,
    )

    _write_wav(
        output_path=audio_path,
        audio_data=valid_audio,
    )

    invalid_audio = (
        valid_audio.copy()
        .reshape(-1, 1)
    )

    invalid_audio[10, 0] = np.nan
    invalid_audio[20, 0] = np.inf

    with patch(
        (
            "tools.acoustic.audio_quality_tool"
            ".sf.read"
        ),
        return_value=(
            invalid_audio,
            SAMPLE_RATE_HZ,
        ),
    ):
        result = assess_audio_quality(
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


def test_soundfile_info_failure_returns_decode_error(
    tmp_path: Path,
) -> None:
    """An sf.info exception should become a controlled failure."""

    audio_path = (
        tmp_path
        / "info_failure_audio.wav"
    )

    audio_data = _create_sine_wave(
        amplitude=0.20,
    )

    _write_wav(
        output_path=audio_path,
        audio_data=audio_data,
    )

    with patch(
        (
            "tools.acoustic.audio_quality_tool"
            ".sf.info"
        ),
        side_effect=RuntimeError(
            "Synthetic SoundFile info failure."
        ),
    ):
        result = assess_audio_quality(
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

    assert result.error.retryable is False


def test_soundfile_read_failure_returns_decode_error(
    tmp_path: Path,
) -> None:
    """An sf.read exception should become a controlled failure."""

    audio_path = (
        tmp_path
        / "read_failure_audio.wav"
    )

    audio_data = _create_sine_wave(
        amplitude=0.20,
    )

    _write_wav(
        output_path=audio_path,
        audio_data=audio_data,
    )

    with patch(
        (
            "tools.acoustic.audio_quality_tool"
            ".sf.read"
        ),
        side_effect=RuntimeError(
            "Synthetic SoundFile read failure."
        ),
    ):
        result = assess_audio_quality(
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

    assert result.error.retryable is False


def test_quality_score_remains_within_valid_range(
    tmp_path: Path,
) -> None:
    """The technical score must remain between zero and one."""

    audio_path = (
        tmp_path
        / "score_boundary_audio.wav"
    )

    audio_data = _create_sine_wave(
        amplitude=0.02,
    )

    _write_wav(
        output_path=audio_path,
        audio_data=audio_data,
    )

    result = assess_audio_quality(
        _create_request(
            audio_path
        )
    )

    assert (
        0.0
        <= result.quality_score
        <= 1.0
    )


def test_request_requires_wav_extension(
    tmp_path: Path,
) -> None:
    """The request model should reject non-WAV paths."""

    audio_path = (
        tmp_path
        / "audio.mp3"
    )

    with pytest.raises(
        ValueError,
        match=(
            "Audio Quality Tool requires a WAV"
        ),
    ):
        AudioQualityRequest(
            audio_path=audio_path,
        )


def test_request_rejects_invalid_clipping_threshold_order(
    tmp_path: Path,
) -> None:
    """Preferred clipping limit cannot exceed hard limit."""

    audio_path = (
        tmp_path
        / "audio.wav"
    )

    with pytest.raises(
        ValueError,
        match=(
            "maximum_clipping_ratio cannot exceed"
        ),
    ):
        AudioQualityRequest(
            audio_path=audio_path,
            maximum_clipping_ratio=0.10,
            hard_failure_clipping_ratio=0.05,
        )

def test_empty_audio_file_returns_terminal_failure(
    tmp_path: Path,
) -> None:
    """An empty file should return AUDIO_FILE_EMPTY."""

    audio_path = (
        tmp_path
        / "empty_audio.wav"
    )

    audio_path.write_bytes(
        b""
    )

    result = assess_audio_quality(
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

    assert result.error.retryable is False
    assert result.audio_path == audio_path
    assert result.sample_count == 0
    assert result.quality_score == 0.0
def test_corrupted_wav_returns_decode_failure(
    tmp_path: Path,
) -> None:
    """A corrupted WAV should return AUDIO_DECODE_FAILED."""

    audio_path = (
        tmp_path
        / "corrupted_audio.wav"
    )

    audio_path.write_bytes(
        b"This is not a valid WAV file."
    )

    result = assess_audio_quality(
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

    assert result.error.retryable is False


def test_short_audio_returns_insufficient_audio(
    tmp_path: Path,
) -> None:
    """Audio shorter than the minimum should be insufficient."""

    audio_path = (
        tmp_path
        / "short_audio.wav"
    )

    audio_data = _create_sine_wave(
        duration_seconds=5.0,
        amplitude=0.20,
    )

    _write_wav(
        output_path=audio_path,
        audio_data=audio_data,
    )

    result = assess_audio_quality(
        _create_request(
            audio_path,
            minimum_audio_duration_seconds=10.0,
        )
    )

    assert result.status == "insufficient_audio"
    assert result.error is None

    assert result.duration_seconds == pytest.approx(
        5.0,
        abs=0.01,
    )

    assert result.quality_score < 1.0

    assert any(
        "shorter than the minimum duration"
        in limitation
        for limitation
        in result.limitations
    )


def test_silent_audio_returns_insufficient_audio(
    tmp_path: Path,
) -> None:
    """Complete silence should be insufficient audio."""

    audio_path = (
        tmp_path
        / "silent_audio.wav"
    )

    sample_count = int(
        AUDIO_DURATION_SECONDS
        * SAMPLE_RATE_HZ
    )

    audio_data = np.zeros(
        sample_count,
        dtype=np.float32,
    )

    _write_wav(
        output_path=audio_path,
        audio_data=audio_data,
    )

    result = assess_audio_quality(
        _create_request(
            audio_path
        )
    )

    assert result.status == "insufficient_audio"
    assert result.error is None
    assert result.rms_dbfs is None
    assert result.peak_dbfs is None

    assert any(
        "effectively silent"
        in limitation
        for limitation
        in result.limitations
    )


def test_low_signal_audio_returns_limited(
    tmp_path: Path,
) -> None:
    """Low but non-zero signal should return limited."""

    audio_path = (
        tmp_path
        / "low_signal_audio.wav"
    )

    audio_data = _create_sine_wave(
        amplitude=0.001,
    )

    _write_wav(
        output_path=audio_path,
        audio_data=audio_data,
    )

    result = assess_audio_quality(
        _create_request(
            audio_path
        )
    )

    assert result.status == "limited"
    assert result.error is None
    assert result.rms_dbfs is not None
    assert result.rms_dbfs < -50.0

    assert any(
        "signal level is below"
        in limitation
        for limitation
        in result.limitations
    )


def test_moderate_clipping_returns_limited(
    tmp_path: Path,
) -> None:
    """Moderate clipping should return limited."""

    audio_path = (
        tmp_path
        / "moderate_clipping.wav"
    )

    audio_data = _create_sine_wave(
        amplitude=0.20,
    )

    clipped_sample_count = int(
        audio_data.size * 0.02
    )

    audio_data[
        :clipped_sample_count
    ] = 1.0

    _write_wav(
        output_path=audio_path,
        audio_data=audio_data,
    )

    result = assess_audio_quality(
        _create_request(
            audio_path
        )
    )

    assert result.status == "limited"
    assert result.error is None
    assert result.clipping_ratio > 0.01
    assert result.clipping_ratio < 0.05

    assert any(
        "clipped samples"
        in warning
        for warning
        in result.warnings
    )


def test_severe_clipping_returns_insufficient_audio(
    tmp_path: Path,
) -> None:
    """Severe clipping should make the audio insufficient."""

    audio_path = (
        tmp_path
        / "severe_clipping.wav"
    )

    audio_data = _create_sine_wave(
        amplitude=0.20,
    )

    clipped_sample_count = int(
        audio_data.size * 0.10
    )

    audio_data[
        :clipped_sample_count
    ] = 1.0

    _write_wav(
        output_path=audio_path,
        audio_data=audio_data,
    )

    result = assess_audio_quality(
        _create_request(
            audio_path
        )
    )

    assert result.status == "insufficient_audio"
    assert result.error is None
    assert result.clipping_ratio >= 0.05

    assert any(
        "hard audio-quality limit"
        in limitation
        for limitation
        in result.limitations
    )


def test_excessive_dc_offset_returns_limited(
    tmp_path: Path,
) -> None:
    """A large DC offset should return limited."""

    audio_path = (
        tmp_path
        / "dc_offset_audio.wav"
    )

    audio_data = (
        _create_sine_wave(
            amplitude=0.10,
        )
        + 0.10
    ).astype(
        np.float32
    )

    _write_wav(
        output_path=audio_path,
        audio_data=audio_data,
    )

    result = assess_audio_quality(
        _create_request(
            audio_path
        )
    )

    assert result.status == "limited"
    assert result.error is None
    assert abs(result.dc_offset) > 0.05

    assert any(
        "DC offset"
        in warning
        for warning
        in result.warnings
    )


def test_wrong_sample_rate_returns_terminal_failure(
    tmp_path: Path,
) -> None:
    """Audio outside the 16 kHz contract should fail."""

    audio_path = (
        tmp_path
        / "wrong_sample_rate.wav"
    )

    actual_sample_rate_hz = 8_000

    audio_data = _create_sine_wave(
        sample_rate_hz=actual_sample_rate_hz,
        amplitude=0.20,
    )

    _write_wav(
        output_path=audio_path,
        audio_data=audio_data,
        sample_rate_hz=actual_sample_rate_hz,
    )

    result = assess_audio_quality(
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

    assert (
        result.error.details[
            "actual_sample_rate_hz"
        ]
        == actual_sample_rate_hz
    )


def test_stereo_audio_returns_terminal_failure(
    tmp_path: Path,
) -> None:
    """Stereo audio should violate the mono contract."""

    audio_path = (
        tmp_path
        / "stereo_audio.wav"
    )

    mono_audio = _create_sine_wave(
        amplitude=0.20,
    )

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

    result = assess_audio_quality(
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

    assert (
        result.error.details[
            "actual_channels"
        ]
        == 2
    )


def test_non_finite_samples_return_terminal_failure(
    tmp_path: Path,
) -> None:
    """NaN and infinity should be rejected."""

    audio_path = (
        tmp_path
        / "non_finite_audio.wav"
    )

    valid_audio = _create_sine_wave(
        amplitude=0.20,
    )

    _write_wav(
        output_path=audio_path,
        audio_data=valid_audio,
    )

    invalid_audio = (
        valid_audio.copy()
        .reshape(-1, 1)
    )

    invalid_audio[10, 0] = np.nan
    invalid_audio[20, 0] = np.inf

    with patch(
        "tools.acoustic.audio_quality_tool.sf.read",
        return_value=(
            invalid_audio,
            SAMPLE_RATE_HZ,
        ),
    ):
        result = assess_audio_quality(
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


def test_soundfile_info_failure_returns_decode_error(
    tmp_path: Path,
) -> None:
    """An sf.info failure should be controlled."""

    audio_path = (
        tmp_path
        / "info_failure.wav"
    )

    _write_wav(
        output_path=audio_path,
        audio_data=_create_sine_wave(),
    )

    with patch(
        "tools.acoustic.audio_quality_tool.sf.info",
        side_effect=RuntimeError(
            "Synthetic info failure."
        ),
    ):
        result = assess_audio_quality(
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


def test_soundfile_read_failure_returns_decode_error(
    tmp_path: Path,
) -> None:
    """An sf.read failure should be controlled."""

    audio_path = (
        tmp_path
        / "read_failure.wav"
    )

    _write_wav(
        output_path=audio_path,
        audio_data=_create_sine_wave(),
    )

    with patch(
        "tools.acoustic.audio_quality_tool.sf.read",
        side_effect=RuntimeError(
            "Synthetic read failure."
        ),
    ):
        result = assess_audio_quality(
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


def test_quality_score_remains_within_valid_range(
    tmp_path: Path,
) -> None:
    """The quality score must remain between zero and one."""

    audio_path = (
        tmp_path
        / "score_audio.wav"
    )

    _write_wav(
        output_path=audio_path,
        audio_data=_create_sine_wave(
            amplitude=0.02,
        ),
    )

    result = assess_audio_quality(
        _create_request(
            audio_path
        )
    )

    assert (
        0.0
        <= result.quality_score
        <= 1.0
    )


def test_request_requires_wav_extension(
    tmp_path: Path,
) -> None:
    """The request model should reject a non-WAV path."""

    with pytest.raises(
        ValueError,
        match="requires a WAV",
    ):
        AudioQualityRequest(
            audio_path=(
                tmp_path
                / "audio.mp3"
            ),
        )


def test_request_rejects_invalid_clipping_threshold_order(
    tmp_path: Path,
) -> None:
    """Preferred limit cannot exceed the hard limit."""

    with pytest.raises(
        ValueError,
        match=(
            "maximum_clipping_ratio cannot exceed"
        ),
    ):
        AudioQualityRequest(
            audio_path=(
                tmp_path
                / "audio.wav"
            ),
            maximum_clipping_ratio=0.10,
            hard_failure_clipping_ratio=0.05,
        )    