import json
import logging
import math
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf
from pydantic import ValidationError

from config.settings import get_settings
from models.acoustic_models import (
    AcousticFeatureRequest,
    AcousticFeatureResult,
    AcousticSpeechSegment,
)
from models.error_models import (
    AcousticAnalysisErrorCode,
    create_acoustic_analysis_error,
)


logger = logging.getLogger(__name__)


COMPONENT_NAME = "acoustic_feature_tool"

SUMMARY_NAMES = (
    "mean",
    "std",
    "median",
    "p05",
    "p95",
)

MINIMUM_NUMERIC_VALUE = 1e-12


def _build_failure_result(
    *,
    feature_schema_version: str,
    error_code: AcousticAnalysisErrorCode,
    message: str,
    user_message: str,
    retryable: bool = False,
    details: dict[str, Any] | None = None,
) -> AcousticFeatureResult:
    """Create a controlled failed feature-extraction result."""

    error = create_acoustic_analysis_error(
        component=COMPONENT_NAME,
        error_code=error_code,
        message=message,
        user_message=user_message,
        retryable=retryable,
        details=details,
    )

    return AcousticFeatureResult(
        status=(
            "retryable_failure"
            if retryable
            else "terminal_failure"
        ),
        feature_schema_version=(
            feature_schema_version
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
        error=error,
    )


def _normalize_messages(
    messages: list[str],
) -> list[str]:
    """Normalize and deduplicate messages."""

    return list(
        dict.fromkeys(
            message.strip()
            for message in messages
            if message.strip()
        )
    )


def _validate_audio_file(
    audio_path: Path,
    *,
    feature_schema_version: str,
) -> AcousticFeatureResult | None:
    """Validate the audio path before reading samples."""

    if not audio_path.exists():
        return _build_failure_result(
            feature_schema_version=(
                feature_schema_version
            ),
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
                "audio_path": str(audio_path),
            },
        )

    if not audio_path.is_file():
        return _build_failure_result(
            feature_schema_version=(
                feature_schema_version
            ),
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
                "audio_path": str(audio_path),
            },
        )

    try:
        file_size_bytes = (
            audio_path.stat().st_size
        )

    except OSError as exc:
        return _build_failure_result(
            feature_schema_version=(
                feature_schema_version
            ),
            error_code=(
                AcousticAnalysisErrorCode
                .INVALID_AUDIO_PATH
            ),
            message=(
                "The normalized audio metadata could not "
                f"be read: {exc}"
            ),
            user_message=(
                "The normalized audio could not be accessed."
            ),
            retryable=False,
            details={
                "audio_path": str(audio_path),
                "exception_type": (
                    type(exc).__name__
                ),
            },
        )

    if file_size_bytes <= 0:
        return _build_failure_result(
            feature_schema_version=(
                feature_schema_version
            ),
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
                "audio_path": str(audio_path),
                "file_size_bytes": (
                    file_size_bytes
                ),
            },
        )

    return None


def _load_audio(
    audio_path: Path,
    *,
    expected_sample_rate_hz: int,
    feature_schema_version: str,
) -> tuple[np.ndarray, int] | AcousticFeatureResult:
    """Load normalized mono audio as finite float32 values."""

    try:
        audio_data, sample_rate_hz = sf.read(
            str(audio_path),
            dtype="float32",
            always_2d=True,
        )

    except (
        RuntimeError,
        OSError,
        ValueError,
    ) as exc:
        return _build_failure_result(
            feature_schema_version=(
                feature_schema_version
            ),
            error_code=(
                AcousticAnalysisErrorCode
                .AUDIO_DECODE_FAILED
            ),
            message=(
                "SoundFile could not decode the audio: "
                f"{exc}"
            ),
            user_message=(
                "The audio could not be prepared for "
                "acoustic feature extraction."
            ),
            retryable=False,
            details={
                "audio_path": str(audio_path),
                "exception_type": (
                    type(exc).__name__
                ),
            },
        )

    if (
        audio_data.ndim != 2
        or audio_data.shape[0] <= 0
    ):
        return _build_failure_result(
            feature_schema_version=(
                feature_schema_version
            ),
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
        )

    channel_count = int(
        audio_data.shape[1]
    )

    if channel_count != 1:
        return _build_failure_result(
            feature_schema_version=(
                feature_schema_version
            ),
            error_code=(
                AcousticAnalysisErrorCode
                .INVALID_CHANNEL_COUNT
            ),
            message=(
                "The Acoustic Feature Tool requires mono "
                f"audio but received {channel_count} channels."
            ),
            user_message=(
                "Acoustic features require normalized "
                "single-channel audio."
            ),
            retryable=False,
            details={
                "expected_channels": 1,
                "actual_channels": (
                    channel_count
                ),
            },
        )

    if (
        sample_rate_hz
        != expected_sample_rate_hz
    ):
        return _build_failure_result(
            feature_schema_version=(
                feature_schema_version
            ),
            error_code=(
                AcousticAnalysisErrorCode
                .INVALID_SAMPLE_RATE
            ),
            message=(
                "The Acoustic Feature Tool received an "
                "unexpected sample rate. Expected "
                f"{expected_sample_rate_hz} Hz, received "
                f"{sample_rate_hz} Hz."
            ),
            user_message=(
                "The audio sample rate is incompatible "
                "with acoustic feature extraction."
            ),
            retryable=False,
            details={
                "expected_sample_rate_hz": (
                    expected_sample_rate_hz
                ),
                "actual_sample_rate_hz": (
                    sample_rate_hz
                ),
            },
        )

    mono_audio = np.asarray(
        audio_data[:, 0],
        dtype=np.float32,
    )

    non_finite_count = int(
        mono_audio.size
        - np.count_nonzero(
            np.isfinite(mono_audio)
        )
    )

    if non_finite_count > 0:
        return _build_failure_result(
            feature_schema_version=(
                feature_schema_version
            ),
            error_code=(
                AcousticAnalysisErrorCode
                .NON_FINITE_AUDIO_SAMPLES
            ),
            message=(
                "The audio contains "
                f"{non_finite_count} non-finite sample "
                "value(s)."
            ),
            user_message=(
                "The audio contains invalid sample values."
            ),
            retryable=False,
            details={
                "non_finite_sample_count": (
                    non_finite_count
                ),
            },
        )

    return (
        mono_audio,
        int(sample_rate_hz),
    )


def _slice_selected_segment(
    *,
    audio_data: np.ndarray,
    sample_rate_hz: int,
    segment: AcousticSpeechSegment,
) -> np.ndarray:
    """Extract one selected speech interval from the audio."""

    start_sample = max(
        0,
        int(
            round(
                segment.start_seconds
                * sample_rate_hz
            )
        ),
    )

    end_sample = min(
        len(audio_data),
        int(
            round(
                segment.end_seconds
                * sample_rate_hz
            )
        ),
    )

    if end_sample <= start_sample:
        raise ValueError(
            f"Segment '{segment.segment_id}' has an "
            "invalid sample interval."
        )

    segment_audio = np.asarray(
        audio_data[
            start_sample:end_sample
        ],
        dtype=np.float32,
    )

    if segment_audio.size <= 0:
        raise ValueError(
            f"Segment '{segment.segment_id}' produced "
            "no audio samples."
        )

    return segment_audio


def _concatenate_selected_audio(
    *,
    audio_data: np.ndarray,
    sample_rate_hz: int,
    segments: list[AcousticSpeechSegment],
) -> tuple[np.ndarray, list[str]]:
    """Concatenate selected VAD speech segments."""

    selected_audio: list[np.ndarray] = []
    selected_segment_ids: list[str] = []

    for segment in segments:
        if not segment.selected:
            continue

        segment_audio = _slice_selected_segment(
            audio_data=audio_data,
            sample_rate_hz=sample_rate_hz,
            segment=segment,
        )

        selected_audio.append(
            segment_audio
        )

        selected_segment_ids.append(
            segment.segment_id
        )

    if not selected_audio:
        raise ValueError(
            "No selected speech segment produced usable "
            "audio samples."
        )

    return (
        np.concatenate(
            selected_audio
        ).astype(
            np.float32,
            copy=False,
        ),
        selected_segment_ids,
    )


def _finite_values(
    values: np.ndarray,
) -> np.ndarray:
    """Return finite values as a flat float64 array."""

    flattened = np.asarray(
        values,
        dtype=np.float64,
    ).reshape(-1)

    return flattened[
        np.isfinite(flattened)
    ]


def _summarize_values(
    values: np.ndarray,
) -> dict[str, float] | None:
    """Return deterministic distribution summaries."""

    finite_values = _finite_values(
        values
    )

    if finite_values.size <= 0:
        return None

    return {
        "mean": float(
            np.mean(finite_values)
        ),
        "std": float(
            np.std(finite_values)
        ),
        "median": float(
            np.median(finite_values)
        ),
        "p05": float(
            np.percentile(
                finite_values,
                5,
            )
        ),
        "p95": float(
            np.percentile(
                finite_values,
                95,
            )
        ),
    }


def _add_summary_features(
    *,
    feature_map: dict[str, float],
    prefix: str,
    values: np.ndarray,
) -> bool:
    """Add summary values in stable schema order."""

    summary = _summarize_values(
        values
    )

    if summary is None:
        return False

    for summary_name in SUMMARY_NAMES:
        feature_map[
            f"{prefix}_{summary_name}"
        ] = float(
            summary[summary_name]
        )

    return True


def _extract_mfcc_features(
    *,
    audio_data: np.ndarray,
    sample_rate_hz: int,
    mfcc_count: int,
    fft_size: int,
    hop_length: int,
    window_length:int,
) -> dict[str, float]:
    """Extract MFCC, delta, and delta-delta summaries."""

    mfcc = librosa.feature.mfcc(
        y=audio_data,
        sr=sample_rate_hz,
        n_mfcc=mfcc_count,
        n_fft=fft_size,
        hop_length=hop_length,
        win_length=window_length,
    )

    if (
        mfcc.ndim != 2
        or mfcc.shape[0] != mfcc_count
        or mfcc.shape[1] < 2
    ):
        raise ValueError(
            "MFCC extraction returned an unexpected "
            "matrix shape."
        )

    delta_width = min(
        9,
        int(mfcc.shape[1]),
    )

    if delta_width % 2 == 0:
        delta_width -= 1

    if delta_width < 3:
        raise ValueError(
            "Too few MFCC frames were available for "
            "delta-feature extraction."
        )

    mfcc_delta = librosa.feature.delta(
        mfcc,
        width=delta_width,
        order=1,
        mode="nearest",
    )

    mfcc_delta_delta = (
        librosa.feature.delta(
            mfcc,
            width=delta_width,
            order=2,
            mode="nearest",
        )
    )

    feature_map: dict[str, float] = {}

    feature_matrices = (
        (
            "mfcc",
            mfcc,
        ),
        (
            "mfcc_delta",
            mfcc_delta,
        ),
        (
            "mfcc_delta2",
            mfcc_delta_delta,
        ),
    )

    for family_name, matrix in feature_matrices:
        for coefficient_index in range(
            mfcc_count
        ):
            coefficient_values = (
                matrix[
                    coefficient_index,
                    :,
                ]
            )

            added = _add_summary_features(
                feature_map=feature_map,
                prefix=(
                    f"{family_name}_"
                    f"{coefficient_index + 1:02d}"
                ),
                values=coefficient_values,
            )

            if not added:
                raise ValueError(
                    "A required MFCC coefficient "
                    "contained no finite values."
                )

    return feature_map


def _extract_pitch_features(
    *,
    audio_data: np.ndarray,
    sample_rate_hz: int,
    pitch_floor_hz: float,
    pitch_ceiling_hz: float,
    fft_size: int,
    hop_length: int,
) -> tuple[
    dict[str, float],
    list[str],
    list[str],
]:
    """
    Extract F0 summaries with librosa.pyin.

    Pitch may be unavailable for valid speech. In that case,
    deterministic zero-valued pitch summaries are returned and
    the limitation is recorded.
    """

    warnings: list[str] = []
    limitations: list[str] = []

    feature_map: dict[str, float] = {}

    try:
        f0, voiced_flag, voiced_probability = (
            librosa.pyin(
                y=audio_data,
                fmin=pitch_floor_hz,
                fmax=pitch_ceiling_hz,
                sr=sample_rate_hz,
                frame_length=fft_size,
                hop_length=hop_length,
            )
        )

    except (
        ValueError,
        RuntimeError,
        FloatingPointError,
    ) as exc:
        warnings.append(
            "Pitch extraction failed; deterministic "
            "fallback values were used."
        )

        limitations.append(
            "Pitch-based evidence is unavailable because "
            f"F0 extraction failed: {exc}"
        )

        for summary_name in SUMMARY_NAMES:
            feature_map[
                f"pitch_f0_hz_{summary_name}"
            ] = 0.0

        feature_map[
            "pitch_f0_hz_range"
        ] = 0.0

        feature_map[
            "pitch_voiced_frame_ratio"
        ] = 0.0

        feature_map[
            "pitch_mean_voiced_probability"
        ] = 0.0

        feature_map[
            "pitch_available"
        ] = 0.0

        return (
            feature_map,
            warnings,
            limitations,
        )

    f0_array = np.asarray(
        f0,
        dtype=np.float64,
    )

    valid_f0 = f0_array[
        np.isfinite(f0_array)
        & (
            f0_array
            >= pitch_floor_hz
        )
        & (
            f0_array
            <= pitch_ceiling_hz
        )
    ]

    if valid_f0.size <= 0:
        limitations.append(
            "No reliable voiced F0 frames were found. "
            "Pitch features were set to deterministic "
            "fallback values."
        )

        for summary_name in SUMMARY_NAMES:
            feature_map[
                f"pitch_f0_hz_{summary_name}"
            ] = 0.0

        feature_map[
            "pitch_f0_hz_range"
        ] = 0.0

        feature_map[
            "pitch_available"
        ] = 0.0

    else:
        _add_summary_features(
            feature_map=feature_map,
            prefix="pitch_f0_hz",
            values=valid_f0,
        )

        feature_map[
            "pitch_f0_hz_range"
        ] = float(
            np.max(valid_f0)
            - np.min(valid_f0)
        )

        feature_map[
            "pitch_available"
        ] = 1.0

    voiced_flag_array = np.asarray(
        voiced_flag,
        dtype=bool,
    )

    if voiced_flag_array.size > 0:
        feature_map[
            "pitch_voiced_frame_ratio"
        ] = float(
            np.mean(
                voiced_flag_array
            )
        )

    else:
        feature_map[
            "pitch_voiced_frame_ratio"
        ] = 0.0

    finite_voiced_probability = _finite_values(
        np.asarray(
            voiced_probability,
            dtype=np.float64,
        )
    )

    if finite_voiced_probability.size > 0:
        feature_map[
            "pitch_mean_voiced_probability"
        ] = float(
            np.mean(
                finite_voiced_probability
            )
        )

    else:
        feature_map[
            "pitch_mean_voiced_probability"
        ] = 0.0

    return (
        feature_map,
        warnings,
        limitations,
    )


def _extract_energy_features(
    *,
    audio_data: np.ndarray,
    fft_size: int,
    hop_length: int,
    window_length: int,
) -> dict[str, float]:
    """Extract RMS energy summaries."""

    rms = librosa.feature.rms(
        y=audio_data,
        frame_length=fft_size,
        hop_length=hop_length,
        center=True,
    )[0]

    feature_map: dict[str, float] = {}

    added = _add_summary_features(
        feature_map=feature_map,
        prefix="energy_rms",
        values=rms,
    )

    if not added:
        raise ValueError(
            "RMS extraction returned no finite values."
        )

    peak_amplitude = float(
        np.max(
            np.abs(
                audio_data
            )
        )
    )

    rms_amplitude = float(
        np.sqrt(
            np.mean(
                np.square(
                    np.asarray(
                        audio_data,
                        dtype=np.float64,
                    )
                )
            )
        )
    )

    feature_map[
        "energy_peak_amplitude"
    ] = peak_amplitude

    feature_map[
        "energy_global_rms"
    ] = rms_amplitude

    feature_map[
        "energy_peak_to_rms_ratio"
    ] = (
        peak_amplitude
        / max(
            rms_amplitude,
            MINIMUM_NUMERIC_VALUE,
        )
    )

    del window_length

    return feature_map


def _extract_timing_features(
    *,
    selected_segments: list[
        AcousticSpeechSegment
    ],
    audio_duration_seconds: float,
) -> dict[str, float]:
    """Extract speech-segment and pause timing summaries."""

    ordered_segments = sorted(
        selected_segments,
        key=lambda segment: (
            segment.start_seconds,
            segment.end_seconds,
        ),
    )

    if not ordered_segments:
        raise ValueError(
            "Timing extraction requires selected speech "
            "segments."
        )

    durations = np.asarray(
        [
            segment.duration_seconds
            for segment in ordered_segments
        ],
        dtype=np.float64,
    )

    usable_speech_seconds = float(
        np.sum(durations)
    )

    speech_ratio = (
        usable_speech_seconds
        / audio_duration_seconds
    )

    speech_ratio = max(
        0.0,
        min(
            1.0,
            speech_ratio,
        ),
    )

    pause_durations = np.asarray(
        [
            max(
                0.0,
                next_segment.start_seconds
                - current_segment.end_seconds,
            )
            for current_segment, next_segment in zip(
                ordered_segments,
                ordered_segments[1:],
            )
            if (
                next_segment.start_seconds
                > current_segment.end_seconds
            )
        ],
        dtype=np.float64,
    )

    feature_map: dict[str, float] = {
        "timing_usable_speech_seconds": (
            usable_speech_seconds
        ),
        "timing_speech_ratio": (
            speech_ratio
        ),
        "timing_silence_ratio": (
            1.0 - speech_ratio
        ),
        "timing_selected_segment_count": float(
            len(ordered_segments)
        ),
        "timing_pause_count": float(
            pause_durations.size
        ),
    }

    _add_summary_features(
        feature_map=feature_map,
        prefix="timing_segment_duration_seconds",
        values=durations,
    )

    if pause_durations.size > 0:
        _add_summary_features(
            feature_map=feature_map,
            prefix="timing_pause_duration_seconds",
            values=pause_durations,
        )

        feature_map[
            "timing_total_pause_seconds"
        ] = float(
            np.sum(pause_durations)
        )

    else:
        for summary_name in SUMMARY_NAMES:
            feature_map[
                "timing_pause_duration_seconds_"
                f"{summary_name}"
            ] = 0.0

        feature_map[
            "timing_total_pause_seconds"
        ] = 0.0

    return feature_map


def _extract_spectral_features(
    *,
    audio_data: np.ndarray,
    sample_rate_hz: int,
    fft_size: int,
    hop_length: int,
    window_length: int,
    rolloff_percentage: float,
) -> dict[str, float]:
    """Extract spectral summary features."""

    spectral_centroid = (
        librosa.feature.spectral_centroid(
            y=audio_data,
            sr=sample_rate_hz,
            n_fft=fft_size,
            hop_length=hop_length,
            win_length=window_length,
        )[0]
    )

    spectral_bandwidth = (
        librosa.feature.spectral_bandwidth(
            y=audio_data,
            sr=sample_rate_hz,
            n_fft=fft_size,
            hop_length=hop_length,
            win_length=window_length,
        )[0]
    )

    spectral_rolloff = (
        librosa.feature.spectral_rolloff(
            y=audio_data,
            sr=sample_rate_hz,
            n_fft=fft_size,
            hop_length=hop_length,
            win_length=window_length,
            roll_percent=(
                rolloff_percentage
            ),
        )[0]
    )

    zero_crossing_rate = (
        librosa.feature.zero_crossing_rate(
            y=audio_data,
            frame_length=fft_size,
            hop_length=hop_length,
        )[0]
    )

    magnitude_spectrogram = np.abs(
        librosa.stft(
            y=audio_data,
            n_fft=fft_size,
            hop_length=hop_length,
            win_length=window_length,
        )
    )

    spectral_contrast = (
        librosa.feature.spectral_contrast(
            S=magnitude_spectrogram,
            sr=sample_rate_hz,
        )
    )

    feature_map: dict[str, float] = {}

    required_features = (
        (
            "spectral_centroid_hz",
            spectral_centroid,
        ),
        (
            "spectral_bandwidth_hz",
            spectral_bandwidth,
        ),
        (
            "spectral_rolloff_hz",
            spectral_rolloff,
        ),
        (
            "spectral_zero_crossing_rate",
            zero_crossing_rate,
        ),
    )

    for prefix, values in required_features:
        added = _add_summary_features(
            feature_map=feature_map,
            prefix=prefix,
            values=values,
        )

        if not added:
            raise ValueError(
                f"{prefix} contained no finite values."
            )

    if (
        spectral_contrast.ndim != 2
        or spectral_contrast.shape[0] <= 0
    ):
        raise ValueError(
            "Spectral contrast extraction returned an "
            "unexpected matrix shape."
        )

    for band_index in range(
        spectral_contrast.shape[0]
    ):
        added = _add_summary_features(
            feature_map=feature_map,
            prefix=(
                "spectral_contrast_band_"
                f"{band_index + 1:02d}"
            ),
            values=(
                spectral_contrast[
                    band_index,
                    :,
                ]
            ),
        )

        if not added:
            raise ValueError(
                "A spectral contrast band contained no "
                "finite values."
            )

    return feature_map


def _validate_feature_map(
    feature_map: dict[str, float],
) -> None:
    """Reject missing, duplicate, or non-finite feature values."""

    if not feature_map:
        raise ValueError(
            "No acoustic features were extracted."
        )

    for feature_name, feature_value in (
        feature_map.items()
    ):
        if not feature_name.strip():
            raise ValueError(
                "Acoustic feature names cannot be empty."
            )

        if isinstance(feature_value, bool):
            raise ValueError(
                f"Feature '{feature_name}' contains a "
                "Boolean value instead of a numeric value."
            )

        if not isinstance(
            feature_value,
            (int, float, np.number),
        ):
            raise ValueError(
                f"Feature '{feature_name}' is not numeric."
            )

        if not math.isfinite(
            float(feature_value)
        ):
            raise ValueError(
                f"Feature '{feature_name}' contains a "
                "non-finite value."
            )


def _write_feature_artifacts(
    *,
    request_id: str,
    output_directory: Path,
    feature_schema_version: str,
    sample_rate_hz: int,
    selected_segment_ids: list[str],
    feature_names: list[str],
    feature_values: list[float],
    feature_group_names: list[str],
    warnings: list[str],
    limitations: list[str],
) -> tuple[Path, Path]:
    """Save ordered feature data as NPZ and JSON."""

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not output_directory.is_dir():
        raise OSError(
            "The feature output path is not a directory."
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

    metadata = {
        "request_id": request_id,
        "feature_schema_version": (
            feature_schema_version
        ),
        "sample_rate_hz": (
            sample_rate_hz
        ),
        "selected_segment_ids": (
            selected_segment_ids
        ),
        "feature_group_names": (
            feature_group_names
        ),
        "feature_count": len(
            feature_names
        ),
        "features": {
            feature_name: feature_value
            for feature_name, feature_value
            in zip(
                feature_names,
                feature_values,
                strict=True,
            )
        },
        "warnings": warnings,
        "limitations": limitations,
    }

    metadata_path.write_text(
        json.dumps(
            metadata,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    if not artifact_path.is_file():
        raise OSError(
            "The acoustic feature artifact was not created."
        )

    if not metadata_path.is_file():
        raise OSError(
            "The acoustic feature metadata file was not "
            "created."
        )

    return (
        artifact_path,
        metadata_path,
    )


def extract_acoustic_features(
    request: AcousticFeatureRequest,
) -> AcousticFeatureResult:
    """
    Extract deterministic acoustic features from VAD speech.

    Feature groups:
    - MFCC, delta MFCC, and delta-delta MFCC summaries
    - F0 and voiced-frame summaries
    - RMS energy summaries
    - VAD-derived timing summaries
    - spectral summaries

    Large frame-level arrays are not returned. The ordered
    aggregate feature vector is returned and also saved as NPZ
    and readable JSON artifacts.

    This tool does not classify the speaker's accent.
    """

    logger.info(
        "Acoustic Feature Tool started"
    )

    settings = get_settings()

    try:
        validated_request = (
            AcousticFeatureRequest
            .model_validate(request)
        )

    except ValidationError as exc:
        request_schema_version = getattr(
            request,
            "feature_schema_version",
            settings
            .acoustic_feature_schema_version,
        )

        return _build_failure_result(
            feature_schema_version=str(
                request_schema_version
            ),
            error_code=(
                AcousticAnalysisErrorCode
                .INVALID_REQUEST
            ),
            message=(
                "The acoustic-feature request failed "
                f"Pydantic validation: {exc}"
            ),
            user_message=(
                "The acoustic-feature request is invalid."
            ),
            retryable=False,
            details={
                "validation_error": str(exc),
            },
        )

    feature_schema_version = (
        validated_request
        .feature_schema_version
    )

    audio_path = (
        validated_request.audio_path
    )

    path_failure = _validate_audio_file(
        audio_path,
        feature_schema_version=(
            feature_schema_version
        ),
    )

    if path_failure is not None:
        return path_failure

    audio_result = _load_audio(
        audio_path,
        expected_sample_rate_hz=(
            validated_request.sample_rate_hz
        ),
        feature_schema_version=(
            feature_schema_version
        ),
    )

    if isinstance(
        audio_result,
        AcousticFeatureResult,
    ):
        return audio_result

    audio_data, sample_rate_hz = (
        audio_result
    )

    actual_duration_seconds = (
        len(audio_data)
        / float(sample_rate_hz)
    )

    warnings: list[str] = []
    limitations: list[str] = []

    if (
        abs(
            actual_duration_seconds
            - validated_request
            .audio_duration_seconds
        )
        > 0.10
    ):
        warnings.append(
            "The supplied audio duration differed from "
            "the decoded duration."
        )

    try:
        (
            selected_audio,
            selected_segment_ids,
        ) = _concatenate_selected_audio(
            audio_data=audio_data,
            sample_rate_hz=sample_rate_hz,
            segments=(
                validated_request
                .selected_segments
            ),
        )

    except (
        TypeError,
        ValueError,
    ) as exc:
        return _build_failure_result(
            feature_schema_version=(
                feature_schema_version
            ),
            error_code=(
                AcousticAnalysisErrorCode
                .AUDIO_SEGMENT_EXTRACTION_FAILED
            ),
            message=(
                "Selected speech segments could not be "
                f"extracted: {exc}"
            ),
            user_message=(
                "Selected speech could not be prepared "
                "for acoustic feature extraction."
            ),
            retryable=False,
            details={
                "exception_type": (
                    type(exc).__name__
                ),
            },
        )

    feature_map: dict[str, float] = {}
    feature_group_names: list[str] = []

    try:
        mfcc_features = (
            _extract_mfcc_features(
                audio_data=selected_audio,
                sample_rate_hz=(
                    sample_rate_hz
                ),
                mfcc_count=(
                    settings
                    .acoustic_mfcc_count
                ),
                fft_size=(
                    settings
                    .acoustic_pitch_frame_length
                ),
                hop_length=(
                    settings
                    .acoustic_hop_length
                ),
                window_length=(
                    settings
                    .acoustic_window_length
                ),
            )
        )

        feature_map.update(
            mfcc_features
        )

        feature_group_names.append(
            "mfcc"
        )

    except Exception as exc:
        return _build_failure_result(
            feature_schema_version=(
                feature_schema_version
            ),
            error_code=(
                AcousticAnalysisErrorCode
                .MFCC_EXTRACTION_FAILED
            ),
            message=(
                "MFCC feature extraction failed: "
                f"{exc}"
            ),
            user_message=(
                "Required MFCC features could not be "
                "extracted."
            ),
            retryable=False,
            details={
                "exception_type": (
                    type(exc).__name__
                ),
            },
        )

    try:
        (
            pitch_features,
            pitch_warnings,
            pitch_limitations,
        ) = _extract_pitch_features(
            audio_data=selected_audio,
            sample_rate_hz=(
                sample_rate_hz
            ),
            pitch_floor_hz=(
                settings
                .acoustic_pitch_floor_hz
            ),
            pitch_ceiling_hz=(
                settings
                .acoustic_pitch_ceiling_hz
            ),
            fft_size=(
                settings
                .acoustic_fft_size
            ),
            hop_length=(
                settings
                .acoustic_hop_length
            ),
        )

        feature_map.update(
            pitch_features
        )

        feature_group_names.append(
            "pitch"
        )

        warnings.extend(
            pitch_warnings
        )

        limitations.extend(
            pitch_limitations
        )

    except Exception as exc:
        logger.warning(
            "Pitch feature extraction produced an "
            "unexpected failure: %s",
            exc,
        )

        limitations.append(
            "Pitch features were unavailable because of "
            "an unexpected extraction failure."
        )

        for summary_name in SUMMARY_NAMES:
            feature_map[
                f"pitch_f0_hz_{summary_name}"
            ] = 0.0

        feature_map[
            "pitch_f0_hz_range"
        ] = 0.0

        feature_map[
            "pitch_voiced_frame_ratio"
        ] = 0.0

        feature_map[
            "pitch_mean_voiced_probability"
        ] = 0.0

        feature_map[
            "pitch_available"
        ] = 0.0

        feature_group_names.append(
            "pitch"
        )

    try:
        energy_features = (
            _extract_energy_features(
                audio_data=selected_audio,
                fft_size=(
                    settings
                    .acoustic_fft_size
                ),
                hop_length=(
                    settings
                    .acoustic_hop_length
                ),
                window_length=(
                    settings
                    .acoustic_window_length
                ),
            )
        )

        feature_map.update(
            energy_features
        )

        feature_group_names.append(
            "energy"
        )

    except Exception as exc:
        return _build_failure_result(
            feature_schema_version=(
                feature_schema_version
            ),
            error_code=(
                AcousticAnalysisErrorCode
                .ENERGY_EXTRACTION_FAILED
            ),
            message=(
                "Energy feature extraction failed: "
                f"{exc}"
            ),
            user_message=(
                "Required energy features could not be "
                "extracted."
            ),
            retryable=False,
            details={
                "exception_type": (
                    type(exc).__name__
                ),
            },
        )

    try:
        selected_segments = [
            segment
            for segment
            in validated_request
            .selected_segments
            if segment.selected
        ]

        timing_features = (
            _extract_timing_features(
                selected_segments=(
                    selected_segments
                ),
                audio_duration_seconds=(
                    actual_duration_seconds
                ),
            )
        )

        feature_map.update(
            timing_features
        )

        feature_group_names.append(
            "timing"
        )

    except Exception as exc:
        return _build_failure_result(
            feature_schema_version=(
                feature_schema_version
            ),
            error_code=(
                AcousticAnalysisErrorCode
                .TIMING_EXTRACTION_FAILED
            ),
            message=(
                "Timing feature extraction failed: "
                f"{exc}"
            ),
            user_message=(
                "Required timing features could not be "
                "extracted."
            ),
            retryable=False,
            details={
                "exception_type": (
                    type(exc).__name__
                ),
            },
        )

    try:
        spectral_features = (
            _extract_spectral_features(
                audio_data=selected_audio,
                sample_rate_hz=(
                    sample_rate_hz
                ),
                fft_size=(
                    settings
                    .acoustic_fft_size
                ),
                hop_length=(
                    settings
                    .acoustic_hop_length
                ),
                window_length=(
                    settings
                    .acoustic_window_length
                ),
                rolloff_percentage=(
                    settings
                    .acoustic_spectral_rolloff_percentage
                ),
            )
        )

        feature_map.update(
            spectral_features
        )

        feature_group_names.append(
            "spectral"
        )

    except Exception as exc:
        return _build_failure_result(
            feature_schema_version=(
                feature_schema_version
            ),
            error_code=(
                AcousticAnalysisErrorCode
                .SPECTRAL_EXTRACTION_FAILED
            ),
            message=(
                "Spectral feature extraction failed: "
                f"{exc}"
            ),
            user_message=(
                "Required spectral features could not be "
                "extracted."
            ),
            retryable=False,
            details={
                "exception_type": (
                    type(exc).__name__
                ),
            },
        )

    try:
        _validate_feature_map(
            feature_map
        )

    except ValueError as exc:
        return _build_failure_result(
            feature_schema_version=(
                feature_schema_version
            ),
            error_code=(
                AcousticAnalysisErrorCode
                .NON_FINITE_FEATURE_VALUE
            ),
            message=(
                "The extracted acoustic feature vector "
                f"is invalid: {exc}"
            ),
            user_message=(
                "The extracted acoustic features could "
                "not be validated."
            ),
            retryable=False,
        )

    feature_names = list(
        feature_map.keys()
    )

    feature_values = [
        float(
            feature_map[feature_name]
        )
        for feature_name in feature_names
    ]

    warnings = _normalize_messages(
        warnings
    )

    limitations = _normalize_messages(
        limitations
    )

    try:
        (
            feature_artifact_path,
            feature_metadata_path,
        ) = _write_feature_artifacts(
            request_id=(
                validated_request.request_id
            ),
            output_directory=(
                validated_request
                .output_directory
            ),
            feature_schema_version=(
                feature_schema_version
            ),
            sample_rate_hz=(
                sample_rate_hz
            ),
            selected_segment_ids=(
                selected_segment_ids
            ),
            feature_names=feature_names,
            feature_values=feature_values,
            feature_group_names=(
                feature_group_names
            ),
            warnings=warnings,
            limitations=limitations,
        )

    except (
        OSError,
        ValueError,
        TypeError,
    ) as exc:
        return _build_failure_result(
            feature_schema_version=(
                feature_schema_version
            ),
            error_code=(
                AcousticAnalysisErrorCode
                .FEATURE_ARTIFACT_WRITE_FAILED
            ),
            message=(
                "The acoustic feature artifacts could "
                f"not be saved: {exc}"
            ),
            user_message=(
                "The extracted acoustic features could "
                "not be saved."
            ),
            retryable=True,
            details={
                "output_directory": str(
                    validated_request
                    .output_directory
                ),
                "exception_type": (
                    type(exc).__name__
                ),
            },
        )

    pitch_available = (
        feature_map.get(
            "pitch_available",
            0.0,
        )
        >= 0.5
    )

    status = (
        "success"
        if pitch_available
        and not limitations
        else "limited"
    )

    if not pitch_available:
        limitations.append(
            "The acoustic vector remains usable, but "
            "pitch evidence is unavailable."
        )

    warnings = _normalize_messages(
        warnings
    )

    limitations = _normalize_messages(
        limitations
    )

    result = AcousticFeatureResult(
        status=status,
        feature_schema_version=(
            feature_schema_version
        ),
        feature_names=feature_names,
        feature_values=feature_values,
        selected_segment_ids=(
            selected_segment_ids
        ),
        feature_count=len(
            feature_names
        ),
        valid_feature_count=len(
            feature_values
        ),
        missing_feature_count=0,
        feature_artifact_path=(
            feature_artifact_path
        ),
        feature_metadata_path=(
            feature_metadata_path
        ),
        feature_group_names=(
            feature_group_names
        ),
        warnings=warnings,
        limitations=limitations,
        error=None,
    )

    logger.info(
        "Acoustic Feature Tool completed: "
        "status=%s, schema=%s, features=%s, "
        "segments=%s",
        result.status,
        result.feature_schema_version,
        result.feature_count,
        len(result.selected_segment_ids),
    )

    return result