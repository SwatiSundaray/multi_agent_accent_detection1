import logging
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from pydantic import ValidationError
from silero_vad import (
    get_speech_timestamps,
    load_silero_vad,
)

from config.settings import get_settings
from models.acoustic_models import (
    AcousticSpeechSegment,
    VadRequest,
    VadResult,
)
from models.error_models import (
    AcousticAnalysisErrorCode,
    create_acoustic_analysis_error,
)


logger = logging.getLogger(__name__)

COMPONENT_NAME = "vad_tool"

TEMPORAL_REGION_NAMES = (
    "early",
    "middle",
    "final",
)

TEMPORAL_REGION_COUNT = len(
    TEMPORAL_REGION_NAMES
)


def _build_failure_result(
    *,
    model_name: str,
    error_code: AcousticAnalysisErrorCode,
    message: str,
    user_message: str,
    retryable: bool = False,
    details: dict[str, Any] | None = None,
) -> VadResult:
    """Create a controlled failed VAD result."""

    error = create_acoustic_analysis_error(
        component=COMPONENT_NAME,
        error_code=error_code,
        message=message,
        user_message=user_message,
        retryable=retryable,
        details=details,
    )

    return VadResult(
        status=(
            "retryable_failure"
            if retryable
            else "terminal_failure"
        ),
        model_name=model_name,
        segments=[],
        selected_segment_ids=[],
        usable_speech_seconds=0.0,
        speech_ratio=0.0,
        warnings=[],
        limitations=[],
        error=error,
    )


@lru_cache(maxsize=1)
def _load_vad_model() -> Any:
    """Load and cache the configured Silero VAD model."""

    try:
        model = load_silero_vad()

    except ImportError as exc:
        raise RuntimeError(
            "The silero-vad package is not available."
        ) from exc

    except Exception as exc:
        raise RuntimeError(
            "The Silero VAD model could not be loaded: "
            f"{exc}"
        ) from exc

    if model is None:
        raise RuntimeError(
            "Silero VAD returned no model instance."
        )

    return model


def _validate_audio_file(
    audio_path: Path,
    *,
    model_name: str,
) -> VadResult | None:
    """Validate the audio path before reading samples."""

    if not audio_path.exists():
        return _build_failure_result(
            model_name=model_name,
            error_code=(
                AcousticAnalysisErrorCode
                .AUDIO_FILE_NOT_FOUND
            ),
            message=(
                "The normalized audio file does not exist: "
                f"{audio_path}"
            ),
            user_message=(
                "The normalized audio file could not be "
                "found."
            ),
            retryable=False,
            details={
                "audio_path": str(audio_path),
            },
        )

    if not audio_path.is_file():
        return _build_failure_result(
            model_name=model_name,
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
            model_name=model_name,
            error_code=(
                AcousticAnalysisErrorCode
                .INVALID_AUDIO_PATH
            ),
            message=(
                "The audio file metadata could not be "
                f"read: {exc}"
            ),
            user_message=(
                "The normalized audio file could not be "
                "accessed."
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
            model_name=model_name,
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
                "file_size_bytes": file_size_bytes,
            },
        )

    return None


def _load_audio(
    audio_path: Path,
    *,
    expected_sample_rate_hz: int,
    model_name: str,
) -> tuple[np.ndarray, int] | VadResult:
    """Load and validate mono float32 audio for Silero VAD."""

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
            model_name=model_name,
            error_code=(
                AcousticAnalysisErrorCode
                .AUDIO_DECODE_FAILED
            ),
            message=(
                "SoundFile could not read the audio "
                f"samples: {exc}"
            ),
            user_message=(
                "The audio could not be prepared for "
                "speech detection."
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
            model_name=model_name,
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
            details={
                "audio_path": str(audio_path),
            },
        )

    channel_count = int(
        audio_data.shape[1]
    )

    if channel_count != 1:
        return _build_failure_result(
            model_name=model_name,
            error_code=(
                AcousticAnalysisErrorCode
                .INVALID_CHANNEL_COUNT
            ),
            message=(
                "Silero VAD requires normalized mono "
                f"audio, but received {channel_count} "
                "channels."
            ),
            user_message=(
                "The normalized audio must contain one "
                "channel."
            ),
            retryable=False,
            details={
                "expected_channels": 1,
                "actual_channels": channel_count,
            },
        )

    if sample_rate_hz != expected_sample_rate_hz:
        return _build_failure_result(
            model_name=model_name,
            error_code=(
                AcousticAnalysisErrorCode
                .INVALID_SAMPLE_RATE
            ),
            message=(
                "Silero VAD received an unexpected sample "
                f"rate. Expected "
                f"{expected_sample_rate_hz} Hz, received "
                f"{sample_rate_hz} Hz."
            ),
            user_message=(
                "The normalized audio uses an unsupported "
                "sample rate."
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
            model_name=model_name,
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
                "The normalized audio contains invalid "
                "samples."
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


def _normalize_raw_intervals(
    raw_timestamps: list[
        dict[str, Any]
    ],
    *,
    sample_rate_hz: int,
    audio_duration_seconds: float,
) -> list[tuple[float, float]]:
    """
    Validate Silero timestamps expressed in seconds.

    Silero is invoked with return_seconds=True. Therefore,
    timestamp values are never interpreted as sample indexes.
    """

    del sample_rate_hz

    intervals: list[
        tuple[float, float]
    ] = []

    for timestamp in raw_timestamps:
        if not isinstance(
            timestamp,
            dict,
        ):
            continue

        raw_start = timestamp.get(
            "start"
        )

        raw_end = timestamp.get(
            "end"
        )

        if (
            not isinstance(
                raw_start,
                (int, float),
            )
            or isinstance(
                raw_start,
                bool,
            )
        ):
            continue

        if (
            not isinstance(
                raw_end,
                (int, float),
            )
            or isinstance(
                raw_end,
                bool,
            )
        ):
            continue

        start_seconds = float(
            raw_start
        )

        end_seconds = float(
            raw_end
        )

        if (
            not math.isfinite(
                start_seconds
            )
            or not math.isfinite(
                end_seconds
            )
        ):
            continue

        start_seconds = max(
            0.0,
            start_seconds,
        )

        end_seconds = min(
            audio_duration_seconds,
            end_seconds,
        )

        if (
            start_seconds
            >= audio_duration_seconds
        ):
            continue

        if end_seconds <= start_seconds:
            continue

        intervals.append(
            (
                start_seconds,
                end_seconds,
            )
        )

    intervals.sort(
        key=lambda interval: (
            interval[0],
            interval[1],
        )
    )

    return intervals


def _merge_close_intervals(
    intervals: list[
        tuple[float, float]
    ],
    *,
    merge_gap_seconds: float,
) -> list[tuple[float, float]]:
    """Merge intervals separated by a configured short gap."""

    if not intervals:
        return []

    ordered_intervals = sorted(
        intervals,
        key=lambda interval: (
            interval[0],
            interval[1],
        ),
    )

    merged: list[
        tuple[float, float]
    ] = []

    current_start, current_end = (
        ordered_intervals[0]
    )

    for (
        next_start,
        next_end,
    ) in ordered_intervals[1:]:
        gap_seconds = (
            next_start
            - current_end
        )

        if gap_seconds <= merge_gap_seconds:
            current_end = max(
                current_end,
                next_end,
            )

            continue

        merged.append(
            (
                current_start,
                current_end,
            )
        )

        current_start = next_start
        current_end = next_end

    merged.append(
        (
            current_start,
            current_end,
        )
    )

    return merged


def _split_long_interval(
    *,
    start_seconds: float,
    end_seconds: float,
    maximum_segment_seconds: float,
) -> list[tuple[float, float]]:
    """Split one long speech interval into bounded segments."""

    intervals: list[
        tuple[float, float]
    ] = []

    current_start = (
        start_seconds
    )

    while (
        end_seconds
        - current_start
        > maximum_segment_seconds
    ):
        current_end = (
            current_start
            + maximum_segment_seconds
        )

        intervals.append(
            (
                current_start,
                current_end,
            )
        )

        current_start = (
            current_end
        )

    if end_seconds > current_start:
        intervals.append(
            (
                current_start,
                end_seconds,
            )
        )

    return intervals


def _split_long_intervals(
    intervals: list[
        tuple[float, float]
    ],
    *,
    maximum_segment_seconds: float,
) -> list[tuple[float, float]]:
    """Split every speech interval using the configured limit."""

    split_intervals: list[
        tuple[float, float]
    ] = []

    for (
        start_seconds,
        end_seconds,
    ) in intervals:
        split_intervals.extend(
            _split_long_interval(
                start_seconds=(
                    start_seconds
                ),
                end_seconds=(
                    end_seconds
                ),
                maximum_segment_seconds=(
                    maximum_segment_seconds
                ),
            )
        )

    return split_intervals


def _get_temporal_region_index(
    *,
    start_seconds: float,
    end_seconds: float,
    audio_duration_seconds: float,
) -> int:
    """
    Assign an interval to early, middle, or final third.

    An interval is assigned using its midpoint so that every
    interval belongs to exactly one temporal region.
    """

    if audio_duration_seconds <= 0.0:
        return 0

    midpoint_seconds = (
        start_seconds
        + end_seconds
    ) / 2.0

    region_duration_seconds = (
        audio_duration_seconds
        / float(
            TEMPORAL_REGION_COUNT
        )
    )

    if region_duration_seconds <= 0.0:
        return 0

    region_index = int(
        midpoint_seconds
        / region_duration_seconds
    )

    return max(
        0,
        min(
            TEMPORAL_REGION_COUNT - 1,
            region_index,
        ),
    )


def _build_segments(
    intervals: list[
        tuple[float, float]
    ],
    *,
    audio_duration_seconds: float,
    minimum_raw_speech_seconds: float,
    minimum_selected_segment_seconds: float,
    maximum_analyzed_speech_seconds: float,
) -> list:
    """
    Build selected and rejected VAD segment records.

    Selection is distributed across early, middle, and final
    thirds. One-third of the speech budget is initially allocated
    to each region. Any unused budget is redistributed among the
    remaining eligible intervals in chronological order.

    Adjacent portions selected from the same original interval are
    merged before creating the final segment records.
    """

    if not intervals:
        return []

    if audio_duration_seconds <= 0.0:
        return []

    if maximum_analyzed_speech_seconds <= 0.0:
        return []

    ordered_intervals = sorted(
        intervals,
        key=lambda interval: (
            interval[0],
            interval[1],
        ),
    )

    per_region_budget_seconds = (
        maximum_analyzed_speech_seconds
        / float(
            TEMPORAL_REGION_COUNT
        )
    )

    interval_cursors: dict[
        int,
        float,
    ] = {
        interval_index: start_seconds
        for interval_index, (
            start_seconds,
            _,
        ) in enumerate(
            ordered_intervals
        )
    }

    eligible_interval_indexes: list[int] = []

    selected_portions: list[
        tuple[
            float,
            float,
            int,
        ]
    ] = []

    rejected_portions: list[
        tuple[
            float,
            float,
            str,
            int,
        ]
    ] = []

    # ---------------------------------------------------------
    # Validate interval eligibility.
    # ---------------------------------------------------------

    for interval_index, (
        start_seconds,
        end_seconds,
    ) in enumerate(
        ordered_intervals
    ):
        duration_seconds = (
            end_seconds
            - start_seconds
        )

        if duration_seconds <= 0.0:
            continue

        if (
            duration_seconds
            < minimum_raw_speech_seconds
        ):
            rejected_portions.append(
                (
                    start_seconds,
                    end_seconds,
                    (
                        "The detected speech interval is "
                        "shorter than the minimum raw-speech "
                        "duration."
                    ),
                    interval_index,
                )
            )

            continue

        if (
            duration_seconds
            < minimum_selected_segment_seconds
        ):
            rejected_portions.append(
                (
                    start_seconds,
                    end_seconds,
                    (
                        "The detected speech interval is "
                        "too short for acoustic analysis."
                    ),
                    interval_index,
                )
            )

            continue

        eligible_interval_indexes.append(
            interval_index
        )

    total_selected_seconds = 0.0

    def select_from_interval(
        *,
        interval_index: int,
        available_budget_seconds: float,
    ) -> float:
        """
        Select speech from an interval's current cursor.

        Return the selected duration in seconds.
        """

        nonlocal total_selected_seconds

        if available_budget_seconds <= 0.0:
            return 0.0

        (
            _,
            original_end_seconds,
        ) = ordered_intervals[
            interval_index
        ]

        current_start_seconds = (
            interval_cursors[
                interval_index
            ]
        )

        remaining_interval_seconds = (
            original_end_seconds
            - current_start_seconds
        )

        if (
            remaining_interval_seconds
            < minimum_selected_segment_seconds
        ):
            return 0.0

        remaining_global_budget = max(
            0.0,
            (
                maximum_analyzed_speech_seconds
                - total_selected_seconds
            ),
        )

        selectable_seconds = min(
            remaining_interval_seconds,
            available_budget_seconds,
            remaining_global_budget,
        )

        if (
            selectable_seconds
            < minimum_selected_segment_seconds
        ):
            return 0.0

        selected_end_seconds = (
            current_start_seconds
            + selectable_seconds
        )

        selected_portions.append(
            (
                current_start_seconds,
                selected_end_seconds,
                interval_index,
            )
        )

        interval_cursors[
            interval_index
        ] = selected_end_seconds

        total_selected_seconds += (
            selectable_seconds
        )

        return selectable_seconds

    # ---------------------------------------------------------
    # First pass: reserve equal speech from each temporal third.
    # ---------------------------------------------------------

    for region_index in range(
        TEMPORAL_REGION_COUNT
    ):
        remaining_region_budget = (
            per_region_budget_seconds
        )

        region_interval_indexes = [
            interval_index
            for interval_index
            in eligible_interval_indexes
            if _get_temporal_region_index(
                start_seconds=(
                    ordered_intervals[
                        interval_index
                    ][0]
                ),
                end_seconds=(
                    ordered_intervals[
                        interval_index
                    ][1]
                ),
                audio_duration_seconds=(
                    audio_duration_seconds
                ),
            )
            == region_index
        ]

        for interval_index in (
            region_interval_indexes
        ):
            if (
                remaining_region_budget
                < minimum_selected_segment_seconds
            ):
                break

            added_seconds = (
                select_from_interval(
                    interval_index=(
                        interval_index
                    ),
                    available_budget_seconds=(
                        remaining_region_budget
                    ),
                )
            )

            remaining_region_budget = max(
                0.0,
                (
                    remaining_region_budget
                    - added_seconds
                ),
            )

    # ---------------------------------------------------------
    # Second pass: redistribute unused regional budget.
    # ---------------------------------------------------------

    remaining_global_budget = max(
        0.0,
        (
            maximum_analyzed_speech_seconds
            - total_selected_seconds
        ),
    )

    if (
        remaining_global_budget
        >= minimum_selected_segment_seconds
    ):
        for interval_index in (
            eligible_interval_indexes
        ):
            if (
                remaining_global_budget
                < minimum_selected_segment_seconds
            ):
                break

            added_seconds = (
                select_from_interval(
                    interval_index=(
                        interval_index
                    ),
                    available_budget_seconds=(
                        remaining_global_budget
                    ),
                )
            )

            remaining_global_budget = max(
                0.0,
                (
                    remaining_global_budget
                    - added_seconds
                ),
            )

    # ---------------------------------------------------------
    # Record every unselected interval remainder.
    # ---------------------------------------------------------

    for interval_index in (
        eligible_interval_indexes
    ):
        (
            _,
            original_end_seconds,
        ) = ordered_intervals[
            interval_index
        ]

        remaining_start_seconds = (
            interval_cursors[
                interval_index
            ]
        )

        remaining_duration = (
            original_end_seconds
            - remaining_start_seconds
        )

        if remaining_duration <= 0.001:
            continue

        if (
            remaining_duration
            < minimum_selected_segment_seconds
        ):
            rejection_reason = (
                "The remaining speech interval portion "
                "is too short for acoustic analysis."
            )

        else:
            rejection_reason = (
                "The speech interval was not selected by "
                "the distributed temporal policy because "
                "the analyzed-speech budget was reached."
            )

        rejected_portions.append(
            (
                remaining_start_seconds,
                original_end_seconds,
                rejection_reason,
                interval_index,
            )
        )

    # ---------------------------------------------------------
    # Merge adjacent selected portions from the same interval.
    # ---------------------------------------------------------

    merged_selected_portions: list[
        tuple[
            float,
            float,
            int,
        ]
    ] = []

    for (
        start_seconds,
        end_seconds,
        interval_index,
    ) in sorted(
        selected_portions,
        key=lambda portion: (
            portion[2],
            portion[0],
            portion[1],
        ),
    ):
        if not merged_selected_portions:
            merged_selected_portions.append(
                (
                    start_seconds,
                    end_seconds,
                    interval_index,
                )
            )

            continue

        (
            previous_start_seconds,
            previous_end_seconds,
            previous_interval_index,
        ) = merged_selected_portions[-1]

        same_original_interval = (
            previous_interval_index
            == interval_index
        )

        portions_are_adjacent = (
            abs(
                start_seconds
                - previous_end_seconds
            )
            <= 0.001
        )

        if (
            same_original_interval
            and portions_are_adjacent
        ):
            merged_selected_portions[-1] = (
                previous_start_seconds,
                max(
                    previous_end_seconds,
                    end_seconds,
                ),
                previous_interval_index,
            )

        else:
            merged_selected_portions.append(
                (
                    start_seconds,
                    end_seconds,
                    interval_index,
                )
            )

    # ---------------------------------------------------------
    # Build selected and rejected candidates.
    # ---------------------------------------------------------

    segment_candidates: list[
        tuple[
            float,
            float,
            bool,
            list[str],
            int,
        ]
    ] = []

    for (
        start_seconds,
        end_seconds,
        interval_index,
    ) in merged_selected_portions:
        segment_candidates.append(
            (
                start_seconds,
                end_seconds,
                True,
                [],
                interval_index,
            )
        )

    for (
        start_seconds,
        end_seconds,
        rejection_reason,
        interval_index,
    ) in rejected_portions:
        segment_candidates.append(
            (
                start_seconds,
                end_seconds,
                False,
                [
                    rejection_reason,
                ],
                interval_index,
            )
        )

    segment_candidates.sort(
        key=lambda candidate: (
            candidate[0],
            candidate[1],
            not candidate[2],
            candidate[4],
        )
    )

    # ---------------------------------------------------------
    # Convert candidates to Pydantic segment records.
    # ---------------------------------------------------------

    segments: list[
        AcousticSpeechSegment
    ] = []

    for (
        start_seconds,
        end_seconds,
        selected,
        rejection_reasons,
        _,
    ) in segment_candidates:
        duration_seconds = (
            end_seconds
            - start_seconds
        )

        if duration_seconds <= 0.0:
            continue

        segment_number = (
            len(segments) + 1
        )

        segments.append(
            AcousticSpeechSegment(
                segment_id=(
                    "acoustic_segment_"
                    f"{segment_number}"
                ),
                start_seconds=round(
                    start_seconds,
                    6,
                ),
                end_seconds=round(
                    end_seconds,
                    6,
                ),
                duration_seconds=round(
                    duration_seconds,
                    6,
                ),
                speech_probability=None,
                selected=selected,
                rejection_reasons=(
                    []
                    if selected
                    else rejection_reasons
                ),
            )
        )

    return segments


def _calculate_selected_duration(
    segments: list[
        AcousticSpeechSegment
    ],
) -> float:
    """Calculate total selected speech duration."""

    return sum(
        segment.duration_seconds
        for segment in segments
        if segment.selected
    )


def _calculate_temporal_coverage(
    *,
    selected_segments: list[
        AcousticSpeechSegment
    ],
    audio_duration_seconds: float,
) -> tuple[int, list[str]]:
    """Calculate early, middle, and final coverage."""

    if (
        not selected_segments
        or audio_duration_seconds <= 0.0
    ):
        return (
            0,
            [],
        )

    represented_regions: set[int] = set()

    for segment in selected_segments:
        region_index = (
            _get_temporal_region_index(
                start_seconds=(
                    segment.start_seconds
                ),
                end_seconds=(
                    segment.end_seconds
                ),
                audio_duration_seconds=(
                    audio_duration_seconds
                ),
            )
        )

        represented_regions.add(
            region_index
        )

    represented_names = [
        TEMPORAL_REGION_NAMES[
            region_index
        ]
        for region_index in sorted(
            represented_regions
        )
    ]

    return (
        len(represented_regions),
        represented_names,
    )


def detect_speech_segments(
    request: VadRequest,
) -> VadResult:
    """
    Detect and select usable speech with Silero VAD.

    Speech selection is distributed across early, middle, and
    final thirds while respecting the global speech-duration
    budget.
    """

    logger.info(
        "Silero VAD Tool started"
    )

    settings = get_settings()

    model_name = (
        settings.acoustic_vad_model_name
    )

    try:
        validated_request = (
            VadRequest.model_validate(
                request
            )
        )

    except ValidationError as exc:
        return _build_failure_result(
            model_name=model_name,
            error_code=(
                AcousticAnalysisErrorCode
                .INVALID_REQUEST
            ),
            message=(
                "The VAD request failed Pydantic "
                f"validation: {exc}"
            ),
            user_message=(
                "The speech-detection request is invalid."
            ),
            retryable=False,
            details={
                "validation_error": str(exc),
            },
        )

    audio_path = (
        validated_request.audio_path
    )

    path_failure = _validate_audio_file(
        audio_path,
        model_name=model_name,
    )

    if path_failure is not None:
        return path_failure

    audio_result = _load_audio(
        audio_path,
        expected_sample_rate_hz=(
            validated_request.sample_rate_hz
        ),
        model_name=model_name,
    )

    if isinstance(
        audio_result,
        VadResult,
    ):
        return audio_result

    audio_data, sample_rate_hz = (
        audio_result
    )

    actual_duration_seconds = (
        len(audio_data)
        / float(sample_rate_hz)
    )

    duration_difference = abs(
        actual_duration_seconds
        - validated_request
        .audio_duration_seconds
    )

    warnings: list[str] = []

    if duration_difference > 0.10:
        warnings.append(
            "The supplied audio duration differed from "
            "the decoded duration; the decoded duration "
            "was used for speech-ratio calculations."
        )

    try:
        model = _load_vad_model()

    except RuntimeError as exc:
        normalized_message = (
            str(exc).lower()
        )

        error_code = (
            AcousticAnalysisErrorCode
            .SILERO_VAD_NOT_AVAILABLE
            if (
                "package is not available"
                in normalized_message
            )
            else (
                AcousticAnalysisErrorCode
                .VAD_MODEL_LOAD_FAILED
            )
        )

        return _build_failure_result(
            model_name=model_name,
            error_code=error_code,
            message=str(exc),
            user_message=(
                "The speech-detection model could not "
                "be loaded."
            ),
            retryable=False,
            details={
                "exception_type": (
                    type(exc).__name__
                ),
            },
        )

    try:
        audio_tensor = (
            torch.from_numpy(
                audio_data
            )
            .to(
                dtype=torch.float32
            )
            .contiguous()
        )

        raw_timestamps = (
            get_speech_timestamps(
                audio_tensor,
                model,
                sampling_rate=(
                    sample_rate_hz
                ),
                threshold=(
                    settings
                    .acoustic_vad_threshold
                ),
                min_speech_duration_ms=max(
                    1,
                    int(
                        validated_request
                        .minimum_raw_speech_seconds
                        * 1000
                    ),
                ),
                min_silence_duration_ms=(
                    settings
                    .acoustic_vad_minimum_silence_ms
                ),
                speech_pad_ms=(
                    settings
                    .acoustic_vad_speech_padding_ms
                ),
                return_seconds=True,
            )
        )

    except Exception as exc:
        logger.exception(
            "Silero VAD processing failed"
        )

        return _build_failure_result(
            model_name=model_name,
            error_code=(
                AcousticAnalysisErrorCode
                .VAD_PROCESSING_FAILED
            ),
            message=(
                "Silero VAD processing failed: "
                f"{exc}"
            ),
            user_message=(
                "Speech regions could not be detected."
            ),
            retryable=True,
            details={
                "exception_type": (
                    type(exc).__name__
                ),
                "audio_path": str(
                    audio_path
                ),
            },
        )

    if not raw_timestamps:
        return VadResult(
            status="insufficient_speech",
            model_name=model_name,
            segments=[],
            selected_segment_ids=[],
            usable_speech_seconds=0.0,
            speech_ratio=0.0,
            warnings=warnings,
            limitations=[
                (
                    "Silero VAD did not detect usable "
                    "speech in the normalized audio."
                )
            ],
            error=None,
        )

    normalized_intervals = (
        _normalize_raw_intervals(
            raw_timestamps,
            sample_rate_hz=(
                sample_rate_hz
            ),
            audio_duration_seconds=(
                actual_duration_seconds
            ),
        )
    )

    if not normalized_intervals:
        return _build_failure_result(
            model_name=model_name,
            error_code=(
                AcousticAnalysisErrorCode
                .INVALID_SPEECH_TIMESTAMPS
            ),
            message=(
                "Silero VAD returned timestamps, but no "
                "valid speech intervals remained after "
                "timestamp validation."
            ),
            user_message=(
                "The detected speech timestamps were "
                "invalid."
            ),
            retryable=False,
            details={
                "raw_timestamp_count": len(
                    raw_timestamps
                ),
            },
        )

    merged_intervals = (
        _merge_close_intervals(
            normalized_intervals,
            merge_gap_seconds=(
                validated_request
                .merge_gap_seconds
            ),
        )
    )

    split_intervals = (
        _split_long_intervals(
            merged_intervals,
            maximum_segment_seconds=(
                validated_request
                .maximum_selected_segment_seconds
            ),
        )
    )

    segments = _build_segments(
        split_intervals,
        audio_duration_seconds=(
            actual_duration_seconds
        ),
        minimum_raw_speech_seconds=(
            validated_request
            .minimum_raw_speech_seconds
        ),
        minimum_selected_segment_seconds=(
            validated_request
            .minimum_selected_segment_seconds
        ),
        maximum_analyzed_speech_seconds=(
            validated_request
            .maximum_analyzed_speech_seconds
        ),
    )

    selected_segments = [
        segment
        for segment in segments
        if segment.selected
    ]

    selected_segment_ids = [
        segment.segment_id
        for segment in selected_segments
    ]

    usable_speech_seconds = (
        _calculate_selected_duration(
            segments
        )
    )

    speech_ratio = (
        usable_speech_seconds
        / actual_duration_seconds
        if actual_duration_seconds > 0.0
        else 0.0
    )

    speech_ratio = max(
        0.0,
        min(
            1.0,
            speech_ratio,
        ),
    )

    (
        covered_region_count,
        covered_region_names,
    ) = _calculate_temporal_coverage(
        selected_segments=selected_segments,
        audio_duration_seconds=(
            actual_duration_seconds
        ),
    )

    limitations: list[str] = []

    rejected_segment_count = sum(
        1
        for segment in segments
        if not segment.selected
    )

    if rejected_segment_count > 0:
        warnings.append(
            f"{rejected_segment_count} speech interval(s) "
            "were excluded after distributed temporal "
            "selection applied the configured "
            f"{validated_request.maximum_analyzed_speech_seconds:.1f}"
            "-second budget."
        )

    if (
        selected_segments
        and covered_region_count
        < TEMPORAL_REGION_COUNT
    ):
        missing_region_names = [
            region_name
            for region_name
            in TEMPORAL_REGION_NAMES
            if region_name
            not in covered_region_names
        ]

        warnings.append(
            "Selected speech could not cover every "
            "temporal region. Missing region(s): "
            f"{', '.join(missing_region_names)}."
        )

    if not selected_segments:
        status = "insufficient_speech"

        limitations.append(
            "Speech was detected, but no segment was "
            "long enough for acoustic analysis."
        )

    elif (
        usable_speech_seconds
        < validated_request
        .minimum_usable_speech_seconds
    ):
        status = "insufficient_speech"

        limitations.append(
            "The selected speech duration is below the "
            "minimum required for acoustic analysis."
        )

    elif (
        usable_speech_seconds
        < validated_request
        .target_usable_speech_seconds
    ):
        status = "limited"

        limitations.append(
            "The selected speech duration meets the "
            "minimum requirement but is below the "
            "preferred target."
        )

    else:
        status = "success"

    if (
        usable_speech_seconds
        >= (
            validated_request
            .maximum_analyzed_speech_seconds
            - 0.10
        )
    ):
        warnings.append(
            "The selected speech reached the configured "
            "maximum analyzed-speech duration."
        )

    warnings = list(
        dict.fromkeys(
            warning.strip()
            for warning in warnings
            if warning.strip()
        )
    )

    limitations = list(
        dict.fromkeys(
            limitation.strip()
            for limitation in limitations
            if limitation.strip()
        )
    )

    result = VadResult(
        status=status,
        model_name=model_name,
        segments=segments,
        selected_segment_ids=(
            selected_segment_ids
        ),
        usable_speech_seconds=round(
            usable_speech_seconds,
            6,
        ),
        speech_ratio=round(
            speech_ratio,
            6,
        ),
        warnings=warnings,
        limitations=limitations,
        error=None,
    )

    logger.info(
        "Silero VAD Tool completed: "
        "status=%s, detected=%s, selected=%s, "
        "usable_speech_seconds=%.3f, "
        "speech_ratio=%.4f, regions=%s",
        result.status,
        len(result.segments),
        len(result.selected_segment_ids),
        result.usable_speech_seconds,
        result.speech_ratio,
        covered_region_names,
    )

    return result