import logging
import re
from collections import Counter
from typing import Iterable

from pydantic import ValidationError

from models.transcription_models import (
    RawTranscriptSegment,
    TranscriptQualityRequest,
    TranscriptQualityResult,
)


logger = logging.getLogger(__name__)


COMPONENT_NAME = "transcript_quality_tool"

MINIMUM_MEANINGFUL_CHARACTERS = 2
TIMESTAMP_TOLERANCE_SECONDS = 0.05


def _normalize_text(
    text: str,
) -> str:
    """Normalize transcript text for comparison."""

    normalized_text = text.strip().lower()

    normalized_text = re.sub(
        r"\s+",
        " ",
        normalized_text,
    )

    normalized_text = re.sub(
        r"[^\w\s']",
        "",
        normalized_text,
    )

    return normalized_text.strip()


def _contains_meaningful_text(
    text: str,
) -> bool:
    """Return whether text contains meaningful characters."""

    normalized_text = _normalize_text(text)

    alphanumeric_characters = [
        character
        for character in normalized_text
        if character.isalnum()
    ]

    return (
        len(alphanumeric_characters)
        >= MINIMUM_MEANINGFUL_CHARACTERS
    )


def _segment_duration(
    segment: RawTranscriptSegment,
) -> float:
    """Return the duration of one transcript segment."""

    return max(
        0.0,
        segment.end_seconds
        - segment.start_seconds,
    )


def _calculate_union_duration(
    intervals: Iterable[
        tuple[float, float]
    ],
) -> float:
    """
    Calculate total duration without double-counting overlaps.

    Even though overlapping transcript segments are invalid,
    this method prevents inflated duration calculations.
    """

    normalized_intervals = sorted(
        (
            start,
            end,
        )
        for start, end in intervals
        if end > start
    )

    if not normalized_intervals:
        return 0.0

    merged_intervals: list[
        tuple[float, float]
    ] = []

    current_start, current_end = (
        normalized_intervals[0]
    )

    for start, end in normalized_intervals[1:]:
        if start <= current_end:
            current_end = max(
                current_end,
                end,
            )
            continue

        merged_intervals.append(
            (
                current_start,
                current_end,
            )
        )

        current_start = start
        current_end = end

    merged_intervals.append(
        (
            current_start,
            current_end,
        )
    )

    return sum(
        end - start
        for start, end in merged_intervals
    )


def _effective_language_code(
    *,
    segment: RawTranscriptSegment,
    primary_language: str | None,
) -> str | None:
    """
    Resolve the language used for segment classification.

    Gemini may omit a segment language when the complete
    recording uses only one detected language. In that case,
    the primary language is used as a fallback.
    """

    if segment.language_code:
        return segment.language_code.lower()

    if primary_language:
        return primary_language.lower()

    return None


def _find_timestamp_errors(
    *,
    segments: list[RawTranscriptSegment],
    audio_duration_seconds: float,
) -> list[str]:
    """Find cross-segment and audio-boundary errors."""

    errors: list[str] = []
    previous_segment_end = 0.0

    seen_segment_ids: set[str] = set()

    for index, segment in enumerate(
        segments,
        start=1,
    ):
        if segment.segment_id in seen_segment_ids:
            errors.append(
                "Duplicate segment ID detected: "
                f"'{segment.segment_id}'."
            )

        seen_segment_ids.add(
            segment.segment_id
        )

        if segment.start_seconds < 0:
            errors.append(
                f"Segment '{segment.segment_id}' starts "
                "before zero."
            )

        if (
            segment.end_seconds
            <= segment.start_seconds
        ):
            errors.append(
                f"Segment '{segment.segment_id}' has an "
                "invalid timestamp interval."
            )

        if (
            segment.end_seconds
            > audio_duration_seconds
            + TIMESTAMP_TOLERANCE_SECONDS
        ):
            errors.append(
                f"Segment '{segment.segment_id}' ends "
                "after the audio duration."
            )

        if (
            index > 1
            and segment.start_seconds
            < previous_segment_end
            - TIMESTAMP_TOLERANCE_SECONDS
        ):
            errors.append(
                f"Segment '{segment.segment_id}' overlaps "
                "the previous segment or is out of order."
            )

        previous_segment_end = max(
            previous_segment_end,
            segment.end_seconds,
        )

        previous_word_end = (
            segment.start_seconds
        )

        seen_word_ids: set[str] = set()

        for word in segment.words:
            if word.word_id in seen_word_ids:
                errors.append(
                    "Duplicate word ID detected in segment "
                    f"'{segment.segment_id}': "
                    f"'{word.word_id}'."
                )

            seen_word_ids.add(
                word.word_id
            )

            if (
                word.start_seconds
                < segment.start_seconds
                - TIMESTAMP_TOLERANCE_SECONDS
            ):
                errors.append(
                    f"Word '{word.word_id}' starts before "
                    f"segment '{segment.segment_id}'."
                )

            if (
                word.end_seconds
                > segment.end_seconds
                + TIMESTAMP_TOLERANCE_SECONDS
            ):
                errors.append(
                    f"Word '{word.word_id}' ends after "
                    f"segment '{segment.segment_id}'."
                )

            if (
                word.start_seconds
                < previous_word_end
                - TIMESTAMP_TOLERANCE_SECONDS
            ):
                errors.append(
                    f"Word '{word.word_id}' overlaps or "
                    "is out of order."
                )

            previous_word_end = max(
                previous_word_end,
                word.end_seconds,
            )

    return errors


def _calculate_repeated_segment_ratio(
    segments: list[RawTranscriptSegment],
) -> float:
    """
    Calculate the proportion of duplicate segment text.

    The first occurrence is not counted as repetition.
    """

    normalized_texts = [
        normalized_text
        for segment in segments
        if (
            normalized_text := _normalize_text(
                segment.text
            )
        )
    ]

    if not normalized_texts:
        return 0.0

    text_counts = Counter(
        normalized_texts
    )

    repeated_count = sum(
        count - 1
        for count in text_counts.values()
        if count > 1
    )

    return min(
        1.0,
        repeated_count
        / len(normalized_texts),
    )


def _calculate_quality_score(
    *,
    usable_speech_seconds: float,
    minimum_usable_speech_seconds: float,
    english_speech_ratio: float | None,
    repeated_segment_ratio: float,
    maximum_repeated_segment_ratio: float,
    timestamp_error_count: int,
    empty_segment_count: int,
    total_segment_count: int,
    unknown_language_count: int,
) -> float:
    """Calculate a reproducible transcript-quality score."""

    if total_segment_count == 0:
        return 0.0

    duration_score = min(
        1.0,
        usable_speech_seconds
        / minimum_usable_speech_seconds,
    )

    language_score = (
        english_speech_ratio
        if english_speech_ratio is not None
        else 0.50
    )

    if maximum_repeated_segment_ratio > 0:
        repetition_score = max(
            0.0,
            1.0
            - (
                repeated_segment_ratio
                / maximum_repeated_segment_ratio
            ),
        )
    else:
        repetition_score = (
            1.0
            if repeated_segment_ratio == 0
            else 0.0
        )

    meaningful_segment_ratio = max(
        0.0,
        1.0
        - (
            empty_segment_count
            / total_segment_count
        ),
    )

    language_coverage_score = max(
        0.0,
        1.0
        - (
            unknown_language_count
            / total_segment_count
        ),
    )

    timestamp_score = (
        1.0
        if timestamp_error_count == 0
        else 0.0
    )

    quality_score = (
        duration_score * 0.25
        + language_score * 0.25
        + repetition_score * 0.20
        + meaningful_segment_ratio * 0.15
        + language_coverage_score * 0.10
        + timestamp_score * 0.05
    )

    return round(
        max(
            0.0,
            min(
                1.0,
                quality_score,
            ),
        ),
        4,
    )


def _invalid_request_result(
    message: str,
) -> TranscriptQualityResult:
    """Return a controlled invalid-quality result."""

    return TranscriptQualityResult(
        status="invalid",
        quality_score=0.0,
        usable_speech_seconds=0.0,
        english_speech_seconds=None,
        english_speech_ratio=None,
        total_segment_count=0,
        english_segment_count=0,
        non_english_segment_count=0,
        empty_segment_count=0,
        repeated_segment_ratio=0.0,
        timestamp_errors=[
            message,
        ],
        english_segment_ids=[],
        excluded_segment_ids=[],
        code_switching_detected=False,
        warnings=[],
        limitations=[
            "The transcript-quality request was invalid.",
        ],
    )


def validate_transcript_quality(
    request: TranscriptQualityRequest,
) -> TranscriptQualityResult:
    """
    Validate transcript quality using deterministic rules.

    This tool:
    - validates transcript and timestamp structure,
    - calculates usable speech duration,
    - selects English segments,
    - detects possible code-switching,
    - calculates repetition and quality scores,
    - decides whether the transcript is valid, limited,
      unusable, or invalid.
    """

    logger.info(
        "Transcript Quality Validation Tool started"
    )

    try:
        validated_request = (
            TranscriptQualityRequest
            .model_validate(request)
        )

    except ValidationError as exc:
        logger.error(
            "Transcript-quality request validation failed: %s",
            exc,
        )

        return _invalid_request_result(
            "Transcript-quality request validation failed: "
            f"{exc}"
        )

    transcript = (
        validated_request.transcript.strip()
    )

    segments = validated_request.segments
    total_segment_count = len(segments)

    warnings: list[str] = []
    limitations: list[str] = []

    if not transcript or not segments:
        return TranscriptQualityResult(
            status="unusable",
            quality_score=0.0,
            usable_speech_seconds=0.0,
            english_speech_seconds=0.0,
            english_speech_ratio=None,
            total_segment_count=(
                total_segment_count
            ),
            english_segment_count=0,
            non_english_segment_count=0,
            empty_segment_count=(
                total_segment_count
            ),
            repeated_segment_ratio=0.0,
            timestamp_errors=[],
            english_segment_ids=[],
            excluded_segment_ids=[
                segment.segment_id
                for segment in segments
            ],
            code_switching_detected=False,
            warnings=[
                "No usable transcript text was produced.",
            ],
            limitations=[
                "The transcript is empty or contains no "
                "timestamped segments.",
            ],
        )

    timestamp_errors = _find_timestamp_errors(
        segments=segments,
        audio_duration_seconds=(
            validated_request
            .audio_duration_seconds
        ),
    )

    empty_segment_ids = [
        segment.segment_id
        for segment in segments
        if not _contains_meaningful_text(
            segment.text
        )
    ]

    empty_segment_count = len(
        empty_segment_ids
    )

    english_segments: list[
        RawTranscriptSegment
    ] = []

    non_english_segments: list[
        RawTranscriptSegment
    ] = []

    unknown_language_segments: list[
        RawTranscriptSegment
    ] = []

    expected_language = (
        validated_request.expected_language
        .lower()
    )

    for segment in segments:
        if segment.segment_id in empty_segment_ids:
            continue

        language_code = (
            _effective_language_code(
                segment=segment,
                primary_language=(
                    validated_request
                    .primary_language
                ),
            )
        )

        if language_code == expected_language:
            english_segments.append(segment)
        elif language_code is None:
            unknown_language_segments.append(
                segment
            )
        else:
            non_english_segments.append(segment)

    meaningful_segments = [
        segment
        for segment in segments
        if (
            segment.segment_id
            not in empty_segment_ids
        )
    ]

    usable_speech_seconds = (
        _calculate_union_duration(
            (
                (
                    segment.start_seconds,
                    segment.end_seconds,
                )
                for segment in meaningful_segments
            )
        )
    )

    english_speech_seconds = (
        _calculate_union_duration(
            (
                (
                    segment.start_seconds,
                    segment.end_seconds,
                )
                for segment in english_segments
            )
        )
    )

    english_speech_ratio = (
        english_speech_seconds
        / usable_speech_seconds
        if usable_speech_seconds > 0
        else None
    )

    if english_speech_ratio is not None:
        english_speech_ratio = round(
            min(
                1.0,
                max(
                    0.0,
                    english_speech_ratio,
                ),
            ),
            4,
        )

    repeated_segment_ratio = (
        _calculate_repeated_segment_ratio(
            meaningful_segments
        )
    )

    repeated_segment_ratio = round(
        repeated_segment_ratio,
        4,
    )

    detected_language_codes = {
        language_code
        for segment in meaningful_segments
        if (
            language_code := (
                _effective_language_code(
                    segment=segment,
                    primary_language=(
                        validated_request
                        .primary_language
                    ),
                )
            )
        )
    }

    code_switching_detected = bool(
        validated_request
        .provider_code_switching_detected
        or len(detected_language_codes) > 1
        or (
            english_segments
            and non_english_segments
        )
    )

    english_segment_ids = [
        segment.segment_id
        for segment in english_segments
    ]

    excluded_segment_ids = list(
        dict.fromkeys(
            [
                segment.segment_id
                for segment in (
                    non_english_segments
                    + unknown_language_segments
                )
            ]
            + empty_segment_ids
        )
    )

    if unknown_language_segments:
        warnings.append(
            "Some transcript segments do not contain a "
            "reliable language label."
        )

        limitations.append(
            "Unlabelled-language segments were excluded "
            "from English linguistic analysis."
        )

    if non_english_segments:
        warnings.append(
            "Non-English transcript segments were detected."
        )

    if code_switching_detected:
        limitations.append(
            "Code-switching was detected. Agent 3 should "
            "analyze only the selected English segments."
        )

    if empty_segment_count > 0:
        warnings.append(
            f"{empty_segment_count} transcript segment(s) "
            "contained no meaningful text."
        )

    if (
        repeated_segment_ratio
        > validated_request
        .maximum_repeated_segment_ratio
    ):
        warnings.append(
            "The transcript contains excessive repeated "
            "segment text."
        )

        limitations.append(
            "Repeated transcript content may indicate a "
            "speech-recognition error."
        )

    if (
        usable_speech_seconds
        < validated_request
        .minimum_usable_speech_seconds
    ):
        warnings.append(
            "The transcript contains insufficient usable "
            "speech."
        )

        limitations.append(
            "Usable speech is below the configured "
            f"{validated_request.minimum_usable_speech_seconds:.1f}"
            "-second minimum."
        )

    if timestamp_errors:
        limitations.append(
            "The transcript contains invalid or overlapping "
            "timestamps."
        )

    quality_score = _calculate_quality_score(
        usable_speech_seconds=(
            usable_speech_seconds
        ),
        minimum_usable_speech_seconds=(
            validated_request
            .minimum_usable_speech_seconds
        ),
        english_speech_ratio=(
            english_speech_ratio
        ),
        repeated_segment_ratio=(
            repeated_segment_ratio
        ),
        maximum_repeated_segment_ratio=(
            validated_request
            .maximum_repeated_segment_ratio
        ),
        timestamp_error_count=len(
            timestamp_errors
        ),
        empty_segment_count=(
            empty_segment_count
        ),
        total_segment_count=(
            total_segment_count
        ),
        unknown_language_count=len(
            unknown_language_segments
        ),
    )

    if timestamp_errors:
        quality_status = "invalid"

    elif (
        usable_speech_seconds
        < validated_request
        .minimum_usable_speech_seconds
    ):
        quality_status = "unusable"

    elif not english_segment_ids:
        quality_status = "unusable"

        limitations.append(
            "No English transcript segments were available."
        )

    elif (
        english_speech_ratio is not None
        and english_speech_ratio
        < validated_request
        .minimum_english_ratio_threshold
    ):
        quality_status = "unusable"

        limitations.append(
            "English speech is below the minimum required "
            "ratio."
        )

    elif (
        repeated_segment_ratio
        > validated_request
        .maximum_repeated_segment_ratio
    ):
        quality_status = "unusable"

    elif (
        english_speech_ratio is None
        or english_speech_ratio
        < validated_request
        .normal_english_ratio_threshold
        or code_switching_detected
        or unknown_language_segments
        or empty_segment_count > 0
    ):
        quality_status = "limited"

    else:
        quality_status = "valid"

    result = TranscriptQualityResult(
        status=quality_status,
        quality_score=quality_score,
        usable_speech_seconds=round(
            usable_speech_seconds,
            3,
        ),
        english_speech_seconds=round(
            english_speech_seconds,
            3,
        ),
        english_speech_ratio=(
            english_speech_ratio
        ),
        total_segment_count=(
            total_segment_count
        ),
        english_segment_count=len(
            english_segments
        ),
        non_english_segment_count=len(
            non_english_segments
        ),
        empty_segment_count=(
            empty_segment_count
        ),
        repeated_segment_ratio=(
            repeated_segment_ratio
        ),
        timestamp_errors=timestamp_errors,
        english_segment_ids=(
            english_segment_ids
        ),
        excluded_segment_ids=(
            excluded_segment_ids
        ),
        code_switching_detected=(
            code_switching_detected
        ),
        warnings=list(
            dict.fromkeys(warnings)
        ),
        limitations=list(
            dict.fromkeys(limitations)
        ),
    )

    logger.info(
        "Transcript Quality Validation Tool completed "
        "with status=%s, quality_score=%.4f",
        result.status,
        result.quality_score,
    )

    return result