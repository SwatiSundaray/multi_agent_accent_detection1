from models.transcription_models import (
    RawTranscriptSegment,
    TranscriptQualityRequest,
    TranscriptWord,
)
from tools.transcription.transcript_quality_tool import (
    validate_transcript_quality,
)


def _create_segment(
    *,
    segment_id: str,
    start_seconds: float,
    end_seconds: float,
    text: str,
    language_code: str | None = "en",
) -> RawTranscriptSegment:
    """Create one transcript segment for testing."""

    return RawTranscriptSegment(
        segment_id=segment_id,
        start_seconds=start_seconds,
        end_seconds=end_seconds,
        text=text,
        language_code=language_code,
        speaker_label=None,
        confidence=None,
        words=[],
    )


def _create_request(
    *,
    transcript: str,
    segments: list[RawTranscriptSegment],
    primary_language: str | None = "en",
    audio_duration_seconds: float = 30.0,
    provider_code_switching_detected: bool = False,
) -> TranscriptQualityRequest:
    """Create a transcript-quality request."""

    return TranscriptQualityRequest(
        audio_duration_seconds=audio_duration_seconds,
        expected_language="en",
        primary_language=primary_language,
        transcript=transcript,
        segments=segments,
        provider_code_switching_detected=(
            provider_code_switching_detected
        ),
        minimum_usable_speech_seconds=10.0,
        normal_english_ratio_threshold=0.80,
        minimum_english_ratio_threshold=0.60,
        maximum_repeated_segment_ratio=0.30,
    )


def test_valid_english_transcript_succeeds() -> None:
    """A valid English transcript should be accepted."""

    segments = [
        _create_segment(
            segment_id="segment_1",
            start_seconds=0.0,
            end_seconds=6.0,
            text="Hello and welcome to this presentation.",
        ),
        _create_segment(
            segment_id="segment_2",
            start_seconds=6.5,
            end_seconds=13.0,
            text="Today I will explain the complete workflow.",
        ),
    ]

    result = validate_transcript_quality(
        _create_request(
            transcript=(
                "Hello and welcome to this presentation. "
                "Today I will explain the complete workflow."
            ),
            segments=segments,
        )
    )

    assert result.status == "valid"
    assert result.usable_speech_seconds == 12.5
    assert result.english_speech_seconds == 12.5
    assert result.english_speech_ratio == 1.0

    assert result.total_segment_count == 2
    assert result.english_segment_count == 2
    assert result.non_english_segment_count == 0
    assert result.empty_segment_count == 0

    assert result.english_segment_ids == [
        "segment_1",
        "segment_2",
    ]
    assert result.excluded_segment_ids == []
    assert result.code_switching_detected is False
    assert result.timestamp_errors == []
    assert result.quality_score > 0.8


def test_empty_transcript_is_unusable() -> None:
    """An empty transcript should be unusable."""

    result = validate_transcript_quality(
        _create_request(
            transcript="",
            segments=[],
        )
    )

    assert result.status == "unusable"
    assert result.quality_score == 0.0
    assert result.usable_speech_seconds == 0.0
    assert result.english_segment_ids == []
    assert result.warnings
    assert result.limitations


def test_missing_segments_is_unusable() -> None:
    """Transcript text without segments should be unusable."""

    result = validate_transcript_quality(
        _create_request(
            transcript="This transcript has no segments.",
            segments=[],
        )
    )

    assert result.status == "unusable"
    assert result.total_segment_count == 0
    assert result.english_segment_ids == []


def test_insufficient_speech_is_unusable() -> None:
    """Less than ten seconds of usable speech should fail."""

    segments = [
        _create_segment(
            segment_id="segment_1",
            start_seconds=0.0,
            end_seconds=4.0,
            text="This sample is too short.",
        ),
    ]

    result = validate_transcript_quality(
        _create_request(
            transcript="This sample is too short.",
            segments=segments,
        )
    )

    assert result.status == "unusable"
    assert result.usable_speech_seconds == 4.0
    assert result.english_segment_ids == [
        "segment_1",
    ]
    assert any(
        "insufficient usable speech"
        in warning.lower()
        for warning in result.warnings
    )


def test_non_english_transcript_is_unusable() -> None:
    """A fully non-English transcript should be unusable."""

    segments = [
        _create_segment(
            segment_id="segment_1",
            start_seconds=0.0,
            end_seconds=7.0,
            text="नमस्ते, आप कैसे हैं?",
            language_code="hi",
        ),
        _create_segment(
            segment_id="segment_2",
            start_seconds=7.5,
            end_seconds=15.0,
            text="आज हम इस विषय पर चर्चा करेंगे।",
            language_code="hi",
        ),
    ]

    result = validate_transcript_quality(
        _create_request(
            transcript=(
                "नमस्ते, आप कैसे हैं? "
                "आज हम इस विषय पर चर्चा करेंगे।"
            ),
            segments=segments,
            primary_language="hi",
        )
    )

    assert result.status == "unusable"
    assert result.english_speech_seconds == 0.0
    assert result.english_speech_ratio == 0.0
    assert result.english_segment_ids == []
    assert result.excluded_segment_ids == [
        "segment_1",
        "segment_2",
    ]
    assert result.non_english_segment_count == 2


def test_code_switched_transcript_is_limited() -> None:
    """Code-switched speech with enough English should be limited."""

    segments = [
        _create_segment(
            segment_id="segment_1",
            start_seconds=0.0,
            end_seconds=9.0,
            text="Welcome to today's project demonstration.",
            language_code="en",
        ),
        _create_segment(
            segment_id="segment_2",
            start_seconds=9.5,
            end_seconds=12.0,
            text="अब हम अगला भाग देखेंगे।",
            language_code="hi",
        ),
        _create_segment(
            segment_id="segment_3",
            start_seconds=12.5,
            end_seconds=19.0,
            text="This section explains the final workflow.",
            language_code="en",
        ),
    ]

    result = validate_transcript_quality(
        _create_request(
            transcript=(
                "Welcome to today's project demonstration. "
                "अब हम अगला भाग देखेंगे। "
                "This section explains the final workflow."
            ),
            segments=segments,
            provider_code_switching_detected=True,
        )
    )

    assert result.status == "limited"
    assert result.code_switching_detected is True

    assert result.english_segment_ids == [
        "segment_1",
        "segment_3",
    ]
    assert result.excluded_segment_ids == [
        "segment_2",
    ]

    assert result.english_segment_count == 2
    assert result.non_english_segment_count == 1
    assert result.english_speech_ratio is not None
    assert result.english_speech_ratio >= 0.80


def test_english_ratio_below_minimum_is_unusable() -> None:
    """English below 60 percent should be unusable."""

    segments = [
        _create_segment(
            segment_id="segment_1",
            start_seconds=0.0,
            end_seconds=5.0,
            text="This is the English section.",
            language_code="en",
        ),
        _create_segment(
            segment_id="segment_2",
            start_seconds=5.0,
            end_seconds=15.0,
            text="यह मुख्य हिंदी अनुभाग है।",
            language_code="hi",
        ),
    ]

    result = validate_transcript_quality(
        _create_request(
            transcript=(
                "This is the English section. "
                "यह मुख्य हिंदी अनुभाग है।"
            ),
            segments=segments,
        )
    )

    assert result.status == "unusable"
    assert result.english_speech_ratio == 0.3333
    assert result.english_segment_ids == [
        "segment_1",
    ]
    assert result.excluded_segment_ids == [
        "segment_2",
    ]


def test_english_ratio_between_thresholds_is_limited() -> None:
    """English between 60 and 80 percent should be limited."""

    segments = [
        _create_segment(
            segment_id="segment_1",
            start_seconds=0.0,
            end_seconds=10.0,
            text="This is the main English explanation.",
            language_code="en",
        ),
        _create_segment(
            segment_id="segment_2",
            start_seconds=10.0,
            end_seconds=15.0,
            text="यह हिंदी भाग है।",
            language_code="hi",
        ),
    ]

    result = validate_transcript_quality(
        _create_request(
            transcript=(
                "This is the main English explanation. "
                "यह हिंदी भाग है।"
            ),
            segments=segments,
        )
    )

    assert result.status == "limited"
    assert result.english_speech_ratio == 0.6667
    assert result.code_switching_detected is True


def test_missing_segment_language_uses_primary_language() -> None:
    """Missing segment language should use primary language."""

    segments = [
        _create_segment(
            segment_id="segment_1",
            start_seconds=0.0,
            end_seconds=12.0,
            text="This segment has no explicit language.",
            language_code=None,
        ),
    ]

    result = validate_transcript_quality(
        _create_request(
            transcript=(
                "This segment has no explicit language."
            ),
            segments=segments,
            primary_language="en",
        )
    )

    assert result.status == "valid"
    assert result.english_segment_ids == [
        "segment_1",
    ]
    assert result.excluded_segment_ids == []


def test_unknown_language_is_excluded() -> None:
    """Unlabelled speech without primary language is excluded."""

    segments = [
        _create_segment(
            segment_id="segment_1",
            start_seconds=0.0,
            end_seconds=12.0,
            text="Speech with an unknown language.",
            language_code=None,
        ),
    ]

    result = validate_transcript_quality(
        _create_request(
            transcript="Speech with an unknown language.",
            segments=segments,
            primary_language=None,
        )
    )

    assert result.status == "unusable"
    assert result.english_segment_ids == []
    assert result.excluded_segment_ids == [
        "segment_1",
    ]
    assert result.warnings
    assert result.limitations


def test_repeated_segments_above_limit_are_unusable() -> None:
    """Excessively repeated segment text should fail."""

    segments = [
        _create_segment(
            segment_id="segment_1",
            start_seconds=0.0,
            end_seconds=4.0,
            text="Thank you for watching.",
        ),
        _create_segment(
            segment_id="segment_2",
            start_seconds=4.0,
            end_seconds=8.0,
            text="Thank you for watching.",
        ),
        _create_segment(
            segment_id="segment_3",
            start_seconds=8.0,
            end_seconds=12.0,
            text="Thank you for watching.",
        ),
    ]

    result = validate_transcript_quality(
        _create_request(
            transcript=(
                "Thank you for watching. "
                "Thank you for watching. "
                "Thank you for watching."
            ),
            segments=segments,
        )
    )

    assert result.status == "unusable"
    assert result.repeated_segment_ratio == 0.6667
    assert any(
        "repeated"
        in warning.lower()
        for warning in result.warnings
    )


def test_single_duplicate_below_limit_is_valid() -> None:
    """A small repeated ratio below the limit should pass."""

    segments = [
        _create_segment(
            segment_id="segment_1",
            start_seconds=0.0,
            end_seconds=3.0,
            text="Welcome everyone.",
        ),
        _create_segment(
            segment_id="segment_2",
            start_seconds=3.0,
            end_seconds=6.0,
            text="This is the first section.",
        ),
        _create_segment(
            segment_id="segment_3",
            start_seconds=6.0,
            end_seconds=9.0,
            text="This is the second section.",
        ),
        _create_segment(
            segment_id="segment_4",
            start_seconds=9.0,
            end_seconds=12.0,
            text="Welcome everyone.",
        ),
    ]

    result = validate_transcript_quality(
        _create_request(
            transcript=(
                "Welcome everyone. "
                "This is the first section. "
                "This is the second section. "
                "Welcome everyone."
            ),
            segments=segments,
        )
    )

    assert result.status == "valid"
    assert result.repeated_segment_ratio == 0.25


def test_overlapping_segments_are_invalid() -> None:
    """
    Cross-segment overlap should produce invalid status.

    model_construct bypasses Pydantic assignment validation
    so the quality tool can be tested against malformed
    provider output.
    """

    first_segment = _create_segment(
        segment_id="segment_1",
        start_seconds=0.0,
        end_seconds=7.0,
        text="This is the first segment.",
    )

    overlapping_segment = (
        RawTranscriptSegment.model_construct(
            segment_id="segment_2",
            start_seconds=6.0,
            end_seconds=13.0,
            text="This segment overlaps the first.",
            language_code="en",
            speaker_label=None,
            confidence=None,
            words=[],
        )
    )

    result = validate_transcript_quality(
        _create_request(
            transcript=(
                "This is the first segment. "
                "This segment overlaps the first."
            ),
            segments=[
                first_segment,
                overlapping_segment,
            ],
        )
    )

    assert result.status == "invalid"
    assert result.timestamp_errors
    assert any(
        "overlaps"
        in error.lower()
        for error in result.timestamp_errors
    )


def test_segment_after_audio_duration_is_invalid() -> None:
    """A segment ending after the audio should be invalid."""

    segment = RawTranscriptSegment.model_construct(
        segment_id="segment_1",
        start_seconds=0.0,
        end_seconds=31.0,
        text="This segment exceeds the audio duration.",
        language_code="en",
        speaker_label=None,
        confidence=None,
        words=[],
    )

    result = validate_transcript_quality(
        _create_request(
            transcript=(
                "This segment exceeds the audio duration."
            ),
            segments=[segment],
            audio_duration_seconds=30.0,
        )
    )

    assert result.status == "invalid"
    assert any(
        "after the audio duration"
        in error.lower()
        for error in result.timestamp_errors
    )


def test_duplicate_segment_ids_are_invalid() -> None:
    """Duplicate segment identifiers should be rejected."""

    segments = [
        _create_segment(
            segment_id="segment_1",
            start_seconds=0.0,
            end_seconds=6.0,
            text="This is the first segment.",
        ),
        _create_segment(
            segment_id="segment_1",
            start_seconds=6.0,
            end_seconds=12.0,
            text="This is another segment.",
        ),
    ]

    result = validate_transcript_quality(
        _create_request(
            transcript=(
                "This is the first segment. "
                "This is another segment."
            ),
            segments=segments,
        )
    )

    assert result.status == "invalid"
    assert any(
        "duplicate segment id"
        in error.lower()
        for error in result.timestamp_errors
    )


def test_word_timestamps_inside_segment_are_valid() -> None:
    """Ordered word timestamps inside a segment should pass."""

    segment = RawTranscriptSegment(
        segment_id="segment_1",
        start_seconds=0.0,
        end_seconds=12.0,
        text="Hello everyone",
        language_code="en",
        speaker_label=None,
        confidence=None,
        words=[
            TranscriptWord(
                word_id="word_1",
                text="Hello",
                start_seconds=0.0,
                end_seconds=0.5,
                language_code="en",
            ),
            TranscriptWord(
                word_id="word_2",
                text="everyone",
                start_seconds=0.6,
                end_seconds=1.2,
                language_code="en",
            ),
        ],
    )

    result = validate_transcript_quality(
        _create_request(
            transcript="Hello everyone",
            segments=[segment],
        )
    )

    assert result.status == "valid"
    assert result.timestamp_errors == []


def test_word_outside_segment_is_invalid() -> None:
    """A word ending outside its segment should be invalid."""

    invalid_word = TranscriptWord.model_construct(
        word_id="word_1",
        text="Hello",
        start_seconds=1.0,
        end_seconds=8.0,
        language_code="en",
        speaker_label=None,
        confidence=None,
    )

    invalid_segment = RawTranscriptSegment.model_construct(
        segment_id="segment_1",
        start_seconds=0.0,
        end_seconds=6.0,
        text="Hello",
        language_code="en",
        speaker_label=None,
        confidence=None,
        words=[invalid_word],
    )

    request = TranscriptQualityRequest.model_construct(
        audio_duration_seconds=30.0,
        expected_language="en",
        primary_language="en",
        transcript="Hello",
        segments=[invalid_segment],
        provider_code_switching_detected=False,
        minimum_usable_speech_seconds=10.0,
        normal_english_ratio_threshold=0.80,
        minimum_english_ratio_threshold=0.60,
        maximum_repeated_segment_ratio=0.30,
    )

    result = validate_transcript_quality(request)

    assert result.status == "invalid"
    assert result.timestamp_errors
    assert any(
        "ends after"
        in error.lower()
        for error in result.timestamp_errors
    )

def test_overlapping_words_are_invalid() -> None:
    """Overlapping word timestamps should be invalid."""

    first_word = TranscriptWord.model_construct(
        word_id="word_1",
        text="Hello",
        start_seconds=0.0,
        end_seconds=1.0,
        language_code="en",
        speaker_label=None,
        confidence=None,
    )

    overlapping_word = TranscriptWord.model_construct(
        word_id="word_2",
        text="everyone",
        start_seconds=0.8,
        end_seconds=1.5,
        language_code="en",
        speaker_label=None,
        confidence=None,
    )

    invalid_segment = RawTranscriptSegment.model_construct(
        segment_id="segment_1",
        start_seconds=0.0,
        end_seconds=12.0,
        text="Hello everyone",
        language_code="en",
        speaker_label=None,
        confidence=None,
        words=[
            first_word,
            overlapping_word,
        ],
    )

    request = TranscriptQualityRequest.model_construct(
        audio_duration_seconds=30.0,
        expected_language="en",
        primary_language="en",
        transcript="Hello everyone",
        segments=[invalid_segment],
        provider_code_switching_detected=False,
        minimum_usable_speech_seconds=10.0,
        normal_english_ratio_threshold=0.80,
        minimum_english_ratio_threshold=0.60,
        maximum_repeated_segment_ratio=0.30,
    )

    result = validate_transcript_quality(request)

    assert result.status == "invalid"
    assert result.timestamp_errors
    assert any(
        "overlaps"
        in error.lower()
        for error in result.timestamp_errors
    )


def test_overlapping_durations_are_not_double_counted() -> None:
    """Usable duration should use the union of intervals."""

    first_segment = _create_segment(
        segment_id="segment_1",
        start_seconds=0.0,
        end_seconds=8.0,
        text="First English segment.",
    )

    overlapping_segment = (
        RawTranscriptSegment.model_construct(
            segment_id="segment_2",
            start_seconds=6.0,
            end_seconds=14.0,
            text="Second overlapping English segment.",
            language_code="en",
            speaker_label=None,
            confidence=None,
            words=[],
        )
    )

    result = validate_transcript_quality(
        _create_request(
            transcript=(
                "First English segment. "
                "Second overlapping English segment."
            ),
            segments=[
                first_segment,
                overlapping_segment,
            ],
        )
    )

    assert result.status == "invalid"

    # Union of 0-8 and 6-14 is 14 seconds, not 16.
    assert result.usable_speech_seconds == 14.0


def test_provider_code_switching_marks_result_limited() -> None:
    """Provider code-switching evidence should be preserved."""

    segments = [
        _create_segment(
            segment_id="segment_1",
            start_seconds=0.0,
            end_seconds=12.0,
            text="This transcript is labelled English.",
        ),
    ]

    result = validate_transcript_quality(
        _create_request(
            transcript=(
                "This transcript is labelled English."
            ),
            segments=segments,
            provider_code_switching_detected=True,
        )
    )

    assert result.status == "limited"
    assert result.code_switching_detected is True
    assert any(
        "code-switching"
        in limitation.lower()
        for limitation in result.limitations
    )


def test_quality_score_is_within_valid_range() -> None:
    """The deterministic score must remain between zero and one."""

    segments = [
        _create_segment(
            segment_id="segment_1",
            start_seconds=0.0,
            end_seconds=12.0,
            text="This is a clear English transcript.",
        ),
    ]

    result = validate_transcript_quality(
        _create_request(
            transcript=(
                "This is a clear English transcript."
            ),
            segments=segments,
        )
    )

    assert 0.0 <= result.quality_score <= 1.0


def test_quality_validation_is_deterministic() -> None:
    """Identical input should always produce identical output."""

    segments = [
        _create_segment(
            segment_id="segment_1",
            start_seconds=0.0,
            end_seconds=12.0,
            text="This is a deterministic transcript.",
        ),
    ]

    request = _create_request(
        transcript="This is a deterministic transcript.",
        segments=segments,
    )

    first_result = validate_transcript_quality(
        request
    )

    second_result = validate_transcript_quality(
        request
    )

    assert (
        first_result.model_dump(mode="json")
        == second_result.model_dump(mode="json")
    )