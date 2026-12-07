from typing import Any

import pytest

from models.linguistic_models import (
    AuthoritativeSourceEvidence,
    LinguisticEvidence,
    LinguisticEvidenceValidationRequest,
)
from models.transcription_models import (
    TranscriptSegment,
    TranscriptWord,
)
from tools.linguistic import (
    linguistic_evidence_validation_tool,
)


def _create_word(
    *,
    segment_id: str,
    word_index: int,
    text: str,
    start_seconds: float,
    end_seconds: float,
) -> TranscriptWord:
    """Create one timestamped transcript word."""

    return TranscriptWord(
        word_id=(
            f"{segment_id}_word_{word_index}"
        ),
        text=text,
        start_seconds=start_seconds,
        end_seconds=end_seconds,
        language_code="en",
        speaker_label=None,
        confidence=None,
    )


def _create_segment(
    *,
    segment_id: str = "segment_1",
    text: str = "Please do the needful tomorrow.",
    start_seconds: float = 10.0,
) -> TranscriptSegment:
    """Create one timestamped transcript segment."""

    words = [
        _create_word(
            segment_id=segment_id,
            word_index=1,
            text="Please",
            start_seconds=start_seconds,
            end_seconds=start_seconds + 0.3,
        ),
        _create_word(
            segment_id=segment_id,
            word_index=2,
            text="do",
            start_seconds=start_seconds + 0.3,
            end_seconds=start_seconds + 0.5,
        ),
        _create_word(
            segment_id=segment_id,
            word_index=3,
            text="the",
            start_seconds=start_seconds + 0.5,
            end_seconds=start_seconds + 0.7,
        ),
        _create_word(
            segment_id=segment_id,
            word_index=4,
            text="needful",
            start_seconds=start_seconds + 0.7,
            end_seconds=start_seconds + 1.2,
        ),
        _create_word(
            segment_id=segment_id,
            word_index=5,
            text="tomorrow.",
            start_seconds=start_seconds + 1.2,
            end_seconds=start_seconds + 1.8,
        ),
    ]

    return TranscriptSegment(
        segment_id=segment_id,
        start_seconds=start_seconds,
        end_seconds=start_seconds + 1.8,
        text=text,
        language_code="en",
        speaker_label=None,
        confidence=None,
        words=words,
    )


def _create_source(
    *,
    source_id: str = "runtime_source_1",
    source_url: str = (
        "https://www.oed.com/"
        "dictionary/example"
    ),
    supported_varieties: list[str] | None = None,
    authority_score: float = 0.95,
    supported_claim: str = (
        "The expression is documented in Indian "
        "English usage."
    ),
) -> AuthoritativeSourceEvidence:
    """Create one authoritative source record."""

    return AuthoritativeSourceEvidence(
        source_id=source_id,
        source_title=(
            "Authoritative linguistic reference"
        ),
        organization=(
            "Oxford English Dictionary"
        ),
        source_url=source_url,
        source_domain="www.oed.com",
        source_type="dictionary",
        supported_claim=supported_claim,
        supporting_excerpt=None,
        supported_varieties=(
            supported_varieties
            if supported_varieties is not None
            else [
                "Indian English",
            ]
        ),
        authority_score=authority_score,
        accessed_date="2026-12-04",
    )


def _create_evidence(
    *,
    evidence_id: str = "linguistic_evidence_1",
    evidence_type: str = "regional_phrase",
    transcript_text: str = "do the needful",
    segment_id: str = "segment_1",
    start_seconds: float = 10.3,
    end_seconds: float = 11.2,
    supported_varieties: list[str] | None = None,
    sources: (
        list[AuthoritativeSourceEvidence]
        | None
    ) = None,
    reliability: float = 0.35,
    content_context: str = "spontaneous",
    possible_transcription_error: bool = False,
    is_quoted_or_scripted: bool = False,
) -> LinguisticEvidence:
    """Create one valid linguistic evidence record."""

    resolved_varieties = (
        supported_varieties
        if supported_varieties is not None
        else [
            "Indian English",
        ]
    )

    return LinguisticEvidence(
        evidence_id=evidence_id,
        evidence_type=evidence_type,
        observation=(
            "The speaker uses a potentially regional "
            "expression."
        ),
        transcript_text=transcript_text,
        segment_id=segment_id,
        start_seconds=start_seconds,
        end_seconds=end_seconds,
        supported_varieties=(
            resolved_varieties
        ),
        sources=(
            sources
            if sources is not None
            else [
                _create_source(
                    supported_varieties=(
                        resolved_varieties
                    )
                )
            ]
        ),
        reliability=reliability,
        ambiguity_level="medium",
        ambiguity_reasons=[
            (
                "The expression has limited runtime "
                "source verification."
            )
        ],
        occurrence_count=1,
        content_context=content_context,
        possible_transcription_error=(
            possible_transcription_error
        ),
        is_quoted_or_scripted=(
            is_quoted_or_scripted
        ),
    )


def _create_request(
    *,
    evidence: list[LinguisticEvidence] | None = None,
    segments: list[TranscriptSegment] | None = None,
    minimum_reliability: float = 0.20,
    maximum_runtime_reliability: float = 0.40,
) -> LinguisticEvidenceValidationRequest:
    """Create a valid final-validation request."""

    return LinguisticEvidenceValidationRequest(
        evidence=(
            evidence
            if evidence is not None
            else [
                _create_evidence(),
            ]
        ),
        segments=(
            segments
            if segments is not None
            else [
                _create_segment(),
            ]
        ),
        minimum_reliability=(
            minimum_reliability
        ),
        maximum_runtime_reliability=(
            maximum_runtime_reliability
        ),
    )


def test_valid_evidence_passes() -> None:
    """Valid transcript-backed evidence should pass."""

    result = (
        linguistic_evidence_validation_tool
        .validate_linguistic_evidence(
            _create_request()
        )
    )

    assert len(result.valid_evidence) == 1
    assert result.rejected_evidence_ids == []
    assert result.rejection_reasons == {}
    assert result.duplicate_evidence_ids == []
    assert result.warnings == []

    evidence = result.valid_evidence[0]

    assert evidence.evidence_id == (
        "linguistic_evidence_1"
    )
    assert evidence.segment_id == (
        "segment_1"
    )
    assert evidence.reliability == (
        pytest.approx(
            0.35,
            abs=1e-6,
        )
    )


def test_text_matching_normalizes_case_and_punctuation() -> None:
    """Case and surrounding punctuation should normalize."""

    evidence = _create_evidence(
        transcript_text="DO THE NEEDFUL!"
    )

    result = (
        linguistic_evidence_validation_tool
        .validate_linguistic_evidence(
            _create_request(
                evidence=[
                    evidence,
                ]
            )
        )
    )

    assert len(result.valid_evidence) == 1
    assert result.rejected_evidence_ids == []


def test_unknown_segment_is_rejected() -> None:
    """Evidence referencing an unknown segment should fail."""

    evidence = _create_evidence(
        segment_id="segment_999"
    )

    result = (
        linguistic_evidence_validation_tool
        .validate_linguistic_evidence(
            _create_request(
                evidence=[
                    evidence,
                ]
            )
        )
    )

    assert result.valid_evidence == []

    assert result.rejected_evidence_ids == [
        "linguistic_evidence_1",
    ]

    reasons = result.rejection_reasons[
        "linguistic_evidence_1"
    ]

    assert any(
        "does not exist"
        in reason.lower()
        for reason in reasons
    )


def test_quote_missing_from_segment_is_rejected() -> None:
    """Fabricated transcript quotation should fail."""

    evidence = _create_evidence(
        transcript_text=(
            "This quotation is absent"
        )
    )

    result = (
        linguistic_evidence_validation_tool
        .validate_linguistic_evidence(
            _create_request(
                evidence=[
                    evidence,
                ]
            )
        )
    )

    assert result.valid_evidence == []

    reasons = result.rejection_reasons[
        "linguistic_evidence_1"
    ]

    assert any(
        "does not exist"
        in reason.lower()
        for reason in reasons
    )

    assert any(
        "could not be mapped"
        in reason.lower()
        for reason in reasons
    )


def test_timestamps_outside_segment_are_rejected() -> None:
    """Evidence timestamps outside segment bounds should fail."""

    evidence = _create_evidence(
        start_seconds=20.0,
        end_seconds=21.0,
    )

    result = (
        linguistic_evidence_validation_tool
        .validate_linguistic_evidence(
            _create_request(
                evidence=[
                    evidence,
                ]
            )
        )
    )

    assert result.valid_evidence == []

    reasons = result.rejection_reasons[
        "linguistic_evidence_1"
    ]

    assert any(
        "outside"
        in reason.lower()
        for reason in reasons
    )


def test_timestamp_text_mismatch_is_rejected() -> None:
    """Evidence interval must map to the quoted words."""

    evidence = _create_evidence(
        transcript_text="do the needful",
        start_seconds=10.0,
        end_seconds=10.3,
    )

    result = (
        linguistic_evidence_validation_tool
        .validate_linguistic_evidence(
            _create_request(
                evidence=[
                    evidence,
                ]
            )
        )
    )

    assert result.valid_evidence == []

    reasons = result.rejection_reasons[
        "linguistic_evidence_1"
    ]

    assert any(
        "could not be mapped"
        in reason.lower()
        for reason in reasons
    )


def test_timestamp_tolerance_is_accepted() -> None:
    """Small timestamp-boundary differences should pass."""

    evidence = _create_evidence(
        start_seconds=10.31,
        end_seconds=11.19,
    )

    result = (
        linguistic_evidence_validation_tool
        .validate_linguistic_evidence(
            _create_request(
                evidence=[
                    evidence,
                ]
            )
        )
    )

    assert len(result.valid_evidence) == 1


def test_segment_without_word_records_is_rejected() -> None:
    """Evidence requires Agent 2 word timestamps."""

    segment = TranscriptSegment.model_construct(
        segment_id="segment_1",
        start_seconds=10.0,
        end_seconds=11.8,
        text="Please do the needful tomorrow.",
        language_code="en",
        speaker_label=None,
        confidence=None,
        words=[],
    )

    result = (
        linguistic_evidence_validation_tool
        .validate_linguistic_evidence(
            _create_request(
                segments=[
                    segment,
                ]
            )
        )
    )

    assert result.valid_evidence == []

    reasons = result.rejection_reasons[
        "linguistic_evidence_1"
    ]

    assert any(
        "word records"
        in reason.lower()
        for reason in reasons
    )


def test_reliability_below_minimum_is_rejected() -> None:
    """Evidence below the minimum threshold should fail."""

    evidence = _create_evidence(
        reliability=0.19
    )

    result = (
        linguistic_evidence_validation_tool
        .validate_linguistic_evidence(
            _create_request(
                evidence=[
                    evidence,
                ],
                minimum_reliability=0.20,
            )
        )
    )

    assert result.valid_evidence == []

    reasons = result.rejection_reasons[
        "linguistic_evidence_1"
    ]

    assert any(
        "below"
        in reason.lower()
        for reason in reasons
    )


def test_reliability_at_minimum_is_accepted() -> None:
    """Evidence exactly at minimum should pass."""

    evidence = _create_evidence(
        reliability=0.20
    )

    result = (
        linguistic_evidence_validation_tool
        .validate_linguistic_evidence(
            _create_request(
                evidence=[
                    evidence,
                ]
            )
        )
    )

    assert len(result.valid_evidence) == 1


def test_reliability_above_runtime_cap_is_rejected() -> None:
    """Evidence above the runtime cap should fail."""

    evidence = _create_evidence(
        reliability=0.41
    )

    result = (
        linguistic_evidence_validation_tool
        .validate_linguistic_evidence(
            _create_request(
                evidence=[
                    evidence,
                ]
            )
        )
    )

    assert result.valid_evidence == []

    reasons = result.rejection_reasons[
        "linguistic_evidence_1"
    ]

    assert any(
        "exceeds"
        in reason.lower()
        for reason in reasons
    )


def test_reliability_at_runtime_cap_is_accepted() -> None:
    """Evidence exactly at runtime maximum should pass."""

    evidence = _create_evidence(
        reliability=0.40
    )

    result = (
        linguistic_evidence_validation_tool
        .validate_linguistic_evidence(
            _create_request(
                evidence=[
                    evidence,
                ]
            )
        )
    )

    assert len(result.valid_evidence) == 1


def test_possible_transcription_error_at_cap_is_rejected() -> None:
    """Possible transcription error cannot retain maximum score."""

    evidence = _create_evidence(
        reliability=0.40,
        possible_transcription_error=True,
    )

    result = (
        linguistic_evidence_validation_tool
        .validate_linguistic_evidence(
            _create_request(
                evidence=[
                    evidence,
                ]
            )
        )
    )

    assert result.valid_evidence == []

    reasons = result.rejection_reasons[
        "linguistic_evidence_1"
    ]

    assert any(
        "transcription error"
        in reason.lower()
        for reason in reasons
    )


def test_possible_transcription_error_below_cap_can_pass() -> None:
    """A sufficiently penalized uncertain item may pass."""

    evidence = _create_evidence(
        reliability=0.25,
        possible_transcription_error=True,
    )

    result = (
        linguistic_evidence_validation_tool
        .validate_linguistic_evidence(
            _create_request(
                evidence=[
                    evidence,
                ]
            )
        )
    )

    assert len(result.valid_evidence) == 1


def test_scripted_flag_with_spontaneous_context_is_rejected() -> None:
    """Contradictory scripted and spontaneous labels should fail."""

    evidence = _create_evidence(
        content_context="spontaneous",
        is_quoted_or_scripted=True,
    )

    result = (
        linguistic_evidence_validation_tool
        .validate_linguistic_evidence(
            _create_request(
                evidence=[
                    evidence,
                ]
            )
        )
    )

    assert result.valid_evidence == []

    reasons = result.rejection_reasons[
        "linguistic_evidence_1"
    ]

    assert any(
        "scripted or quoted"
        in reason.lower()
        for reason in reasons
    )


def test_scripted_flag_with_scripted_context_can_pass() -> None:
    """Consistent scripted context should not be rejected."""

    evidence = _create_evidence(
        content_context="scripted_dialogue",
        is_quoted_or_scripted=True,
        reliability=0.25,
    )

    result = (
        linguistic_evidence_validation_tool
        .validate_linguistic_evidence(
            _create_request(
                evidence=[
                    evidence,
                ]
            )
        )
    )

    assert len(result.valid_evidence) == 1


def test_source_without_supported_claim_is_rejected() -> None:
    """Every source must state its supported claim."""

    source = _create_source(
        supported_claim="Valid placeholder"
    )

    source = source.model_copy(
        update={
            "supported_claim": "",
        }
    )

    evidence = _create_evidence(
        sources=[
            source,
        ]
    )

    result = (
        linguistic_evidence_validation_tool
        .validate_linguistic_evidence(
            _create_request(
                evidence=[
                    evidence,
                ]
            )
        )
    )

    assert result.valid_evidence == []

    reasons = result.rejection_reasons[
        "linguistic_evidence_1"
    ]

    assert any(
        "source support"
        in reason.lower()
        for reason in reasons
    )


def test_source_without_varieties_is_rejected() -> None:
    """Every source must support at least one variety."""

    source = _create_source()

    source = source.model_copy(
        update={
            "supported_varieties": [],
        }
    )

    evidence = _create_evidence(
        sources=[
            source,
        ]
    )

    result = (
        linguistic_evidence_validation_tool
        .validate_linguistic_evidence(
            _create_request(
                evidence=[
                    evidence,
                ]
            )
        )
    )

    assert result.valid_evidence == []

    reasons = result.rejection_reasons[
        "linguistic_evidence_1"
    ]

    assert any(
        "source support"
        in reason.lower()
        for reason in reasons
    )


def test_source_variety_mismatch_is_rejected() -> None:
    """Evidence varieties must be supported by sources."""

    source = _create_source(
        supported_varieties=[
            "British English",
        ]
    )

    evidence = _create_evidence(
        supported_varieties=[
            "Indian English",
        ],
        sources=[
            source,
        ],
    )

    result = (
        linguistic_evidence_validation_tool
        .validate_linguistic_evidence(
            _create_request(
                evidence=[
                    evidence,
                ]
            )
        )
    )

    assert result.valid_evidence == []

    reasons = result.rejection_reasons[
        "linguistic_evidence_1"
    ]

    assert any(
        "not supported"
        in reason.lower()
        for reason in reasons
    )


def test_duplicate_evidence_ids_are_rejected() -> None:
    """Every item sharing a duplicated ID should be rejected."""

    first = _create_evidence(
        evidence_id="duplicate_id"
    )

    second = _create_evidence(
        evidence_id="duplicate_id",
        transcript_text="needful",
        start_seconds=10.7,
        end_seconds=11.2,
    )

    result = (
        linguistic_evidence_validation_tool
        .validate_linguistic_evidence(
            _create_request(
                evidence=[
                    first,
                    second,
                ]
            )
        )
    )

    assert result.valid_evidence == []

    assert result.rejected_evidence_ids == [
        "duplicate_id",
    ]

    assert result.duplicate_evidence_ids == [
        "duplicate_id",
    ]


def test_semantic_duplicate_rejects_later_item() -> None:
    """The later semantically duplicate item should fail."""

    first = _create_evidence(
        evidence_id="evidence_1"
    )

    second = _create_evidence(
        evidence_id="evidence_2"
    )

    result = (
        linguistic_evidence_validation_tool
        .validate_linguistic_evidence(
            _create_request(
                evidence=[
                    first,
                    second,
                ]
            )
        )
    )

    assert len(result.valid_evidence) == 1

    assert (
        result.valid_evidence[0].evidence_id
        == "evidence_1"
    )

    assert result.rejected_evidence_ids == [
        "evidence_2",
    ]

    assert result.duplicate_evidence_ids == [
        "evidence_2",
    ]


def test_distinct_evidence_items_pass() -> None:
    """Different transcript spans should remain independent."""

    first = _create_evidence(
        evidence_id="evidence_1"
    )

    second = _create_evidence(
        evidence_id="evidence_2",
        transcript_text="needful",
        start_seconds=10.7,
        end_seconds=11.2,
    )

    result = (
        linguistic_evidence_validation_tool
        .validate_linguistic_evidence(
            _create_request(
                evidence=[
                    first,
                    second,
                ]
            )
        )
    )

    assert len(result.valid_evidence) == 2
    assert result.rejected_evidence_ids == []


def test_duplicate_source_urls_do_not_invalidate_evidence() -> None:
    """Repeated source URL should count once but remain usable."""

    source = _create_source()

    duplicate_source = source.model_copy(
        update={
            "source_id": "runtime_source_2",
        }
    )

    evidence = _create_evidence(
        sources=[
            source,
            duplicate_source,
        ]
    )

    result = (
        linguistic_evidence_validation_tool
        .validate_linguistic_evidence(
            _create_request(
                evidence=[
                    evidence,
                ]
            )
        )
    )

    assert len(result.valid_evidence) == 1


def test_duplicate_segment_ids_return_invalid_request() -> None:
    """Duplicate segment IDs should invalidate the request."""

    first_segment = _create_segment(
        segment_id="segment_1",
        start_seconds=10.0,
    )

    second_segment = _create_segment(
        segment_id="segment_1",
        start_seconds=20.0,
    )

    result = (
        linguistic_evidence_validation_tool
        .validate_linguistic_evidence(
            _create_request(
                segments=[
                    first_segment,
                    second_segment,
                ]
            )
        )
    )

    assert result.valid_evidence == []

    assert "__request__" in (
        result.rejection_reasons
    )

    assert any(
        "segment ids must be unique"
        in reason.lower()
        for reason
        in result.rejection_reasons[
            "__request__"
        ]
    )


def test_empty_evidence_list_is_valid() -> None:
    """No candidate evidence is a valid validation input."""

    request = LinguisticEvidenceValidationRequest(
        evidence=[],
        segments=[
            _create_segment(),
        ],
        minimum_reliability=0.20,
        maximum_runtime_reliability=0.40,
    )

    result = (
        linguistic_evidence_validation_tool
        .validate_linguistic_evidence(
            request
        )
    )

    assert result.valid_evidence == []
    assert result.rejected_evidence_ids == []
    assert result.rejection_reasons == {}
    assert result.warnings == []


def test_invalid_thresholds_return_controlled_result() -> None:
    """Minimum reliability cannot exceed runtime maximum."""

    request_data: dict[str, Any] = {
        "evidence": [],
        "segments": [
            _create_segment().model_dump(
                mode="json"
            )
        ],
        "minimum_reliability": 0.50,
        "maximum_runtime_reliability": 0.40,
    }

    result = (
        linguistic_evidence_validation_tool
        .validate_linguistic_evidence(
            request_data
        )
    )

    assert result.valid_evidence == []

    assert "__request__" in (
        result.rejection_reasons
    )

    assert any(
        "minimum_reliability cannot exceed"
        in reason.lower()
        for reason
        in result.rejection_reasons[
            "__request__"
        ]
    )

    assert result.warnings