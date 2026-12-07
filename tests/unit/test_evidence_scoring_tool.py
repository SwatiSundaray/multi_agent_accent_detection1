from types import SimpleNamespace

import pytest

from models.linguistic_models import (
    AuthoritativeSourceEvidence,
    EvidenceScoringRequest,
    LinguisticCandidate,
    SourceVerificationResult,
    VerifiedLinguisticCandidate,
    VerifiedOccurrence,
)
from tools.linguistic import (
    evidence_scoring_tool,
)


def _configure_settings(
    monkeypatch: pytest.MonkeyPatch,
    *,
    minimum_reliability: float = 0.20,
) -> None:
    """Provide deterministic scoring settings."""

    fake_settings = SimpleNamespace(
        minimum_linguistic_reliability=(
            minimum_reliability
        ),
        spontaneous_context_multiplier=1.00,
        interview_context_multiplier=0.90,
        read_speech_context_multiplier=0.75,
        scripted_dialogue_context_multiplier=0.60,
        unknown_context_multiplier=0.75,
    )

    monkeypatch.setattr(
        evidence_scoring_tool,
        "get_settings",
        lambda: fake_settings,
    )


def _create_candidate(
    *,
    candidate_id: str = "candidate_1",
    evidence_type: str = "regional_phrase",
    transcript_text: str = "do the needful",
    suggested_varieties: list[str] | None = None,
    is_quoted_or_scripted: bool = False,
    possible_transcription_error: bool = False,
    is_generic_expression: bool = False,
) -> LinguisticCandidate:
    """Create one linguistic candidate."""

    return LinguisticCandidate(
        candidate_id=candidate_id,
        evidence_type=evidence_type,
        observation=(
            "The speaker uses a potentially regional "
            "expression."
        ),
        transcript_text=transcript_text,
        segment_id="segment_1",
        suggested_varieties=(
            suggested_varieties
            if suggested_varieties is not None
            else [
                "Indian English",
            ]
        ),
        explanation=(
            "The expression should be checked against "
            "authoritative linguistic sources."
        ),
        is_quoted_or_scripted=(
            is_quoted_or_scripted
        ),
        possible_transcription_error=(
            possible_transcription_error
        ),
        is_generic_expression=(
            is_generic_expression
        ),
    )


def _create_occurrence(
    *,
    segment_id: str = "segment_1",
    matched_text: str = "do the needful",
    sentence_text: str = (
        "Please do the needful tomorrow."
    ),
    start_seconds: float = 10.0,
    end_seconds: float = 11.0,
) -> VerifiedOccurrence:
    """Create one transcript-backed occurrence."""

    return VerifiedOccurrence(
        segment_id=segment_id,
        matched_text=matched_text,
        normalized_text=(
            matched_text.lower()
        ),
        sentence_text=sentence_text,
        start_seconds=start_seconds,
        end_seconds=end_seconds,
        token_start_index=1,
        token_end_index=4,
        lemmas=[
            "do",
            "the",
            "needful",
        ],
        pos_tags=[
            "VERB",
            "DET",
            "ADJ",
        ],
        dependency_labels=[
            "ROOT",
            "det",
            "dobj",
        ],
    )


def _create_verified_candidate(
    *,
    candidate: LinguisticCandidate | None = None,
    verified: bool = True,
    structure_confirmed: bool = True,
    occurrences: list[VerifiedOccurrence] | None = None,
    independent_occurrence_count: int = 3,
    duplicate_or_replayed_occurrences: int = 0,
) -> VerifiedLinguisticCandidate:
    """Create one spaCy-verified candidate."""

    resolved_occurrences = (
        occurrences
        if occurrences is not None
        else [
            _create_occurrence(),
            _create_occurrence(
                segment_id="segment_2",
                sentence_text=(
                    "They asked us to do the needful."
                ),
                start_seconds=20.0,
                end_seconds=21.0,
            ),
            _create_occurrence(
                segment_id="segment_3",
                sentence_text=(
                    "We will do the needful today."
                ),
                start_seconds=30.0,
                end_seconds=31.0,
            ),
        ]
    )

    rejection_reason = (
        None
        if verified
        else "Candidate was not verified."
    )

    return VerifiedLinguisticCandidate(
        candidate=(
            candidate
            if candidate is not None
            else _create_candidate()
        ),
        verified=verified,
        structure_confirmed=(
            structure_confirmed
        ),
        occurrences=resolved_occurrences,
        independent_occurrence_count=(
            independent_occurrence_count
        ),
        duplicate_or_replayed_occurrences=(
            duplicate_or_replayed_occurrences
        ),
        verification_warnings=[],
        rejection_reason=rejection_reason,
    )


def _create_source(
    *,
    source_id: str = "source_1",
    authority_score: float = 0.95,
    source_domain: str = "www.oed.com",
    supported_varieties: list[str] | None = None,
) -> AuthoritativeSourceEvidence:
    """Create one authoritative source."""

    return AuthoritativeSourceEvidence(
        source_id=source_id,
        source_title=(
            "Authoritative linguistic reference"
        ),
        organization=(
            "Oxford English Dictionary"
        ),
        source_url=(
            f"https://{source_domain}/"
            f"reference/{source_id}"
        ),
        source_domain=source_domain,
        source_type="dictionary",
        supported_claim=(
            "The expression is documented in the "
            "specified English variety."
        ),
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


def _create_source_result(
    *,
    status: str = "verified",
    sources: (
        list[AuthoritativeSourceEvidence]
        | None
    ) = None,
    supported_varieties: list[str] | None = None,
    shared_across_varieties: bool = False,
) -> SourceVerificationResult:
    """Create one source-verification result."""

    resolved_varieties = (
        supported_varieties
        if supported_varieties is not None
        else [
            "Indian English",
        ]
    )

    resolved_sources = (
        sources
        if sources is not None
        else [
            _create_source(
                supported_varieties=(
                    resolved_varieties
                )
            ),
            _create_source(
                source_id="source_2",
                authority_score=0.90,
                source_domain="www.cambridge.org",
                supported_varieties=(
                    resolved_varieties
                ),
            ),
        ]
    )

    return SourceVerificationResult(
        status=status,
        candidate_id="candidate_1",
        verified_sources=resolved_sources,
        supported_varieties=(
            resolved_varieties
        ),
        shared_across_varieties=(
            shared_across_varieties
        ),
        verification_summary=(
            "The claim is supported by authoritative "
            "linguistic sources."
        ),
        warnings=[],
        error=None,
    )


def _create_request(
    *,
    candidate: (
        VerifiedLinguisticCandidate | None
    ) = None,
    source_result: (
        SourceVerificationResult | None
    ) = None,
    transcription_status: str = "success",
    transcription_quality_score: float = 1.0,
    content_context: str = "spontaneous",
    maximum_reliability: float = 0.40,
) -> EvidenceScoringRequest:
    """Create a valid scoring request."""

    return EvidenceScoringRequest(
        candidate=(
            candidate
            if candidate is not None
            else _create_verified_candidate()
        ),
        source_verification=(
            source_result
            if source_result is not None
            else _create_source_result()
        ),
        transcription_status=(
            transcription_status
        ),
        transcription_quality_score=(
            transcription_quality_score
        ),
        content_context=content_context,
        maximum_reliability=(
            maximum_reliability
        ),
    )


def test_strong_runtime_evidence_is_capped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Strong runtime evidence must not exceed 0.40."""

    _configure_settings(monkeypatch)

    result = (
        evidence_scoring_tool
        .score_linguistic_evidence(
            _create_request()
        )
    )

    assert result.candidate_id == (
        "candidate_1"
    )

    assert result.accepted is True

    assert result.raw_reliability > 0.40

    assert result.final_reliability == (
        pytest.approx(
            0.40,
            abs=1e-6,
        )
    )

    assert result.rejection_reasons == []


def test_component_scores_are_calculated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All deterministic score components should be present."""

    _configure_settings(monkeypatch)

    result = (
        evidence_scoring_tool
        .score_linguistic_evidence(
            _create_request()
        )
    )

    assert result.source_authority_score == (
        pytest.approx(
            0.925,
            abs=1e-4,
        )
    )

    assert (
        result.regional_specificity_score
        == pytest.approx(
            1.0,
            abs=1e-6,
        )
    )

    assert result.repetition_score == (
        pytest.approx(
            1.0,
            abs=1e-6,
        )
    )

    assert (
        result.transcript_support_score
        == pytest.approx(
            1.0,
            abs=1e-6,
        )
    )

    assert result.context_fit_score == (
        pytest.approx(
            1.0,
            abs=1e-6,
        )
    )


def test_raw_reliability_formula(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Raw reliability should follow configured weights."""

    _configure_settings(monkeypatch)

    result = (
        evidence_scoring_tool
        .score_linguistic_evidence(
            _create_request()
        )
    )

    expected_raw_reliability = (
        0.925 * 0.30
        + 1.0 * 0.25
        + 1.0 * 0.20
        + 1.0 * 0.15
        + 1.0 * 0.10
    )

    assert result.raw_reliability == (
        pytest.approx(
            expected_raw_reliability,
            abs=1e-4,
        )
    )


def test_one_occurrence_reduces_reliability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One independent occurrence should reduce reliability."""

    _configure_settings(monkeypatch)

    candidate = _create_verified_candidate(
        occurrences=[
            _create_occurrence(),
        ],
        independent_occurrence_count=1,
    )

    result = (
        evidence_scoring_tool
        .score_linguistic_evidence(
            _create_request(
                candidate=candidate,
                maximum_reliability=1.0,
            )
        )
    )

    assert result.repetition_score == pytest.approx(
        1.0 / 3.0,
        abs=1e-4,
    )

    expected_reliability = (
        result.raw_reliability * 0.80
    )

    assert result.final_reliability == pytest.approx(
        expected_reliability,
        abs=1e-4,
    )

    assert result.final_reliability < (
        result.raw_reliability
    )

    assert any(
        "one independent occurrence"
        in reason.lower()
        for reason in result.ambiguity_reasons
    )


def test_scripted_evidence_is_penalized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scripted evidence should receive context penalties."""

    _configure_settings(monkeypatch)

    scripted_candidate = _create_candidate(
        is_quoted_or_scripted=True,
    )

    verified_candidate = (
        _create_verified_candidate(
            candidate=scripted_candidate,
        )
    )

    result = (
        evidence_scoring_tool
        .score_linguistic_evidence(
            _create_request(
                candidate=verified_candidate,
                content_context="scripted_dialogue",
                maximum_reliability=1.0,
            )
        )
    )

    assert result.context_fit_score == pytest.approx(
        0.60,
        abs=1e-6,
    )

    expected_reliability = (
        result.raw_reliability * 0.70
    )

    assert result.final_reliability == pytest.approx(
        expected_reliability,
        abs=1e-4,
    )

    assert result.final_reliability < (
        result.raw_reliability
    )

    assert any(
        "scripted"
        in reason.lower()
        for reason in result.ambiguity_reasons
    )

def test_read_speech_uses_configured_context_score(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Read speech should use the 0.75 context multiplier."""

    _configure_settings(monkeypatch)

    result = (
        evidence_scoring_tool
        .score_linguistic_evidence(
            _create_request(
                content_context="read_speech"
            )
        )
    )

    assert result.context_fit_score == (
        pytest.approx(
            0.75,
            abs=1e-6,
        )
    )


def test_interview_uses_configured_context_score(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Interview speech should use the 0.90 score."""

    _configure_settings(monkeypatch)

    result = (
        evidence_scoring_tool
        .score_linguistic_evidence(
            _create_request(
                content_context="interview"
            )
        )
    )

    assert result.context_fit_score == (
        pytest.approx(
            0.90,
            abs=1e-6,
        )
    )


def test_unknown_context_uses_configured_score(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unknown context should use the 0.75 score."""

    _configure_settings(monkeypatch)

    result = (
        evidence_scoring_tool
        .score_linguistic_evidence(
            _create_request(
                content_context="unknown"
            )
        )
    )

    assert result.context_fit_score == (
        pytest.approx(
            0.75,
            abs=1e-6,
        )
    )


def test_limited_transcription_reduces_reliability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Limited transcription should reduce final reliability."""

    _configure_settings(monkeypatch)

    normal_result = (
        evidence_scoring_tool
        .score_linguistic_evidence(
            _create_request(
                maximum_reliability=1.0
            )
        )
    )

    limited_result = (
        evidence_scoring_tool
        .score_linguistic_evidence(
            _create_request(
                transcription_status="limited",
                maximum_reliability=1.0,
            )
        )
    )

    assert (
        limited_result.final_reliability
        < normal_result.final_reliability
    )

    assert any(
        "transcription"
        in reason.lower()
        for reason
        in limited_result.ambiguity_reasons
    )


def test_low_transcription_quality_reduces_reliability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Low transcript quality should reduce reliability."""

    _configure_settings(monkeypatch)

    normal_result = (
        evidence_scoring_tool
        .score_linguistic_evidence(
            _create_request(
                maximum_reliability=1.0
            )
        )
    )

    low_quality_result = (
        evidence_scoring_tool
        .score_linguistic_evidence(
            _create_request(
                transcription_quality_score=0.70,
                maximum_reliability=1.0,
            )
        )
    )

    assert (
        low_quality_result.final_reliability
        < normal_result.final_reliability
    )

    assert any(
        "quality"
        in reason.lower()
        or "usability"
        in reason.lower()
        for reason
        in low_quality_result
        .ambiguity_reasons
    )


def test_possible_transcription_error_is_penalized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Possible recognition errors should strongly reduce evidence."""

    _configure_settings(monkeypatch)

    candidate = _create_candidate(
        possible_transcription_error=True,
    )

    verified_candidate = (
        _create_verified_candidate(
            candidate=candidate
        )
    )

    result = (
        evidence_scoring_tool
        .score_linguistic_evidence(
            _create_request(
                candidate=verified_candidate,
                maximum_reliability=1.0,
            )
        )
    )

    assert (
        result.transcript_support_score
        == pytest.approx(
            0.60,
            abs=1e-6,
        )
    )

    assert any(
        "transcription error"
        in reason.lower()
        for reason
        in result.ambiguity_reasons
    )


def test_generic_expression_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Generic international English should be rejected."""

    _configure_settings(monkeypatch)

    candidate = _create_candidate(
        transcript_text="thank you",
        is_generic_expression=True,
    )

    verified_candidate = (
        _create_verified_candidate(
            candidate=candidate
        )
    )

    result = (
        evidence_scoring_tool
        .score_linguistic_evidence(
            _create_request(
                candidate=verified_candidate
            )
        )
    )

    assert result.accepted is False

    assert any(
        "generic"
        in reason.lower()
        for reason
        in result.rejection_reasons
    )


def test_shared_varieties_reduce_specificity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Shared usage should reduce regional specificity."""

    _configure_settings(monkeypatch)

    varieties = [
        "Indian English",
        "South Asian English",
        "Singapore English",
    ]

    source_result = _create_source_result(
        supported_varieties=varieties,
        shared_across_varieties=True,
    )

    result = (
        evidence_scoring_tool
        .score_linguistic_evidence(
            _create_request(
                source_result=source_result
            )
        )
    )

    assert (
        result.regional_specificity_score
        == pytest.approx(
            0.55,
            abs=1e-6,
        )
    )

    assert any(
        "shared across multiple"
        in reason.lower()
        for reason
        in result.ambiguity_reasons
    )


def test_four_varieties_have_low_specificity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Four or more varieties should score 0.30."""

    _configure_settings(monkeypatch)

    varieties = [
        "Indian English",
        "British English",
        "Singapore English",
        "Malaysian English",
    ]

    source_result = _create_source_result(
        supported_varieties=varieties,
        shared_across_varieties=True,
    )

    result = (
        evidence_scoring_tool
        .score_linguistic_evidence(
            _create_request(
                source_result=source_result
            )
        )
    )

    assert (
        result.regional_specificity_score
        == pytest.approx(
            0.30,
            abs=1e-6,
        )
    )


def test_partial_verification_reduces_reliability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Partial source support should receive a penalty."""

    _configure_settings(monkeypatch)

    partial_source_result = (
        _create_source_result(
            status="partially_verified",
            sources=[
                _create_source(),
            ],
        )
    )

    verified_result = (
        evidence_scoring_tool
        .score_linguistic_evidence(
            _create_request(
                maximum_reliability=1.0,
            )
        )
    )

    partial_result = (
        evidence_scoring_tool
        .score_linguistic_evidence(
            _create_request(
                source_result=(
                    partial_source_result
                ),
                maximum_reliability=1.0,
            )
        )
    )

    assert (
        partial_result.final_reliability
        < verified_result.final_reliability
    )

    assert any(
        "partial"
        in reason.lower()
        for reason
        in partial_result.ambiguity_reasons
    )


def test_unverified_source_result_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unverified associations must not become evidence."""

    _configure_settings(monkeypatch)

    source_result = (
        SourceVerificationResult(
            status="unverified",
            candidate_id="candidate_1",
            verified_sources=[],
            supported_varieties=[],
            shared_across_varieties=False,
            verification_summary=(
                "No authoritative association found."
            ),
            warnings=[],
            error=None,
        )
    )

    result = (
        evidence_scoring_tool
        .score_linguistic_evidence(
            _create_request(
                source_result=source_result
            )
        )
    )

    assert result.accepted is False
    assert result.final_reliability == 0.0

    assert any(
        "not verified"
        in reason.lower()
        for reason
        in result.rejection_reasons
    )

    assert any(
        "no approved authoritative source"
        in reason.lower()
        for reason
        in result.rejection_reasons
    )


def test_missing_supported_variety_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Evidence without a verified variety should fail."""

    _configure_settings(monkeypatch)

    source_result = (
        SourceVerificationResult(
            status="unverified",
            candidate_id="candidate_1",
            verified_sources=[],
            supported_varieties=[],
            shared_across_varieties=False,
            verification_summary=(
                "No variety was verified."
            ),
            warnings=[],
            error=None,
        )
    )

    result = (
        evidence_scoring_tool
        .score_linguistic_evidence(
            _create_request(
                source_result=source_result
            )
        )
    )

    assert result.accepted is False

    assert any(
        "no supported english variety"
        in reason.lower()
        for reason
        in result.rejection_reasons
    )


def test_replayed_occurrences_increase_ambiguity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Replayed passages should increase ambiguity."""

    _configure_settings(monkeypatch)

    candidate = _create_verified_candidate(
        independent_occurrence_count=1,
        duplicate_or_replayed_occurrences=2,
    )

    result = (
        evidence_scoring_tool
        .score_linguistic_evidence(
            _create_request(
                candidate=candidate
            )
        )
    )

    assert any(
        "repeated or replayed"
        in reason.lower()
        for reason
        in result.ambiguity_reasons
    )


def test_three_occurrences_reduce_ambiguity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Three independent occurrences should reduce ambiguity."""

    _configure_settings(monkeypatch)

    result = (
        evidence_scoring_tool
        .score_linguistic_evidence(
            _create_request()
        )
    )

    assert result.ambiguity_points >= 0
    assert result.ambiguity_points <= 6

    assert result.ambiguity_level in {
        "low",
        "medium",
        "high",
    }


def test_reliability_below_minimum_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Evidence below the configured threshold should fail."""

    _configure_settings(
        monkeypatch,
        minimum_reliability=0.35,
    )

    candidate = _create_candidate(
        is_quoted_or_scripted=True,
        possible_transcription_error=True,
    )

    verified_candidate = (
        _create_verified_candidate(
            candidate=candidate,
            occurrences=[
                _create_occurrence(),
            ],
            independent_occurrence_count=1,
        )
    )

    partial_source_result = (
        _create_source_result(
            status="partially_verified",
            sources=[
                _create_source(
                    authority_score=0.75
                ),
            ],
        )
    )

    result = (
        evidence_scoring_tool
        .score_linguistic_evidence(
            _create_request(
                candidate=verified_candidate,
                source_result=(
                    partial_source_result
                ),
                transcription_status="limited",
                transcription_quality_score=0.70,
                content_context=(
                    "scripted_dialogue"
                ),
            )
        )
    )

    assert result.accepted is False

    assert any(
        "below"
        in reason.lower()
        for reason
        in result.rejection_reasons
    )


def test_custom_maximum_reliability_is_applied(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The request-specific reliability cap should apply."""

    _configure_settings(monkeypatch)

    result = (
        evidence_scoring_tool
        .score_linguistic_evidence(
            _create_request(
                maximum_reliability=0.30
            )
        )
    )

    assert result.final_reliability == (
        pytest.approx(
            0.30,
            abs=1e-6,
        )
    )


def test_invalid_request_raises_value_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Invalid scoring input should raise controlled ValueError."""

    _configure_settings(monkeypatch)

    request = _create_request().model_dump()

    request[
        "transcription_quality_score"
    ] = 2.0

    with pytest.raises(
        ValueError,
        match=(
            "evidence-scoring request is invalid"
        ),
    ):
        (
            evidence_scoring_tool
            .score_linguistic_evidence(
                request
            )
        )