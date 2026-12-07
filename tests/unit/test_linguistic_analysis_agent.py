from types import SimpleNamespace

import pytest

from agents import linguistic_analysis_agent
from models.error_models import (
    LinguisticAnalysisErrorCode,
    create_linguistic_analysis_error,
)
from models.linguistic_models import (
    AuthoritativeSourceEvidence,
    EvidenceScore,
    LinguisticAnalysisRequest,
    LinguisticCandidate,
    LinguisticCandidateResult,
    LinguisticEvidenceValidationResult,
    SourceVerificationResult,
    SpacyVerificationResult,
    VerifiedLinguisticCandidate,
    VerifiedOccurrence,
)
from models.transcription_models import (
    TranscriptSegment,
    TranscriptWord,
)


GEMINI_MODEL_NAME = "gemini-2.5-flash"
SPACY_MODEL_NAME = "en_core_web_sm"


def _configure_settings(
    monkeypatch: pytest.MonkeyPatch,
    *,
    maximum_attempts: int = 2,
) -> None:
    """Provide deterministic Agent 3 settings."""

    fake_settings = SimpleNamespace(
        maximum_linguistic_analysis_attempts=(
            maximum_attempts
        ),
        maximum_linguistic_candidates=20,
        minimum_linguistic_reliability=0.20,
        maximum_runtime_evidence_reliability=0.40,
    )

    monkeypatch.setattr(
        linguistic_analysis_agent,
        "get_settings",
        lambda: fake_settings,
    )


def _create_word(
    *,
    segment_id: str,
    word_index: int,
    text: str,
    start_seconds: float,
    end_seconds: float,
) -> TranscriptWord:
    """Create one timestamped Agent 2 word."""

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
    start_seconds: float = 10.0,
) -> TranscriptSegment:
    """Create one Agent 2 transcript segment."""

    words = [
        _create_word(
            segment_id=segment_id,
            word_index=1,
            text="Please",
            start_seconds=start_seconds,
            end_seconds=(
                start_seconds + 0.3
            ),
        ),
        _create_word(
            segment_id=segment_id,
            word_index=2,
            text="do",
            start_seconds=(
                start_seconds + 0.3
            ),
            end_seconds=(
                start_seconds + 0.5
            ),
        ),
        _create_word(
            segment_id=segment_id,
            word_index=3,
            text="the",
            start_seconds=(
                start_seconds + 0.5
            ),
            end_seconds=(
                start_seconds + 0.7
            ),
        ),
        _create_word(
            segment_id=segment_id,
            word_index=4,
            text="needful.",
            start_seconds=(
                start_seconds + 0.7
            ),
            end_seconds=(
                start_seconds + 1.2
            ),
        ),
    ]

    return TranscriptSegment(
        segment_id=segment_id,
        start_seconds=start_seconds,
        end_seconds=(
            start_seconds + 1.2
        ),
        text="Please do the needful.",
        language_code="en",
        speaker_label=None,
        confidence=None,
        words=words,
    )


def _create_request(
    *,
    segments: list[TranscriptSegment] | None = None,
    english_segment_ids: list[str] | None = None,
    transcription_status: str = "success",
    transcription_quality_score: float = 1.0,
    content_context: str = "spontaneous",
) -> LinguisticAnalysisRequest:
    """Create a valid Agent 3 request."""

    resolved_segments = (
        segments
        if segments is not None
        else [
            _create_segment(),
        ]
    )

    return LinguisticAnalysisRequest(
        request_id="request_123",
        transcript=" ".join(
            segment.text
            for segment in resolved_segments
        ),
        segments=resolved_segments,
        english_segment_ids=(
            english_segment_ids
            if english_segment_ids is not None
            else [
                segment.segment_id
                for segment in resolved_segments
            ]
        ),
        transcription_status=(
            transcription_status
        ),
        transcription_quality_score=(
            transcription_quality_score
        ),
        content_context=content_context,
        transcription_warnings=[],
        transcription_limitations=[],
    )


def _create_candidate(
    *,
    candidate_id: str = "candidate_1",
    segment_id: str = "segment_1",
    is_quoted_or_scripted: bool = False,
) -> LinguisticCandidate:
    """Create one Gemini linguistic candidate."""

    return LinguisticCandidate(
        candidate_id=candidate_id,
        evidence_type="regional_phrase",
        observation=(
            "The speaker uses a potentially regional "
            "expression."
        ),
        transcript_text="do the needful",
        segment_id=segment_id,
        suggested_varieties=[
            "Indian English",
        ],
        explanation=(
            "The expression should be verified using "
            "authoritative linguistic sources."
        ),
        is_quoted_or_scripted=(
            is_quoted_or_scripted
        ),
        possible_transcription_error=False,
        is_generic_expression=False,
    )


def _create_candidate_result(
    *,
    candidates: list[LinguisticCandidate] | None = None,
    detected_content_context: str = "spontaneous",
) -> LinguisticCandidateResult:
    """Create a successful Gemini candidate result."""

    return LinguisticCandidateResult(
        status="success",
        provider="gemini",
        model_name=GEMINI_MODEL_NAME,
        candidates=(
            candidates
            if candidates is not None
            else [
                _create_candidate(),
            ]
        ),
        detected_content_context=(
            detected_content_context
        ),
        context_explanation=(
            "The speech appears spontaneous."
        ),
        warnings=[],
        error=None,
    )


def _create_occurrence(
    *,
    segment_id: str = "segment_1",
    start_seconds: float = 10.3,
    end_seconds: float = 11.2,
) -> VerifiedOccurrence:
    """Create one spaCy-verified occurrence."""

    return VerifiedOccurrence(
        segment_id=segment_id,
        matched_text="do the needful",
        normalized_text="do the needful",
        sentence_text=(
            "Please do the needful."
        ),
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
) -> VerifiedLinguisticCandidate:
    """Create one spaCy verification result item."""

    resolved_candidate = (
        candidate
        if candidate is not None
        else _create_candidate()
    )

    return VerifiedLinguisticCandidate(
        candidate=resolved_candidate,
        verified=verified,
        structure_confirmed=verified,
        occurrences=(
            [
                _create_occurrence(
                    segment_id=(
                        resolved_candidate.segment_id
                    )
                )
            ]
            if verified
            else []
        ),
        independent_occurrence_count=(
            1 if verified else 0
        ),
        duplicate_or_replayed_occurrences=0,
        verification_warnings=[],
        rejection_reason=(
            None
            if verified
            else (
                "The candidate could not be verified "
                "against the transcript."
            )
        ),
    )


def _create_spacy_result(
    *,
    candidates: (
        list[VerifiedLinguisticCandidate]
        | None
    ) = None,
) -> SpacyVerificationResult:
    """Create a successful spaCy tool result."""

    return SpacyVerificationResult(
        status="success",
        model_name=SPACY_MODEL_NAME,
        candidates=(
            candidates
            if candidates is not None
            else [
                _create_verified_candidate(),
            ]
        ),
        warnings=[],
        error=None,
    )


def _create_source() -> AuthoritativeSourceEvidence:
    """Create one authoritative source."""

    return AuthoritativeSourceEvidence(
        source_id="runtime_source_1",
        source_title=(
            "Authoritative linguistic reference"
        ),
        organization=(
            "Oxford English Dictionary"
        ),
        source_url=(
            "https://www.oed.com/"
            "dictionary/example"
        ),
        source_domain="www.oed.com",
        source_type="dictionary",
        supported_claim=(
            "The expression is documented in Indian "
            "English usage."
        ),
        supporting_excerpt=None,
        supported_varieties=[
            "Indian English",
        ],
        authority_score=0.95,
        accessed_date="2026-12-04",
    )


def _create_source_result(
    *,
    status: str = "partially_verified",
) -> SourceVerificationResult:
    """Create a usable source-verification result."""

    return SourceVerificationResult(
        status=status,
        candidate_id="candidate_1",
        verified_sources=[
            _create_source(),
        ],
        supported_varieties=[
            "Indian English",
        ],
        shared_across_varieties=False,
        verification_summary=(
            "The expression is documented in Indian "
            "English usage."
        ),
        warnings=[],
        error=None,
    )


def _create_score(
    *,
    accepted: bool = True,
    reliability: float = 0.35,
) -> EvidenceScore:
    """Create one deterministic scoring result."""

    return EvidenceScore(
        candidate_id="candidate_1",
        source_authority_score=0.95,
        regional_specificity_score=1.0,
        repetition_score=0.3333,
        transcript_support_score=1.0,
        context_fit_score=1.0,
        raw_reliability=0.75,
        final_reliability=reliability,
        ambiguity_level="medium",
        ambiguity_points=2,
        ambiguity_reasons=[
            (
                "The indicator has one independent "
                "occurrence."
            )
        ],
        accepted=accepted,
        rejection_reasons=(
            []
            if accepted
            else [
                (
                    "The evidence reliability is below "
                    "the configured minimum."
                )
            ]
        ),
    )


def _configure_successful_tools(
    monkeypatch: pytest.MonkeyPatch,
    *,
    candidate_result: (
        LinguisticCandidateResult | None
    ) = None,
    spacy_result: (
        SpacyVerificationResult | None
    ) = None,
    source_result: (
        SourceVerificationResult | None
    ) = None,
    score_result: EvidenceScore | None = None,
) -> None:
    """Mock every Agent 3 tool with successful results."""

    monkeypatch.setattr(
        linguistic_analysis_agent,
        "extract_linguistic_candidates",
        lambda request: (
            candidate_result
            if candidate_result is not None
            else _create_candidate_result()
        ),
    )

    monkeypatch.setattr(
        linguistic_analysis_agent,
        "verify_linguistic_evidence",
        lambda request: (
            spacy_result
            if spacy_result is not None
            else _create_spacy_result()
        ),
    )

    monkeypatch.setattr(
        linguistic_analysis_agent,
        "verify_regional_source_claim",
        lambda request: (
            source_result
            if source_result is not None
            else _create_source_result()
        ),
    )

    monkeypatch.setattr(
        linguistic_analysis_agent,
        "score_linguistic_evidence",
        lambda request: (
            score_result
            if score_result is not None
            else _create_score()
        ),
    )

    def validate_evidence(
        request,
    ) -> LinguisticEvidenceValidationResult:
        return LinguisticEvidenceValidationResult(
            valid_evidence=list(
                request.evidence
            ),
            rejected_evidence_ids=[],
            rejection_reasons={},
            duplicate_evidence_ids=[],
            warnings=[],
        )

    monkeypatch.setattr(
        linguistic_analysis_agent,
        "validate_linguistic_evidence",
        validate_evidence,
    )


def test_linguistic_analysis_succeeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verified evidence should produce successful Agent 3 output."""

    _configure_settings(monkeypatch)
    _configure_successful_tools(monkeypatch)

    result = (
        linguistic_analysis_agent
        .run_linguistic_analysis_agent(
            _create_request()
        )
    )

    assert result.status == "success"
    assert result.request_id == "request_123"
    assert result.error is None

    assert len(result.evidence) == 1

    evidence = result.evidence[0]

    assert evidence.evidence_id == (
        "linguistic_evidence_1"
    )
    assert evidence.evidence_type == (
        "regional_phrase"
    )
    assert evidence.transcript_text == (
        "do the needful"
    )
    assert evidence.segment_id == (
        "segment_1"
    )

    assert evidence.start_seconds == (
        pytest.approx(
            10.3,
            abs=1e-6,
        )
    )
    assert evidence.end_seconds == (
        pytest.approx(
            11.2,
            abs=1e-6,
        )
    )

    assert evidence.supported_varieties == [
        "Indian English",
    ]

    assert evidence.reliability == (
        pytest.approx(
            0.35,
            abs=1e-6,
        )
    )

    assert result.candidate_count == 1
    assert result.verified_candidate_count == 1
    assert result.rejected_candidate_count == 0

    assert result.analyzed_segment_ids == [
        "segment_1",
    ]

    assert result.overall_quality == (
        pytest.approx(
            0.545,
            abs=1e-4,
        )
    )


def test_unknown_context_uses_gemini_detected_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Gemini context should be used when input is unknown."""

    _configure_settings(monkeypatch)

    candidate_result = _create_candidate_result(
        detected_content_context=(
            "scripted_dialogue"
        )
    )

    _configure_successful_tools(
        monkeypatch,
        candidate_result=candidate_result,
    )

    result = (
        linguistic_analysis_agent
        .run_linguistic_analysis_agent(
            _create_request(
                content_context="unknown"
            )
        )
    )

    assert result.status == "limited"

    assert (
        result.content_context
        == "scripted_dialogue"
    )

    assert any(
        "prepared language"
        in limitation.lower()
        for limitation in result.limitations
    )


def test_declared_context_overrides_gemini_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicit caller context should take priority."""

    _configure_settings(monkeypatch)

    candidate_result = _create_candidate_result(
        detected_content_context=(
            "scripted_dialogue"
        )
    )

    _configure_successful_tools(
        monkeypatch,
        candidate_result=candidate_result,
    )

    result = (
        linguistic_analysis_agent
        .run_linguistic_analysis_agent(
            _create_request(
                content_context="interview"
            )
        )
    )

    assert result.content_context == "interview"


def test_empty_candidate_result_returns_no_indicators(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No Gemini candidates should be a controlled outcome."""

    _configure_settings(monkeypatch)

    candidate_result = (
        _create_candidate_result(
            candidates=[]
        )
    )

    _configure_successful_tools(
        monkeypatch,
        candidate_result=candidate_result,
    )

    result = (
        linguistic_analysis_agent
        .run_linguistic_analysis_agent(
            _create_request()
        )
    )

    assert (
        result.status
        == "no_useful_indicators"
    )
    assert result.evidence == []
    assert result.error is None
    assert result.candidate_count == 0
    assert result.overall_quality == 0.0

    assert any(
        "absence"
        in limitation.lower()
        for limitation in result.limitations
    )


def test_unverified_spacy_candidates_return_no_indicators(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Candidates rejected by spaCy should not become evidence."""

    _configure_settings(monkeypatch)

    candidate = _create_candidate()

    spacy_result = _create_spacy_result(
        candidates=[
            _create_verified_candidate(
                candidate=candidate,
                verified=False,
            )
        ]
    )

    _configure_successful_tools(
        monkeypatch,
        spacy_result=spacy_result,
    )

    result = (
        linguistic_analysis_agent
        .run_linguistic_analysis_agent(
            _create_request()
        )
    )

    assert (
        result.status
        == "no_useful_indicators"
    )

    assert result.evidence == []
    assert result.candidate_count == 1
    assert result.verified_candidate_count == 0
    assert result.rejected_candidate_count == 1


def test_unverified_source_is_skipped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unsupported regional associations should be skipped."""

    _configure_settings(monkeypatch)

    source_result = SourceVerificationResult(
        status="unverified",
        candidate_id="candidate_1",
        verified_sources=[],
        supported_varieties=[],
        shared_across_varieties=False,
        verification_summary=(
            "No authoritative source support was found."
        ),
        warnings=[],
        error=None,
    )

    _configure_successful_tools(
        monkeypatch,
        source_result=source_result,
    )

    result = (
        linguistic_analysis_agent
        .run_linguistic_analysis_agent(
            _create_request()
        )
    )

    assert (
        result.status
        == "no_useful_indicators"
    )

    assert result.evidence == []
    assert result.error is None

    assert any(
        "not supported"
        in warning.lower()
        for warning in result.warnings
    )


def test_rejected_score_returns_no_indicators(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Evidence rejected by scoring should not pass."""

    _configure_settings(monkeypatch)

    _configure_successful_tools(
        monkeypatch,
        score_result=_create_score(
            accepted=False,
            reliability=0.10,
        ),
    )

    result = (
        linguistic_analysis_agent
        .run_linguistic_analysis_agent(
            _create_request()
        )
    )

    assert (
        result.status
        == "no_useful_indicators"
    )

    assert result.evidence == []

    assert any(
        "below"
        in limitation.lower()
        for limitation in result.limitations
    )


def test_final_validation_can_reject_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Evidence rejected by the final validator should be removed."""

    _configure_settings(monkeypatch)
    _configure_successful_tools(monkeypatch)

    def reject_all_evidence(
        request,
    ) -> LinguisticEvidenceValidationResult:
        evidence_id = (
            request.evidence[0].evidence_id
        )

        return LinguisticEvidenceValidationResult(
            valid_evidence=[],
            rejected_evidence_ids=[
                evidence_id,
            ],
            rejection_reasons={
                evidence_id: [
                    (
                        "Evidence failed timestamp "
                        "validation."
                    )
                ]
            },
            duplicate_evidence_ids=[],
            warnings=[
                (
                    "No linguistic evidence passed final "
                    "validation."
                )
            ],
        )

    monkeypatch.setattr(
        linguistic_analysis_agent,
        "validate_linguistic_evidence",
        reject_all_evidence,
    )

    result = (
        linguistic_analysis_agent
        .run_linguistic_analysis_agent(
            _create_request()
        )
    )

    assert (
        result.status
        == "no_useful_indicators"
    )

    assert result.evidence == []

    assert any(
        "no linguistic evidence"
        in warning.lower()
        for warning in result.warnings
    )


def test_limited_transcription_produces_limited_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Usable evidence from limited transcript remains limited."""

    _configure_settings(monkeypatch)
    _configure_successful_tools(monkeypatch)

    result = (
        linguistic_analysis_agent
        .run_linguistic_analysis_agent(
            _create_request(
                transcription_status="limited",
                transcription_quality_score=0.70,
            )
        )
    )

    assert result.status == "limited"
    assert len(result.evidence) == 1


def test_high_ambiguity_produces_limited_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """High-ambiguity evidence should receive limited status."""

    _configure_settings(monkeypatch)

    score = _create_score()

    score = score.model_copy(
        update={
            "ambiguity_level": "high",
            "ambiguity_points": 5,
            "ambiguity_reasons": [
                (
                    "The expression is shared across "
                    "multiple varieties."
                )
            ],
        }
    )

    _configure_successful_tools(
        monkeypatch,
        score_result=score,
    )

    result = (
        linguistic_analysis_agent
        .run_linguistic_analysis_agent(
            _create_request()
        )
    )

    assert result.status == "limited"
    assert len(result.evidence) == 1


def test_source_limitations_produce_limited_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    One unsupported candidate should limit the result when
    another candidate still produces accepted evidence.
    """

    _configure_settings(monkeypatch)

    first_candidate = _create_candidate(
        candidate_id="candidate_1"
    )

    second_candidate = _create_candidate(
        candidate_id="candidate_2"
    )

    candidate_result = (
        _create_candidate_result(
            candidates=[
                first_candidate,
                second_candidate,
            ]
        )
    )

    spacy_result = _create_spacy_result(
        candidates=[
            _create_verified_candidate(
                candidate=first_candidate
            ),
            _create_verified_candidate(
                candidate=second_candidate
            ),
        ]
    )

    source_calls = 0

    def source_verification(
        request,
    ) -> SourceVerificationResult:
        nonlocal source_calls

        source_calls += 1

        if source_calls == 1:
            return _create_source_result()

        return SourceVerificationResult(
            status="unverified",
            candidate_id="candidate_2",
            verified_sources=[],
            supported_varieties=[],
            shared_across_varieties=False,
            verification_summary=(
                "No authoritative support."
            ),
            warnings=[],
            error=None,
        )

    _configure_successful_tools(
        monkeypatch,
        candidate_result=candidate_result,
        spacy_result=spacy_result,
    )

    monkeypatch.setattr(
        linguistic_analysis_agent,
        "verify_regional_source_claim",
        source_verification,
    )

    result = (
        linguistic_analysis_agent
        .run_linguistic_analysis_agent(
            _create_request()
        )
    )

    assert result.status == "limited"
    assert len(result.evidence) == 1

    assert result.candidate_count == 2
    assert result.verified_candidate_count == 2
    assert result.rejected_candidate_count == 1


def test_candidate_tool_terminal_failure_is_returned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Terminal Gemini candidate failure should stop Agent 3."""

    _configure_settings(monkeypatch)

    error = create_linguistic_analysis_error(
        component="gemini_linguistic_candidate_tool",
        error_code=(
            LinguisticAnalysisErrorCode
            .AUTHENTICATION_FAILED
        ),
        message="Gemini authentication failed.",
        user_message=(
            "Gemini authentication failed."
        ),
        retryable=False,
    )

    candidate_result = LinguisticCandidateResult(
        status="terminal_failure",
        provider="gemini",
        model_name=GEMINI_MODEL_NAME,
        candidates=[],
        detected_content_context="unknown",
        warnings=[],
        error=error,
    )

    monkeypatch.setattr(
        linguistic_analysis_agent,
        "extract_linguistic_candidates",
        lambda request: candidate_result,
    )

    result = (
        linguistic_analysis_agent
        .run_linguistic_analysis_agent(
            _create_request()
        )
    )

    assert result.status == "terminal_failure"
    assert result.error is not None

    assert (
        result.error.error_code
        == "AUTHENTICATION_FAILED"
    )


def test_retryable_candidate_failure_is_retried_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Temporary Gemini failure should be retried once."""

    _configure_settings(
        monkeypatch,
        maximum_attempts=2,
    )

    temporary_error = (
        create_linguistic_analysis_error(
            component=(
                "gemini_linguistic_candidate_tool"
            ),
            error_code=(
                LinguisticAnalysisErrorCode
                .LINGUISTIC_API_FAILED
            ),
            message="Temporary Gemini failure.",
            user_message=(
                "Gemini failed temporarily."
            ),
            retryable=True,
        )
    )

    retryable_result = (
        LinguisticCandidateResult(
            status="retryable_failure",
            provider="gemini",
            model_name=GEMINI_MODEL_NAME,
            candidates=[],
            detected_content_context="unknown",
            warnings=[],
            error=temporary_error,
        )
    )

    call_count = 0

    def candidate_extraction(
        request,
    ) -> LinguisticCandidateResult:
        nonlocal call_count

        call_count += 1

        if call_count == 1:
            return retryable_result

        return _create_candidate_result()

    monkeypatch.setattr(
        linguistic_analysis_agent,
        "extract_linguistic_candidates",
        candidate_extraction,
    )

    _configure_successful_tools(
        monkeypatch,
    )

    # Restore the retry-aware candidate mock after the helper
    # configured the default tool mocks.
    monkeypatch.setattr(
        linguistic_analysis_agent,
        "extract_linguistic_candidates",
        candidate_extraction,
    )

    result = (
        linguistic_analysis_agent
        .run_linguistic_analysis_agent(
            _create_request()
        )
    )

    assert call_count == 2
    assert result.status == "success"


def test_retry_limit_returns_retryable_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Repeated temporary failures should preserve retryable status."""

    _configure_settings(
        monkeypatch,
        maximum_attempts=2,
    )

    error = create_linguistic_analysis_error(
        component="gemini_linguistic_candidate_tool",
        error_code=(
            LinguisticAnalysisErrorCode
            .LINGUISTIC_API_FAILED
        ),
        message="Temporary Gemini failure.",
        user_message=(
            "Gemini failed temporarily."
        ),
        retryable=True,
    )

    retryable_result = LinguisticCandidateResult(
        status="retryable_failure",
        provider="gemini",
        model_name=GEMINI_MODEL_NAME,
        candidates=[],
        detected_content_context="unknown",
        warnings=[],
        error=error,
    )

    call_count = 0

    def candidate_extraction(
        request,
    ) -> LinguisticCandidateResult:
        nonlocal call_count

        call_count += 1

        return retryable_result

    monkeypatch.setattr(
        linguistic_analysis_agent,
        "extract_linguistic_candidates",
        candidate_extraction,
    )

    result = (
        linguistic_analysis_agent
        .run_linguistic_analysis_agent(
            _create_request()
        )
    )

    assert call_count == 2
    assert result.status == "retryable_failure"
    assert result.error is not None
    assert result.error.retryable is True


def test_spacy_failure_is_returned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """spaCy tool failure should stop Agent 3."""

    _configure_settings(monkeypatch)

    error = create_linguistic_analysis_error(
        component="spacy_evidence_verification_tool",
        error_code=(
            LinguisticAnalysisErrorCode
            .SPACY_MODEL_NOT_FOUND
        ),
        message="spaCy model was not found.",
        user_message=(
            "The English linguistic model is missing."
        ),
        retryable=False,
    )

    spacy_result = SpacyVerificationResult(
        status="terminal_failure",
        model_name=SPACY_MODEL_NAME,
        candidates=[],
        warnings=[],
        error=error,
    )

    _configure_successful_tools(
        monkeypatch,
        spacy_result=spacy_result,
    )

    result = (
        linguistic_analysis_agent
        .run_linguistic_analysis_agent(
            _create_request()
        )
    )

    assert result.status == "terminal_failure"
    assert result.error is not None

    assert (
        result.error.error_code
        == "SPACY_MODEL_NOT_FOUND"
    )


def test_source_failure_skips_candidate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A source-verification failure should not crash Agent 3."""

    _configure_settings(monkeypatch)
    _configure_successful_tools(monkeypatch)

    error = create_linguistic_analysis_error(
        component=(
            "restricted_source_verification_tool"
        ),
        error_code=(
            LinguisticAnalysisErrorCode
            .SOURCE_RETRIEVAL_TIMEOUT
        ),
        message="Source verification timed out.",
        user_message=(
            "Source verification temporarily failed."
        ),
        retryable=True,
    )

    source_result = SourceVerificationResult(
        status="retryable_failure",
        candidate_id="candidate_1",
        verified_sources=[],
        supported_varieties=[],
        shared_across_varieties=False,
        verification_summary=None,
        warnings=[],
        error=error,
    )

    monkeypatch.setattr(
        linguistic_analysis_agent,
        "verify_regional_source_claim",
        lambda request: source_result,
    )

    result = (
        linguistic_analysis_agent
        .run_linguistic_analysis_agent(
            _create_request()
        )
    )

    assert (
        result.status
        == "no_useful_indicators"
    )

    assert result.evidence == []
    assert result.error is None

    assert any(
        "temporarily failed"
        in warning.lower()
        for warning in result.warnings
    )


def test_only_english_segments_are_sent_to_tools(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Agent 3 should process only Agent 2-selected segments."""

    _configure_settings(monkeypatch)

    english_segment = _create_segment(
        segment_id="segment_1",
        start_seconds=10.0,
    )

    excluded_segment = _create_segment(
        segment_id="segment_2",
        start_seconds=20.0,
    )

    captured_segment_ids: list[str] = []

    def candidate_extraction(
        request,
    ) -> LinguisticCandidateResult:
        captured_segment_ids.extend(
            segment.segment_id
            for segment in request.segments
        )

        return _create_candidate_result()

    _configure_successful_tools(monkeypatch)

    monkeypatch.setattr(
        linguistic_analysis_agent,
        "extract_linguistic_candidates",
        candidate_extraction,
    )

    request = _create_request(
        segments=[
            english_segment,
            excluded_segment,
        ],
        english_segment_ids=[
            "segment_1",
        ],
    )

    result = (
        linguistic_analysis_agent
        .run_linguistic_analysis_agent(
            request
        )
    )

    assert result.status == "success"

    assert captured_segment_ids == [
        "segment_1",
    ]

    assert result.analyzed_segment_ids == [
        "segment_1",
    ]


def test_invalid_request_returns_terminal_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Invalid Agent 3 input should return a controlled failure."""

    _configure_settings(monkeypatch)

    request_data = _create_request().model_dump()

    request_data[
        "transcription_quality_score"
    ] = 2.0

    result = (
        linguistic_analysis_agent
        .run_linguistic_analysis_agent(
            request_data
        )
    )

    assert result.status == "terminal_failure"
    assert result.error is not None

    assert (
        result.error.error_code
        == "INVALID_REQUEST"
    )

    assert result.error.retryable is False