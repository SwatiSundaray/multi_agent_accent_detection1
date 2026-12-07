import logging
from collections.abc import Callable
from typing import TypeVar

from pydantic import ValidationError

from config.settings import get_settings
from models.error_models import (
    LinguisticAnalysisError,
    LinguisticAnalysisErrorCode,
    create_linguistic_analysis_error,
)
from models.linguistic_models import (
    EvidenceScore,
    EvidenceScoringRequest,
    LinguisticAnalysisRequest,
    LinguisticAnalysisResult,
    LinguisticCandidate,
    LinguisticCandidateDiagnostic,
    LinguisticCandidateRequest,
    LinguisticEvidence,
    LinguisticEvidenceValidationRequest,
    SourceVerificationRequest,
    SourceVerificationResult,
    SpacyVerificationRequest,
    VerifiedLinguisticCandidate,
)
from models.transcription_models import (
    TranscriptSegment,
)
from tools.linguistic.evidence_scoring_tool import (
    score_linguistic_evidence,
)
from tools.linguistic.gemini_candidate_tool import (
    extract_linguistic_candidates,
)
from tools.linguistic.linguistic_evidence_validation_tool import (
    validate_linguistic_evidence,
)
from tools.linguistic.restricted_source_verification_tool import (
    verify_regional_source_claim,
)
from tools.linguistic.spacy_evidence_verification_tool import (
    verify_linguistic_evidence,
)


logger = logging.getLogger(__name__)


COMPONENT_NAME = "linguistic_analysis_agent"

ToolResultType = TypeVar("ToolResultType")


def _merge_unique_messages(
    *message_groups: list[str],
) -> list[str]:
    """Combine message lists without duplicate entries."""

    return list(
        dict.fromkeys(
            message.strip()
            for group in message_groups
            for message in group
            if message.strip()
        )
    )


def _create_failure_result(
    *,
    request_id: str,
    error: LinguisticAnalysisError,
) -> LinguisticAnalysisResult:
    """Create a failed Agent 3 result."""

    status = (
        "retryable_failure"
        if error.retryable
        else "terminal_failure"
    )

    return LinguisticAnalysisResult(
        status=status,
        request_id=request_id,
        candidate_diagnostics=[],
        evidence=[],
        overall_quality=0.0,
        content_context="unknown",
        analyzed_segment_ids=[],
        candidate_count=0,
        verified_candidate_count=0,
        rejected_candidate_count=0,
        warnings=[],
        limitations=[],
        error=error,
    )


def _create_unexpected_failure(
    *,
    request_id: str,
    message: str,
) -> LinguisticAnalysisResult:
    """Create a controlled unexpected Agent 3 failure."""

    error = create_linguistic_analysis_error(
        component=COMPONENT_NAME,
        error_code=(
            LinguisticAnalysisErrorCode
            .UNEXPECTED_LINGUISTIC_ERROR
        ),
        message=message,
        user_message=(
            "Linguistic analysis could not be completed "
            "because of an unexpected error."
        ),
        retryable=False,
    )

    return _create_failure_result(
        request_id=request_id,
        error=error,
    )


def _run_with_retries(
    *,
    operation_name: str,
    operation: Callable[[], ToolResultType],
    maximum_attempts: int,
) -> ToolResultType:
    """Run an operation with controlled retry handling."""

    last_result: ToolResultType | None = None

    completed_statuses = {
        "success",
        "verified",
        "partially_verified",
        "unverified",
        "contradicted",
    }

    for attempt in range(
        1,
        maximum_attempts + 1,
    ):
        logger.info(
            "%s attempt %s of %s",
            operation_name,
            attempt,
            maximum_attempts,
        )

        result = operation()
        last_result = result

        status = getattr(
            result,
            "status",
            None,
        )

        if status in completed_statuses:
            return result

        error = getattr(
            result,
            "error",
            None,
        )

        retryable = bool(
            error is not None
            and error.retryable
        )

        if not retryable:
            return result

        if attempt >= maximum_attempts:
            logger.warning(
                "%s reached its retry limit",
                operation_name,
            )

            return result

        logger.warning(
            "%s failed temporarily and will be retried",
            operation_name,
        )

    if last_result is None:
        raise RuntimeError(
            f"{operation_name} produced no result."
        )

    return last_result


def _select_eligible_segments(
    request: LinguisticAnalysisRequest,
) -> list[TranscriptSegment]:
    """Select Agent 2 segments approved for English analysis."""

    eligible_ids = set(
        request.english_segment_ids
    )

    return [
        segment
        for segment in request.segments
        if segment.segment_id in eligible_ids
    ]


def _source_result_is_usable(
    result: SourceVerificationResult,
) -> bool:
    """Return whether source verification supports scoring."""

    return bool(
        result.status
        in {
            "verified",
            "partially_verified",
        }
        and result.verified_sources
        and result.supported_varieties
    )


def _calculate_overall_quality(
    *,
    evidence: list[LinguisticEvidence],
    transcription_quality_score: float,
) -> float:
    """
    Calculate linguistic-evidence usability.

    This is not an accent probability.
    """

    if not evidence:
        return 0.0

    average_reliability = (
        sum(
            item.reliability
            for item in evidence
        )
        / len(evidence)
    )

    quality = (
        average_reliability * 0.70
        + transcription_quality_score * 0.30
    )

    return round(
        max(
            0.0,
            min(
                1.0,
                quality,
            ),
        ),
        4,
    )


def _build_evidence(
    *,
    verified_candidate: VerifiedLinguisticCandidate,
    source_result: SourceVerificationResult,
    score: EvidenceScore,
    content_context: str,
    evidence_index: int,
) -> LinguisticEvidence | None:
    """Build one timestamped linguistic evidence record."""

    if (
        not score.accepted
        or not verified_candidate.occurrences
        or not source_result.verified_sources
        or not source_result.supported_varieties
    ):
        return None

    candidate = verified_candidate.candidate

    referenced_occurrences = [
        occurrence
        for occurrence
        in verified_candidate.occurrences
        if (
            occurrence.segment_id
            == candidate.segment_id
        )
    ]

    if not referenced_occurrences:
        return None

    first_occurrence = (
        referenced_occurrences[0]
    )

    return LinguisticEvidence(
        evidence_id=(
            f"linguistic_evidence_{evidence_index}"
        ),
        evidence_type=(
            candidate.evidence_type
        ),
        observation=candidate.observation,
        transcript_text=(
            first_occurrence.matched_text
        ),
        segment_id=(
            first_occurrence.segment_id
        ),
        start_seconds=(
            first_occurrence.start_seconds
        ),
        end_seconds=(
            first_occurrence.end_seconds
        ),
        supported_varieties=list(
            dict.fromkeys(
                source_result
                .supported_varieties
            )
        ),
        sources=list(
            source_result.verified_sources
        ),
        reliability=(
            score.final_reliability
        ),
        ambiguity_level=(
            score.ambiguity_level
        ),
        ambiguity_reasons=list(
            score.ambiguity_reasons
        ),
        occurrence_count=max(
            1,
            verified_candidate
            .independent_occurrence_count,
        ),
        content_context=content_context,
        possible_transcription_error=(
            candidate
            .possible_transcription_error
        ),
        is_quoted_or_scripted=(
            candidate.is_quoted_or_scripted
        ),
    )


def _create_initial_diagnostic(
    candidate: LinguisticCandidate,
) -> LinguisticCandidateDiagnostic:
    """Create an unprocessed candidate diagnostic."""

    rejection_reasons: list[str] = []

    if candidate.is_generic_expression:
        rejection_reasons.append(
            "The candidate was identified as generic "
            "English with little regional diagnostic value."
        )

    return LinguisticCandidateDiagnostic(
        candidate_id=candidate.candidate_id,
        evidence_type=candidate.evidence_type,
        transcript_text=candidate.transcript_text,
        segment_id=candidate.segment_id,
        suggested_varieties=list(
            candidate.suggested_varieties
        ),
        spacy_verified=False,
        source_status=None,
        verified_source_count=0,
        supported_varieties=[],
        reliability=None,
        ambiguity_level=None,
        accepted=False,
        rejection_reasons=(
            rejection_reasons
        ),
    )


def _replace_diagnostic(
    *,
    diagnostics: list[
        LinguisticCandidateDiagnostic
    ],
    updated: LinguisticCandidateDiagnostic,
) -> None:
    """Replace one candidate diagnostic in place."""

    for index, diagnostic in enumerate(
        diagnostics
    ):
        if (
            diagnostic.candidate_id
            == updated.candidate_id
        ):
            diagnostics[index] = updated
            return

    diagnostics.append(updated)


def _spacy_diagnostic(
    verified_candidate: VerifiedLinguisticCandidate,
) -> LinguisticCandidateDiagnostic:
    """Create a transcript-verification diagnostic."""

    candidate = verified_candidate.candidate

    rejection_reasons: list[str] = []

    if not verified_candidate.verified:
        rejection_reasons.append(
            verified_candidate.rejection_reason
            or (
                "The candidate could not be verified "
                "against the timestamped transcript."
            )
        )

    return LinguisticCandidateDiagnostic(
        candidate_id=candidate.candidate_id,
        evidence_type=candidate.evidence_type,
        transcript_text=candidate.transcript_text,
        segment_id=candidate.segment_id,
        suggested_varieties=list(
            candidate.suggested_varieties
        ),
        spacy_verified=(
            verified_candidate.verified
        ),
        source_status=None,
        verified_source_count=0,
        supported_varieties=[],
        reliability=None,
        ambiguity_level=None,
        accepted=False,
        rejection_reasons=(
            rejection_reasons
        ),
    )


def _source_failure_diagnostic(
    *,
    verified_candidate: VerifiedLinguisticCandidate,
    source_result: SourceVerificationResult,
) -> LinguisticCandidateDiagnostic:
    """Create a diagnostic for source failure or rejection."""

    candidate = verified_candidate.candidate

    rejection_reasons: list[str] = []

    if source_result.error is not None:
        rejection_reasons.append(
            source_result.error.user_message
        )

    if source_result.verification_summary:
        rejection_reasons.append(
            source_result.verification_summary
        )

    if not rejection_reasons:
       rejection_reasons.append(
        "No authoritative source verified the "
        "proposed regional association."
    )

    return LinguisticCandidateDiagnostic(
        candidate_id=candidate.candidate_id,
        evidence_type=candidate.evidence_type,
        transcript_text=candidate.transcript_text,
        segment_id=candidate.segment_id,
        suggested_varieties=list(
            candidate.suggested_varieties
        ),
        spacy_verified=True,
        source_status=source_result.status,
        verified_source_count=0,
        supported_varieties=[],
        reliability=None,
        ambiguity_level=None,
        accepted=False,
        rejection_reasons=(
            _merge_unique_messages(
                rejection_reasons
            )
        ),
    )


def _scored_diagnostic(
    *,
    verified_candidate: VerifiedLinguisticCandidate,
    source_result: SourceVerificationResult,
    score: EvidenceScore,
    accepted: bool,
    extra_rejection_reasons: (
        list[str] | None
    ) = None,
) -> LinguisticCandidateDiagnostic:
    """Create a scored candidate diagnostic."""

    candidate = verified_candidate.candidate

    rejection_reasons = (
        []
        if accepted
        else _merge_unique_messages(
            score.rejection_reasons,
            extra_rejection_reasons or [],
        )
    )

    return LinguisticCandidateDiagnostic(
        candidate_id=candidate.candidate_id,
        evidence_type=candidate.evidence_type,
        transcript_text=candidate.transcript_text,
        segment_id=candidate.segment_id,
        suggested_varieties=list(
            candidate.suggested_varieties
        ),
        spacy_verified=True,
        source_status=source_result.status,
        verified_source_count=len(
            source_result.verified_sources
        ),
        supported_varieties=list(
            source_result.supported_varieties
        ),
        reliability=score.final_reliability,
        ambiguity_level=score.ambiguity_level,
        accepted=accepted,
        rejection_reasons=(
            rejection_reasons
        ),
    )


def _determine_success_status(
    *,
    evidence: list[LinguisticEvidence],
    transcription_status: str,
    content_context: str,
    source_retry_exhausted: bool,
) -> str:
    """Determine final controlled Agent 3 status."""

    if not evidence:
        if source_retry_exhausted:
            return "limited"

        return "no_useful_indicators"

    has_only_weak_evidence = all(
        item.reliability < 0.30
        for item in evidence
    )

    has_high_ambiguity = any(
        item.ambiguity_level == "high"
        for item in evidence
    )

    if (
        transcription_status == "limited"
        or content_context
        in {
            "read_speech",
            "scripted_dialogue",
            "unknown",
        }
        or source_retry_exhausted
        or has_only_weak_evidence
        or has_high_ambiguity
    ):
        return "limited"

    return "success"


def run_linguistic_analysis_agent(
    request: LinguisticAnalysisRequest,
) -> LinguisticAnalysisResult:
    """
    Run the complete Linguistic Analysis Agent.

    Gemini extracts candidates. Generic candidates are retained
    in diagnostics but excluded from source research. spaCy
    confirms transcript quotations and timestamps. Authoritative
    sources verify regional associations. Scoring and final
    validation remain deterministic.

    Agent 3 does not make the final accent prediction.
    """

    logger.info(
        "Linguistic Analysis Agent started"
    )

    settings = get_settings()

    try:
        validated_request = (
            LinguisticAnalysisRequest
            .model_validate(request)
        )

    except ValidationError as exc:
        request_id = getattr(
            request,
            "request_id",
            "unknown_request",
        )

        error = create_linguistic_analysis_error(
            component=COMPONENT_NAME,
            error_code=(
                LinguisticAnalysisErrorCode
                .INVALID_REQUEST
            ),
            message=(
                "The Linguistic Analysis Agent request "
                f"failed Pydantic validation: {exc}"
            ),
            user_message=(
                "The linguistic-analysis request is invalid."
            ),
            retryable=False,
        )

        return _create_failure_result(
            request_id=request_id,
            error=error,
        )

    request_id = validated_request.request_id

    eligible_segments = _select_eligible_segments(
        validated_request
    )

    if not eligible_segments:
        return LinguisticAnalysisResult(
            status="insufficient_evidence",
            request_id=request_id,
            candidate_diagnostics=[],
            evidence=[],
            overall_quality=0.0,
            content_context=(
                validated_request.content_context
            ),
            analyzed_segment_ids=[],
            candidate_count=0,
            verified_candidate_count=0,
            rejected_candidate_count=0,
            warnings=[
                (
                    "No eligible English transcript "
                    "segments were available."
                )
            ],
            limitations=[
                (
                    "Linguistic analysis requires usable "
                    "English transcript segments."
                )
            ],
            error=None,
        )

    try:
        candidate_result = _run_with_retries(
            operation_name=(
                "gemini_linguistic_candidate_extraction"
            ),
            maximum_attempts=(
                settings
                .maximum_linguistic_analysis_attempts
            ),
            operation=lambda: (
                extract_linguistic_candidates(
                    LinguisticCandidateRequest(
                        request_id=request_id,
                        segments=eligible_segments,
                        content_context=(
                            validated_request
                            .content_context
                        ),
                        maximum_candidates=(
                            settings
                            .maximum_linguistic_candidates
                        ),
                    )
                )
            ),
        )

        if candidate_result.status != "success":
            if candidate_result.error is None:
                return _create_unexpected_failure(
                    request_id=request_id,
                    message=(
                        "The Gemini candidate tool returned "
                        "a failed status without an error."
                    ),
                )

            return _create_failure_result(
                request_id=request_id,
                error=candidate_result.error,
            )

        effective_content_context = (
            validated_request.content_context
        )

        if effective_content_context == "unknown":
            effective_content_context = (
                candidate_result
                .detected_content_context
            )

        if not candidate_result.candidates:
            return LinguisticAnalysisResult(
                status="no_useful_indicators",
                request_id=request_id,
                candidate_diagnostics=[],
                evidence=[],
                overall_quality=0.0,
                content_context=(
                    effective_content_context
                ),
                analyzed_segment_ids=[
                    segment.segment_id
                    for segment in eligible_segments
                ],
                candidate_count=0,
                verified_candidate_count=0,
                rejected_candidate_count=0,
                warnings=_merge_unique_messages(
                    candidate_result.warnings,
                ),
                limitations=[
                    (
                        "Gemini did not identify useful "
                        "linguistic candidates."
                    ),
                    (
                        "Absence of linguistic indicators "
                        "does not exclude any accent or "
                        "English variety."
                    ),
                ],
                error=None,
            )

        diagnostics = [
            _create_initial_diagnostic(
                candidate
            )
            for candidate
            in candidate_result.candidates
        ]

        generic_candidates = [
            candidate
            for candidate
            in candidate_result.candidates
            if candidate.is_generic_expression
        ]

        research_candidates = [
            candidate
            for candidate
            in candidate_result.candidates
            if not candidate.is_generic_expression
        ]

        if not research_candidates:
            return LinguisticAnalysisResult(
                status="no_useful_indicators",
                request_id=request_id,
                candidate_diagnostics=(
                    diagnostics
                ),
                evidence=[],
                overall_quality=0.0,
                content_context=(
                    effective_content_context
                ),
                analyzed_segment_ids=[
                    segment.segment_id
                    for segment in eligible_segments
                ],
                candidate_count=len(
                    candidate_result.candidates
                ),
                verified_candidate_count=0,
                rejected_candidate_count=len(
                    candidate_result.candidates
                ),
                warnings=_merge_unique_messages(
                    candidate_result.warnings,
                ),
                limitations=[
                    (
                        "All extracted candidates were "
                        "identified as generic English "
                        "with little regional diagnostic "
                        "value."
                    ),
                    (
                        "Absence of linguistic evidence "
                        "does not exclude any accent or "
                        "English variety."
                    ),
                ],
                error=None,
            )

        spacy_result = verify_linguistic_evidence(
            SpacyVerificationRequest(
                candidates=research_candidates,
                segments=eligible_segments,
            )
        )

        if spacy_result.status != "success":
            if spacy_result.error is None:
                return _create_unexpected_failure(
                    request_id=request_id,
                    message=(
                        "The spaCy verification tool "
                        "returned a failed status without "
                        "an error."
                    ),
                )

            return _create_failure_result(
                request_id=request_id,
                error=spacy_result.error,
            )

        for verified_item in (
            spacy_result.candidates
        ):
            _replace_diagnostic(
                diagnostics=diagnostics,
                updated=_spacy_diagnostic(
                    verified_item
                ),
            )

        verified_candidates = [
            candidate
            for candidate
            in spacy_result.candidates
            if candidate.verified
        ]

        verified_candidate_count = len(
            verified_candidates
        )

        if not verified_candidates:
            return LinguisticAnalysisResult(
                status="no_useful_indicators",
                request_id=request_id,
                candidate_diagnostics=(
                    diagnostics
                ),
                evidence=[],
                overall_quality=0.0,
                content_context=(
                    effective_content_context
                ),
                analyzed_segment_ids=[
                    segment.segment_id
                    for segment in eligible_segments
                ],
                candidate_count=len(
                    candidate_result.candidates
                ),
                verified_candidate_count=0,
                rejected_candidate_count=len(
                    candidate_result.candidates
                ),
                warnings=_merge_unique_messages(
                    candidate_result.warnings,
                    spacy_result.warnings,
                ),
                limitations=[
                    (
                        "No non-generic Gemini candidate "
                        "could be verified against the "
                        "timestamped transcript."
                    )
                ],
                error=None,
            )

        evidence_items: list[
            LinguisticEvidence
        ] = []

        scoring_rejections: list[str] = []
        source_warnings: list[str] = []

        source_retry_exhausted = False

        for verified_candidate in (
            verified_candidates
        ):
            candidate = (
                verified_candidate.candidate
            )

            source_request = (
                SourceVerificationRequest(
                    candidate_id=(
                        candidate.candidate_id
                    ),
                    candidate_text=(
                        candidate.transcript_text
                    ),
                    evidence_type=(
                        candidate.evidence_type
                    ),
                    suggested_varieties=(
                        candidate.suggested_varieties
                    ),
                )
            )

            source_result = _run_with_retries(
                operation_name=(
                    "restricted_source_verification_"
                    f"{candidate.candidate_id}"
                ),
                maximum_attempts=(
                    settings
                    .maximum_linguistic_analysis_attempts
                ),
                operation=(
                    lambda source_request=source_request: (
                        verify_regional_source_claim(
                            source_request
                        )
                    )
                ),
            )

            source_warnings.extend(
                source_result.warnings
            )

            if source_result.status in {
                "retryable_failure",
                "terminal_failure",
            }:
                if (
                    source_result.status
                    == "retryable_failure"
                ):
                    source_retry_exhausted = True

                if source_result.error is not None:
                    source_warnings.append(
                        source_result
                        .error
                        .user_message
                    )

                _replace_diagnostic(
                    diagnostics=diagnostics,
                    updated=(
                        _source_failure_diagnostic(
                            verified_candidate=(
                                verified_candidate
                            ),
                            source_result=(
                                source_result
                            ),
                        )
                    ),
                )

                continue

            if not _source_result_is_usable(
                source_result
            ):
                source_warnings.append(
                    "The proposed regional association "
                    f"for "
                    f"'{candidate.transcript_text}' was "
                    "not supported by an approved source."
                )

                _replace_diagnostic(
                    diagnostics=diagnostics,
                    updated=(
                        _source_failure_diagnostic(
                            verified_candidate=(
                                verified_candidate
                            ),
                            source_result=(
                                source_result
                            ),
                        )
                    ),
                )

                continue

            score = score_linguistic_evidence(
                EvidenceScoringRequest(
                    candidate=verified_candidate,
                    source_verification=(
                        source_result
                    ),
                    transcription_status=(
                        validated_request
                        .transcription_status
                    ),
                    transcription_quality_score=(
                        validated_request
                        .transcription_quality_score
                    ),
                    content_context=(
                        effective_content_context
                    ),
                    maximum_reliability=(
                        settings
                        .maximum_runtime_evidence_reliability
                    ),
                )
            )

            if not score.accepted:
                scoring_rejections.extend(
                    score.rejection_reasons
                )

                _replace_diagnostic(
                    diagnostics=diagnostics,
                    updated=_scored_diagnostic(
                        verified_candidate=(
                            verified_candidate
                        ),
                        source_result=source_result,
                        score=score,
                        accepted=False,
                    ),
                )

                continue

            evidence = _build_evidence(
                verified_candidate=(
                    verified_candidate
                ),
                source_result=source_result,
                score=score,
                content_context=(
                    effective_content_context
                ),
                evidence_index=(
                    len(evidence_items) + 1
                ),
            )

            if evidence is None:
                _replace_diagnostic(
                    diagnostics=diagnostics,
                    updated=_scored_diagnostic(
                        verified_candidate=(
                            verified_candidate
                        ),
                        source_result=source_result,
                        score=score,
                        accepted=False,
                        extra_rejection_reasons=[
                            (
                                "The scored candidate "
                                "could not be converted "
                                "into timestamped evidence."
                            )
                        ],
                    ),
                )

                continue

            evidence_items.append(
                evidence
            )

            _replace_diagnostic(
                diagnostics=diagnostics,
                updated=_scored_diagnostic(
                    verified_candidate=(
                        verified_candidate
                    ),
                    source_result=source_result,
                    score=score,
                    accepted=True,
                ),
            )

        validation_result = (
            validate_linguistic_evidence(
                LinguisticEvidenceValidationRequest(
                    evidence=evidence_items,
                    segments=eligible_segments,
                    minimum_reliability=(
                        settings
                        .minimum_linguistic_reliability
                    ),
                    maximum_runtime_reliability=(
                        settings
                        .maximum_runtime_evidence_reliability
                    ),
                )
            )
        )

        valid_evidence = (
            validation_result.valid_evidence
        )

        valid_evidence_ids = {
            evidence.evidence_id
            for evidence in valid_evidence
        }

        for evidence_item in evidence_items:
            if (
                evidence_item.evidence_id
                in valid_evidence_ids
            ):
                continue

            candidate_index = (
                int(
                    evidence_item.evidence_id
                    .rsplit("_", maxsplit=1)[-1]
                )
                - 1
            )

            if (
                candidate_index < 0
                or candidate_index
                >= len(evidence_items)
            ):
                continue

            candidate_id = None

            for diagnostic in diagnostics:
                if (
                    diagnostic.accepted
                    and diagnostic.transcript_text
                    == evidence_item.transcript_text
                    and diagnostic.segment_id
                    == evidence_item.segment_id
                ):
                    candidate_id = (
                        diagnostic.candidate_id
                    )
                    break

            if candidate_id is None:
                continue

            rejection_reasons = (
                validation_result
                .rejection_reasons
                .get(
                    evidence_item.evidence_id,
                    [
                        (
                            "The candidate failed final "
                            "evidence validation."
                        )
                    ],
                )
            )

            for diagnostic in diagnostics:
                if (
                    diagnostic.candidate_id
                    == candidate_id
                ):
                    diagnostic.accepted = False
                    diagnostic.rejection_reasons = (
                        _merge_unique_messages(
                            rejection_reasons
                        )
                    )
                    break

        accepted_diagnostic_count = sum(
            1
            for diagnostic in diagnostics
            if diagnostic.accepted
        )

        if (
            accepted_diagnostic_count
            != len(valid_evidence)
        ):
            for diagnostic in diagnostics:
                diagnostic.accepted = False

            accepted_text_and_segment = {
                (
                    evidence.transcript_text,
                    evidence.segment_id,
                )
                for evidence in valid_evidence
            }

            for diagnostic in diagnostics:
                if (
                    (
                        diagnostic.transcript_text,
                        diagnostic.segment_id,
                    )
                    in accepted_text_and_segment
                ):
                    diagnostic.accepted = True
                    diagnostic.rejection_reasons = []

        final_status = _determine_success_status(
            evidence=valid_evidence,
            transcription_status=(
                validated_request
                .transcription_status
            ),
            content_context=(
                effective_content_context
            ),
            source_retry_exhausted=(
                source_retry_exhausted
            ),
        )

        warnings = _merge_unique_messages(
            validated_request
            .transcription_warnings,
            candidate_result.warnings,
            spacy_result.warnings,
            source_warnings,
            validation_result.warnings,
        )

        limitations = _merge_unique_messages(
            validated_request
            .transcription_limitations,
            scoring_rejections,
        )

        if effective_content_context in {
            "read_speech",
            "scripted_dialogue",
        }:
            limitations.append(
                "The recording contains prepared language. "
                "Vocabulary and grammar may reflect the "
                "script rather than independent word choice."
            )

        if source_retry_exhausted:
            limitations.append(
                "Authoritative source verification could "
                "not be completed for one or more "
                "transcript-verified candidates after the "
                "configured retry attempts."
            )

        if final_status == "no_useful_indicators":
            limitations.append(
                "No source-supported linguistic evidence "
                "passed the configured reliability and "
                "validation requirements."
            )

            limitations.append(
                "Absence of linguistic evidence does not "
                "exclude any accent or English variety."
            )

        if (
            final_status == "limited"
            and not valid_evidence
        ):
            limitations.append(
                "No evidence was accepted because "
                "authoritative source verification did "
                "not complete successfully."
            )

        rejected_candidate_count = (
            len(candidate_result.candidates)
            - len(valid_evidence)
        )

        result = LinguisticAnalysisResult(
            status=final_status,
            request_id=request_id,
            candidate_diagnostics=(
                diagnostics
            ),
            evidence=valid_evidence,
            overall_quality=(
                _calculate_overall_quality(
                    evidence=valid_evidence,
                    transcription_quality_score=(
                        validated_request
                        .transcription_quality_score
                    ),
                )
            ),
            content_context=(
                effective_content_context
            ),
            analyzed_segment_ids=[
                segment.segment_id
                for segment in eligible_segments
            ],
            candidate_count=len(
                candidate_result.candidates
            ),
            verified_candidate_count=(
                verified_candidate_count
            ),
            rejected_candidate_count=(
                rejected_candidate_count
            ),
            warnings=warnings,
            limitations=_merge_unique_messages(
                limitations
            ),
            error=None,
        )

        logger.info(
            "Linguistic Analysis Agent completed with "
            "status=%s, candidates=%s, evidence=%s",
            result.status,
            result.candidate_count,
            len(result.evidence),
        )

        return result

    except ValidationError as exc:
        return _create_unexpected_failure(
            request_id=request_id,
            message=(
                "Agent 3 produced an invalid structured "
                f"result: {exc}"
            ),
        )

    except Exception as exc:
        logger.exception(
            "Unexpected Linguistic Analysis Agent failure"
        )

        return _create_unexpected_failure(
            request_id=request_id,
            message=(
                "Unexpected Linguistic Analysis Agent "
                f"failure: {exc}"
            ),
        )