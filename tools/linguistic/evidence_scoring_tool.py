import logging
from statistics import mean
from typing import Final

from pydantic import ValidationError

from config.settings import get_settings
from models.linguistic_models import (
    AmbiguityLevel,
    EvidenceScore,
    EvidenceScoringRequest,
)


logger = logging.getLogger(__name__)


COMPONENT_NAME: Final[str] = (
    "linguistic_evidence_scoring_tool"
)


CONTEXT_SCORE_SETTING_NAMES: Final[
    dict[str, str]
] = {
    "spontaneous": (
        "spontaneous_context_multiplier"
    ),
    "interview": (
        "interview_context_multiplier"
    ),
    "read_speech": (
        "read_speech_context_multiplier"
    ),
    "scripted_dialogue": (
        "scripted_dialogue_context_multiplier"
    ),
    "unknown": (
        "unknown_context_multiplier"
    ),
}


def _clamp_score(
    value: float,
) -> float:
    """Clamp and round a score to the interval 0–1."""

    return round(
        max(
            0.0,
            min(
                1.0,
                value,
            ),
        ),
        4,
    )


def _calculate_source_authority_score(
    request: EvidenceScoringRequest,
) -> float:
    """
    Calculate authority from accepted source records.

    The mean is used so that adding a weaker source cannot
    artificially inflate the score.
    """

    sources = (
        request
        .source_verification
        .verified_sources
    )

    if not sources:
        return 0.0

    return _clamp_score(
        mean(
            source.authority_score
            for source in sources
        )
    )


def _calculate_regional_specificity_score(
    request: EvidenceScoringRequest,
) -> float:
    """
    Score how specifically the evidence supports varieties.

    Runtime verification does not prove exclusivity. Fewer
    supported varieties receive a higher specificity score.
    """

    supported_varieties = list(
        dict.fromkeys(
            variety.strip()
            for variety in (
                request
                .source_verification
                .supported_varieties
            )
            if variety.strip()
        )
    )

    variety_count = len(
        supported_varieties
    )

    if variety_count == 0:
        return 0.0

    if (
        variety_count == 1
        and not request
        .source_verification
        .shared_across_varieties
    ):
        return 1.0

    if variety_count == 1:
        return 0.75

    if variety_count == 2:
        return 0.75

    if variety_count == 3:
        return 0.55

    return 0.30


def _calculate_repetition_score(
    request: EvidenceScoringRequest,
) -> float:
    """
    Score independent occurrences.

    Replayed or duplicate occurrences are excluded by the
    spaCy verification tool.
    """

    occurrence_count = (
        request
        .candidate
        .independent_occurrence_count
    )

    if occurrence_count <= 0:
        return 0.0

    return _clamp_score(
        occurrence_count / 3.0
    )


def _calculate_transcript_support_score(
    request: EvidenceScoringRequest,
) -> float:
    """
    Score transcript support using verification evidence.

    Exact timestamped occurrences provide the strongest
    support. A possible transcription error is penalized.
    """

    candidate = request.candidate

    if (
        not candidate.verified
        or not candidate.occurrences
    ):
        return 0.0

    valid_timestamp_count = sum(
        1
        for occurrence in candidate.occurrences
        if (
            occurrence.start_seconds >= 0
            and occurrence.end_seconds
            > occurrence.start_seconds
        )
    )

    timestamp_coverage = (
        valid_timestamp_count
        / len(candidate.occurrences)
    )

    if (
        candidate.candidate
        .evidence_type
        == "grammar"
    ):
        structure_factor = (
            1.0
            if candidate.structure_confirmed
            else 0.60
        )
    else:
        structure_factor = 1.0

    transcription_factor = (
        0.60
        if candidate.candidate
        .possible_transcription_error
        else 1.0
    )

    return _clamp_score(
        timestamp_coverage
        * structure_factor
        * transcription_factor
    )


def _calculate_context_fit_score(
    request: EvidenceScoringRequest,
) -> float:
    """Return the configured content-context score."""

    settings = get_settings()

    setting_name = (
        CONTEXT_SCORE_SETTING_NAMES[
            request.content_context
        ]
    )

    return _clamp_score(
        float(
            getattr(
                settings,
                setting_name,
            )
        )
    )


def _calculate_raw_reliability(
    *,
    source_authority_score: float,
    regional_specificity_score: float,
    repetition_score: float,
    transcript_support_score: float,
    context_fit_score: float,
) -> float:
    """Calculate weighted reliability before penalties."""

    reliability = (
        source_authority_score * 0.30
        + regional_specificity_score * 0.25
        + repetition_score * 0.20
        + transcript_support_score * 0.15
        + context_fit_score * 0.10
    )

    return _clamp_score(
        reliability
    )


def _apply_reliability_adjustments(
    *,
    request: EvidenceScoringRequest,
    raw_reliability: float,
) -> float:
    """Apply deterministic evidence penalties and caps."""

    reliability = raw_reliability

    candidate = request.candidate
    source_result = (
        request.source_verification
    )

    if request.transcription_status == "limited":
        reliability *= 0.85

    if request.transcription_quality_score < 0.80:
        reliability *= max(
            0.60,
            request.transcription_quality_score,
        )

    if (
        candidate.candidate
        .possible_transcription_error
    ):
        reliability *= 0.60

    if (
        candidate.candidate
        .is_quoted_or_scripted
    ):
        reliability *= 0.70

    if (
        candidate.candidate
        .is_generic_expression
    ):
        reliability *= 0.40

    if (
        source_result
        .shared_across_varieties
    ):
        reliability *= 0.85

    if (
        candidate
        .independent_occurrence_count
        == 1
    ):
        reliability *= 0.80

    if (
        source_result.status
        == "partially_verified"
    ):
        reliability *= 0.80

    if source_result.status not in {
        "verified",
        "partially_verified",
    }:
        reliability = 0.0

    reliability = min(
        reliability,
        request.maximum_reliability,
    )

    return _clamp_score(
        reliability
    )


def _calculate_ambiguity(
    request: EvidenceScoringRequest,
) -> tuple[
    int,
    AmbiguityLevel,
    list[str],
]:
    """Calculate ambiguity points, level, and reasons."""

    candidate = request.candidate
    source_result = (
        request.source_verification
    )

    points = 0
    reasons: list[str] = []

    variety_count = len(
        set(
            source_result
            .supported_varieties
        )
    )

    if (
        source_result
        .shared_across_varieties
    ):
        points += 1
        reasons.append(
            "The indicator is shared across multiple "
            "English varieties."
        )

    if variety_count >= 3:
        points += 1
        reasons.append(
            "The source evidence associates the indicator "
            "with three or more varieties."
        )

    if (
        candidate
        .independent_occurrence_count
        <= 1
    ):
        points += 1
        reasons.append(
            "The indicator has only one independent "
            "occurrence."
        )

    if request.transcription_status == "limited":
        points += 1
        reasons.append(
            "The transcription has documented "
            "limitations."
        )

    if request.transcription_quality_score < 0.80:
        points += 1
        reasons.append(
            "Transcript usability is below the preferred "
            "quality threshold."
        )

    if (
        candidate.candidate
        .possible_transcription_error
    ):
        points += 2
        reasons.append(
            "The candidate may result from a "
            "transcription error."
        )

    if (
        candidate.candidate
        .is_quoted_or_scripted
    ):
        points += 2
        reasons.append(
            "The expression may be quoted, read, or "
            "scripted rather than independently selected."
        )

    if (
        candidate.candidate
        .is_generic_expression
    ):
        points += 2
        reasons.append(
            "The expression appears to be common or "
            "generic English."
        )

    if (
        source_result.status
        == "partially_verified"
    ):
        points += 1
        reasons.append(
            "Only partial authoritative-source support "
            "was found."
        )

    if (
        candidate
        .duplicate_or_replayed_occurrences
        > 0
    ):
        points += 1
        reasons.append(
            "Repeated or replayed occurrences were "
            "detected and excluded."
        )

    if (
        len(candidate.occurrences) > 0
        and all(
            occurrence.end_seconds
            > occurrence.start_seconds
            for occurrence
            in candidate.occurrences
        )
    ):
        points -= 1

    if (
        candidate
        .independent_occurrence_count
        >= 3
    ):
        points -= 1

    points = max(
        0,
        min(
            6,
            points,
        ),
    )

    if points <= 1:
        level: AmbiguityLevel = "low"
    elif points <= 3:
        level = "medium"
    else:
        level = "high"

    return (
        points,
        level,
        list(
            dict.fromkeys(reasons)
        ),
    )


def _determine_rejection_reasons(
    *,
    request: EvidenceScoringRequest,
    final_reliability: float,
) -> list:
    """Return deterministic reasons for rejecting evidence."""

    settings = get_settings()

    candidate = request.candidate
    source_result = (
        request.source_verification
    )

    reasons: list[str] = []

    if not candidate.verified:
        reasons.append(
            "The candidate was not verified against the "
            "transcript."
        )

    if not candidate.occurrences:
        reasons.append(
            "No timestamped transcript occurrence was "
            "verified."
        )

    if candidate.candidate.is_generic_expression:
        reasons.append(
            "The candidate was marked as a generic "
            "English expression."
        )

    if source_result.status not in {
        "verified",
        "partially_verified",
    }:
        reasons.append(
            "The proposed regional association was not "
            "verified by authoritative sources."
        )

    if not source_result.verified_sources:
        reasons.append(
            "No approved authoritative source was "
            "available."
        )

    if not source_result.supported_varieties:
        reasons.append(
            "No supported English variety was verified."
        )

    minimum_reliability = (
        settings
        .minimum_linguistic_reliability
    )

    if (
        final_reliability
        < minimum_reliability
    ):
        reasons.append(
            "The final reliability is below the "
            f"{minimum_reliability:.2f} minimum."
        )

    return list(
        dict.fromkeys(reasons)
    )


def score_linguistic_evidence(
    request: EvidenceScoringRequest,
) -> EvidenceScore:
    """
    Calculate reliability and ambiguity for one indicator.

    This function is deterministic and performs no network,
    Gemini, or spaCy operations.
    """

    try:
        validated_request = (
            EvidenceScoringRequest
            .model_validate(request)
        )

    except ValidationError as exc:
        logger.error(
            "Evidence-scoring request validation failed: %s",
            exc,
        )

        raise ValueError(
            "The linguistic evidence-scoring request "
            f"is invalid: {exc}"
        ) from exc

    source_authority_score = (
        _calculate_source_authority_score(
            validated_request
        )
    )

    regional_specificity_score = (
        _calculate_regional_specificity_score(
            validated_request
        )
    )

    repetition_score = (
        _calculate_repetition_score(
            validated_request
        )
    )

    transcript_support_score = (
        _calculate_transcript_support_score(
            validated_request
        )
    )

    context_fit_score = (
        _calculate_context_fit_score(
            validated_request
        )
    )

    raw_reliability = (
        _calculate_raw_reliability(
            source_authority_score=(
                source_authority_score
            ),
            regional_specificity_score=(
                regional_specificity_score
            ),
            repetition_score=(
                repetition_score
            ),
            transcript_support_score=(
                transcript_support_score
            ),
            context_fit_score=(
                context_fit_score
            ),
        )
    )

    final_reliability = (
        _apply_reliability_adjustments(
            request=validated_request,
            raw_reliability=(
                raw_reliability
            ),
        )
    )

    (
        ambiguity_points,
        ambiguity_level,
        ambiguity_reasons,
    ) = _calculate_ambiguity(
        validated_request
    )

    rejection_reasons = (
        _determine_rejection_reasons(
            request=validated_request,
            final_reliability=(
                final_reliability
            ),
        )
    )

    accepted = not rejection_reasons

    result = EvidenceScore(
        candidate_id=(
            validated_request
            .candidate
            .candidate
            .candidate_id
        ),
        source_authority_score=(
            source_authority_score
        ),
        regional_specificity_score=(
            regional_specificity_score
        ),
        repetition_score=repetition_score,
        transcript_support_score=(
            transcript_support_score
        ),
        context_fit_score=(
            context_fit_score
        ),
        raw_reliability=raw_reliability,
        final_reliability=(
            final_reliability
        ),
        ambiguity_level=ambiguity_level,
        ambiguity_points=(
            ambiguity_points
        ),
        ambiguity_reasons=(
            ambiguity_reasons
        ),
        accepted=accepted,
        rejection_reasons=(
            rejection_reasons
        ),
    )

    logger.info(
        "Evidence scoring completed for %s: "
        "accepted=%s, reliability=%.4f, ambiguity=%s",
        result.candidate_id,
        result.accepted,
        result.final_reliability,
        result.ambiguity_level,
    )

    return result