"""Deterministic decision rules for the Critic Agent."""
from __future__ import annotations

from models.critic_models import (
    CriticDecisionResult,
    CriticInput,
    CriticInputValidationResult,
    GeminiCriticReview,
)


def _decision(*, status: str, request_id: str, summary: str,
              prediction_supported: bool | None = None,
              review: GeminiCriticReview | None = None,
              concerns: list[str] | None = None,
              requires_review: bool = True) -> CriticDecisionResult:
    """Build a normalized decision and preserve the review's evidence IDs."""
    return CriticDecisionResult(
        status=status,
        request_id=request_id,
        prediction_supported=prediction_supported,
        confidence_assessment=(review.confidence_assessment if review else "not_assessable"),
        supporting_evidence_ids=(review.supporting_evidence_ids if review else []),
        conflicting_evidence_ids=(review.conflicting_evidence_ids if review else []),
        unsupported_evidence_ids=(review.unsupported_evidence_ids if review else []),
        findings=(review.findings if review else []),
        concerns=concerns or [],
        assessment_summary=summary,
        requires_review=requires_review,
    )


def decide_critic_result(
    critic_input: CriticInput,
    validation_result: CriticInputValidationResult,
    gemini_review: GeminiCriticReview | None,
) -> CriticDecisionResult:
    """Apply fixed rules; no LLM/API call and no new accent prediction.

    Acceptance requires all of: successful classification, usable acoustic
    analysis, successful input validation, Gemini overall support, acoustic
    support, appropriate confidence, and no conflicting evidence.
    """
    request_id = critic_input.request_id

    if validation_result.request_id != request_id:
        return _decision(status="terminal_failure", request_id=request_id,
                         summary="Critic input and validation request IDs do not match.",
                         concerns=["Request ID mismatch between Critic input and validation."])

    if validation_result.status == "terminal_failure":
        return _decision(status="terminal_failure", request_id=request_id,
                         summary="Input validation failed; the result cannot be safely reviewed.",
                         concerns=validation_result.issues or ["Input validation failed."])

    if validation_result.status == "insufficient_evidence":
        return _decision(status="insufficient_evidence", request_id=request_id,
                         summary="The supplied evidence is insufficient for a reliable Critic decision.",
                         concerns=validation_result.limitations)

    classification = critic_input.classification_result
    acoustic = critic_input.acoustic_analysis_result

    if classification.status != "success" or not classification.predicted_accent:
        return _decision(status="insufficient_evidence", request_id=request_id,
                         summary="The classification stage did not produce a successful accent prediction.",
                         concerns=[f"Classification status is '{classification.status}'."])

    if acoustic.status not in {"success", "limited"} or acoustic.reliability_score <= 0:
        return _decision(status="insufficient_evidence", request_id=request_id,
                         summary="Usable acoustic evidence is unavailable or has zero reliability.",
                         concerns=[f"Acoustic analysis status is '{acoustic.status}'.",
                                   "Acoustic evidence is required; linguistic evidence alone cannot support acceptance."])

    if gemini_review is None:
        return _decision(status="terminal_failure", request_id=request_id,
                         summary="Gemini review is missing, so the decision cannot be completed.",
                         concerns=["No Gemini critic review was supplied."])

    if gemini_review.request_id != request_id:
        return _decision(status="terminal_failure", request_id=request_id,
                         summary="Gemini review belongs to a different request.",
                         concerns=["Request ID mismatch between Critic input and Gemini review."])

    if (gemini_review.overall_assessment == "not_assessable"
            or gemini_review.acoustic_assessment in {"not_available", "not_assessable"}
            or gemini_review.confidence_assessment == "not_assessable"):
        return _decision(status="insufficient_evidence", request_id=request_id,
                         summary="Gemini could not assess the prediction or its acoustic basis reliably.",
                         review=gemini_review, concerns=gemini_review.concerns)

    has_conflicts = bool(gemini_review.conflicting_evidence_ids)
    accepted = (
        gemini_review.overall_assessment == "supports"
        and gemini_review.acoustic_assessment == "supports"
        and gemini_review.confidence_assessment == "appropriate"
        and not has_conflicts
    )
    if accepted:
        return _decision(status="accepted", request_id=request_id,
                         prediction_supported=True, review=gemini_review,
                         summary=("The existing accent prediction is supported by the structured "
                                  "evidence, including acoustic evidence, and its confidence is appropriate."),
                         requires_review=False)

    concerns = list(gemini_review.concerns)
    if gemini_review.overall_assessment != "supports":
        concerns.append(f"Overall evidence assessment is '{gemini_review.overall_assessment}'.")
    if gemini_review.acoustic_assessment != "supports":
        concerns.append(f"Acoustic assessment is '{gemini_review.acoustic_assessment}'.")
    if gemini_review.confidence_assessment != "appropriate":
        concerns.append(f"Confidence assessment is '{gemini_review.confidence_assessment}'.")
    if has_conflicts:
        concerns.append("The review identified conflicting evidence.")

    contradicted = (gemini_review.overall_assessment == "contradicts"
                    or gemini_review.acoustic_assessment == "contradicts")
    return _decision(
        status="review_required", request_id=request_id,
        prediction_supported=False if contradicted else None,
        review=gemini_review,
        summary=("The prediction was not accepted automatically. Human review is required "
                 "because the evidence or confidence assessment is mixed, contradictory, "
                 "or not strong enough for automatic acceptance."),
        concerns=concerns, requires_review=True,
    )


class CriticDecisionTool:
    """Callable wrapper suitable for a LangGraph node."""

    def invoke(self, critic_input: CriticInput,
               validation_result: CriticInputValidationResult,
               gemini_review: GeminiCriticReview | None) -> CriticDecisionResult:
        return decide_critic_result(critic_input, validation_result, gemini_review)

    __call__ = invoke
