"""Mock-based orchestration tests (no Gemini API calls).

Run: pytest -q tests/critic/test_critic_agent.py
"""
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from models.accent_classification_models import AccentClassificationResult
from models.critic_models import (
    CriticDecisionResult,
    CriticError,
    CriticErrorCode,
    CriticInput,
    CriticInputValidationResult,
    CriticResult,
    GeminiCriticReview,
)
from tools.critic.critic_agent import CriticAgent
from tools.critic.gemini_critic_review_tool import GeminiCriticReviewToolError

RID = "critic-agent-mock-001"


def make_input():
    # model_construct keeps this unit test focused on orchestration; model
    # contract validation is covered by the model/tool tests.
    classification = AccentClassificationResult.model_construct(
        request_id=RID, status="success", predicted_accent="indian_english",
        confidence_band="medium", hypotheses=[], top_support_score=0.8,
        second_support_score=0.5, top_two_margin=0.3,
        supporting_evidence_ids=[], conflicting_evidence_ids=[],
        acoustic_reliability=0.9, linguistic_reliability=0.7,
        evidence_agreement="agreeing", explanation="Mock fixture.",
        requires_review=False, attempt_count=1, warnings=[], limitations=[], error=None,
    )
    return CriticInput.model_construct(
        request_id=RID,
        classification_result=classification,
        acoustic_analysis_result=NS(request_id=RID),
        linguistic_analysis_result=NS(request_id=RID),
        available_evidence=[],
    )


def make_validation(status="success"):
    return CriticInputValidationResult.model_construct(
        status=status, request_id=RID,
        available_evidence_ids=[], referenced_evidence_ids=[],
        missing_evidence_ids=[], warnings=[],
        limitations=["Fixture limitation"] if status == "insufficient_evidence" else [],
        issues=["Fixture issue"] if status == "terminal_failure" else [],
    )


def make_review():
    return GeminiCriticReview(
        request_id=RID, overall_assessment="supports",
        acoustic_assessment="supports", linguistic_assessment="partially_supports",
        confidence_assessment="appropriate", supporting_evidence_ids=[],
        conflicting_evidence_ids=[], unsupported_evidence_ids=[],
        findings=["Acoustic evidence supports the existing prediction."],
        concerns=[], assessment_summary="The evidence supports the prediction.",
    )


def make_decision(status="accepted"):
    return CriticDecisionResult(
        status=status, request_id=RID,
        prediction_supported=True if status == "accepted" else None,
        confidence_assessment="appropriate",
        assessment_summary="Decision produced by deterministic rules.",
        requires_review=(status != "accepted"),
    )


def test_success_runs_all_three_tools_in_order_and_preserves_classification():
    critic_input = make_input()
    validation, review, decision = make_validation(), make_review(), make_decision()
    validator = Mock(); validator.invoke.return_value = validation
    gemini = Mock(); gemini.invoke.return_value = review
    decider = Mock(); decider.invoke.return_value = decision

    result = CriticAgent(
        input_validation_tool=validator,
        gemini_review_tool=gemini,
        decision_tool=decider,
    ).invoke(critic_input)

    assert isinstance(result, CriticResult)
    assert result.status == "accepted"
    assert result.classification_result is critic_input.classification_result
    validator.invoke.assert_called_once_with(critic_input)
    gemini.invoke.assert_called_once_with(critic_input, validation)
    decider.invoke.assert_called_once_with(critic_input, validation, review)


def test_insufficient_validation_skips_gemini_but_calls_decision():
    critic_input = make_input()
    validation = make_validation("insufficient_evidence")
    validator = Mock(); validator.invoke.return_value = validation
    gemini = Mock()
    decider = Mock(); decider.invoke.return_value = make_decision("insufficient_evidence")

    result = CriticAgent(
        input_validation_tool=validator,
        gemini_review_tool=gemini,
        decision_tool=decider,
    ).invoke(critic_input)

    assert result.status == "insufficient_evidence"
    gemini.invoke.assert_not_called()
    decider.invoke.assert_called_once_with(critic_input, validation, None)


def test_gemini_terminal_error_is_not_misreported_as_insufficient_evidence():
    critic_input = make_input()
    validation = make_validation()
    error = CriticError(
        component="gemini_critic_review_tool",
        error_code=CriticErrorCode.RETRY_LIMIT_REACHED,
        message="Gemini failed after two attempts.",
        user_message="Gemini review could not be completed.",
        retryable=True,
        details={"attempt_count": 2},
    )
    validator = Mock(); validator.invoke.return_value = validation
    gemini = Mock(); gemini.invoke.side_effect = GeminiCriticReviewToolError(error)
    decider = Mock(); decider.invoke.return_value = make_decision("terminal_failure")

    result = CriticAgent(
        input_validation_tool=validator,
        gemini_review_tool=gemini,
        decision_tool=decider,
    ).invoke(critic_input)

    assert result.status == "terminal_failure"
    assert result.error.error_code == CriticErrorCode.RETRY_LIMIT_REACHED
    assert result.attempt_count == 2
    assert result.decision is None
    decider.invoke.assert_called_once_with(critic_input, validation, None)


def test_validation_exception_becomes_structured_terminal_failure():
    critic_input = make_input()
    validator = Mock(); validator.invoke.side_effect = RuntimeError("validator crashed")
    gemini = Mock(); decider = Mock()

    result = CriticAgent(
        input_validation_tool=validator,
        gemini_review_tool=gemini,
        decision_tool=decider,
    ).invoke(critic_input)

    assert result.status == "terminal_failure"
    assert result.error.error_code == CriticErrorCode.UNEXPECTED_ERROR
    gemini.invoke.assert_not_called()
    decider.invoke.assert_called_once()


def test_review_required_outcome_is_forwarded_without_error():
    critic_input = make_input()
    validation, review = make_validation(), make_review()
    decision = make_decision("review_required")
    validator = Mock(); validator.invoke.return_value = validation
    gemini = Mock(); gemini.invoke.return_value = review
    decider = Mock(); decider.invoke.return_value = decision

    result = CriticAgent(
        input_validation_tool=validator,
        gemini_review_tool=gemini,
        decision_tool=decider,
    ).invoke(critic_input)

    assert result.status == "review_required"
    assert result.error is None
    assert result.gemini_review is review
