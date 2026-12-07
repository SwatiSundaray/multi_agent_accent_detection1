"""Tests for the deterministic Critic Decision Tool."""
from types import SimpleNamespace as NS

from models.critic_models import CriticInput, CriticInputValidationResult, GeminiCriticReview
from tools.critic.critic_decision_tool import CriticDecisionTool, decide_critic_result

REQUEST_ID = "critic-decision-001"


def make_input(*, classification_status="success", predicted_accent="indian_english",
               acoustic_status="success", acoustic_reliability=0.9):
    classification = NS(request_id=REQUEST_ID, status=classification_status,
                        predicted_accent=predicted_accent)
    acoustic = NS(request_id=REQUEST_ID, status=acoustic_status,
                  reliability_score=acoustic_reliability, limitations=[])
    return CriticInput.model_construct(
        request_id=REQUEST_ID, classification_result=classification,
        acoustic_analysis_result=acoustic, linguistic_analysis_result=NS(request_id=REQUEST_ID),
        available_evidence=[])


def make_validation(status="success", issues=None, limitations=None):
    return CriticInputValidationResult.model_construct(
        status=status, request_id=REQUEST_ID, available_evidence_ids=["acoustic-1"],
        referenced_evidence_ids=["acoustic-1"], missing_evidence_ids=[],
        issues=issues or [], limitations=limitations or [], warnings=[])


def make_review(*, overall="supports", acoustic="supports", confidence="appropriate", conflicts=None):
    return GeminiCriticReview(
        request_id=REQUEST_ID, overall_assessment=overall,
        acoustic_assessment=acoustic, linguistic_assessment="supports",
        confidence_assessment=confidence, supporting_evidence_ids=["acoustic-1"],
        conflicting_evidence_ids=conflicts or [], unsupported_evidence_ids=[],
        findings=["Acoustic evidence is consistent with the prediction."], concerns=[],
        assessment_summary="Structured evidence review completed.")


def test_accepts_only_when_overall_acoustic_and_confidence_support():
    result = decide_critic_result(make_input(), make_validation(), make_review())
    assert result.status == "accepted"
    assert result.prediction_supported is True
    assert result.requires_review is False
    assert result.supporting_evidence_ids == ["acoustic-1"]


def test_partial_acoustic_support_requires_review():
    result = decide_critic_result(make_input(), make_validation(),
                                  make_review(acoustic="partially_supports"))
    assert result.status == "review_required"
    assert result.requires_review is True
    assert result.prediction_supported is None


def test_conflicting_evidence_requires_review():
    result = decide_critic_result(make_input(), make_validation(),
                                  make_review(conflicts=["acoustic-2"]))
    assert result.status == "review_required"
    assert result.conflicting_evidence_ids == ["acoustic-2"]


def test_contradiction_marks_prediction_unsupported_but_requires_review():
    result = decide_critic_result(make_input(), make_validation(),
                                  make_review(overall="contradicts"))
    assert result.status == "review_required"
    assert result.prediction_supported is False
    assert result.requires_review is True


def test_insufficient_validation_short_circuits_review():
    result = decide_critic_result(make_input(),
        make_validation(status="insufficient_evidence", limitations=["Evidence missing."]),
        make_review())
    assert result.status == "insufficient_evidence"
    assert result.prediction_supported is None
    assert "Evidence missing." in result.concerns


def test_terminal_validation_failure_short_circuits_review():
    result = decide_critic_result(make_input(),
        make_validation(status="terminal_failure", issues=["Broken provenance."]),
        make_review())
    assert result.status == "terminal_failure"
    assert "Broken provenance." in result.concerns


def test_zero_acoustic_reliability_is_insufficient():
    result = decide_critic_result(make_input(acoustic_reliability=0.0),
                                  make_validation(), make_review())
    assert result.status == "insufficient_evidence"


def test_non_successful_classifier_result_is_insufficient():
    result = decide_critic_result(
        make_input(classification_status="ambiguous", predicted_accent=None),
        make_validation(), make_review())
    assert result.status == "insufficient_evidence"


def test_unassessable_review_is_insufficient():
    result = decide_critic_result(make_input(), make_validation(),
                                  make_review(overall="not_assessable"))
    assert result.status == "insufficient_evidence"


def test_missing_gemini_review_is_terminal_failure():
    result = decide_critic_result(make_input(), make_validation(), None)
    assert result.status == "terminal_failure"


def test_mismatched_review_request_id_is_terminal_failure():
    review = make_review().model_copy(update={"request_id": "another-request"})
    result = decide_critic_result(make_input(), make_validation(), review)
    assert result.status == "terminal_failure"


def test_tool_wrapper_matches_function():
    inputs, validation, review = make_input(), make_validation(), make_review()
    assert CriticDecisionTool().invoke(inputs, validation, review) == \
           decide_critic_result(inputs, validation, review)
