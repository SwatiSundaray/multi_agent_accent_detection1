from types import SimpleNamespace

import pytest

from models.reporting_models import ReportInput
from tools.reporting.report_input_validation_tool import ReportInputValidationTool


def ns(**kwargs):
    return SimpleNamespace(**kwargs)


def make_input(
    critic_status="accepted",
    decision_status="accepted",
    prediction_supported=True,
    classifier_status="success",
    predicted_accent="indian_english",
    acoustic_status="success",
    linguistic_status="success",
    critic_error=None,
):
    request_id = "req-001"
    classification = ns(
        request_id=request_id,
        status=classifier_status,
        predicted_accent=predicted_accent,
    )
    decision = None if decision_status is None else ns(
        request_id=request_id,
        status=decision_status,
        prediction_supported=prediction_supported,
    )
    critic = ns(
        request_id=request_id,
        status=critic_status,
        classification_result=classification,
        decision=decision,
        input_validation=ns(status="success"),
        limitations=["Not enough reliable evidence."],
        error=critic_error,
    )
    acoustic = ns(request_id=request_id, status=acoustic_status, error=None)
    linguistic = ns(request_id=request_id, status=linguistic_status, error=None)
    # model_construct is intentional: these tests isolate the validation
    # tool's behaviour from the detailed upstream model validators.
    return ReportInput.model_construct(
        request_id=request_id,
        critic_result=critic,
        acoustic_analysis_result=acoustic,
        linguistic_analysis_result=linguistic,
    )


def test_accepts_consistent_critic_accepted_input():
    result = ReportInputValidationTool().invoke(make_input())
    assert result.status == "success"
    assert result.issues == []


def test_review_required_is_valid_but_warns_prediction_is_provisional():
    data = make_input(
        critic_status="review_required",
        decision_status="review_required",
        prediction_supported=None,
    )
    result = ReportInputValidationTool().invoke(data)
    assert result.status == "success"
    assert any("provisional" in warning for warning in result.warnings)
    assert result.limitations


def test_insufficient_evidence_is_controlled_outcome():
    data = make_input(
        critic_status="insufficient_evidence",
        decision_status="insufficient_evidence",
        prediction_supported=None,
        classifier_status="insufficient_evidence",
        predicted_accent=None,
    )
    result = ReportInputValidationTool().invoke(data)
    assert result.status == "insufficient_evidence"
    assert result.limitations


def test_rejects_accepted_critic_with_non_success_classifier():
    data = make_input(classifier_status="ambiguous")
    result = ReportInputValidationTool().invoke(data)
    assert result.status == "invalid_input"
    assert any("non-success classifier" in issue for issue in result.issues)


def test_rejects_mismatch_between_critic_and_decision_status():
    data = make_input(critic_status="accepted", decision_status="review_required")
    result = ReportInputValidationTool().invoke(data)
    assert result.status == "invalid_input"
    assert any("does not match its nested decision" in issue for issue in result.issues)


def test_rejects_upstream_technical_failure():
    data = make_input(acoustic_status="terminal_failure")
    result = ReportInputValidationTool().invoke(data)
    assert result.status == "invalid_input"
    assert any("Acoustic analysis ended in a technical failure" in issue for issue in result.issues)


def test_terminal_critic_failure_requires_structured_error():
    data = make_input(
        critic_status="terminal_failure",
        decision_status=None,
        prediction_supported=None,
        critic_error=None,
    )
    result = ReportInputValidationTool().invoke(data)
    assert result.status == "terminal_failure"
    assert any("must include its structured error" in issue for issue in result.issues)


def test_invalid_dictionary_returns_validation_result_instead_of_raising():
    result = ReportInputValidationTool().invoke({"request_id": "req-002"})
    assert result.status == "invalid_input"
    assert result.request_id == "req-002"
    assert result.issues


def test_callable_alias_matches_invoke():
    data = make_input()
    tool = ReportInputValidationTool()
    assert tool(data).model_dump() == tool.invoke(data).model_dump()
