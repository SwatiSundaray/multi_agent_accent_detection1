from types import SimpleNamespace

import pytest
from pydantic import BaseModel, ConfigDict

import tools.reporting.report_formatting_validation_tool as tool_module


class FakeReportingResult(BaseModel):
    model_config = ConfigDict(extra="allow")

    request_id: str
    critic_status: str
    report_status: str
    predicted_accent: str | None = None
    original_classifier_prediction: str | None = None
    confidence_band: str | None = None
    summary: str
    supporting_evidence: list = []
    conflicting_evidence: list = []
    limitations: list = []
    recommendations: list = []


@pytest.fixture(autouse=True)
def replace_reporting_model(monkeypatch):
    monkeypatch.setattr(
        tool_module,
        "ReportingResult",
        FakeReportingResult,
    )


@pytest.fixture
def report_input():
    classification = SimpleNamespace(
        predicted_accent="indian_english"
    )

    critic = SimpleNamespace(
        status="accepted",
        classification_result=classification,
    )

    return SimpleNamespace(
        request_id="request-001",
        critic_result=critic,
    )


@pytest.fixture
def aggregation_result():
    return SimpleNamespace(
        supporting_evidence=[
            {"evidence_id": "AC-001"}
        ],
        conflicting_evidence=[
            {"evidence_id": "LI-001"}
        ],
        contextual_evidence=[],
    )


@pytest.fixture
def valid_report():
    return FakeReportingResult(
        request_id="request-001",
        critic_status="accepted",
        report_status="success",
        predicted_accent="indian_english",
        confidence_band="medium",
        summary="The available evidence supports the prediction.",
        supporting_evidence=[
            {"evidence_id": "AC-001"}
        ],
        conflicting_evidence=[
            {"evidence_id": "LI-001"}
        ],
        limitations=[],
        recommendations=[],
    )


def test_valid_report_is_formatted(
    valid_report,
    report_input,
    aggregation_result,
):
    tool = tool_module.ReportFormattingValidationTool()

    result = tool.invoke(
        valid_report,
        report_input,
        aggregation_result,
    )

    assert result.status == "success"
    assert result.json_output is not None
    assert result.formatted_report is not None


def test_request_id_mismatch_is_rejected(
    valid_report,
    report_input,
    aggregation_result,
):
    valid_report.request_id = "different-request"

    tool = tool_module.ReportFormattingValidationTool()

    result = tool.invoke(
        valid_report,
        report_input,
        aggregation_result,
    )

    assert result.status == "invalid_report"
    assert any("request_id" in issue for issue in result.issues)


def test_critic_status_mismatch_is_rejected(
    valid_report,
    report_input,
    aggregation_result,
):
    valid_report.critic_status = "review_required"

    tool = tool_module.ReportFormattingValidationTool()

    result = tool.invoke(
        valid_report,
        report_input,
        aggregation_result,
    )

    assert result.status == "invalid_report"


def test_modified_prediction_is_rejected(
    valid_report,
    report_input,
    aggregation_result,
):
    valid_report.predicted_accent = "british_english"

    tool = tool_module.ReportFormattingValidationTool()

    result = tool.invoke(
        valid_report,
        report_input,
        aggregation_result,
    )

    assert result.status == "invalid_report"
    assert any("prediction" in issue.lower()
               for issue in result.issues)


def test_unknown_evidence_id_is_rejected(
    valid_report,
    report_input,
    aggregation_result,
):
    valid_report.supporting_evidence = [
        {"evidence_id": "UNKNOWN-001"}
    ]

    tool = tool_module.ReportFormattingValidationTool()

    result = tool.invoke(
        valid_report,
        report_input,
        aggregation_result,
    )

    assert result.status == "invalid_report"
    assert any("evidence IDs" in issue for issue in result.issues)


def test_overlapping_evidence_categories_are_rejected(
    valid_report,
    report_input,
    aggregation_result,
):
    valid_report.conflicting_evidence = [
        {"evidence_id": "AC-001"}
    ]

    tool = tool_module.ReportFormattingValidationTool()

    result = tool.invoke(
        valid_report,
        report_input,
        aggregation_result,
    )

    assert result.status == "invalid_report"
    assert any("both supporting and conflicting" in issue
               for issue in result.issues)


def test_review_required_cannot_expose_confirmed_prediction(
    valid_report,
    report_input,
    aggregation_result,
):
    report_input.critic_result.status = "review_required"
    valid_report.critic_status = "review_required"
    valid_report.report_status = "review_required"
    valid_report.predicted_accent = "indian_english"
    valid_report.original_classifier_prediction = "indian_english"

    tool = tool_module.ReportFormattingValidationTool()

    result = tool.invoke(
        valid_report,
        report_input,
        aggregation_result,
    )

    assert result.status == "invalid_report"


def test_insufficient_evidence_cannot_have_prediction(
    valid_report,
    report_input,
    aggregation_result,
):
    report_input.critic_result.status = "insufficient_evidence"
    valid_report.critic_status = "insufficient_evidence"
    valid_report.report_status = "insufficient_evidence"
    valid_report.predicted_accent = None

    tool = tool_module.ReportFormattingValidationTool()

    result = tool.invoke(
        valid_report,
        report_input,
        aggregation_result,
    )

    assert result.status == "success"


def test_callable_interface(
    valid_report,
    report_input,
    aggregation_result,
):
    tool = tool_module.ReportFormattingValidationTool()

    result = tool(
        valid_report,
        report_input,
        aggregation_result,
    )

    assert result.status == "success"