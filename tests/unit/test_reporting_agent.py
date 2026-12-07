from unittest.mock import Mock

import pytest

from agents.reporting_agent import ReportingAgent


@pytest.fixture
def report_input():
    return {
        "request_id": "request-001",
        "critic_result": {
            "status": "accepted"
        },
    }


@pytest.fixture
def successful_tools():
    validation = Mock()
    validation.invoke.return_value = {
        "status": "success",
        "request_id": "request-001",
        "warnings": [],
        "issues": [],
    }

    aggregation = Mock()
    aggregation.invoke.return_value = {
        "status": "success",
        "request_id": "request-001",
        "supporting_evidence": [],
        "conflicting_evidence": [],
        "contextual_evidence": [],
        "warnings": [],
    }

    generation = Mock()
    generation.invoke.return_value = {
        "request_id": "request-001",
        "summary": "Evidence supports the classification.",
    }

    formatting = Mock()
    formatting.invoke.return_value = {
        "status": "success",
        "request_id": "request-001",
        "formatted_report": {
            "request_id": "request-001",
            "summary": "Evidence supports the classification.",
        },
        "json_output": '{"request_id": "request-001"}',
        "warnings": [],
        "issues": [],
    }

    return validation, aggregation, generation, formatting


def test_reporting_agent_success(
    report_input,
    successful_tools,
):
    validation, aggregation, generation, formatting = successful_tools

    agent = ReportingAgent(
        input_validation_tool=validation,
        evidence_aggregation_tool=aggregation,
        report_generation_tool=generation,
        formatting_validation_tool=formatting,
    )

    result = agent.invoke(report_input)

    assert result.status == "success"
    assert result.request_id == "request-001"
    assert result.report is not None
    assert result.json_output is not None

    validation.invoke.assert_called_once()
    aggregation.invoke.assert_called_once()
    generation.invoke.assert_called_once()
    formatting.invoke.assert_called_once()


def test_invalid_input_stops_workflow(
    report_input,
    successful_tools,
):
    validation, aggregation, generation, formatting = successful_tools

    validation.invoke.return_value = {
        "status": "invalid_input",
        "request_id": "request-001",
        "issues": ["Request IDs do not match."],
        "warnings": [],
    }

    agent = ReportingAgent(
        input_validation_tool=validation,
        evidence_aggregation_tool=aggregation,
        report_generation_tool=generation,
        formatting_validation_tool=formatting,
    )

    result = agent.invoke(report_input)

    assert result.status == "invalid_input"
    assert aggregation.invoke.call_count == 0
    assert generation.invoke.call_count == 0
    assert formatting.invoke.call_count == 0


def test_insufficient_evidence_stops_workflow(
    report_input,
    successful_tools,
):
    validation, aggregation, generation, formatting = successful_tools

    validation.invoke.return_value = {
        "status": "insufficient_evidence",
        "request_id": "request-001",
        "issues": ["Insufficient acoustic evidence."],
        "warnings": [],
    }

    agent = ReportingAgent(
        input_validation_tool=validation,
        evidence_aggregation_tool=aggregation,
        report_generation_tool=generation,
        formatting_validation_tool=formatting,
    )

    result = agent.invoke(report_input)

    assert result.status == "insufficient_evidence"
    assert aggregation.invoke.call_count == 0


def test_aggregation_failure_stops_generation(
    report_input,
    successful_tools,
):
    validation, aggregation, generation, formatting = successful_tools

    aggregation.invoke.side_effect = RuntimeError(
        "Evidence aggregation error"
    )

    agent = ReportingAgent(
        input_validation_tool=validation,
        evidence_aggregation_tool=aggregation,
        report_generation_tool=generation,
        formatting_validation_tool=formatting,
    )

    result = agent.invoke(report_input)

    assert result.status == "terminal_failure"
    assert generation.invoke.call_count == 0
    assert formatting.invoke.call_count == 0


def test_generation_failure_is_handled(
    report_input,
    successful_tools,
):
    validation, aggregation, generation, formatting = successful_tools

    generation.invoke.side_effect = RuntimeError(
        "Gemini API unavailable"
    )

    agent = ReportingAgent(
        input_validation_tool=validation,
        evidence_aggregation_tool=aggregation,
        report_generation_tool=generation,
        formatting_validation_tool=formatting,
    )

    result = agent.invoke(report_input)

    assert result.status == "report_generation_failed"
    assert formatting.invoke.call_count == 0


def test_formatting_failure_is_handled(
    report_input,
    successful_tools,
):
    validation, aggregation, generation, formatting = successful_tools

    formatting.invoke.return_value = {
        "status": "invalid_report",
        "request_id": "request-001",
        "issues": ["Prediction does not match Critic result."],
        "warnings": [],
    }

    agent = ReportingAgent(
        input_validation_tool=validation,
        evidence_aggregation_tool=aggregation,
        report_generation_tool=generation,
        formatting_validation_tool=formatting,
    )

    result = agent.invoke(report_input)

    assert result.status == "invalid_report"
    assert result.report is None
    assert result.json_output is None