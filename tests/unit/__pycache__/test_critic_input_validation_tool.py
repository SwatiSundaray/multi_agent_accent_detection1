"""Unit tests for the deterministic Critic input-validation tool.

Run from the project root:
    pytest -q tests/critic/test_critic_input_validation_tool.py
"""

from types import SimpleNamespace as NS

import pytest

from models.critic_models import CriticInput
from tools.critic.critic_input_validation_tool import (
    CriticInputValidationTool,
    validate_critic_input,
)


REQUEST_ID = "critic-test-001"


def make_evidence_reference(
    evidence_id="acoustic-001",
    source="acoustic",
    evidence_type="pitch",
    reliability=0.9,
    segment_ids=None,
):
    return NS(
        evidence_id=evidence_id,
        source=source,
        evidence_type=evidence_type,
        reliability=reliability,
        segment_ids=segment_ids or ["segment-001"],
    )


def make_critic_input(
    *,
    classification_status="success",
    acoustic_status="success",
    linguistic_status="no_useful_indicators",
    reference=None,
    referenced_ids=None,
    acoustic_reliability=0.9,
    acoustic_limitations=None,
    acoustic_evidence=None,
):
    """Build a lightweight CriticInput for isolated tool tests.

    model_construct intentionally bypasses nested model validation: these
    tests exercise the validator's behaviour, not the upstream agents'
    Pydantic schemas.
    """
    source_evidence = acoustic_evidence or [
        NS(
            evidence_id="acoustic-001",
            evidence_type="pitch",
            reliability=0.9,
            segment_ids=["segment-001"],
        )
    ]

    classification = NS(
        request_id=REQUEST_ID,
        status=classification_status,
        supporting_evidence_ids=referenced_ids or ["acoustic-001"],
        conflicting_evidence_ids=[],
        hypotheses=[],
        warnings=[],
        limitations=[],
    )
    acoustic = NS(
        request_id=REQUEST_ID,
        status=acoustic_status,
        acoustic_evidence=source_evidence,
        reliability_score=acoustic_reliability,
        limitations=acoustic_limitations or [],
        warnings=[],
    )
    linguistic = NS(
        request_id=REQUEST_ID,
        status=linguistic_status,
        evidence=[],
        limitations=[],
        warnings=[],
    )

    return CriticInput.model_construct(
        request_id=REQUEST_ID,
        classification_result=classification,
        acoustic_analysis_result=acoustic,
        linguistic_analysis_result=linguistic,
        available_evidence=[reference or make_evidence_reference()],
    )


def test_valid_acoustic_evidence_returns_success():
    result = validate_critic_input(make_critic_input())

    assert result.status == "success"
    assert result.request_id == REQUEST_ID
    assert result.available_evidence_ids == ["acoustic-001"]
    assert result.referenced_evidence_ids == ["acoustic-001"]
    assert result.missing_evidence_ids == []
    assert result.issues == []


def test_missing_classifier_evidence_reference_returns_insufficient_evidence():
    critic_input = make_critic_input(referenced_ids=["missing-evidence"])

    result = validate_critic_input(critic_input)

    assert result.status == "insufficient_evidence"
    assert result.missing_evidence_ids == ["missing-evidence"]
    assert result.limitations


def test_audio_observation_evidence_is_rejected():
    reference = make_evidence_reference(
        evidence_id="audio-observation-001",
        source="audio_observation",
        evidence_type="pronunciation_observation",
    )
    critic_input = make_critic_input(reference=reference)

    result = validate_critic_input(critic_input)

    assert result.status == "terminal_failure"
    assert any("audio_observation" in issue for issue in result.issues)


def test_evidence_metadata_mismatch_returns_terminal_failure():
    reference = make_evidence_reference(reliability=0.4)
    critic_input = make_critic_input(reference=reference)

    result = validate_critic_input(critic_input)

    assert result.status == "terminal_failure"
    assert any("inconsistent reliability" in issue for issue in result.issues)


def test_insufficient_acoustic_result_returns_insufficient_evidence():
    critic_input = make_critic_input(
        acoustic_status="insufficient_evidence",
        acoustic_limitations=["Not enough usable speech."],
    )

    result = validate_critic_input(critic_input)

    assert result.status == "insufficient_evidence"
    assert "Not enough usable speech." in result.limitations


def test_acoustic_technical_failure_returns_terminal_failure():
    critic_input = make_critic_input(acoustic_status="retryable_failure")

    result = validate_critic_input(critic_input)

    assert result.status == "terminal_failure"
    assert any("retryable_failure" in issue for issue in result.issues)


def test_tool_wrapper_invokes_same_validation_function():
    critic_input = make_critic_input()

    direct_result = validate_critic_input(critic_input)
    tool_result = CriticInputValidationTool().invoke(critic_input)

    assert tool_result == direct_result


def test_zero_acoustic_reliability_is_insufficient_evidence():
    critic_input = make_critic_input(acoustic_reliability=0.0)

    result = validate_critic_input(critic_input)

    assert result.status == "insufficient_evidence"
    assert any("zero overall reliability" in item for item in result.limitations)
