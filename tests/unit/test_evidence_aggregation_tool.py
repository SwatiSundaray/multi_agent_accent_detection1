from types import SimpleNamespace as NS

import pytest

from models.reporting_models import ReportInput, ReportInputValidationResult
from tools.reporting.evidence_aggregation_tool import EvidenceAggregationTool


def make_input(critic_status="accepted", decision=None, acoustic=None, linguistic=None):
    request_id = "req-agg-001"
    classification = NS(
        request_id=request_id,
        status="success",
        predicted_accent="indian_english",
        supporting_evidence_ids=["a-1"],
        conflicting_evidence_ids=["l-2"],
    )
    critic = NS(
        request_id=request_id,
        status=critic_status,
        classification_result=classification,
        decision=decision if decision is not None else NS(
            supporting_evidence_ids=["a-1"],
            conflicting_evidence_ids=["l-2"],
            unsupported_evidence_ids=[],
        ),
    )
    acoustic_result = NS(
        request_id=request_id,
        acoustic_evidence=acoustic if acoustic is not None else [
            NS(evidence_id="a-1", evidence_type="pitch", feature_names=["median_pitch"],
               segment_ids=["seg-1"], reliability=0.9, noise_affected=False, limitations=[]),
        ],
    )
    linguistic_result = NS(
        request_id=request_id,
        evidence=linguistic if linguistic is not None else [
            NS(evidence_id="l-2", evidence_type="vocabulary", observation="A regional vocabulary marker was observed.",
               transcript_text="sample phrase", segment_id="seg-2", reliability=0.6,
               ambiguity_level="medium", limitations=[]),
        ],
    )
    return ReportInput.model_construct(
        request_id=request_id,
        critic_result=critic,
        acoustic_analysis_result=acoustic_result,
        linguistic_analysis_result=linguistic_result,
    )


def valid_validation(request_id="req-agg-001", status="success"):
    limitations = ["Evidence is limited."] if status == "insufficient_evidence" else []
    return ReportInputValidationResult(
        status=status,
        request_id=request_id,
        limitations=limitations,
    )


def test_aggregates_acoustic_and_linguistic_evidence_with_critic_roles():
    result = EvidenceAggregationTool().invoke(make_input(), valid_validation())
    assert result.status == "success"
    assert [item.evidence_id for item in result.supporting_evidence] == ["a-1"]
    assert [item.evidence_id for item in result.conflicting_evidence] == ["l-2"]
    assert result.acoustic_findings[0].evidence_ids == ["a-1"]
    assert result.linguistic_findings[0].evidence_ids == ["l-2"]


def test_uses_classifier_roles_only_when_critic_has_no_role_assignments():
    decision = NS(supporting_evidence_ids=[], conflicting_evidence_ids=[], unsupported_evidence_ids=[])
    result = EvidenceAggregationTool().invoke(make_input(decision=decision), valid_validation())
    assert [item.evidence_id for item in result.supporting_evidence] == ["a-1"]
    assert [item.evidence_id for item in result.conflicting_evidence] == ["l-2"]


def test_unassigned_evidence_remains_contextual_not_supporting():
    data = make_input(decision=NS(supporting_evidence_ids=[], conflicting_evidence_ids=[], unsupported_evidence_ids=[]))
    data.acoustic_analysis_result.acoustic_evidence.append(
        NS(evidence_id="a-2", evidence_type="energy", feature_names=["energy_range"],
           segment_ids=[], reliability=0.5, noise_affected=False, limitations=[])
    )
    # Classifier fallback does not reference a-2, so it must remain contextual.
    result = EvidenceAggregationTool().invoke(data, valid_validation())
    assert "a-2" in [item.evidence_id for item in result.contextual_evidence]


def test_deduplicates_duplicate_ids_and_warns_on_cross_source_collision():
    data = make_input()
    data.linguistic_analysis_result.evidence.append(
        NS(evidence_id="a-1", evidence_type="grammar", observation="duplicate id", reliability=0.4, limitations=[])
    )
    result = EvidenceAggregationTool().invoke(data, valid_validation())
    assert sum(item.evidence_id == "a-1" for item in (
        result.supporting_evidence + result.conflicting_evidence + result.contextual_evidence
    )) == 1
    assert any("multiple sources" in warning for warning in result.warnings)


def test_missing_referenced_evidence_is_reported_as_warning():
    data = make_input()
    data.critic_result.decision.supporting_evidence_ids.append("missing-99")
    result = EvidenceAggregationTool().invoke(data, valid_validation())
    assert any("missing-99" in warning for warning in result.warnings)


def test_insufficient_evidence_is_preserved_as_controlled_status():
    data = make_input(critic_status="insufficient_evidence")
    result = EvidenceAggregationTool().invoke(
        data,
        valid_validation(status="insufficient_evidence"),
    )
    assert result.status == "insufficient_evidence"
    assert result.limitations


def test_terminal_critic_failure_is_preserved():
    result = EvidenceAggregationTool().invoke(
        make_input(critic_status="terminal_failure"),
        valid_validation(),
    )
    assert result.status == "terminal_failure"


def test_rejects_request_id_mismatch():
    with pytest.raises(ValueError, match="request_id"):
        EvidenceAggregationTool().invoke(make_input(), valid_validation(request_id="different"))


def test_rejects_invalid_input_validation_result():
    invalid = ReportInputValidationResult(
        status="invalid_input", request_id="req-agg-001", issues=["Bad input"]
    )
    with pytest.raises(ValueError, match="invalid"):
        EvidenceAggregationTool().invoke(make_input(), invalid)


def test_callable_alias_matches_invoke():
    data = make_input()
    validation = valid_validation()
    tool = EvidenceAggregationTool()
    assert tool(data, validation).model_dump() == tool.invoke(data, validation).model_dump()
