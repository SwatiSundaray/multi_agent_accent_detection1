"""Live integration test for the full Critic Agent pipeline.

This test calls the real Gemini API and may incur API usage. Enable it with:
    RUN_GEMINI_INTEGRATION=1
    GEMINI_API_KEY=... (or your project's configured setting)
    pytest -q -m integration tests/critic/test_critic_agent_integration.py

It uses synthetic structured evidence, not a real person's audio. The test
checks that validation, Gemini structured review, deterministic decision,
and final CriticResult all execute together. It does not assert that a
particular accent must be selected by Gemini.
"""
import os
from types import SimpleNamespace as NS

import pytest

pytestmark = pytest.mark.integration


def _required_env_enabled():
    return os.getenv("RUN_GEMINI_INTEGRATION") == "1"


@pytest.mark.skipif(not _required_env_enabled(), reason="Set RUN_GEMINI_INTEGRATION=1 to call Gemini")
def test_live_critic_agent_pipeline():
    from models.accent_classification_models import (
        AccentClassificationResult,
        AccentEvidenceReference,
    )
    from models.acoustic_models import AcousticAnalysisResult
    from models.linguistic_models import LinguisticAnalysisResult
    from models.critic_models import CriticInput, CriticResult
    from tools.critic.critic_agent import CriticAgent

    request_id = "critic-agent-live-integration-001"

    # Construct actual project model instances from the existing contracts.
    # model_construct is intentional here: the integration target is the
    # Critic pipeline, while upstream-agent validators have their own tests.
    acoustic_record = NS(
        evidence_id="acoustic-live-001", evidence_type="pitch",
        segment_ids=["segment-1"], feature_names=["pitch_median"],
        reliability=0.92, noise_affected=False,
        limitations=[],
        model_dump=lambda **kwargs: {
            "evidence_id": "acoustic-live-001", "evidence_type": "pitch",
            "segment_ids": ["segment-1"], "feature_names": ["pitch_median"],
            "reliability": 0.92, "noise_affected": False, "limitations": [],
        },
    )
    linguistic_record = NS(
        evidence_id="linguistic-live-001", evidence_type="vocabulary",
        observation="A small number of regionally associated lexical choices appear.",
        transcript_text="I will revert to you after the meeting.",
        segment_id="segment-1", timestamps=[1.0, 2.0],
        supported_varieties=["indian_english"], sources=[], reliability=0.65,
        ambiguity_level="medium",
        model_dump=lambda **kwargs: {
            "evidence_id": "linguistic-live-001", "evidence_type": "vocabulary",
            "observation": "A small number of regionally associated lexical choices appear.",
            "transcript_text": "I will revert to you after the meeting.",
            "segment_id": "segment-1", "timestamps": [1.0, 2.0],
            "supported_varieties": ["indian_english"], "sources": [],
            "reliability": 0.65, "ambiguity_level": "medium",
        },
    )
    classification = AccentClassificationResult.model_construct(
        status="success", request_id=request_id,
        predicted_accent="indian_english", confidence_band="medium",
        hypotheses=[], top_support_score=0.78, second_support_score=0.52,
        top_two_margin=0.26, supporting_evidence_ids=["acoustic-live-001"],
        conflicting_evidence_ids=[], acoustic_reliability=0.92,
        linguistic_reliability=0.65, evidence_agreement="agreeing",
        explanation="Synthetic fixture for end-to-end Critic integration.",
        requires_review=False, attempt_count=1, warnings=[], limitations=[], error=None,
    )
    acoustic = AcousticAnalysisResult.model_construct(
        status="success", request_id=request_id, total_audio_seconds=12.0,
        usable_speech_seconds=10.0, speech_ratio=0.83, audio_quality_score=0.9,
        expected_single_speaker=True, speaker_status="single_speaker",
        selected_segments=[], selected_segment_ids=["segment-1"],
        selected_audio_path="/not-used-by-critic.wav",
        feature_schema_version="1.0", feature_names=["pitch_median"],
        feature_values={}, acoustic_evidence=[acoustic_record],
        reliability_score=0.92, warnings=[], limitations=[], error=None,
    )
    linguistic = LinguisticAnalysisResult.model_construct(
        status="success", request_id=request_id, candidate_diagnostics=[],
        evidence=[linguistic_record], overall_quality=0.8,
        content_context="short conversational sample", analyzed_segment_ids=["segment-1"],
        warnings=[], limitations=[], error=None,
    )
    evidence_ref = AccentEvidenceReference.model_construct(
        evidence_id="acoustic-live-001", source="acoustic", evidence_type="pitch",
        summary="Pitch feature evidence from a selected speech segment.",
        reliability=0.92, segment_ids=["segment-1"], limitations=[],
    )
    critic_input = CriticInput.model_construct(
        request_id=request_id, classification_result=classification,
        acoustic_analysis_result=acoustic, linguistic_analysis_result=linguistic,
        available_evidence=[evidence_ref],
    )

    result = CriticAgent().invoke(critic_input)

    assert isinstance(result, CriticResult)
    assert result.request_id == request_id
    assert result.classification_result is classification
    assert result.status in {
        "accepted", "review_required", "insufficient_evidence", "terminal_failure"
    }
    if result.status != "terminal_failure":
        assert result.decision is not None
        assert result.decision.request_id == request_id
    else:
        # A live test failure caused by an API/configuration issue is visible,
        # not silently interpreted as a linguistic/acoustic judgement.
        pytest.fail(f"Live Gemini integration failed: {result.error}")
