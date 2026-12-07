"""Unit tests for GeminiCriticReviewTool.

Run from the project root:
    pytest -q tests/critic/test_gemini_critic_review_tool.py

All Gemini calls are mocked; these tests do not require an API key or incur
Gemini API charges.
"""

import json
import sys
import types as pytypes
from types import SimpleNamespace as NS

import pytest

from models.critic_models import (
    CriticInput,
    CriticInputValidationResult,
    GeminiCriticReview,
)
from tools.critic.gemini_critic_review_tool import (
    GeminiCriticReviewTool,
    GeminiCriticReviewToolError,
    _build_review_payload,
)

REQUEST_ID = "critic-tool2-test-001"


def make_input():
    """Create a lightweight input fixture without invoking upstream validators."""
    acoustic_item = NS(
        evidence_id="acoustic-001",
        evidence_type="pitch",
        segment_ids=["seg-1"],
        feature_names=["pitch_median"],
        reliability=0.9,
        noise_affected=False,
        limitations=[],
        model_dump=lambda **kwargs: {
            "evidence_id": "acoustic-001",
            "evidence_type": "pitch",
            "segment_ids": ["seg-1"],
            "feature_names": ["pitch_median"],
            "reliability": 0.9,
            "noise_affected": False,
            "limitations": [],
        },
    )
    linguistic_item = NS(
        evidence_id="linguistic-001",
        evidence_type="vocabulary",
        observation="One regional lexical item was observed.",
        transcript_text="Example sentence",
        segment_id="seg-1",
        timestamps=[1.0, 2.0],
        supported_varieties=["indian_english"],
        sources=[],
        reliability=0.7,
        ambiguity_level="medium",
        model_dump=lambda **kwargs: {
            "evidence_id": "linguistic-001",
            "evidence_type": "vocabulary",
            "observation": "One regional lexical item was observed.",
            "transcript_text": "Example sentence",
            "segment_id": "seg-1",
            "timestamps": [1.0, 2.0],
            "supported_varieties": ["indian_english"],
            "sources": [],
            "reliability": 0.7,
            "ambiguity_level": "medium",
        },
    )
    evidence_ref = NS(
        evidence_id="acoustic-001",
        source="acoustic",
        evidence_type="pitch",
        summary="Pitch pattern evidence",
        reliability=0.9,
        segment_ids=["seg-1"],
        limitations=[],
        model_dump=lambda **kwargs: {
            "evidence_id": "acoustic-001",
            "source": "acoustic",
            "evidence_type": "pitch",
            "summary": "Pitch pattern evidence",
            "reliability": 0.9,
            "segment_ids": ["seg-1"],
            "limitations": [],
        },
    )

    classification = NS(
        status="success",
        predicted_accent="indian_english",
        confidence_band="medium",
        hypotheses=[],
        top_support_score=0.8,
        second_support_score=0.5,
        top_two_margin=0.3,
        supporting_evidence_ids=["acoustic-001"],
        conflicting_evidence_ids=[],
        acoustic_reliability=0.9,
        linguistic_reliability=0.7,
        evidence_agreement="agreeing",
        explanation="The supplied evidence favours Indian English.",
        warnings=[],
        limitations=[],
    )
    acoustic = NS(
        status="success",
        reliability_score=0.9,
        audio_quality_score=0.9,
        usable_speech_seconds=15.0,
        speech_ratio=0.8,
        speaker_status="single_speaker",
        warnings=[],
        limitations=[],
        acoustic_evidence=[acoustic_item],
        selected_audio_path="/private/audio/should-not-be-sent.wav",
    )
    linguistic = NS(
        status="success",
        overall_quality=0.8,
        content_context="casual conversation",
        warnings=[],
        limitations=[],
        evidence=[linguistic_item],
    )

    critic_input = CriticInput.model_construct(
        request_id=REQUEST_ID,
        classification_result=classification,
        acoustic_analysis_result=acoustic,
        linguistic_analysis_result=linguistic,
        available_evidence=[evidence_ref],
    )
    validation = CriticInputValidationResult.model_construct(
        status="success",
        request_id=REQUEST_ID,
        available_evidence_ids=["acoustic-001"],
        referenced_evidence_ids=["acoustic-001"],
        missing_evidence_ids=[],
        warnings=[],
        limitations=[],
        issues=[],
    )
    return critic_input, validation


def valid_review_json():
    return json.dumps({
        "request_id": REQUEST_ID,
        "overall_assessment": "supports",
        "acoustic_assessment": "supports",
        "linguistic_assessment": "partially_supports",
        "confidence_assessment": "appropriate",
        "supporting_evidence_ids": ["acoustic-001"],
        "conflicting_evidence_ids": [],
        "unsupported_evidence_ids": [],
        "findings": ["Acoustic evidence is consistent with the prediction."],
        "concerns": ["The linguistic sample is limited."],
        "assessment_summary": "The evidence generally supports the existing prediction.",
    })


class FakeGenerateConfig:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class FakeClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []
        self.models = self

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        result = self.responses.pop(0)
        if isinstance(result, Exception):
            raise result
        return NS(text=result)


def install_fake_genai(monkeypatch):
    google_module = pytypes.ModuleType("google")
    genai_module = pytypes.ModuleType("google.genai")
    types_module = pytypes.ModuleType("google.genai.types")
    types_module.GenerateContentConfig = FakeGenerateConfig
    genai_module.types = types_module
    google_module.genai = genai_module
    monkeypatch.setitem(sys.modules, "google", google_module)
    monkeypatch.setitem(sys.modules, "google.genai", genai_module)
    monkeypatch.setitem(sys.modules, "google.genai.types", types_module)


def test_success_returns_validated_gemini_review(monkeypatch):
    install_fake_genai(monkeypatch)
    critic_input, validation = make_input()
    client = FakeClient([valid_review_json()])

    result = GeminiCriticReviewTool(client=client, retry_delay_seconds=0).invoke(
        critic_input, validation
    )

    assert isinstance(result, GeminiCriticReview)
    assert result.request_id == REQUEST_ID
    assert result.overall_assessment == "supports"
    assert len(client.calls) == 1
    assert client.calls[0]["model"] == "gemini-2.5-flash"


def test_retries_once_after_invalid_json(monkeypatch):
    install_fake_genai(monkeypatch)
    critic_input, validation = make_input()
    client = FakeClient(["not-json", valid_review_json()])

    result = GeminiCriticReviewTool(client=client, retry_delay_seconds=0).invoke(
        critic_input, validation
    )

    assert result.request_id == REQUEST_ID
    assert len(client.calls) == 2


def test_raises_after_two_invalid_responses(monkeypatch):
    install_fake_genai(monkeypatch)
    critic_input, validation = make_input()
    client = FakeClient(["bad-json", "still-bad-json"])

    with pytest.raises(GeminiCriticReviewToolError) as exc_info:
        GeminiCriticReviewTool(client=client, retry_delay_seconds=0).invoke(
            critic_input, validation
        )

    assert len(client.calls) == 2
    assert exc_info.value.error.error_code == "RETRY_LIMIT_REACHED"


def test_does_not_call_gemini_when_validation_is_not_success(monkeypatch):
    install_fake_genai(monkeypatch)
    critic_input, validation = make_input()
    validation = CriticInputValidationResult.model_construct(
        **{**validation.model_dump(), "status": "insufficient_evidence",
           "limitations": ["Not enough validated evidence."]}
    )
    client = FakeClient([])

    with pytest.raises(GeminiCriticReviewToolError):
        GeminiCriticReviewTool(client=client).invoke(critic_input, validation)

    assert client.calls == []


def test_request_id_mismatch_is_rejected_before_api_call(monkeypatch):
    install_fake_genai(monkeypatch)
    critic_input, validation = make_input()
    validation = CriticInputValidationResult.model_construct(
        **{**validation.model_dump(), "request_id": "another-request"}
    )
    client = FakeClient([])

    with pytest.raises(GeminiCriticReviewToolError):
        GeminiCriticReviewTool(client=client).invoke(critic_input, validation)

    assert client.calls == []


def test_unknown_evidence_id_in_gemini_response_is_retried(monkeypatch):
    install_fake_genai(monkeypatch)
    critic_input, validation = make_input()
    invalid = json.loads(valid_review_json())
    invalid["supporting_evidence_ids"] = ["invented-id"]
    client = FakeClient([json.dumps(invalid), valid_review_json()])

    result = GeminiCriticReviewTool(client=client, retry_delay_seconds=0).invoke(
        critic_input, validation
    )

    assert result.supporting_evidence_ids == ["acoustic-001"]
    assert len(client.calls) == 2


def test_payload_does_not_include_audio_file_path():
    critic_input, _ = make_input()

    payload = _build_review_payload(critic_input)
    serialized = json.dumps(payload)

    assert "selected_audio_path" not in serialized
    assert "/private/audio/" not in serialized
    assert "acoustic-001" in serialized
    assert "linguistic-001" in serialized


def test_gemini_cannot_return_unrecognized_request_id(monkeypatch):
    install_fake_genai(monkeypatch)
    critic_input, validation = make_input()
    invalid = json.loads(valid_review_json())
    invalid["request_id"] = "wrong-request"
    client = FakeClient([json.dumps(invalid), json.dumps(invalid)])

    with pytest.raises(GeminiCriticReviewToolError):
        GeminiCriticReviewTool(client=client, retry_delay_seconds=0).invoke(
            critic_input, validation
        )

    assert len(client.calls) == 2
