"""Mocked unit tests for the Gemini Report Generation Tool."""
import json
import sys
import types
from types import SimpleNamespace

import pytest

from tools.reporting.report_generation_tool import (
    ReportGenerationError,
    ReportGenerationTool,
    ReportNarrative,
)


class FakeConfig:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class FakeModels:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return SimpleNamespace(text=json.dumps(response))


class FakeClient:
    def __init__(self, responses):
        self.models = FakeModels(responses)


def install_fake_genai_types(monkeypatch):
    google = types.ModuleType("google")
    genai = types.ModuleType("google.genai")
    genai_types = types.ModuleType("google.genai.types")
    genai_types.GenerateContentConfig = FakeConfig
    genai.types = genai_types
    google.genai = genai
    monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setitem(sys.modules, "google.genai", genai)
    monkeypatch.setitem(sys.modules, "google.genai.types", genai_types)


def good_response():
    return {
        "summary": "The supplied findings are summarized without changing the prediction.",
        "critic_summary": "The Critic reviewed the supplied evidence.",
        "critic_findings": ["The acoustic evidence was considered."],
        "critic_concerns": [],
        "recommendations": ["Use a longer sample if additional confidence is needed."],
    }


def test_narrative_schema_rejects_unexpected_prediction_field():
    with pytest.raises(Exception):
        ReportNarrative.model_validate({**good_response(), "predicted_accent": "Canadian"})


def test_generation_uses_gemini_25_flash_and_response_schema(monkeypatch):
    install_fake_genai_types(monkeypatch)
    client = FakeClient([good_response()])
    tool = ReportGenerationTool(client=client, max_attempts=1)
    narrative = tool._generate_narrative({"request_id": "req_1"})
    assert "without changing" in narrative.summary
    call = client.models.calls[0]
    assert call["model"] == "gemini-2.5-flash"
    assert call["config"].kwargs["response_schema"] is ReportNarrative
    assert call["config"].kwargs["temperature"] == 0.2


def test_generation_retries_invalid_structured_response(monkeypatch):
    install_fake_genai_types(monkeypatch)
    client = FakeClient([
        {"summary": "", "critic_summary": "invalid"},
        good_response(),
    ])
    tool = ReportGenerationTool(client=client, max_attempts=2, retry_delay_seconds=0)
    assert tool._generate_narrative({"request_id": "req_1"}).summary.startswith("The supplied")
    assert len(client.models.calls) == 2


def test_generation_raises_after_two_failed_attempts(monkeypatch):
    install_fake_genai_types(monkeypatch)
    client = FakeClient([RuntimeError("network"), RuntimeError("network")])
    tool = ReportGenerationTool(client=client, max_attempts=2, retry_delay_seconds=0)
    with pytest.raises(ReportGenerationError):
        tool._generate_narrative({"request_id": "req_1"})
    assert len(client.models.calls) == 2


def test_attempt_limit_must_be_one_or_two():
    with pytest.raises(ValueError):
        ReportGenerationTool(client=FakeClient([]), max_attempts=3)
