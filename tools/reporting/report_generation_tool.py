"""Gemini-assisted narrative generation for the Reporting Agent.

Gemini writes explanatory text only. Status, accent prediction, confidence,
evidence roles, and evidence IDs are derived deterministically from upstream
models and are never generated or changed by the LLM.
"""
from __future__ import annotations

import json
import os
import time
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from models.reporting_models import (
    CriticAssessmentSummary,
    EvidenceAggregationResult,
    ReportInput,
    ReportInputValidationResult,
    ReportingResult,
)


class ReportNarrative(BaseModel):
    """Fields Gemini is permitted to write."""
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    summary: str = Field(min_length=1, max_length=3000)
    critic_summary: str = Field(min_length=1, max_length=2000)
    critic_findings: list[str] = Field(default_factory=list, max_length=20)
    critic_concerns: list[str] = Field(default_factory=list, max_length=20)
    recommendations: list[str] = Field(default_factory=list, max_length=30)


class ReportGenerationError(RuntimeError):
    """Raised when Gemini cannot produce a valid report narrative."""


SYSTEM_INSTRUCTION = """
You are a neutral technical report writer for an English accent analysis system.
Use only the supplied structured information. You are not an accent classifier.
Never infer, select, or change an accent, confidence value, evidence ID, or
Critic decision. Do not invent measurements, observations, or demographic facts.
Explain acoustic and linguistic findings separately. Mention uncertainty and
limitations. Treat linguistic indicators as contextual and potentially ambiguous.
A review_required prediction is provisional; insufficient_evidence means no
reliable conclusion; terminal_failure means a technical failure prevented a
valid conclusion. Recommendations must be practical and evidence-aware.
Return only the requested structured fields.
""".strip()


def _get(obj: Any, field: str, default: Any = None) -> Any:
    return getattr(obj, field, default) if obj is not None else default


def _clean(values: Any) -> list[str]:
    if not values:
        return []
    return list(dict.fromkeys(str(v).strip() for v in values if str(v).strip()))


def _critic_summary(report_input: ReportInput) -> CriticAssessmentSummary:
    critic = report_input.critic_result
    decision = critic.decision
    review = critic.gemini_review
    if decision is not None:
        summary = _get(decision, "assessment_summary") or _get(decision, "summary") or f"Critic status: {critic.status}."
        findings = _clean(_get(decision, "findings", []))
        concerns = _clean(_get(decision, "concerns", []))
        supported = _get(decision, "prediction_supported")
        confidence = _get(decision, "confidence_assessment", "not_assessable")
        requires_review = bool(_get(decision, "requires_review", critic.status != "accepted"))
    else:
        error = critic.error
        summary = _get(error, "user_message") or f"Critic status: {critic.status}."
        findings = _clean(_get(review, "findings", []))
        concerns = _clean(_get(review, "concerns", []))
        supported = None
        confidence = _get(review, "confidence_assessment", "not_assessable")
        requires_review = True
    return CriticAssessmentSummary(
        status=critic.status,
        prediction_supported=supported,
        confidence_assessment=confidence,
        summary=str(summary)[:2000],
        findings=findings[:20],
        concerns=concerns[:20],
        requires_review=requires_review,
    )


def _payload(report_input: ReportInput, validation: ReportInputValidationResult,
             aggregation: EvidenceAggregationResult) -> dict[str, Any]:
    classification = report_input.critic_result.classification_result
    return {
        "request_id": report_input.request_id,
        "critic_status": report_input.critic_result.status,
        "critic_decision": report_input.critic_result.decision.model_dump(mode="json")
            if report_input.critic_result.decision is not None else None,
        "classifier_context": {
            "predicted_accent": classification.predicted_accent,
            "confidence_band": classification.confidence_band,
            "explanation": classification.explanation,
            "warnings": classification.warnings,
            "limitations": classification.limitations,
        },
        "input_validation": validation.model_dump(mode="json"),
        "acoustic_findings": [x.model_dump(mode="json") for x in aggregation.acoustic_findings],
        "linguistic_findings": [x.model_dump(mode="json") for x in aggregation.linguistic_findings],
        "supporting_evidence": [x.model_dump(mode="json") for x in aggregation.supporting_evidence],
        "conflicting_evidence": [x.model_dump(mode="json") for x in aggregation.conflicting_evidence],
        "contextual_evidence": [x.model_dump(mode="json") for x in aggregation.contextual_evidence],
        "limitations": aggregation.limitations,
        "warnings": aggregation.warnings,
    }


class ReportGenerationTool:
    """Generate a report using Gemini 2.5 Flash and validated upstream data.

    Inject ``client`` for tests. Otherwise the tool reads GEMINI_API_KEY and
    creates a google-genai client. A single retry is allowed by default.
    """
    def __init__(self, client: Any | None = None, *, api_key: str | None = None,
                 model_name: str = "gemini-2.5-flash", max_attempts: int = 2,
                 retry_delay_seconds: float = 0.5) -> None:
        if max_attempts not in (1, 2):
            raise ValueError("max_attempts must be 1 or 2.")
        self.client = client
        self.model_name = model_name
        self.max_attempts = max_attempts
        self.retry_delay_seconds = max(0.0, retry_delay_seconds)
        if self.client is None:
            key = api_key or os.getenv("GEMINI_API_KEY")
            if not key:
                raise ReportGenerationError("GEMINI_API_KEY is not configured.")
            try:
                from google import genai
            except ImportError as exc:
                raise ReportGenerationError("Install google-genai to use report generation.") from exc
            self.client = genai.Client(api_key=key)

    def _generate_narrative(self, payload: dict[str, Any]) -> ReportNarrative:
        try:
            from google.genai import types
        except ImportError as exc:
            raise ReportGenerationError("google-genai is required for Gemini generation.") from exc
        last_error: Exception | None = None
        for attempt in range(self.max_attempts):
            try:
                response = self.client.models.generate_content(
                    model=self.model_name,
                    contents=json.dumps(payload, ensure_ascii=False),
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_INSTRUCTION,
                        temperature=0.2,
                        response_mime_type="application/json",
                        response_schema=ReportNarrative,
                    ),
                )
                text = _get(response, "text")
                if not text:
                    raise ValueError("Gemini returned an empty response.")
                return ReportNarrative.model_validate_json(text)
            except (ValidationError, ValueError, json.JSONDecodeError) as exc:
                last_error = exc
            except Exception as exc:  # SDK/network exceptions may be transient.
                last_error = exc
            if attempt + 1 < self.max_attempts and self.retry_delay_seconds:
                time.sleep(self.retry_delay_seconds)
        raise ReportGenerationError(
            f"Gemini report generation failed after {self.max_attempts} attempt(s): {last_error}"
        ) from last_error

    def invoke(self, report_input: ReportInput,
               validation_result: ReportInputValidationResult,
               aggregation_result: EvidenceAggregationResult) -> ReportingResult:
        request_id = report_input.request_id
        if validation_result.request_id != request_id:
            raise ValueError("Validation result request_id does not match report input.")
        if aggregation_result.request_id != request_id:
            raise ValueError("Aggregation result request_id does not match report input.")
        if validation_result.status == "invalid_input":
            raise ValueError("Cannot generate a report from invalid input.")

        critic = report_input.critic_result
        classification = critic.classification_result
        critic_assessment = _critic_summary(report_input)
        report_status = "success" if critic.status == "accepted" else critic.status

        # Terminal failures are reported deterministically: no LLM call is
        # necessary and the technical error is not misrepresented as evidence.
        if report_status == "terminal_failure":
            narrative = ReportNarrative(
                summary="The analysis could not be completed because a technical failure occurred. No validated accent conclusion is available.",
                critic_summary=critic_assessment.summary,
                critic_findings=critic_assessment.findings,
                critic_concerns=critic_assessment.concerns,
                recommendations=["Retry the analysis after resolving the reported technical issue."],
            )
        else:
            narrative = self._generate_narrative(_payload(report_input, validation_result, aggregation_result))

        # Only a Critic-accepted prediction can populate predicted_accent.
        predicted_accent = classification.predicted_accent if report_status == "success" else None
        confidence_band = (
            classification.confidence_band
            if report_status in {"success", "review_required"} else None
        )
        critic_assessment = critic_assessment.model_copy(update={
            "summary": narrative.critic_summary,
            "findings": narrative.critic_findings,
            "concerns": narrative.critic_concerns,
        })

        limitations = list(dict.fromkeys(
            validation_result.limitations + aggregation_result.limitations
            + list(classification.limitations or [])
        ))
        warnings = list(dict.fromkeys(
            validation_result.warnings + aggregation_result.warnings
            + list(classification.warnings or [])
        ))
        if report_status == "review_required":
            limitations.append("The classifier prediction is provisional and requires manual review.")
        elif report_status == "insufficient_evidence":
            limitations.append("The available evidence does not support a reliable accent conclusion.")
        elif report_status == "terminal_failure":
            limitations.append("A technical failure prevented validation of an accent conclusion.")

        return ReportingResult(
            request_id=request_id,
            report_status=report_status,
            predicted_accent=predicted_accent,
            confidence_band=confidence_band,
            original_classifier_prediction=classification.predicted_accent,
            summary=narrative.summary,
            acoustic_findings=aggregation_result.acoustic_findings,
            linguistic_findings=aggregation_result.linguistic_findings,
            supporting_evidence=aggregation_result.supporting_evidence,
            conflicting_evidence=aggregation_result.conflicting_evidence,
            critic_assessment=critic_assessment,
            limitations=list(dict.fromkeys(limitations)),
            recommendations=narrative.recommendations,
            warnings=warnings,
        )

    __call__ = invoke


def generate_report(report_input: ReportInput,
                    validation_result: ReportInputValidationResult,
                    aggregation_result: EvidenceAggregationResult,
                    **kwargs: Any) -> ReportingResult:
    """Convenience wrapper around :class:`ReportGenerationTool`."""
    return ReportGenerationTool(**kwargs).invoke(
        report_input, validation_result, aggregation_result
    )
