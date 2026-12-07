"""Gemini-powered evidence review for the Critic Agent.

This tool reviews structured outputs only. It never reads or opens audio files.
The tool returns a validated ``GeminiCriticReview`` or raises
``GeminiCriticReviewToolError`` with a structured ``CriticError``.
"""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any

from pydantic import ValidationError

from models.critic_models import (
    CriticError,
    CriticErrorCode,
    CriticInput,
    CriticInputValidationResult,
    GeminiCriticReview,
)

logger = logging.getLogger(__name__)

COMPONENT_NAME = "gemini_critic_review_tool"
DEFAULT_MODEL = "gemini-2.5-flash"
MAX_ATTEMPTS = 2  # Initial request plus one retry.

SYSTEM_INSTRUCTIONS = """You are the Critic Agent in an English accent analysis system.
Your role is to audit the justification of an existing accent classification,
not to perform a new accent classification.

Rules:
1. Do not generate, change, or guess the predicted accent.
2. Do not generate a new confidence probability or numeric score.
3. Assess whether the supplied acoustic and linguistic evidence supports,
   partially supports, or contradicts the existing prediction.
4. Give acoustic evidence greater weight than linguistic evidence. Linguistic
   patterns can be influenced by education, topic, context, and individual habits.
5. Consider evidence reliability, limitations, noise flags, segment coverage,
   contradictions, and whether the classifier's confidence band is justified.
6. Use only the supplied evidence IDs. Never invent evidence IDs or facts.
7. Do not infer anything from raw audio. No audio is supplied to you.
8. If evidence is insufficient or not assessable, say so explicitly.
9. Return only the requested structured response.
"""


class GeminiCriticReviewToolError(RuntimeError):
    """Exception carrying a machine-readable CriticError."""

    def __init__(self, error: CriticError):
        self.error = error
        super().__init__(error.message)


def _load_default_settings() -> tuple[str | None, str]:
    """Read existing project settings when available, otherwise environment."""
    api_key = os.getenv("GEMINI_API_KEY")
    model_name = os.getenv("GEMINI_CRITIC_MODEL", DEFAULT_MODEL)

    try:
        from config import settings as settings_module  # type: ignore

        api_key = api_key or getattr(settings_module, "gemini_api_key", None)
        model_name = getattr(
            settings_module,
            "gemini_critic_model",
            getattr(settings_module, "gemini_linguistic_model", model_name),
        )
    except (ImportError, AttributeError):
        pass

    return api_key, model_name


def _as_dict(value: Any) -> dict[str, Any]:
    """Convert a Pydantic model or mapping to a JSON-compatible dictionary."""
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, dict):
        return value
    raise TypeError(f"Expected a Pydantic model or dict, got {type(value).__name__}.")


def _build_review_payload(critic_input: CriticInput) -> dict[str, Any]:
    """Build a deliberately restricted payload; never include audio paths."""
    classification = critic_input.classification_result
    acoustic = critic_input.acoustic_analysis_result
    linguistic = critic_input.linguistic_analysis_result

    acoustic_evidence = []
    for item in acoustic.acoustic_evidence:
        acoustic_evidence.append(_as_dict(item))

    linguistic_evidence = []
    for item in linguistic.evidence:
        linguistic_evidence.append(_as_dict(item))

    return {
        "request_id": critic_input.request_id,
        "classification": {
            "status": classification.status,
            "predicted_accent": classification.predicted_accent,
            "confidence_band": classification.confidence_band,
            "hypotheses": [
                _as_dict(item) for item in classification.hypotheses
            ],
            "top_support_score": classification.top_support_score,
            "second_support_score": classification.second_support_score,
            "top_two_margin": classification.top_two_margin,
            "supporting_evidence_ids": classification.supporting_evidence_ids,
            "conflicting_evidence_ids": classification.conflicting_evidence_ids,
            "acoustic_reliability": classification.acoustic_reliability,
            "linguistic_reliability": classification.linguistic_reliability,
            "evidence_agreement": classification.evidence_agreement,
            "explanation": classification.explanation,
            "warnings": classification.warnings,
            "limitations": classification.limitations,
        },
        "acoustic_analysis": {
            "status": acoustic.status,
            "reliability_score": acoustic.reliability_score,
            "audio_quality_score": acoustic.audio_quality_score,
            "usable_speech_seconds": acoustic.usable_speech_seconds,
            "speech_ratio": acoustic.speech_ratio,
            "speaker_status": acoustic.speaker_status,
            "warnings": acoustic.warnings,
            "limitations": acoustic.limitations,
            "evidence": acoustic_evidence,
        },
        "linguistic_analysis": {
            "status": linguistic.status,
            "overall_quality": linguistic.overall_quality,
            "content_context": linguistic.content_context,
            "warnings": linguistic.warnings,
            "limitations": linguistic.limitations,
            "evidence": linguistic_evidence,
        },
        "evidence_inventory": [
            _as_dict(item) for item in critic_input.available_evidence
        ],
    }


def _error_code_for_exception(exc: Exception) -> tuple[CriticErrorCode, bool]:
    """Map common Google API failures to stable Critic error codes."""
    name = type(exc).__name__.lower()
    message = str(exc).lower()

    if isinstance(exc, (ValidationError, ValueError, TypeError, json.JSONDecodeError)):
        return CriticErrorCode.GEMINI_INVALID_RESPONSE, True
    if any(token in name or token in message for token in ("unauthorized", "authentication")):
        return CriticErrorCode.GEMINI_AUTHENTICATION_FAILED, False
    if any(token in name or token in message for token in ("permissiondenied", "permission denied", "forbidden")):
        return CriticErrorCode.GEMINI_PERMISSION_DENIED, False
    if any(token in name or token in message for token in ("notfound", "not found", "model not found")):
        return CriticErrorCode.GEMINI_MODEL_UNAVAILABLE, False
    if any(token in name or token in message for token in ("resourceexhausted", "rate limit", "429")):
        return CriticErrorCode.GEMINI_RATE_LIMITED, True
    if any(token in name or token in message for token in ("deadline", "timeout", "timed out")):
        return CriticErrorCode.GEMINI_TIMEOUT, True
    return CriticErrorCode.GEMINI_API_FAILED, True


class GeminiCriticReviewTool:
    """Call Gemini 2.5 Flash and validate its structured critic review.

    ``client`` is injectable for unit tests. Production use creates a
    ``google.genai.Client`` lazily, so importing this module does not require
    a configured API key.
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model_name: str | None = None,
        client: Any | None = None,
        max_attempts: int = MAX_ATTEMPTS,
        retry_delay_seconds: float = 0.5,
    ) -> None:
        configured_key, configured_model = _load_default_settings()
        self.api_key = api_key or configured_key
        self.model_name = model_name or configured_model or DEFAULT_MODEL
        self.client = client
        self.max_attempts = max(1, min(max_attempts, MAX_ATTEMPTS))
        self.retry_delay_seconds = max(0.0, retry_delay_seconds)

    def _get_client(self) -> Any:
        if self.client is not None:
            return self.client
        if not self.api_key:
            raise GeminiCriticReviewToolError(
                CriticError(
                    component=COMPONENT_NAME,
                    error_code=CriticErrorCode.GEMINI_API_KEY_MISSING,
                    message="Gemini API key is not configured.",
                    user_message="Gemini review is unavailable because the API key is missing.",
                    retryable=False,
                )
            )
        try:
            from google import genai

            self.client = genai.Client(api_key=self.api_key)
            return self.client
        except ImportError as exc:
            raise GeminiCriticReviewToolError(
                CriticError(
                    component=COMPONENT_NAME,
                    error_code=CriticErrorCode.GEMINI_API_FAILED,
                    message="The google-genai package is not installed.",
                    user_message="Gemini review dependencies are not installed.",
                    retryable=False,
                )
            ) from exc

    @staticmethod
    def _validate_preconditions(
        critic_input: CriticInput,
        validation_result: CriticInputValidationResult,
    ) -> None:
        if critic_input.request_id != validation_result.request_id:
            raise GeminiCriticReviewToolError(
                CriticError(
                    component=COMPONENT_NAME,
                    error_code=CriticErrorCode.INVALID_INPUT,
                    message="Critic input and validation result request IDs do not match.",
                    user_message="The Critic review input is inconsistent.",
                    retryable=False,
                )
            )
        if validation_result.status != "success":
            raise GeminiCriticReviewToolError(
                CriticError(
                    component=COMPONENT_NAME,
                    error_code=CriticErrorCode.INVALID_INPUT,
                    message=(
                        "Gemini review cannot run because input validation status is "
                        f"'{validation_result.status}'."
                    ),
                    user_message="The evidence input did not pass validation.",
                    retryable=False,
                    details={"validation_status": validation_result.status},
                )
            )

    def invoke(
        self,
        critic_input: CriticInput,
        validation_result: CriticInputValidationResult,
    ) -> GeminiCriticReview:
        """Generate one structured review, retrying once on retryable errors."""
        self._validate_preconditions(critic_input, validation_result)
        client = self._get_client()
        payload = _build_review_payload(critic_input)
        allowed_ids = {item.evidence_id for item in critic_input.available_evidence}

        prompt = (
            SYSTEM_INSTRUCTIONS
            + "\n\nReview the following structured case. Return a GeminiCriticReview.\n"
            + json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        )

        last_error: Exception | None = None
        for attempt in range(1, self.max_attempts + 1):
            try:
                from google.genai import types

                response = client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=0.1,
                        response_mime_type="application/json",
                        response_schema=GeminiCriticReview,
                    ),
                )
                response_text = getattr(response, "text", None)
                if not response_text or not response_text.strip():
                    raise ValueError("Gemini returned an empty response.")

                review = GeminiCriticReview.model_validate_json(response_text)
                if review.request_id != critic_input.request_id:
                    raise ValueError("Gemini response request_id does not match the input.")

                returned_ids = (
                    set(review.supporting_evidence_ids)
                    | set(review.conflicting_evidence_ids)
                    | set(review.unsupported_evidence_ids)
                )
                unknown_ids = returned_ids - allowed_ids
                if unknown_ids:
                    raise ValueError(
                        "Gemini returned evidence IDs not present in the validated inventory: "
                        + ", ".join(sorted(unknown_ids))
                    )
                return review

            except GeminiCriticReviewToolError:
                raise
            except Exception as exc:  # SDK errors vary by google-genai version.
                last_error = exc
                code, retryable = _error_code_for_exception(exc)
                logger.warning(
                    "Gemini critic review failed (attempt %s/%s): %s",
                    attempt,
                    self.max_attempts,
                    type(exc).__name__,
                )
                if not retryable or attempt >= self.max_attempts:
                    break
                if self.retry_delay_seconds:
                    time.sleep(self.retry_delay_seconds)

        assert last_error is not None
        code, retryable = _error_code_for_exception(last_error)
        if retryable and self.max_attempts > 1:
            code = CriticErrorCode.RETRY_LIMIT_REACHED
        raise GeminiCriticReviewToolError(
            CriticError(
                component=COMPONENT_NAME,
                error_code=code,
                message=f"Gemini critic review failed: {type(last_error).__name__}: {last_error}",
                user_message="The Critic could not complete the Gemini evidence review.",
                retryable=retryable,
                details={"attempt_count": self.max_attempts, "model": self.model_name},
            )
        ) from last_error

    __call__ = invoke


# Functional entry point, convenient for LangGraph nodes.
def gemini_critic_review(
    critic_input: CriticInput,
    validation_result: CriticInputValidationResult,
    *,
    api_key: str | None = None,
    model_name: str | None = None,
    client: Any | None = None,
) -> GeminiCriticReview:
    return GeminiCriticReviewTool(
        api_key=api_key,
        model_name=model_name,
        client=client,
    ).invoke(critic_input, validation_result)
