"""Critic Agent orchestration.

Pipeline:
    1. Validate structured input (deterministic).
    2. If validation succeeds, request Gemini's structured review.
       GeminiCriticReviewTool owns the retry policy: max two attempts total.
    3. Apply deterministic decision rules.
    4. Return CriticResult while preserving the original classification result.

The agent never opens or receives raw audio. It can be called directly or
wrapped as a LangGraph node via ``__call__``/``invoke``.
"""

from __future__ import annotations

import logging
from typing import Any

from models.critic_models import (
    CriticDecisionResult,
    CriticError,
    CriticErrorCode,
    CriticInput,
    CriticInputValidationResult,
    CriticResult,
)
from tools.critic.critic_decision_tool import CriticDecisionTool
from tools.critic.critic_input_validation_tool import CriticInputValidationTool
from tools.critic.gemini_critic_review_tool import (
    GeminiCriticReviewTool,
    GeminiCriticReviewToolError,
)

logger = logging.getLogger(__name__)
COMPONENT_NAME = "critic_agent"


class CriticAgent:
    """Coordinate the three Critic tools and return a Reporting-ready result.

    All tools are injectable so the orchestration can be unit-tested without
    making a Gemini API call. In production, the default Gemini tool performs
    one retry after a retryable failure (two attempts maximum).
    """

    def __init__(
        self,
        *,
        input_validation_tool: Any | None = None,
        gemini_review_tool: Any | None = None,
        decision_tool: Any | None = None,
    ) -> None:
        self.input_validation_tool = input_validation_tool or CriticInputValidationTool()
        self.gemini_review_tool = gemini_review_tool or GeminiCriticReviewTool()
        self.decision_tool = decision_tool or CriticDecisionTool()

    def invoke(self, critic_input: CriticInput) -> CriticResult:
        """Run the Critic pipeline and return a typed, controlled outcome."""
        request_id = critic_input.request_id
        validation: CriticInputValidationResult
        review = None
        decision: CriticDecisionResult | None = None
        attempt_count = 0
        error: CriticError | None = None

        # Stage 1: deterministic input validation.
        try:
            validation = self.input_validation_tool.invoke(critic_input)
        except Exception as exc:  # unexpected tool failure, not an evidence judgement
            logger.exception("Critic input validation crashed: request_id=%s", request_id)
            validation = CriticInputValidationResult(
                status="terminal_failure",
                request_id=request_id,
                issues=[f"Input validation tool failed: {type(exc).__name__}: {exc}"],
            )
            error = CriticError(
                component=COMPONENT_NAME,
                error_code=CriticErrorCode.UNEXPECTED_ERROR,
                message=f"Input validation tool failed: {type(exc).__name__}: {exc}",
                user_message="The Critic could not validate the supplied evidence.",
                retryable=False,
            )

        # Stage 2: Gemini review only for fully validated input. Retry happens
        # inside GeminiCriticReviewTool; do not retry here as well.
        if validation.status == "success" and error is None:
            try:
                review = self.gemini_review_tool.invoke(critic_input, validation)
                reported_attempts = getattr(self.gemini_review_tool, "last_attempt_count", 1)
                attempt_count = reported_attempts if isinstance(reported_attempts, int) else 1
            except GeminiCriticReviewToolError as exc:
                error = exc.error
                attempt_count = int(error.details.get("attempt_count", 0) or 0)
                logger.warning(
                    "Gemini review failed: request_id=%s code=%s attempts=%s",
                    request_id,
                    error.error_code,
                    attempt_count,
                )
            except Exception as exc:
                logger.exception("Unexpected Gemini tool failure: request_id=%s", request_id)
                error = CriticError(
                    component=COMPONENT_NAME,
                    error_code=CriticErrorCode.UNEXPECTED_ERROR,
                    message=f"Gemini review tool failed: {type(exc).__name__}: {exc}",
                    user_message="The Critic could not complete its evidence review.",
                    retryable=False,
                )
                attempt_count = 1

        # Stage 3: deterministic decision. For validation failures, the
        # decision tool short-circuits without needing a Gemini review.
        try:
            decision = self.decision_tool.invoke(critic_input, validation, review)
        except Exception as exc:
            logger.exception("Critic decision tool crashed: request_id=%s", request_id)
            error = CriticError(
                component=COMPONENT_NAME,
                error_code=CriticErrorCode.UNEXPECTED_ERROR,
                message=f"Critic decision tool failed: {type(exc).__name__}: {exc}",
                user_message="The Critic could not finalize its assessment.",
                retryable=False,
            )

        # A failed Gemini call is a technical failure, not an evidence
        # insufficiency result. Do not disguise it as a review judgement.
        if error is not None:
            return CriticResult(
                status="terminal_failure",
                request_id=request_id,
                classification_result=critic_input.classification_result,
                input_validation=validation,
                gemini_review=review,
                decision=None,
                attempt_count=min(max(attempt_count, 0), 2),
                warnings=validation.warnings,
                limitations=validation.limitations,
                error=error,
            )

        assert decision is not None
        final_status = decision.status
        if final_status == "terminal_failure":
            error = CriticError(
                component=COMPONENT_NAME,
                error_code=CriticErrorCode.INVALID_INPUT,
                message=decision.assessment_summary,
                user_message="The Critic could not safely complete this assessment.",
                retryable=False,
            )
            return CriticResult(
                status="terminal_failure",
                request_id=request_id,
                classification_result=critic_input.classification_result,
                input_validation=validation,
                gemini_review=review,
                decision=None,
                attempt_count=min(max(attempt_count, 0), 2),
                warnings=validation.warnings,
                limitations=validation.limitations,
                error=error,
            )

        return CriticResult(
            status=final_status,
            request_id=request_id,
            classification_result=critic_input.classification_result,
            input_validation=validation,
            gemini_review=review,
            decision=decision,
            attempt_count=min(max(attempt_count, 0), 2),
            warnings=validation.warnings,
            limitations=validation.limitations,
            error=None,
        )

    __call__ = invoke
