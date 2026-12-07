"""Deterministic validation for Reporting Agent inputs.

This tool does not generate report text and does not alter any upstream result.
It checks request identity, Critic-result consistency, and whether the
upstream status permits a report to be generated.
"""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from models.reporting_models import ReportInput, ReportInputValidationResult


class ReportInputValidationTool:
    """Validate the three upstream results required by the Reporting Agent."""

    def invoke(self, report_input: ReportInput | dict[str, Any]) -> ReportInputValidationResult:
        try:
            data = (
                report_input
                if isinstance(report_input, ReportInput)
                else ReportInput.model_validate(report_input)
            )
        except ValidationError as exc:
            request_id = "invalid_request"
            if isinstance(report_input, dict):
                candidate = report_input.get("request_id")
                if isinstance(candidate, str) and candidate.strip():
                    request_id = candidate.strip()
            return ReportInputValidationResult(
                status="invalid_input",
                request_id=request_id,
                issues=[f"Input schema validation failed: {error['msg']}" for error in exc.errors()[:20]],
            )
        except (TypeError, ValueError) as exc:
            return ReportInputValidationResult(
                status="invalid_input",
                request_id="invalid_request",
                issues=[f"Invalid Reporting Agent input: {exc}"],
            )

        issues: list[str] = []
        warnings: list[str] = []
        limitations: list[str] = []

        critic = data.critic_result
        decision = critic.decision
        classification = critic.classification_result

        # The Critic result is the authority for whether the prediction may
        # be presented as accepted. Check its nested contracts defensively.
        if critic.request_id != data.request_id:
            issues.append("CriticResult request_id does not match ReportInput request_id.")

        if critic.status != critic.input_validation.status and critic.status not in {
            "accepted", "review_required"
        }:
            # The Critic's final status is allowed to differ from its input
            # validation status after Gemini review/decision.
            warnings.append("Critic final status differs from its input-validation status; the final Critic decision remains authoritative.")

        if critic.status in {"accepted", "review_required", "insufficient_evidence"}:
            if decision is None:
                issues.append("CriticResult has no decision despite having a non-failure final status.")
            elif decision.status != critic.status:
                issues.append("CriticResult status does not match its nested decision status.")

        if decision is not None and decision.request_id != data.request_id:
            issues.append("Critic decision request_id does not match ReportInput request_id.")

        if classification.request_id != data.request_id:
            issues.append("Classification result request_id does not match ReportInput request_id.")

        if critic.status == "accepted":
            if decision is None or decision.prediction_supported is not True:
                issues.append("An accepted Critic result must contain a decision that supports the prediction.")
            if not classification.predicted_accent:
                issues.append("An accepted Critic result must preserve a classifier prediction.")
            if classification.status != "success":
                issues.append("An accepted Critic result cannot contain a non-success classifier result.")

        elif critic.status == "review_required":
            warnings.append("The classifier prediction is provisional and must not be presented as Critic-accepted.")
            limitations.append("Manual review is required before treating the accent prediction as validated.")

        elif critic.status == "insufficient_evidence":
            limitations.extend(critic.limitations or ["The Critic Agent determined that the available evidence is insufficient."])

        elif critic.status == "terminal_failure":
            if critic.error is None:
                issues.append("A terminal Critic failure must include its structured error.")
            else:
                limitations.append(critic.error.user_message)

        # Upstream technical failures are not evidence insufficiency. Surface
        # them as technical issues rather than silently generating a normal report.
        for label, result in (
            ("Acoustic analysis", data.acoustic_analysis_result),
            ("Linguistic analysis", data.linguistic_analysis_result),
        ):
            if result.request_id != data.request_id:
                issues.append(f"{label} request_id does not match ReportInput request_id.")
            if getattr(result, "status", None) in {"retryable_failure", "terminal_failure"}:
                error = getattr(result, "error", None)
                detail = getattr(error, "message", None) if error is not None else None
                issues.append(f"{label} ended in a technical failure" + (f": {detail}" if detail else "."))
            elif getattr(result, "status", None) in {"limited", "review_required", "no_useful_indicators"}:
                warnings.append(f"{label} returned limited or review-required results.")
            elif getattr(result, "status", None) == "insufficient_evidence":
                limitations.append(f"{label} reported insufficient evidence.")

        if issues:
            status = "terminal_failure" if critic.status == "terminal_failure" else "invalid_input"
        elif critic.status == "insufficient_evidence":
            status = "insufficient_evidence"
        else:
            status = "success"

        return ReportInputValidationResult(
            status=status,
            request_id=data.request_id,
            issues=issues,
            warnings=warnings,
            limitations=limitations,
        )

    __call__ = invoke


def validate_report_input(
    report_input: ReportInput | dict[str, Any],
) -> ReportInputValidationResult:
    """Convenience function for direct use and tests."""
    return ReportInputValidationTool().invoke(report_input)
