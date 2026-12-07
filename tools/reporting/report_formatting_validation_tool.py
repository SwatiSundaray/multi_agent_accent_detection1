from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, ValidationError

from models.reporting_models import (
    ReportingResult,
    ReportFormattingValidationResult,
)


class ReportFormattingValidationTool:
    """
    Deterministically validates and formats the generated report.

    Responsibilities:
    1. Validate the ReportingResult Pydantic model.
    2. Check that the report request ID matches the original input.
    3. Ensure the Critic decision has not been changed.
    4. Ensure the predicted accent has not been modified.
    5. Check evidence IDs against the aggregated evidence.
    6. Serialize the validated report into JSON for Streamlit.
    """

    def __init__(self, indent: int = 2):
        self.indent = indent

    @staticmethod
    def _get_value(obj: Any, field: str, default: Any = None) -> Any:
        """Read a field from either a Pydantic model or dictionary."""
        if isinstance(obj, dict):
            return obj.get(field, default)
        return getattr(obj, field, default)

    @staticmethod
    def _to_dict(obj: Any) -> dict[str, Any]:
        """Convert a Pydantic model or dictionary into a dictionary."""
        if isinstance(obj, BaseModel):
            return obj.model_dump(mode="json")

        if isinstance(obj, dict):
            return obj

        raise TypeError(
            "Expected a Pydantic model or dictionary."
        )

    @staticmethod
    def _extract_evidence_ids(items: Any) -> set[str]:
        """Extract evidence IDs from evidence objects or ID strings."""
        evidence_ids: set[str] = set()

        if not items:
            return evidence_ids

        for item in items:
            if isinstance(item, str):
                evidence_ids.add(item)
            else:
                evidence_id = (
                    item.get("evidence_id")
                    if isinstance(item, dict)
                    else getattr(item, "evidence_id", None)
                )

                if evidence_id:
                    evidence_ids.add(evidence_id)

        return evidence_ids

    def _validate_request_id(
        self,
        report: Any,
        report_input: Any,
        issues: list[str],
    ) -> None:
        report_request_id = self._get_value(
            report, "request_id"
        )
        input_request_id = self._get_value(
            report_input, "request_id"
        )

        if not report_request_id:
            issues.append("Report is missing request_id.")
        elif report_request_id != input_request_id:
            issues.append(
                "Report request_id does not match the original input."
            )

    def _validate_critic_status(
        self,
        report: Any,
        report_input: Any,
        issues: list[str],
    ) -> None:
        critic_result = self._get_value(
            report_input, "critic_result"
        )

        if critic_result is None:
            issues.append("Original Critic result is missing.")
            return

        critic_status = self._get_value(
            critic_result, "status"
        )
        report_critic_status = self._get_value(
            report, "critic_status"
        )

        if report_critic_status != critic_status:
            issues.append(
                "Report critic_status does not match the original "
                "Critic decision."
            )

    def _validate_prediction(
        self,
        report: Any,
        report_input: Any,
        issues: list[str],
    ) -> None:
        critic_result = self._get_value(
            report_input, "critic_result"
        )

        if critic_result is None:
            return

        classification_result = self._get_value(
            critic_result, "classification_result"
        )

        # Some CriticResult contracts preserve the classifier result
        # under classification_result. Others expose it directly.
        if classification_result is None:
            classification_result = self._get_value(
                critic_result, "original_classification_result"
            )

        if classification_result is None:
            issues.append(
                "Original classification result is unavailable "
                "for prediction verification."
            )
            return

        original_prediction = self._get_value(
            classification_result, "predicted_accent"
        )
        critic_status = self._get_value(
            critic_result, "status"
        )

        report_prediction = self._get_value(
            report, "predicted_accent"
        )

        if critic_status == "accepted":
            if report_prediction != original_prediction:
                issues.append(
                    "Report prediction differs from the original "
                    "classifier prediction."
                )

        elif critic_status == "review_required":
            # A prediction awaiting review must not be displayed
            # as a confirmed report prediction.
            if report_prediction is not None:
                issues.append(
                    "A review_required report must not expose "
                    "a confirmed predicted_accent."
                )

            original_report_prediction = self._get_value(
                report, "original_classifier_prediction"
            )

            if original_report_prediction != original_prediction:
                issues.append(
                    "The provisional classifier prediction was "
                    "not preserved correctly."
                )

        elif critic_status in {
            "insufficient_evidence",
            "terminal_failure",
        }:
            if report_prediction is not None:
                issues.append(
                    f"A Critic status of '{critic_status}' must not "
                    "contain a predicted_accent."
                )

    def _validate_evidence(
        self,
        report: Any,
        aggregation_result: Any,
        issues: list[str],
    ) -> None:
        if aggregation_result is None:
            issues.append("Evidence aggregation result is missing.")
            return

        available_ids: set[str] = set()

        for field in (
            "supporting_evidence",
            "conflicting_evidence",
            "contextual_evidence",
        ):
            items = self._get_value(
                aggregation_result, field, []
            )
            available_ids.update(
                self._extract_evidence_ids(items)
            )

        if not available_ids:
            # An empty evidence inventory is allowed only when
            # the report itself contains no evidence references.
            available_ids = set()

        report_evidence_ids: set[str] = set()

        for field in (
            "supporting_evidence",
            "conflicting_evidence",
        ):
            items = self._get_value(report, field, [])
            report_evidence_ids.update(
                self._extract_evidence_ids(items)
            )

        unknown_ids = report_evidence_ids - available_ids

        if unknown_ids:
            issues.append(
                "Report contains evidence IDs not present in the "
                f"aggregation result: {sorted(unknown_ids)}"
            )

        supporting_ids = self._extract_evidence_ids(
            self._get_value(report, "supporting_evidence", [])
        )
        conflicting_ids = self._extract_evidence_ids(
            self._get_value(report, "conflicting_evidence", [])
        )

        overlap = supporting_ids & conflicting_ids

        if overlap:
            issues.append(
                "Evidence cannot be both supporting and conflicting: "
                f"{sorted(overlap)}"
            )

    def invoke(
        self,
        report: ReportingResult,
        report_input: Any,
        aggregation_result: Any,
    ) -> ReportFormattingValidationResult:
        """
        Validate and serialize a generated report.

        Args:
            report: Generated ReportingResult.
            report_input: Original validated Reporting Agent input.
            aggregation_result: Evidence aggregation output.

        Returns:
            ReportFormattingValidationResult
        """
        issues: list[str] = []
        warnings: list[str] = []

        # 1. Validate the Pydantic report schema.
        try:
            report_data = self._to_dict(report)
            validated_report = ReportingResult.model_validate(
                report_data
            )
        except (ValidationError, TypeError, ValueError) as exc:
            return ReportFormattingValidationResult(
                status="invalid_report",
                request_id=str(
                    self._get_value(report_input, "request_id", "unknown")
                ),
                issues=[f"Report schema validation failed: {exc}"],
            )

        # 2. Check request ID.
        self._validate_request_id(
            validated_report,
            report_input,
            issues,
        )

        # 3. Check Critic status.
        self._validate_critic_status(
            validated_report,
            report_input,
            issues,
        )

        # 4. Check prediction preservation.
        self._validate_prediction(
            validated_report,
            report_input,
            issues,
        )

        # 5. Check evidence traceability.
        self._validate_evidence(
            validated_report,
            aggregation_result,
            issues,
        )

        request_id = self._get_value(
            validated_report, "request_id", "unknown"
        )

        if issues:
            return ReportFormattingValidationResult(
                status="invalid_report",
                request_id=request_id,
                issues=issues,
                warnings=warnings,
            )

        # 6. Serialize only after all checks pass.
        formatted_report = validated_report.model_dump(
            mode="json"
        )

        json_output = json.dumps(
            formatted_report,
            indent=self.indent,
            ensure_ascii=False,
        )

        return ReportFormattingValidationResult(
            status="success",
            request_id=request_id,
            formatted_report=formatted_report,
            json_output=json_output,
            warnings=warnings,
        )

    __call__ = invoke


def format_and_validate_report(
    report: ReportingResult,
    report_input: Any,
    aggregation_result: Any,
) -> ReportFormattingValidationResult:
    """Convenience function for direct tool usage."""
    tool = ReportFormattingValidationTool()

    return tool.invoke(
        report=report,
        report_input=report_input,
        aggregation_result=aggregation_result,
    )