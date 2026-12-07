from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from tools.reporting.report_input_validation_tool import (
    ReportInputValidationTool,
)
from tools.reporting.evidence_aggregation_tool import (
    EvidenceAggregationTool,
)
from tools.reporting.report_generation_tool import (
    ReportGenerationTool,
)
from tools.reporting.report_formatting_validation_tool import (
    ReportFormattingValidationTool,
)


class ReportingAgentResult(BaseModel):
    """Final response returned by the Reporting Agent."""

    model_config = ConfigDict(extra="forbid")

    status: Literal[
        "success",
        "invalid_input",
        "insufficient_evidence",
        "terminal_failure",
        "report_generation_failed",
        "invalid_report",
    ]

    request_id: str

    # Final report is populated only after formatting validation.
    report: dict[str, Any] | None = None
    json_output: str | None = None

    # Keep intermediate outputs for debugging and traceability.
    validation_result: dict[str, Any] | None = None
    aggregation_result: dict[str, Any] | None = None
    formatting_result: dict[str, Any] | None = None

    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class ReportingAgent:
    """
    Coordinates the four Reporting Agent tools.

    Flow:
        Input Validation
            -> Evidence Aggregation
            -> Report Generation
            -> Formatting and Validation
            -> Final report

    The agent does not alter the classifier's prediction or
    the Critic Agent's decision.
    """

    def __init__(
        self,
        input_validation_tool: Any | None = None,
        evidence_aggregation_tool: Any | None = None,
        report_generation_tool: Any | None = None,
        formatting_validation_tool: Any | None = None,
    ) -> None:

        self.input_validation_tool = (
            input_validation_tool or ReportInputValidationTool()
        )

        self.evidence_aggregation_tool = (
            evidence_aggregation_tool or EvidenceAggregationTool()
        )

        self.report_generation_tool = (
            report_generation_tool or ReportGenerationTool()
        )

        self.formatting_validation_tool = (
            formatting_validation_tool
            or ReportFormattingValidationTool()
        )

    @staticmethod
    def _get_value(
        obj: Any,
        field: str,
        default: Any = None,
    ) -> Any:
        """Read a value from a Pydantic model or dictionary."""

        if isinstance(obj, dict):
            return obj.get(field, default)

        return getattr(obj, field, default)

    @staticmethod
    def _to_dict(obj: Any) -> dict[str, Any] | None:
        """Convert an intermediate Pydantic result to a dictionary."""

        if obj is None:
            return None

        if isinstance(obj, BaseModel):
            return obj.model_dump(mode="json")

        if isinstance(obj, dict):
            return obj

        return {"result": str(obj)}

    @staticmethod
    def _get_status(result: Any) -> str | None:
        status = ReportingAgent._get_value(result, "status")
        return str(status) if status is not None else None

    @staticmethod
    def _get_messages(
        result: Any,
        field: str,
    ) -> list[str]:
        values = ReportingAgent._get_value(result, field, [])

        if not values:
            return []

        return [str(value) for value in values]

    def _failure(
        self,
        status: str,
        request_id: str,
        error: str,
        validation_result: Any = None,
        aggregation_result: Any = None,
        warnings: list[str] | None = None,
    ) -> ReportingAgentResult:

        return ReportingAgentResult(
            status=status,
            request_id=request_id,
            validation_result=self._to_dict(validation_result),
            aggregation_result=self._to_dict(aggregation_result),
            warnings=warnings or [],
            errors=[error],
        )

    def invoke(self, report_input: Any) -> ReportingAgentResult:
        """
        Execute the Reporting Agent workflow.

        Args:
            report_input:
                Structured ReportInput containing the Critic,
                Acoustic and Linguistic results.

        Returns:
            ReportingAgentResult
        """

        request_id = str(
            self._get_value(report_input, "request_id", "unknown")
        )

        warnings: list[str] = []

        # -------------------------------------------------
        # STEP 1: INPUT VALIDATION
        # -------------------------------------------------

        try:
            validation_result = self.input_validation_tool.invoke(
                report_input
            )
        except Exception as exc:
            return self._failure(
                status="invalid_input",
                request_id=request_id,
                error=f"Input validation tool failed: {exc}",
            )

        validation_status = self._get_status(validation_result)

        warnings.extend(
            self._get_messages(validation_result, "warnings")
        )

        if validation_status != "success":

            error_messages = self._get_messages(
                validation_result,
                "issues",
            )

            if not error_messages:
                error_messages = self._get_messages(
                    validation_result,
                    "errors",
                )

            if not error_messages:
                error_messages = [
                    f"Input validation returned: {validation_status}"
                ]

            if validation_status == "insufficient_evidence":
                final_status = "insufficient_evidence"
            elif validation_status == "terminal_failure":
                final_status = "terminal_failure"
            else:
                final_status = "invalid_input"

            return ReportingAgentResult(
                status=final_status,
                request_id=request_id,
                validation_result=self._to_dict(validation_result),
                warnings=warnings,
                errors=error_messages,
            )

        # -------------------------------------------------
        # STEP 2: EVIDENCE AGGREGATION
        # -------------------------------------------------

        try:
            aggregation_result = (
                self.evidence_aggregation_tool.invoke(
                    report_input,
                    validation_result,
                )
            )
        except Exception as exc:
            return self._failure(
                status="terminal_failure",
                request_id=request_id,
                error=f"Evidence aggregation failed: {exc}",
                validation_result=validation_result,
                warnings=warnings,
            )

        aggregation_status = self._get_status(aggregation_result)

        warnings.extend(
            self._get_messages(aggregation_result, "warnings")
        )

        if aggregation_status not in (None, "success"):
            return self._failure(
                status="terminal_failure",
                request_id=request_id,
                error=(
                    "Evidence aggregation returned "
                    f"status: {aggregation_status}"
                ),
                validation_result=validation_result,
                aggregation_result=aggregation_result,
                warnings=warnings,
            )

        # -------------------------------------------------
        # STEP 3: REPORT GENERATION
        # -------------------------------------------------

        try:
            generated_report = self.report_generation_tool.invoke(
                report_input,
                validation_result,
                aggregation_result,
            )
        except Exception as exc:
            return self._failure(
                status="report_generation_failed",
                request_id=request_id,
                error=f"Report generation failed: {exc}",
                validation_result=validation_result,
                aggregation_result=aggregation_result,
                warnings=warnings,
            )

        # -------------------------------------------------
        # STEP 4: FORMATTING AND VALIDATION
        # -------------------------------------------------

        try:
            formatting_result = (
                self.formatting_validation_tool.invoke(
                    report=generated_report,
                    report_input=report_input,
                    aggregation_result=aggregation_result,
                )
            )
        except Exception as exc:
            return self._failure(
                status="invalid_report",
                request_id=request_id,
                error=f"Report formatting failed: {exc}",
                validation_result=validation_result,
                aggregation_result=aggregation_result,
                warnings=warnings,
            )

        formatting_status = self._get_status(formatting_result)

        warnings.extend(
            self._get_messages(formatting_result, "warnings")
        )

        if formatting_status != "success":
            issues = self._get_messages(
                formatting_result,
                "issues",
            )

            if not issues:
                issues = ["Final report validation failed."]

            return ReportingAgentResult(
                status="invalid_report",
                request_id=request_id,
                validation_result=self._to_dict(validation_result),
                aggregation_result=self._to_dict(aggregation_result),
                formatting_result=self._to_dict(formatting_result),
                warnings=warnings,
                errors=issues,
            )

        # -------------------------------------------------
        # STEP 5: RETURN FINAL REPORT
        # -------------------------------------------------

        return ReportingAgentResult(
            status="success",
            request_id=request_id,
            report=self._get_value(
                formatting_result,
                "formatted_report",
            ),
            json_output=self._get_value(
                formatting_result,
                "json_output",
            ),
            validation_result=self._to_dict(validation_result),
            aggregation_result=self._to_dict(aggregation_result),
            formatting_result=self._to_dict(formatting_result),
            warnings=warnings,
            errors=[],
        )

    __call__ = invoke