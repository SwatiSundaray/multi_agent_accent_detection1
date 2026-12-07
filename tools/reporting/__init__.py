from tools.reporting.report_input_validation_tool import (
    ReportInputValidationTool,
    validate_report_input,
)

__all__ = ["ReportInputValidationTool", "validate_report_input"]

from tools.reporting.evidence_aggregation_tool import (
    EvidenceAggregationTool
)

aggregation_tool = EvidenceAggregationTool()

result = aggregation_tool.invoke(
    report_input,
    validation_result
)

print(result.model_dump())

from tools.reporting.evidence_aggregation_tool import (
    EvidenceAggregationTool,
    aggregate_report_evidence,
)
from tools.reporting.report_input_validation_tool import (
    ReportInputValidationTool,
    validate_report_input,
)

__all__ = [
    "EvidenceAggregationTool",
    "aggregate_report_evidence",
    "ReportInputValidationTool",
    "validate_report_input",
]