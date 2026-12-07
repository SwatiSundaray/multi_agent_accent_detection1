"""Deterministically aggregate acoustic, linguistic, and Critic evidence.

No LLM is used here. Original evidence IDs and source attribution are retained.
The Critic's final decision determines evidence roles; classifier labels are
used only as a fallback when the Critic has not assigned a role.
"""

from __future__ import annotations

from typing import Any, Iterable

from models.reporting_models import (
    EvidenceAggregationResult,
    ReportEvidenceItem,
    ReportFinding,
    ReportInput,
    ReportInputValidationResult,
)


def _get(obj: Any, name: str, default: Any = None) -> Any:
    return getattr(obj, name, default) if obj is not None else default


def _strings(values: Any) -> list[str]:
    if not values:
        return []
    return list(dict.fromkeys(str(value).strip() for value in values if str(value).strip()))


def _ids_from(obj: Any, *field_names: str) -> set[str]:
    found: set[str] = set()
    for name in field_names:
        found.update(_strings(_get(obj, name, [])))
    return found


def _evidence_description(item: Any, source: str) -> str:
    if source == "acoustic":
        parts = [f"Acoustic feature: {_get(item, 'evidence_type', 'unspecified')}."]
        names = _strings(_get(item, "feature_names", []))
        segments = _strings(_get(item, "segment_ids", []))
        if names:
            parts.append("Features: " + ", ".join(names) + ".")
        if segments:
            parts.append("Segments: " + ", ".join(segments) + ".")
        return " ".join(parts)

    observation = _get(item, "observation") or _get(item, "transcript_text")
    if observation:
        return str(observation).strip()[:1200]
    return f"Linguistic indicator: {_get(item, 'evidence_type', 'unspecified')}."


def _limitations(item: Any) -> list[str]:
    values = _strings(_get(item, "limitations", []))
    if _get(item, "noise_affected", False):
        values.append("This acoustic evidence may be affected by noise.")
    ambiguity = _get(item, "ambiguity_level")
    if ambiguity not in (None, "", "low", "none"):
        values.append(f"Linguistic ambiguity level: {ambiguity}.")
    return list(dict.fromkeys(values))


def _make_findings(evidence: list[ReportEvidenceItem], source: str) -> list[ReportFinding]:
    """Create concise grouped findings without adding interpretations."""
    groups: dict[str, list[ReportEvidenceItem]] = {}
    for item in evidence:
        groups.setdefault(item.evidence_type, []).append(item)

    findings: list[ReportFinding] = []
    for evidence_type, items in sorted(groups.items()):
        descriptions = list(dict.fromkeys(item.description for item in items))
        reliability_values = [item.reliability for item in items if item.reliability is not None]
        average_reliability = (
            round(sum(reliability_values) / len(reliability_values), 3)
            if reliability_values else None
        )
        findings.append(
            ReportFinding(
                title=f"{source.title()} – {evidence_type.replace('_', ' ').title()}",
                description=" ".join(descriptions)[:1200],
                evidence_ids=[item.evidence_id for item in items],
                reliability=average_reliability,
                caveats=list(dict.fromkeys(
                    caveat for item in items for caveat in item.limitations
                )),
            )
        )
    return findings


class EvidenceAggregationTool:
    """Build a normalized evidence inventory for the Reporting Agent."""

    def invoke(
        self,
        report_input: ReportInput,
        validation_result: ReportInputValidationResult,
    ) -> EvidenceAggregationResult:
        if report_input.request_id != validation_result.request_id:
            raise ValueError("Report input and validation result request_id values do not match.")
        if validation_result.status == "invalid_input":
            raise ValueError("Cannot aggregate evidence from invalid Reporting Agent input.")

        critic = report_input.critic_result
        classification = critic.classification_result
        decision = critic.decision

        # The final Critic decision is authoritative for report evidence roles.
        supporting_ids = _ids_from(decision, "supporting_evidence_ids")
        conflicting_ids = _ids_from(decision, "conflicting_evidence_ids")
        unsupported_ids = _ids_from(decision, "unsupported_evidence_ids")

        # Fallback to the classifier's traceability references only when the
        # Critic has not supplied any role assignments (e.g. terminal failure).
        if not (supporting_ids or conflicting_ids or unsupported_ids):
            supporting_ids = _ids_from(classification, "supporting_evidence_ids")
            conflicting_ids = _ids_from(classification, "conflicting_evidence_ids")

        acoustic_items = list(_get(report_input.acoustic_analysis_result, "acoustic_evidence", []) or [])
        linguistic_items = list(_get(report_input.linguistic_analysis_result, "evidence", []) or [])

        inventory: dict[str, ReportEvidenceItem] = {}
        source_items: dict[str, Any] = {}
        warnings = list(validation_result.warnings)
        limitations = list(validation_result.limitations)

        def add_item(raw: Any, source: str) -> None:
            evidence_id = _get(raw, "evidence_id")
            if not isinstance(evidence_id, str) or not evidence_id.strip():
                warnings.append(f"Skipped {source} evidence without a valid evidence_id.")
                return
            evidence_id = evidence_id.strip()
            role = (
                "supporting" if evidence_id in supporting_ids
                else "conflicting" if evidence_id in conflicting_ids
                else "unsupported" if evidence_id in unsupported_ids
                else "contextual"
            )
            if evidence_id in inventory:
                previous = inventory[evidence_id]
                if previous.source != source:
                    warnings.append(
                        f"Evidence ID '{evidence_id}' appears under multiple sources; retained the first occurrence ({previous.source})."
                    )
                return

            item_limitations = _limitations(raw)
            item_reliability = _get(raw, "reliability", _get(raw, "reliability_score"))
            if item_reliability is not None:
                try:
                    item_reliability = float(item_reliability)
                except (TypeError, ValueError):
                    item_reliability = None
                    warnings.append(f"Ignored invalid reliability value for evidence '{evidence_id}'.")
                if item_reliability is not None and not 0.0 <= item_reliability <= 1.0:
                    item_reliability = None
                    warnings.append(f"Ignored out-of-range reliability value for evidence '{evidence_id}'.")

            inventory[evidence_id] = ReportEvidenceItem(
                evidence_id=evidence_id,
                source=source,
                evidence_type=str(_get(raw, "evidence_type", "unspecified")),
                description=_evidence_description(raw, source),
                role=role,
                reliability=item_reliability,
                limitations=item_limitations,
            )
            source_items[evidence_id] = raw
            limitations.extend(item_limitations)

        for raw in acoustic_items:
            add_item(raw, "acoustic")
        for raw in linguistic_items:
            add_item(raw, "linguistic")

        known_ids = set(inventory)
        referenced_ids = supporting_ids | conflicting_ids | unsupported_ids
        for missing_id in sorted(referenced_ids - known_ids):
            warnings.append(
                f"Critic/classifier referenced evidence '{missing_id}', but it was not present in the acoustic or linguistic evidence inventory."
            )

        supporting = [item for item in inventory.values() if item.role == "supporting"]
        conflicting = [item for item in inventory.values() if item.role == "conflicting"]
        contextual = [item for item in inventory.values() if item.role in {"unsupported", "contextual"}]

        # Evidence not assigned a Critic role remains contextual; it is never
        # silently promoted to supporting evidence.
        status = "success"
        if critic.status == "terminal_failure":
            status = "terminal_failure"
        elif critic.status == "insufficient_evidence" or validation_result.status == "insufficient_evidence":
            status = "insufficient_evidence"
            if not limitations:
                limitations.append("The available evidence was insufficient for a reliable accent conclusion.")
        elif not inventory:
            status = "insufficient_evidence"
            limitations.append("No acoustic or linguistic evidence items were available for aggregation.")

        return EvidenceAggregationResult(
            status=status,
            request_id=report_input.request_id,
            acoustic_findings=_make_findings(
                [item for item in inventory.values() if item.source == "acoustic"], "acoustic"
            ),
            linguistic_findings=_make_findings(
                [item for item in inventory.values() if item.source == "linguistic"], "linguistic"
            ),
            supporting_evidence=supporting,
            conflicting_evidence=conflicting,
            contextual_evidence=contextual,
            limitations=list(dict.fromkeys(limitations)),
            warnings=list(dict.fromkeys(warnings)),
        )

    __call__ = invoke


def aggregate_report_evidence(
    report_input: ReportInput,
    validation_result: ReportInputValidationResult,
) -> EvidenceAggregationResult:
    """Convenience function for direct use and tests."""
    return EvidenceAggregationTool().invoke(report_input, validation_result)
