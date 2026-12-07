"""Deterministic validation of the structured input to the Critic Agent.

The Critic is intentionally restricted to structured acoustic and linguistic
analysis. It does not inspect the selected audio file or any audio artifact.
"""

from __future__ import annotations

import logging
from typing import Iterable

from models.accent_classification_models import AccentEvidenceReference
from models.critic_models import CriticInput, CriticInputValidationResult


logger = logging.getLogger(__name__)

COMPONENT_NAME = "critic_input_validation_tool"

USABLE_ACOUSTIC_STATUSES = {"success", "limited"}
INSUFFICIENT_ACOUSTIC_STATUSES = {"insufficient_evidence", "review_required"}
FAILED_ACOUSTIC_STATUSES = {"retryable_failure", "terminal_failure"}
USABLE_LINGUISTIC_STATUSES = {"success", "limited"}


def _unique(values: Iterable[str]) -> list[str]:
    """Return non-empty strings in first-seen order, without duplicates."""
    return list(dict.fromkeys(value.strip() for value in values if value and value.strip()))


def _classification_referenced_ids(critic_input: CriticInput) -> list[str]:
    """Collect every evidence ID the classifier used in its final result."""
    result = critic_input.classification_result
    ids: list[str] = []
    ids.extend(result.supporting_evidence_ids)
    ids.extend(result.conflicting_evidence_ids)

    for hypothesis in result.hypotheses:
        ids.extend(hypothesis.supporting_evidence_ids)
        ids.extend(hypothesis.conflicting_evidence_ids)

    return _unique(ids)


def _reference_metadata_issues(
    reference: AccentEvidenceReference,
    source_records: dict[str, tuple[str, str, float, list[str]]],
) -> list[str]:
    """Check an inventory reference against its typed source record."""
    issues: list[str] = []
    source_record = source_records.get(reference.evidence_id)

    if source_record is None:
        issues.append(
            f"Evidence '{reference.evidence_id}' is present in the shared inventory "
            "but absent from its typed acoustic/linguistic result."
        )
        return issues

    source, evidence_type, reliability, segment_ids = source_record

    if reference.source != source:
        issues.append(
            f"Evidence '{reference.evidence_id}' has source '{reference.source}' "
            f"in the shared inventory but '{source}' in its source result."
        )

    if reference.evidence_type != evidence_type:
        issues.append(
            f"Evidence '{reference.evidence_id}' has inconsistent evidence_type "
            f"('{reference.evidence_type}' versus '{evidence_type}')."
        )

    if abs(reference.reliability - reliability) > 1e-6:
        issues.append(
            f"Evidence '{reference.evidence_id}' has inconsistent reliability "
            "between the shared inventory and its source result."
        )

    if set(reference.segment_ids) != set(segment_ids):
        issues.append(
            f"Evidence '{reference.evidence_id}' has inconsistent segment IDs "
            "between the shared inventory and its source result."
        )

    return issues


def validate_critic_input(critic_input: CriticInput) -> CriticInputValidationResult:
    """Validate identity, upstream statuses, and evidence provenance.

    This function is deterministic and performs no model/API calls. Missing
    classifier references and inadequate acoustic evidence are controlled
    insufficient-evidence outcomes. Broken provenance or upstream technical
    failures are terminal validation outcomes. Linguistic evidence is
    supplementary; its absence does not invalidate an otherwise usable
    acoustic result.
    """
    request_id = critic_input.request_id
    classification = critic_input.classification_result
    acoustic = critic_input.acoustic_analysis_result
    linguistic = critic_input.linguistic_analysis_result

    warnings: list[str] = []
    limitations: list[str] = []
    issues: list[str] = []

    inventory_by_id = {
        evidence.evidence_id: evidence
        for evidence in critic_input.available_evidence
    }
    available_ids = list(inventory_by_id)
    referenced_ids = _classification_referenced_ids(critic_input)
    missing_ids = [
        evidence_id
        for evidence_id in referenced_ids
        if evidence_id not in inventory_by_id
    ]

    # The Critic cannot independently validate evidence based on direct audio
    # observations. It only audits the structured outputs of Agents 3 and 4.
    for evidence in critic_input.available_evidence:
        if evidence.source == "audio_observation":
            issues.append(
                f"Evidence '{evidence.evidence_id}' is an audio_observation; "
                "the Critic accepts only structured acoustic or linguistic evidence."
            )

    source_records: dict[str, tuple[str, str, float, list[str]]] = {}
    for evidence in acoustic.acoustic_evidence:
        if evidence.evidence_id in source_records:
            issues.append(
                f"Duplicate evidence ID '{evidence.evidence_id}' found in source results."
            )
        source_records[evidence.evidence_id] = (
            "acoustic",
            evidence.evidence_type,
            evidence.reliability,
            evidence.segment_ids,
        )

    for evidence in linguistic.evidence:
        if evidence.evidence_id in source_records:
            issues.append(
                f"Duplicate evidence ID '{evidence.evidence_id}' found across source results."
            )
        source_records[evidence.evidence_id] = (
            "linguistic",
            evidence.evidence_type,
            evidence.reliability,
            [evidence.segment_id],
        )

    for evidence in critic_input.available_evidence:
        if evidence.source != "audio_observation":
            issues.extend(_reference_metadata_issues(evidence, source_records))

    # A successful classifier result must have a real prediction and evidence
    # references; upstream non-success outcomes remain controlled outcomes.
    if classification.status in {"ambiguous", "insufficient_evidence"}:
        limitations.append(
            f"Accent classification status is '{classification.status}'; "
            "there is no definitive prediction for the Critic to accept."
        )
    elif classification.status in {"retryable_failure", "terminal_failure"}:
        issues.append(
            f"Accent Classification Agent ended with technical status '{classification.status}'."
        )

    if classification.status == "success" and not referenced_ids:
        limitations.append(
            "The successful accent prediction does not cite any supporting or conflicting evidence IDs."
        )

    if missing_ids:
        limitations.append(
            "One or more evidence IDs cited by the classifier are missing from the shared evidence inventory."
        )

    # Acoustic evidence is the primary basis for accent review and is required.
    if acoustic.status in FAILED_ACOUSTIC_STATUSES:
        issues.append(
            f"Acoustic Analysis Agent ended with technical status '{acoustic.status}'."
        )
    elif acoustic.status in INSUFFICIENT_ACOUSTIC_STATUSES:
        limitations.extend(acoustic.limitations or [
            f"Acoustic analysis status is '{acoustic.status}'."
        ])
    elif acoustic.status not in USABLE_ACOUSTIC_STATUSES:
        issues.append(f"Unsupported acoustic analysis status '{acoustic.status}'.")

    if acoustic.status in USABLE_ACOUSTIC_STATUSES and not acoustic.acoustic_evidence:
        limitations.append("No validated acoustic evidence is available for review.")

    if acoustic.status in USABLE_ACOUSTIC_STATUSES and acoustic.reliability_score <= 0.0:
        limitations.append("The acoustic analysis reports zero overall reliability.")

    # A usable linguistic branch is helpful but is not a prerequisite.
    if linguistic.status in USABLE_LINGUISTIC_STATUSES and linguistic.evidence:
        pass
    elif linguistic.status in {"no_useful_indicators", "insufficient_evidence"}:
        warnings.extend(linguistic.limitations or [
            "No useful linguistic evidence is available; review will rely primarily on acoustic evidence."
        ])
    elif linguistic.status in {"retryable_failure", "terminal_failure"}:
        warnings.append(
            f"Linguistic Analysis Agent ended with '{linguistic.status}'; "
            "the Critic will proceed without linguistic evidence if acoustic evidence is sufficient."
        )
    elif not linguistic.evidence:
        warnings.append("No linguistic evidence was supplied; linguistic evidence is supplementary.")

    # Require at least one classifier-cited acoustic item. An acoustic result
    # existing in isolation does not establish that the classifier relied on it.
    cited_acoustic_ids = [
        evidence_id
        for evidence_id in referenced_ids
        if evidence_id in source_records
        and source_records[evidence_id][0] == "acoustic"
    ]
    if classification.status == "success" and not cited_acoustic_ids:
        limitations.append(
            "The classifier's prediction is not linked to any verifiable acoustic evidence."
        )

    # Existing upstream caveats are preserved as warnings. Only explicit
    # blockers identified above make the input insufficient for review.
    warnings = _unique([
        *classification.warnings,
        *classification.limitations,
        *acoustic.warnings,
        *acoustic.limitations,
        *linguistic.warnings,
        *linguistic.limitations,
        *warnings,
    ])
    limitations = _unique(limitations)
    issues = _unique(issues)

    if issues:
        status = "terminal_failure"
    elif limitations:
        status = "insufficient_evidence"
    else:
        status = "success"

    result = CriticInputValidationResult(
        status=status,
        request_id=request_id,
        available_evidence_ids=available_ids,
        referenced_evidence_ids=referenced_ids,
        missing_evidence_ids=missing_ids,
        warnings=warnings,
        limitations=limitations,
        issues=issues,
    )

    logger.info(
        "Critic input validation completed: request_id=%s status=%s "
        "available_evidence=%d referenced_evidence=%d missing_evidence=%d issues=%d",
        request_id,
        result.status,
        len(result.available_evidence_ids),
        len(result.referenced_evidence_ids),
        len(result.missing_evidence_ids),
        len(result.issues),
    )
    return result


class CriticInputValidationTool:
    """Small callable wrapper for use by the Critic Agent/LangGraph node."""

    name = COMPONENT_NAME

    def invoke(self, critic_input: CriticInput) -> CriticInputValidationResult:
        return validate_critic_input(critic_input)

    def __call__(self, critic_input: CriticInput) -> CriticInputValidationResult:
        return self.invoke(critic_input)
