import logging
import re
from typing import Any

from pydantic import ValidationError

from models.accent_classification_models import (
    AccentEvidenceReference,
    AccentEvidenceValidationRequest,
    AccentEvidenceValidationResult,
    AccentHypothesis,
)
from models.error_models import (
    AccentClassificationErrorCode,
    create_accent_classification_error,
)


logger = logging.getLogger(__name__)


COMPONENT_NAME = (
    "accent_evidence_validation_tool"
)


DEMOGRAPHIC_INFERENCE_PATTERNS = (
    re.compile(
        r"\b(?:the\s+)?speaker\s+is\s+(?:an?\s+)?"
        r"(?:indian|american|british|australian)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:nationality|ethnicity|citizenship|"
        r"birthplace|race)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:born|raised|grew\s+up|comes\s+from|"
        r"is\s+from)\s+in?\b",
        re.IGNORECASE,
    ),
)


def _normalize_messages(
    *message_groups: list[str],
) -> list[str]:
    """Normalize and deduplicate diagnostic messages."""

    return list(
        dict.fromkeys(
            message.strip()
            for group in message_groups
            for message in group
            if (
                isinstance(
                    message,
                    str,
                )
                and message.strip()
            )
        )
    )


def _build_failure_result(
    *,
    error_code: AccentClassificationErrorCode,
    message: str,
    user_message: str,
    retryable: bool,
    correction_feedback: list[str] | None = None,
    warnings: list[str] | None = None,
    limitations: list[str] | None = None,
    details: dict[str, Any] | None = None,
) -> AccentEvidenceValidationResult:
    """Create a controlled evidence-validation failure."""

    error = create_accent_classification_error(
        component=COMPONENT_NAME,
        error_code=error_code,
        message=message,
        user_message=user_message,
        retryable=retryable,
        details=details,
    )

    return AccentEvidenceValidationResult(
        status=(
            "retryable_failure"
            if retryable
            else "terminal_failure"
        ),
        validated_hypotheses=[],
        validated_supporting_evidence_ids=[],
        validated_conflicting_evidence_ids=[],
        correction_feedback=_normalize_messages(
            correction_feedback or [],
        ),
        warnings=_normalize_messages(
            warnings or [],
        ),
        limitations=_normalize_messages(
            limitations or [],
        ),
        error=error,
    )


def _build_retryable_failure(
    *,
    error_code: AccentClassificationErrorCode,
    message: str,
    correction_feedback: list[str],
    details: dict[str, Any] | None = None,
) -> AccentEvidenceValidationResult:
    """Create a correctable Gemini-output failure."""

    return _build_failure_result(
        error_code=error_code,
        message=message,
        user_message=(
            "The generated accent estimate contained "
            "invalid or unsupported evidence references."
        ),
        retryable=True,
        correction_feedback=(
            correction_feedback
        ),
        details=details,
    )


def _build_terminal_failure(
    *,
    error_code: AccentClassificationErrorCode,
    message: str,
    user_message: str,
    details: dict[str, Any] | None = None,
) -> AccentEvidenceValidationResult:
    """Create a non-retryable validation failure."""

    return _build_failure_result(
        error_code=error_code,
        message=message,
        user_message=user_message,
        retryable=False,
        details=details,
    )


def _build_evidence_inventory(
    evidence: list[
        AccentEvidenceReference
    ],
) -> dict[
    str,
    AccentEvidenceReference,
]:
    """Index available evidence by evidence ID."""

    return {
        item.evidence_id: item
        for item in evidence
    }


def _collect_hypothesis_evidence_ids(
    hypotheses: list[
        AccentHypothesis
    ],
) -> tuple[
    list[str],
    list[str],
]:
    """Collect ordered supporting and conflicting evidence IDs."""

    supporting_ids = list(
        dict.fromkeys(
            evidence_id
            for hypothesis in hypotheses
            for evidence_id
            in hypothesis.supporting_evidence_ids
        )
    )

    conflicting_ids = list(
        dict.fromkeys(
            evidence_id
            for hypothesis in hypotheses
            for evidence_id
            in hypothesis.conflicting_evidence_ids
        )
    )

    return (
        supporting_ids,
        conflicting_ids,
    )


def _find_unsupported_labels(
    *,
    hypotheses: list[
        AccentHypothesis
    ],
    allowed_labels: set[str],
) -> list[str]:
    """Return labels that are outside the configured label set."""

    return sorted(
        {
            hypothesis.accent
            for hypothesis in hypotheses
            if hypothesis.accent
            not in allowed_labels
        }
    )


def _find_missing_evidence_ids(
    *,
    referenced_ids: list[str],
    available_ids: set[str],
) -> list[str]:
    """Return evidence references missing from the inventory."""

    return sorted(
        {
            evidence_id
            for evidence_id
            in referenced_ids
            if evidence_id
            not in available_ids
        }
    )


def _find_cross_hypothesis_overlap(
    hypotheses: list[
        AccentHypothesis
    ],
) -> list[str]:
    """
    Return evidence IDs used as both supporting and conflicting.

    AccentHypothesis already prevents overlap inside one
    hypothesis. This check also rejects contradictory use across
    different hypotheses because Agent 5's final combined evidence
    lists must remain unambiguous.
    """

    (
        supporting_ids,
        conflicting_ids,
    ) = _collect_hypothesis_evidence_ids(
        hypotheses
    )

    return sorted(
        set(
            supporting_ids
        ).intersection(
            conflicting_ids
        )
    )


def _contains_demographic_inference(
    text: str,
) -> bool:
    """Detect prohibited demographic or identity claims."""

    normalized_text = text.strip()

    if not normalized_text:
        return False

    return any(
        pattern.search(
            normalized_text
        )
        is not None
        for pattern
        in DEMOGRAPHIC_INFERENCE_PATTERNS
    )


def _find_demographic_claims(
    request: AccentEvidenceValidationRequest,
) -> list[str]:
    """Return generated text containing demographic claims."""

    generated_texts: list[str] = [
        request.estimate.explanation,
        *request.estimate.acoustic_observations,
        *request.estimate.linguistic_observations,
        *request.estimate.limitations,
    ]

    for hypothesis in (
        request.estimate.hypotheses
    ):
        generated_texts.extend(
            hypothesis.observations
        )

    return list(
        dict.fromkeys(
            text.strip()
            for text in generated_texts
            if (
                isinstance(
                    text,
                    str,
                )
                and text.strip()
                and _contains_demographic_inference(
                    text
                )
            )
        )
    )


def _validate_hypothesis_citations(
    *,
    hypotheses: list[
        AccentHypothesis
    ],
    inventory: dict[
        str,
        AccentEvidenceReference,
    ],
) -> list[str]:
    """
    Build correction messages for uncited hypotheses.

    Concrete named accent hypotheses need at least one evidence
    reference. The abstention labels `other` and `uncertain` may
    rely on explicitly stated limitations without supporting IDs.
    """

    correction_feedback: list[str] = []

    for hypothesis in hypotheses:
        cited_ids = [
            *hypothesis
            .supporting_evidence_ids,
            *hypothesis
            .conflicting_evidence_ids,
        ]

        if (
            hypothesis.accent
            not in {
                "other",
                "uncertain",
            }
            and not cited_ids
        ):
            correction_feedback.append(
                "Hypothesis "
                f"{hypothesis.accent!r} must cite at least "
                "one available supporting or conflicting "
                "evidence ID."
            )

            continue

        unavailable_ids = [
            evidence_id
            for evidence_id in cited_ids
            if evidence_id
            not in inventory
        ]

        if unavailable_ids:
            correction_feedback.append(
                "Hypothesis "
                f"{hypothesis.accent!r} referenced "
                "unavailable evidence IDs: "
                f"{sorted(set(unavailable_ids))}."
            )

    return correction_feedback


def _validate_modality_agreement(
    *,
    request: AccentEvidenceValidationRequest,
    inventory: dict[
        str,
        AccentEvidenceReference,
    ],
) -> list[str]:
    """Validate consistency between citations and agreement label."""

    cited_evidence_ids = {
        evidence_id
        for hypothesis
        in request.estimate.hypotheses
        for evidence_id
        in [
            *hypothesis
            .supporting_evidence_ids,
            *hypothesis
            .conflicting_evidence_ids,
        ]
    }

    cited_sources = {
        inventory[
            evidence_id
        ].source
        for evidence_id
        in cited_evidence_ids
        if evidence_id in inventory
    }

    correction_feedback: list[str] = []

    if (
        request.estimate.evidence_agreement
        == "acoustic_only"
        and "linguistic" in cited_sources
    ):
        correction_feedback.append(
            "evidence_agreement cannot be "
            "'acoustic_only' when a linguistic evidence "
            "ID is cited."
        )

    if (
        request.estimate.evidence_agreement
        in {
            "agreeing",
            "mixed",
            "conflicting",
        }
        and "linguistic"
        not in cited_sources
    ):
        correction_feedback.append(
            "Use evidence_agreement='acoustic_only' when "
            "no linguistic evidence ID is cited."
        )

    if (
        request.estimate.evidence_agreement
        == "agreeing"
        and not {
            "acoustic",
            "linguistic",
        }.issubset(
            cited_sources
        )
    ):
        correction_feedback.append(
   c and linguistic evidence."
        )

    return correction_feedback


def validate_accent_estimation_evidence(
    request: AccentEvidenceValidationRequest,
) -> AccentEvidenceValidationResult:
    """
    Validate Gemini hypotheses and their evidence references.

    This deterministic tool validates:

    - configured accent labels,
    - unique hypotheses,
    - support-score ranges through Pydantic,
    - supporting and conflicting evidence IDs,
    - citation requirements,
    - modality-agreement consistency,
    - prohibited demographic inference,
    - descending hypothesis ranking.

    Correctable Gemini-output errors return `retryable_failure`
    with correction feedback for the single permitted retry.
    Invalid local request contracts return `terminal_failure`.
    """

    logger.info(
        "Accent Evidence Validation Tool started"
    )

    try:
        validated_request = (
            AccentEvidenceValidationRequest
            .model_validate(
                request
            )
        )

    except ValidationError as exc:
        return _build_terminal_failure(
            error_code=(
                AccentClassificationErrorCode
                .INVALID_REQUEST
            ),
            message=(
                "The accent-evidence validation request "
                f"failed Pydantic validation: {exc}"
            ),
            user_message=(
                "The accent-evidence validation request "
                "is invalid."
            ),
            details={
                "validation_error": str(
                    exc
                ),
            },
        )

    hypotheses = list(
        validated_request
        .estimate
        .hypotheses
    )

    if not hypotheses:
        return _build_retryable_failure(
            error_code=(
                AccentClassificationErrorCode
                .HYPOTHESES_MISSING
            ),
            message=(
                "Gemini returned no accent hypotheses."
            ),
            correction_feedback=[
                (
                    "Return at least one hypothesis using "
                    "only an allowed accent label."
                )
            ],
        )

    allowed_labels = set(
        validated_request
        .allowed_accent_labels
    )

    unsupported_labels = (
        _find_unsupported_labels(
            hypotheses=hypotheses,
            allowed_labels=allowed_labels,
        )
    )

    if unsupported_labels:
        return _build_retryable_failure(
            error_code=(
                AccentClassificationErrorCode
                .UNSUPPORTED_ACCENT_LABEL
            ),
            message=(
                "Gemini returned unsupported accent "
                f"labels: {unsupported_labels}"
            ),
            correction_feedback=[
                (
                    "Use only these allowed accent labels: "
                    f"{sorted(allowed_labels)}."
                ),
                (
                    "Remove or replace unsupported labels: "
                    f"{unsupported_labels}."
                ),
            ],
            details={
                "unsupported_labels": (
                    unsupported_labels
                ),
                "allowed_labels": sorted(
                    allowed_labels
                ),
            },
        )

    hypothesis_labels = [
        hypothesis.accent
        for hypothesis in hypotheses
    ]

    if len(hypothesis_labels) != len(
        set(hypothesis_labels)
    ):
        duplicate_labels = sorted(
            {
                label
                for label in hypothesis_labels
                if hypothesis_labels.count(
                    label
                )
                > 1
            }
        )

        return _build_retryable_failure(
            error_code=(
                AccentClassificationErrorCode
                .DUPLICATE_ACCENT_HYPOTHESIS
            ),
            message=(
                "Gemini returned duplicate accent "
                f"hypotheses: {duplicate_labels}"
            ),
            correction_feedback=[
                (
                    "Return each accent label at most once."
                )
            ],
            details={
                "duplicate_labels": (
                    duplicate_labels
                ),
            },
        )

    inventory = _build_evidence_inventory(
        validated_request
        .available_evidence
    )

    available_ids = set(
        inventory
    )

    (
        supporting_ids,
        conflicting_ids,
    ) = _collect_hypothesis_evidence_ids(
        hypotheses
    )

    missing_supporting_ids = (
        _find_missing_evidence_ids(
            referenced_ids=(
                supporting_ids
            ),
            available_ids=available_ids,
        )
    )

    if missing_supporting_ids:
        return _build_retryable_failure(
            error_code=(
                AccentClassificationErrorCode
                .INVALID_SUPPORTING_EVIDENCE_ID
            ),
            message=(
                "Gemini referenced nonexistent "
                "supporting evidence IDs: "
                f"{missing_supporting_ids}"
            ),
            correction_feedback=[
                (
                    "Remove or replace these invalid "
                    "supporting evidence IDs: "
                    f"{missing_supporting_ids}."
                ),
                (
                    "Use only these available evidence "
                    f"IDs: {sorted(available_ids)}."
                ),
            ],
            details={
                "invalid_supporting_evidence_ids": (
                    missing_supporting_ids
                ),
                "available_evidence_ids": sorted(
                    available_ids
                ),
            },
        )

    missing_conflicting_ids = (
        _find_missing_evidence_ids(
            referenced_ids=(
                conflicting_ids
            ),
            available_ids=available_ids,
        )
    )

    if missing_conflicting_ids:
        return _build_retryable_failure(
            error_code=(
                AccentClassificationErrorCode
                .INVALID_CONFLICTING_EVIDENCE_ID
            ),
            message=(
                "Gemini referenced nonexistent "
                "conflicting evidence IDs: "
                f"{missing_conflicting_ids}"
            ),
            correction_feedback=[
                (
                    "Remove or replace these invalid "
                    "conflicting evidence IDs: "
                    f"{missing_conflicting_ids}."
                ),
                (
                    "Use only these available evidence "
                    f"IDs: {sorted(available_ids)}."
                ),
            ],
            details={
                "invalid_conflicting_evidence_ids": (
                    missing_conflicting_ids
                ),
                "available_evidence_ids": sorted(
                    available_ids
                ),
            },
        )

    overlapping_ids = (
        _find_cross_hypothesis_overlap(
            hypotheses
        )
    )

    if overlapping_ids:
        return _build_retryable_failure(
            error_code=(
                AccentClassificationErrorCode
                .OVERLAPPING_EVIDENCE_REFERENCE
            ),
            message=(
                "Evidence IDs were used as both "
                "supporting and conflicting across the "
                f"estimate: {overlapping_ids}"
            ),
            correction_feedback=[
                (
                    "Assign each evidence ID one consistent "
                    "role across the complete estimate."
                ),
                (
                    "Resolve these overlapping evidence "
                    f"IDs: {overlapping_ids}."
                ),
            ],
            details={
                "overlapping_evidence_ids": (
                    overlapping_ids
                ),
            },
        )

    citation_feedback = (
        _validate_hypothesis_citations(
            hypotheses=hypotheses,
            inventory=inventory,
        )
    )

    if citation_feedback:
        return _build_retryable_failure(
            error_code=(
                AccentClassificationErrorCode
                .UNCITED_EXPLANATION
            ),
            message=(
                "One or more accent hypotheses lacked "
                "valid evidence citations."
            ),
            correction_feedback=(
                citation_feedback
            ),
            details={
                "available_evidence_ids": sorted(
                    available_ids
                ),
            },
        )

    demographic_claims = (
        _find_demographic_claims(
            validated_request
        )
    )

    if demographic_claims:
        return _build_retryable_failure(
            error_code=(
                AccentClassificationErrorCode
                .DEMOGRAPHIC_INFERENCE_DETECTED
            ),
            message=(
                "Gemini returned demographic or identity "
                "claims instead of speech-pattern "
                "observations."
            ),
            correction_feedback=[
                (
                    "Describe only audible pronunciation, "
                    "rhythm, intonation, and supplied "
                    "linguistic evidence."
                ),
                (
                    "Do not infer nationality, ethnicity, "
                    "citizenship, birthplace, race, or "
                    "speaker identity."
                ),
            ],
            details={
                "flagged_text": (
                    demographic_claims
                ),
            },
        )

    modality_feedback = (
        _validate_modality_agreement(
            request=validated_request,
            inventory=inventory,
        )
    )

    if modality_feedback:
        return _build_retryable_failure(
            error_code=(
                AccentClassificationErrorCode
                .INVALID_EVIDENCE_AGREEMENT
            ),
            message=(
                "The reported evidence agreement does "
                "not match the cited evidence modalities."
            ),
            correction_feedback=(
                modality_feedback
            ),
            details={
                "evidence_agreement": (
                    validated_request
                    .estimate
                    .evidence_agreement
                ),
            },
        )

    sorted_hypotheses = sorted(
        hypotheses,
        key=lambda hypothesis: (
            hypothesis.support_score,
            hypothesis.accent,
        ),
        reverse=True,
    )

    if hypotheses != sorted_hypotheses:
        logger.info(
            "The Gemini hypotheses were reordered by "
            "descending support score."
        )

    validated_supporting_ids = list(
        dict.fromkeys(
            evidence_id
            for hypothesis
            in sorted_hypotheses
            for evidence_id
            in hypothesis
            .supporting_evidence_ids
        )
    )

    validated_conflicting_ids = list(
        dict.fromkeys(
            evidence_id
            for hypothesis
            in sorted_hypotheses
            for evidence_id
            in hypothesis
            .conflicting_evidence_ids
        )
    )

    warnings: list[str] = []

    if not validated_supporting_ids:
        warnings.append(
            "No supporting evidence IDs were returned; "
            "the deterministic decision tool may produce "
            "an ambiguous or insufficient-evidence result."
        )

    acoustic_citations = [
        evidence_id
        for evidence_id
        in [
            *validated_supporting_ids,
            *validated_conflicting_ids,
        ]
        if inventory[
            evidence_id
        ].source == "acoustic"
    ]

    if not acoustic_citations:
        warnings.append(
            "No acoustic evidence IDs were cited even "
            "though the WAV audio is the primary modality."
        )

    result = AccentEvidenceValidationResult(
        status="success",
        validated_hypotheses=(
            sorted_hypotheses
        ),
        validated_supporting_evidence_ids=(
            validated_supporting_ids
        ),
        validated_conflicting_evidence_ids=(
            validated_conflicting_ids
        ),
        correction_feedback=[],
        warnings=_normalize_messages(
            warnings
        ),
        limitations=_normalize_messages(
            validated_request
            .estimate
            .limitations
        ),
        error=None,
    )

    logger.info(
        "Accent Evidence Validation Tool completed: "
        "request_id=%s, hypotheses=%s, supporting=%s, "
        "conflicting=%s",
        validated_request.request_id,
        len(
            result.validated_hypotheses
        ),
        len(
            result
            .validated_supporting_evidence_ids
        ),
        len(
            result
            .validated_conflicting_evidence_ids
        ),
    )

    return result