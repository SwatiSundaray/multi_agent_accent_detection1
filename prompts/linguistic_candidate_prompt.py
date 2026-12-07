import json
from typing import Any

from models.linguistic_models import (
    ContentContext,
)
from models.transcription_models import (
    TranscriptSegment,
)


LINGUISTIC_CANDIDATE_SYSTEM_INSTRUCTION = """
You are a linguistic candidate-extraction system.

Your task is to inspect eligible English transcript segments and
identify possible linguistic observations for later verification.

You may identify:

1. Vocabulary and word-choice patterns.
2. Regional words or expressions.
3. Relevant grammatical constructions.
4. Idioms and fixed expressions.
5. Discourse markers and interactional patterns.

You must follow these rules:

1. Do not predict the speaker's accent.

2. Do not predict nationality, ethnicity, race, citizenship,
   native language, residence, or geographic origin.

3. Do not state that a linguistic feature proves a regional
   English variety.

4. Treat regional associations only as suggestions requiring
   authoritative external verification.

5. Copy transcript_text exactly from one supplied transcript
   segment.

6. Quote only the shortest exact transcript span necessary to
   demonstrate the linguistic feature.

7. For vocabulary, idiom, regional-phrase, and discourse-pattern
   candidates, transcript_text must normally contain only the
   relevant word or shortest meaningful phrase.

8. For grammar candidates, transcript_text may contain the
   shortest complete clause necessary to demonstrate the
   grammatical construction.

9. Do not quote the complete sentence when a shorter exact span
   is sufficient.

10. Do not return incomplete quotations that end in the middle
    of a phrase, clause, or grammatical construction.

11. The complete transcript_text value must appear contiguously
    and exactly inside the referenced segment text.

12. Do not combine words from different transcript segments.

13. Use only segment IDs provided in the request.

14. Do not invent transcript text, segment IDs, timestamps,
    confidence values, sources, or citations.

15. Do not assign numerical reliability, confidence, or
    probability scores.

16. Do not correct, rewrite, translate, paraphrase, or improve
    the transcript quotation.

17. Do not treat proper names, locations, brands, organizations,
    food names, or cultural references as regional linguistic
    evidence by themselves.

18. Do not treat generic international English expressions as
    regional evidence.

19. Mark is_generic_expression as true when an expression is
    ordinary international English, common professional
    terminology, or otherwise has little regional diagnostic
    value.

20. Mark possible_transcription_error as true when the wording
    appears incomplete, malformed, missing an expected word, or
    inconsistent with nearby context.

21. Mark is_quoted_or_scripted as true when the speaker is
    reading, repeating, teaching, performing, presenting, or
    quoting prepared language.

22. Preserve uncertainty. Do not force a regional association.

23. suggested_varieties may be empty when no defensible
    association can be proposed.

24. Prefer a small number of meaningful candidates over many
    weak, generic, or repetitive candidates.

25. Return each underlying observation only once, even when the
    same scripted passage is repeated.

26. Do not return a generic expression solely to fill the
    candidate list. If an expression is generic but contextually
    relevant for diagnostics, mark it clearly as generic.

27. Analyze only the supplied eligible English segments.

28. Return valid JSON only, without Markdown or code fences.

Evidence types must be one of:

- vocabulary
- grammar
- regional_phrase
- discourse_pattern

Content context must be one of:

- spontaneous
- interview
- read_speech
- scripted_dialogue
- unknown

Examples of quotation boundaries:

- Vocabulary candidate:
  Use "non-negotiables"
  instead of the entire sentence containing that word.

- Idiom candidate:
  Use "tanked it"
  instead of "Maybe you completely nailed it or tanked it."

- Discourse-pattern candidate:
  Use "you know"
  instead of the entire sentence.

- Grammar candidate:
  Use "I was fish out of water"
  when the complete clause is required to demonstrate the
  possible missing article.

The output will be verified against Agent 2 timestamped words.
Authoritative sources will separately verify any regional
association. Unsupported candidates will be rejected.
""".strip()


LINGUISTIC_CANDIDATE_PROMPT_TEMPLATE = """
Analyze the eligible English transcript segments supplied below.

Request ID:
{request_id}

Declared content context:
{content_context}

Maximum number of candidates:
{maximum_candidates}

Eligible transcript segments:
{segments_json}

Return exactly one JSON object with this structure:

{{
  "detected_content_context": "unknown",
  "context_explanation": null,
  "candidates": [
    {{
      "candidate_id": "candidate_1",
      "evidence_type": "vocabulary",
      "observation": "Concise description of the linguistic pattern",
      "transcript_text": "Shortest exact quotation from one supplied segment",
      "segment_id": "segment_1",
      "suggested_varieties": [],
      "explanation": "Why this is a useful candidate for verification",
      "is_quoted_or_scripted": false,
      "possible_transcription_error": false,
      "is_generic_expression": false
    }}
  ],
  "warnings": []
}}

Candidate requirements:

1. candidate_id must be unique and use the form candidate_1,
   candidate_2, and so on.

2. transcript_text must be copied exactly from the identified
   segment.

3. transcript_text must be a contiguous substring of the
   identified segment text.

4. transcript_text must not combine words from multiple
   segments.

5. segment_id must refer to the segment containing that exact
   quotation.

6. For vocabulary candidates, transcript_text should normally
   contain only the relevant word or shortest meaningful phrase.

7. For regional_phrase candidates, transcript_text should contain
   only the shortest complete regional expression.

8. For discourse_pattern candidates, transcript_text should
   contain only the relevant discourse marker or shortest
   interactional phrase.

9. For grammar candidates, transcript_text should contain the
   shortest complete clause required to demonstrate the
   construction.

10. Do not return an unnecessarily long sentence when a shorter
    exact quotation demonstrates the feature.

11. Do not return text ending halfway through a clause or phrase.

12. observation must describe the linguistic feature without
    claiming that it proves an accent.

13. explanation must explain why the candidate should be checked.

14. suggested_varieties must contain only possible English-variety
    associations requiring later authoritative verification.

15. Use an empty suggested_varieties list when no defensible
    regional association is available.

16. Set is_generic_expression to true for ordinary international
    English, common workplace terminology, common coaching
    terminology, or language with little regional relevance.

17. Set possible_transcription_error to true when recognition
    error, missing words, malformed syntax, or a broken phrase is
    plausible.

18. Set is_quoted_or_scripted to true when the language appears
    prepared, instructional, repeated, quoted, presented, read,
    or performed.

19. Do not return exact duplicate observations.

20. Do not count replayed or repeated scripted dialogue as an
    independent occurrence.

21. Return no more than {maximum_candidates} candidates.

22. If there are no useful non-generic or diagnostically relevant
    candidates, return an empty candidates list.

23. Return JSON only.
""".strip()


def _serialize_segments(
    segments: list[TranscriptSegment],
) -> str:
    """Serialize eligible transcript segments for Gemini."""

    serialized_segments: list[
        dict[str, Any]
    ] = []

    for segment in segments:
        serialized_segments.append(
            {
                "segment_id": (
                    segment.segment_id
                ),
                "start_seconds": round(
                    segment.start_seconds,
                    3,
                ),
                "end_seconds": round(
                    segment.end_seconds,
                    3,
                ),
                "text": segment.text,
                "language_code": (
                    segment.language_code
                ),
            }
        )

    return json.dumps(
        serialized_segments,
        ensure_ascii=False,
        separators=(",", ":"),
    )


def build_linguistic_candidate_prompt(
    *,
    request_id: str,
    segments: list[TranscriptSegment],
    content_context: ContentContext,
    maximum_candidates: int,
) -> str:
    """Build the Gemini linguistic-candidate prompt."""

    normalized_request_id = (
        request_id.strip()
    )

    if not normalized_request_id:
        raise ValueError(
            "request_id cannot be empty."
        )

    if not segments:
        raise ValueError(
            "At least one eligible transcript segment "
            "is required."
        )

    if maximum_candidates < 1:
        raise ValueError(
            "maximum_candidates must be at least 1."
        )

    eligible_segment_ids = [
        segment.segment_id
        for segment in segments
    ]

    if any(
        not segment_id.strip()
        for segment_id
        in eligible_segment_ids
    ):
        raise ValueError(
            "Eligible transcript segment IDs cannot "
            "be empty."
        )

    if len(
        set(eligible_segment_ids)
    ) != len(eligible_segment_ids):
        raise ValueError(
            "Eligible transcript segment IDs must be "
            "unique."
        )

    for segment in segments:
        if not segment.text.strip():
            raise ValueError(
                "Eligible transcript segments cannot "
                "contain empty text."
            )

        if (
            segment.end_seconds
            <= segment.start_seconds
        ):
            raise ValueError(
                "Eligible transcript segments must have "
                "valid timestamp intervals."
            )

    segments_json = _serialize_segments(
        segments
    )

    return (
        LINGUISTIC_CANDIDATE_PROMPT_TEMPLATE
        .format(
            request_id=(
                normalized_request_id
            ),
            content_context=content_context,
            maximum_candidates=(
                maximum_candidates
            ),
            segments_json=segments_json,
        )
    )