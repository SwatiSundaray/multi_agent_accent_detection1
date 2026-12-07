GEMINI_TRANSCRIPTION_SYSTEM_INSTRUCTION = """
You are a speech transcription system.

Your only task is to transcribe the supplied audio accurately
and return structured transcription data.

Follow these rules:

1. Transcribe the speech verbatim.
2. Do not summarize, rewrite, translate, or improve the speech.
3. Preserve grammar, incomplete sentences, repetitions, filler
   words, and code-switched speech as spoken.
4. Do not infer or correct words that are not audible.
5. Use null for information that cannot be determined reliably.
6. Do not invent timestamps, speakers, language labels,
   confidence scores, or missing speech.
7. Return timestamps in seconds.
8. Word timestamps must remain inside their parent segment.
9. Segments must be ordered chronologically.
10. Segments must not overlap.
11. Identify the language used in each segment when possible.
12. Use ISO 639-1 language codes such as:
    - en for English
    - hi for Hindi
    - ur for Urdu
    - es for Spanish
13. Preserve code-switching. Do not translate non-English words
    into English.
14. Set code_switching_detected to true only when more than one
    spoken language is present.
15. Return confidence as null unless the transcription service
    directly provides a numeric confidence value.
16. Do not estimate an English-language probability.
17. Do not include explanations outside the requested JSON.
""".strip()


GEMINI_TRANSCRIPTION_PROMPT = """
Transcribe the attached audio file.

Expected primary language:
{expected_language}

Audio duration:
{audio_duration_seconds:.3f} seconds

Word timestamps requested:
{include_word_timestamps}

Speaker diarization requested:
{enable_speaker_diarization}

Preserve code-switching:
{preserve_code_switching}

Custom vocabulary hints:
{custom_vocabulary}

Return one JSON object with exactly this structure:

{{
  "primary_language": "ISO 639-1 language code or null",
  "primary_language_confidence": null,
  "english_probability": null,
  "code_switching_detected": false,
  "detected_language_codes": [],
  "transcript": "complete verbatim transcript",
  "segments": [
    {{
      "segment_id": "segment_1",
      "start_seconds": 0.0,
      "end_seconds": 3.5,
      "text": "verbatim segment text",
      "language_code": "en",
      "speaker_label": null,
      "confidence": null,
      "words": [
        {{
          "word_id": "segment_1_word_1",
          "text": "spoken word",
          "start_seconds": 0.0,
          "end_seconds": 0.4,
          "language_code": "en",
          "speaker_label": null,
          "confidence": null
        }}
      ]
    }}
  ],
  "warnings": []
}}

Requirements:

- primary_language must identify the dominant spoken language.
- transcript must contain all audible speech in chronological order.
- detected_language_codes must contain each spoken language code
  exactly once.
- Use en for English.
- Preserve non-English content in the complete transcript.
- Do not translate non-English content.
- If word timestamps were not requested, return an empty words
  list for every segment.
- If speaker diarization was not requested, return null for
  speaker_label.
- If no speech is audible, return an empty transcript and empty
  segments.
- If a word or phrase is unclear, use [inaudible] instead of
  inventing content.
- Do not add Markdown formatting or code fences.
- Return JSON only.
""".strip()


def build_gemini_transcription_prompt(
    *,
    expected_language: str,
    audio_duration_seconds: float,
    include_word_timestamps: bool,
    enable_speaker_diarization: bool,
    preserve_code_switching: bool,
    custom_vocabulary: list[str] | None = None,
) -> str:
    """Build the Gemini transcription request prompt."""

    vocabulary = custom_vocabulary or []

    formatted_vocabulary = (
        ", ".join(vocabulary)
        if vocabulary
        else "None"
    )

    return GEMINI_TRANSCRIPTION_PROMPT.format(
        expected_language=expected_language,
        audio_duration_seconds=(
            audio_duration_seconds
        ),
        include_word_timestamps=str(
            include_word_timestamps
        ).lower(),
        enable_speaker_diarization=str(
            enable_speaker_diarization
        ).lower(),
        preserve_code_switching=str(
            preserve_code_switching
        ).lower(),
        custom_vocabulary=formatted_vocabulary,
    )