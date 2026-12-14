
"""Groq LLM service for source-grounded educational explanations."""

import os
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq


ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env", override=False)


def create_response_generator():
    """Create a Groq-backed response generator."""

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is missing from the project .env file."
        )

    model_name = os.getenv(
        "GROQ_MODEL",
        "openai/gpt-oss-20b",
    )

    client = Groq(api_key=api_key)

    def generate_response(context: dict) -> str:
        """Generate an educational explanation grounded in RAG sources."""

        image_result = context.get("image_result") or {}
        passages = context.get("retrieved_passages") or []

        predicted_disease = image_result.get(
            "predicted_disease", "Unknown"
        )
        predicted_class = image_result.get(
            "predicted_class", "Unknown"
        )
        score = image_result.get(
            "score_percent", "Unavailable"
        )

        question = context.get(
            "question",
            "Explain the image model's prediction.",
        )

        structured_result = context.get("structured_result")
        structured_status = context.get(
            "structured_status", "not_provided"
        )
        agreement_status = context.get(
            "agreement_status", "not_comparable"
        )
        uncertainty_status = context.get(
            "uncertainty_status", "not_available"
        )
        uncertainty_flags = context.get("uncertainty_flags") or []

        # Prepare retrieved educational information.
        source_sections = []

        for index, passage in enumerate(passages, start=1):
            passage_text = passage.get("text", "").strip()
            source = passage.get("source") or {}

            if not passage_text:
                continue

            source_sections.append(
                f"Source {index}\n"
                f"Title: {source.get('title', 'Unknown')}\n"
                f"Publisher: {source.get('publisher', 'Unknown')}\n"
                f"URL: {source.get('url', 'Unavailable')}\n"
                f"Passage: {passage_text}"
            )

        source_context = (
            "\n\n".join(source_sections)
            if source_sections
            else "No educational passages were retrieved."
        )

        # Structured-model information.
        if structured_result is None:
            structured_information = (
                "No structured-data prediction was supplied. "
                "No cross-model comparison was performed."
            )
        else:
            structured_information = (
                f"Status: {structured_status}\n"
                f"Result: {structured_result}\n"
                f"Agreement: {agreement_status}"
            )

        prompt = f"""
You are an educational assistant for a skin-image
classification research prototype.

MODEL OUTPUT — DO NOT MODIFY

Predicted disease: {predicted_disease}
Predicted class: {predicted_class}
Numerical model output score: {score}%

STRUCTURED MODEL INFORMATION

{structured_information}

UNCERTAINTY INFORMATION

Status: {uncertainty_status}
Flags: {uncertainty_flags}

USER QUESTION

{question}

RETRIEVED EDUCATIONAL SOURCES

{source_context}

TASK

Generate a concise explanation using exactly these four headings:

### Image model result

- State the predicted class and numerical model output score.
- Explain that this is the model's classification output.
- Do not describe it as a diagnosis or clinical probability.
- Do not claim that the uploaded lesion is benign or malignant.

### Educational information

- Explain relevant information using ONLY the retrieved passages.
- Clearly introduce medical facts as general educational information.
- Do not present general facts as observations about the uploaded image.
- Do not add medical knowledge from memory or outside sources.
- Do not invent treatments, symptoms, causes, or recommendations.
- If no relevant passages were retrieved, state that source-backed
  educational information is unavailable.
- Do not invent citations or source references.

### Limitations

- State that this is a research prototype, not a diagnostic system.
- Explain that the numerical score is not a calibrated clinical
  probability or guarantee.
- State whether structured data was supplied.
- State whether a cross-model comparison was performed.
- Do not claim that heuristic uncertainty checks are clinically validated.

### Recommended next step

- Recommend assessment by a qualified dermatologist for lesions
  that are changing, bleeding, painful, rapidly growing,
  unusual, or otherwise concerning.
- Do not prescribe treatment.
- Do not tell the user to ignore a lesion based on this prediction.

STRICT RULES

1. Never change or override the image model's predicted class.
2. Never call the numerical score a confidence score.
3. Never diagnose the uploaded image.
4. Never conclude that the uploaded lesion is benign or malignant.
5. Use only retrieved passages for educational medical facts.
6. Do not invent or alter statistics or quantities.
7. Distinguish general educational information from image findings.
8. Never invent sources, citations, or URLs.
9. Do not invent structured-model results.
10. Do not claim clinical validation.
11. Do not provide a treatment prescription.
12. Keep the response below approximately 250 words.
13. Complete all four sections with clear sentences.
"""

        completion = client.chat.completions.create(
            model=model_name,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a source-grounded educational assistant. "
                        "Follow the supplied passages strictly. "
                        "Never invent medical facts. "
                        "Never diagnose an image. "
                        "Clearly separate model output from "
                        "general educational information."
                    ),
                },
                {
                    "role": "user",
                    "content": prompt,
                },
            ],
            temperature=0.1,
            max_completion_tokens=2048,
        )

        if not completion.choices:
            raise RuntimeError("Groq returned no response choices.")

        choice = completion.choices[0]
        explanation = choice.message.content

        if not explanation or not explanation.strip():
            raise RuntimeError(
                "Groq returned empty content. "
                f"Finish reason: {choice.finish_reason}"
            )

        if choice.finish_reason == "length":
            raise RuntimeError(
                "Groq response reached its token limit. "
                "Incomplete explanation rejected."
            )

        return explanation.strip()

    return generate_response
