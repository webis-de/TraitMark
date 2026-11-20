import json

from openai import OpenAI, OpenAIError
from tqdm import tqdm

from .batches import BatchRequest, run_batches


def paraphrase_body(sentence: str, model: str, count: int) -> dict:
    return {
        "model": model,
        "store": False,
        "instructions": (
            f"Generate {count} distinct paraphrases of the input. "
            "Preserve its language, meaning, facts, and tone. "
            "Keep each paraphrase on one line and preserve the input's sentence boundaries. "
            "Rewrite a complete sentence as exactly one sentence and a fragment as a fragment. "
            "Keep the same ending punctuation, leaving the ending unpunctuated if the input is. "
            "Rewrite only the supplied text. Return paraphrases without explanations, "
            "introductions, or follow-up questions."
        ),
        "input": sentence,
        "text": {
            "format": {
                "type": "json_schema",
                "name": "paraphrases",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "paraphrases": {
                            "type": "array",
                            "items": {"type": "string"},
                            "minItems": count,
                            "maxItems": count,
                        },
                    },
                    "required": ["paraphrases"],
                    "additionalProperties": False,
                },
            },
        },
    }


def parse_paraphrases(body: dict, count: int) -> list[str]:
    text = "".join(
        content["text"]
        for item in body.get("output", [])
        if item["type"] == "message"
        for content in item["content"]
        if content["type"] == "output_text"
    )
    if body.get("status") != "completed" or not text:
        raise ValueError("Response returned no paraphrases.")
    candidates = json.loads(text).get("paraphrases")
    if not isinstance(candidates, list) or len(candidates) != count or any(
        not isinstance(candidate, str) or not candidate.strip() for candidate in candidates
    ):
        raise ValueError(f"Expected {count} nonempty paraphrases.")
    return [candidate.strip() for candidate in candidates]


def generate_paraphrases(
    client: OpenAI, sentences: list[str], model: str, count: int, *, no_batch: bool = False
) -> list[list[str]]:
    if no_batch:
        paraphrases = []
        with tqdm(sentences, desc="Paraphrasing", unit="sentence") as progress:
            for index, sentence in enumerate(progress, start=1):
                try:
                    response = client.responses.create(**paraphrase_body(sentence, model, count))
                    paraphrases.append(parse_paraphrases(response.model_dump(), count))
                except (OpenAIError, KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"Paraphrasing sentence {index}: {exc}") from exc
        return paraphrases

    requests = (
        BatchRequest(f"sentence-{index}", paraphrase_body(sentence, model, count))
        for index, sentence in enumerate(sentences, start=1)
    )
    return run_batches(
        client, "/v1/responses", "Paraphrasing", requests,
        lambda body, _: parse_paraphrases(body, count),
    )
