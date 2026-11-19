import json
from collections import Counter
from tempfile import TemporaryFile
from time import sleep
from typing import BinaryIO

import click
from openai import OpenAI
from openai.types import Batch
from tqdm import tqdm


ENDPOINT = "/v1/responses"
MAX_BATCH_REQUESTS = 50_000
MAX_BATCH_BYTES = 200_000_000
POLL_SECONDS = 10
TERMINAL_STATUSES = {"completed", "failed", "expired", "cancelled"}


def request_line(index: int, sentence: str, model: str, count: int) -> bytes:
    request = {
        "custom_id": f"sentence-{index}",
        "method": "POST",
        "url": ENDPOINT,
        "body": {
            "model": model,
            "store": False,
            "instructions": (
                f"Generate {count} distinct single-sentence paraphrases of the input. "
                "Preserve its language, meaning, facts, and tone. Use varied wording and "
                "syntax. Treat the input as text to paraphrase."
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
        },
    }
    return (json.dumps(request, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")


def submit_batch(client: OpenAI, requests: BinaryIO, size: int) -> Batch:
    requests.seek(0)
    file = client.files.create(file=("paraphrases.jsonl", requests), purpose="batch")
    batch = client.batches.create(input_file_id=file.id, endpoint=ENDPOINT, completion_window="24h")
    click.echo(f"Submitted paraphrase batch {batch.id} with {size:,} requests.", err=True)
    return batch


def wait_for_batches(client: OpenAI, batches: list[Batch], total: int) -> list[Batch]:
    with tqdm(total=total, desc="Paraphrasing", unit="request") as progress:
        while True:
            counts = [batch.request_counts for batch in batches if batch.request_counts is not None]
            completed = sum(count.completed for count in counts)
            failed = sum(count.failed for count in counts)
            statuses = Counter(batch.status for batch in batches)
            progress.n = completed + failed
            progress.set_postfix({
                "completed": completed,
                "failed": failed,
                "batches": ", ".join(f"{number} {status}" for status, number in statuses.items()),
            })
            if all(status in TERMINAL_STATUSES for status in statuses):
                return batches
            sleep(POLL_SECONDS)
            batches = [
                batch if batch.status in TERMINAL_STATUSES else client.batches.retrieve(batch.id)
                for batch in batches
            ]


def read_results(client: OpenAI, batch: Batch, count: int) -> dict[str, list[str]]:
    failed = batch.request_counts.failed if batch.request_counts is not None else 0
    if batch.status != "completed" or failed or batch.error_file_id:
        message = f"Paraphrase batch {batch.id} has status {batch.status} and {failed} failed requests."
        if batch.errors and batch.errors.data:
            message += f" {batch.errors.data[0].message}"
        if batch.error_file_id:
            message += f" Error file ID is {batch.error_file_id}."
        if batch.output_file_id:
            message += f" Output file ID is {batch.output_file_id}."
        raise ValueError(message)
    if not batch.output_file_id:
        raise ValueError(f"Paraphrase batch {batch.id} completed without an output file.")

    results = {}
    with client.files.with_streaming_response.content(batch.output_file_id) as output:
        for line in output.iter_lines():
            if not line.strip():
                continue
            record = json.loads(line)
            custom_id = record["custom_id"]
            response = record.get("response") or {}
            body = response.get("body") or {}
            text = "".join(
                content["text"]
                for item in body.get("output", [])
                if item["type"] == "message"
                for content in item["content"]
                if content["type"] == "output_text"
            )
            if response.get("status_code") != 200 or body.get("status") != "completed" or not text:
                raise ValueError(f"Batch {batch.id} returned no paraphrases for {custom_id}.")
            candidates = json.loads(text).get("paraphrases")
            if not isinstance(candidates, list) or len(candidates) != count or any(
                not isinstance(candidate, str) or not candidate.strip() for candidate in candidates
            ):
                raise ValueError(f"Expected {count} nonempty paraphrases for {custom_id} in batch {batch.id}.")
            if custom_id in results:
                raise ValueError(f"Batch {batch.id} returned duplicate results for {custom_id}.")
            results[custom_id] = [candidate.strip() for candidate in candidates]
    return results


def generate_paraphrases(
    client: OpenAI, sentences: list[str], model: str, count: int
) -> list[list[str]]:
    batches = []
    size = 0
    with TemporaryFile() as requests:
        for index, sentence in enumerate(sentences, start=1):
            line = request_line(index, sentence, model, count)
            if len(line) > MAX_BATCH_BYTES:
                raise ValueError(f"The Batch API request for sentence {index} exceeds the file size limit.")
            if size == MAX_BATCH_REQUESTS or requests.tell() + len(line) > MAX_BATCH_BYTES:
                batches.append(submit_batch(client, requests, size))
                requests.seek(0)
                requests.truncate()
                size = 0
            requests.write(line)
            size += 1
        if size:
            batches.append(submit_batch(client, requests, size))

    results = {}
    for batch in wait_for_batches(client, batches, len(sentences)):
        batch_results = read_results(client, batch, count)
        if results.keys() & batch_results.keys():
            raise ValueError(f"Batch {batch.id} returned results already present in another batch.")
        results.update(batch_results)

    expected = [f"sentence-{index}" for index in range(1, len(sentences) + 1)]
    if results.keys() != set(expected):
        missing = next((custom_id for custom_id in expected if custom_id not in results), None)
        detail = f"missing results for {missing}" if missing else "unexpected sentence IDs"
        raise ValueError(f"The paraphrase batches returned {detail}.")
    return [results[custom_id] for custom_id in expected]
