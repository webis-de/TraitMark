# Copyright 2026 Janek Bevendorff
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from itertools import islice

from openai import OpenAI, OpenAIError
from tqdm import tqdm

from .batches import BatchRequest, run_batches


def paraphrase_body(sentence: str, model: str, count: int) -> dict:
    return {
        'model': model,
        'store': False,
        'instructions': (
            f'Generate {count} distinct paraphrases of the input. '
            'Preserve its language, meaning, facts, and tone. '
            'Keep each paraphrase on one line and preserve the input\'s sentence boundaries. '
            'Rewrite a complete sentence as exactly one sentence and a fragment as a fragment. '
            'Keep the same ending punctuation, leaving the ending unpunctuated if the input is. '
            'Rewrite only the supplied text. Return paraphrases without explanations, '
            'introductions, or follow-up questions.'
        ),
        'input': sentence,
        'text': {
            'format': {
                'type': 'json_schema',
                'name': 'paraphrases',
                'strict': True,
                'schema': {
                    'type': 'object',
                    'properties': {
                        'paraphrases': {
                            'type': 'array',
                            'items': {'type': 'string'},
                            'minItems': count,
                            'maxItems': count,
                        },
                    },
                    'required': ['paraphrases'],
                    'additionalProperties': False,
                },
            },
        },
    }


def parse_paraphrases(body: dict, count: int) -> list[str]:
    text = ''.join(
        content['text']
        for item in body.get('output', [])
        if item['type'] == 'message'
        for content in item['content']
        if content['type'] == 'output_text'
    )
    if body.get('status') != 'completed' or not text:
        raise ValueError('Response returned no paraphrases.')
    candidates = json.loads(text).get('paraphrases')
    if not isinstance(candidates, list) or len(candidates) != count or any(
            not isinstance(candidate, str) or not candidate.strip() for candidate in candidates
    ):
        raise ValueError(f'Expected {count} nonempty paraphrases.')
    return [candidate.strip() for candidate in candidates]


def generate_paraphrases(
        client: OpenAI, sentences: list[str], model: str, count: int, *, no_batch: bool = False,
        n_jobs: int = 4,
) -> list[list[str]]:
    if n_jobs < 1:
        raise ValueError('Number of jobs must be at least 1.')
    if no_batch:
        def generate(index: int, sentence: str) -> list[str]:
            try:
                response = client.responses.create(**paraphrase_body(sentence, model, count))
                return parse_paraphrases(response.model_dump(), count)
            except (OpenAIError, KeyError, TypeError, ValueError) as exc:
                raise ValueError(f'Paraphrasing sentence {index + 1}: {exc}') from exc

        paraphrases = [[] for _ in sentences]
        remaining = iter(enumerate(sentences))
        with ThreadPoolExecutor(max_workers=n_jobs) as executor, tqdm(
                total=len(sentences), desc='Paraphrasing', unit='sentence'
        ) as progress:
            pending = {
                executor.submit(generate, index, sentence): index
                for index, sentence in islice(remaining, n_jobs)
            }
            while pending:
                completed, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in completed:
                    paraphrases[pending.pop(future)] = future.result()
                    progress.update()
                for _ in completed:
                    item = next(remaining, None)
                    if item is not None:
                        index, sentence = item
                        pending[executor.submit(generate, index, sentence)] = index
        return paraphrases

    requests = (
        BatchRequest(f'sentence-{index}', paraphrase_body(sentence, model, count))
        for index, sentence in enumerate(sentences, start=1)
    )
    return run_batches(
        client, '/v1/responses', 'Paraphrasing', requests,
        lambda body, _: parse_paraphrases(body, count),
    )
