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
import sys
import re
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from threading import Lock

import click
import pysbd
from tqdm import tqdm


def select_candidate(original_ids, candidate_ids, scores, threshold):
    """Select the minimum-overlap candidate satisfying the paper's score constraint."""

    if not candidate_ids or len(candidate_ids) != len(scores):
        raise ValueError('Expected candidates and one score per candidate.')
    original_bigrams = set(zip(original_ids, original_ids[1:]))
    best = None
    min_overlap = None
    baseline = scores[0]

    for index, (ids, score) in enumerate(zip(candidate_ids, scores, strict=True)):
        counts = Counter(zip(ids, ids[1:]))
        overlap = sum(count for bigram, count in counts.items() if bigram in original_bigrams)
        if (baseline - score <= threshold * baseline
                and (min_overlap is None or overlap < min_overlap)):
            min_overlap = overlap
            best = index

    # Rescaled BERTScore can be negative, making even the first beam fail the
    # relative constraint. The authors' implementation falls back to that beam.
    return best if best is not None else 0


class BigramAttack:
    """SemStamp's bigram paraphrase attack."""

    def __init__(self, beams, threshold, device):
        """Initialize the attack and its model dependencies."""

        try:
            import torch
            from bert_score import BERTScorer
            from transformers import AutoTokenizer, PegasusForConditionalGeneration, PegasusTokenizer
        except ImportError as exc:
            raise click.ClickException('Install attack dependencies with: uv sync --extra attack') from exc

        self.torch = torch
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.beams = beams
        self.threshold = threshold
        self.tokenizer = PegasusTokenizer.from_pretrained('tuner007/pegasus_paraphrase')
        self.model = PegasusForConditionalGeneration.from_pretrained('tuner007/pegasus_paraphrase').to(
            self.device).eval()
        self.overlap_tokenizer = AutoTokenizer.from_pretrained('AbeHou/opt-1.3b-semstamp')
        self.scorer = BERTScorer(model_type='microsoft/deberta-xlarge-mnli', rescale_with_baseline=True,
                                 lang='en', device=self.device)
        self.segmenter = pysbd.Segmenter(language='en', char_span=True)

    def sentence(self, sentence):
        """Paraphrase a sentence and select an attack candidate."""

        tokens = self.tokenizer(sentence, verbose=False)['input_ids']
        if len(tokens) > 60:
            return self.long_sentence(sentence)

        batch = self.tokenizer([sentence], return_tensors='pt', padding=True)
        batch = {key: value.to(self.device) for key, value in batch.items()}
        with self.torch.inference_mode():
            ids = self.model.generate(**batch, max_length=60, num_beams=self.beams,
                                      num_return_sequences=self.beams, repetition_penalty=1.03)
            candidates = [text.strip() for text in self.tokenizer.batch_decode(ids, skip_special_tokens=True)]
            candidates = [text for text in candidates if text]
            if not candidates:
                return sentence
            _, _, f1 = self.scorer.score(candidates, [sentence] * len(candidates))

        original_ids = self.overlap_tokenizer(sentence)['input_ids']
        candidate_ids = [self.overlap_tokenizer(candidate)['input_ids'] for candidate in candidates]
        return candidates[select_candidate(original_ids, candidate_ids, f1.tolist(), self.threshold)]

    def long_sentence(self, sentence):
        """Paraphrase long sentences in contiguous, whitespace-delimited chunks."""

        parts = re.findall(r'\S+\s*', sentence)
        output = []
        start = 0
        while start < len(parts):
            end = start
            for candidate_end in range(start + 1, len(parts) + 1):
                chunk = ''.join(parts[start:candidate_end]).rstrip()
                if len(self.tokenizer(chunk, verbose=False)['input_ids']) > 60:
                    break
                end = candidate_end
            if end == start:
                # A single oversized token cannot be safely paraphrased as a chunk.
                output.append(parts[start])
                start += 1
                continue
            chunk = ''.join(parts[start:end])
            trailing_space = chunk[len(chunk.rstrip()):]
            output.append(self.sentence(chunk.rstrip()) + trailing_space)
            start = end
        return ''.join(output)

    def text(self, text):
        """Apply the attack to a complete text."""

        parts, cursor = [], 0
        for span in self.segmenter.segment(text):
            if not span.sent.strip():
                continue

            start = span.end - len(span.sent.lstrip())
            end = span.start + len(span.sent.rstrip())
            parts.extend((text[cursor:start], self.sentence(text[start:end])))
            cursor = end

        parts.append(text[cursor:])
        return ''.join(parts)


class ContentFiltered(ValueError):
    """The provider filtered a paraphrase response."""


class FullParaphraseAttack:
    def __init__(self, client, model, max_output_tokens=None):
        """Initialize the attack and its model dependencies."""

        self.client = client
        self.model = model
        self.max_output_tokens = max_output_tokens

    def text(self, text):
        """Apply the attack to a complete text."""

        options = {'max_output_tokens': self.max_output_tokens} if self.max_output_tokens is not None else {}
        response = self.client.responses.create(model=self.model, input=f'Paraphrase: {text}', **options)
        result = response.output_text
        if response.status != 'completed' or not result or not result.strip():
            details = getattr(response, 'incomplete_details', None)
            reason = getattr(details, 'reason', None)
            if reason == 'content_filter':
                raise ContentFiltered('API filtered the paraphrase response.')

            hint = ' Try increasing --max-output-tokens.' if reason == 'max_output_tokens' else ''
            raise ValueError(f'API returned no completed paraphrase (status: {response.status}, '
                             f'reason: {reason or "not provided"}).{hint}')

        return result.strip()


class BigramOpenAIAttack:
    """Generate sentence paraphrases through the API and select by bigram overlap."""

    def __init__(self, client, model, candidates, threshold, device, max_output_tokens):
        """Initialize the attack and its model dependencies."""

        try:
            import torch
            from bert_score import BERTScorer
            from transformers import AutoTokenizer
        except ImportError as exc:
            raise click.ClickException('Install attack dependencies with: uv sync --extra attack') from exc

        self.client, self.model = client, model
        self.candidates, self.threshold = candidates, threshold
        self.max_output_tokens = max_output_tokens
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained('AbeHou/opt-1.3b-semstamp')
        self.scorer = BERTScorer(model_type='microsoft/deberta-xlarge-mnli', rescale_with_baseline=True,
                                 lang='en', device=device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.scoring_lock = Lock()

    def sentence(self, sentence, context):
        """Paraphrase a sentence and select an attack candidate."""

        prompt = (f'Previous context: {context} \n'
                  f' Paraphrase in {self.candidates} different ways and return a numbered list : {sentence}')
        options = {'max_output_tokens': self.max_output_tokens} if self.max_output_tokens is not None else {}
        for _ in range(10):
            response = self.client.responses.create(model=self.model, input=prompt, **options)
            if response.status != 'completed' or not response.output_text:
                reason = getattr(getattr(response, 'incomplete_details', None), 'reason', None)
                if reason == 'content_filter':
                    raise ContentFiltered('API filtered the paraphrase response.')
                raise ValueError(f'API returned no completed paraphrases (status: {response.status}, '
                                 f'reason: {reason or "not provided"}).')
            candidates = re.findall(r'^\s*\d+[.)\]\*·:]\s+(.+?)(?=\n\s*\d+[.)\]\*·:]\s+|\Z)',
                                    response.output_text, flags=re.MULTILINE | re.DOTALL)
            candidates = [item.strip() for item in candidates if item.strip()]
            if len(candidates) >= self.candidates:
                candidates = candidates[:self.candidates]
                break
        else:
            raise ValueError(f'API did not return {self.candidates} numbered paraphrases after 10 attempts.')
        # The local tokenizer and scorer are shared between concurrent documents.
        with self.scoring_lock, self.torch.inference_mode():
            _, _, f1 = self.scorer.score(candidates, [sentence] * len(candidates))
            scores = f1.tolist()
            reference = max(range(len(scores)), key=scores.__getitem__)
            order = [reference] + [i for i in range(len(scores)) if i != reference]
            candidates = [candidates[i] for i in order]
            scores = [scores[i] for i in order]
            original_ids = self.tokenizer(sentence)['input_ids']
            candidate_ids = [self.tokenizer(candidate)['input_ids'] for candidate in candidates]
            return candidates[select_candidate(original_ids, candidate_ids, scores, self.threshold)]

    def text(self, text):
        """Apply the attack to a complete text."""

        segmenter = pysbd.Segmenter(language='en', char_span=True)
        parts, context, cursor = [], [], 0
        for span in segmenter.segment(text):
            if not span.sent.strip():
                continue
            start = span.end - len(span.sent.lstrip())
            end = span.start + len(span.sent.rstrip())
            sentence = text[start:end]
            parts.extend((text[cursor:start], self.sentence(sentence, context)))
            context.append(sentence)
            cursor = end
        parts.append(text[cursor:])
        return ''.join(parts)


def parallel_paraphrases(attack, documents, n_jobs):
    """Yield completed requests promptly, draining in-flight successes on failure."""

    pending_documents = iter(documents)
    failure = None
    with ThreadPoolExecutor(max_workers=n_jobs) as executor:
        pending = {}

        def submit_one():
            """Submit one document for paraphrasing."""

            try:
                key, text = next(pending_documents)
            except StopIteration:
                return

            pending[executor.submit(attack.text, text)] = key

        for _ in range(n_jobs):
            submit_one()
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                key = pending.pop(future)
                try:
                    result = future.result()
                except ContentFiltered:
                    tqdm.write(f'Document {key!r}: content filtered; skipping.', file=sys.stderr)
                except Exception as exc:
                    if failure is None:
                        failure = ValueError(f'Document {key!r}: {exc}')
                else:
                    yield key, result

            if failure is None:
                for _ in done:
                    submit_one()

        if failure is not None:
            raise failure


def attack_options(command):
    """Add shared attack options to a command."""

    options = (
        click.option('-m', '--method', type=click.Choice(['bigram', 'bigram-openai', 'full']), default='bigram',
                     show_default=True),
        click.option('-p', '--paraphrase-model', default='gpt-6-luna', show_default=True,
                     help='Model for the API attack.'),
        click.option('--max-output-tokens', type=click.IntRange(min=1), default=None,
                     help='Maximum API output tokens, including reasoning tokens.'),
        click.option('-k', '--api-key', 'api_key_file',
                     type=click.Path(exists=True, dir_okay=False, readable=True, path_type=Path),
                     metavar='FILE', help='Read the OpenAI API key from FILE. Defaults to OPENAI_API_KEY.'),
        click.option('--endpoint', help='API base URL. Defaults to OPENAI_BASE_URL or the OpenAI endpoint.'),
        click.option('--beams', type=click.IntRange(min=2), default=25, show_default=True),
        click.option('--candidates', type=click.IntRange(min=2), default=10, show_default=True,
                     help='Number of API candidates per sentence for bigram-openai.'),
        click.option('--threshold', type=click.FloatRange(0, 1), default=0.1, show_default=True,
                     help='Maximum relative decrease in BERTScore from the first beam.'),
        click.option('--device', default=None, help='PyTorch device for the bigram attack.'),
        click.option('-y', '--yes', is_flag=True, help='Overwrite a single output file without asking.'),
    )
    for option in reversed(options):
        command = option(command)
    return command


@click.group(context_settings={'help_option_names': ['-h', '--help']})
def main():
    """Apply watermark attacks to a text file or collection."""


def process(source, output, *, many, method, paraphrase_model, api_key_file, endpoint,
            beams, threshold, device, yes, n_jobs=10, max_output_tokens=None, candidates=10):
    """Apply an attack to one text or a collection."""

    from contextlib import ExitStack
    from openai import OpenAIError
    from .provider import api_client, describe_api_error, read_api_key
    from .document_batches import atomic_text, confirm_overwrite, read_documents, read_jsonl_records

    source, output = source.resolve(), output.resolve()
    directory = many and source.is_dir()

    if source == output or (directory and output.is_relative_to(source)):
        raise click.ClickException('Output must be separate from the input and outside its directory.')
    if api_key_file and output == api_key_file.resolve():
        raise click.ClickException('Output must be distinct from the API key file.')

    records_by_id = {}
    if many:
        if directory and output.exists() and not output.is_dir():
            raise click.ClickException('Directory input requires an output directory.')

        if not directory and output.is_dir():
            raise click.ClickException('Output must be a file for file input.')
        if source.is_dir():
            documents = read_documents(source)
            records_by_id = {json.dumps(key): {'id': key} for key, _ in documents}
        else:
            records = read_jsonl_records(source, allow_extra=True)
            documents = [(record['id'], record['text']) for record in records]
            records_by_id = {json.dumps(record['id']): record for record in records}

    else:
        if source.is_dir():
            raise click.ClickException('Single-document input must be a text file.')
        documents = [(None, source.read_text())]

    if not documents:
        raise click.ClickException('No input documents found.')

    targets = [output / key for key, _ in documents] if directory else [output]

    for target in targets:
        if directory and not target.resolve().is_relative_to(output):
            raise click.ClickException('Output path escapes the output directory.')
        if api_key_file and target.resolve() == api_key_file.resolve():
            raise click.ClickException('Output must be distinct from the API key file.')

    if not many and any(target.is_file() for target in targets):
        confirm_overwrite(f'Overwrite existing output at {output}?', yes)

    try:
        if many and directory:
            documents = [(key, text) for key, text in documents if not (output / key).exists()]
        elif many and output.exists():
            completed = {json.dumps(key) for key, _ in read_documents(output, allow_extra=True)}
            documents = [(key, text) for key, text in documents if json.dumps(key) not in completed]
        if not documents:
            click.echo('All documents already completed.', err=True)
            return

        with ExitStack() as stack:
            if method in ('full', 'bigram-openai'):
                client = stack.enter_context(api_client(read_api_key(api_key_file), endpoint))
                if method == 'full':
                    attack = FullParaphraseAttack(client, paraphrase_model, max_output_tokens)
                else:
                    attack = BigramOpenAIAttack(client, paraphrase_model, candidates, threshold,
                                                device, max_output_tokens)
            else:
                attack = BigramAttack(beams, threshold, device)
            if many and not directory:
                output.parent.mkdir(parents=True, exist_ok=True)
                if output.exists() and output.stat().st_size:
                    with output.open('rb') as existing:
                        existing.seek(-1, 2)
                        needs_newline = existing.read(1) != b'\n'
                else:
                    needs_newline = False
                stream = stack.enter_context(output.open('a', newline=''))
                if needs_newline:
                    stream.write('\n')
                    stream.flush()

            if many and method in ('full', 'bigram-openai'):
                results = parallel_paraphrases(attack, documents, n_jobs)
            else:
                results = ((key, attack.text(text)) for key, text in documents)

            for key, rewritten in tqdm(results, total=len(documents), desc='Attacking', unit='document'):
                if directory:
                    atomic_text(output / key, rewritten)
                elif many:
                    record = {**records_by_id[json.dumps(key)], 'text': rewritten}
                    stream.write(json.dumps(record, ensure_ascii=False) + '\n')
                    stream.flush()
                else:
                    with click.open_file(output.absolute(), 'w',
                                         atomic=not output.exists() or output.is_file()) as stream:
                        stream.write(rewritten)

    except (OSError, UnicodeError, ValueError, RuntimeError, OpenAIError) as exc:
        raise click.ClickException(describe_api_error(exc)) from exc


@main.command('attack')
@click.argument('input_file', type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option('-o', '--output-file', required=True, type=click.Path(dir_okay=False, path_type=Path))
@attack_options
def attack_one(input_file, output_file, **options):
    """Attack TEXT_FILE and write a rewritten text file."""

    process(input_file, output_file, many=False, **options)


@main.command('attack-many')
@click.argument('input_path', type=click.Path(exists=True, path_type=Path))
@click.argument('output_path', type=click.Path(path_type=Path))
@click.option('-j', '--n-jobs', type=click.IntRange(min=1), default=10, show_default=True,
              help='Maximum concurrent API paraphrase requests.')
@attack_options
def attack_many(input_path, output_path, **options):
    """Attack a directory of .txt files or an id/text JSONL file."""

    process(input_path, output_path, many=True, **options)
