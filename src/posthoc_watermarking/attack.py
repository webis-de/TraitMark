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

import hashlib
import json
import random
import re
import sys
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from threading import Lock
from typing import Any

import click
import pysbd
from tqdm import tqdm

from .batches import MAX_CONTENT_ATTEMPTS, is_content_rejection

type DocumentId = str | int


def content_filter_response(response: Any) -> bool:
    """Check whether a completed or incomplete API response was content-filtered."""

    details = getattr(response, 'incomplete_details', None)
    reason = getattr(details, 'reason', None)
    return is_content_rejection({'incomplete_details': {'reason': reason}})


def report_original_fallback(scope: str) -> None:
    """Report that the original text was retained after content filtering."""

    tqdm.write(f'Content filter rejected {scope}; retaining the original.', file=sys.stderr)


def select_candidate(original_ids: Sequence[int], candidate_ids: Sequence[Sequence[int]],
                     scores: Sequence[float], threshold: float) -> int:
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

    def __init__(self, beams: int, threshold: float, device: str | None) -> None:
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

    def sentence(self, sentence: str) -> str:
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

    def long_sentence(self, sentence: str) -> str:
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

    def text(self, text: str) -> str:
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
    def __init__(self, client: Any, model: str, max_output_tokens: int | None = None) -> None:
        """Initialize the attack and its model dependencies."""

        self.client = client
        self.model = model
        self.max_output_tokens = max_output_tokens

    def text(self, text: str) -> str:
        """Apply the attack to a complete text."""

        options = {'max_output_tokens': self.max_output_tokens} if self.max_output_tokens is not None else {}
        for _ in range(MAX_CONTENT_ATTEMPTS):
            try:
                response = self.client.responses.create(model=self.model, input=f'Paraphrase: {text}', **options)
            except Exception as exc:
                if not is_content_rejection(exc):
                    raise
                continue
            if content_filter_response(response):
                continue
            break
        else:
            report_original_fallback('document')
            return text

        result = response.output_text
        if response.status != 'completed' or not result or not result.strip():
            details = getattr(response, 'incomplete_details', None)
            reason = getattr(details, 'reason', None)
            hint = ' Try increasing --max-output-tokens.' if reason == 'max_output_tokens' else ''
            raise ValueError(f'API returned no completed paraphrase (status: {response.status}, '
                             f'reason: {reason or "not provided"}).{hint}')

        return result.strip()


class LocalFullParaphraseAttack:
    """Paraphrase complete documents with a local Hugging Face causal model."""

    def __init__(self, model_name: str, device: str | None = None, max_output_tokens: int = 2048) -> None:
        """Load a local instruction model and tokenizer."""

        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise click.ClickException('Install attack dependencies with: uv sync --extra attack') from exc

        self.torch = torch
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name).to(self.device).eval()
        self.max_output_tokens = max_output_tokens

    def text(self, text: str) -> str:
        """Generate one full-document paraphrase while preserving its meaning."""

        messages = [
            {'role': 'user', 'content': f'Paraphrase the following text while preserving its meaning:\n\n{text}'}]
        if getattr(self.tokenizer, 'chat_template', None):
            prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            prompt = messages[0]['content']
        inputs = self.tokenizer(prompt, return_tensors='pt').to(self.device)
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=self.max_output_tokens,
                                         do_sample=False, pad_token_id=self.tokenizer.eos_token_id)
        generated = output[0, inputs['input_ids'].shape[1]:]
        result = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
        if not result:
            raise ValueError('Local model returned an empty paraphrase.')
        return result


class BigramOpenAIAttack:
    """Generate sentence paraphrases through the API and select by bigram overlap."""

    def __init__(self, client: Any, model: str, candidates: int, threshold: float,
                 device: str | None, max_output_tokens: int | None) -> None:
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

    def sentence(self, sentence: str, context: Sequence[str]) -> str:
        """Paraphrase a sentence and select an attack candidate."""

        prompt = (f'Previous context: {context} \n'
                  f' Paraphrase in {self.candidates} different ways and return a numbered list : {sentence}')
        options = {'max_output_tokens': self.max_output_tokens} if self.max_output_tokens is not None else {}
        for _ in range(10):
            for _ in range(MAX_CONTENT_ATTEMPTS):
                try:
                    response = self.client.responses.create(model=self.model, input=prompt, **options)
                except Exception as exc:
                    if not is_content_rejection(exc):
                        raise
                    continue
                if content_filter_response(response):
                    continue
                break
            else:
                report_original_fallback('sentence')
                return sentence
            if response.status != 'completed' or not response.output_text:
                reason = getattr(getattr(response, 'incomplete_details', None), 'reason', None)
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

    def text(self, text: str) -> str:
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


class SynonymAttack:
    """Replace a deterministic sample of eligible words with WordNet synonyms."""

    def __init__(self, rate: float, seed: int, replace: str = 'content-words') -> None:
        try:
            import nltk
            from nltk.corpus import wordnet
            from nltk.tokenize import TreebankWordTokenizer
        except ImportError as exc:
            raise click.ClickException('Install attack dependencies with: uv sync --extra attack') from exc

        self.nltk = nltk
        self.wordnet = wordnet
        self.tokenizer = TreebankWordTokenizer()
        self.rate = rate
        self.seed = seed
        self.replace = replace
        self.category_words = 0
        self.replaced_words = 0
        resources = {
            'wordnet': 'corpora/wordnet',
            'averaged_perceptron_tagger_eng': 'taggers/averaged_perceptron_tagger_eng',
        }
        for package, resource in resources.items():
            try:
                nltk.data.find(resource)
            except LookupError:
                click.echo(f'Downloading NLTK {package} data...', err=True)
                try:
                    downloaded = nltk.download(package, quiet=True)
                except OSError as exc:
                    raise click.ClickException(f'Could not download NLTK {package} data: {exc}') from exc
                if not downloaded:
                    raise click.ClickException(f'Could not download NLTK {package} data.')
        wordnet.ensure_loaded()
        nltk.pos_tag(['A', 'test', 'sentence', '.'])

    @staticmethod
    def pluralize(noun: str) -> str:
        """Make a regular plural form for a selected synonym."""

        if noun.endswith(('s', 'x', 'z', 'ch', 'sh')):
            return noun + 'es'
        if len(noun) > 1 and noun.endswith('y') and noun[-2] not in 'aeiou':
            return noun[:-1] + 'ies'
        return noun + 's'

    @staticmethod
    def match_case(source: str, replacement: str) -> str:
        """Copy the source token's capitalization to its replacement."""

        if source.isupper():
            return replacement.upper()
        if source.istitle():
            return replacement.title()
        return replacement

    def synonyms(self, token: str, tag: str) -> list[str]:
        """Return single-word synonyms from the most frequent matching sense."""

        part_of_speech = ('n' if tag.startswith('NN') else 'v' if tag.startswith('VB') else
        'a' if tag.startswith('JJ') else 'r' if tag.startswith('RB') else None)
        synsets = self.wordnet.synsets(token.lower(), pos=part_of_speech)
        if not synsets:
            return []
        alternatives = {
            lemma.name().replace('_', ' ')
            for lemma in synsets[0].lemmas()
            if '_' not in lemma.name() and lemma.name().isalpha()
               and lemma.name().lower() != token.lower()
        }
        return sorted(alternatives)

    @staticmethod
    def inflect(source: str, replacement: str, tag: str) -> str:
        """Apply common English inflections to the chosen synonym."""

        if tag in {'NNS', 'NNPS'}:
            return SynonymAttack.pluralize(replacement)
        if tag == 'VBG':
            return replacement[:-1] + 'ing' if replacement.endswith('e') else replacement + 'ing'
        if tag in {'VBD', 'VBN'}:
            return replacement[:-1] + 'ed' if replacement.endswith('e') else replacement + 'ed'
        if tag == 'VBZ':
            return SynonymAttack.pluralize(replacement)
        if tag == 'JJR':
            return replacement + 'er'
        if tag == 'JJS':
            return replacement + 'est'
        if tag == 'RBR':
            return replacement + 'er'
        if tag == 'RBS':
            return replacement + 'est'
        return replacement

    def text(self, text: str) -> str:
        """Replace the requested percentage of words in the selected category, when possible."""

        spans = list(self.tokenizer.span_tokenize(text))
        tokens = [text[start:end] for start, end in spans]
        tags = self.nltk.pos_tag(tokens)
        candidates = []
        category_count = 0
        for (start, end), (word, tag) in zip(spans, tags, strict=True):
            if not word.isalpha():
                continue
            if self.replace == 'nouns' and tag not in {'NN', 'NNS', 'NNP', 'NNPS'}:
                continue
            if self.replace == 'content-words' and not tag.startswith(('NN', 'VB', 'JJ', 'RB')):
                continue
            category_count += 1
            alternatives = [self.match_case(word, self.inflect(word, alternative, tag))
                            for alternative in self.synonyms(word, tag)]
            alternatives = [alternative for alternative in alternatives if alternative != word]
            if alternatives:
                candidates.append((start, end, word, tag, alternatives))

        count = min(round(self.rate * category_count), len(candidates))
        self.category_words += category_count
        self.replaced_words += count
        if not count:
            return text
        digest = hashlib.sha256(text.encode('utf-8')).hexdigest()
        rng = random.Random(f'{self.seed}:{digest}')
        chosen = rng.sample(candidates, count)
        replacements = []
        for start, end, word, tag, alternatives in chosen:
            replacements.append((start, end, rng.choice(alternatives)))
        for start, end, replacement in sorted(replacements, reverse=True):
            text = text[:start] + replacement + text[end:]
        return text


class RemoveFirstSentenceAttack:
    """Remove the first sentence while preserving the remaining text."""

    def __init__(self) -> None:
        self.segmenter = pysbd.Segmenter(language='en', char_span=True)

    def text(self, text: str) -> str:
        spans = [span for span in self.segmenter.segment(text) if span.sent.strip()]
        if not spans:
            return text
        first = spans[0]
        return text[:first.start] + text[first.end:]


class SentenceMergeAttack:
    """Merge a deterministic sample of sentence boundaries with semicolons."""

    def __init__(self, rate: float, seed: int) -> None:
        self.rate = rate
        self.seed = seed
        self.segmenter = pysbd.Segmenter(language='en', char_span=True)

    def text(self, text: str) -> str:
        """Replace selected sentence-ending full stops with semicolons."""

        spans = [span for span in self.segmenter.segment(text) if span.sent.strip()]
        boundaries = []
        for span in spans[:-1]:
            cursor = span.end
            while cursor > span.start and text[cursor - 1].isspace():
                cursor -= 1
            while cursor > span.start and text[cursor - 1] in '\"”’)]}':
                cursor -= 1
            dot = cursor - 1
            if dot > span.start and text[dot] == '.' and text[dot - 1] != '.':
                boundaries.append(dot)

        count = round(self.rate * len(boundaries))
        if not count:
            return text
        digest = hashlib.sha256(text.encode('utf-8')).hexdigest()
        chosen = random.Random(f'{self.seed}:{digest}').sample(boundaries, count)
        for dot in sorted(chosen, reverse=True):
            text = text[:dot] + ';' + text[dot + 1:]
        return text


def parallel_paraphrases(attack: Any, documents: Iterable[tuple[DocumentId, str]],
                         n_jobs: int) -> Iterator[tuple[DocumentId, str]]:
    """Yield completed requests promptly, draining in-flight successes on failure."""

    pending_documents = iter(documents)
    failure = None
    with ThreadPoolExecutor(max_workers=n_jobs) as executor:
        pending = {}

        def submit_one() -> None:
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


@click.group(context_settings={'help_option_names': ['-h', '--help']})
def main() -> None:
    """Apply watermark attacks to a text file or collection."""


@main.group('attack')
def attack_group() -> None:
    """Attack one text file."""


@main.group('attack-many')
def attack_many_group() -> None:
    """Attack a directory of text files or an id/text JSONL collection."""


def register_attack_commands(group: click.Group, many: bool) -> None:
    """Register each attack type as its own command."""

    methods = {
        'bigram': 'SemStamp-style sentence paraphrase attack; choose a local or OpenAI backend.',
        'full-paraphrase': 'Paraphrase each complete document with a local or OpenAI model.',
        'synonyms': 'Replace a proportion of words with WordNet synonyms.',
        'sentence-merges': 'Merge sentence boundaries with semicolons.',
        'remove-first-sentence': 'Remove the first sentence of each document.',
    }

    for name, help_text in methods.items():
        def callback(input_path: Path, output_path: Path | None = None, output_file: Path | None = None,
                     _method: str = name, **options: Any) -> None:
            destination = output_path if many else output_file
            if _method == 'bigram':
                backend = options.pop('backend')
                _method = 'bigram-openai' if backend == 'openai' else 'bigram'
            elif _method == 'synonyms':
                _method = 'synonyms'
            elif _method == 'full-paraphrase':
                backend = options.pop('backend')
                _method = 'full-paraphrase-local' if backend == 'local' else 'full-paraphrase'
            if _method in ('synonyms', 'sentence-merges'):
                rates = options.pop('rate')
                if len(set(rates)) != len(rates):
                    raise click.UsageError('Each --rate must be distinct.')
                for rate in rates:
                    target = (destination.with_name(f'{destination.stem}-{rate * 100:g}{destination.suffix}')
                              if len(rates) > 1 else destination)
                    process(input_path, target, many=many, method=_method, rate=rate, **options)
            else:
                process(input_path, destination, many=many, method=_method, **options)

        command = click.command(name, help=help_text)(callback)
        command = click.argument('input_path', type=click.Path(exists=True, path_type=Path))(command)
        if many:
            command = click.argument('output_path', type=click.Path(path_type=Path))(command)
            command = click.option('-j', '--n-jobs', type=click.IntRange(min=1), default=10, show_default=True,
                                   help='Maximum concurrent API paraphrase requests.')(command)
        else:
            command = click.argument('output-file', type=click.Path(dir_okay=False, path_type=Path))(command)
            command = click.option('-y', '--yes', is_flag=True,
                                   help='Overwrite an existing output file without asking.')(command)

        if name in ('full-paraphrase', 'bigram'):
            api_options = (
                click.option('-p', '--paraphrase-model', default=None,
                             help='Model name. Local backend requires a model; API backend defaults to gpt-6-luna.'),
                click.option('--max-output-tokens', type=click.IntRange(min=1), default=None,
                             help='Maximum generated tokens.'),
                click.option('-k', '--api-key', 'api_key_file',
                             type=click.Path(exists=True, dir_okay=False, readable=True, path_type=Path),
                             metavar='FILE', help='Read the API key from FILE; defaults to OPENAI_API_KEY.'),
                click.option('--endpoint', help='API base URL.'),
            )
            for option in reversed(api_options):
                command = option(command)
        if name == 'bigram':
            bigram_options = (
                click.option('--backend', type=click.Choice(['local', 'openai']), default='local',
                             show_default=True, help='Use local Pegasus or OpenAI paraphrase generation.'),
                click.option('--beams', type=click.IntRange(min=2), default=25, show_default=True,
                             help='Local Pegasus beams per sentence.'),
                click.option('--candidates', type=click.IntRange(min=2), default=10, show_default=True,
                             help='OpenAI candidates per sentence.'),
                click.option('--threshold', type=click.FloatRange(0, 1), default=.1, show_default=True,
                             help='Maximum relative decrease in BERTScore from the first candidate.'),
                click.option('--device', default=None, help='PyTorch device for BERTScore.'),
            )
            for option in reversed(bigram_options):
                command = option(command)
        if name == 'full-paraphrase':
            command = click.option('--backend', type=click.Choice(['local', 'openai']), default='openai',
                                   show_default=True, help='Run a local Transformers model or OpenAI API.')(command)
            command = click.option('--device', default=None,
                                   help='PyTorch device for the local model.')(command)
        if name in ('synonyms', 'sentence-merges'):
            lexical_options = (
                click.option('--rate', type=click.FloatRange(0, 1), multiple=True, default=(.1,), show_default=True,
                             help='Proportion of selected-category words or eligible boundaries to change; repeat for multiple outputs.'),
                click.option('--seed', type=int, default=42, show_default=True,
                             help='Seed for reproducible attack selection.'),
            )
            for option in reversed(lexical_options):
                command = option(command)
        if name == 'synonyms':
            command = click.option('--replace', 'replace',
                                   type=click.Choice(['nouns', 'content-words', 'all']),
                                   default='content-words', show_default=True,
                                   help='Word category eligible for synonym replacement.')(command)
        group.add_command(command)


register_attack_commands(attack_group, many=False)
register_attack_commands(attack_many_group, many=True)


def process(
        source: Path,
        output: Path,
        *,
        many: bool,
        method: str,
        paraphrase_model: str | None = 'gpt-6-luna',
        api_key_file: Path | None = None,
        endpoint: str | None = None,
        beams: int = 25,
        threshold: float = .1,
        device: str | None = None,
        yes: bool = False,
        n_jobs: int = 10,
        max_output_tokens: int | None = None,
        candidates: int = 10,
        rate: float = .1,
        seed: int = 42,
        replace: str = 'content-words',
) -> None:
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
            if method in ('full-paraphrase', 'bigram-openai'):
                client = stack.enter_context(api_client(read_api_key(api_key_file), endpoint))
                model = paraphrase_model or 'gpt-6-luna'
                if method == 'full-paraphrase':
                    attack = FullParaphraseAttack(client, model, max_output_tokens)
                else:
                    attack = BigramOpenAIAttack(client, model, candidates, threshold,
                                                device, max_output_tokens)
            elif method == 'full-paraphrase-local':
                if not paraphrase_model:
                    raise click.UsageError('--paraphrase-model is required with --backend local.')
                attack = LocalFullParaphraseAttack(paraphrase_model, device, max_output_tokens or 2048)
            elif method == 'bigram':
                attack = BigramAttack(beams, threshold, device)
            elif method == 'synonyms':
                attack = SynonymAttack(rate, seed, replace)
            elif method == 'remove-first-sentence':
                attack = RemoveFirstSentenceAttack()
            else:
                attack = SentenceMergeAttack(rate, seed)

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

            if many and method in ('full-paraphrase', 'bigram-openai'):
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

            if method == 'synonyms':
                effective = (f'{100 * attack.replaced_words / attack.category_words:.2f}%'
                             if attack.category_words else 'n/a (no words in selected category)')
                click.echo(f'Synonym replacement rate ({replace}): nominal {100 * rate:g}%, '
                           f'effective {effective} ({attack.replaced_words}/{attack.category_words} words).', err=True)

    except (OSError, UnicodeError, ValueError, RuntimeError, OpenAIError) as exc:
        raise click.ClickException(describe_api_error(exc)) from exc
