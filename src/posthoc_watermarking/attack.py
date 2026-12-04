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

"""Attacks that try to remove a watermark by rewriting watermarked text.

Each attack class exposes ``text(text) -> str``:

- :class:`BigramAttack` is SemStamp's bigram paraphrase attack: paraphrase each sentence with Pegasus beam search
  and pick the candidate with the fewest bigrams shared with the original among those that BERTScore deems close
  enough in meaning.
- :class:`BigramOpenAIAttack` applies the same selection to sentence paraphrases from an API model.
- :class:`FullParaphraseAttack` and :class:`LocalFullParaphraseAttack` paraphrase whole documents.
- :class:`SynonymAttack`, :class:`SentenceMergeAttack` and :class:`RemoveFirstSentenceAttack` make cheap, seeded
  lexical or structural edits.

:func:`process` applies an attack to a single file or to a resumable collection.
"""

import hashlib
import json
import random
import re
import sys
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack
from pathlib import Path
from threading import Lock
from typing import Any

import click
import pysbd
from tqdm import tqdm

from .batches import MAX_CONTENT_ATTEMPTS, is_content_rejection
from .documents import DocumentId

ATTACK_DEPENDENCIES_HINT = 'Install attack dependencies with: uv sync --extra attack'
# Models used by SemStamp's bigram attack.
PEGASUS_MODEL = 'tuner007/pegasus_paraphrase'
OVERLAP_TOKENIZER = 'AbeHou/opt-1.3b-semstamp'
BERTSCORE_MODEL = 'microsoft/deberta-xlarge-mnli'
# Pegasus paraphrases at most this many tokens; longer sentences are paraphrased in chunks.
PEGASUS_MAX_TOKENS = 60
# Attempts to obtain enough parseable candidates from an API model.
MAX_CANDIDATE_LIST_ATTEMPTS = 10
# One item of a numbered list ("1. ...", "2) ...", ...), up to the next item or the end of the text.
NUMBERED_ITEM = re.compile(r'^\s*\d+[.)\]\*·:]\s+(.+?)(?=\n\s*\d+[.)\]\*·:]\s+|\Z)', flags=re.MULTILINE | re.DOTALL)
# Penn Treebank tag prefixes and the WordNet parts of speech they correspond to.
WORDNET_POS = {'NN': 'n', 'VB': 'v', 'JJ': 'a', 'RB': 'r'}
NOUN_TAGS = {'NN', 'NNS', 'NNP', 'NNPS'}
# Comparative and superlative suffixes by tag.
DEGREE_SUFFIXES = {'JJR': 'er', 'JJS': 'est', 'RBR': 'er', 'RBS': 'est'}
# Closing punctuation that may follow a sentence's full stop.
CLOSING_PUNCTUATION = '\"”’)]}'


def content_filter_response(response: Any) -> bool:
    """Check whether a completed or incomplete API response was content-filtered."""

    details = getattr(response, 'incomplete_details', None)
    reason = getattr(details, 'reason', None)
    return is_content_rejection({'incomplete_details': {'reason': reason}})


def report_original_fallback(scope: str) -> None:
    """Report that the original text was retained after content filtering."""

    tqdm.write(f'Content filter rejected {scope}; retaining the original.', file=sys.stderr)


def output_token_options(max_output_tokens: int | None) -> dict:
    """Return the request option limiting output tokens, if a limit is set."""

    return {'max_output_tokens': max_output_tokens} if max_output_tokens is not None else {}


def incomplete_reason(response: Any) -> str | None:
    """Return the reason the provider gave for an incomplete response."""

    return getattr(getattr(response, 'incomplete_details', None), 'reason', None)


def create_unfiltered_response(client: Any, model: str, prompt: str, options: dict) -> Any | None:
    """Request a response, retrying content-filtered attempts.

    Returns ``None`` if every attempt was filtered, whether by an API error or an incomplete response.
    """

    for _ in range(MAX_CONTENT_ATTEMPTS):
        try:
            response = client.responses.create(model=model, input=prompt, **options)
        except Exception as exc:
            if not is_content_rejection(exc):
                raise
            continue
        if not content_filter_response(response):
            return response
    return None


def default_device(torch: Any, device: str | None) -> str:
    """Return the requested device, or CUDA if available, or the CPU."""

    return device or ('cuda' if torch.cuda.is_available() else 'cpu')


def sentence_spans(segmenter: pysbd.Segmenter, text: str) -> Iterator[tuple[int, int]]:
    """Yield the character range of each nonempty sentence, excluding surrounding whitespace."""

    for span in segmenter.segment(text):
        if not span.sent.strip():
            continue
        yield span.end - len(span.sent.lstrip()), span.start + len(span.sent.rstrip())


def seeded_rng(seed: int, text: str) -> random.Random:
    """Create a random generator that depends on the seed and the text, so that edits are reproducible."""

    digest = hashlib.sha256(text.encode('utf-8')).hexdigest()
    return random.Random(f'{seed}:{digest}')


def select_candidate(original_ids: Sequence[int], candidate_ids: Sequence[Sequence[int]],
                     scores: Sequence[float], threshold: float) -> int:
    """Select the minimum-overlap candidate satisfying the paper's score constraint.

    A candidate is acceptable if its score is at most ``threshold`` (relative) below the first candidate's score.
    Among those, the one sharing the fewest bigrams with the original wins; ties go to the earlier candidate.
    """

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
            raise click.ClickException(ATTACK_DEPENDENCIES_HINT) from exc

        self.torch = torch
        self.device = default_device(torch, device)
        self.beams = beams
        self.threshold = threshold
        self.tokenizer = PegasusTokenizer.from_pretrained(PEGASUS_MODEL)
        self.model = PegasusForConditionalGeneration.from_pretrained(PEGASUS_MODEL).to(self.device).eval()
        # Bigram overlap is measured with the tokenizer of SemStamp's generator model.
        self.overlap_tokenizer = AutoTokenizer.from_pretrained(OVERLAP_TOKENIZER)
        self.scorer = BERTScorer(model_type=BERTSCORE_MODEL, rescale_with_baseline=True,
                                 lang='en', device=self.device)
        self.segmenter = pysbd.Segmenter(language='en', char_span=True)

    def sentence(self, sentence: str) -> str:
        """Paraphrase a sentence and select an attack candidate."""

        tokens = self.tokenizer(sentence, verbose=False)['input_ids']
        if len(tokens) > PEGASUS_MAX_TOKENS:
            return self.long_sentence(sentence)

        batch = self.tokenizer([sentence], return_tensors='pt', padding=True)
        batch = {key: value.to(self.device) for key, value in batch.items()}
        with self.torch.inference_mode():
            ids = self.model.generate(**batch, max_length=PEGASUS_MAX_TOKENS, num_beams=self.beams,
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
        """Paraphrase long sentences in contiguous, whitespace-delimited chunks.

        Each chunk greedily takes as many words as fit within Pegasus's input limit. Whitespace between chunks
        is preserved.
        """

        parts = re.findall(r'\S+\s*', sentence)
        output = []
        start = 0
        while start < len(parts):
            end = start
            for candidate_end in range(start + 1, len(parts) + 1):
                chunk = ''.join(parts[start:candidate_end]).rstrip()
                if len(self.tokenizer(chunk, verbose=False)['input_ids']) > PEGASUS_MAX_TOKENS:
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
        for start, end in sentence_spans(self.segmenter, text):
            parts.extend((text[cursor:start], self.sentence(text[start:end])))
            cursor = end

        parts.append(text[cursor:])
        return ''.join(parts)


class ContentFiltered(ValueError):
    """The provider filtered a paraphrase response."""


class FullParaphraseAttack:
    """Paraphrase complete documents with an API model."""

    def __init__(self, client: Any, model: str, max_output_tokens: int | None = None) -> None:
        """Initialize the attack and its model dependencies."""

        self.client = client
        self.model = model
        self.max_output_tokens = max_output_tokens

    def text(self, text: str) -> str:
        """Apply the attack to a complete text."""

        response = create_unfiltered_response(self.client, self.model, f'Paraphrase: {text}',
                                              output_token_options(self.max_output_tokens))
        if response is None:
            report_original_fallback('document')
            return text

        result = response.output_text
        if response.status != 'completed' or not result or not result.strip():
            reason = incomplete_reason(response)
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
            raise click.ClickException(ATTACK_DEPENDENCIES_HINT) from exc

        self.torch = torch
        self.device = default_device(torch, device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name).to(self.device).eval()
        self.max_output_tokens = max_output_tokens

    def text(self, text: str) -> str:
        """Generate one full-document paraphrase while preserving its meaning."""

        messages = [
            {'role': 'user', 'content': f'Paraphrase the following text while preserving its meaning:\n\n{text}'}]
        # Base models without a chat template get the plain instruction.
        if getattr(self.tokenizer, 'chat_template', None):
            prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            prompt = messages[0]['content']
        inputs = self.tokenizer(prompt, return_tensors='pt').to(self.device)
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=self.max_output_tokens,
                                         do_sample=False, pad_token_id=self.tokenizer.eos_token_id)
        # Decode only the generated continuation, not the echoed prompt.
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
            raise click.ClickException(ATTACK_DEPENDENCIES_HINT) from exc

        self.client, self.model = client, model
        self.candidates, self.threshold = candidates, threshold
        self.max_output_tokens = max_output_tokens
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(OVERLAP_TOKENIZER)
        self.scorer = BERTScorer(model_type=BERTSCORE_MODEL, rescale_with_baseline=True,
                                 lang='en', device=default_device(torch, device))
        self.scoring_lock = Lock()

    def request_candidates(self, sentence: str, context: Sequence[str]) -> list[str] | None:
        """Ask the model for numbered paraphrases until enough can be parsed.

        Returns ``None`` if the request was content-filtered.
        """

        prompt = (f'Previous context: {context} \n'
                  f' Paraphrase in {self.candidates} different ways and return a numbered list : {sentence}')
        options = output_token_options(self.max_output_tokens)
        for _ in range(MAX_CANDIDATE_LIST_ATTEMPTS):
            response = create_unfiltered_response(self.client, self.model, prompt, options)
            if response is None:
                return None
            if response.status != 'completed' or not response.output_text:
                raise ValueError(f'API returned no completed paraphrases (status: {response.status}, '
                                 f'reason: {incomplete_reason(response) or "not provided"}).')
            candidates = [item.strip() for item in NUMBERED_ITEM.findall(response.output_text) if item.strip()]
            if len(candidates) >= self.candidates:
                return candidates[:self.candidates]
        raise ValueError(f'API did not return {self.candidates} numbered paraphrases after '
                         f'{MAX_CANDIDATE_LIST_ATTEMPTS} attempts.')

    def sentence(self, sentence: str, context: Sequence[str]) -> str:
        """Paraphrase a sentence and select an attack candidate."""

        candidates = self.request_candidates(sentence, context)
        if candidates is None:
            report_original_fallback('sentence')
            return sentence

        # The local tokenizer and scorer are shared between concurrent documents.
        with self.scoring_lock, self.torch.inference_mode():
            _, _, f1 = self.scorer.score(candidates, [sentence] * len(candidates))
            scores = f1.tolist()
            # API candidates have no beam order. The best-scoring one takes the place of the first beam as the
            # baseline of the score constraint.
            reference = max(range(len(scores)), key=scores.__getitem__)
            order = [reference] + [i for i in range(len(scores)) if i != reference]
            candidates = [candidates[i] for i in order]
            scores = [scores[i] for i in order]
            original_ids = self.tokenizer(sentence)['input_ids']
            candidate_ids = [self.tokenizer(candidate)['input_ids'] for candidate in candidates]
            return candidates[select_candidate(original_ids, candidate_ids, scores, self.threshold)]

    def text(self, text: str) -> str:
        """Apply the attack to a complete text, giving the model the preceding original sentences as context."""

        segmenter = pysbd.Segmenter(language='en', char_span=True)
        parts, context, cursor = [], [], 0
        for start, end in sentence_spans(segmenter, text):
            sentence = text[start:end]
            parts.extend((text[cursor:start], self.sentence(sentence, context)))
            context.append(sentence)
            cursor = end
        parts.append(text[cursor:])
        return ''.join(parts)


class SynonymAttack:
    """Replace a deterministic sample of eligible words with WordNet synonyms."""

    def __init__(self, rate: float, seed: int, replace: str = 'content-words') -> None:
        """Load WordNet and the POS tagger, downloading their data if necessary.

        ``replace`` selects the eligible words: ``'nouns'`` or ``'content-words'`` (nouns, verbs, adjectives and
        adverbs). The counters accumulate over all texts to report the effective replacement rate.
        """

        try:
            import nltk
            from nltk.corpus import wordnet
            from nltk.tokenize import TreebankWordTokenizer
        except ImportError as exc:
            raise click.ClickException(ATTACK_DEPENDENCIES_HINT) from exc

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
        # Load lazily initialized resources now rather than in concurrent first use.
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

        part_of_speech = next((pos for prefix, pos in WORDNET_POS.items() if tag.startswith(prefix)), None)
        synsets = self.wordnet.synsets(token.lower(), pos=part_of_speech)
        if not synsets:
            return []
        # WordNet lists the most frequent sense first.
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
            # Third-person singular verbs take the same suffix as regular plurals.
            return SynonymAttack.pluralize(replacement)
        return replacement + DEGREE_SUFFIXES.get(tag, '')

    def eligible(self, word: str, tag: str) -> bool:
        """Check whether a word belongs to the category selected for replacement."""

        if not word.isalpha():
            return False
        if self.replace == 'nouns':
            return tag in NOUN_TAGS
        if self.replace == 'content-words':
            return tag.startswith(tuple(WORDNET_POS))
        return True

    def text(self, text: str) -> str:
        """Replace the requested percentage of words in the selected category, when possible.

        The rate applies to all words in the category, but only words with a synonym can be replaced, so the
        effective rate may be lower.
        """

        spans = list(self.tokenizer.span_tokenize(text))
        tokens = [text[start:end] for start, end in spans]
        tags = self.nltk.pos_tag(tokens)
        candidates = []
        category_count = 0
        for (start, end), (word, tag) in zip(spans, tags, strict=True):
            if not self.eligible(word, tag):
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
        rng = seeded_rng(self.seed, text)
        chosen = rng.sample(candidates, count)
        replacements = []
        for start, end, word, tag, alternatives in chosen:
            replacements.append((start, end, rng.choice(alternatives)))
        # Replace from the end so that earlier offsets stay valid.
        for start, end, replacement in sorted(replacements, reverse=True):
            text = text[:start] + replacement + text[end:]
        return text


class RemoveFirstSentenceAttack:
    """Remove the first sentence while preserving the remaining text."""

    def __init__(self) -> None:
        """Create the sentence segmenter."""

        self.segmenter = pysbd.Segmenter(language='en', char_span=True)

    def text(self, text: str) -> str:
        """Remove the first nonempty sentence."""

        spans = [span for span in self.segmenter.segment(text) if span.sent.strip()]
        if not spans:
            return text
        first = spans[0]
        return text[:first.start] + text[first.end:]


class SentenceMergeAttack:
    """Merge a deterministic sample of sentence boundaries with semicolons."""

    def __init__(self, rate: float, seed: int) -> None:
        """Set the share of boundaries to merge and create the sentence segmenter."""

        self.rate = rate
        self.seed = seed
        self.segmenter = pysbd.Segmenter(language='en', char_span=True)

    @staticmethod
    def final_full_stop(text: str, span: Any) -> int | None:
        """Return the position of the full stop ending a sentence, if it ends with one.

        Trailing whitespace and closing quotes or brackets are skipped. Ellipses do not count.
        """

        cursor = span.end
        while cursor > span.start and text[cursor - 1].isspace():
            cursor -= 1
        while cursor > span.start and text[cursor - 1] in CLOSING_PUNCTUATION:
            cursor -= 1
        dot = cursor - 1
        if dot > span.start and text[dot] == '.' and text[dot - 1] != '.':
            return dot
        return None

    def text(self, text: str) -> str:
        """Replace selected sentence-ending full stops with semicolons."""

        spans = [span for span in self.segmenter.segment(text) if span.sent.strip()]
        # The last sentence has no following boundary to merge.
        boundaries = [dot for span in spans[:-1] if (dot := self.final_full_stop(text, span)) is not None]

        count = round(self.rate * len(boundaries))
        if not count:
            return text
        chosen = seeded_rng(self.seed, text).sample(boundaries, count)
        for dot in sorted(chosen, reverse=True):
            text = text[:dot] + ';' + text[dot + 1:]
        return text


def parallel_paraphrases(attack: Any, documents: Iterable[tuple[DocumentId, str]],
                         n_jobs: int) -> Iterator[tuple[DocumentId, str]]:
    """Yield completed requests promptly, draining in-flight successes on failure.

    At most ``n_jobs`` documents are in flight. After the first failure no new documents are submitted, but
    results already in flight are still yielded (so that they are saved) before the failure is raised.
    """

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


# CLI attack names and backends map onto these attack methods.
METHODS = {
    ('bigram', 'local'): 'bigram',
    ('bigram', 'openai'): 'bigram-openai',
    ('full-paraphrase', 'openai'): 'full-paraphrase',
    ('full-paraphrase', 'local'): 'full-paraphrase-local',
}

DEFAULT_ATTACK_MODEL = 'gpt-6-luna'


def run_attack(name: str, source: Path, output: Path, *, many: bool, backend: str | None = None,
               rates: Sequence[float] = (), **options: Any) -> None:
    """Run the attack ``name`` once, or once per rate for rate-based attacks.

    With several rates, the rate is appended to each output name, e.g.
    ``attacked-10.jsonl`` and ``attacked-25.jsonl``.
    """

    method = METHODS.get((name, backend), name)
    if not rates:
        process(source, output, many=many, method=method, **options)
        return
    for rate in rates:
        target = output.with_name(f'{output.stem}-{rate * 100:g}{output.suffix}') if len(rates) > 1 else output
        process(source, target, many=many, method=method, rate=rate, **options)


def create_attack(method: str, *, client: Any, paraphrase_model: str | None, beams: int, threshold: float,
                  device: str | None, max_output_tokens: int | None, candidates: int, rate: float, seed: int,
                  replace: str) -> Any:
    """Instantiate the attack for ``method``. ``client`` is only used by API-backed attacks."""

    if method == 'full-paraphrase':
        return FullParaphraseAttack(client, paraphrase_model or DEFAULT_ATTACK_MODEL, max_output_tokens)
    if method == 'bigram-openai':
        return BigramOpenAIAttack(client, paraphrase_model or DEFAULT_ATTACK_MODEL, candidates, threshold,
                                  device, max_output_tokens)
    if method == 'full-paraphrase-local':
        if not paraphrase_model:
            raise click.UsageError('--paraphrase-model is required with --backend local.')
        return LocalFullParaphraseAttack(paraphrase_model, device, max_output_tokens or 2048)
    if method == 'bigram':
        return BigramAttack(beams, threshold, device)
    if method == 'synonyms':
        return SynonymAttack(rate, seed, replace)
    if method == 'remove-first-sentence':
        return RemoveFirstSentenceAttack()
    return SentenceMergeAttack(rate, seed)


def read_attack_inputs(source: Path, output: Path, many: bool) -> tuple[list[tuple[DocumentId, str]], dict]:
    """Read the documents to attack.

    Returns the documents and, for collections, the full input records by JSON-encoded
    ID, so that extra JSONL fields are carried over to the output.
    """

    from .documents import read_documents, read_jsonl_records

    if not many:
        if source.is_dir():
            raise click.ClickException('Single-document input must be a text file.')
        return [(None, source.read_text())], {}

    directory = source.is_dir()
    if directory and output.exists() and not output.is_dir():
        raise click.ClickException('Directory input requires an output directory.')
    if not directory and output.is_dir():
        raise click.ClickException('Output must be a file for file input.')
    if directory:
        documents = read_documents(source)
        return documents, {json.dumps(key): {'id': key} for key, _ in documents}
    records = read_jsonl_records(source, allow_extra=True)
    return [(record['id'], record['text']) for record in records], {json.dumps(record['id']): record
                                                                   for record in records}


def check_attack_targets(documents, source: Path, output: Path, directory: bool, api_key_file: Path | None) -> None:
    """Make sure no output overwrites an input, the API key, or escapes the output directory."""

    if source == output or (directory and output.is_relative_to(source)):
        raise click.ClickException('Output must be separate from the input and outside its directory.')
    key_file = api_key_file.resolve() if api_key_file else None
    if key_file == output:
        raise click.ClickException('Output must be distinct from the API key file.')
    for target in ([output / key for key, _ in documents] if directory else [output]):
        if directory and not target.resolve().is_relative_to(output):
            raise click.ClickException('Output path escapes the output directory.')
        if key_file and target.resolve() == key_file:
            raise click.ClickException('Output must be distinct from the API key file.')


def unfinished_documents(documents, output: Path, directory: bool):
    """Skip documents already present in the output, so that a collection run resumes."""

    from .documents import read_documents

    if directory:
        return [(key, text) for key, text in documents if not (output / key).exists()]
    if output.exists():
        completed = {json.dumps(key) for key, _ in read_documents(output, allow_extra=True)}
        return [(key, text) for key, text in documents if json.dumps(key) not in completed]
    return documents


def open_jsonl_appender(stack: ExitStack, output: Path):
    """Open a JSONL output for appending, repairing a final line cut off by an interruption."""

    output.parent.mkdir(parents=True, exist_ok=True)
    needs_newline = False
    if output.exists() and output.stat().st_size:
        with output.open('rb') as existing:
            existing.seek(-1, 2)
            needs_newline = existing.read(1) != b'\n'
    stream = stack.enter_context(output.open('a', newline=''))
    if needs_newline:
        stream.write('\n')
        stream.flush()
    return stream


def process(
        source: Path,
        output: Path,
        *,
        many: bool,
        method: str,
        paraphrase_model: str | None = DEFAULT_ATTACK_MODEL,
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
    """Apply an attack to one text file or to a collection.

    Collection runs append each result as it completes and skip documents that are
    already in the output, so rerunning an interrupted command resumes it.
    """

    from openai import OpenAIError

    from .documents import atomic_text, confirm_overwrite
    from .provider import api_client, describe_api_error, read_api_key

    source, output = source.resolve(), output.resolve()
    directory = many and source.is_dir()
    # Reject obvious conflicts before reading any input; check_attack_targets then checks every target path.
    if source == output or (directory and output.is_relative_to(source)):
        raise click.ClickException('Output must be separate from the input and outside its directory.')
    if api_key_file and output == api_key_file.resolve():
        raise click.ClickException('Output must be distinct from the API key file.')

    documents, records_by_id = read_attack_inputs(source, output, many)
    if not documents:
        raise click.ClickException('No input documents found.')
    check_attack_targets(documents, source, output, directory, api_key_file)
    if not many and output.is_file():
        confirm_overwrite(f'Overwrite existing output at {output}?', yes)

    api_backed = method in ('full-paraphrase', 'bigram-openai')
    try:
        if many:
            documents = unfinished_documents(documents, output, directory)
        if not documents:
            click.echo('All documents already completed.', err=True)
            return

        with ExitStack() as stack:
            client = stack.enter_context(api_client(read_api_key(api_key_file), endpoint)) if api_backed else None
            attack = create_attack(method, client=client, paraphrase_model=paraphrase_model, beams=beams,
                                   threshold=threshold, device=device, max_output_tokens=max_output_tokens,
                                   candidates=candidates, rate=rate, seed=seed, replace=replace)
            stream = open_jsonl_appender(stack, output) if many and not directory else None

            if many and api_backed:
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
                                         atomic=not output.exists() or output.is_file()) as single:
                        single.write(rewritten)

            if method == 'synonyms':
                report_synonym_rate(attack, rate, replace)

    except (OSError, UnicodeError, ValueError, RuntimeError, OpenAIError) as exc:
        raise click.ClickException(describe_api_error(exc)) from exc


def report_synonym_rate(attack: 'SynonymAttack', rate: float, replace: str) -> None:
    """Compare the requested synonym replacement rate with the rate actually achieved."""

    effective = (f'{100 * attack.replaced_words / attack.category_words:.2f}%'
                 if attack.category_words else 'n/a (no words in selected category)')
    click.echo(f'Synonym replacement rate ({replace}): nominal {100 * rate:g}%, '
               f'effective {effective} ({attack.replaced_words}/{attack.category_words} words).', err=True)
