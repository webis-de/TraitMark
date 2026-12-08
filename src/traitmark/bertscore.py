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

"""BERTScore between original and rewritten texts.

Texts are split into sentences and the i-th sentences are compared, so both texts
must have the same number of sentences. Scores are averaged over sentences.
"""

import csv
from collections import Counter
from itertools import batched
from pathlib import Path
from statistics import fmean, stdev

import click
import pysbd
from tqdm import tqdm

from .documents import DocumentId, confirm_overwrite, read_documents

type SentencePairs = list[tuple[str, str]]


def load_scorer(model, device, batch_size):
    """Load the configured BERTScore model."""

    try:
        from bert_score import BERTScorer
    except ImportError as exc:
        raise click.ClickException('Install BERTScore dependencies with: uv sync --extra bertscore') from exc
    return BERTScorer(model_type=model, lang='en', device=device, batch_size=batch_size)


def sentence_pairs(reference: str, candidate: str) -> SentencePairs:
    """Pair corresponding sentences of two texts."""

    segmenter = pysbd.Segmenter(language='en', clean=False)
    references = [sentence.strip() for sentence in segmenter.segment(reference) if sentence.strip()]
    candidates = [sentence.strip() for sentence in segmenter.segment(candidate) if sentence.strip()]
    if not references or not candidates:
        raise click.ClickException('Both input texts must contain at least one sentence.')
    if len(references) != len(candidates):
        raise click.ClickException(f'Sentence counts differ: reference has {len(references)}, '
                                   f'candidate has {len(candidates)}. Sentence alignment is required.')
    return list(zip(references, candidates, strict=True))


def text_pairs(reference: str, candidate: str, whole_text: bool) -> SentencePairs:
    """Pair sentences, or the whole texts with ``whole_text``."""

    if not whole_text:
        return sentence_pairs(reference, candidate)
    if not reference.strip() or not candidate.strip():
        raise click.ClickException('Both input texts must be nonempty.')
    return [(reference, candidate)]


def compare(scorer, pairs: SentencePairs, batch_size: int) -> tuple[float, float, float]:
    """Average precision, recall and F1 across text pairs."""

    scores = []
    for group in batched(pairs, batch_size):
        precision, recall, f1 = scorer.score([candidate for _, candidate in group],
                                             [reference for reference, _ in group])
        scores.extend(zip(precision.tolist(), recall.tolist(), f1.tolist(), strict=True))
    return tuple(fmean(column) for column in zip(*scores, strict=True))


def score_texts(reference: Path, candidate: Path, *, model: str, device: str | None, batch_size: int,
                whole_text: bool) -> None:
    """Print the BERTScore of one candidate text against its reference."""

    pairs = text_pairs(reference.read_text(), candidate.read_text(), whole_text)
    scorer = load_scorer(model, device, batch_size)
    precision, recall, f1 = compare(scorer, pairs, batch_size)
    unit = 'Text pairs' if whole_text else 'Sentences'
    click.echo(f'{unit}: {len(pairs)}\nMean precision: {precision:.6f}\n'
               f'Mean recall: {recall:.6f}\nMean F1: {f1:.6f}')


def collection_pairs(reference: Path, candidates: list[Path], whole_text: bool):
    """Pair each reference document with its versions in the candidate collections.

    Documents are matched by ID. Returns ``[(id, [pairs per candidate collection])]``
    for every reference document with at least one scorable candidate.
    """

    def by_id(collection):
        # Include the type so that the IDs 1 and "1" stay distinct.
        return {(type(key), key): text for key, text in collection}

    references = read_documents(reference)
    reference_texts = by_id(references)
    candidate_maps = [by_id(read_documents(path)) for path in candidates]
    matched = set(reference_texts).intersection(set().union(*candidate_maps))
    if not matched:
        raise click.ClickException('Input collections have no matching document IDs.')
    skipped = sum(len(mapping.keys() - reference_texts.keys()) for mapping in candidate_maps)
    click.echo(f'Matched {len(matched)} documents. Skipped {len(references) - len(matched)} reference '
               f'and {skipped} candidate documents.', err=True)

    documents = []
    invalid_pairs = Counter()
    for key, text in tqdm(references, desc='Preparing texts' if whole_text else 'Aligning sentences', unit='document'):
        if (type(key), key) not in matched:
            continue
        pairs = []
        for path, mapping in zip(candidates, candidate_maps, strict=True):
            if (type(key), key) not in mapping:
                continue
            try:
                pairs.append(text_pairs(text, mapping[(type(key), key)], whole_text))
            except click.ClickException:
                invalid_pairs[path] += 1
        if pairs:
            documents.append((key, pairs))

    if invalid_pairs:
        reason = 'empty texts' if whole_text else 'unalignable sentences'
        click.echo(f'Skipped {sum(invalid_pairs.values())} document–candidate pairs with {reason}; '
                   f'{len(matched) - len(documents)} documents have no scorable candidates.', err=True)
        for path, count in invalid_pairs.items():
            click.echo(f'  {path.name}: {count} skipped', err=True)
    if not documents:
        raise click.ClickException('No matching documents have scorable text pairs.')
    return documents


def score_row(key: DocumentId, scores: list[tuple[float, float, float]], pair_count: int,
              multiple: bool) -> tuple:
    """Format one CSV row: the scores, or their mean and SD across candidate collections."""

    if not multiple:
        return key, pair_count, *scores[0]
    statistics = [value for column in zip(*scores, strict=True)
                  for value in (fmean(column), stdev(column) if len(column) > 1 else '')]
    return key, pair_count, len(scores), *statistics


def score_collections(reference: Path, candidates: list[Path], output: Path | None, *, yes: bool, model: str,
                      device: str | None, batch_size: int, whole_text: bool) -> None:
    """Write per-document BERTScores of candidate collections as CSV (to stdout without ``output``)."""

    documents = collection_pairs(reference, candidates, whole_text)
    if output is not None and output.is_file():
        confirm_overwrite(f'Overwrite {output}?', yes)

    scorer = load_scorer(model, device, batch_size)
    multiple = len(candidates) > 1
    unit = 'text_pairs' if whole_text else 'sentences'
    header = (('id', unit, 'candidates', 'precision', 'precision_stddev', 'recall', 'recall_stddev', 'f1',
               'f1_stddev') if multiple else ('id', unit, 'precision', 'recall', 'f1'))

    with click.open_file(output if output is not None else '-', 'w',
                         atomic=output is not None and (not output.exists() or output.is_file())) as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(header)
        for key, pair_groups in tqdm(documents, desc='BERTScore', unit='document'):
            scores = [compare(scorer, pairs, batch_size) for pairs in pair_groups]
            writer.writerow(score_row(key, scores, len(pair_groups[0]), multiple))
