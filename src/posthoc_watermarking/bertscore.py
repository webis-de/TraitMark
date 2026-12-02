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

import csv
from collections import Counter
from itertools import batched
from pathlib import Path
from statistics import fmean, stdev

import click
import pysbd
from tqdm import tqdm

from .document_batches import confirm_overwrite, read_documents


def score_options(command):
    """Add shared BERTScore options to a command."""

    command = click.option('--device', default=None, help='PyTorch device, such as cpu, cuda, or mps.')(command)
    command = click.option('--model', default='roberta-large', show_default=True,
                           help='Hugging Face model used for BERTScore.')(command)
    command = click.option('--batch-size', type=click.IntRange(min=1), default=8, show_default=True,
                           help='Number of sentence pairs scored at once.')(command)
    command = click.option('--whole-text', is_flag=True,
                           help='Score each full text pair instead of aligning sentences; model length limits apply.')(command)
    return command


def load_scorer(model, device, batch_size):
    """Load the configured BERTScore model."""

    try:
        from bert_score import BERTScorer
    except ImportError as exc:
        raise click.ClickException('Install BERTScore dependencies with: uv sync --extra bertscore') from exc
    return BERTScorer(model_type=model, lang='en', device=device, batch_size=batch_size)


def sentence_pairs(reference, candidate):
    """Align corresponding sentences from two texts."""

    segmenter = pysbd.Segmenter(language='en', clean=False)
    references = [sentence.strip() for sentence in segmenter.segment(reference) if sentence.strip()]
    candidates = [sentence.strip() for sentence in segmenter.segment(candidate) if sentence.strip()]
    if not references or not candidates:
        raise click.ClickException('Both input texts must contain at least one sentence.')
    if len(references) != len(candidates):
        raise click.ClickException(f'Sentence counts differ: reference has {len(references)}, '
                                   f'candidate has {len(candidates)}. Sentence alignment is required.')
    return list(zip(references, candidates, strict=True))


def compare(scorer, pairs, batch_size):
    """Average precision, recall and F1 across sentence pairs."""

    scores = []
    for group in batched(pairs, batch_size):
        precision, recall, f1 = scorer.score([candidate for _, candidate in group],
                                             [reference for reference, _ in group])
        scores.extend(zip(precision.tolist(), recall.tolist(), f1.tolist(), strict=True))
    return tuple(fmean(column) for column in zip(*scores, strict=True))


@click.command(context_settings={'help_option_names': ['-h', '--help']})
@click.argument('reference', type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.argument('candidate', type=click.Path(exists=True, dir_okay=False, path_type=Path))
@score_options
def bertscore(reference, candidate, model, device, batch_size, whole_text):
    """Score CANDIDATE against REFERENCE, both text files."""

    ref_text, candidate_text = reference.read_text(), candidate.read_text()
    if whole_text and (not ref_text.strip() or not candidate_text.strip()):
        raise click.ClickException('Both input texts must be nonempty.')
    pairs = [(ref_text, candidate_text)] if whole_text else sentence_pairs(ref_text, candidate_text)
    scorer = load_scorer(model, device, batch_size)
    precision, recall, f1 = compare(scorer, pairs, batch_size)
    unit = 'Text pairs' if whole_text else 'Sentences'
    click.echo(f'{unit}: {len(pairs)}\nMean precision: {precision:.6f}\n'
               f'Mean recall: {recall:.6f}\nMean F1: {f1:.6f}')


@click.command('bertscore-many', context_settings={'help_option_names': ['-h', '--help']})
@click.argument('reference', type=click.Path(exists=True, path_type=Path))
@click.argument('candidate', nargs=-1, required=True, type=click.Path(exists=True, path_type=Path))
@click.option('-o', '--output', type=click.Path(dir_okay=False, path_type=Path))
@click.option('-y', '--yes', is_flag=True, help='Overwrite the output without asking.')
@score_options
def bertscore_many(reference, candidate, output, yes, model, device, batch_size, whole_text):
    """Score reference IDs present in at least one CANDIDATE collection.

    Multiple candidates produce mean and sample standard deviation per metric.
    """

    reference = reference.resolve()
    candidates_paths = [path.resolve() for path in candidate]
    output = output.resolve() if output is not None else None
    inputs = [reference, *candidates_paths]
    if output is not None and (output in inputs or any(path.is_dir() and output.is_relative_to(path)
                                                        for path in inputs)):
        raise click.ClickException('Output must be separate from the input collections.')
    references = read_documents(reference)
    ref_by_id = {(type(key), key): text for key, text in references}
    collections = [read_documents(path) for path in candidates_paths]
    candidate_maps = [{(type(key), key): text for key, text in collection} for collection in collections]
    matched = set(ref_by_id).intersection(set().union(*candidate_maps))
    if not matched:
        raise click.ClickException('Input collections have no matching document IDs.')
    skipped = sum(len(mapping.keys() - ref_by_id.keys()) for mapping in candidate_maps)
    click.echo(f'Matched {len(matched)} documents. Skipped {len(references) - len(matched)} reference '
               f'and {skipped} candidate documents.', err=True)
    documents = []
    invalid_pairs = Counter()
    for key, text in tqdm(references, desc='Preparing texts' if whole_text else 'Aligning sentences', unit='document'):
        if (type(key), key) not in matched:
            continue
        pairs = []
        for path, mapping in zip(candidates_paths, candidate_maps, strict=True):
            if (type(key), key) not in mapping:
                continue
            try:
                candidate_text = mapping[(type(key), key)]
                if whole_text:
                    if not text.strip() or not candidate_text.strip():
                        raise click.ClickException('Both input texts must be nonempty.')
                    pairs.append([(text, candidate_text)])
                else:
                    pairs.append(sentence_pairs(text, candidate_text))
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
    if output is not None and output.is_file():
        confirm_overwrite(f'Overwrite {output}?', yes)

    scorer = load_scorer(model, device, batch_size)
    with click.open_file(output if output is not None else '-', 'w',
                         atomic=output is not None and (not output.exists() or output.is_file())) as stream:
        writer = csv.writer(stream, lineterminator='\n')
        unit = 'text_pairs' if whole_text else 'sentences'
        if len(candidate_maps) == 1:
            writer.writerow(('id', unit, 'precision', 'recall', 'f1'))
        else:
            writer.writerow(('id', unit, 'candidates', 'precision', 'precision_stddev',
                             'recall', 'recall_stddev', 'f1', 'f1_stddev'))
        with tqdm(total=len(documents), desc='BERTScore', unit='document') as progress:
            for key, pair_groups in documents:
                scores = [compare(scorer, pairs, batch_size) for pairs in pair_groups]
                if len(candidate_maps) == 1:
                    writer.writerow((key, len(pair_groups[0]), *scores[0]))
                else:
                    columns = zip(*scores, strict=True)
                    statistics = [value for column in columns
                                  for value in (fmean(column), stdev(column) if len(column) > 1 else '')]
                    writer.writerow((key, len(pair_groups[0]), len(scores), *statistics))
                progress.update(1)
