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
from itertools import batched
from pathlib import Path
from statistics import fmean

import click
import pysbd
from tqdm import tqdm

from .document_batches import confirm_overwrite, read_documents


def score_options(command):
    command = click.option('--device', default=None, help='PyTorch device, such as cpu, cuda, or mps.')(command)
    command = click.option('--model', default='roberta-large', show_default=True,
                           help='Hugging Face model used for BERTScore.')(command)
    command = click.option('--batch-size', type=click.IntRange(min=1), default=8, show_default=True,
                           help='Number of sentence pairs scored at once.')(command)
    return command


def load_scorer(model, device, batch_size):
    try:
        from bert_score import BERTScorer
    except ImportError as exc:
        raise click.ClickException('Install BERTScore dependencies with: uv sync --extra bertscore') from exc
    return BERTScorer(model_type=model, lang='en', device=device, batch_size=batch_size)


def sentence_pairs(reference, candidate):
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
def bertscore(reference, candidate, model, device, batch_size):
    """Score CANDIDATE against REFERENCE, both text files."""
    ref_text, candidate_text = reference.read_text(), candidate.read_text()
    if not ref_text.strip() or not candidate_text.strip():
        raise click.ClickException('Both input texts must be nonempty.')
    pairs = sentence_pairs(ref_text, candidate_text)
    scorer = load_scorer(model, device, batch_size)
    precision, recall, f1 = compare(scorer, pairs, batch_size)
    click.echo(f'Sentences: {len(pairs)}\nMean precision: {precision:.6f}\n'
               f'Mean recall: {recall:.6f}\nMean F1: {f1:.6f}')


@click.command('bertscore-many', context_settings={'help_option_names': ['-h', '--help']})
@click.argument('reference', type=click.Path(exists=True, path_type=Path))
@click.argument('candidate', type=click.Path(exists=True, path_type=Path))
@click.argument('output', type=click.Path(dir_okay=False, path_type=Path))
@click.option('-y', '--yes', is_flag=True, help='Overwrite the output without asking.')
@score_options
def bertscore_many(reference, candidate, output, yes, model, device, batch_size):
    """Score matching documents from two JSONL files or directories to CSV."""
    reference, candidate, output = reference.resolve(), candidate.resolve(), output.resolve()
    if output in (reference, candidate) or any(path.is_dir() and output.is_relative_to(path)
                                               for path in (reference, candidate)):
        raise click.ClickException('Output must be separate from the input collections.')
    references = read_documents(reference)
    candidates = read_documents(candidate)
    ref_by_id = {(type(key), key): text for key, text in references}
    candidate_by_id = {(type(key), key): text for key, text in candidates}
    if not references or not candidates:
        raise click.ClickException('Both input collections must contain documents.')
    matched = ref_by_id.keys() & candidate_by_id.keys()
    if not matched:
        raise click.ClickException('Input collections have no matching document IDs.')
    click.echo(f'Matched {len(matched)} documents. Skipped {len(references) - len(matched)} reference '
               f'and {len(candidates) - len(matched)} candidate documents.', err=True)
    documents = []
    for key, text in references:
        if (type(key), key) not in matched:
            continue
        try:
            pairs = sentence_pairs(text, candidate_by_id[(type(key), key)])
        except click.ClickException as exc:
            raise click.ClickException(f'Document {key}: {exc.format_message()}') from exc
        documents.append((key, pairs))
    if output.is_file():
        confirm_overwrite(f'Overwrite {output}?', yes)

    scorer = load_scorer(model, device, batch_size)
    with click.open_file(output.absolute(), 'w', atomic=not output.exists() or output.is_file()) as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(('id', 'sentences', 'precision', 'recall', 'f1'))
        with tqdm(total=len(documents), desc='BERTScore', unit='document') as progress:
            for key, pairs in documents:
                writer.writerow((key, len(pairs), *compare(scorer, pairs, batch_size)))
                progress.update(1)
