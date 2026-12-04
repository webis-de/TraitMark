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
import json
import math
import os
import random
from contextlib import ExitStack
from functools import partial
from pathlib import Path

import click
from openai import OpenAI, OpenAIError
from tqdm import tqdm

from .alignment import DEFAULT_ALIGNMENT_DRIFT, DEFAULT_ALIGNMENT_EDITS, detect_aligned, scoring_workers
from .batch_tracking import cancel_current_batches
from .bertscore import bertscore, bertscore_many
from .collection_batch import segment_document
from .detection import PreparedDetection, detection_statistics, fourier_sign_flip_hits, random_key_p_value, \
    render_detection
from .document_batches import atomic_text, checkpointed, confirm_overwrite, read_documents, register_many_commands, \
    report_detection_summary, validate_alignment, validate_fourier_mc, validate_pairing
from .embedding_transform import EmbeddingTransform, fit_transform, load_embedding_transform
from .paraphrasing import generate_paraphrases
from .provider import DEFAULT_EMBEDDING_MODEL, DEFAULT_MODEL, api_client, describe_api_error, embed_vectors, \
    read_api_key
from .rewrites import align_candidates, choose_rewrites, choose_seeded_rewrites, read_sentences, replenish_candidates
from .seeding import FourierSeeding, SemanticLSH, seeding_metadata
from .scoring import Selection, Sentence, Vector, grouped_scores, random_key_vector, score_vectors, \
    semfield_key_vector, semfield_scores
from . import semstamp


def report_embedding(*args, **kwargs):
    """Load the embedding statistics libraries only for embedding reports."""

    from .reporting import report_embedding as render_embedding_report

    return render_embedding_report(*args, **kwargs)


def observation_count(sentence_count: int, scoring: str, seeding: str, pairing: str | None = None) -> int:
    """Count score observations for the chosen scoring."""

    if scoring in ('ordinary', 'semfield'):
        return sentence_count
    return max(0, sentence_count - 1) if seeding != 'positional' or pairing == 'overlapping' else sentence_count // 2


def validate_finite(_ctx: click.Context, _param: click.Parameter, value: float) -> float:
    """Reject non-finite values that FloatRange's comparisons may not exclude."""

    if not math.isfinite(value):
        raise click.BadParameter('Must be finite.')
    return value


def text_options(command):
    '''Options needed to score a text with the same settings in either command.'''

    options = (
        click.argument('input_file', type=click.Path(exists=True, dir_okay=False, path_type=Path)),
        click.option('-m', '--scoring', type=click.Choice(['ordinary', 'contrastive', 'semstamp', 'semfield']),
                     default='contrastive', show_default=True, help='Watermark scoring mode.'),
        click.option('--seeding', type=click.Choice(['positional', 'lsh', 'fourier']), default='fourier',
                     show_default=True, help='Key seeding for ordinary and contrastive scoring.'),
        click.option('-s', '--seed', type=int, default=42, show_default=True,
                     help='Seed for deterministic key-vector generation.'),
        click.option('--pairing', type=click.Choice(['non-overlapping', 'overlapping']), default=None,
                     help='Contrastive sentence pairing (default: overlapping with semantic seeding, otherwise non-overlapping).'),
        click.option('-a', '--alpha', type=click.FloatRange(0., 1., min_open=True, max_open=True),
                     default=0.01, show_default=True, callback=validate_finite,
                     help='Significance level for power analysis or detection.'),
        click.option('--one-sided', is_flag=True,
                     help='Embed in the positive direction and use one-sided blind detection.'),
        click.option('-k', '--api-key', 'api_key_file',
                     type=click.Path(exists=True, dir_okay=False, readable=True, path_type=Path),
                     metavar='FILE', help='Read the OpenAI API key from FILE. Defaults to OPENAI_API_KEY.'),
        click.option('--endpoint', help='API base URL. Defaults to OPENAI_BASE_URL or the OpenAI endpoint.'),
        click.option('--endpoint-embed', help='API base URL for embeddings. Defaults to --endpoint.'),
        click.option('--api-key-embed', 'api_key_embed_file',
                     type=click.Path(exists=True, dir_okay=False, readable=True, path_type=Path),
                     metavar='FILE', help='Read the embedding API key from FILE. Defaults to --api-key.'),
        click.option('--no-cache', is_flag=True, help='Disable the shared embedding cache.'),
        click.option('-e', '--embedding-model', default=DEFAULT_EMBEDDING_MODEL, show_default=True,
                     help='Embedding model that supports the dimensions parameter.'),
        click.option('--embedding-batch-size', type=click.IntRange(min=1), default=8, show_default=True,
                     help='Maximum texts per immediate embedding request.'),
        click.option('-d', '--dimensions', type=click.IntRange(min=1), default=128, show_default=True,
                     help='Dimension of the embeddings and random key vectors.'),
        click.option('--embedding-transform',
                     type=click.Path(exists=True, dir_okay=False, readable=True, path_type=Path),
                     callback=load_embedding_transform, metavar='FILE',
                     help='Apply centering or whitening fitted by fit-embedding-transform.'),
        click.option('--lsh-bits', type=click.IntRange(1, 64), default=2, show_default=True,
                     help='Number of semantic hash hyperplanes with --seeding lsh.'),
        click.option('--lsh-margin', type=click.FloatRange(0., 1.), default=.01, show_default=True,
                     callback=validate_finite,
                     help='Minimum absolute cosine to hash hyperplanes for rewrite candidates with --seeding lsh.'),
        click.option('--fourier-bandwidth', type=click.FloatRange(min=0., min_open=True), default=.5,
                     show_default=True, callback=validate_finite,
                     help='Embedding-space RBF bandwidth for --seeding fourier.'),
        click.option('--semstamp-bits', type=click.IntRange(2, 16), default=3, show_default=True,
                     help='Number of semantic partition bits for SemStamp.'),
        click.option('--semstamp-margin', type=click.FloatRange(0., 1.), default=.002, show_default=True,
                     callback=validate_finite,
                     help='Minimum cosine distance to partition boundaries for SemStamp candidates.'),
        click.option('-l', '--language', default='en', show_default=True,
                     help='PySBD sentence segmentation language code.'),
    )
    for option in reversed(options):
        command = option(command)
    return command


def run_options(command):
    """Options for running or cancelling a command."""

    options = (
        click.option('--batch', is_flag=True,
                     help='Use the OpenAI Batch API instead of immediate requests.'),
        click.option('--cancel', is_flag=True, help='Cancel API batches for this exact command.'),
        click.option('-y', '--yes', is_flag=True, help='Overwrite existing output files without asking.'),
    )
    for option in reversed(options):
        command = option(command)
    return command


@click.group(context_settings={'help_option_names': ['-h', '--help']})
def main() -> None:
    '''Embed or detect a watermark in a text file.'''


@main.command('fit-embedding-transform')
@click.argument('inputs', nargs=-1, required=True, type=click.Path(exists=True, path_type=Path))
@click.option('-o', '--output', required=True, type=click.Path(dir_okay=False, path_type=Path))
@click.option('--mode', type=click.Choice(['center', 'whiten']), default='whiten', show_default=True)
@click.option('-k', '--api-key', 'api_key_file', type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option('--endpoint', help='API base URL. Defaults to OPENAI_BASE_URL or the OpenAI endpoint.')
@click.option('-e', '--embedding-model', default=DEFAULT_EMBEDDING_MODEL, show_default=True)
@click.option('-d', '--dimensions', type=click.IntRange(min=1), default=128, show_default=True)
@click.option('-l', '--language', default='en', show_default=True)
@click.option('-j', '--n-jobs', type=click.IntRange(min=1), default=10, show_default=True,
              help='Maximum parallel sentence splitting workers and embedding requests.')
@click.option('--embedding-batch-size', type=click.IntRange(min=1), default=8, show_default=True,
              help='Maximum texts per embedding request.')
@click.option('--max-sentences', type=click.IntRange(min=2), default=10_000, show_default=True,
              help='Maximum calibration sentences to sample.')
@click.option('-y', '--yes', is_flag=True, help='Overwrite the output without asking.')
def fit_embedding_transform(
        inputs: tuple[Path, ...],
        output: Path,
        mode: str,
        api_key_file: Path | None,
        endpoint: str | None,
        embedding_model: str,
        dimensions: int,
        language: str,
        n_jobs: int,
        embedding_batch_size: int,
        max_sentences: int,
        yes: bool,
) -> None:
    """Fit a reusable transform from independent calibration JSONL files or text directories."""

    output = output.resolve()
    if any(output == path.resolve() or
           (path.is_dir() and output.suffix.lower() == '.txt' and output.is_relative_to(path.resolve()))
           for path in (*inputs, api_key_file) if path is not None):
        raise click.UsageError('Output must be separate from the calibration inputs and API key.')
    if output.is_file():
        confirm_overwrite(f'Overwrite {output}?', yes)

    try:
        click.echo('Reading calibration documents.', err=True)
        documents = [document for path in inputs for document in read_documents(path)]
        segment = partial(segment_document, language=language, scoring='ordinary', use_pairs=False)
        with scoring_workers(n_jobs, len(documents)) as pool:
            groups = pool.imap(segment, documents) if pool is not None else map(segment, documents)
            sentences = [
                sentence
                for group, _ in tqdm(groups, total=len(documents), desc='Splitting sentences', unit='document')
                for sentence in group if sentence]
        if len(sentences) < 2:
            raise click.ClickException('At least two calibration sentences are required.')

        if len(sentences) > max_sentences:
            sentences = random.Random(42).sample(sentences, max_sentences)
        click.echo(f'Embedding {len(sentences)} calibration sentences.', err=True)

        with api_client(read_api_key(api_key_file), endpoint) as client:
            if isinstance(client, OpenAI):
                client._embedding_cache_enabled = True
            vectors = embed_vectors(client, sentences, embedding_model, dimensions,
                                    n_jobs=n_jobs, embedding_batch_size=embedding_batch_size)
        click.echo(f'Fitting {mode} transform.', err=True)
        transform = fit_transform(vectors, mode, embedding_model)

        if len(transform['mean']) != dimensions:
            raise ValueError(f'The provider did not return {dimensions}-dimensional embeddings.')
        click.echo('Saving transform.', err=True)
        atomic_text(output, json.dumps(transform, allow_nan=False) + '\n')

    except (OpenAIError, OSError, ValueError) as exc:
        raise click.ClickException(describe_api_error(exc)) from exc

    click.echo(f'Saved {mode} transform fitted on {transform["sentences"]} sentences to {os.path.relpath(output)}.')


def load_candidates(
        client, text, spans, sentences, *, paraphrase_model, embedding_model, candidates,
        max_candidate_sets, n_jobs, thinking_effort, dimensions, language, seed, batch,
        seeding, lsh_bits, lsh_margin, progress=True, many_mode=False, embedding_client=None, embedding_batch_size=8,
        embedding_transform=None,
):
    """Generate and embed candidates for each sentence."""

    paraphrases = generate_paraphrases(
        client, sentences, paraphrase_model, candidates,
        batch=batch, n_jobs=n_jobs, thinking_effort=thinking_effort, progress=progress,
        many_mode=many_mode,
    )
    texts = [
        text
        for sentence, rewrites in zip(sentences, paraphrases, strict=True)
        for text in (sentence, *rewrites)
    ]
    if embedding_client is None:
        embedding_client = client
    vectors = embed_vectors(embedding_client, texts, embedding_model, dimensions, batch=batch, progress=progress,
                            many_mode=many_mode, n_jobs=n_jobs, embedding_batch_size=embedding_batch_size)
    if embedding_transform is not None:
        vectors = embedding_transform.apply(vectors)
    rng = random.Random(seed)
    key_vectors = ((0.,) * dimensions if seeding != 'positional' else random_key_vector(rng, dimensions)
                   for _ in sentences)
    embedded = align_candidates(sentences, paraphrases, vectors, key_vectors)

    if max_candidate_sets > 1:
        replenish_candidates(
            client, text, spans, paraphrases, embedded,
            candidates=candidates, max_candidate_sets=max_candidate_sets,
            paraphrase_model=paraphrase_model, embedding_model=embedding_model,
            dimensions=dimensions, language=language, batch=batch, n_jobs=n_jobs,
            thinking_effort=thinking_effort,
            progress=progress,
            many_mode=many_mode,
            embedding_client=embedding_client, embedding_batch_size=embedding_batch_size,
            hasher=SemanticLSH(seed, dimensions, lsh_bits, lsh_margin) if seeding == 'lsh' else None,
            embedding_transform=embedding_transform,
        )
    return embedded, paraphrases


@main.command()
@text_options
@click.argument('output_file', type=click.Path(dir_okay=False, writable=True, path_type=Path))
@click.option('-p', '--paraphrase-model', default=DEFAULT_MODEL, show_default=True,
              help='Paraphrase model with Structured Outputs support.')
@click.option('-c', '--candidates', type=click.IntRange(min=1), default=10, show_default=True,
              help='Number of paraphrases per sentence.')
@click.option('--max-candidate-sets', type=click.IntRange(min=1), default=1, show_default=True,
              help='Maximum candidate sets per sentence.')
@click.option('--thinking-effort', type=click.Choice(['none', 'minimal', 'low', 'medium', 'high', 'xhigh']),
              default='low', show_default=True, help='Paraphrasing reasoning effort.')
@click.option('-b', '--beams', type=click.IntRange(min=1), default=16, show_default=True,
              help='Candidate sequences retained during contrastive or semantic-seeded embedding.')
@click.option('-j', '--n-jobs', type=click.IntRange(min=1), default=10, show_default=True,
              help='Maximum simultaneous immediate paraphrasing or embedding requests.')
@run_options
@partial(checkpointed, prepared=None, show_progress=True, many_mode=False)
def embed(
        input_file: Path,
        scoring: str,
        seeding: str,
        seed: int,
        pairing: str | None,
        alpha: float,
        one_sided: bool,
        api_key_file: Path | None,
        endpoint: str | None,
        endpoint_embed: str | None,
        api_key_embed_file: Path | None,
        no_cache: bool,
        embedding_model: str,
        embedding_batch_size: int,
        dimensions: int,
        lsh_bits: int,
        lsh_margin: float,
        fourier_bandwidth: float,
        semstamp_bits: int,
        semstamp_margin: float,
        language: str,
        output_file: Path,
        paraphrase_model: str,
        candidates: int,
        max_candidate_sets: int,
        thinking_effort: str,
        beams: int,
        n_jobs: int,
        batch: bool,
        cancel: bool,
        yes: bool,
        prepared: tuple[list[Sentence | None], list[list[str]]] | None,
        show_progress: bool,
        many_mode: bool,
        embedding_transform: EmbeddingTransform | None = None,
) -> dict | None:
    '''Watermark INPUT_FILE and report the change in scores.'''

    if cancel:
        cancel_current_batches(batch)
        return

    validate_pairing(scoring, seeding, pairing)
    if embedding_transform is not None:
        embedding_transform.validate(embedding_model, dimensions)
        if output_file.resolve() == embedding_transform.path:
            raise click.UsageError('Output must be distinct from the embedding transform file.')
    if scoring in ('ordinary', 'contrastive') and seeding == 'fourier' and dimensions < 2:
        raise click.BadParameter('Fourier seeding requires at least two dimensions.', param_hint='--dimensions')
    text, spans = read_sentences(input_file, language)
    if batch and max_candidate_sets > 1:
        raise click.UsageError('--batch cannot be combined with --max-candidate-sets greater than 1.')

    unpaired = seeding == 'positional' and pairing != 'overlapping' and scoring == 'contrastive' and len(spans) % 2 == 1
    scored_spans = spans[:-1] if unpaired else spans
    sentences = [span.sent.strip() for span in scored_spans]
    observations = observation_count(len(sentences), scoring, seeding, pairing)

    if output_file.exists() and any(
            output_file.samefile(path) for path in (input_file, api_key_file, api_key_embed_file) if path is not None
    ):
        raise click.BadParameter('Choose an output file distinct from the input and API key files.',
                                 param_hint='--output-file')

    if output_file.is_file():
        confirm_overwrite(f'Overwrite {output_file}?', yes)

    embedded, paraphrases = [], []
    semstamp_selection = None
    if scoring == 'semstamp' and len(sentences) < 2:
        raise click.ClickException('SemStamp requires at least two sentences.')
    if scoring == 'semstamp':
        partitions = semstamp.Partitions(dimensions, seed, semstamp_bits, semstamp_margin)

    if prepared is not None:
        embedded, paraphrases = prepared
    elif observations:
        try:
            with ExitStack() as stack:
                client = stack.enter_context(api_client(read_api_key(api_key_file), endpoint))
                embedding_client = client
                if endpoint_embed is not None or api_key_embed_file is not None:
                    embedding_client = stack.enter_context(
                        api_client(read_api_key(api_key_embed_file or api_key_file), endpoint_embed or endpoint))
                if isinstance(embedding_client, OpenAI):
                    embedding_client._embedding_cache_enabled = not no_cache
                embedded, paraphrases = load_candidates(
                    client, text, spans, sentences,
                    paraphrase_model=paraphrase_model,
                    embedding_model=embedding_model, embedding_batch_size=embedding_batch_size,
                    candidates=candidates,
                    max_candidate_sets=1 if scoring == 'semstamp' else max_candidate_sets,
                    n_jobs=n_jobs,
                    thinking_effort=thinking_effort,
                    dimensions=dimensions,
                    language=language,
                    seed=seed,
                    batch=batch,
                    seeding=seeding if scoring in ('ordinary', 'contrastive') else None,
                    lsh_bits=lsh_bits,
                    lsh_margin=lsh_margin,
                    progress=show_progress,
                    many_mode=many_mode,
                    embedding_client=embedding_client,
                    embedding_transform=embedding_transform,
                )
                if scoring == 'semstamp':
                    if max_candidate_sets > 1:
                        semstamp_selection = semstamp.replenish(
                            client, text, spans, embedded, paraphrases, partitions, language, beams,
                            candidates=candidates,
                            max_candidate_sets=max_candidate_sets, paraphrase_model=paraphrase_model,
                            embedding_model=embedding_model, dimensions=dimensions,
                            batch=batch, n_jobs=n_jobs, thinking_effort=thinking_effort,
                            progress=show_progress,
                            many_mode=many_mode,
                            embedding_client=embedding_client, embedding_batch_size=embedding_batch_size,
                            embedding_transform=embedding_transform,
                        )
        except (OpenAIError, OSError, ValueError) as exc:
            raise click.ClickException(describe_api_error(exc)) from exc

    if scoring == 'semstamp':
        rendered, statistics = semstamp.embed(text, spans, embedded, paraphrases, partitions,
                                              language, alpha, beams, selection=semstamp_selection)
    elif not observations:
        rendered, selection = text, Selection('Contrast pair / contrastive', [], [], [], 0., 0.)
    elif scoring == 'semfield':
        rendered, selection = choose_rewrites(
            text, spans, embedded, paraphrases, scoring, dimensions, language, one_sided=one_sided,
            beams=beams, semfield_key=semfield_key_vector(seed, dimensions),
        )
    elif seeding != 'positional':
        seeder = (SemanticLSH(seed, dimensions, lsh_bits, lsh_margin) if seeding == 'lsh' else
                  FourierSeeding(seed, dimensions, fourier_bandwidth))
        rendered, selection = choose_seeded_rewrites(
            text, spans, embedded, paraphrases, scoring, language, seeder, seeding,
            one_sided, beams=beams,
        )
    else:
        rendered, selection = choose_rewrites(
            text, spans, embedded, paraphrases, scoring, dimensions, language, one_sided=one_sided,
            beams=beams, pairing=pairing or 'non-overlapping',
        )
    try:
        with click.open_file(output_file.absolute(), 'w',
                             atomic=not output_file.exists() or output_file.is_file()) as destination:
            destination.write(rendered)
    except OSError as exc:
        raise click.ClickException(f'Could not write {output_file}: {exc}') from exc

    if scoring == 'semstamp':
        if embedding_transform is not None:
            statistics['blind_detection'].update(embedding_transform.metadata())
        return statistics

    result = report_embedding(selection, unpaired, scoring, seed, alpha, one_sided=one_sided,
                              skipped=observations - len(selection.original_scores),
                              seeding=seeding, lsh_bits=lsh_bits, lsh_margin=lsh_margin,
                              fourier_bandwidth=fourier_bandwidth,
                              overlapping=(seeding == 'positional' and pairing == 'overlapping'
                                           and scoring == 'contrastive'))
    result['boundary_skipped'] = selection.boundary_skipped
    if embedding_transform is not None:
        result['blind_detection'].update(embedding_transform.metadata())
    if scoring != 'semfield':
        result['blind_detection'].update(seeding_metadata(
            seeding, lsh_bits=lsh_bits, lsh_margin=lsh_margin, fourier_bandwidth=fourier_bandwidth,
        ))
    if scoring != 'semfield' and seeding == 'lsh':
        result['lsh_margin_fallbacks'] = selection.lsh_margin_fallbacks
    context = click.get_current_context(silent=True)
    if context is not None and context.command.name == 'embed':
        click.echo(f'Candidates skipped to preserve sentence boundaries = {selection.boundary_skipped}', err=True)
        if scoring != 'semfield' and seeding == 'lsh':
            click.echo(f'Original sentences retained because of the LSH margin = {selection.lsh_margin_fallbacks}',
                       err=True)
    return result


@main.command()
@text_options
@click.argument('output_file', required=False, type=click.Path(dir_okay=False, writable=True, path_type=Path))
@click.option('--align', is_flag=True, help='Combine fixed and edit-search alignment with random-key calibration.')
@click.option('--alignment-edits', type=click.IntRange(min=1), default=DEFAULT_ALIGNMENT_EDITS, show_default=True,
              help='Maximum total insertions and deletions with --align.')
@click.option('--alignment-drift', type=click.IntRange(min=1), default=DEFAULT_ALIGNMENT_DRIFT, show_default=True,
              help='Maximum offset in either direction between sentence and key positions with --align.')
@click.option('--alignment-resamples', type=click.IntRange(min=1), default=999, show_default=True,
              help='Number of comparison keys with --align.')
@click.option('--fourier-resamples', type=click.IntRange(min=1), default=1, show_default=True,
              help='Fourier Monte Carlo draws. Set to 1 for the normal approximation.')
@click.option('--fourier-mc-method', type=click.Choice(['key', 'sign']), default='key',
              show_default=True, help='How to draw Fourier Monte Carlo comparison scores.')
@click.option('-j', '--n-jobs', type=click.IntRange(min=1), show_default=True,
              default=len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1),
              help='Worker processes for detection and maximum simultaneous embedding requests.')
@run_options
@partial(checkpointed, prepared=None, render=True, defer_scoring=False, show_progress=None, many_mode=False)
def detect(
        input_file: Path,
        scoring: str,
        seeding: str,
        seed: int,
        pairing: str | None,
        alpha: float,
        one_sided: bool,
        api_key_file: Path | None,
        endpoint: str | None,
        endpoint_embed: str | None,
        api_key_embed_file: Path | None,
        no_cache: bool,
        embedding_model: str,
        embedding_batch_size: int,
        dimensions: int,
        lsh_bits: int,
        lsh_margin: float,
        fourier_bandwidth: float,
        semstamp_bits: int,
        semstamp_margin: float,
        language: str,
        output_file: Path | None,
        align: bool,
        alignment_edits: int,
        alignment_drift: int,
        alignment_resamples: int,
        fourier_resamples: int,
        fourier_mc_method: str,
        n_jobs: int,
        batch: bool,
        cancel: bool,
        yes: bool,
        prepared: PreparedDetection | list[Vector | None] | None,
        render: bool,
        defer_scoring: bool,
        show_progress: bool | None,
        many_mode: bool,
        embedding_transform: EmbeddingTransform | None = None,
) -> dict | partial[dict] | None:
    '''Measure watermark alignment in INPUT_FILE.'''

    if batch and output_file is None and prepared is None:
        raise click.UsageError('--batch requires an output file.')
    if cancel:
        cancel_current_batches(batch)
        return

    validate_pairing(scoring, seeding, pairing)
    if embedding_transform is not None:
        embedding_transform.validate(embedding_model, dimensions)
        if output_file is not None and output_file.resolve() == embedding_transform.path:
            raise click.UsageError('Output must be distinct from the embedding transform file.')
    validate_alignment(align, scoring, seeding)
    validate_fourier_mc(scoring, seeding, fourier_resamples, fourier_mc_method)
    if scoring in ('ordinary', 'contrastive') and seeding == 'fourier' and dimensions < 2:
        raise click.BadParameter('Fourier seeding requires at least two dimensions.', param_hint='--dimensions')
    if not isinstance(prepared, PreparedDetection):
        _, spans = read_sentences(input_file, language)
    if output_file is not None:
        if any(output_file.resolve() == path.resolve()
               for path in (input_file, api_key_file, api_key_embed_file) if path is not None):
            raise click.BadParameter('Choose an output file distinct from the input and API key files.',
                                     param_hint='output_file')
        if output_file.is_file():
            confirm_overwrite(f'Overwrite {output_file}?', yes)

    def output_report(report):
        """Write or display a detection report."""

        if output_file is not None:
            with click.open_file(output_file.absolute(), 'w',
                                 atomic=not output_file.exists() or output_file.is_file()) as stream:
                stream.write(report)
        if render:
            click.echo(report, nl=False)

    if isinstance(prepared, PreparedDetection):
        vectors, sentence_count, unpaired = prepared
    else:
        unpaired = (not align and seeding == 'positional' and pairing != 'overlapping' and scoring == 'contrastive'
                    and len(spans) % 2 == 1)
        if unpaired:
            spans.pop()
        sentence_count = len(spans)
        vectors = prepared

    if not sentence_count or (scoring == 'contrastive' and sentence_count < 2):
        statistics = detection_statistics([], 0., scoring, seed, alpha, unpaired, one_sided=one_sided)
        if scoring == 'contrastive' and (seeding != 'positional' or pairing == 'overlapping'):
            statistics['score_unit'] = 'adjacent pair'
        statistics.update(embedding_model=embedding_model, dimensions=dimensions, language=language)
        if embedding_transform is not None:
            statistics.update(embedding_transform.metadata())
        statistics.update(seeding_metadata(
            seeding, lsh_bits=lsh_bits, lsh_margin=lsh_margin, fourier_bandwidth=fourier_bandwidth,
        ))
        if fourier_resamples > 1 and seeding == 'fourier' and scoring in ('ordinary', 'contrastive'):
            statistics.update(fourier_resamples=fourier_resamples, fourier_mc_method=fourier_mc_method)
        output_report(render_detection(statistics))
        return statistics

    if scoring == 'semstamp' and sentence_count < 2:
        raise click.ClickException('SemStamp requires at least two sentences.')

    if vectors is None:
        sentences = [span.sent.strip() for span in spans]
        api_key = read_api_key(api_key_embed_file or api_key_file)
        try:
            with api_client(api_key, endpoint_embed or endpoint) as client:
                if isinstance(client, OpenAI):
                    client._embedding_cache_enabled = not no_cache
                vectors = embed_vectors(client, sentences, embedding_model, dimensions, batch=batch,
                                        progress=render if show_progress is None else show_progress,
                                        many_mode=many_mode, n_jobs=n_jobs, embedding_batch_size=embedding_batch_size)
        except (OpenAIError, OSError, ValueError) as exc:
            raise click.ClickException(describe_api_error(exc)) from exc

    settings = dict(scoring=scoring,
                    pairing=pairing,
                    dimensions=dimensions,
                    language=language,
                    embedding_model=embedding_model,
                    seed=seed,
                    alpha=alpha,
                    one_sided=one_sided,
                    unpaired=unpaired,
                    align=align,
                    alignment_edits=alignment_edits,
                    alignment_drift=alignment_drift,
                    alignment_resamples=alignment_resamples,
                    seeding=seeding,
                    lsh_bits=lsh_bits,
                    lsh_margin=lsh_margin,
                    fourier_bandwidth=fourier_bandwidth,
                    fourier_resamples=fourier_resamples,
                    fourier_mc_method=fourier_mc_method,
                    semstamp_bits=semstamp_bits,
                    semstamp_margin=semstamp_margin,
                    sentence_count=sentence_count)
    if embedding_transform is not None:
        vectors = embedding_transform.apply(vectors)
        settings['transform_metadata'] = embedding_transform.metadata()
    if defer_scoring:
        return partial(score_detection, vectors, **settings)

    statistics = score_detection(vectors, **settings, n_jobs=n_jobs)
    if render or output_file is not None:
        output_report(semstamp.render(statistics) if scoring == 'semstamp' else render_detection(statistics))
    return statistics


def score_detection(vectors, *, scoring, pairing, dimensions, language, embedding_model, seed, alpha, one_sided,
                    unpaired, align, alignment_edits, alignment_drift, alignment_resamples, seeding,
                    lsh_bits, lsh_margin, fourier_bandwidth, semstamp_bits, semstamp_margin, sentence_count,
                    n_jobs=1, fourier_resamples=1, fourier_mc_method='key', transform_metadata=None):
    """Score prepared detection embeddings without API calls or report writes."""

    if align:
        statistics = detect_aligned(vectors, scoring, pairing, dimensions, seed, alpha, one_sided,
                                    alignment_edits, alignment_resamples, drift=alignment_drift, n_jobs=n_jobs)
        statistics.update(embedding_model=embedding_model, dimensions=dimensions, language=language)
        statistics.update(transform_metadata or {})
        if pairing == 'overlapping':
            statistics.update(score_unit='adjacent pair')
        return statistics

    if scoring == 'semstamp':
        partitions = semstamp.Partitions(dimensions, seed, semstamp_bits, semstamp_margin)
        statistics = partitions.statistics(vectors, alpha)
        statistics.update(embedding_model=embedding_model, dimensions=dimensions, language=language,
                          semstamp_bits=semstamp_bits, semstamp_margin=semstamp_margin)
        statistics.update(transform_metadata or {})
        return statistics

    coordinate_contributions = None
    if scoring == 'semfield':
        scores, null_sd = semfield_scores(vectors, semfield_key_vector(seed, dimensions))
    elif seeding == 'lsh':
        seeder = SemanticLSH(seed, dimensions, lsh_bits, lsh_margin)
        scores, null_sd = seeder.score(vectors, scoring)
    elif seeding == 'fourier':
        seeder = FourierSeeding(seed, dimensions, fourier_bandwidth)
        if fourier_mc_method == 'sign' and fourier_resamples > 1:
            coordinate_contributions = [[0.] * dimensions, [0.] * dimensions]
            scores, null_sd = seeder.score(vectors, scoring, coordinate_contributions)
        else:
            scores, null_sd = seeder.score(vectors, scoring)
    else:
        rng = random.Random(seed)
        key_vectors = (random_key_vector(rng, dimensions) for _ in range(sentence_count))
        if pairing == 'overlapping' and scoring == 'contrastive':
            key_vectors = list(key_vectors)
            scores, null_sd = grouped_scores(vectors, key_vectors, list(range(len(vectors))), scoring, dimensions)
        else:
            scores, null_sd = score_vectors(vectors, key_vectors, scoring, dimensions)

    statistics = detection_statistics(scores, null_sd, scoring, seed, alpha, unpaired, one_sided=one_sided)
    if seeding == 'fourier' and scoring in ('ordinary', 'contrastive') and fourier_resamples > 1:
        statistics['fourier_resamples'] = fourier_resamples
        statistics['fourier_mc_method'] = fourier_mc_method
        if scores:
            if coordinate_contributions is not None:
                hits = fourier_sign_flip_hits(coordinate_contributions, fourier_resamples, one_sided)
            else:
                hits = seeder.comparison_hits(vectors, scoring, math.fsum(scores), fourier_resamples, one_sided)
            statistics['p_value'] = random_key_p_value(hits, fourier_resamples)
            statistics['rejected'] = statistics['p_value'] <= alpha
    statistics.update(embedding_model=embedding_model, dimensions=dimensions, language=language)
    statistics.update(transform_metadata or {})
    if scoring != 'semfield':
        statistics.update(seeding_metadata(
            seeding, lsh_bits=lsh_bits, lsh_margin=lsh_margin, fourier_bandwidth=fourier_bandwidth,
        ))
    if scoring == 'contrastive' and (seeding != 'positional' or pairing == 'overlapping'):
        statistics.update(score_unit='adjacent pair')

    observations = observation_count(sentence_count, scoring, seeding, pairing)
    if len(scores) != observations:
        statistics['unavailable_score_count'] = observations - len(scores)
    return statistics


@main.command()
@click.argument('input_file', type=click.Path(exists=True, dir_okay=False, readable=True, path_type=Path))
def summary(input_file: Path) -> None:
    """Print a detection summary from a CSV file."""

    required = {'scoring', 'alpha', 'two_sided', 'count', 'mean_score', 'z_score', 'p_value', 'rejected'}
    rows = []
    settings = None
    try:
        with input_file.open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames is None or not required.issubset(reader.fieldnames):
                raise click.ClickException('Input is not a supported CSV: required columns are missing.')

            for line, row in enumerate(reader, start=2):
                try:
                    count = int(row['count'])
                    alpha = float(row['alpha'])

                    def boolean(value):
                        if value.lower() not in ('true', 'false'):
                            raise ValueError('expected True or False')
                        return value.lower() == 'true'

                    current = (row['scoring'], alpha, boolean(row['two_sided']), row.get('score_unit') or '')
                    if settings is not None and current != settings:
                        raise ValueError('mixed scoring, alpha, test direction or score units')

                    settings = current
                    item = {'count': count,
                            'score_unit': current[3] or (
                                'sentence' if current[0] in ('ordinary', 'semfield') else 'pair')}

                    for field in ('mean_score', 'z_score', 'p_value'):
                        value = row[field]
                        item[field] = float(value) if value else None
                    item['rejected'] = boolean(row['rejected']) if item['p_value'] is not None else None
                    rows.append(item)

                except (TypeError, ValueError, KeyError) as exc:
                    raise click.ClickException(f'Invalid CSV row {line}: {exc}') from exc

    except (OSError, UnicodeError, csv.Error) as exc:
        raise click.ClickException(str(exc)) from exc
    if settings is None:
        raise click.ClickException('Input CSV contains no detection results.')

    scoring, alpha, two_sided, _ = settings
    report_detection_summary(rows, scoring, alpha, one_sided=not two_sided)


register_many_commands(main, embed, detect)

main.add_command(bertscore)
main.add_command(bertscore_many)
