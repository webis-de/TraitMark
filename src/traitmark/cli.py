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

"""Command-line entry point: ``traitmark <command>``.

This module only declares commands, parses and validates their options, and hands
over to the library. To keep ``--help`` and argument errors fast, it must not
import anything heavy at module level: every command imports its implementation
(numpy, numba, openai, torch, ...) inside its callback.
"""

import math
import os
from pathlib import Path

import click

from .concurrency import AUTO, DEFAULT_CONCURRENCY, JobsType
from .defaults import DEFAULT_ALIGNMENT_DRIFT, DEFAULT_ALIGNMENT_EDITS, DEFAULT_EMBEDDING_MODEL, DEFAULT_MODEL

CONTEXT_SETTINGS = {'help_option_names': ['-h', '--help']}

ExistingFile = click.Path(exists=True, dir_okay=False, readable=True, path_type=Path)
OutputFile = click.Path(dir_okay=False, writable=True, path_type=Path)
CPU_COUNT = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1)


def apply_options(*decorators):
    """Combine several click decorators into one, applied in the listed order."""

    def decorate(command):
        for decorator in reversed(decorators):
            command = decorator(command)
        return command

    return decorate


# --------------------------------------------------------------------------------------------------
# Option callbacks and validation
# --------------------------------------------------------------------------------------------------

def finite(_ctx: click.Context, _param: click.Parameter, value: float) -> float:
    """Reject NaN and infinity, which FloatRange's comparisons let through."""

    if not math.isfinite(value):
        raise click.BadParameter('Must be finite.')
    return value


def load_transform(ctx: click.Context, param: click.Parameter, path: Path | None):
    """Load an embedding transform file, importing numpy only if one is given."""

    if path is None:
        return None
    from .embedding_transform import load_embedding_transform
    return load_embedding_transform(ctx, param, path)


def validate_pairing(scoring: str, seeding: str, pairing: str | None) -> None:
    """Check that contrastive pairing options fit the scoring and seeding."""

    if pairing is not None and scoring != 'contrastive':
        raise click.UsageError('--pairing requires --scoring contrastive.')
    if seeding != 'positional' and scoring == 'contrastive' and pairing == 'non-overlapping':
        raise click.UsageError('--seeding lsh/fourier requires overlapping contrastive pairs.')


def validate_alignment(align: bool, scoring: str, seeding: str) -> None:
    """Alignment searches over key positions, so it needs positional keys."""

    if align and (seeding != 'positional' or scoring not in ('ordinary', 'contrastive')):
        raise click.UsageError(
            '--align requires positional key vectors (ordinary or contrastive with --seeding positional).')


def validate_fourier_mc(scoring: str, seeding: str, resamples: int, method: str) -> None:
    """Check that sign-flip calibration is requested for a supported score."""

    if method == 'sign':
        if seeding != 'fourier' or scoring not in ('ordinary', 'contrastive'):
            raise click.UsageError(
                '--fourier-mc-method sign requires Fourier seeding with ordinary or contrastive scoring.')
        if resamples <= 1:
            raise click.UsageError('--fourier-mc-method sign requires --fourier-resamples greater than 1.')


def validate_fourier_dimensions(scoring: str, seeding: str, dimensions: int) -> None:
    """Random Fourier features need at least two embedding dimensions."""

    if scoring in ('ordinary', 'contrastive') and seeding == 'fourier' and dimensions < 2:
        raise click.BadParameter('Fourier seeding requires at least two dimensions.', param_hint='--dimensions')


def validate_transform(transform, embedding_model: str, dimensions: int, output: Path | None = None) -> None:
    """Check that a transform matches the embedding settings and is not overwritten."""

    if transform is None:
        return
    transform.validate(embedding_model, dimensions)
    if output is not None and output.resolve() == transform.path:
        raise click.UsageError('Output must be distinct from the embedding transform file.')


def validate_single_output(output: Path | None, protected: tuple[Path | None, ...], param_hint: str) -> None:
    """Refuse to write a result over the input text or an API key."""

    if output is None or not output.exists():
        return
    # Keys given directly through the Python API are not files.
    if any(output.samefile(path) for path in protected if isinstance(path, Path)):
        raise click.BadParameter('Choose an output file distinct from the input and API key files.',
                                 param_hint=param_hint)


def cancel_batches(batch: bool) -> None:
    """Cancel the API batches submitted by an earlier run of the same command."""

    from .batch_tracking import cancel_current_batches
    cancel_current_batches(batch)


# --------------------------------------------------------------------------------------------------
# Shared options
# --------------------------------------------------------------------------------------------------

watermark_options = apply_options(
    click.option('-m', '--scoring', type=click.Choice(['ordinary', 'contrastive', 'semstamp', 'semfield']),
                 default='contrastive', show_default=True, help='Watermark scoring mode.'),
    click.option('--seeding', type=click.Choice(['positional', 'lsh', 'fourier']), default='fourier',
                 show_default=True, help='Key seeding for ordinary and contrastive scoring.'),
    click.option('-s', '--seed', type=int, default=42, show_default=True,
                 help='Seed for deterministic key-vector generation.'),
    click.option('--pairing', type=click.Choice(['non-overlapping', 'overlapping']), default=None,
                 help='Contrastive sentence pairing (default: overlapping with semantic seeding, '
                      'otherwise non-overlapping).'),
    click.option('-a', '--alpha', type=click.FloatRange(0., 1., min_open=True, max_open=True),
                 default=0.01, show_default=True, callback=finite,
                 help='Significance level for power analysis or detection.'),
    click.option('--one-sided', is_flag=True,
                 help='Embed in the positive direction and use one-sided blind detection.'),
    click.option('-k', '--api-key', 'api_key_file', type=ExistingFile, metavar='FILE',
                 help='Read the OpenAI API key from FILE. Defaults to OPENAI_API_KEY.'),
    click.option('--endpoint', help='API base URL. Defaults to OPENAI_BASE_URL or the OpenAI endpoint.'),
    click.option('--endpoint-embed', help='API base URL for embeddings. Defaults to --endpoint.'),
    click.option('--api-key-embed', 'api_key_embed_file', type=ExistingFile, metavar='FILE',
                 help='Read the embedding API key from FILE. Defaults to --api-key.'),
    click.option('--no-cache', is_flag=True, help='Disable the shared embedding cache.'),
    click.option('-e', '--embedding-model', default=DEFAULT_EMBEDDING_MODEL, show_default=True,
                 help='Embedding model that supports the dimensions parameter.'),
    click.option('--embedding-batch-size', type=click.IntRange(min=1), default=8, show_default=True,
                 help='Maximum texts per immediate embedding request.'),
    click.option('-d', '--dimensions', type=click.IntRange(min=1), default=128, show_default=True,
                 help='Dimension of the embeddings and random key vectors.'),
    click.option('--embedding-transform', type=ExistingFile, callback=load_transform, metavar='FILE',
                 help='Apply centering or whitening fitted by fit-embedding-transform.'),
    click.option('--lsh-bits', type=click.IntRange(1, 64), default=2, show_default=True,
                 help='Number of semantic hash hyperplanes with --seeding lsh.'),
    click.option('--lsh-margin', type=click.FloatRange(0., 1.), default=.01, show_default=True, callback=finite,
                 help='Minimum absolute cosine to hash hyperplanes for rewrite candidates with --seeding lsh.'),
    click.option('--fourier-bandwidth', type=click.FloatRange(min=0., min_open=True), default=.5,
                 show_default=True, callback=finite, help='Embedding-space RBF bandwidth for --seeding fourier.'),
    click.option('--semstamp-bits', type=click.IntRange(2, 16), default=3, show_default=True,
                 help='Number of semantic partition bits for SemStamp.'),
    click.option('--semstamp-margin', type=click.FloatRange(0., 1.), default=.002, show_default=True,
                 callback=finite, help='Minimum cosine distance to partition boundaries for SemStamp candidates.'),
    click.option('-l', '--language', default='en', show_default=True,
                 help='PySBD sentence segmentation language code.'),
    click.option('--segmenter', type=click.Choice(['pysbd', 'yasbd']), default='pysbd', show_default=True,
                 help='Sentence segmenter. yasbd needs the yasbd extra. Detection must use the same.'),
    click.option('--resplit-long-sentences', is_flag=True,
                 help='Split sentences over 500 characters again while ignoring quotation marks, brackets and '
                      'double hyphens, which can merge many sentences into one. Detection must use it as well.'),
)

embed_options = apply_options(
    click.option('-p', '--paraphrase-model', default=DEFAULT_MODEL, show_default=True,
                 help='Paraphrase model with Structured Outputs support.'),
    click.option('-c', '--candidates', type=click.IntRange(min=1), default=10, show_default=True,
                 help='Number of paraphrases per sentence.'),
    click.option('--max-candidate-sets', type=click.IntRange(min=1), default=1, show_default=True,
                 help='Maximum candidate sets per sentence.'),
    click.option('--thinking-effort', type=click.Choice(['none', 'minimal', 'low', 'medium', 'high', 'xhigh']),
                 default='low', show_default=True, help='Paraphrasing reasoning effort.'),
    click.option('-b', '--beams', type=click.IntRange(min=1), default=16, show_default=True,
                 help='Candidate sequences retained during contrastive or semantic-seeded embedding.'),
    click.option('-j', '--n-jobs', type=JobsType(), default=AUTO, show_default=True,
                 help='Maximum simultaneous immediate paraphrasing or embedding requests. With auto, embed-many '
                      f'tunes its paraphrase requests to the KV cache of a vLLM endpoint and otherwise uses '
                      f'{DEFAULT_CONCURRENCY}.'),
)

detect_options = apply_options(
    click.option('--align', is_flag=True, help='Combine fixed and edit-search alignment with random-key calibration.'),
    click.option('--alignment-edits', type=click.IntRange(min=1), default=DEFAULT_ALIGNMENT_EDITS, show_default=True,
                 help='Maximum total insertions and deletions with --align.'),
    click.option('--alignment-drift', type=click.IntRange(min=1), default=DEFAULT_ALIGNMENT_DRIFT, show_default=True,
                 help='Maximum offset in either direction between sentence and key positions with --align.'),
    click.option('--alignment-resamples', type=click.IntRange(min=1), default=999, show_default=True,
                 help='Number of comparison keys with --align.'),
    click.option('--fourier-resamples', type=click.IntRange(min=1), default=1, show_default=True,
                 help='Fourier Monte Carlo draws. Set to 1 for the normal approximation.'),
    click.option('--fourier-mc-method', type=click.Choice(['key', 'sign']), default='key', show_default=True,
                 help='How to draw Fourier Monte Carlo comparison scores.'),
    click.option('-j', '--n-jobs', type=click.IntRange(min=1), default=CPU_COUNT, show_default=True,
                 help='Worker processes for detection and maximum simultaneous embedding requests.'),
)

run_options = apply_options(
    click.option('--batch', is_flag=True, help='Use the OpenAI Batch API instead of immediate requests.'),
    click.option('--cancel', is_flag=True, help='Cancel API batches for this exact command.'),
    click.option('-y', '--yes', is_flag=True, help='Overwrite existing output files without asking.'),
)


def apply_segmentation(options: dict) -> None:
    """Fold --segmenter and --resplit-long-sentences into the segmentation language, which records them wherever the
    language is recorded (checkpoints, reports, detection statistics)."""

    from .rewrites import segmentation_language
    options['language'] = segmentation_language(options['language'], options.pop('resplit_long_sentences', False),
                                                options.pop('segmenter', 'pysbd'))


def validate_watermark_options(options: dict, output: Path | None = None) -> None:
    """Checks shared by all embed and detect commands."""

    validate_pairing(options['scoring'], options['seeding'], options['pairing'])
    validate_transform(options['embedding_transform'], options['embedding_model'], options['dimensions'], output)


# --------------------------------------------------------------------------------------------------
# Root command
# --------------------------------------------------------------------------------------------------

@click.group(context_settings=CONTEXT_SETTINGS)
def main() -> None:
    """Embed, detect, attack, and evaluate post-hoc text watermarks."""


# --------------------------------------------------------------------------------------------------
# Watermarking
# --------------------------------------------------------------------------------------------------

@main.command()
@click.argument('input_file', type=click.Path(exists=True, dir_okay=False, path_type=Path))
@watermark_options
@click.argument('output_file', type=OutputFile)
@embed_options
@run_options
def embed(cancel: bool, yes: bool, **options) -> dict | None:
    """Watermark INPUT_FILE and report the change in scores."""

    apply_segmentation(options)
    if cancel:
        return cancel_batches(options['batch'])
    validate_watermark_options(options, options['output_file'])
    validate_fourier_dimensions(options['scoring'], options['seeding'], options['dimensions'])
    if options['batch'] and options['max_candidate_sets'] > 1:
        raise click.UsageError('--batch cannot be combined with --max-candidate-sets greater than 1.')
    output = options['output_file']
    validate_single_output(output, (options['input_file'], options['api_key_file'], options['api_key_embed_file']),
                           '--output-file')

    from functools import partial
    from .watermarking import embed_text

    embed_counted = partial(embed_text, report_counts=True)
    if options['batch']:
        from .checkpoints import run_with_batch_checkpoint
        return run_with_batch_checkpoint('embed', embed_counted, options | {'yes': yes})
    if output.is_file():
        from .documents import confirm_overwrite
        confirm_overwrite(f'Overwrite {output}?', yes)
    return embed_counted(**options)


@main.command()
@click.argument('input_file', type=click.Path(exists=True, dir_okay=False, path_type=Path))
@watermark_options
@click.argument('output_file', required=False, type=OutputFile)
@detect_options
@run_options
def detect(cancel: bool, yes: bool, **options) -> dict | None:
    """Measure watermark alignment in INPUT_FILE."""

    apply_segmentation(options)
    output = options['output_file']
    if options['batch'] and output is None:
        raise click.UsageError('--batch requires an output file.')
    if cancel:
        return cancel_batches(options['batch'])
    validate_watermark_options(options, output)
    validate_alignment(options['align'], options['scoring'], options['seeding'])
    validate_fourier_mc(options['scoring'], options['seeding'], options['fourier_resamples'],
                        options['fourier_mc_method'])
    validate_fourier_dimensions(options['scoring'], options['seeding'], options['dimensions'])
    if output is not None and any(output.resolve() == path.resolve() for path in (
            options['input_file'], options['api_key_file'], options['api_key_embed_file']) if isinstance(path, Path)):
        raise click.BadParameter('Choose an output file distinct from the input and API key files.',
                                 param_hint='output_file')

    from .watermarking import detect_text

    if options['batch']:
        from .checkpoints import run_with_batch_checkpoint
        return run_with_batch_checkpoint('detect', detect_text, options | {'yes': yes})
    if output is not None and output.is_file():
        from .documents import confirm_overwrite
        confirm_overwrite(f'Overwrite {output}?', yes)
    return detect_text(**options)


def run_many(operation: str, input_path: Path, output: Path | None, options: dict, *, cancel: bool, yes: bool,
             no_report: bool = False) -> dict | None:
    """Validate and run ``embed-many`` or ``detect-many``."""

    apply_segmentation(options)
    import sqlite3

    batch = options['batch']
    validate_pairing(options['scoring'], options['seeding'], options['pairing'])
    validate_alignment(options.get('align', False), options['scoring'], options['seeding'])
    if batch and (output is None or output.is_dir()):
        raise click.UsageError('--batch requires an output file.')
    if cancel:
        return cancel_batches(batch)
    validate_transform(options['embedding_transform'], options['embedding_model'], options['dimensions'])
    validate_fourier_mc(options['scoring'], options['seeding'], options.get('fourier_resamples', 1),
                        options.get('fourier_mc_method', 'key'))
    validate_fourier_dimensions(options['scoring'], options['seeding'], options['dimensions'])
    if operation == 'embed' and batch and options['max_candidate_sets'] > 1:
        raise click.UsageError('--batch cannot be combined with --max-candidate-sets greater than 1.')

    from .collection import run_collection

    try:
        return run_collection(operation, input_path, output, options, yes=yes, no_report=no_report)
    except (OSError, UnicodeError, sqlite3.Error) as exc:
        raise click.ClickException(str(exc)) from exc


@main.command('embed-many')
@click.argument('input_path', type=click.Path(exists=True, path_type=Path))
@click.argument('output', type=click.Path(path_type=Path))
@click.option('--no-report', is_flag=True, help='Do not write a detection CSV report.')
@watermark_options
@embed_options
@run_options
def embed_many(input_path: Path, output: Path, no_report: bool, cancel: bool, yes: bool, **options) -> dict | None:
    """Embed a directory of .txt files or JSONL file."""

    return run_many('embed', input_path, output, options, cancel=cancel, yes=yes, no_report=no_report)


@main.command('detect-many')
@click.argument('input_path', type=click.Path(exists=True, path_type=Path))
@click.argument('output', required=False, type=click.Path(path_type=Path))
@watermark_options
@detect_options
@run_options
def detect_many(input_path: Path, output: Path | None, cancel: bool, yes: bool, **options) -> dict | None:
    """Detect a directory of .txt files or JSONL file. Print results when OUTPUT is omitted."""

    return run_many('detect', input_path, output, options, cancel=cancel, yes=yes)


@main.command()
@click.argument('input_file', type=ExistingFile)
def summary(input_file: Path) -> None:
    """Print a detection summary from a CSV file."""

    from .summaries import summarize_detection_csv
    summarize_detection_csv(input_file)


@main.command('fit-embedding-transform')
@click.argument('inputs', nargs=-1, required=True, type=click.Path(exists=True, path_type=Path))
@click.option('-o', '--output', required=True, type=click.Path(dir_okay=False, path_type=Path))
@click.option('--mode', type=click.Choice(['center', 'whiten']), default='whiten', show_default=True)
@click.option('-k', '--api-key', 'api_key_file', type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option('--endpoint', help='API base URL. Defaults to OPENAI_BASE_URL or the OpenAI endpoint.')
@click.option('-e', '--embedding-model', default=DEFAULT_EMBEDDING_MODEL, show_default=True)
@click.option('-d', '--dimensions', type=click.IntRange(min=1), default=128, show_default=True)
@click.option('-l', '--language', default='en', show_default=True)
@click.option('--segmenter', type=click.Choice(['pysbd', 'yasbd']), default='pysbd', show_default=True,
              help='Sentence segmenter. Use the one of the watermark settings.')
@click.option('--resplit-long-sentences', is_flag=True,
              help='Split sentences over 500 characters again while ignoring quotation marks, brackets and double '
                   'hyphens. Use it if the watermark settings use it.')
@click.option('-j', '--n-jobs', type=click.IntRange(min=1), default=10, show_default=True,
              help='Maximum parallel sentence splitting workers and embedding requests.')
@click.option('--embedding-batch-size', type=click.IntRange(min=1), default=8, show_default=True,
              help='Maximum texts per embedding request.')
@click.option('--max-sentences', type=click.IntRange(min=2), default=10_000, show_default=True,
              help='Maximum calibration sentences to sample.')
@click.option('-y', '--yes', is_flag=True, help='Overwrite the output without asking.')
def fit_embedding_transform(inputs: tuple[Path, ...], output: Path, yes: bool, **options) -> dict:
    """Fit a reusable transform from independent calibration JSONL files or text directories."""

    apply_segmentation(options)
    output = output.resolve()
    # The output must not replace an input, the key file, or add a .txt file to an input directory.
    if any(output == path.resolve() or
           (path.is_dir() and output.suffix.lower() == '.txt' and output.is_relative_to(path.resolve()))
           for path in (*inputs, options['api_key_file']) if isinstance(path, Path)):
        raise click.UsageError('Output must be separate from the calibration inputs and API key.')

    from .documents import confirm_overwrite
    from .watermarking import fit_embedding_transform as fit

    if output.is_file():
        confirm_overwrite(f'Overwrite {output}?', yes)
    transform = fit(inputs, output, **options)
    click.echo(f'Saved {options["mode"]} transform fitted on {transform["sentences"]} sentences '
               f'to {os.path.relpath(output)}.')
    return transform


# --------------------------------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------------------------------

bertscore_options = apply_options(
    click.option('--batch-size', type=click.IntRange(min=1), default=8, show_default=True,
                 help='Number of sentence pairs scored at once.'),
    click.option('--model', default='roberta-large', show_default=True, help='Hugging Face model used for BERTScore.'),
    click.option('--device', default=None, help='PyTorch device, such as cpu, cuda, or mps.'),
    click.option('--whole-text', is_flag=True,
                 help='Score each full text pair instead of aligning sentences; model length limits apply.'),
)


@main.command()
@click.argument('reference', type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.argument('candidate', type=click.Path(exists=True, dir_okay=False, path_type=Path))
@bertscore_options
def bertscore(reference: Path, candidate: Path, **options) -> None:
    """Score CANDIDATE against REFERENCE, both text files."""

    from .bertscore import score_texts
    score_texts(reference, candidate, **options)


@main.command('bertscore-many')
@click.argument('reference', type=click.Path(exists=True, path_type=Path))
@click.argument('candidate', nargs=-1, required=True, type=click.Path(exists=True, path_type=Path))
@click.option('-o', '--output', type=click.Path(dir_okay=False, path_type=Path))
@click.option('-y', '--yes', is_flag=True, help='Overwrite the output without asking.')
@bertscore_options
def bertscore_many(reference: Path, candidate: tuple[Path, ...], output: Path | None, **options) -> None:
    """Score reference IDs present in at least one CANDIDATE collection.

    Multiple candidates produce mean and sample standard deviation per metric.
    """

    inputs = [reference.resolve(), *(path.resolve() for path in candidate)]
    output = output.resolve() if output is not None else None
    if output is not None and (output in inputs or any(path.is_dir() and output.is_relative_to(path)
                                                       for path in inputs)):
        raise click.ClickException('Output must be separate from the input collections.')

    from .bertscore import score_collections
    score_collections(inputs[0], inputs[1:], output, **options)


# --------------------------------------------------------------------------------------------------
# Attacks
# --------------------------------------------------------------------------------------------------

@main.group()
def attack() -> None:
    """Attack one text file."""


@main.group('attack-many')
def attack_many() -> None:
    """Attack a directory of text files or an id/text JSONL collection."""


paraphrase_api_options = apply_options(
    click.option('-p', '--paraphrase-model', default=None,
                 help='Model name. Local backend requires a model; API backend defaults to gpt-6-luna.'),
    click.option('--max-output-tokens', type=click.IntRange(min=1), default=None, help='Maximum generated tokens.'),
    click.option('-k', '--api-key', 'api_key_file', type=ExistingFile, metavar='FILE',
                 help='Read the API key from FILE; defaults to OPENAI_API_KEY.'),
    click.option('--endpoint', help='API base URL.'),
)

rate_options = apply_options(
    click.option('--rate', 'rates', type=click.FloatRange(0, 1), multiple=True, default=(.1,), show_default=True,
                 help='Proportion of selected-category words or eligible boundaries to change; '
                      'repeat for multiple outputs.'),
    click.option('--seed', type=int, default=42, show_default=True, help='Seed for reproducible attack selection.'),
)

# Each attack: (help text, options in addition to input/output).
ATTACKS = {
    'bigram': ('SemStamp-style sentence paraphrase attack; choose a local or OpenAI backend.', (
        click.option('--backend', type=click.Choice(['local', 'openai']), default='local', show_default=True,
                     help='Use local Pegasus or OpenAI paraphrase generation.'),
        click.option('--beams', type=click.IntRange(min=2), default=25, show_default=True,
                     help='Local Pegasus beams per sentence.'),
        click.option('--candidates', type=click.IntRange(min=2), default=10, show_default=True,
                     help='OpenAI candidates per sentence.'),
        click.option('--threshold', type=click.FloatRange(0, 1), default=.1, show_default=True,
                     help='Maximum relative decrease in BERTScore from the first candidate.'),
        click.option('--device', default=None, help='PyTorch device for BERTScore.'),
        paraphrase_api_options,
    )),
    'full-paraphrase': ('Paraphrase each complete document with a local or OpenAI model.', (
        click.option('--backend', type=click.Choice(['local', 'openai']), default='openai', show_default=True,
                     help='Run a local Transformers model or OpenAI API.'),
        click.option('--device', default=None, help='PyTorch device for the local model.'),
        paraphrase_api_options,
    )),
    'synonyms': ('Replace a proportion of words with WordNet synonyms.', (
        click.option('--replace', type=click.Choice(['nouns', 'content-words', 'all']), default='content-words',
                     show_default=True, help='Word category eligible for synonym replacement.'),
        rate_options,
    )),
    'sentence-merges': ('Merge sentence boundaries with semicolons.', (rate_options,)),
    'remove-first-sentence': ('Remove the first sentence of each document.', ()),
}


def attack_command(name: str, many: bool) -> click.Command:
    """Build the single-file or collection variant of an attack command."""

    help_text, options = ATTACKS[name]

    def callback(input_path: Path, output: Path, rates: tuple[float, ...] = (), **settings) -> None:
        if len(set(rates)) != len(rates):
            raise click.UsageError('Each --rate must be distinct.')
        from .attack import run_attack
        run_attack(name, input_path, output, many=many, rates=rates, **settings)

    if many:
        io_options = (
            click.argument('input_path', type=click.Path(exists=True, path_type=Path)),
            click.argument('output', metavar='OUTPUT_PATH', type=click.Path(path_type=Path)),
            click.option('-j', '--n-jobs', type=click.IntRange(min=1), default=10, show_default=True,
                         help='Maximum concurrent API paraphrase requests.'),
        )
    else:
        io_options = (
            click.argument('input_path', type=click.Path(exists=True, path_type=Path)),
            click.argument('output', metavar='OUTPUT_FILE', type=click.Path(dir_okay=False, path_type=Path)),
            click.option('-y', '--yes', is_flag=True, help='Overwrite an existing output file without asking.'),
        )
    return apply_options(click.command(name, help=help_text), *io_options, *options)(callback)


for _name in ATTACKS:
    attack.add_command(attack_command(_name, many=False))
    attack_many.add_command(attack_command(_name, many=True))


# --------------------------------------------------------------------------------------------------
# Inference server
# --------------------------------------------------------------------------------------------------

@main.command()
@click.option('--paraphrase-model', help='Hugging Face generative model or local path.')
@click.option('--embedding-model', help='Hugging Face embedding model or local path.')
@click.option('--host', default='127.0.0.1', show_default=True, help='Address for the shared endpoint.')
@click.option('--port', type=click.IntRange(1, 65535), default=8000, show_default=True)
@click.option('--embedding-port', type=click.IntRange(1, 65535), default=8001, show_default=True)
@click.option('--paraphrase-port', type=click.IntRange(1, 65535), default=8002, show_default=True)
@click.option('--embedding-device', help='CUDA device IDs (comma-separated), or cpu; defaults to inherited visibility.')
@click.option('--paraphrase-device',
              help='CUDA device IDs (comma-separated), or cpu; defaults to inherited visibility.')
@click.option('--embedding-gpu-memory-utilization', type=click.FloatRange(min=0, max=1, min_open=True),
              default=0.1, show_default=True)
@click.option('--paraphrase-gpu-memory-utilization', type=click.FloatRange(min=0, max=1, min_open=True),
              default=0.8, show_default=True)
@click.option('--embedding-arg', multiple=True, help='Additional vLLM argument for the embedding server. Repeatable.')
@click.option('--paraphrase-arg', multiple=True, help='Additional vLLM argument for the paraphrase server. Repeatable.')
@click.option('--paraphrase-max-model-len', type=click.IntRange(min=1), default=16384, show_default=True,
              help='Maximum prompt plus output length for the paraphrase server.')
@click.option('--paraphrase-max-num-seqs', type=click.IntRange(min=1), default=512, show_default=True,
              help='Maximum concurrent sequences for the paraphrase server. Halved while it runs out of memory while '
                   'starting.')
@click.option('-a', '--vllm-arg', multiple=True,
              help='Additional argument for both vLLM servers. Repeat for each token.')
@click.option('-p', '--tensor-parallel-size', type=click.IntRange(min=1), default=1, show_default=True,
              help='Number of GPUs used for tensor parallelism by each vLLM server.')
@click.option('--startup-timeout', type=click.IntRange(min=1), default=900, show_default=True)
def serve(**options) -> None:
    """Serve an embedding model and a paraphrase model through one OpenAI-compatible endpoint."""

    if not options['embedding_model'] and not options['paraphrase_model']:
        raise click.UsageError('Specify at least one of --embedding-model or --paraphrase-model.')
    ports = [options['port']] + [options[f'{kind}_port'] for kind in ('embedding', 'paraphrase')
                                 if options[f'{kind}_model']]
    if len(set(ports)) != len(ports):
        raise click.UsageError('The endpoint and backend ports must be distinct.')

    from .inference_server import serve as run_server
    run_server(**options)


if __name__ == '__main__':
    main()
