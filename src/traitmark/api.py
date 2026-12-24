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

"""Embed watermarks into texts and detect them.

Watermark a text and test it later::

    import traitmark

    result = traitmark.embed(text)
    print(result.text)

    detection = traitmark.detect(result.text)
    if detection['rejected']:
        print(f'Watermark detected (p = {detection["p_value"]:.3g})')

Settings
    :class:`WatermarkConfig` holds the watermark settings, such as the secret ``seed``, the
    scoring method and the embedding model. Detection only works with the same settings
    as embedding, so create the configuration once and pass it to both.
    :class:`ApiConfig` holds the connection settings: the API key (``OPENAI_API_KEY`` by
    default) and, for local or other OpenAI-compatible servers, the endpoint.

Collections
    :func:`embed_many` and :func:`detect_many` process a directory of ``.txt`` files or a
    JSONL file with one ``{"id": ..., "text": ...}`` record per line. They write their
    results as they go and return the statistics of every document. An interrupted run
    resumes where it stopped when called again with the same arguments.

Batch API
    Pass ``batch=True`` to send requests through the OpenAI Batch API, which is cheaper
    but can take hours. Interrupted batch runs reconnect to their submitted batches when
    called again with the same arguments.

Asynchronous use
    Every function has an ``*_async`` variant, e.g. :func:`embed_async`, that can be
    awaited without blocking the event loop. Cancelling one stops a batch run at its
    next status check.

Errors
    Invalid settings raise ``ValueError``, failed runs (for example API errors) raise
    :class:`WatermarkError`, and collection runs raise ``FileExistsError`` instead of
    replacing existing outputs, unless called with ``overwrite=True``. Nothing is printed
    unless a function is called with ``verbose=True``.
"""

# Implementation note: every function runs the code path of the corresponding command in
# cli.py, with its arguments checked like command-line options. The package imports this
# module, so it must not import anything heavy at module level.

import functools
import hashlib
import json
import os
import shutil
import sys
import threading
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory

import click

from .defaults import DEFAULT_ALIGNMENT_DRIFT, DEFAULT_ALIGNMENT_EDITS, DEFAULT_EMBEDDING_MODEL, DEFAULT_MODEL

type PathLike = str | os.PathLike[str]
type DocumentId = str | int

__all__ = [
    'ApiConfig',
    'Embedding',
    'WatermarkConfig',
    'WatermarkError',
    'detect',
    'detect_async',
    'detect_many',
    'detect_many_async',
    'embed',
    'embed_async',
    'embed_many',
    'embed_many_async',
    'fit_embedding_transform',
    'fit_embedding_transform_async'
]


class WatermarkError(Exception):
    """A watermarking run failed, for example because of an API error or unusable input."""


@dataclass(frozen=True)
class WatermarkConfig:
    """Watermark settings. Detection must use the same settings as embedding.

    :param scoring: ``'contrastive'``, ``'ordinary'``, ``'semstamp'`` or ``'semfield'``.
    :param seeding: ``'fourier'``, ``'lsh'`` or ``'positional'`` (ordinary and contrastive scoring only).
    :param seed: Secret seed from which all key vectors are derived.
    :param pairing: Contrastive pairing, ``'overlapping'`` or ``'non-overlapping'``.
        ``None`` picks overlapping pairs for semantic seeding, otherwise non-overlapping ones.
    :param alpha: Significance level of the detection test.
    :param one_sided: Embed in the positive direction only and test one-sided.
    :param embedding_model: Embedding model; must support the ``dimensions`` parameter.
    :param dimensions: Dimension of the embeddings and key vectors.
    :param embedding_transform: Transform file written by :func:`fit_embedding_transform`.
    :param language: Sentence segmentation language (PySBD language code).
    :param resplit_long_sentences: Split sentences over 500 characters again while ignoring quotation marks,
        brackets and double hyphens, which can merge many sentences into one.
    :param segmenter: Sentence segmenter, ``pysbd`` or ``yasbd`` (needs the ``yasbd`` extra).
    :param lsh_bits: Number of hash hyperplanes for LSH seeding.
    :param lsh_margin: Minimum absolute cosine of rewrite candidates to the LSH hyperplanes.
    :param fourier_bandwidth: Embedding-space RBF bandwidth for Fourier seeding.
    :param semstamp_bits: Number of SemStamp partition bits.
    :param semstamp_margin: Minimum cosine distance of SemStamp candidates to partition boundaries.
    """

    scoring: str = 'contrastive'
    seeding: str = 'fourier'
    seed: int = 42
    pairing: str | None = None
    alpha: float = .01
    one_sided: bool = False
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    dimensions: int = 128
    embedding_transform: PathLike | None = None
    language: str = 'en'
    resplit_long_sentences: bool = False
    segmenter: str = 'pysbd'
    lsh_bits: int = 2
    lsh_margin: float = .01
    fourier_bandwidth: float = .5
    semstamp_bits: int = 3
    semstamp_margin: float = .002


@dataclass(frozen=True)
class ApiConfig:
    """Connection settings for the paraphrase and embedding APIs.

    Without an API key or key file, the ``OPENAI_API_KEY`` environment variable is used.
    Local endpoints that need no authentication work without any key.

    :param api_key: The API key. Its value is never printed or saved.
    :param api_key_file: File containing the API key, as an alternative to ``api_key``.
    :param endpoint: Base URL of an OpenAI-compatible API. Defaults to ``OPENAI_BASE_URL`` or OpenAI.
    :param endpoint_embed: Base URL for embedding requests. Defaults to ``endpoint``.
    :param api_key_embed: API key for embedding requests. Defaults to the main key.
    :param api_key_embed_file: Key file for embedding requests, as an alternative to ``api_key_embed``.
    :param cache: Use the shared embedding cache.
    :param embedding_batch_size: Maximum texts per immediate embedding request.
    """

    api_key: str | None = field(default=None, repr=False)
    api_key_file: PathLike | None = None
    endpoint: str | None = None
    endpoint_embed: str | None = None
    api_key_embed: str | None = field(default=None, repr=False)
    api_key_embed_file: PathLike | None = None
    cache: bool = True
    embedding_batch_size: int = 8

    def __post_init__(self):
        if self.api_key is not None and self.api_key_file is not None:
            raise ValueError('Pass either api_key or api_key_file, not both.')
        if self.api_key_embed is not None and self.api_key_embed_file is not None:
            raise ValueError('Pass either api_key_embed or api_key_embed_file, not both.')

    def key(self, embedding: bool = False):
        """The key option: a key file, a directly given key, or ``None``.

        :param embedding: Return the key for embedding requests instead of the main key.
        """

        from .provider import ApiKey

        if embedding:
            key, key_file = self.api_key_embed, self.api_key_embed_file
        else:
            key, key_file = self.api_key, self.api_key_file
        return ApiKey(key) if key is not None else key_file

    def options(self) -> dict:
        """Translate the settings into command options."""

        return {'api_key_file': self.key(), 'api_key_embed_file': self.key(embedding=True),
                'endpoint': self.endpoint, 'endpoint_embed': self.endpoint_embed, 'no_cache': not self.cache,
                'embedding_batch_size': self.embedding_batch_size}


@dataclass(frozen=True)
class Embedding:
    """Result of :func:`embed`.

    :param text: The watermarked text.
    :param statistics: Embedding statistics; ``statistics['blind_detection']`` holds the detection
        statistics of the watermarked text, as :func:`detect` would compute them.
    """

    text: str
    statistics: dict


# --------------------------------------------------------------------------------------------------
# Quiet output
# --------------------------------------------------------------------------------------------------

class ThreadFilteredStream:
    """Stand-in for ``sys.stdout``/``sys.stderr`` that drops the output of quiet API calls.

    Redirecting the streams globally would also silence (and race with) calls running
    concurrently in other threads, as asynchronous calls do. Instead, each call registers
    its thread as quiet or verbose.
    """

    def __init__(self, stream):
        self.stream = stream

    def write(self, text: str) -> int:
        if not output_muted():
            return self.stream.write(text)
        # Reject bytes like a text stream would: click probes streams with a bytes write.
        if not isinstance(text, str):
            raise TypeError(f'write() argument must be str, not {type(text).__name__}')
        return len(text)

    def __getattr__(self, name):
        return getattr(self.stream, name)


output_lock = threading.Lock()
quiet_threads: dict[int, int] = {}
verbose_threads: dict[int, int] = {}


def output_muted() -> bool:
    """Whether output written by the current thread should be dropped."""

    thread = threading.get_ident()
    if thread in quiet_threads:
        return True
    if thread in verbose_threads or threading.current_thread() is threading.main_thread():
        return False
    # Helper threads started by a run cannot be traced back to it, so they are only
    # silenced while every active run is quiet.
    return bool(quiet_threads) and not verbose_threads


@contextmanager
def output_shown(verbose: bool):
    """Hide reports and progress bars of the current thread unless ``verbose`` is set."""

    thread = threading.get_ident()
    registry = verbose_threads if verbose else quiet_threads
    with output_lock:
        registry[thread] = registry.get(thread, 0) + 1
        for name in ('stdout', 'stderr'):
            if not isinstance(getattr(sys, name), ThreadFilteredStream):
                setattr(sys, name, ThreadFilteredStream(getattr(sys, name)))
    try:
        yield
    finally:
        with output_lock:
            registry[thread] -= 1
            if not registry[thread]:
                del registry[thread]
            if not quiet_threads and not verbose_threads:
                for name in ('stdout', 'stderr'):
                    stream = getattr(sys, name)
                    if isinstance(stream, ThreadFilteredStream):
                        setattr(sys, name, stream.stream)


# --------------------------------------------------------------------------------------------------
# Running commands
# --------------------------------------------------------------------------------------------------

def run_command(command: click.Command, values: dict, verbose: bool):
    """Run a CLI command with Python values instead of command-line arguments.

    ``values`` must name every parameter of the command. Each value goes through its
    click parameter (type conversion, range and choice checks, file checks, callbacks),
    and the command runs inside a click context, as batch tracking expects. Click
    errors become ``ValueError`` for invalid arguments and :class:`WatermarkError` otherwise.
    """

    from .provider import ApiKey

    values = {'cancel': False, 'batch': False, 'yes': True} | values
    context = click.Context(command, info_name=command.name)
    try:
        with context, output_shown(verbose):
            params = {}
            for param in command.params:
                value = values[param.name]
                if isinstance(value, ApiKey):
                    params[param.name] = value  # A key given in code, not a key file to check.
                    continue
                if isinstance(value, os.PathLike):
                    value = os.fspath(value)  # click.Path converts strings to the requested Path type.
                elif isinstance(value, list):
                    value = tuple(os.fspath(item) if isinstance(item, os.PathLike) else item for item in value)
                params[param.name] = param.process_value(context, value)
            context.params = params
            return command.callback(**params)
    except click.BadParameter as exc:
        # Name the Python argument rather than the command-line option.
        name = exc.param.name if exc.param is not None else (exc.param_hint or '').lstrip('-').replace('-', '_')
        raise ValueError(f'Invalid value for {name}: {exc.message}' if name else exc.message) from exc
    except click.UsageError as exc:
        raise ValueError(exc.format_message()) from exc
    except click.ClickException as exc:
        raise WatermarkError(exc.format_message()) from exc
    except click.Abort as exc:
        raise WatermarkError('Aborted.') from exc


def watermark_options(config: WatermarkConfig, api: ApiConfig) -> dict:
    """Combine the watermark and API settings into command options."""

    return {**asdict(config), **api.options()}


# Options that do not change the result and must not be part of a checkpoint's name (the keys are secret).
EXECUTION_OPTIONS = frozenset({'api_key_file', 'api_key_embed_file', 'n_jobs', 'embedding_batch_size', 'no_cache'})


def default_checkpoint_dir() -> Path:
    """Where single-text Batch API runs keep their checkpoints by default."""

    cache = os.environ.get('XDG_CACHE_HOME') or Path.home() / '.cache'
    return Path(cache) / 'posthoc-watermarking' / 'batches'


def batch_directory(command: click.Command, text: str, values: dict, checkpoint_dir: PathLike | None) -> Path:
    """Choose a stable checkpoint directory for a single-text Batch API run.

    The directory is named after the text and settings, so calling the function again
    after an interruption finds the checkpoint and reconnects to the submitted batches.
    """

    identity = {'command': command.name, 'text': text,
                **{key: value for key, value in values.items() if key not in EXECUTION_OPTIONS}}
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True, default=str).encode()).hexdigest()[:32]
    directory = Path(checkpoint_dir) if checkpoint_dir is not None else default_checkpoint_dir()
    return directory / f'{command.name}-{digest}'


def run_on_text(command: click.Command, text: str, values: dict, *, batch: bool, checkpoint_dir: PathLike | None,
                verbose: bool):
    """Run ``embed`` or ``detect`` on a text through temporary files.

    Batch runs use a stable directory instead (see :func:`batch_directory`), which is
    only removed once the run has completed.
    """

    def run(directory: Path):
        input_file, output_file = directory / 'input.txt', directory / 'output.txt'
        input_file.write_text(text, newline='')
        # Detection writes a report only in batch mode, where the checkpoint is named after the output.
        output = output_file if command.name == 'embed' or batch else None
        statistics = run_command(command, {**values, 'input_file': input_file, 'output_file': output,
                                           'batch': batch}, verbose)
        if command.name != 'embed':
            return statistics
        with output_file.open(newline='') as stream:
            return Embedding(stream.read(), statistics)

    if not batch:
        with TemporaryDirectory(prefix=f'watermark-{command.name}-') as directory:
            return run(Path(directory))

    directory = batch_directory(command, text, values, checkpoint_dir)
    directory.mkdir(parents=True, exist_ok=True)
    result = run(directory)
    shutil.rmtree(directory, ignore_errors=True)
    return result


def check_collection_output(operation: str, source: PathLike, output: PathLike | None, *, batch: bool,
                            report: bool, overwrite: bool) -> None:
    """Refuse to replace existing outputs unless asked to, while still allowing resumes."""

    if overwrite or output is None:
        return
    from .collection import checkpoint_path, is_directory_output

    source, output = Path(source).resolve(), Path(output).resolve()
    directory = is_directory_output(source, output, operation, batch)
    if checkpoint_path(operation, output, directory).exists():
        return  # An interrupted run of the same command resumes; changed settings restart it.

    existing = [path for path in (output, output.with_suffix('.csv') if report else None)
                if path is not None and path.is_file()]
    if directory and output.is_dir() and any(output.iterdir()):
        existing.append(output)
    if existing:
        raise FileExistsError(f'Output exists: {", ".join(map(str, existing))}. Pass overwrite=True to replace it.')


# --------------------------------------------------------------------------------------------------
# Public functions
# --------------------------------------------------------------------------------------------------

def embed(text: str, config: WatermarkConfig = WatermarkConfig(), *, api: ApiConfig = ApiConfig(),
          paraphrase_model: str = DEFAULT_MODEL, candidates: int = 10, max_candidate_sets: int = 1,
          thinking_effort: str = 'low', beams: int = 16, n_jobs: int = 10, batch: bool = False,
          checkpoint_dir: PathLike | None = None, verbose: bool = False) -> Embedding:
    """Watermark a text.

    :param text: The text to watermark.
    :param config: Watermark settings. Use the same settings for :func:`detect`.
    :param api: API connection settings.
    :param paraphrase_model: Paraphrase model with Structured Outputs support.
    :param candidates: Paraphrases requested per sentence.
    :param max_candidate_sets: Maximum candidate sets per sentence, for sentences without a usable paraphrase.
        Cannot be combined with ``batch``.
    :param thinking_effort: Reasoning effort of the paraphrase model
        (``'none'``, ``'minimal'``, ``'low'``, ``'medium'``, ``'high'`` or ``'xhigh'``).
    :param beams: Beam width of the candidate search; 1 selects greedily.
    :param n_jobs: Maximum simultaneous API requests.
    :param batch: Use the OpenAI Batch API: cheaper, but slower. If the run is interrupted, calling the
        function again with the same arguments reconnects to the submitted batches.
    :param checkpoint_dir: Directory for the checkpoints of ``batch`` runs.
        Defaults to ``~/.cache/posthoc-watermarking/batches``.
    :param verbose: Print the embedding report and progress bars.
    :return: The watermarked text and its statistics.
    """

    from . import cli

    return run_on_text(cli.embed, text, {
        **watermark_options(config, api), 'paraphrase_model': paraphrase_model, 'candidates': candidates,
        'max_candidate_sets': max_candidate_sets, 'thinking_effort': thinking_effort, 'beams': beams,
        'n_jobs': n_jobs,
    }, batch=batch, checkpoint_dir=checkpoint_dir, verbose=verbose)


def detect(text: str, config: WatermarkConfig = WatermarkConfig(), *, api: ApiConfig = ApiConfig(),
           align: bool = False, alignment_edits: int = DEFAULT_ALIGNMENT_EDITS,
           alignment_drift: int = DEFAULT_ALIGNMENT_DRIFT, alignment_resamples: int = 999,
           fourier_resamples: int = 1, fourier_mc_method: str = 'key', n_jobs: int | None = None,
           batch: bool = False, checkpoint_dir: PathLike | None = None, verbose: bool = False) -> dict:
    """Test a text for a watermark.

    :param text: The text to test.
    :param config: The settings used for embedding.
    :param api: API connection settings.
    :param align: Search for sentence insertions and deletions (positional seeding only).
    :param alignment_edits: Maximum total insertions and deletions with ``align``.
    :param alignment_drift: Maximum offset between sentence and key positions with ``align``.
    :param alignment_resamples: Random comparison keys for the ``align`` p-value.
    :param fourier_resamples: Monte Carlo draws for the Fourier-seeding p-value; 1 uses the normal approximation.
    :param fourier_mc_method: ``'key'`` draws random keys, ``'sign'`` flips feature signs.
    :param n_jobs: Worker processes for scoring; defaults to the number of CPUs.
    :param batch: Use the OpenAI Batch API: cheaper, but slower. If the run is interrupted, calling the
        function again with the same arguments reconnects to the submitted batches.
    :param checkpoint_dir: Directory for the checkpoints of ``batch`` runs.
        Defaults to ``~/.cache/posthoc-watermarking/batches``.
    :param verbose: Print the detection report.
    :return: Detection statistics. The most important keys are ``rejected`` (watermark detected
        at ``alpha``, or ``None`` if not testable), ``p_value``, ``z_score``, ``mean_score`` and ``count``.
    """

    from . import cli

    return run_on_text(cli.detect, text, {
        **watermark_options(config, api), 'align': align, 'alignment_edits': alignment_edits,
        'alignment_drift': alignment_drift, 'alignment_resamples': alignment_resamples,
        'fourier_resamples': fourier_resamples, 'fourier_mc_method': fourier_mc_method,
        'n_jobs': n_jobs or cli.CPU_COUNT,
    }, batch=batch, checkpoint_dir=checkpoint_dir, verbose=verbose)


def embed_many(source: PathLike, output: PathLike, config: WatermarkConfig = WatermarkConfig(), *,
               api: ApiConfig = ApiConfig(), paraphrase_model: str = DEFAULT_MODEL, candidates: int = 10,
               max_candidate_sets: int = 1, thinking_effort: str = 'low', beams: int = 16, n_jobs: int | str = 'auto',
               batch: bool = False, report: bool = True, overwrite: bool = False,
               verbose: bool = False) -> dict[DocumentId, dict]:
    """Watermark a collection: a directory of ``.txt`` files or a JSONL file of ``{"id", "text"}`` records.

    Results are written as they complete: JSONL for JSONL input, or one file per document
    for directory input. An interrupted run resumes when called again with the same arguments.

    :param source: Input directory or JSONL file.
    :param output: Output JSONL file or directory.
    :param config: Watermark settings. Use the same settings for :func:`detect_many`.
    :param api: API connection settings.
    :param paraphrase_model: Paraphrase model with Structured Outputs support.
    :param candidates: Paraphrases requested per sentence.
    :param max_candidate_sets: Maximum candidate sets per sentence, for sentences without a usable paraphrase.
        Cannot be combined with ``batch``.
    :param thinking_effort: Reasoning effort of the paraphrase model
        (``'none'``, ``'minimal'``, ``'low'``, ``'medium'``, ``'high'`` or ``'xhigh'``).
    :param beams: Beam width of the candidate search; 1 selects greedily.
    :param n_jobs: Maximum simultaneous API requests. With ``'auto'``, paraphrase requests are tuned to the KV cache
        of a vLLM endpoint (from its ``/metrics``); otherwise 10 are sent at a time.
    :param batch: Use the OpenAI Batch API, combining the requests of all documents. Requires a file output.
    :param report: Also write the blind-detection statistics as CSV next to ``output`` (needs the cache).
    :param overwrite: Replace existing outputs. Without it, existing outputs raise ``FileExistsError``,
        unless they belong to an interrupted run, which is resumed.
    :param verbose: Print reports, the summary and progress bars.
    :return: Embedding statistics by document ID, in input order.
    """

    from . import cli

    check_collection_output('embed', source, output, batch=batch, report=report and api.cache, overwrite=overwrite)
    return run_command(cli.embed_many, {
        **watermark_options(config, api), 'input_path': source, 'output': output, 'no_report': not report,
        'paraphrase_model': paraphrase_model, 'candidates': candidates, 'max_candidate_sets': max_candidate_sets,
        'thinking_effort': thinking_effort, 'beams': beams, 'n_jobs': n_jobs, 'batch': batch,
    }, verbose)


def detect_many(source: PathLike, output: PathLike | None = None, config: WatermarkConfig = WatermarkConfig(), *,
                api: ApiConfig = ApiConfig(), align: bool = False, alignment_edits: int = DEFAULT_ALIGNMENT_EDITS,
                alignment_drift: int = DEFAULT_ALIGNMENT_DRIFT, alignment_resamples: int = 999,
                fourier_resamples: int = 1, fourier_mc_method: str = 'key', n_jobs: int | None = None,
                batch: bool = False, overwrite: bool = False, verbose: bool = False) -> dict[DocumentId, dict]:
    """Test every document of a collection for a watermark.

    :param source: Input directory of ``.txt`` files or JSONL file.
    :param output: CSV file for the statistics, an existing directory for one report per document,
        or ``None`` to only return the results (no checkpoint is kept then).
    :param config: The settings used for embedding.
    :param api: API connection settings.
    :param align: Search for sentence insertions and deletions (positional seeding only).
    :param alignment_edits: Maximum total insertions and deletions with ``align``.
    :param alignment_drift: Maximum offset between sentence and key positions with ``align``.
    :param alignment_resamples: Random comparison keys for the ``align`` p-value.
    :param fourier_resamples: Monte Carlo draws for the Fourier-seeding p-value; 1 uses the normal approximation.
    :param fourier_mc_method: ``'key'`` draws random keys, ``'sign'`` flips feature signs.
    :param n_jobs: Worker processes for scoring and simultaneous embedding requests; defaults to the number of CPUs.
    :param batch: Use the OpenAI Batch API, combining the requests of all documents. Requires a file output.
    :param overwrite: Replace existing outputs. Without it, existing outputs raise ``FileExistsError``,
        unless they belong to an interrupted run, which is resumed.
    :param verbose: Print reports, the summary and progress bars.
    :return: Detection statistics by document ID, in input order.
    """

    from . import cli

    check_collection_output('detect', source, output, batch=batch, report=False, overwrite=overwrite)
    return run_command(cli.detect_many, {
        **watermark_options(config, api), 'input_path': source, 'output': output, 'align': align,
        'alignment_edits': alignment_edits, 'alignment_drift': alignment_drift,
        'alignment_resamples': alignment_resamples, 'fourier_resamples': fourier_resamples,
        'fourier_mc_method': fourier_mc_method, 'n_jobs': n_jobs or cli.CPU_COUNT, 'batch': batch,
    }, verbose)


def fit_embedding_transform(inputs: PathLike | list[PathLike], output: PathLike, *, mode: str = 'whiten',
                            config: WatermarkConfig = WatermarkConfig(), api: ApiConfig = ApiConfig(),
                            n_jobs: int = 10, max_sentences: int = 10_000, overwrite: bool = False,
                            verbose: bool = False) -> dict:
    """Fit an embedding transform on calibration texts and save it to ``output``.

    Pass the saved file as ``WatermarkConfig(embedding_transform=...)`` to both embedding and detection.

    :param inputs: Calibration collections (directories of ``.txt`` files or JSONL files), independent of the
        texts to watermark.
    :param output: Where to save the transform (JSON).
    :param mode: ``'whiten'`` (center and decorrelate) or ``'center'`` (subtract the mean only).
    :param config: Supplies ``embedding_model``, ``dimensions`` and ``language``.
    :param api: API connection settings; the separate embedding endpoint and key are not used.
    :param n_jobs: Maximum parallel sentence splitting workers and embedding requests.
    :param max_sentences: Maximum number of calibration sentences, sampled reproducibly.
    :param overwrite: Replace an existing output file instead of raising ``FileExistsError``.
    :param verbose: Print progress.
    :return: The fitted transform.
    """

    from . import cli

    if not overwrite and Path(output).exists():
        raise FileExistsError(f'Output exists: {output}. Pass overwrite=True to replace it.')
    inputs = [inputs] if isinstance(inputs, (str, os.PathLike)) else list(inputs)
    return run_command(cli.fit_embedding_transform, {
        'inputs': inputs, 'output': output, 'mode': mode, 'api_key_file': api.key(), 'endpoint': api.endpoint,
        'embedding_model': config.embedding_model, 'dimensions': config.dimensions, 'language': config.language,
        'resplit_long_sentences': config.resplit_long_sentences, 'segmenter': config.segmenter,
        'n_jobs': n_jobs, 'embedding_batch_size': api.embedding_batch_size, 'max_sentences': max_sentences,
    }, verbose)


# --------------------------------------------------------------------------------------------------
# Asynchronous variants
# --------------------------------------------------------------------------------------------------

ASYNC_NOTE = '''

    This is the asynchronous variant of :func:`{name}`. It runs in a worker thread, so it does not
    block the event loop. Cancelling the task stops a Batch API run at its next status check
    (immediate requests still run to completion). The submitted batches keep running, and
    calling the function again with the same arguments reconnects to them.
'''


def asynchronous(function):
    """Create the ``*_async`` variant of an API function."""

    @functools.wraps(function)
    async def wrapper(*args, **kwargs):
        import asyncio

        from .batches import cancel_requested

        # asyncio.to_thread copies the context, so the worker thread sees this event.
        stop = threading.Event()
        token = cancel_requested.set(stop)
        try:
            return await asyncio.to_thread(function, *args, **kwargs)
        except asyncio.CancelledError:
            stop.set()
            raise
        finally:
            cancel_requested.reset(token)

    wrapper.__name__ = wrapper.__qualname__ = f'{function.__name__}_async'
    summary, _, details = (function.__doc__ or '').partition('\n')
    wrapper.__doc__ = summary + ASYNC_NOTE.format(name=function.__name__) + details
    return wrapper


embed_async = asynchronous(embed)
detect_async = asynchronous(detect)
embed_many_async = asynchronous(embed_many)
detect_many_async = asynchronous(detect_many)
fit_embedding_transform_async = asynchronous(fit_embedding_transform)
