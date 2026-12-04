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

"""Python API, mirroring the ``embed``, ``detect``, ``embed-many``, ``detect-many`` and
``fit-embedding-transform`` commands.

Every function runs the same code path as its command: arguments are checked
exactly like command-line options, and collection runs keep the same resumable
checkpoints. The functions never prompt; they raise instead.

This module is imported by the package itself, so like the CLI it must not import
anything heavy at module level.
"""

import os
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from dataclasses import asdict, dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory

import click

from .defaults import DEFAULT_ALIGNMENT_DRIFT, DEFAULT_ALIGNMENT_EDITS, DEFAULT_EMBEDDING_MODEL, DEFAULT_MODEL

type PathLike = str | os.PathLike[str]
type DocumentId = str | int

__all__ = ['ApiConfig', 'Embedding', 'WatermarkConfig', 'WatermarkError', 'detect', 'detect_many', 'embed',
           'embed_many', 'fit_embedding_transform']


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
        """The key option: a key file, a directly given key, or ``None``."""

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
# Running commands
# --------------------------------------------------------------------------------------------------

@contextmanager
def output_shown(verbose: bool):
    """Hide reports and progress bars unless ``verbose`` is set."""

    if verbose:
        yield
        return
    with open(os.devnull, 'w') as devnull, redirect_stdout(devnull), redirect_stderr(devnull):
        yield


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
          thinking_effort: str = 'low', beams: int = 16, n_jobs: int = 10, verbose: bool = False) -> Embedding:
    """Watermark a text.

    :param text: The text to watermark.
    :param config: Watermark settings. Use the same settings for :func:`detect`.
    :param api: API connection settings.
    :param paraphrase_model: Paraphrase model with Structured Outputs support.
    :param candidates: Paraphrases requested per sentence.
    :param max_candidate_sets: Maximum candidate sets per sentence, for sentences without a usable paraphrase.
    :param thinking_effort: Reasoning effort of the paraphrase model
        (``'none'``, ``'minimal'``, ``'low'``, ``'medium'``, ``'high'`` or ``'xhigh'``).
    :param beams: Beam width of the candidate search; 1 selects greedily.
    :param n_jobs: Maximum simultaneous API requests.
    :param verbose: Print the embedding report and progress bars.
    :return: The watermarked text and its statistics.
    """

    from . import cli

    with TemporaryDirectory(prefix='watermark-embed-') as directory:
        input_file, output_file = Path(directory) / 'input.txt', Path(directory) / 'output.txt'
        input_file.write_text(text, newline='')
        statistics = run_command(cli.embed, {
            **watermark_options(config, api), 'input_file': input_file, 'output_file': output_file,
            'paraphrase_model': paraphrase_model, 'candidates': candidates, 'max_candidate_sets': max_candidate_sets,
            'thinking_effort': thinking_effort, 'beams': beams, 'n_jobs': n_jobs,
        }, verbose)
        with output_file.open(newline='') as stream:
            return Embedding(stream.read(), statistics)


def detect(text: str, config: WatermarkConfig = WatermarkConfig(), *, api: ApiConfig = ApiConfig(),
           align: bool = False, alignment_edits: int = DEFAULT_ALIGNMENT_EDITS,
           alignment_drift: int = DEFAULT_ALIGNMENT_DRIFT, alignment_resamples: int = 999,
           fourier_resamples: int = 1, fourier_mc_method: str = 'key', n_jobs: int | None = None,
           verbose: bool = False) -> dict:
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
    :param verbose: Print the detection report.
    :return: Detection statistics. The most important keys are ``rejected`` (watermark detected
        at ``alpha``, or ``None`` if not testable), ``p_value``, ``z_score``, ``mean_score`` and ``count``.
    """

    from . import cli

    with TemporaryDirectory(prefix='watermark-detect-') as directory:
        input_file = Path(directory) / 'input.txt'
        input_file.write_text(text, newline='')
        return run_command(cli.detect, {
            **watermark_options(config, api), 'input_file': input_file, 'output_file': None, 'align': align,
            'alignment_edits': alignment_edits, 'alignment_drift': alignment_drift,
            'alignment_resamples': alignment_resamples, 'fourier_resamples': fourier_resamples,
            'fourier_mc_method': fourier_mc_method, 'n_jobs': n_jobs or cli.CPU_COUNT,
        }, verbose)


def embed_many(source: PathLike, output: PathLike, config: WatermarkConfig = WatermarkConfig(), *,
               api: ApiConfig = ApiConfig(), paraphrase_model: str = DEFAULT_MODEL, candidates: int = 10,
               max_candidate_sets: int = 1, thinking_effort: str = 'low', beams: int = 16, n_jobs: int = 10,
               batch: bool = False, report: bool = True, overwrite: bool = False,
               verbose: bool = False) -> dict[DocumentId, dict]:
    """Watermark a collection: a directory of ``.txt`` files or a JSONL file of ``{"id", "text"}`` records.

    Results are written as they complete: JSONL for JSONL input, or one file per document
    for directory input. An interrupted run resumes when called again with the same arguments.

    :param source: Input directory or JSONL file.
    :param output: Output JSONL file or directory.
    :param config: Watermark settings.
    :param api: API connection settings.
    :param batch: Use the OpenAI Batch API. Requires a file output.
    :param report: Also write the blind-detection statistics as CSV next to ``output`` (needs the cache).
    :param overwrite: Replace existing outputs. Without it, existing outputs raise ``FileExistsError``,
        unless they belong to an interrupted run, which is resumed.
    :param verbose: Print reports, the summary and progress bars.

    The remaining parameters are those of :func:`embed`.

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
    :param batch: Use the OpenAI Batch API. Requires a file output.
    :param overwrite: Replace existing outputs. Without it, existing outputs raise ``FileExistsError``,
        unless they belong to an interrupted run, which is resumed.
    :param verbose: Print reports, the summary and progress bars.

    The remaining parameters are those of :func:`detect`.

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
    :param api: API connection settings; ``endpoint_embed`` and ``api_key_embed_file`` are not used.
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
        'n_jobs': n_jobs, 'embedding_batch_size': api.embedding_batch_size, 'max_sentences': max_sentences,
    }, verbose)
