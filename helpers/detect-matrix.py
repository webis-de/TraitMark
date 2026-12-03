#!/usr/bin/env python3
"""Run the detection parameter configuration matrix for p-value calibration on a dataset.."""

import codecs
import concurrent.futures
import csv
import hashlib
import os
import queue
import re
import subprocess
from collections import Counter, deque
from pathlib import Path

import click
from tqdm import tqdm

from posthoc_watermarking.document_batches import read_documents
from posthoc_watermarking.provider import DEFAULT_EMBEDDING_MODEL


PROGRESS = re.compile(r'([^\r\n:]+):\s*\d+%\|[^\r\n]*?\|\s*(\d+)/(\d+)')
INDETERMINATE_PROGRESS = re.compile(r'^[^:]+:\s*\d+(?:\.\d+)?\s*[^\s\[]*\s*\[[^]]*\]')
ANSI = re.compile(r'\x1b\[[0-9;]*[A-Za-z]')


def configurations():
    """Yield output name components and the corresponding detection options."""

    for scoring in ('ordinary', 'contrastive'):
        for seeding in ('fourier', 'positional', 'lsh'):
            options = ['--scoring', scoring, '--seeding', seeding]
            yield f'{scoring}-{seeding}', options
            if seeding == 'fourier':
                for method in ('key', 'sign'):
                    yield f'{scoring}-{seeding}-mc-{method}', [
                        *options, '--fourier-resamples', '999', '--fourier-mc-method', method,
                    ]
            if scoring == 'contrastive' and seeding == 'positional':
                yield f'{scoring}-{seeding}-overlapping', [*options, '--pairing', 'overlapping']


def checkpoint_for(output: Path) -> Path:
    """Locate the detect-many checkpoint for a CSV."""

    output = output.resolve()
    return output.with_name(f'.~{output.name}.detect-batch.sqlite3')


def completed_csv(output: Path, document_ids: Counter, seed: int, model: str, options: list[str],
                  transform_digest: str | None = None) -> bool:
    """Check that a CSV covers the input IDs and matches the requested configuration."""

    settings = dict(zip(options[::2], options[1::2], strict=True))
    scoring, seeding = settings['--scoring'], settings['--seeding']
    score_unit = 'sentence' if scoring == 'ordinary' else 'pair'
    if scoring == 'contrastive' and (seeding != 'positional' or settings.get('--pairing') == 'overlapping'):
        score_unit = 'adjacent pair'
    method = settings.get('--fourier-mc-method')
    resamples = settings.get('--fourier-resamples')
    ids = Counter()
    with output.open(newline='', encoding='utf-8') as stream:
        reader = csv.DictReader(stream, strict=True)
        required = {'id', 'scoring', 'seeding', 'seed', 'score_unit', 'embedding_model', 'count', 'p_value'}
        if not required.issubset(reader.fieldnames or ()):
            return False
        for row in reader:
            if None in row or None in row.values():
                return False
            if (row['scoring'], row['seeding'], row['seed'], row['score_unit'], row['embedding_model']) != (
                    scoring, seeding, str(seed), score_unit, model):
                return False
            if (row.get('embedding_transform_sha256') or None) != transform_digest:
                return False
            row_draws = row.get('fourier_resamples')
            if row_draws:
                # Early key-calibrated reports recorded the draw count only.
                if row_draws != resamples or (row.get('fourier_mc_method') or 'key') != method:
                    return False
            elif method and (row['count'] != '0' or row['p_value']):
                return False
            ids[row['id']] += 1
    return ids == document_ids


@click.command(context_settings={'help_option_names': ['-h', '--help']})
@click.argument('input_file', type=click.Path(exists=True, path_type=Path))
@click.argument('output_directory', type=click.Path(file_okay=False, path_type=Path))
@click.option('-s', '--seed', type=int, help='Seed to use', default=42, show_default=True)
@click.option('--endpoint', help='API endpoint. Defaults to OPENAI_BASE_URL or the OpenAI endpoint.')
@click.option('-e', '--embedding-model', help='Embedding model. Defaults to the detection command default.')
@click.option('--embedding-transform', type=click.Path(exists=True, dir_okay=False, readable=True, path_type=Path),
              help='Apply a fitted centering or whitening transform.')
@click.option('-k', '--api-key', type=click.Path(exists=True, dir_okay=False, readable=True, path_type=Path),
              help='API key file.')
@click.option('--embedding-batch-size', type=click.IntRange(min=1), default=8, show_default=True,
              help='Texts per embedding request.')
@click.option('-j', '--n-jobs', type=click.IntRange(min=1), default=1, show_default=True,
              help='Workers per detection command; up to four commands run concurrently.')
@click.option('--batch', is_flag=True, help='Use the OpenAI Batch API for embedding requests.')
def main(input_file: Path, output_directory: Path, seed: int, endpoint: str | None, embedding_model: str | None,
         embedding_transform: Path | None, api_key: Path | None, embedding_batch_size: int, n_jobs: int,
         batch: bool) -> None:
    """Run the detection matrix, reusing completed CSVs and resuming checkpoints."""

    document_ids = Counter(str(key) for key, _ in read_documents(input_file))
    if not document_ids:
        raise click.ClickException('No input documents found.')
    output_directory.mkdir(parents=True, exist_ok=True)

    common = ['posthoc-watermarking', 'detect-many', str(input_file),
              '--seed', str(seed),
              '--embedding-batch-size', str(embedding_batch_size), '--n-jobs', str(n_jobs)]
    if endpoint:
        common.extend(['--endpoint', endpoint])
    if embedding_model:
        common.extend(['--embedding-model', embedding_model])
    transform_digest = None
    if embedding_transform is not None:
        transform_digest = hashlib.sha256(embedding_transform.read_bytes()).hexdigest()
        common.extend(['--embedding-transform', str(embedding_transform)])
    if api_key:
        common.extend(['--api-key', str(api_key)])
    if batch:
        common.append('--batch')

    slots = queue.Queue()
    for position in range(4):
        slots.put(position)

    def run(name, options):
        prefix = f'{input_file.stem}-{name}'
        output = output_directory / f'{prefix}-baseline-seed{seed}.csv'
        checkpoint = checkpoint_for(output)
        if name.endswith('-mc-key') and not (output.exists() or checkpoint.exists()):
            # Keep legacy paths usable, including checkpoints that refer to them.
            legacy_prefix = prefix.removesuffix('-mc-key')
            for suffix in ('-mc-baseline', '-baseline-mc'):
                legacy = output_directory / f'{legacy_prefix}{suffix}-seed{seed}.csv'
                if legacy.exists() or checkpoint_for(legacy).exists():
                    output, checkpoint = legacy, checkpoint_for(legacy)
                    break
        if output.is_file() and not checkpoint.exists():
            try:
                if completed_csv(output, document_ids, seed, embedding_model or DEFAULT_EMBEDDING_MODEL, options,
                                 transform_digest):
                    tqdm.write(f'Skipped completed {output}')
                    return 0
            except (OSError, UnicodeError, csv.Error) as exc:
                tqdm.write(f'Cannot read existing CSV {output}: {exc}')
                return 1
            tqdm.write(f'Existing CSV is incomplete or has different settings, with no checkpoint: {output}')
            return 1

        command = [*common, str(output), *options]
        # An empty answer resumes a matching checkpoint, but declines to
        # overwrite a completed output or restart with incompatible settings.
        position = slots.get()
        try:
            recent_output = deque(maxlen=30)
            with tqdm(desc=f'{name}: starting', position=position, leave=False, unit='item') as progress:
                process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                           stderr=subprocess.STDOUT)
                try:
                    process.stdin.write(b'\n')
                    process.stdin.close()
                except BrokenPipeError:
                    pass
                def handle_line(line):
                    line = ANSI.sub('', line)
                    match = PROGRESS.search(line)
                    if match:
                        stage, current, total = match.groups()
                        progress.set_description_str(f'{name}: {stage.strip()}', refresh=False)
                        progress.total = int(total)
                        progress.n = int(current)
                        progress.refresh()
                    elif line.strip() and not INDETERMINATE_PROGRESS.match(line):
                        recent_output.append(line)

                decoder = codecs.getincrementaldecoder('utf-8')(errors='replace')
                buffer = ''
                while chunk := os.read(process.stdout.fileno(), 8192):
                    buffer += decoder.decode(chunk)
                    lines = re.split(r'[\r\n]', buffer)
                    buffer = lines.pop()
                    for line in lines:
                        handle_line(line)
                handle_line(buffer + decoder.decode(b'', final=True))
                process.stdout.close()
                status = process.wait()
            tqdm.write(f'{"Finished" if status == 0 else "Failed"} {output}')
            if status and recent_output:
                tqdm.write(f'[{name}] ' + '\n'.join(recent_output))
            return status
        finally:
            slots.put(position)

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(lambda item: run(*item), configurations()))
    if any(results):
        raise click.exceptions.Exit(1)


if __name__ == '__main__':
    main()
