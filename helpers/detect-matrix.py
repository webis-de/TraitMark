#!/usr/bin/env python3
"""Run the detection parameter configuration matrix for p-value calibration on a dataset.."""

import codecs
import concurrent.futures
import os
import queue
import re
import subprocess
from collections import deque
from pathlib import Path

import click
from tqdm import tqdm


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
                yield f'{scoring}-{seeding}-mc', [*options, '--fourier-resamples', '999']
            if scoring == 'contrastive' and seeding == 'positional':
                yield f'{scoring}-{seeding}-overlapping', [*options, '--pairing', 'overlapping']


@click.command(context_settings={'help_option_names': ['-h', '--help']})
@click.argument('input_file', type=click.Path(exists=True, path_type=Path))
@click.argument('output_directory', type=click.Path(file_okay=False, path_type=Path))
@click.option('-s', '--seed', type=int, help='Seed to use', default=42, show_default=True)
@click.option('--endpoint', help='API endpoint. Defaults to OPENAI_BASE_URL or the OpenAI endpoint.')
@click.option('-e', '--embedding-model', help='Embedding model. Defaults to the detection command default.')
@click.option('-k', '--api-key', type=click.Path(exists=True, dir_okay=False, readable=True, path_type=Path),
              help='API key file.')
@click.option('--embedding-batch-size', type=click.IntRange(min=1), default=8, show_default=True,
              help='Texts per embedding request.')
@click.option('-j', '--n-jobs', type=click.IntRange(min=1), default=1, show_default=True,
              help='Workers per detection command; up to four commands run concurrently.')
@click.option('--batch', is_flag=True, help='Use the OpenAI Batch API for embedding requests.')
def main(input_file: Path, output_directory: Path, seed: int, endpoint: str | None, embedding_model: str | None,
         api_key: Path | None, embedding_batch_size: int, n_jobs: int, batch: bool) -> None:
    """Run the detection matrix on INPUT_FILE, saving results in OUTPUT_DIRECTORY."""

    output_directory.mkdir(parents=True, exist_ok=True)

    common = ['posthoc-watermarking', 'detect-many', str(input_file),
              '--seed', str(seed),
              '--embedding-batch-size', str(embedding_batch_size), '--n-jobs', str(n_jobs)]
    if endpoint:
        common.extend(['--endpoint', endpoint])
    if embedding_model:
        common.extend(['--embedding-model', embedding_model])
    if api_key:
        common.extend(['--api-key', str(api_key)])
    if batch:
        common.append('--batch')

    slots = queue.Queue()
    for position in range(4):
        slots.put(position)

    def run(name, options):
        output = output_directory / f'{input_file.stem}-{name}-baseline-seed{seed}.csv'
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
