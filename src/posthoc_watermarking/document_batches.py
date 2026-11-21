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

import copy
import hashlib
import io
import json
import os
import sqlite3
from contextlib import closing, redirect_stdout
from pathlib import Path
from statistics import fmean, median, stdev
from tempfile import TemporaryDirectory

import click

from .detection import (
    complete_detection_statistics, detection_statistics_from_report, render_detection,
    restore_detection_statistics,
)

type DocumentId = str | int


def confirm_overwrite(message: str, yes: bool) -> None:
    if not yes:
        click.confirm(message, default=False, abort=True, err=True)


def read_documents(source: Path) -> list[tuple[DocumentId, str]]:
    if source.is_dir():
        documents = []
        for path in sorted(source.rglob('*')):
            if path.is_file() and path.suffix.lower() == '.txt':
                with path.open(encoding='utf-8-sig', newline='') as stream:
                    documents.append((path.relative_to(source).as_posix(), stream.read()))
        return documents
    if source.suffix.lower() != '.jsonl':
        raise click.ClickException('Input must be a directory of text files or a JSONL file.')
    documents = []
    seen = set()
    with source.open(encoding='utf-8-sig') as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except ValueError as exc:
                raise click.ClickException(f'JSONL line {line_number}: {exc}') from exc
            if (not isinstance(record, dict) or set(record) != {'id', 'text'}
                    or type(record['id']) not in (str, int) or not isinstance(record['text'], str)):
                raise click.ClickException(
                    f'JSONL line {line_number} must contain id (string or integer) and text (string).'
                )
            token = json.dumps(record['id'])
            if token in seen:
                raise click.ClickException(f'Duplicate input ID on JSONL line {line_number}: {token}')
            seen.add(token)
            documents.append((record['id'], record['text']))
    return documents


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with click.open_file(path.absolute(), 'w', encoding='utf-8', atomic=True) as stream:
        stream.write(text)


def result_line(key: DocumentId, text: str, statistics: dict | None, operation: str) -> str:
    record = {'id': key, 'text': text} if operation == 'embed' else {'id': key, **statistics}
    return json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n'


def remove_checkpoint(state: Path) -> None:
    for suffix in ('-journal', '-wal', '-shm', ''):
        Path(str(state) + suffix).unlink(missing_ok=True)


def report_statistic_table(rows: list[dict], fields: tuple[tuple[str, str], ...]) -> None:
    click.echo('Per-document statistics (each document has equal weight)')
    click.echo(f'{'Statistic':<16} {'Mean':>12} {'SD':>12} {'Median':>12} {'Min':>12} {'Max':>12}')
    for field, label in fields:
        values = [row[field] for row in rows if row.get(field) is not None]
        if not values:
            continue
        sd = f'{stdev(values):.6g}' if len(values) > 1 else 'n/a'
        click.echo(f'{label:<16} {fmean(values):>12.6g} {sd:>12} {median(values):>12.6g} '
                   f'{min(values):>12.6g} {max(values):>12.6g}')


def report_detection_summary(statistics: list[dict | None], method: str, alpha: float,
                             title: str = 'Detection summary', two_sided: bool = True) -> None:
    scored = [item for item in statistics if item is not None and item['count'] > 0]
    tested = [item for item in scored if item['p_value'] is not None]
    rejected = sum(item['rejected'] for item in tested)
    click.echo(f'\n{title}')
    click.echo(f'Method = {method}, alpha = {alpha}')
    if two_sided:
        click.echo('Test alternative = two-sided')
    click.echo(f'Documents processed = {len(statistics)}')
    click.echo(f'Documents with scores = {len(scored)}')
    click.echo(f'Documents with estimable tests = {len(tested)}')
    click.echo(f'Documents without an estimable test = {len(statistics) - len(tested)}')
    unit = 'sentence' if method == 'ordinary' else 'pair'
    if scored:
        unit = scored[0].get('score_unit', unit)
    click.echo(f'Total scored {unit} count = {sum(item['count'] for item in scored)}')
    rate = f'{rejected / len(tested):.1%}' if tested else 'n/a'
    click.echo(f'Null hypotheses rejected = {rejected}/{len(tested)} ({rate})')
    click.echo(f'Null hypotheses not rejected = {len(tested) - rejected}')
    if scored:
        report_statistic_table(scored, (('mean_score', 'Mean score'), ('z_score', 'Z-score'), ('p_value', 'P-value')))


def restore_embedding_statistics(saved: str | None, report: str, options: dict) -> dict:
    if saved is not None:
        return json.loads(saved)
    # Older interrupted runs saved only the rendered embedding report.
    fields = dict(line.split(' = ', 1) for line in report.splitlines() if ' = ' in line)
    p_value = float(fields['Two-sided p-value']) if 'Two-sided p-value' in fields else None
    paired = {
        'mean_delta': None, 'd_z': float(fields['Standardized paired effect (d_z)'])
        if 'Standardized paired effect (d_z)' in fields else None,
        'p_value': p_value, 'rejected': fields.get('Reject equal mean scores') == 'yes'
        if p_value is not None else None,
    }
    statistics = {
        'blind_detection': restore_detection_statistics(None, report, options),
        'paired_comparison': paired, 'original_mean': None, 'rewritten_mean': None,
        'unpaired_sentence_copied': 'The final unpaired sentence was copied unchanged.' in report,
    }
    for line in report.splitlines():
        if line.startswith(('Sentence / ordinary', 'Contrast pair / contrastive')):
            values = line.split()[-8:]
            statistics['original_mean'] = float(values[1])
            statistics['rewritten_mean'] = float(values[3])
            paired['mean_delta'] = float(values[5])
    return statistics


def report_embedding_summary(statistics: list[dict], method: str, alpha: float,
                             two_sided: bool = True) -> None:
    click.echo('\nEmbedding summary')
    click.echo(f'Documents processed = {len(statistics)}')
    click.echo(f'Documents with an unpaired sentence copied = '
               f'{sum(item['unpaired_sentence_copied'] for item in statistics)}')
    paired = [item['paired_comparison'] for item in statistics if item['paired_comparison'] is not None]
    tested = [item for item in paired if item['p_value'] is not None]
    rejected = sum(item['rejected'] for item in tested)
    dependent = any(item['blind_detection'].get('lsh', False) for item in statistics)
    if dependent:
        click.echo('\nPaired improvement summary (descriptive; dependent LSH scores)')
    else:
        click.echo(f'\nPaired improvement summary (two-sided t-test, alpha = {alpha})')
    click.echo(f'Documents with estimable tests = {len(tested)}')
    click.echo(f'Documents without an estimable test = {len(statistics) - len(tested)}')
    rate = f'{rejected / len(tested):.1%}' if tested else 'n/a'
    click.echo(f'Null hypotheses rejected = {rejected}/{len(tested)} ({rate})')
    click.echo(f'Null hypotheses not rejected = {len(tested) - rejected}')
    rows = [{**item, **(item['paired_comparison'] or {})} for item in statistics]
    if any(row.get('original_mean') is not None for row in rows):
        report_statistic_table(rows, (('original_mean', 'Original mean'), ('rewritten_mean', 'Rewrite mean'),
                                      ('mean_delta', 'Mean delta'), ('d_z', 'Paired effect'),
                                      ('p_value', 'Paired p-value')))
    report_detection_summary([item['blind_detection'] for item in statistics], method, alpha,
                             title='Blind detection summary', two_sided=two_sided)


def run_collection(command: click.Command, source: Path, output: Path, options: dict) -> None:
    options = options.copy()
    yes = options.pop('yes', False)
    source, output = source.resolve(), output.resolve()
    directory = source.is_dir()
    if source == output or (directory and output.is_relative_to(source)):
        raise click.ClickException('Output must be separate from the input and outside its directory.')
    if directory and output.exists() and not output.is_dir():
        raise click.ClickException('Directory input requires an output directory.')
    if not directory and (output.suffix.lower() != '.jsonl' or output.is_dir()):
        raise click.ClickException('JSONL input requires an output JSONL file.')
    documents = read_documents(source)
    if not documents:
        raise click.ClickException('No input documents found.')

    targets = [output / key for key, _ in documents] if directory else [output]
    inputs = {source / key for key, _ in documents} if directory else {source}
    key_file = options.get('api_key_file')
    if key_file is not None:
        inputs.add(key_file.resolve())
    for target in targets:
        if directory and not target.resolve().is_relative_to(output):
            raise click.ClickException(f'Output path escapes the output directory: {target}')
        if target.resolve() in inputs:
            raise click.ClickException('Output must be distinct from input and API key files.')

    operation = command.name
    state = output / f'.~{operation}-batch.sqlite3' if directory else output.with_name(
        f'.~{output.name}.{operation}-batch.sqlite3'
    )
    # Bind checkpoints to content and semantic options, never to credentials.
    settings = {key: value for key, value in options.items()
                if key not in {'api_key_file', 'n_jobs', 'no_batch'}}
    if not settings.get('lsh'):
        for key in ('lsh', 'lsh_bits', 'lsh_margin'):
            settings.pop(key, None)
    if settings.get('max_candidate_sets') == 1:
        settings.pop('max_candidate_sets')
    settings['endpoint'] = settings.get('endpoint') or os.environ.get('OPENAI_BASE_URL')
    signature = json.dumps({
        'version': 1, 'operation': operation, 'source': str(source), 'output': str(output),
        'settings': settings,
        'documents': [(key, hashlib.sha256(text.encode()).hexdigest()) for key, text in documents],
    }, sort_keys=True)
    state.parent.mkdir(parents=True, exist_ok=True)

    with closing(sqlite3.connect(state, timeout=0)) as db:
        # Hold the file lock across commits: two processes must not run the same batch.
        db.execute('PRAGMA locking_mode=EXCLUSIVE')
        db.execute('CREATE TABLE IF NOT EXISTS metadata (signature TEXT NOT NULL)')
        db.execute('CREATE TABLE IF NOT EXISTS results (id TEXT PRIMARY KEY, text TEXT NOT NULL, report TEXT NOT NULL)')
        if 'statistics' not in {row[1] for row in db.execute('PRAGMA table_info(results)')}:
            db.execute('ALTER TABLE results ADD COLUMN statistics TEXT')
        saved = db.execute('SELECT signature FROM metadata').fetchone()
        if saved and saved[0] != signature:
            confirm_overwrite('Input or settings changed. Restart this batch and overwrite its outputs?', yes)
            db.execute('DELETE FROM results')
            db.execute('DELETE FROM metadata')
            saved = None
            restarting = True
        else:
            restarting = False
        existing = sum(target.exists() for target in targets)
        if existing and not restarting:
            confirm_overwrite(f'Overwrite {existing} existing output file(s) at {output}?', yes)
        if not saved:
            db.execute('INSERT INTO metadata VALUES (?)', (signature,))
            db.commit()

        def target_for(key: str) -> Path:
            target = output / key
            if not target.resolve().is_relative_to(output):
                raise click.ClickException(f'Output path escapes the output directory: {target}')
            return target

        # Recover a crash between committing a document and exporting its result.
        if directory:
            for token, text, report, saved in db.execute('SELECT id, text, report, statistics FROM results'):
                if operation == 'detect':
                    statistics = restore_detection_statistics(saved, report, options)
                    report = f'ID = {json.dumps(json.loads(token), ensure_ascii=False)}\n{render_detection(statistics)}'
                atomic_text(target_for(json.loads(token)), text if operation == 'embed' else report)
        else:
            with click.open_file(output.absolute(), 'w', encoding='utf-8', atomic=True) as stream:
                for key, _ in documents:
                    row = db.execute('SELECT text, report, statistics FROM results WHERE id = ?',
                                     (json.dumps(key),)).fetchone()
                    if row:
                        statistics = restore_detection_statistics(row[2], row[1],
                                                                  options) if operation == 'detect' else None
                        stream.write(result_line(key, row[0], statistics, operation))

        done = {row[0] for row in db.execute('SELECT id FROM results')}
        click.echo(f'{len(done)}/{len(documents)} documents already completed. Checkpoint: {state}', err=True)
        with TemporaryDirectory(prefix='watermark-batch-') as temporary:
            input_file = Path(temporary) / 'input.txt'
            rewritten = Path(temporary) / 'rewritten.txt'
            for index, (key, text) in enumerate(documents, start=1):
                if json.dumps(key) in done:
                    continue
                click.echo(f'Processing {key} ({index}/{len(documents)})', err=True)
                report = io.StringIO()
                input_file.write_bytes(text.encode('utf-8'))
                kwargs = {**options, 'input_file': input_file, 'yes': True}
                if operation == 'embed':
                    kwargs['output_file'] = rewritten
                else:
                    kwargs['render'] = False
                try:
                    if operation == 'embed':
                        with redirect_stdout(report):
                            statistics = command.callback(**kwargs)
                    else:
                        statistics = command.callback(**kwargs)
                except click.ClickException as exc:
                    raise click.ClickException(f'Document {key}: {exc.format_message()}') from exc
                result = rewritten.read_bytes().decode('utf-8') if operation == 'embed' else text
                if operation == 'detect':
                    statistics = complete_detection_statistics(statistics, options)
                report_text = f'ID = {json.dumps(key, ensure_ascii=False)}\n{report.getvalue()}' if operation == 'embed' else ''
                db.execute('INSERT INTO results (id, text, report, statistics) VALUES (?, ?, ?, ?)',
                           (json.dumps(key), result, report_text,
                            json.dumps(statistics) if statistics is not None else None))
                db.commit()
                if directory:
                    if operation == 'detect':
                        report_text = f'ID = {json.dumps(key, ensure_ascii=False)}\n{render_detection(statistics)}'
                    atomic_text(target_for(key), result if operation == 'embed' else report_text)
                else:
                    with output.open('a', encoding='utf-8', newline='') as stream:
                        stream.write(result_line(key, result, statistics, operation))
                        stream.flush()
                        os.fsync(stream.fileno())
                if operation == 'detect':
                    report_text = f'ID = {json.dumps(key, ensure_ascii=False)}\n{render_detection(statistics)}'
                click.echo(f'\n{report_text}')
        if operation == 'detect':
            statistics = [restore_detection_statistics(saved, report, options)
                          for saved, report in db.execute('SELECT statistics, report FROM results')]
            report_detection_summary(statistics, options['method'], options['alpha'],
                                     two_sided=options.get('two_sided', True))
        else:
            statistics = [restore_embedding_statistics(saved, report, options)
                          for saved, report in db.execute('SELECT statistics, report FROM results')]
            report_embedding_summary(statistics, options['method'], options['alpha'],
                                     two_sided=options.get('two_sided', True))
    remove_checkpoint(state)
    click.echo(f'Completed {len(documents)} documents. Output: {output}', err=True)


def register_many_commands(group: click.Group, embed: click.Command, detect: click.Command) -> None:
    for command in (embed, detect):
        def callback(input_path, output, _command=command, **options):
            try:
                run_collection(_command, input_path, output, options)
            except (OSError, UnicodeError, sqlite3.Error) as exc:
                raise click.ClickException(str(exc)) from exc

        parameters = [
            click.Argument(['input_path'], type=click.Path(exists=True, path_type=Path)),
            click.Argument(['output'], type=click.Path(path_type=Path)),
            *(copy.copy(param) for param in command.params if param.name not in {'input_file', 'output_file'}),
        ]
        group.add_command(click.Command(
            f'{command.name}-many', callback=callback, params=parameters,
            help=f'{command.name.title()} a directory of .txt files or JSONL file.',
        ))
