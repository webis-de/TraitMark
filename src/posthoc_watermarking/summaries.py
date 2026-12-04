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

"""Human-readable summaries of embedding and detection results across documents."""

import csv
import json
from pathlib import Path
from statistics import fmean, median, stdev

import click

from .detection import render_detection
from .documents import DocumentId


def score_unit(scoring: str) -> str:
    """Name the unit that one score observation refers to."""

    return 'sentence' if scoring in ('ordinary', 'semfield') else 'pair'


def report_statistic_table(rows: list[dict], fields: tuple[tuple[str, str], ...] | list[tuple[str, str]]) -> None:
    """Print mean, SD, median, min and max of selected fields, one row per field."""

    click.echo('Per-document statistics (each document has equal weight)')
    click.echo(f'{'Statistic':<16} {'Mean':>12} {'SD':>12} {'Median':>12} {'Min':>12} {'Max':>12}')
    for field, label in fields:
        values = [row[field] for row in rows if row.get(field) is not None]
        if not values:
            continue

        sd = f'{stdev(values):.6g}' if len(values) > 1 else 'n/a'
        click.echo(f'{label:<16} {fmean(values):>12.6g} {sd:>12} {median(values):>12.6g} '
                   f'{min(values):>12.6g} {max(values):>12.6g}')


def report_rejections(rejected: int, tested: int) -> None:
    """Print how many of the estimable tests rejected the null hypothesis."""

    rate = f'{rejected / tested:.1%}' if tested else 'n/a'
    click.echo(f'Null hypotheses rejected = {rejected}/{tested} ({rate})')
    click.echo(f'Null hypotheses not rejected = {tested - rejected}')


def report_detection_summary(statistics: list[dict | None], scoring: str, alpha: float,
                             title: str = 'Detection summary', one_sided: bool = False) -> None:
    """Summarize per-document detection results."""

    scored = [item for item in statistics if item is not None and item['count'] > 0]
    tested = [item for item in scored if item['p_value'] is not None]
    rejected = sum(item['rejected'] for item in tested)

    click.echo(f'\n{title}')
    click.echo(f'Scoring = {scoring}, alpha = {alpha}')
    if one_sided:
        click.echo('Test alternative = one-sided')
    click.echo(f'Documents processed = {len(statistics)}')
    click.echo(f'Documents with scores = {len(scored)}')
    click.echo(f'Documents with estimable tests = {len(tested)}')
    click.echo(f'Documents without an estimable test = {len(statistics) - len(tested)}')
    unit = scored[0].get('score_unit', score_unit(scoring)) if scored else score_unit(scoring)
    click.echo(f'Total scored {unit} count = {sum(item['count'] for item in scored)}')
    report_rejections(rejected, len(tested))

    if scored:
        fields = [('mean_score', 'Mean score'), ('z_score', 'Z-score')]
        if not one_sided:
            # Two-sided detection embeds in either direction, so |Z| is the meaningful strength.
            scored = [{**item, 'abs_z_score': abs(item['z_score']) if item.get('z_score') is not None else None}
                      for item in scored]
            fields.append(('abs_z_score', 'Absolute z-score'))
        fields.append(('p_value', 'P-value'))
        report_statistic_table(scored, fields)


def report_embedding_summary(statistics: list[dict], scoring: str, alpha: float, one_sided: bool = False) -> None:
    """Summarize per-document embedding results, including blind detection."""

    click.echo('\nEmbedding summary')
    click.echo(f'Documents processed = {len(statistics)}')
    click.echo(f'Documents with an unpaired sentence copied = '
               f'{sum(item['unpaired_sentence_copied'] for item in statistics)}')

    # Paired t-tests assume independent scores, which seeded keys and overlapping pairs violate.
    dependent = any(item['blind_detection'].get('seeding', 'positional') != 'positional' or
                    (scoring == 'contrastive' and item['blind_detection'].get('score_unit') == 'adjacent pair')
                    for item in statistics)
    if not dependent:
        paired = [item['paired_comparison'] for item in statistics if item['paired_comparison'] is not None]
        tested = [item for item in paired if item['p_value'] is not None]
        click.echo(f'\nPaired improvement summary (two-sided t-test, alpha = {alpha})')
        click.echo(f'Documents with estimable tests = {len(tested)}')
        click.echo(f'Documents without an estimable test = {len(statistics) - len(tested)}')
        report_rejections(sum(item['rejected'] for item in tested), len(tested))
        rows = [{**item, **(item['paired_comparison'] or {})} for item in statistics]
        if any(row.get('original_mean') is not None for row in rows):
            report_statistic_table(rows, (('original_mean', 'Original mean'), ('rewritten_mean', 'Rewrite mean'),
                                          ('mean_delta', 'Mean delta'), ('d_z', 'Paired effect'),
                                          ('p_value', 'Paired p-value')))

    report_detection_summary([item['blind_detection'] for item in statistics], scoring, alpha,
                             title='Blind detection summary', one_sided=one_sided)


def report_semstamp_summary(statistics: list[dict], operation: str, alpha: float) -> None:
    """Summarize SemStamp results, including how often no green candidate existed."""

    if operation == 'embed':
        measured = [item for item in statistics if item.get('no_green_candidate_count') is not None]
        missing = sum(item['no_green_candidate_count'] for item in measured)
        positions = sum(item['candidate_position_count'] for item in measured)
        rate = f'{missing / positions:.1%}' if positions else 'n/a'
        click.echo(f'Positions without a green paraphrase = {missing}/{positions} ({rate})')
        if len(measured) != len(statistics):
            click.echo(f'Documents without candidate availability counts = {len(statistics) - len(measured)}')
        statistics = [item['blind_detection'] for item in statistics]
    report_detection_summary(statistics, 'semstamp', alpha, one_sided=True)


def report_collection_summary(statistics: list[dict], operation: str, options: dict) -> None:
    """Print the final summary of an ``embed-many`` or ``detect-many`` run."""

    scoring = options['scoring']
    if scoring == 'semstamp':
        report_semstamp_summary(statistics, operation, options['alpha'])
        return

    one_sided = options.get('one_sided', False)
    if operation == 'detect':
        report_detection_summary(statistics, scoring, options['alpha'], one_sided=one_sided)
        return

    report_embedding_summary(statistics, scoring, options['alpha'], one_sided=one_sided)
    skipped = sum(item.get('boundary_skipped', 0) for item in statistics)
    click.echo(f'Candidates skipped to preserve sentence boundaries = {skipped}')
    if scoring != 'semfield' and options.get('seeding') == 'lsh':
        fallbacks = sum(item.get('lsh_margin_fallbacks', 0) for item in statistics)
        click.echo(f'Original sentences retained because of the LSH margin = {fallbacks}')


def render_document_detection(key: DocumentId, statistics: dict) -> str:
    """Format the detection report of one collection document."""

    if statistics.get('scoring') == 'semstamp':
        from .semstamp import render
        report = render(statistics)
    else:
        report = render_detection(statistics)
    return f'ID = {json.dumps(key, ensure_ascii=False)}\n{report}'


DETECTION_CSV_COLUMNS = frozenset({'scoring', 'alpha', 'two_sided', 'count', 'mean_score', 'z_score', 'p_value',
                                   'rejected'})


def parse_boolean(value: str) -> bool:
    """Parse the ``True``/``False`` strings written by the CSV export."""

    if value.lower() not in ('true', 'false'):
        raise ValueError('expected True or False')
    return value.lower() == 'true'


def read_detection_csv(input_file: Path) -> tuple[list[dict], tuple[str, float, bool]]:
    """Read per-document results from a ``detect-many`` CSV.

    Returns the rows and the shared ``(scoring, alpha, two_sided)`` settings. All rows
    must share these settings, since a summary across different tests is meaningless.
    """

    rows = []
    settings = None
    try:
        with input_file.open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames is None or not DETECTION_CSV_COLUMNS.issubset(reader.fieldnames):
                raise click.ClickException('Input is not a supported CSV: required columns are missing.')

            for line, row in enumerate(reader, start=2):
                try:
                    int(row['count'])  # Report a malformed count before any settings mismatch.
                    current = (row['scoring'], float(row['alpha']), parse_boolean(row['two_sided']),
                               row.get('score_unit') or '')
                    if settings is not None and current != settings:
                        raise ValueError('mixed scoring, alpha, test direction or score units')
                    settings = current
                    rows.append(detection_csv_row(row, current))
                except (TypeError, ValueError, KeyError) as exc:
                    raise click.ClickException(f'Invalid CSV row {line}: {exc}') from exc

    except (OSError, UnicodeError, csv.Error) as exc:
        raise click.ClickException(str(exc)) from exc
    if settings is None:
        raise click.ClickException('Input CSV contains no detection results.')

    scoring, alpha, two_sided, _ = settings
    return rows, (scoring, alpha, two_sided)


def detection_csv_row(row: dict, settings: tuple) -> dict:
    """Convert one CSV row into the statistics consumed by the summary."""

    scoring, _, _, unit = settings
    item = {'count': int(row['count']), 'score_unit': unit or score_unit(scoring)}
    for field in ('mean_score', 'z_score', 'p_value'):
        item[field] = float(row[field]) if row[field] else None
    item['rejected'] = parse_boolean(row['rejected']) if item['p_value'] is not None else None
    return item


def summarize_detection_csv(input_file: Path) -> None:
    """Print the collection summary stored in a ``detect-many`` CSV."""

    rows, (scoring, alpha, two_sided) = read_detection_csv(input_file)
    report_detection_summary(rows, scoring, alpha, one_sided=not two_sided)
