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

import json
import math
from statistics import fmean, stdev

from .lsh import metadata as lsh_metadata


def detection_statistics(scores: list[float], null_sd: float, method: str, seed: int, alpha: float,
                         unpaired: bool = False, one_sided: bool = False) -> dict:
    count = len(scores)
    null_mean_sd = null_sd / math.sqrt(count) if count else None
    z_score = fmean(scores) / null_mean_sd if null_mean_sd else None
    p_value = (math.erfc(abs(z_score) / math.sqrt(2)) if not one_sided
               else .5 * math.erfc(z_score / math.sqrt(2))) if z_score is not None else None
    return {
        'method': method, 'seed': seed, 'alpha': alpha, 'two_sided': not one_sided,
        'score_unit': 'sentence' if method == 'ordinary' else 'pair', 'count': count,
        'mean_score': fmean(scores) if scores else None,
        'score_sd': stdev(scores) if count > 1 else None,
        'null_mean': 0., 'null_sd': null_sd if count else None, 'null_mean_sd': null_mean_sd,
        'z_score': z_score, 'p_value': p_value,
        'rejected': p_value <= alpha if p_value is not None else None,
        'unpaired_sentence_excluded': unpaired,
    }


def render_detection(statistics: dict) -> str:
    skipped = statistics.get('unavailable_score_count', 0)
    unavailable = f'Unavailable embeddings left {skipped} {statistics['score_unit']} score(s) uncounted.'
    if not statistics['count']:
        if skipped:
            return f'{unavailable}\n'
        return 'No complete sentence pairs to score.\n'
    sample_sd = f'{statistics['score_sd']:.6f}' if statistics['score_sd'] is not None else 'n/a'
    null_sd = f'{statistics['null_mean_sd']:.6f}' if statistics['null_mean_sd'] is not None else 'n/a'
    lines = [
        f'Method = {statistics['method']}, seed = {statistics['seed']}',
        f'Scored {statistics['score_unit']} count = {statistics['count']}',
        f'Mean score = {statistics['mean_score']:.6f}',
        f'Sample score SD = {sample_sd}',
        'Null mean score = 0', f'Null SD of the mean = {null_sd}',
        f'Alpha = {statistics['alpha']}',
    ]
    if statistics.get('lsh', False):
        lines.insert(1, f'Seed synchronization = LSH ({statistics['lsh_bits']} bits, '
                        f'margin = {statistics['lsh_margin']:g})')
    alternative = 'Two-sided' if statistics.get('two_sided', True) else 'One-sided'
    if statistics['p_value'] is not None:
        lines.extend([
            f'Z-score = {statistics['z_score']:+.6f}',
            f'{alternative} p-value (normal approximation) = {statistics['p_value']:.6g}',
            f'Reject the null hypothesis = {'yes' if statistics['rejected'] else 'no'}',
        ])
    else:
        lines.append('Z-score and p-value are unavailable with zero null variance.')
    if statistics['unpaired_sentence_excluded']:
        lines.append('The final unpaired sentence was excluded from detection.')
    if skipped:
        lines.append(unavailable)
    return '\n'.join(lines) + '\n'


def detection_statistics_from_report(report: str) -> dict | None:
    '''Read legacy checkpoint reports that lack structured statistics.'''
    fields = dict(line.split(' = ', 1) for line in report.splitlines() if ' = ' in line)
    count = fields.get('Scored sentence count', fields.get('Scored pair count'))
    if count is None:
        return None

    statistics = {'count': int(count), 'mean_score': float(fields['Mean score'])}
    two_sided = 'Two-sided p-value (normal approximation)' in fields
    statistics['two_sided'] = two_sided
    alternative = 'Two-sided' if two_sided else 'One-sided'
    for field, label in (('score_sd', 'Sample score SD'), ('null_mean_sd', 'Null SD of the mean'),
                         ('z_score', 'Z-score'), ('p_value', f'{alternative} p-value (normal approximation)')):
        statistics[field] = float(fields[label]) if fields.get(label, 'n/a') != 'n/a' else None

    statistics['rejected'] = (fields['Reject the null hypothesis'] == 'yes'
                              if 'Reject the null hypothesis' in fields else None)
    statistics['unpaired_sentence_excluded'] = 'The final unpaired sentence was excluded from detection.' in report

    if 'Method' in fields:
        method, _, seed = fields['Method'].partition(', seed = ')
        statistics['method'] = method
        if seed:
            statistics['seed'] = int(seed)

    if 'Alpha' in fields:
        statistics['alpha'] = float(fields['Alpha'])
    return statistics


def complete_detection_statistics(values: dict | None, options: dict) -> dict:
    statistics = detection_statistics([], 0., options['method'], options['seed'], options['alpha'],
                                      one_sided=options.get('one_sided', False))
    statistics.update(values or {})
    statistics['score_unit'] = ('transition' if statistics['method'] == 'semstamp' else
                                'sentence' if statistics['method'] == 'ordinary' else 'pair')
    if statistics.get('lsh', options.get('lsh', False)):
        statistics.update(lsh_metadata(
            statistics.get('lsh_bits', options.get('lsh_bits', 3)),
            statistics.get('lsh_margin', options.get('lsh_margin', .02)), statistics['method']))

    if statistics['null_sd'] is None and statistics['null_mean_sd'] is not None and statistics['count']:
        statistics['null_sd'] = statistics['null_mean_sd'] * math.sqrt(statistics['count'])

    for field in ('embedding_model', 'dimensions', 'language'):
        statistics[field] = options.get(field)

    return statistics


def restore_detection_statistics(saved: str | None, report: str, options: dict) -> dict:
    '''Fill fields missing from older checkpoints while retaining full-precision saved statistics.'''
    statistics = detection_statistics_from_report(report) or {}
    statistics.update(json.loads(saved) if saved is not None else {})
    return complete_detection_statistics(statistics, options)
