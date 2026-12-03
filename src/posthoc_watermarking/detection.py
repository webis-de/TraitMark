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

import math
from statistics import fmean, stdev
from typing import NamedTuple

import numpy as np

from .numba_kernels import fourier_sign_hits
from .seeding import seeding_metadata
from .scoring import Vector


class PreparedDetection(NamedTuple):
    """Detection embeddings and the sentence layout used to request them."""

    vectors: list[Vector | None]
    sentence_count: int
    unpaired: bool


def random_key_p_value(hits: int, resamples: int) -> float:
    """Calculate a plus-one random-key Monte Carlo p-value."""

    return (1 + hits) / (1 + resamples)


def fourier_sign_flip_hits(coordinate_contributions, resamples, one_sided=False):
    """Count null scores at least as extreme as the observed Fourier score."""

    contributions = np.asarray(coordinate_contributions, dtype=np.float64).ravel()
    rng = np.random.default_rng()
    packed_width = (len(contributions) + 7) // 8
    block_size = max(1, (1 << 20) // max(1, packed_width))
    hits = 0
    for offset in range(0, resamples, block_size):
        count = min(block_size, resamples - offset)
        packed_signs = rng.integers(0, 256, size=(count, packed_width), dtype=np.uint8)
        hits += fourier_sign_hits(contributions, packed_signs, one_sided)
    return hits


def detection_statistics(scores: list[float], null_sd: float, scoring: str, seed: int, alpha: float,
                         unpaired: bool = False, one_sided: bool = False) -> dict:
    """Calculate blind detection statistics from watermark scores."""

    count = len(scores)
    null_mean_sd = null_sd / math.sqrt(count) if count else None
    z_score = fmean(scores) / null_mean_sd if null_mean_sd else None
    p_value = (math.erfc(abs(z_score) / math.sqrt(2)) if not one_sided
               else .5 * math.erfc(z_score / math.sqrt(2))) if z_score is not None else None
    statistics = {
        'scoring': scoring, 'seed': seed, 'alpha': alpha, 'two_sided': not one_sided,
        'score_unit': 'sentence' if scoring in ('ordinary', 'semfield') else 'pair', 'count': count,
        'mean_score': fmean(scores) if scores else None,
        'score_sd': stdev(scores) if count > 1 else None,
        'null_mean': 0., 'null_sd': null_sd if count else None, 'null_mean_sd': null_mean_sd,
        'z_score': z_score, 'p_value': p_value,
        'rejected': p_value <= alpha if p_value is not None else None,
        'unpaired_sentence_excluded': unpaired,
    }
    if scoring == 'semfield':
        statistics.update(seeding='shared', null_variance_mode='shared-gaussian-key', null_sd_is_effective=True)
    return statistics


def render_detection(statistics: dict) -> str:
    """Format detection statistics for display."""

    skipped = statistics.get('unavailable_score_count', 0)
    unavailable = f'Unavailable embeddings left {skipped} {statistics['score_unit']} score(s) uncounted.'
    if not statistics['count']:
        if skipped:
            return f'{unavailable}\n'
        if statistics['scoring'] == 'semfield':
            return 'No sentences to score.\n'
        return 'No complete sentence pairs to score.\n'
    sample_sd = f'{statistics['score_sd']:.6f}' if statistics['score_sd'] is not None else 'n/a'
    null_sd = f'{statistics['null_mean_sd']:.6f}' if statistics['null_mean_sd'] is not None else 'n/a'
    lines = [
        f'Scoring = {statistics['scoring']}, seed = {statistics['seed']}',
        f'Scored {statistics['score_unit']} count = {statistics['count']}',
        f'Mean score = {statistics['mean_score']:.6f}',
        f'Sample score SD = {sample_sd}',
        'Null mean score = 0', f'Null SD of the mean = {null_sd}',
        f'Alpha = {statistics['alpha']}',
    ]
    if transform := statistics.get('embedding_transform'):
        lines.insert(1, f'Embedding transform = {transform}')
    seeding = statistics.get('seeding', 'lsh' if statistics.get('lsh', False) else 'positional')
    if seeding == 'lsh':
        lines.insert(1, f'Seed synchronization = LSH ({statistics['lsh_bits']} bits, '
                        f'margin = {statistics['lsh_margin']:g})')
    elif seeding == 'fourier':
        lines.insert(1, f'Seed synchronization = Fourier (bandwidth = {statistics['fourier_bandwidth']:g})')
    elif seeding == 'shared':
        lines.insert(1, 'Key vector = shared Gaussian')
    elif seeding == 'positional' and statistics['scoring'] != 'semstamp':
        label = 'positional (aligned)' if 'alignment_resamples' in statistics else 'positional'
        lines.insert(1, f'Seed synchronization = {label}')
    alternative = 'Two-sided' if statistics.get('two_sided', True) else 'One-sided'
    aligned = 'alignment_resamples' in statistics
    if aligned:
        lines.extend([
            f'Alignment gaps = {statistics["alignment_gaps"]}',
            f'Penalized alignment score = {statistics["alignment_score"]:.6g}',
            f'Random comparison keys = {statistics["alignment_resamples"]}',
        ])
        if 'alignment_gap_cost' in statistics:
            lines.append(f'Gap cost = {statistics["alignment_gap_cost"]:.6g}')
        for field, label in (('alignment_fixed_p_value', 'Fixed path'), ('alignment_search_p_value', 'Edit search')):
            if (p_value := statistics.get(field)) is not None:
                lines.append(f'{label} p-value before weighting = {p_value:.6g}')
        if (z_score := statistics.get('alignment_fixed_z_score')) is not None:
            lines.append(f'Fixed path z-score = {z_score:+.6f}')
    if statistics['p_value'] is not None:
        calibration = 'random-key calibration' if aligned or statistics.get('fourier_resamples') else 'normal approximation'
        if statistics['scoring'] == 'semfield':
            calibration = 'Gaussian random-key null'
        if 'alignment_fixed_p_value' in statistics:
            calibration = 'weighted random-key calibration'
        z_label = 'Z-score of selected alignment' if aligned else 'Z-score'
        if statistics.get('fourier_resamples'):
            if statistics.get('fourier_mc_method') == 'sign':
                calibration = 'Fourier sign calibration'
                lines.append(f'Random sign patterns = {statistics["fourier_resamples"]}')
            else:
                calibration = 'Fourier key calibration'
                lines.append(f'Random comparison keys = {statistics["fourier_resamples"]}')
            z_label = 'Approximate Z-score'
        lines.extend([
            f'{z_label} = {statistics['z_score']:+.6f}' if statistics['z_score'] is not None else f'{z_label} = unavailable',
            f'{alternative} p-value ({calibration}) = {statistics['p_value']:.6g}',
            f'Reject the null hypothesis = {'yes' if statistics['rejected'] else 'no'}',
        ])
    else:
        lines.append('Z-score and p-value are unavailable with zero null variance.')
    if statistics['unpaired_sentence_excluded']:
        lines.append('The final unpaired sentence was excluded from detection.')
    if skipped:
        lines.append(unavailable)
    return '\n'.join(lines) + '\n'


def complete_detection_statistics(values: dict | None, options: dict) -> dict:
    """Fill in detection metadata for collection output."""

    statistics = detection_statistics([], 0., options['scoring'], options['seed'], options['alpha'],
                                      one_sided=options.get('one_sided', False))
    statistics.update(values or {})
    seeding = ('positional' if statistics['scoring'] == 'semstamp' else
               statistics.get('seeding', options.get('seeding', 'positional')))
    statistics['score_unit'] = ('transition' if statistics['scoring'] == 'semstamp' else
                                'sentence' if statistics['scoring'] in ('ordinary', 'semfield') else 'pair')
    if statistics['scoring'] == 'contrastive' and (
            seeding != 'positional' or options.get('pairing') == 'overlapping'):
        statistics.update(score_unit='adjacent pair')
    if statistics['scoring'] != 'semfield':
        statistics.update(seeding_metadata(
            seeding, lsh_bits=statistics.get('lsh_bits', options.get('lsh_bits', 2)),
            lsh_margin=statistics.get('lsh_margin', options.get('lsh_margin', .01)),
            fourier_bandwidth=statistics.get('fourier_bandwidth', options.get('fourier_bandwidth', .5)),
        ))

    for field in ('embedding_model', 'dimensions', 'language'):
        statistics[field] = options.get(field)

    if transform := options.get('embedding_transform'):
        statistics.update(transform.metadata())

    return statistics
