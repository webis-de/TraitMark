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

"""Detection statistics, Monte Carlo p-values, and their text rendering.

Detection is blind: it only needs the key and the observed embeddings. The mean score is
compared to a zero-mean null with known SD, which yields a z-score and a normal p-value.
Searches that select among many alignments or derived keys replace this p-value with a
random-key Monte Carlo rank (see :mod:`.alignment` and :mod:`.seeding`).
"""

import math
from statistics import fmean, stdev
from typing import NamedTuple

import numpy as np

from .numba_kernels import fourier_sign_hits
from .seeding import seeding_metadata
from .scoring import Vector

# Upper bound on packed random sign bytes drawn per Monte Carlo block (1 MiB).
_MAX_BLOCK_BYTES = 1 << 20


class PreparedDetection(NamedTuple):
    """Detection embeddings and the sentence layout used to request them."""

    vectors: list[Vector | None]
    sentence_count: int
    unpaired: bool


def random_key_p_value(hits: int, resamples: int) -> float:
    """Calculate a plus-one random-key Monte Carlo p-value.

    Counting the observed key as one of the samples keeps the p-value valid (never zero).
    """

    return (1 + hits) / (1 + resamples)


def fourier_sign_flip_hits(coordinate_contributions, resamples, one_sided=False):
    """Count null scores at least as extreme as the observed Fourier score.

    The score sum splits into per-coordinate terms (see ``grouped_scores``). Flipping the sign
    of a key coordinate is a symmetry of the null, so each resample flips a random subset of
    terms. Signs are drawn as packed bits, eight per byte.
    """

    contributions = np.asarray(coordinate_contributions, dtype=np.float64).ravel()
    rng = np.random.default_rng()
    packed_width = (len(contributions) + 7) // 8
    block_size = max(1, _MAX_BLOCK_BYTES // max(1, packed_width))
    hits = 0
    for offset in range(0, resamples, block_size):
        count = min(block_size, resamples - offset)
        packed_signs = rng.integers(0, 256, size=(count, packed_width), dtype=np.uint8)
        hits += fourier_sign_hits(contributions, packed_signs, one_sided)
    return hits


def _normal_p_value(z_score: float, one_sided: bool) -> float:
    """Return the upper-tail (one-sided) or two-sided normal p-value of a z-score."""

    if not one_sided:
        return math.erfc(abs(z_score) / math.sqrt(2))
    return .5 * math.erfc(z_score / math.sqrt(2))


def detection_statistics(scores: list[float], null_sd: float, scoring: str, seed: int, alpha: float,
                         unpaired: bool = False, one_sided: bool = False) -> dict:
    """Calculate blind detection statistics from watermark scores."""

    count = len(scores)
    # ``null_sd`` is per observation; the mean of ``count`` observations has SD null_sd / sqrt(count).
    # Grouped scorers report an effective per-observation SD so this division stays correct.
    null_mean_sd = null_sd / math.sqrt(count) if count else None
    z_score = fmean(scores) / null_mean_sd if null_mean_sd else None
    p_value = _normal_p_value(z_score, one_sided) if z_score is not None else None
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


def _seeding_line(statistics: dict) -> str | None:
    """Describe how key vectors were derived, or return ``None`` if there is nothing to say."""

    # Older statistics only carry a boolean ``lsh`` flag.
    seeding = statistics.get('seeding', 'lsh' if statistics.get('lsh', False) else 'positional')
    if seeding == 'lsh':
        return (f'Seed synchronization = LSH ({statistics['lsh_bits']} bits, '
                f'margin = {statistics['lsh_margin']:g})')
    if seeding == 'fourier':
        return f'Seed synchronization = Fourier (bandwidth = {statistics['fourier_bandwidth']:g})'
    if seeding == 'shared':
        return 'Key vector = shared Gaussian'
    if seeding == 'positional' and statistics['scoring'] != 'semstamp':
        label = 'positional (aligned)' if 'alignment_resamples' in statistics else 'positional'
        return f'Seed synchronization = {label}'
    return None


def _alignment_lines(statistics: dict) -> list[str]:
    """Describe the alignment search behind an edit-tolerant detection."""

    lines = [
        f'Alignment gaps = {statistics["alignment_gaps"]}',
        f'Penalized alignment score = {statistics["alignment_score"]:.6g}',
        f'Random comparison keys = {statistics["alignment_resamples"]}',
    ]
    if 'alignment_gap_cost' in statistics:
        lines.append(f'Gap cost = {statistics["alignment_gap_cost"]:.6g}')
    return lines


def _calibration(statistics: dict, aligned: bool) -> tuple[str, str, list[str]]:
    """Return the p-value calibration label, the z-score label, and Monte Carlo detail lines."""

    calibration = 'random-key calibration' if aligned else 'normal approximation'
    if statistics['scoring'] == 'semfield':
        calibration = 'Gaussian random-key null'
    # A selected alignment's z-score is optimistic; its p-value comes from the random-key search.
    z_label = 'Z-score of selected alignment' if aligned else 'Z-score'
    details = []
    if statistics.get('fourier_resamples'):
        if statistics.get('fourier_mc_method') == 'sign':
            calibration = 'Fourier sign calibration'
            details.append(f'Random sign patterns = {statistics["fourier_resamples"]}')
        else:
            calibration = 'Fourier key calibration'
            details.append(f'Random comparison keys = {statistics["fourier_resamples"]}')
        # The null SD ignores the covariance of Fourier-derived keys.
        z_label = 'Approximate Z-score'
    return calibration, z_label, details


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
    # Both go right after the first line, with the seeding line before the transform line.
    if transform := statistics.get('embedding_transform'):
        lines.insert(1, f'Embedding transform = {transform}')
    if (seeding_line := _seeding_line(statistics)) is not None:
        lines.insert(1, seeding_line)
    alternative = 'Two-sided' if statistics.get('two_sided', True) else 'One-sided'
    aligned = 'alignment_resamples' in statistics
    if aligned:
        lines.extend(_alignment_lines(statistics))
    if statistics['p_value'] is not None:
        calibration, z_label, details = _calibration(statistics, aligned)
        lines.extend(details)
        z_value = f'{statistics['z_score']:+.6f}' if statistics['z_score'] is not None else 'unavailable'
        lines.extend([
            f'{z_label} = {z_value}',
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

    # Start from empty statistics so every field exists, then overlay the computed values.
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
