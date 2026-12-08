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

"""Print and collect the statistics of an embedding run.

Two analyses are reported: a paired comparison of the scores before and after rewriting, which shows how much the
rewrite strengthened the watermark, and blind detection of the rewritten text against the theoretical null
distribution, which is what a detector without the original would see. Both include power estimates (the number of
sentences needed to reach a target power), unless the scores are dependent (overlapping pairs, LSH or Fourier
seeding, or a shared key), in which case the independence assumptions of the tests do not hold.
"""

import math
from collections.abc import Callable
from statistics import fmean, stdev

import click
from scipy.stats import f, ncf, t
from statsmodels.stats.power import TTestPower, normal_sample_size_one_tail

from .detection import detection_statistics, render_detection
from .seeding import seeding_metadata
from .scoring import Selection

POWER_TARGETS = (0.80, 0.90, 0.95, 0.99)
# Beyond 2^53, consecutive integers are no longer distinguishable as floats.
MAX_EXACT_OBSERVATIONS = 2 ** 53


def report_row(
        label: str, original: list[float], rewritten: list[float], null_sd: float, delta: float
) -> None:
    """Print a row of paired score statistics."""

    original_sd = f'{stdev(original):.6f}' if len(original) > 1 else 'n/a'
    rewritten_sd = f'{stdev(rewritten):.6f}' if len(rewritten) > 1 else 'n/a'
    scaled_delta = f'{delta / null_sd:+.6f}' if null_sd else 'n/a'
    click.echo(
        f'{label:<33} {len(original):>6} {fmean(original):>13.6f} {original_sd:>12} '
        f'{fmean(rewritten):>13.6f} {rewritten_sd:>12} {delta:>13.6f} '
        f'{null_sd:>10.6f} {scaled_delta:>12}'
    )


def required_observations(analysis: TTestPower, effect: float, alpha: float, target: float) -> int | None:
    """Estimate the smallest number of observations that reaches the target power.

    Returns ``None`` if the target is out of reach.
    """

    def power_at(observations: int) -> float:
        """Calculate power for a given observation count."""

        power = analysis.power(effect, observations, alpha)
        if math.isfinite(power):
            return power
        # Squaring the t statistic gives the equivalent noncentral F test.
        df = observations - 1
        return ncf.sf(f.isf(alpha, 1, df), 1, df, effect * effect * observations)

    # Statsmodels evaluates sample sizes as floats. Search within the exact integer range:
    # double the upper bound until it reaches the target, then bisect.
    lower, upper = 1, 2
    while power_at(upper) < target and upper < MAX_EXACT_OBSERVATIONS:
        lower, upper = upper, upper * 2

    if not power_at(upper) >= target:
        return None

    while upper - lower > 1:
        middle = (lower + upper) // 2
        if power_at(middle) >= target:
            upper = middle
        else:
            lower = middle

    return upper


def report_power_table(required_count: Callable[[float], int | None], sentences_per_observation: int) -> None:
    """Print required observations at target power levels."""

    show_pairs = sentences_per_observation == 2
    header = f'{'Target power':<14} {'Required sentences':>18}'
    if show_pairs:
        header += f' {'Required pairs':>16}'
    click.echo(header)

    for target in POWER_TARGETS:
        observations = required_count(target)
        sentences = observations * sentences_per_observation if observations is not None else 'n/a'
        row = f'{target:<14.0%} {sentences:>18}'
        if show_pairs:
            row += f' {observations if observations is not None else 'n/a':>16}'
        click.echo(row)


def report_paired_power(deltas: list[float], mean_delta: float, sentences_per_observation: int, alpha: float) -> None:
    """Report power estimates for paired score differences."""

    click.echo(f'\nPaired improvement power (original vs. rewrite, two-sided t-test, alpha = {alpha})')
    if len(deltas) < 2:
        click.echo('Required sentence counts are unavailable with fewer than two score differences.')
        return

    delta_sd = stdev(deltas)
    click.echo(f'SD of paired differences = {delta_sd:.6f}')
    if delta_sd == 0:
        click.echo('Required sentence counts are unavailable with zero variance in paired differences.')
        return

    effect = mean_delta / delta_sd
    click.echo(f'Standardized paired effect (d_z) = {effect:+.6f}')
    if effect == 0:
        click.echo('A zero mean difference has no finite sample size for these power targets.')
        return

    # Power depends only on the effect's magnitude for a two-sided test.
    magnitude = abs(effect)
    analysis = TTestPower()
    report_power_table(
        lambda target: required_observations(analysis, magnitude, alpha, target),
        sentences_per_observation,
    )


def report_detection_power(scores: list[float], null_sd: float, sentences_per_observation: int, alpha: float,
                           one_sided: bool = False) -> None:
    """Report power estimates for blind detection."""

    alternative = 'one-sided' if one_sided else 'two-sided'
    click.echo(f'\nBlind detection power (rewrite vs. zero, {alternative} z-test, alpha = {alpha})')
    if len(scores) < 2 or not null_sd:
        click.echo('Required sentence counts need at least two scores and positive null variance.')
        return

    mean = fmean(scores)
    observed_sd = stdev(scores)
    if (mean <= 0 if one_sided else mean == 0) or not observed_sd:
        direction = 'positive' if one_sided else 'nonzero'
        click.echo(f'Required sentence counts need a {direction} mean rewrite score and positive score variance.')
        return

    click.echo(f'Null SD per detection score = {null_sd:.6f}')

    def required_count(target: float) -> int | None:
        """Find the required count, using a conservative tail for two-sided detection."""

        estimate = normal_sample_size_one_tail(
            diff=mean if one_sided else abs(mean), power=target, alpha=alpha if one_sided else alpha / 2,
            std_null=null_sd, std_alternative=observed_sd
        )
        return max(1, math.ceil(estimate)) if math.isfinite(estimate) else None

    report_power_table(required_count, sentences_per_observation)


def report_detection(scores: list[float], null_sd: float, scoring: str, seed: int, alpha: float,
                     one_sided: bool = False) -> dict:
    """Calculate and display blind detection statistics."""

    statistics = detection_statistics(scores, null_sd, scoring, seed, alpha, one_sided=one_sided)
    click.echo(render_detection(statistics), nl=False)
    return statistics


def untested_paired_statistics(deltas: list[float], mean_delta: float | None) -> dict:
    """Return paired comparison statistics without test results."""

    return {
        'count': len(deltas), 'mean_delta': mean_delta,
        'delta_sd': stdev(deltas) if len(deltas) > 1 else None,
        'd_z': None, 't_statistic': None, 'p_value': None, 'rejected': None,
    }


def report_paired_test(deltas: list[float], mean_delta: float, alpha: float) -> dict:
    """Calculate and report a paired score test."""

    statistics = untested_paired_statistics(deltas, mean_delta if deltas else None)
    if len(deltas) < 2:
        click.echo('Paired t-test requires at least two score differences.')
        return statistics

    delta_sd = stdev(deltas)
    if not delta_sd:
        click.echo('Paired t-test is unavailable with zero variance in paired differences.')
        return statistics

    degrees_of_freedom = len(deltas) - 1
    statistic = mean_delta / (delta_sd / math.sqrt(len(deltas)))
    p_value = 2 * t.sf(abs(statistic), degrees_of_freedom)
    statistics.update(d_z=mean_delta / delta_sd, t_statistic=statistic,
                      p_value=float(p_value), rejected=bool(p_value <= alpha))
    click.echo(f'T-statistic = {statistic:+.6f} (df = {degrees_of_freedom})')
    click.echo(f'Two-sided p-value = {p_value:.6g}')
    click.echo(f'Reject equal mean scores = {'yes' if p_value <= alpha else 'no'}')
    return statistics


def report_paired_comparison(selection: Selection, sentences_per_observation: int, alpha: float,
                             seeding: str, overlapping: bool = False, shared_key: bool = False) -> dict:
    """Report the comparison between original and rewritten scores."""

    deltas = [
        new - old
        for old, new in zip(selection.original_scores, selection.rewritten_scores, strict=True)
    ]
    mean_delta = fmean(deltas)
    # Name the reason why scores are dependent, if they are.
    if shared_key:
        dependence = 'shared-key'
    elif seeding != 'positional':
        dependence = 'LSH' if seeding == 'lsh' else 'Fourier'
    else:
        dependence = 'overlapping pair'
    dependent = seeding != 'positional' or overlapping or shared_key
    paired_description = (f'descriptive, dependent {dependence} scores' if dependent
                          else f'two-sided paired t-test, alpha = {alpha}')
    click.echo(f'\nPaired comparison (rewrite vs. original, {paired_description})')
    click.echo(
        f'{'Score / selection':<33} {'Count':>6} {'Original mean':>13} {'Original SD':>12} '
        f'{'Rewrite mean':>13} {'Rewrite SD':>12} {'Mean delta':>13} '
        f'{'Null SD':>10} {'Delta / SD':>12}'
    )
    report_row(
        selection.label, selection.original_scores, selection.rewritten_scores,
        selection.null_sd, mean_delta,
    )
    if dependent:
        click.echo(f'Paired t-test and power estimates are unavailable for dependent {dependence} scores.')
        return untested_paired_statistics(deltas, mean_delta)
    statistics = report_paired_test(deltas, mean_delta, alpha)
    report_paired_power(deltas, mean_delta, sentences_per_observation, alpha)
    return statistics


def report_dependent_detection(selection: Selection, scoring: str, seed: int, alpha: float, one_sided: bool,
                               seeding_details: dict | None) -> dict:
    """Display blind detection statistics for dependent scores, without power estimates."""

    statistics = detection_statistics(
        selection.rewritten_scores, selection.rewrite_null_sd, scoring, seed, alpha, one_sided=one_sided,
    )
    if seeding_details is not None:
        statistics.update(seeding_details)
    if scoring == 'contrastive':
        statistics.update(score_unit='adjacent pair')
    click.echo(render_detection(statistics), nl=False)
    click.echo('Blind power estimates are unavailable for dependent scores.')
    return statistics


def report_embedding(
        selection: Selection,
        unpaired: bool,
        scoring: str,
        seed: int,
        alpha: float,
        one_sided: bool = False,
        skipped: int = 0,
        seeding: str = 'positional',
        lsh_bits: int = 2,
        lsh_margin: float = .01,
        fourier_bandwidth: float = .5,
        overlapping: bool = False
) -> dict:
    """Report embedding and detection statistics."""

    statistics = {
        'blind_detection': detection_statistics([], 0., scoring, seed, alpha, one_sided=one_sided),
        'paired_comparison': None, 'original_mean': None, 'rewritten_mean': None,
        'unpaired_sentence_copied': unpaired,
    }
    # SemField scores every sentence against one shared key, so its scores are dependent regardless of seeding.
    shared_key = scoring == 'semfield'
    dependent = seeding != 'positional' or overlapping or shared_key
    single_sentence_scores = scoring in ('ordinary', 'semfield')
    seeding_details = None if shared_key else seeding_metadata(
        seeding, lsh_bits=lsh_bits, lsh_margin=lsh_margin, fourier_bandwidth=fourier_bandwidth,
    )

    if selection.original_scores:
        statistics.update(original_mean=fmean(selection.original_scores),
                          rewritten_mean=fmean(selection.rewritten_scores))
        sentences_per_observation = 1 if single_sentence_scores else 2

        statistics['paired_comparison'] = report_paired_comparison(selection, sentences_per_observation, alpha,
                                                                   seeding, overlapping, shared_key)

        alternative = 'one-sided' if one_sided else 'two-sided'
        click.echo(f'\nBlind detection (rewrite vs. theoretical null, {alternative} one-sample z-test)')
        if dependent:
            statistics['blind_detection'] = report_dependent_detection(selection, scoring, seed, alpha, one_sided,
                                                                       seeding_details)
        else:
            statistics['blind_detection'] = report_detection(
                selection.rewritten_scores, selection.rewrite_null_sd, scoring, seed, alpha, one_sided=one_sided,
            )
            report_detection_power(
                selection.rewritten_scores, selection.rewrite_null_sd, sentences_per_observation, alpha,
                one_sided=one_sided,
            )

    elif not skipped:
        click.echo('No sentences to score.' if shared_key else 'No complete sentence pairs to score.')

    if skipped:
        if single_sentence_scores:
            unit_label = 'sentence'
        else:
            unit_label = 'adjacent pair' if seeding != 'positional' or overlapping else 'pair'
        statistics['blind_detection']['unavailable_score_count'] = skipped
        click.echo(f'Unavailable embeddings left {skipped} {unit_label} score(s) uncounted.')
    if unpaired:
        click.echo('The final unpaired sentence was copied unchanged.')
    # Describe the seeding and score unit even when there were no scores to report.
    if seeding != 'positional' and not shared_key:
        statistics['blind_detection'].update(seeding_details)
    elif overlapping:
        statistics['blind_detection'].update(score_unit='adjacent pair')

    return statistics
