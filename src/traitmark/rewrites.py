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

"""Sentence segmentation, candidate pools, and boundary-preserving rewrite selection.

A rewrite is only accepted if re-segmenting the rendered text yields exactly the expected
sentence bounds; otherwise detection would see a different sentence sequence than embedding
used. Selections that break boundaries are retried after discarding the offending candidates.
"""

import math
import re
from bisect import bisect_left
from collections import Counter
from itertools import islice
from pathlib import Path
from statistics import fmean

import click
import pysbd
from pysbd.utils import TextSpan

from .paraphrasing import generate_paraphrases
from .provider import embed_vectors
from .seeding import FourierSearch, FourierSeeding, Seeder
from .scoring import (Selection, Sentence, Vector, select_contrastive, select_ordinary, select_overlapping,
                      select_semfield)


# --segmenter and --resplit-long-sentences: the segmentation language then carries these suffixes (in this order,
# e.g. "en+yasbd+resplit"), so that they are recorded with every setting and report that records the language, and
# detection segments like embedding. PySBD, the default, has no suffix.
SEGMENTERS = ('pysbd', 'yasbd')
RESPLIT_SUFFIX = '+resplit'
# Sentences longer than this (in characters) are split again with quotation marks, brackets and dashes masked.
RESPLIT_LENGTH = 500
# PySBD does not split inside quotations or brackets, nor around Gutenberg-style double hyphens. Unpaired quotation
# marks (e.g. of quotations over several paragraphs) and apostrophes it takes for single quotes thus merge many
# sentences into one.
RESPLIT_MASK = re.compile('[' + re.escape('"\u201c\u201d\u201e\u00ab\u00bb\'\u2018\u2019()[]') + ']|-{2,}')
# yasbd also pairs em and en dashes like brackets.
YASBD_RESPLIT_MASK = re.compile(
    '[' + re.escape('"\u201c\u201d\u201e\u00ab\u00bb\'\u2018\u2019()[]\u2014\u2013') + ']|-{2,}')


# Hard-wrapped text: lines that a single line break continues are at most this long (in characters) ...
WRAP_MAX_WIDTH = 100
# ... nearly all of them, with at least this median length, and at least this many of them.
WRAP_SHARE = .9
WRAP_MIN_MEDIAN = 40
WRAP_MIN_LINES = 3
# A line break before a list item is kept.
_LIST_ITEM = re.compile(r'\s*(?:[-*\u2022]|\d+[.)])\s')


def wrap_width(text: str) -> int | None:
    """The line width of hard-wrapped ``text``, or ``None`` if its single line breaks are deliberate (or it has
    none), e.g. between paragraphs, list items or verses."""

    lines = text.split('\n')
    continued = [len(line) for line, following in zip(lines, lines[1:]) if line.strip() and following.strip()]
    if len(continued) < WRAP_MIN_LINES:
        return None
    short = sorted(length for length in continued if length <= WRAP_MAX_WIDTH)
    if len(short) < WRAP_SHARE * len(continued) or sorted(continued)[len(continued) // 2] < WRAP_MIN_MEDIAN:
        return None
    return short[-1]


def join_wrapped_lines(text: str) -> str:
    """``text`` with the single line breaks of hard-wrapped text replaced by spaces, which keeps every character's
    offset. PySBD otherwise ends a sentence at each line break."""

    if wrap_width(text) is None:
        return text
    chars = list(text)
    position = text.find('\n')
    while position != -1:
        before, after = text.rfind('\n', 0, position), text.find('\n', position + 1)
        line, following = text[before + 1:position], text[position + 1:None if after == -1 else after]
        if line.strip() and following.strip() and not _LIST_ITEM.match(following):
            chars[position] = ' '
        position = text.find('\n', position + 1)
    return ''.join(chars)


def rewrap(sentence: str, column: int, width: int) -> str:
    """``sentence`` wrapped greedily at ``width`` characters, starting at ``column`` of its first line. Only
    replaces spaces by line breaks, so that the length stays the same."""

    words = sentence.split(' ')
    parts, current = [words[0]], column + len(words[0])
    for word in words[1:]:
        if current + 1 + len(word) > width and current > 0:
            parts.append('\n')
            current = len(word)
        else:
            parts.append(' ')
            current += 1 + len(word)
        parts.append(word)
    return ''.join(parts)


def parse_segmentation_language(language: str) -> tuple[str, str, bool]:
    """The language code, segmenter and whether to re-split long sentences of a segmentation language."""

    code, *options = language.split('+')
    segmenter = next((option for option in options if option in SEGMENTERS), 'pysbd')
    unknown = [option for option in options if option not in (*SEGMENTERS, RESPLIT_SUFFIX[1:])]
    if unknown:
        raise click.BadParameter(f'Unknown segmentation option: {"+".join(unknown)}.', param_hint='--language')
    return code, segmenter, RESPLIT_SUFFIX[1:] in options


def segmentation_language(language: str, resplit: bool, segmenter: str = 'pysbd') -> str:
    """The segmentation language for ``--language``, ``--resplit-long-sentences`` and ``--segmenter``."""

    code, current, current_resplit = parse_segmentation_language(language)
    segmenter = segmenter if segmenter != 'pysbd' else current
    return code + ('' if segmenter == 'pysbd' else f'+{segmenter}') + (RESPLIT_SUFFIX if resplit or current_resplit
                                                                         else '')


class Segmenter:
    """Sentence segmentation into character spans for a segmentation language (see :func:`segmentation_language`),
    with PySBD or `yasbd <https://github.com/speedyk-005/yasbd-lib>`_ (the ``yasbd`` extra).

    In hard-wrapped text, line breaks within paragraphs are taken for spaces (see :func:`join_wrapped_lines`):
    the spans' offsets refer to the text, but their sentences have spaces in place of these line breaks.

    With re-splitting, each sentence longer than :data:`RESPLIT_LENGTH` characters that contains a character of
    :data:`RESPLIT_MASK` (with yasbd :data:`YASBD_RESPLIT_MASK`) is segmented again with those characters replaced
    by spaces. The spans still cover the original text, quotation marks included.
    """

    def __init__(self, language: str):
        code, self.name, self.resplit = parse_segmentation_language(language)
        self.mask = YASBD_RESPLIT_MASK if self.name == 'yasbd' else RESPLIT_MASK
        if self.name == 'yasbd':
            try:
                from yasbd.utils.pysbd_adapter import Segmenter as YasbdSegmenter
            except ImportError as exc:
                raise click.UsageError('The yasbd segmenter needs the yasbd extra: install traitmark[yasbd].') from exc
            try:
                self.segmenter = YasbdSegmenter(language=code, char_span=True)
            except Exception as exc:  # yasbd's UnsupportedLanguageError
                raise click.BadParameter(str(exc), param_hint='--language') from exc
            return
        try:
            self.segmenter = pysbd.Segmenter(language=code, char_span=True)
        except ValueError as exc:
            raise click.BadParameter(str(exc), param_hint='--language') from exc

    def segment(self, text: str) -> list[TextSpan]:
        spans = self.segmenter.segment(join_wrapped_lines(text))
        if not self.resplit:
            return spans
        result = []
        for span in spans:
            if len(span.sent.strip()) <= RESPLIT_LENGTH or not self.mask.search(span.sent):
                result.append(span)
                continue
            masked = self.mask.sub(lambda match: ' ' * len(match.group()), span.sent)
            result.extend(TextSpan(span.sent[part.start:part.end], span.start + part.start, span.start + part.end)
                          for part in self.segmenter.segment(masked))
        return result


def sentence_spans(segmenter: Segmenter, text: str) -> list[TextSpan]:
    """Segment text into sentence spans."""

    return [span for span in segmenter.segment(text) if span.sent.strip()]


def sentence_bounds(span: TextSpan) -> tuple[int, int]:
    """Return the character bounds of a sentence span."""

    return span.end - len(span.sent.lstrip()), span.start + len(span.sent.rstrip())


def render_rewrites(text: str, spans: list[TextSpan], rewrites: list[str]) -> tuple[str, list[tuple[int, int]]]:
    """Render sentence replacements and their expected bounds."""

    parts = []
    bounds = []
    cursor = offset = 0
    # Rewrites of hard-wrapped text are wrapped like it, so that it is still segmented the same way.
    width = wrap_width(text)
    column = 0
    for span, rewrite in zip(spans, rewrites, strict=True):
        start, end = sentence_bounds(span)
        separator = text[cursor:start]
        if width is not None:
            column = column + len(separator) if '\n' not in separator else len(separator) - separator.rfind('\n') - 1
            original = text[start:end]
            # An unchanged sentence that starts where it did keeps its lines.
            unchanged = rewrite == span.sent.strip() and column == start - text.rfind('\n', 0, start) - 1
            rewrite = original if unchanged else rewrap(rewrite, column, width)
            column = column + len(rewrite) if '\n' not in rewrite else len(rewrite) - rewrite.rfind('\n') - 1
        parts.extend((separator, rewrite))
        # Recompute output offsets because each rewrite can change later character positions.
        offset += len(separator)
        bounds.append((offset, offset + len(rewrite)))
        offset += len(rewrite)
        cursor = end
    parts.append(text[cursor:])
    return ''.join(parts), bounds


def _render_and_resegment(segmenter: 'Segmenter', text: str, spans: list[TextSpan],
                          rewrites: list[str]) -> tuple[str, list[tuple[int, int]], list[tuple[int, int]]]:
    """Render rewrites and return the text with its expected and actual sentence bounds.

    The rewrites preserve sentence boundaries exactly when both bound lists are equal.
    """

    rendered, expected = render_rewrites(text, spans, rewrites)
    actual = [sentence_bounds(span) for span in sentence_spans(segmenter, rendered)]
    return rendered, expected, actual


def reselect_boundary_rewrites(
        changed: list[int], expected: list[tuple[int, int]], actual: list[tuple[int, int]]
) -> set[int]:
    """Identify replacements responsible for changed sentence boundaries."""

    mismatched = set(expected) - set(actual)
    indexes_to_reselect = {index for index in changed if expected[index] in mismatched}
    if not indexes_to_reselect:
        # If only unchanged sentences lost their boundaries, try the closest rewrites on either side.
        for index, bounds in enumerate(expected):
            if bounds in mismatched:
                neighbor = bisect_left(changed, index)
                indexes_to_reselect.update(changed[max(0, neighbor - 1):neighbor + 1])
    return indexes_to_reselect


# Candidates are tested alone in a window of this many sentences on either side of theirs (see prune_boundary_failures).
PREFILTER_CONTEXT = 3
# With at least this many candidates to test, worker processes test them.
PARALLEL_MIN_TESTS = 200
_SEGMENTERS: dict[str, Segmenter] = {}
_TEST_POOL = None


def _cached_segmenter(language: str) -> Segmenter:
    if language not in _SEGMENTERS:
        _SEGMENTERS[language] = Segmenter(language)
    return _SEGMENTERS[language]


def _keeps_bounds(segmenter: Segmenter, text: str, base: list[tuple[int, int]], start: int, end: int,
                  candidates: list[str]) -> list[bool]:
    """Whether each candidate keeps the sentence boundaries ``base`` of ``text`` in place of its sentence at
    ``start:end``."""

    results = []
    for candidate in candidates:
        delta = len(candidate) - (end - start)
        expected = [(start, start + len(candidate)) if bounds == (start, end) else
                    (bounds[0] + delta * (bounds[0] >= end), bounds[1] + delta * (bounds[1] >= end))
                    for bounds in base]
        rendered = text[:start] + candidate + text[end:]
        results.append([sentence_bounds(span) for span in sentence_spans(segmenter, rendered)] == expected)
    return results


def _pairing_marks(segmenter: Segmenter, sentence: str) -> Counter:
    """The characters of ``sentence`` that the segmenter pairs across sentences (quotation marks, brackets, dashes)."""

    return Counter(match.group() for match in segmenter.mask.finditer(sentence))


def _test_in_window(task: tuple) -> list[bool]:
    """Whether each candidate keeps the sentence boundaries in place of sentence ``index``.

    A candidate is tested in a window of the text (with the sentence at ``start:end``), unless it changes the
    quotation marks, brackets or dashes of the sentence, which the segmenter may pair with ones far away, or the
    window is not segmented around the sentence like the whole text. Then it is rendered into the whole text as
    selection renders it (see :func:`render_rewrites`)."""

    language, window, start, end, candidates, text, spans, index = task
    segmenter = _cached_segmenter(language)
    original = spans[index].sent.strip()
    marks = _pairing_marks(segmenter, original)
    base = [sentence_bounds(span) for span in sentence_spans(segmenter, window)]
    window_usable = (start, end) in base
    results = []
    for candidate in candidates:
        if window_usable and _pairing_marks(segmenter, candidate) == marks:
            results.extend(_keeps_bounds(segmenter, window, base, start, end, [candidate]))
            continue
        rewrites = [span.sent.strip() for span in spans]
        rewrites[index] = candidate
        _, expected, actual = _render_and_resegment(segmenter, text, spans, rewrites)
        results.append(expected == actual)
    return results


def _ignore_interrupts() -> None:
    """Leave Ctrl+C, which reaches the whole process group, to the parent, which stops the workers."""

    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def _test_pool():
    global _TEST_POOL
    if _TEST_POOL is None:
        import multiprocessing
        import os
        from concurrent.futures import ProcessPoolExecutor
        # Spawned, as the caller runs threads (e.g. paraphrase prefetching) that forked workers would inherit.
        _TEST_POOL = ProcessPoolExecutor(max_workers=os.cpu_count(), mp_context=multiprocessing.get_context('spawn'),
                                         initializer=_ignore_interrupts)
    return _TEST_POOL


def prune_boundary_failures(text: str, spans: list[TextSpan], embedded: list, paraphrases: list[list[str]],
                            language: str, context: int = PREFILTER_CONTEXT) -> int:
    """Remove the candidates that change sentence boundaries on their own and return how many were removed.

    Selection would otherwise choose them, segment the whole text again to find that, and repeat, which takes most
    of the time for long texts. Each candidate is tested in a window of ``context`` sentences on either side, or in
    the whole text if it changes quotation marks, brackets or dashes or the window is segmented differently around
    it (see :func:`_test_in_window`), in worker processes for many candidates. Boundaries that only change with
    several candidates are still found by selection. A sentence without candidates keeps its original.
    """

    originals = [span.sent.strip() for span in spans]
    tasks = []
    for index, sentence in enumerate(embedded):
        if sentence is None:
            continue
        candidates = [candidate for candidate in dict.fromkeys(paraphrases[index]) if candidate != originals[index]]
        if not candidates:
            continue
        window_start = spans[max(0, index - context)].start
        window_end = spans[min(len(spans) - 1, index + context)].end
        start, end = sentence_bounds(spans[index])
        tasks.append((index, candidates, (language, text[window_start:window_end], start - window_start,
                                          end - window_start, candidates, text, spans, index)))
    if sum(len(candidates) for _, candidates, _ in tasks) >= PARALLEL_MIN_TESTS:
        # One by one, as tasks that fall back to the whole text take far longer than the others.
        pool = _test_pool()
        try:
            results = list(pool.map(_test_in_window, [task for _, _, task in tasks]))
        except KeyboardInterrupt:
            # Stop the workers at once instead of waiting for their tests on exit.
            global _TEST_POOL
            _TEST_POOL = None
            processes = list((pool._processes or {}).values())
            pool.shutdown(wait=False, cancel_futures=True)
            for process in processes:
                process.terminate()
            raise
    else:
        results = [_test_in_window(task) for _, _, task in tasks]

    removed = 0
    for (index, candidates, _), passed in zip(tasks, results, strict=True):
        failing = set()
        for candidate, ok in zip(candidates, passed, strict=True):
            if not ok:
                failing.add(candidate)
        if not failing:
            continue
        keep = [position for position, candidate in enumerate(paraphrases[index]) if candidate not in failing]
        removed += len(paraphrases[index]) - len(keep)
        if keep:
            paraphrases[index] = [paraphrases[index][position] for position in keep]
            embedded[index].candidates = [embedded[index].candidates[position] for position in keep]
        else:
            paraphrases[index] = [originals[index]]
            embedded[index].candidates = [embedded[index].original]
    return removed


def boundary_culprits(segmenter: Segmenter, text: str, spans: list[TextSpan], rewrites: list[str],
                       originals: list[str], changed: list[int], expected: list[tuple[int, int]],
                       actual: list[tuple[int, int]], cache: dict) -> set[int]:
    """The replacements responsible for changed sentence boundaries (see :func:`reselect_boundary_rewrites`).

    One replacement can move the boundaries of many sentences, e.g. when PySBD pairs quotation marks anew, and every
    replacement among them would be blamed and lose its candidate. Of several, only those that change boundaries
    on their own are therefore returned, unless none does, as boundaries may only change with several of them.
    ``cache`` keeps the result of each tested replacement between calls for the same text.
    """

    blamed = reselect_boundary_rewrites(changed, expected, actual)
    if len(blamed) < 2:
        return blamed
    culprits = set()
    for index in blamed:
        key = index, rewrites[index]
        if key not in cache:
            alone = list(originals)
            alone[index] = rewrites[index]
            _, alone_expected, alone_actual = _render_and_resegment(segmenter, text, spans, alone)
            cache[key] = alone_expected != alone_actual
        if cache[key]:
            culprits.add(index)
    return culprits or blamed


def _choose_both_signs(text, spans, embedded, paraphrases, scoring, dimensions, language, beams, pairing):
    """Run a one-sided selection for each sign and keep the stronger one (two-sided watermarking)."""

    choices = []
    for sign in (1, -1):
        # One sign for the whole document: each branch filters its own candidate copies.
        branch = [Sentence(item.original, list(item.candidates), tuple(sign * value for value in item.key_vector))
                  if item is not None else None for item in embedded]
        rendered, selection = choose_rewrites(
            text, spans, branch, [list(items) for items in paraphrases], scoring, dimensions, language,
            one_sided=True, beams=beams, pairing=pairing,
        )
        # Report scores against the unflipped keys, as the detector will see them.
        selection.original_scores = [sign * value for value in selection.original_scores]
        selection.rewritten_scores = [sign * value for value in selection.rewritten_scores]
        choices.append((rendered, selection))

    def strength(choice):
        """Measure the watermark strength of a candidate selection."""

        selection = choice[1]
        if not selection.rewritten_scores or not selection.rewrite_null_sd:
            return -math.inf
        return abs(fmean(selection.rewritten_scores)) / selection.rewrite_null_sd

    rendered, selection = max(choices, key=strength)
    selection.boundary_skipped = sum(choice.boundary_skipped for _, choice in choices)
    return rendered, selection


def _select_positional(scored, embedded, scoring, pairing, dimensions, one_sided, beams, semfield_key):
    """Dispatch to the selection rule for positional keys."""

    if semfield_key is not None:
        return select_semfield(scored, semfield_key, one_sided, beams)
    if scoring == 'ordinary':
        return select_ordinary(scored, dimensions)
    if pairing == 'overlapping':
        # Overlapping pairs need the full sequence, including gaps, to know which pairs exist.
        return select_overlapping(embedded, dimensions, beams)
    return select_contrastive(scored, dimensions, beams=beams)


def _discard_boundary_failures(indexes, changed, rewrite_indexes_to_reselect, paraphrases, available,
                               originals) -> int:
    """Remove chosen candidates that broke sentence boundaries (``rewrite_indexes_to_reselect``, see
    :func:`boundary_culprits`) and return how many were discarded."""

    discarded = 0
    for index in rewrite_indexes_to_reselect:
        choice = indexes[index]
        # Remove the failed choice from both parallel lists before trying selection again.
        paraphrases[index].pop(choice)
        available[index].candidates.pop(choice)
        discarded += 1
        if not paraphrases[index]:
            paraphrases[index].append(originals[index])
            available[index].candidates.append(available[index].original)

    if not rewrite_indexes_to_reselect:
        # Even an extra span can leave every expected boundary present.
        for index in changed:
            paraphrases[index] = [originals[index]]
            available[index].candidates = [available[index].original]
        discarded += len(changed)
    return discarded


def choose_rewrites(
        text: str,
        spans: list[TextSpan],
        embedded: list[Sentence | None],
        paraphrases: list[list[str]],
        scoring: str,
        dimensions: int,
        language: str,
        one_sided: bool = False,
        beams: int = 16,
        pairing: str = 'non-overlapping',
        semfield_key: Vector | None = None,
) -> tuple[str, Selection]:
    """Select and render watermark candidates while preserving sentence boundaries."""

    if not one_sided and semfield_key is None:
        # SemField handles both signs inside its own search.
        return _choose_both_signs(text, spans, embedded, paraphrases, scoring, dimensions, language, beams, pairing)

    segmenter = Segmenter(language)
    originals = [span.sent.strip() for span in spans]
    available = {index: sentence for index, sentence in enumerate(embedded) if sentence is not None}

    if scoring == 'contrastive' and pairing != 'overlapping':
        # Skip each incomplete pair in place, keeping the original pairing for later sentences.
        # index ^ 1 is the partner of index in the disjoint pairs (0, 1), (2, 3), ...
        available = {index: sentence for index, sentence in available.items() if (index ^ 1) in available}

    for index in range(len(embedded)):
        if index not in available:
            paraphrases[index] = [originals[index]]

    scored = list(available.values())
    discarded = 0
    # Whether each replacement changes sentence boundaries on its own (see boundary_culprits).
    tested: dict = {}
    while True:
        selection = _select_positional(scored, embedded, scoring, pairing, dimensions, one_sided, beams,
                                       semfield_key)

        # Selection indexes refer to the scored subset, except for overlapping pairs, which
        # are selected over the full sequence. Map them back to sentence positions.
        selected = (dict(enumerate(selection.indexes)) if pairing == 'overlapping' and scoring == 'contrastive'
                    else dict(zip(available, selection.indexes, strict=True)))
        # Fill unscored positions with index zero so output remains aligned to every input sentence.
        selection.indexes = [selected.get(index, 0) for index in range(len(embedded))]
        rewrites = [
            candidates[index]
            for candidates, index in zip(paraphrases, selection.indexes, strict=True)
        ]
        changed = [index for index, rewrite in enumerate(rewrites) if rewrite != originals[index]]
        if changed:
            rendered, expected, actual = _render_and_resegment(segmenter, text, spans,
                                                               rewrites + originals[len(rewrites):])
        else:
            # Reuse the source verbatim, even if its segmentation spans overlap.
            rendered, expected, actual = text, [], []

        if actual == expected:
            selection.boundary_skipped = discarded
            return rendered, selection

        culprits = boundary_culprits(segmenter, text, spans, rewrites + originals[len(rewrites):], originals,
                                     changed, expected, actual, tested)
        discarded += _discard_boundary_failures(selection.indexes, changed, culprits,
                                                paraphrases, available, originals)


def _seeding_label(scoring: str, seeding: str) -> str:
    """Return the selection label for content-seeded scoring."""

    seeding_label = 'LSH' if seeding == 'lsh' else 'Fourier'
    if scoring == 'ordinary':
        return f'Sentence / {seeding_label} ordinary'
    return f'Adjacent pair / {seeding_label} contrastive'


def choose_seeded_rewrites(
        text: str,
        spans: list[TextSpan],
        embedded: list[Sentence | None],
        paraphrases: list[list[str]],
        scoring: str,
        language: str,
        seeder: Seeder,
        seeding: str,
        one_sided: bool = False,
        beams: int = 16,
) -> tuple[str, Selection]:
    """Select and render candidates using content-derived key synchronization."""

    segmenter = Segmenter(language)
    originals = [span.sent.strip() for span in spans]
    original_vectors = [item.original if item is not None else None for item in embedded]
    original_scores, null_sd = seeder.score(original_vectors, scoring)
    label = _seeding_label(scoring, seeding)

    if any(item is None for item in embedded):
        # Every key depends on its predecessor, so a missing embedding breaks the key chain.
        click.echo(f'Kept original text because an embedding needed for {seeding} selection is unavailable.', err=True)
        return text, Selection(label, [-1] * len(embedded), original_scores, original_scores.copy(), null_sd, null_sd)

    candidate_vectors = [item.candidates for item in embedded if item is not None]
    # Fourier search keeps candidates in fixed slots (originals last) and disables failed ones
    # instead of removing them, so its beam rows survive retries. Other seeders prune the pools.
    fourier_search = (FourierSearch(seeder, candidate_vectors, scoring, beams, originals=original_vectors)
                      if isinstance(seeder, FourierSeeding) else None)
    choices = []
    # Whether each replacement changes sentence boundaries on its own (see boundary_culprits), for both signs.
    tested: dict = {}
    for sign in ((1,) if one_sided else (1, -1)):
        # Each direction gets independent candidate pools because boundary failures prune candidates.
        texts = [list(items) for items in paraphrases]
        vectors = [list(pool) for pool in candidate_vectors]
        original_fallback = [False] * len(texts)
        discarded = 0
        if fourier_search is not None:
            fourier_search.reset()
            # Mirror the original slot of the Fourier search in the text pools.
            for pool, original in zip(texts, originals, strict=True):
                pool.append(original)

        while True:
            if fourier_search is not None:
                indexes, chosen, fallback = fourier_search.select(sign)
            else:
                indexes, chosen, fallback = seeder.select(original_vectors, vectors, scoring, sign, beams=beams)
                # Exhausted pools are represented internally by their original embeddings.
                indexes = [-1 if original_fallback[i] and index == 0 else index
                           for i, index in enumerate(indexes)]
            rewrites = [originals[i] if index == -1 else texts[i][index] for i, index in enumerate(indexes)]
            changed = [index for index, rewrite in enumerate(rewrites) if rewrite != originals[index]]
            if changed:
                rendered, expected, actual = _render_and_resegment(segmenter, text, spans, rewrites)
            else:
                rendered, expected, actual = text, [], []

            if actual == expected:
                scores, rewrite_sd = seeder.score(chosen, scoring)
                if fourier_search is not None:
                    indexes = fourier_search.reported_indexes(indexes)
                selection = Selection(label, indexes, original_scores, scores, null_sd, rewrite_sd)
                strength = abs(fmean(scores)) / rewrite_sd if scores and rewrite_sd else -math.inf
                choices.append((strength, rendered, selection, fallback, discarded))
                break

            # Re-run the search after excluding rewrites that changed segmentation.
            for i in boundary_culprits(segmenter, text, spans, rewrites, originals, changed, expected, actual,
                                       tested) or changed:
                discarded += 1
                if fourier_search is not None:
                    fourier_search.discard(i, indexes[i])
                    continue
                texts[i].pop(indexes[i])
                vectors[i].pop(indexes[i])
                if not texts[i]:
                    # Keep a valid path available even when every paraphrase breaks sentence boundaries.
                    texts[i].append(originals[i])
                    vectors[i].append(original_vectors[i])
                    original_fallback[i] = True

    _, rendered, selection, fallback, discarded = max(choices, key=lambda item: item[0])
    selection.boundary_skipped = sum(choice[4] for choice in choices)
    if seeding == 'lsh':
        selection.lsh_margin_fallbacks = fallback

    return rendered, selection


def add_candidate_set(client, originals, pending, paraphrases, embedded, *, candidates,
                      paraphrase_model, embedding_model, dimensions, batch, n_jobs, thinking_effort,
                      progress=True, many_mode=False, embedding_client=None, embedding_batch_size=8,
                      generate=generate_paraphrases, embed=embed_vectors, embedding_transform=None):
    """Request and embed new, distinct paraphrases for selected sentences."""

    extra = generate(client, [originals[index] for index in pending], paraphrase_model, candidates,
                     batch=batch, n_jobs=n_jobs, thinking_effort=thinking_effort, progress=progress,
                     many_mode=many_mode)
    additions = []
    for index, alternatives in zip(pending, extra, strict=True):
        # A new paraphrasing round may repeat earlier outputs; keep only unseen strings.
        seen = {originals[index], *paraphrases[index]}
        for candidate in alternatives:
            if candidate not in seen:
                seen.add(candidate)
                additions.append((index, candidate))
    if not additions:
        return

    vectors = embed(client if embedding_client is None else embedding_client,
                    [candidate for _, candidate in additions], embedding_model,
                    dimensions, batch=batch, progress=progress,
                    many_mode=many_mode, n_jobs=n_jobs, embedding_batch_size=embedding_batch_size)
    if embedding_transform is not None:
        vectors = embedding_transform.apply(vectors)
    for (index, candidate), vector in zip(additions, vectors, strict=True):
        if vector is not None:
            paraphrases[index].append(candidate)
            embedded[index].candidates.append(vector)


def replenish_candidates(
        client, text, spans, paraphrases, embedded, *, candidates, max_candidate_sets,
        paraphrase_model, embedding_model, dimensions, language, batch, n_jobs, thinking_effort,
        hasher=None, progress=True, many_mode=False, embedding_client=None, embedding_batch_size=8,
        embedding_transform=None,
):
    '''Top up only deficient pools, retaining distinct candidates across sets.'''

    if batch and max_candidate_sets > 1:
        raise click.UsageError('--batch cannot be combined with --max-candidate-sets greater than 1.')

    segmenter = Segmenter(language)
    originals = [span.sent.strip() for span in spans]
    boundary_cache = {}

    def usable_count(index):
        """Count distinct candidates that preserve sentence boundaries."""

        usable = set()
        for candidate, vector in zip(paraphrases[index], embedded[index].candidates, strict=True):
            if candidate == originals[index] or candidate in usable or (hasher and not hasher.stable(vector)):
                continue

            # Test each candidate alone in the original text; cache because pools persist across rounds.
            key = (index, candidate)
            if key not in boundary_cache:
                rewrites = originals.copy()
                rewrites[index] = candidate
                _, expected, actual = _render_and_resegment(segmenter, text, spans, rewrites)
                boundary_cache[key] = actual == expected

            if boundary_cache[key]:
                usable.add(candidate)

        return len(usable)

    # The first candidate set already exists, so additional rounds start at number two.
    for round_number in range(2, max_candidate_sets + 1):
        pending = [i for i, item in enumerate(embedded) if item is not None and usable_count(i) < candidates]
        if not pending:
            break

        click.echo(f'Requesting candidate set {round_number}/{max_candidate_sets} '
                   f'for {len(pending)} sentences with too few usable candidates.', err=True)
        add_candidate_set(client, originals, pending, paraphrases, embedded, candidates=candidates,
                          paraphrase_model=paraphrase_model, embedding_model=embedding_model,
                          dimensions=dimensions, batch=batch, n_jobs=n_jobs,
                          thinking_effort=thinking_effort, progress=progress,
                          many_mode=many_mode, embedding_client=embedding_client,
                          embedding_batch_size=embedding_batch_size,
                          generate=generate_paraphrases, embed=embed_vectors, embedding_transform=embedding_transform)


def read_sentences(input_file: Path, language: str) -> tuple[str, list[TextSpan]]:
    """Read and segment an input text."""

    try:
        with input_file.open(newline='') as source:
            text = source.read().removeprefix('\ufeff')
    except (OSError, UnicodeError) as exc:
        raise click.ClickException(f'Could not read {input_file}: {exc}') from exc

    return text, segment_text(text, language)


def segment_text(text: str, language: str) -> list[TextSpan]:
    """Segment an input string with the configured language."""

    spans = sentence_spans(Segmenter(language), text)
    if not spans:
        raise click.ClickException('The input contains no sentences.')
    return spans


def align_candidates(sentences, paraphrases, vectors, key_vectors):
    """Keep candidates and embeddings aligned when the provider skips an input."""

    # ``vectors`` is flat: each sentence's original embedding followed by one per paraphrase.
    embedded = []
    remaining_vectors = iter(vectors)
    for index, (alternatives, key_vector) in enumerate(zip(paraphrases, key_vectors, strict=True)):
        original = next(remaining_vectors)
        # Embedding providers may return None for individual candidates; discard those pairs together.
        valid = [(candidate, vector) for candidate, vector in zip(
            alternatives, islice(remaining_vectors, len(alternatives)), strict=True
        ) if vector is not None]

        if original is None:
            embedded.append(None)
            continue

        if not valid:
            valid = [(sentences[index], original)]
        paraphrases[index] = [candidate for candidate, _ in valid]
        embedded.append(Sentence(original, [vector for _, vector in valid], key_vector))

    return embedded
