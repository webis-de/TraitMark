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

"""Embed a watermark into one text, or detect it.

Embedding works in three steps:

1. Split the text into sentences and ask a model for paraphrase candidates.
2. Embed every original sentence and candidate.
3. Pick the candidates whose embeddings align best with secret key vectors
   (greedily or by beam search), and write the rewritten text.

Detection embeds the sentences of a text and tests whether they align with the
same key vectors more strongly than chance. Option combinations are validated by
the CLI before these functions run.
"""

import math
import random
from contextlib import ExitStack
from functools import partial
from pathlib import Path

import click
from openai import OpenAI, OpenAIError

from .alignment import detect_aligned
from .concurrency import job_count
from .detection import PreparedDetection, detection_statistics, fourier_sign_flip_hits, random_key_p_value, \
    render_detection
from .embedding_transform import EmbeddingTransform
from .paraphrasing import generate_paraphrases
from .provider import api_client, describe_api_error, embed_vectors, read_api_key
from .rewrites import align_candidates, choose_rewrites, choose_seeded_rewrites, read_sentences, replenish_candidates, \
    segment_text
from .scoring import Selection, Sentence, Vector, grouped_scores, random_key_vector, score_vectors, \
    semfield_key_vector, semfield_scores
from .seeding import FourierSeeding, SemanticLSH, seeding_metadata

API_ERRORS = (OpenAIError, OSError, ValueError)


def report_embedding(*args, **kwargs):
    """Build the embedding report, importing scipy and statsmodels only when needed."""

    from .reporting import report_embedding as build_report

    return build_report(*args, **kwargs)


def observation_count(sentence_count: int, scoring: str, seeding: str, pairing: str | None = None) -> int:
    """Count the score observations a text of ``sentence_count`` sentences yields.

    Ordinary and SemField scoring score every sentence. Contrastive scoring scores
    adjacent pairs: every pair with seeded keys or ``overlapping`` pairing, otherwise
    disjoint pairs (1, 2), (3, 4), ...
    """

    if scoring in ('ordinary', 'semfield'):
        return sentence_count
    if seeding != 'positional' or pairing == 'overlapping':
        return max(0, sentence_count - 1)
    return sentence_count // 2


def has_unpaired_sentence(sentence_count: int, scoring: str, seeding: str, pairing: str | None) -> bool:
    """Disjoint contrastive pairs leave the last sentence of an odd-length text unscored."""

    return (scoring == 'contrastive' and seeding == 'positional' and pairing != 'overlapping'
            and sentence_count % 2 == 1)


def scored_sentences(spans, scoring: str, seeding: str, pairing: str | None) -> tuple[bool, list[str]]:
    """Whether a text's last sentence stays unscored, and the sentences that are scored (and paraphrased)."""

    unpaired = has_unpaired_sentence(len(spans), scoring, seeding, pairing)
    return unpaired, [span.sent.strip() for span in (spans[:-1] if unpaired else spans)]


def paraphrased_sentences(text: str, *, scoring: str, seeding: str, pairing: str | None, language: str,
                          **_) -> list[str]:
    """The sentences :func:`embed_text` requests paraphrases for, or none if it requests none."""

    _, sentences = scored_sentences(segment_text(text.removeprefix('\ufeff'), language), scoring, seeding, pairing)
    if not observation_count(len(sentences), scoring, seeding, pairing):
        return []
    if scoring == 'semstamp' and len(sentences) < 2:
        return []
    return sentences


def uses_adjacent_pairs(scoring: str, seeding: str, pairing: str | None) -> bool:
    """Whether contrastive scores come from overlapping adjacent pairs."""

    return scoring == 'contrastive' and (seeding != 'positional' or pairing == 'overlapping')


def make_seeder(seeding: str, seed: int, dimensions: int, *, lsh_bits: int, lsh_margin: float,
                fourier_bandwidth: float) -> SemanticLSH | FourierSeeding:
    """Create the key-vector generator for semantic (non-positional) seeding."""

    if seeding == 'lsh':
        return SemanticLSH(seed, dimensions, lsh_bits, lsh_margin)
    return FourierSeeding(seed, dimensions, fourier_bandwidth)


def enable_embedding_cache(client, enabled: bool) -> None:
    """Toggle the shared SQLite embedding cache on a real OpenAI client."""

    if isinstance(client, OpenAI):
        client._embedding_cache_enabled = enabled


def write_output(output_file: Path, text: str) -> None:
    """Write a result atomically, unless the target is a special file such as /dev/stdout."""

    try:
        with click.open_file(output_file.absolute(), 'w',
                             atomic=not output_file.exists() or output_file.is_file()) as destination:
            destination.write(text)
    except OSError as exc:
        raise click.ClickException(f'Could not write {output_file}: {exc}') from exc


# --------------------------------------------------------------------------------------------------
# Embedding
# --------------------------------------------------------------------------------------------------

def load_candidates(
        client, text, spans, sentences, *, paraphrase_model, embedding_model, candidates,
        max_candidate_sets, n_jobs, thinking_effort, dimensions, language, seed, batch,
        seeding, lsh_bits, lsh_margin, progress=True, many_mode=False, embedding_client=None, embedding_batch_size=8,
        embedding_transform=None,
):
    """Generate paraphrase candidates for each sentence and embed them.

    Returns the embedded candidates per sentence and the raw paraphrase texts. With
    ``max_candidate_sets > 1``, sentences without a usable candidate get further sets.
    """

    paraphrases = generate_paraphrases(
        client, sentences, paraphrase_model, candidates,
        batch=batch, n_jobs=n_jobs, thinking_effort=thinking_effort, progress=progress,
        many_mode=many_mode,
    )
    # Embed each original sentence followed by its paraphrases, in one flat request list.
    texts = [
        text
        for sentence, rewrites in zip(sentences, paraphrases, strict=True)
        for text in (sentence, *rewrites)
    ]
    if embedding_client is None:
        embedding_client = client
    vectors = embed_vectors(embedding_client, texts, embedding_model, dimensions, batch=batch, progress=progress,
                            many_mode=many_mode, n_jobs=n_jobs, embedding_batch_size=embedding_batch_size)
    if embedding_transform is not None:
        vectors = embedding_transform.apply(vectors)

    # Positional seeding draws one key per sentence from the seed. Semantic seeding
    # derives keys from the text during selection, so placeholders suffice here.
    rng = random.Random(seed)
    key_vectors = ((0.,) * dimensions if seeding != 'positional' else random_key_vector(rng, dimensions)
                   for _ in sentences)
    embedded = align_candidates(sentences, paraphrases, vectors, key_vectors)

    if max_candidate_sets > 1:
        replenish_candidates(
            client, text, spans, paraphrases, embedded,
            candidates=candidates, max_candidate_sets=max_candidate_sets,
            paraphrase_model=paraphrase_model, embedding_model=embedding_model,
            dimensions=dimensions, language=language, batch=batch, n_jobs=n_jobs,
            thinking_effort=thinking_effort,
            progress=progress,
            many_mode=many_mode,
            embedding_client=embedding_client, embedding_batch_size=embedding_batch_size,
            hasher=SemanticLSH(seed, dimensions, lsh_bits, lsh_margin) if seeding == 'lsh' else None,
            embedding_transform=embedding_transform,
        )
    return embedded, paraphrases


def request_candidates(text, spans, sentences, *, scoring, seeding, seed, api_key_file, endpoint, endpoint_embed,
                       api_key_embed_file, no_cache, embedding_model, embedding_batch_size, dimensions, lsh_bits,
                       lsh_margin, language, paraphrase_model, candidates, max_candidate_sets, thinking_effort, beams,
                       n_jobs, batch, show_progress, many_mode, embedding_transform, partitions):
    """Fetch and embed paraphrase candidates through the API.

    Returns ``(embedded, paraphrases, semstamp_selection)``. The SemStamp selection
    is only set when SemStamp replenished candidate sets, which also selects rewrites.
    """

    semstamp_selection = None
    try:
        with ExitStack() as stack:
            client = stack.enter_context(api_client(read_api_key(api_key_file), endpoint))
            embedding_client = client
            if endpoint_embed is not None or api_key_embed_file is not None:
                embedding_client = stack.enter_context(
                    api_client(read_api_key(api_key_embed_file or api_key_file), endpoint_embed or endpoint))
            enable_embedding_cache(embedding_client, not no_cache)

            embedded, paraphrases = load_candidates(
                client, text, spans, sentences,
                paraphrase_model=paraphrase_model,
                embedding_model=embedding_model, embedding_batch_size=embedding_batch_size,
                candidates=candidates,
                # SemStamp replenishes candidates itself, below.
                max_candidate_sets=1 if scoring == 'semstamp' else max_candidate_sets,
                n_jobs=n_jobs,
                thinking_effort=thinking_effort,
                dimensions=dimensions,
                language=language,
                seed=seed,
                batch=batch,
                seeding=seeding if scoring in ('ordinary', 'contrastive') else None,
                lsh_bits=lsh_bits,
                lsh_margin=lsh_margin,
                progress=show_progress,
                many_mode=many_mode,
                embedding_client=embedding_client,
                embedding_transform=embedding_transform,
            )
            if scoring == 'semstamp' and max_candidate_sets > 1:
                from . import semstamp
                semstamp_selection = semstamp.replenish(
                    client, text, spans, embedded, paraphrases, partitions, language, beams,
                    candidates=candidates,
                    max_candidate_sets=max_candidate_sets, paraphrase_model=paraphrase_model,
                    embedding_model=embedding_model, dimensions=dimensions,
                    batch=batch, n_jobs=n_jobs, thinking_effort=thinking_effort,
                    progress=show_progress,
                    many_mode=many_mode,
                    embedding_client=embedding_client, embedding_batch_size=embedding_batch_size,
                    embedding_transform=embedding_transform,
                )
    except API_ERRORS as exc:
        raise click.ClickException(describe_api_error(exc)) from exc
    return embedded, paraphrases, semstamp_selection


def select_rewrites(text, spans, embedded, paraphrases, *, scoring, seeding, seed, pairing, one_sided, dimensions,
                    language, beams, lsh_bits, lsh_margin, fourier_bandwidth) -> tuple[str, Selection]:
    """Choose one candidate per sentence for ordinary, contrastive, or SemField scoring."""

    if scoring == 'semfield':
        return choose_rewrites(text, spans, embedded, paraphrases, scoring, dimensions, language,
                               one_sided=one_sided, beams=beams, semfield_key=semfield_key_vector(seed, dimensions))
    if seeding != 'positional':
        seeder = make_seeder(seeding, seed, dimensions, lsh_bits=lsh_bits, lsh_margin=lsh_margin,
                             fourier_bandwidth=fourier_bandwidth)
        return choose_seeded_rewrites(text, spans, embedded, paraphrases, scoring, language, seeder, seeding,
                                      one_sided, beams=beams)
    return choose_rewrites(text, spans, embedded, paraphrases, scoring, dimensions, language,
                           one_sided=one_sided, beams=beams, pairing=pairing or 'non-overlapping')


def embedding_result(selection: Selection, *, unpaired, observations, scoring, seeding, seed, pairing, alpha,
                     one_sided, lsh_bits, lsh_margin, fourier_bandwidth, embedding_transform) -> dict:
    """Assemble the statistics reported after embedding."""

    result = report_embedding(selection, unpaired, scoring, seed, alpha, one_sided=one_sided,
                              skipped=observations - len(selection.original_scores),
                              seeding=seeding, lsh_bits=lsh_bits, lsh_margin=lsh_margin,
                              fourier_bandwidth=fourier_bandwidth,
                              overlapping=(seeding == 'positional' and pairing == 'overlapping'
                                           and scoring == 'contrastive'))
    result['boundary_skipped'] = selection.boundary_skipped
    if embedding_transform is not None:
        result['blind_detection'].update(embedding_transform.metadata())
    if scoring != 'semfield':
        result['blind_detection'].update(seeding_metadata(
            seeding, lsh_bits=lsh_bits, lsh_margin=lsh_margin, fourier_bandwidth=fourier_bandwidth,
        ))
        if seeding == 'lsh':
            result['lsh_margin_fallbacks'] = selection.lsh_margin_fallbacks
    return result


def embed_text(
        input_file: Path,
        output_file: Path,
        *,
        scoring: str,
        seeding: str,
        seed: int,
        pairing: str | None,
        alpha: float,
        one_sided: bool,
        api_key_file: Path | None,
        endpoint: str | None,
        endpoint_embed: str | None,
        api_key_embed_file: Path | None,
        no_cache: bool,
        embedding_model: str,
        embedding_batch_size: int,
        dimensions: int,
        lsh_bits: int,
        lsh_margin: float,
        fourier_bandwidth: float,
        semstamp_bits: int,
        semstamp_margin: float,
        language: str,
        paraphrase_model: str,
        candidates: int,
        max_candidate_sets: int,
        thinking_effort: str,
        beams: int,
        n_jobs: int | str,
        batch: bool,
        prepared: tuple[list[Sentence | None], list[list[str]]] | None = None,
        show_progress: bool = True,
        many_mode: bool = False,
        embedding_transform: EmbeddingTransform | None = None,
        report_counts: bool = False,
) -> dict:
    """Watermark ``input_file``, write the result to ``output_file``, and return its statistics.

    ``prepared`` supplies already embedded candidates (from a collection batch), in
    which case no API requests are made. ``report_counts`` prints counts of skipped
    candidates, which collection runs summarize instead.
    """

    # Only collection runs tune their paraphrase concurrency (see collection.paraphrase_prefetcher).
    n_jobs = job_count(n_jobs)
    text, spans = read_sentences(input_file, language)
    unpaired, sentences = scored_sentences(spans, scoring, seeding, pairing)
    observations = observation_count(len(sentences), scoring, seeding, pairing)

    partitions = None
    if scoring == 'semstamp':
        from . import semstamp
        if len(sentences) < 2:
            raise click.ClickException('SemStamp requires at least two sentences.')
        partitions = semstamp.Partitions(dimensions, seed, semstamp_bits, semstamp_margin)

    # 1 + 2: paraphrase and embed (skipped for empty texts and prepared collections).
    embedded, paraphrases, semstamp_selection = [], [], None
    if prepared is not None:
        embedded, paraphrases = prepared
    elif observations:
        embedded, paraphrases, semstamp_selection = request_candidates(
            text, spans, sentences, scoring=scoring, seeding=seeding, seed=seed, api_key_file=api_key_file,
            endpoint=endpoint, endpoint_embed=endpoint_embed, api_key_embed_file=api_key_embed_file,
            no_cache=no_cache, embedding_model=embedding_model, embedding_batch_size=embedding_batch_size,
            dimensions=dimensions, lsh_bits=lsh_bits, lsh_margin=lsh_margin, language=language,
            paraphrase_model=paraphrase_model, candidates=candidates, max_candidate_sets=max_candidate_sets,
            thinking_effort=thinking_effort, beams=beams, n_jobs=n_jobs, batch=batch,
            show_progress=show_progress, many_mode=many_mode, embedding_transform=embedding_transform,
            partitions=partitions,
        )

    # 3: select rewrites.
    if scoring == 'semstamp':
        rendered, statistics = semstamp.embed(text, spans, embedded, paraphrases, partitions,
                                              language, alpha, beams, selection=semstamp_selection)
        write_output(output_file, rendered)
        if embedding_transform is not None:
            statistics['blind_detection'].update(embedding_transform.metadata())
        return statistics

    if observations:
        from .rewrites import prune_boundary_failures
        pruned = prune_boundary_failures(text, spans, embedded, paraphrases, language)
        rendered, selection = select_rewrites(
            text, spans, embedded, paraphrases, scoring=scoring, seeding=seeding, seed=seed, pairing=pairing,
            one_sided=one_sided, dimensions=dimensions, language=language, beams=beams, lsh_bits=lsh_bits,
            lsh_margin=lsh_margin, fourier_bandwidth=fourier_bandwidth,
        )
        selection.boundary_skipped += pruned
    else:
        rendered, selection = text, Selection('Contrast pair / contrastive', [], [], [], 0., 0.)
    write_output(output_file, rendered)

    result = embedding_result(
        selection, unpaired=unpaired, observations=observations, scoring=scoring, seeding=seeding, seed=seed,
        pairing=pairing, alpha=alpha, one_sided=one_sided, lsh_bits=lsh_bits, lsh_margin=lsh_margin,
        fourier_bandwidth=fourier_bandwidth, embedding_transform=embedding_transform,
    )
    if report_counts:
        click.echo(f'Candidates skipped to preserve sentence boundaries = {selection.boundary_skipped}', err=True)
        if scoring != 'semfield' and seeding == 'lsh':
            click.echo(f'Original sentences retained because of the LSH margin = {selection.lsh_margin_fallbacks}',
                       err=True)
    return result


# --------------------------------------------------------------------------------------------------
# Detection
# --------------------------------------------------------------------------------------------------

def empty_detection(*, scoring, seeding, seed, pairing, alpha, one_sided, unpaired, embedding_model, dimensions,
                    language, lsh_bits, lsh_margin, fourier_bandwidth, fourier_resamples, fourier_mc_method,
                    embedding_transform) -> dict:
    """Statistics for a text too short to yield any score."""

    statistics = detection_statistics([], 0., scoring, seed, alpha, unpaired, one_sided=one_sided)
    if uses_adjacent_pairs(scoring, seeding, pairing):
        statistics['score_unit'] = 'adjacent pair'
    statistics.update(embedding_model=embedding_model, dimensions=dimensions, language=language)
    if embedding_transform is not None:
        statistics.update(embedding_transform.metadata())
    statistics.update(seeding_metadata(
        seeding, lsh_bits=lsh_bits, lsh_margin=lsh_margin, fourier_bandwidth=fourier_bandwidth,
    ))
    if fourier_resamples > 1 and seeding == 'fourier' and scoring in ('ordinary', 'contrastive'):
        statistics.update(fourier_resamples=fourier_resamples, fourier_mc_method=fourier_mc_method)
    return statistics


def request_sentence_vectors(sentences, *, api_key_file, endpoint, endpoint_embed, api_key_embed_file, no_cache,
                             embedding_model, dimensions, batch, progress, many_mode, n_jobs, embedding_batch_size):
    """Embed the sentences of a text for detection."""

    api_key = read_api_key(api_key_embed_file or api_key_file)
    try:
        with api_client(api_key, endpoint_embed or endpoint) as client:
            enable_embedding_cache(client, not no_cache)
            return embed_vectors(client, sentences, embedding_model, dimensions, batch=batch, progress=progress,
                                 many_mode=many_mode, n_jobs=n_jobs, embedding_batch_size=embedding_batch_size)
    except API_ERRORS as exc:
        raise click.ClickException(describe_api_error(exc)) from exc


def detect_text(
        input_file: Path,
        output_file: Path | None,
        *,
        scoring: str,
        seeding: str,
        seed: int,
        pairing: str | None,
        alpha: float,
        one_sided: bool,
        api_key_file: Path | None,
        endpoint: str | None,
        endpoint_embed: str | None,
        api_key_embed_file: Path | None,
        no_cache: bool,
        embedding_model: str,
        embedding_batch_size: int,
        dimensions: int,
        lsh_bits: int,
        lsh_margin: float,
        fourier_bandwidth: float,
        semstamp_bits: int,
        semstamp_margin: float,
        language: str,
        align: bool,
        alignment_edits: int,
        alignment_drift: int,
        alignment_resamples: int,
        fourier_resamples: int,
        fourier_mc_method: str,
        n_jobs: int,
        batch: bool,
        prepared: PreparedDetection | list[Vector | None] | None = None,
        render: bool = True,
        defer_scoring: bool = False,
        show_progress: bool | None = None,
        many_mode: bool = False,
        embedding_transform: EmbeddingTransform | None = None,
) -> dict | partial[dict]:
    """Test ``input_file`` for a watermark and return the detection statistics.

    The report is written to ``output_file`` if given and printed if ``render`` is set.
    ``prepared`` supplies embeddings from a collection batch. With ``defer_scoring``,
    a callable that computes the statistics is returned instead, so collection runs
    can score documents in worker processes.
    """

    settings = dict(scoring=scoring, seeding=seeding, seed=seed, pairing=pairing, alpha=alpha, one_sided=one_sided,
                    dimensions=dimensions, language=language, embedding_model=embedding_model,
                    lsh_bits=lsh_bits, lsh_margin=lsh_margin, fourier_bandwidth=fourier_bandwidth,
                    fourier_resamples=fourier_resamples, fourier_mc_method=fourier_mc_method)

    def output_report(report: str) -> None:
        if output_file is not None:
            write_output(output_file, report)
        if render:
            click.echo(report, nl=False)

    # Work out which sentences are scored and whether their vectors are already known.
    if isinstance(prepared, PreparedDetection):
        vectors, sentence_count, unpaired = prepared
    else:
        _, spans = read_sentences(input_file, language)
        # Alignment searches over all sentences, so it never drops an unpaired one.
        unpaired = not align and has_unpaired_sentence(len(spans), scoring, seeding, pairing)
        if unpaired:
            spans.pop()
        sentence_count = len(spans)
        vectors = prepared

    if not sentence_count or (scoring == 'contrastive' and sentence_count < 2):
        statistics = empty_detection(**settings, unpaired=unpaired, embedding_transform=embedding_transform)
        output_report(render_detection(statistics))
        return statistics
    if scoring == 'semstamp' and sentence_count < 2:
        raise click.ClickException('SemStamp requires at least two sentences.')

    if vectors is None:
        vectors = request_sentence_vectors(
            [span.sent.strip() for span in spans], api_key_file=api_key_file, endpoint=endpoint,
            endpoint_embed=endpoint_embed, api_key_embed_file=api_key_embed_file, no_cache=no_cache,
            embedding_model=embedding_model, dimensions=dimensions, batch=batch,
            progress=render if show_progress is None else show_progress, many_mode=many_mode, n_jobs=n_jobs,
            embedding_batch_size=embedding_batch_size,
        )

    score_settings = dict(settings, unpaired=unpaired, align=align, alignment_edits=alignment_edits,
                          alignment_drift=alignment_drift, alignment_resamples=alignment_resamples,
                          semstamp_bits=semstamp_bits, semstamp_margin=semstamp_margin,
                          sentence_count=sentence_count)
    if embedding_transform is not None:
        vectors = embedding_transform.apply(vectors)
        score_settings['transform_metadata'] = embedding_transform.metadata()
    if defer_scoring:
        return partial(score_detection, vectors, **score_settings)

    statistics = score_detection(vectors, **score_settings, n_jobs=n_jobs)
    if render or output_file is not None:
        if scoring == 'semstamp':
            from .semstamp import render as render_semstamp
            output_report(render_semstamp(statistics))
        else:
            output_report(render_detection(statistics))
    return statistics


def watermark_scores(vectors, *, scoring, seeding, seed, pairing, dimensions, sentence_count, lsh_bits, lsh_margin,
                     fourier_bandwidth, fourier_resamples, fourier_mc_method):
    """Score the vectors against their keys.

    Returns ``(scores, null_sd, seeder, sign_contributions)``. The last two are only
    needed for Fourier Monte Carlo calibration.
    """

    if scoring == 'semfield':
        return *semfield_scores(vectors, semfield_key_vector(seed, dimensions)), None, None

    if seeding == 'lsh':
        seeder = SemanticLSH(seed, dimensions, lsh_bits, lsh_margin)
        return *seeder.score(vectors, scoring), seeder, None

    if seeding == 'fourier':
        seeder = FourierSeeding(seed, dimensions, fourier_bandwidth)
        if fourier_mc_method == 'sign' and fourier_resamples > 1:
            # Sign-flip calibration needs each coordinate's contribution to the score.
            contributions = [[0.] * dimensions, [0.] * dimensions]
            return *seeder.score(vectors, scoring, contributions), seeder, contributions
        return *seeder.score(vectors, scoring), seeder, None

    # Positional seeding: one independent random key per sentence.
    rng = random.Random(seed)
    key_vectors = (random_key_vector(rng, dimensions) for _ in range(sentence_count))
    if pairing == 'overlapping' and scoring == 'contrastive':
        scores, null_sd = grouped_scores(vectors, list(key_vectors), list(range(len(vectors))), scoring, dimensions)
    else:
        scores, null_sd = score_vectors(vectors, key_vectors, scoring, dimensions)
    return scores, null_sd, None, None


def score_detection(vectors, *, scoring, pairing, dimensions, language, embedding_model, seed, alpha, one_sided,
                    unpaired, align, alignment_edits, alignment_drift, alignment_resamples, seeding,
                    lsh_bits, lsh_margin, fourier_bandwidth, semstamp_bits, semstamp_margin, sentence_count,
                    n_jobs=1, fourier_resamples=1, fourier_mc_method='key', transform_metadata=None):
    """Compute detection statistics from sentence embeddings, without API calls or output."""

    model_metadata = dict(embedding_model=embedding_model, dimensions=dimensions, language=language)

    if align:
        statistics = detect_aligned(vectors, scoring, pairing, dimensions, seed, alpha, one_sided,
                                    alignment_edits, alignment_resamples, drift=alignment_drift, n_jobs=n_jobs)
        statistics.update(model_metadata, **(transform_metadata or {}))
        if pairing == 'overlapping':
            statistics.update(score_unit='adjacent pair')
        return statistics

    if scoring == 'semstamp':
        from .semstamp import Partitions
        partitions = Partitions(dimensions, seed, semstamp_bits, semstamp_margin)
        statistics = partitions.statistics(vectors, alpha)
        statistics.update(model_metadata, semstamp_bits=semstamp_bits, semstamp_margin=semstamp_margin)
        statistics.update(transform_metadata or {})
        return statistics

    scores, null_sd, seeder, contributions = watermark_scores(
        vectors, scoring=scoring, seeding=seeding, seed=seed, pairing=pairing, dimensions=dimensions,
        sentence_count=sentence_count, lsh_bits=lsh_bits, lsh_margin=lsh_margin,
        fourier_bandwidth=fourier_bandwidth, fourier_resamples=fourier_resamples,
        fourier_mc_method=fourier_mc_method,
    )
    statistics = detection_statistics(scores, null_sd, scoring, seed, alpha, unpaired, one_sided=one_sided)

    if seeding == 'fourier' and scoring in ('ordinary', 'contrastive') and fourier_resamples > 1:
        # Replace the normal-approximation p-value with a Monte Carlo one: the share of
        # random keys (or sign flips) scoring at least as extreme as the real key.
        statistics.update(fourier_resamples=fourier_resamples, fourier_mc_method=fourier_mc_method)
        if scores:
            if contributions is not None:
                hits = fourier_sign_flip_hits(contributions, fourier_resamples, one_sided)
            else:
                hits = seeder.comparison_hits(vectors, scoring, math.fsum(scores), fourier_resamples, one_sided)
            statistics['p_value'] = random_key_p_value(hits, fourier_resamples)
            statistics['rejected'] = statistics['p_value'] <= alpha

    statistics.update(model_metadata, **(transform_metadata or {}))
    if scoring != 'semfield':
        statistics.update(seeding_metadata(
            seeding, lsh_bits=lsh_bits, lsh_margin=lsh_margin, fourier_bandwidth=fourier_bandwidth,
        ))
    if uses_adjacent_pairs(scoring, seeding, pairing):
        statistics.update(score_unit='adjacent pair')

    observations = observation_count(sentence_count, scoring, seeding, pairing)
    if len(scores) != observations:
        statistics['unavailable_score_count'] = observations - len(scores)
    return statistics


# --------------------------------------------------------------------------------------------------
# Embedding transforms
# --------------------------------------------------------------------------------------------------

def fit_embedding_transform(inputs: tuple[Path, ...], output: Path, *, mode: str, api_key_file: Path | None,
                            endpoint: str | None, embedding_model: str, dimensions: int, language: str, n_jobs: int,
                            embedding_batch_size: int, max_sentences: int) -> dict:
    """Fit a centering or whitening transform on calibration texts and save it as JSON."""

    import json

    from tqdm import tqdm

    from .alignment import scoring_workers
    from .collection_batch import segment_document
    from .documents import atomic_text, read_documents
    from .embedding_transform import fit_transform

    try:
        click.echo('Reading calibration documents.', err=True)
        documents = [document for path in inputs for document in read_documents(path)]
        segment = partial(segment_document, language=language, scoring='ordinary', use_pairs=False)
        with scoring_workers(n_jobs, len(documents)) as pool:
            groups = pool.imap(segment, documents) if pool is not None else map(segment, documents)
            sentences = [
                sentence
                for group, _ in tqdm(groups, total=len(documents), desc='Splitting sentences', unit='document')
                for sentence in group if sentence]
        if len(sentences) < 2:
            raise click.ClickException('At least two calibration sentences are required.')

        # A fixed seed keeps the subsample, and therefore the transform, reproducible.
        if len(sentences) > max_sentences:
            sentences = random.Random(42).sample(sentences, max_sentences)
        click.echo(f'Embedding {len(sentences)} calibration sentences.', err=True)

        with api_client(read_api_key(api_key_file), endpoint) as client:
            enable_embedding_cache(client, True)
            vectors = embed_vectors(client, sentences, embedding_model, dimensions,
                                    n_jobs=n_jobs, embedding_batch_size=embedding_batch_size)
        click.echo(f'Fitting {mode} transform.', err=True)
        transform = fit_transform(vectors, mode, embedding_model)

        if len(transform['mean']) != dimensions:
            raise ValueError(f'The provider did not return {dimensions}-dimensional embeddings.')
        click.echo('Saving transform.', err=True)
        atomic_text(output, json.dumps(transform, allow_nan=False) + '\n')

    except API_ERRORS as exc:
        raise click.ClickException(describe_api_error(exc)) from exc
    return transform
