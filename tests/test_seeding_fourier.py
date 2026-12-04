import itertools
import csv
import json
import math
import random
import unittest
from contextlib import nullcontext, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pysbd
from click.testing import CliRunner

from posthoc_watermarking import watermarking
from posthoc_watermarking import cli, rewrites, scoring
from posthoc_watermarking.numba_kernels import fourier_comparison_hits, fourier_projected_hits, fourier_sign_hits
from posthoc_watermarking.seeding import FourierSearch, FourierSeeding, normalized


class FourierSeedingTests(unittest.TestCase):
    def test_packed_sign_sampler_counts_ties_and_ignores_padding(self):
        contributions = np.array([1., 2., -2., 1., -1., 0., 2., -2., 1.])
        patterns = np.array(list(itertools.product((0, 1), repeat=len(contributions))), dtype=np.uint8)
        packed = np.packbits(patterns, axis=1, bitorder='little')
        packed[:, -1] |= 0b11111110
        totals = [sum(value if bit else -value for bit, value in zip(pattern, contributions, strict=True))
                  for pattern in patterns]
        observed = sum(contributions)
        self.assertEqual(fourier_sign_hits(contributions, packed, True), sum(total >= observed for total in totals))
        self.assertEqual(fourier_sign_hits(contributions, packed, False),
                         sum(abs(total) >= abs(observed) for total in totals))

    def test_sign_flip_contributions_match_explicit_key_changes(self):
        vectors = [(1., 0.), (0., 1.), None, (0., -1.), (-1., 0.), (0., 1.)]
        seeder = FourierSeeding(42, 2)
        start_key, phases = seeder.start_key, seeder.phases
        for scoring_name in ('ordinary', 'contrastive'):
            contributions = [[0., 0.], [0., 0.]]
            observed, _ = seeder.score(vectors, scoring_name, contributions)
            for signs in itertools.product((-1, 1), repeat=4):
                seeder.start_key = tuple(sign * value for sign, value in zip(signs[:2], start_key))
                seeder.phases = tuple(phase + (math.pi if sign < 0 else 0.)
                                      for sign, phase in zip(signs[2:], phases))
                scores, _ = seeder.score(vectors, scoring_name)
                self.assertAlmostEqual(math.fsum(scores), math.sumprod(signs, sum(contributions, [])))
            self.assertAlmostEqual(math.fsum(observed), math.fsum(sum(contributions, [])))

    def test_random_fourier_kernel_matches_full_scoring_with_missing_sentences(self):
        vectors = [normalized([1., 2., 3.]), None, normalized([-1., 1., 2.]),
                   normalized([2., 1., -1.]), normalized([1., -3., 1.])]
        rng = np.random.default_rng(123)
        frequencies = rng.normal(size=(5, 3, 3))
        phases = rng.uniform(0., 2 * math.pi, size=(5, 3))
        starts = rng.normal(size=(5, 3))
        dense = np.asarray([vector if vector is not None else (0., 0., 0.) for vector in vectors])
        present = np.asarray([vector is not None for vector in vectors])
        for scoring_name in ('ordinary', 'contrastive'):
            scores = []
            for i in range(len(starts)):
                seeder = FourierSeeding(42, 3)
                seeder.frequencies = tuple(map(tuple, frequencies[i]))
                seeder.phases = tuple(phases[i])
                seeder.start_key = normalized(starts[i])
                observations, _ = seeder.score(vectors, scoring_name)
                scores.append(sum(observations))
            for one_sided in (True, False):
                threshold = .3
                expected = sum((score if one_sided else abs(score)) >= threshold for score in scores)
                actual = fourier_comparison_hits(dense, present, frequencies, phases, starts,
                                                 scoring_name == 'contrastive', one_sided, threshold)
                self.assertEqual(actual, expected)
                projections = frequencies @ dense[:-1].T
                projected = fourier_projected_hits(dense, present, projections, phases, starts,
                                                   scoring_name == 'contrastive', one_sided, threshold)
                self.assertEqual(projected, expected)

    def test_monte_carlo_p_value_and_default_approximation(self):
        vectors = [normalized([1., 2., 3.]), normalized([-2., 1., 1.])]
        settings = dict(scoring='ordinary', pairing=None, dimensions=3, language='en',
                        embedding_model='test', seed=42, alpha=.05, one_sided=False, unpaired=False,
                        align=False, alignment_edits=2, alignment_drift=2, alignment_resamples=999,
                        seeding='fourier', lsh_bits=2, lsh_margin=.01, fourier_bandwidth=.5,
                        semstamp_bits=3, semstamp_margin=.002, sentence_count=2)
        with patch.object(FourierSeeding, 'comparison_hits', return_value=1) as comparison:
            ordinary = watermarking.score_detection(vectors, **settings)
            comparison.assert_not_called()
            calibrated = watermarking.score_detection(vectors, **settings, fourier_resamples=99)
            self.assertEqual(calibrated['p_value'], .02)
            self.assertTrue(calibrated['rejected'])
            self.assertEqual(calibrated['fourier_resamples'], 99)
            self.assertEqual(calibrated['z_score'], ordinary['z_score'])
            self.assertIn('Fourier key calibration', watermarking.render_detection(calibrated))

    def test_fourier_resamples_in_single_and_collection_detection(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / 'input.txt'
            source.write_text('First. Second.')
            collection = root / 'input.jsonl'
            collection.write_text(json.dumps({'id': 'one', 'text': source.read_text()}) + '\n')
            report = root / 'report.csv'
            vectors = [normalized([1., 2., 3.]), normalized([-2., 1., 1.])]
            with patch.object(watermarking, 'api_client', return_value=nullcontext(None)), \
                 patch.object(watermarking, 'embed_vectors', return_value=vectors):
                runner = CliRunner()
                single = runner.invoke(cli.main, ['detect', str(source), '-d', '3', '-j', '1',
                                                   '--fourier-resamples', '9'])
                self.assertEqual(single.exit_code, 0, single.output)
                self.assertIn('Random comparison keys = 9', single.output)
                self.assertIn('p-value (Fourier key calibration)', single.output)
                many = runner.invoke(cli.main, ['detect-many', str(collection), str(report), '-d', '3', '-j', '1',
                                                 '--fourier-resamples', '9'])
                self.assertEqual(many.exit_code, 0, many.output)
                sign_flip = ['--fourier-mc-method', 'sign']
                single = runner.invoke(cli.main, ['detect', str(source), '-d', '3', '-j', '1',
                                                   '--fourier-resamples', '9', *sign_flip])
                self.assertEqual(single.exit_code, 0, single.output)
                self.assertIn('Random sign patterns = 9', single.output)
                self.assertIn('p-value (Fourier sign calibration)', single.output)
                sign_report = root / 'sign-flip.csv'
                many = runner.invoke(cli.main, ['detect-many', str(collection), str(sign_report), '-d', '3', '-j', '1',
                                                 '--fourier-resamples', '9', *sign_flip])
                self.assertEqual(many.exit_code, 0, many.output)
            with sign_report.open() as stream:
                result = next(csv.DictReader(stream))
            self.assertEqual(result['fourier_mc_method'], 'sign')
            self.assertEqual(result['fourier_resamples'], '9')
            self.assertGreaterEqual(float(result['p_value']), .1)
            with report.open() as stream:
                result = next(csv.DictReader(stream))
            self.assertEqual(result['fourier_resamples'], '9')
            self.assertGreaterEqual(float(result['p_value']), .1)
    def test_key_vectors_are_deterministic_normalized_and_contextual(self):
        """Check deterministic unit keys and previous-sentence conditioning."""

        vectors = [normalized([1., 2., 3.]), normalized([-2., 1., 1.]), normalized([1., -3., 2.])]
        first = FourierSeeding(42, 3, .5)
        same = FourierSeeding(42, 3, .5)
        other_seed = FourierSeeding(43, 3, .5)
        other_bandwidth = FourierSeeding(42, 3, 1.)

        self.assertEqual(first.chain(vectors), same.chain(vectors))
        self.assertNotEqual(first.key_vector(vectors[0]), other_seed.key_vector(vectors[0]))
        self.assertNotEqual(first.key_vector(vectors[0]), other_bandwidth.key_vector(vectors[0]))
        self.assertIsNone(first.key_vector(None))

        anchors, keys = first.chain(vectors)
        self.assertEqual(anchors, [0, 1, 2])
        self.assertEqual(keys[0], first.start_key)
        self.assertEqual(keys[1:], [first.key_vector(vector) for vector in vectors[:-1]])
        for key in keys:
            self.assertAlmostEqual(math.hypot(*key), 1.)
        self.assertNotEqual(keys[1], first.key_vector(vectors[1]))

    def test_invalid_dimensions_and_bandwidth_are_rejected(self):
        """Check Fourier seeding parameter validation."""

        for dimensions, bandwidth in ((1, .5), (0, .5), (3, 0.), (3, -1.),
                                      (3, math.inf), (3, math.nan)):
            with self.subTest(dimensions=dimensions, bandwidth=bandwidth), self.assertRaises(ValueError):
                FourierSeeding(42, dimensions, bandwidth)

    def test_scores_follow_the_previous_embedding_key_chain(self):
        """Check ordinary and contrastive scores against the generated key chain."""

        vectors = [normalized([1., 2., 3.]), normalized([-2., 1., 1.]), normalized([1., -3., 2.])]
        seeder = FourierSeeding(42, 3)
        _, keys = seeder.chain(vectors)

        ordinary, ordinary_sd = seeder.score(vectors, 'ordinary')
        self.assertEqual(ordinary, [math.sumprod(vector, key) for vector, key in zip(vectors, keys, strict=True)])
        self.assertGreater(ordinary_sd, 0.)

        contrastive, contrastive_sd = seeder.score(vectors, 'contrastive')
        expected = [math.sumprod(scoring.difference(left, right), scoring.difference(left_key, right_key))
                    for left, right, left_key, right_key in zip(
                        vectors[:-1], vectors[1:], keys[:-1], keys[1:], strict=True)]
        self.assertEqual(contrastive, expected)
        self.assertGreater(contrastive_sd, 0.)

    def test_beam_selection_matches_exhaustive_search_for_both_scores_and_signs(self):
        """Check wide Fourier beams find the best candidate sequence."""

        rng = random.Random(19)
        originals = [normalized([rng.gauss(0., 1.) for _ in range(3)]) for _ in range(4)]
        candidates = [[normalized([rng.gauss(0., 1.) for _ in range(3)]) for _ in range(2)]
                      for _ in originals]

        for scoring_name in ('ordinary', 'contrastive'):
            for sign in (1, -1):
                seeder = FourierSeeding(42, 3)

                def strength(vectors):
                    scores, null_sd = seeder.score(vectors, scoring_name)
                    return sign * sum(scores) / (null_sd * math.sqrt(len(scores))) if scores and null_sd else -math.inf

                expected = max(strength(vectors) for vectors in itertools.product(*candidates))
                indexes, chosen, fallback = seeder.select(originals, candidates, scoring_name, sign, beams=32)
                with self.subTest(scoring=scoring_name, sign=sign):
                    self.assertAlmostEqual(strength(chosen), expected)
                    self.assertEqual(chosen, [pool[index] for pool, index in zip(candidates, indexes, strict=True)])
                    self.assertEqual(fallback, 0)

    def test_exhausted_boundary_candidate_pool_falls_back_to_original(self):
        """Keep the original sentence when all its paraphrases alter segmentation."""

        text = 'Original. Second.'
        spans = rewrites.sentence_spans(pysbd.Segmenter(language='en', char_span=True), text)
        originals = [normalized([1., 0.]), normalized([0., 1.])]
        embedded = [
            scoring.Sentence(originals[0], [normalized([0., 1.])], (0., 0.)),
            scoring.Sentence(originals[1], [normalized([-1., 0.])], (0., 0.)),
        ]
        paraphrases = [['Bad. Extra.'], ['Next.']]

        with redirect_stdout(StringIO()):
            rendered, selection = rewrites.choose_seeded_rewrites(
                text, spans, embedded, paraphrases, 'ordinary', 'en', FourierSeeding(42, 2), 'fourier',
                one_sided=True,
            )

        self.assertEqual(rendered, 'Original. Next.')
        self.assertEqual(selection.indexes, [-1, 0])
        self.assertEqual(selection.boundary_skipped, 1)
        self.assertEqual(len(selection.original_scores), len(selection.rewritten_scores))
        self.assertEqual(len(selection.rewritten_scores), 2)

    def test_resuming_after_pruning_matches_fresh_search(self):
        """Check late boundary pruning, original fallback, and sign reset."""

        rng = random.Random(29)
        vectors = [normalized([rng.gauss(0., 1.) for _ in range(8)]) for _ in range(36)]
        originals = vectors[:9]
        candidates = [vectors[i:i + 3] for i in range(9, 36, 3)]
        seeder = FourierSeeding(42, 8)

        for scoring_name in ('ordinary', 'contrastive'):
            with self.subTest(scoring=scoring_name):
                search = FourierSearch(seeder, candidates, scoring_name, 3, originals=originals)
                search.select(1)
                search.discard(7, 1)
                search.discard(5, 2)
                for index in range(3):
                    search.discard(6, index)
                self.assertEqual(search.start, 5)

                reduced = [pool.copy() for pool in candidates]
                reduced[5].pop(2)
                reduced[6] = [originals[6]]
                reduced[7].pop(1)
                indexes, chosen, _ = search.select(1)
                fresh_indexes, fresh_chosen, _ = seeder.select(originals, reduced, scoring_name, 1, beams=3)
                fresh_indexes[6] = -1
                self.assertEqual(chosen, fresh_chosen)
                self.assertEqual(search.reported_indexes(indexes), fresh_indexes)

                search.reset()
                self.assertEqual(search.select(-1), seeder.select(originals, candidates, scoring_name, -1, beams=3))


if __name__ == '__main__':
    unittest.main()
