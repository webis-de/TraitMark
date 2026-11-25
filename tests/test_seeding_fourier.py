import itertools
import math
import random
import unittest
from contextlib import redirect_stdout
from io import StringIO

import pysbd

from posthoc_watermarking import rewrites, scoring
from posthoc_watermarking.seeding import FourierSearch, FourierSeeding, normalized


class FourierSeedingTests(unittest.TestCase):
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
