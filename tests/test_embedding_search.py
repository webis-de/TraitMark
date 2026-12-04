import io
import itertools
import json
import math
import random
import unittest
from contextlib import nullcontext, redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pysbd
from click.testing import CliRunner

from posthoc_watermarking import watermarking
from posthoc_watermarking import cli as c
from posthoc_watermarking import rewrites
from posthoc_watermarking import scoring
from posthoc_watermarking.detection import detection_statistics
from posthoc_watermarking.seeding import SemanticLSH, normalized


class BeamSearchTests(unittest.TestCase):
    def test_wide_beam_matches_exhaustive_document_scores_for_both_signs_and_methods(self):
        """Check that wide beam matches exhaustive document scores for both signs and methods."""

        rng = random.Random(13)
        originals = [normalized([rng.gauss(0, 1) for _ in range(3)]) for _ in range(4)]
        candidates = [[normalized([rng.gauss(0, 1) for _ in range(3)]) for _ in range(2)]
                      for _ in originals]
        hasher = SemanticLSH(42, 3, margin=0.)
        improvements = 0
        for scoring in ('ordinary', 'contrastive'):
            for sign in (1, -1):
                def strength(vectors):
                    """Provide strength for the test."""

                    scores, sd = hasher.score(vectors, scoring)
                    return sign * sum(scores) / (sd * math.sqrt(len(scores))) if scores and sd else -math.inf
                pools = [pool + [original] for pool, original in zip(candidates, originals)]
                exhaustive = max(strength(vectors) for vectors in itertools.product(*pools))
                indexes, selected, fallback = hasher.select(originals, candidates, scoring, sign, beams=81)
                greedy = hasher.select(originals, candidates, scoring, sign, beams=1)
                with self.subTest(scoring=scoring, sign=sign):
                    self.assertAlmostEqual(strength(selected), exhaustive)
                    self.assertGreaterEqual(strength(selected), strength(greedy[1]))
                    self.assertEqual(selected, [original if i == -1 else pool[i]
                                                for pool, original, i in zip(candidates, originals, indexes)])
                    self.assertEqual(fallback, 0)
                    improvements += strength(selected) > strength(greedy[1]) + 1e-10
        self.assertGreater(improvements, 0)

    def test_pruned_search_keeps_greedy_baseline_and_handles_fallbacks(self):
        """Check that pruned search keeps greedy baseline and handles fallbacks."""

        rng = random.Random(21)
        for scoring in ('ordinary', 'contrastive'):
            for sign in (1, -1):
                originals = [normalized([rng.gauss(0, 1) for _ in range(8)]) for _ in range(8)]
                candidates = [[normalized([rng.gauss(0, 1) for _ in range(8)]) for _ in range(3)]
                              for _ in originals]
                candidates[3] = []
                hasher = SemanticLSH(42, 8, margin=0.)
                greedy = hasher.select(originals, candidates, scoring, sign, beams=1)
                result = hasher.select(originals, candidates, scoring, sign, beams=2)
                scores, sd = hasher.score(result[1], scoring)
                old_scores, old_sd = hasher.score(greedy[1], scoring)
                self.assertGreaterEqual(sign * sum(scores) / sd, sign * sum(old_scores) / old_sd)
                self.assertEqual(result[0][3], -1)
                self.assertEqual(result[1][3], originals[3])
                self.assertEqual(result[2], 0)
        self.assertEqual(hasher.select([], [], 'ordinary', 1), ([], [], 0))
        with self.assertRaises(ValueError):
            hasher.select([], [], 'ordinary', 1, beams=0)
        # Identical vectors and key vectors produce zero-variance completions.
        vector = normalized([1.] * 8)
        result = hasher.select([vector] * 3, [[vector]] * 3, 'contrastive', 1)
        self.assertEqual(result[0], [0, 0, 0])


class AdaptiveSamplingTests(unittest.TestCase):
    def setup_pools(self, text, paraphrases, vectors):
        """Provide setup pools for the test."""

        spans = rewrites.sentence_spans(pysbd.Segmenter(language='en', char_span=True), text)
        embedded = [scoring.Sentence((1., 0.), pool.copy(), (1., 0.)) for pool in vectors]
        return spans, [pool.copy() for pool in paraphrases], embedded

    def replenish(self, text, spans, paraphrases, embedded, **options):
        """Provide replenish for the test."""

        settings = dict(candidates=2, max_candidate_sets=4, paraphrase_model='paraphraser',
                        embedding_model='embedder', dimensions=2, language='en', batch=False,
                        n_jobs=3, thinking_effort='none')
        settings.update(options)
        with redirect_stderr(io.StringIO()):
            rewrites.replenish_candidates(None, text, spans, paraphrases, embedded, **settings)

    def test_only_deficient_sentence_is_replenished_and_stops_when_sufficient(self):
        """Check that only deficient sentence is replenished and stops when sufficient."""

        for batch in (False,):
            with self.subTest(batch=batch):
                text = 'First. Second. Third.'
                spans, paraphrases, embedded = self.setup_pools(
                    text, [['Good.', 'Good.', 'Bad. Extra.'], ['Other.', 'Different.']],
                    [[(1., 0.)]*3, [(1., 0.)]*2])
                # The third, unscored sentence must still participate in boundary validation.
                with patch.object(rewrites, 'generate_paraphrases', return_value=[
                         ['Good.', 'First.', 'New.', 'New.']]) as generate, \
                     patch.object(rewrites, 'embed_vectors', return_value=[(0., 1.)]) as embed:
                    self.replenish(text, spans, paraphrases, embedded, batch=batch)
                generate.assert_called_once()
                self.assertEqual(generate.call_args.args[1], ['First.'])
                self.assertEqual(generate.call_args.kwargs['batch'], batch)
                self.assertEqual(generate.call_args.kwargs['n_jobs'], 3)
                self.assertEqual(generate.call_args.kwargs['thinking_effort'], 'none')
                self.assertEqual(embed.call_args.args[1], ['New.'])
                self.assertEqual(embed.call_args.kwargs['batch'], batch)
                self.assertEqual(paraphrases[0], ['Good.', 'Good.', 'Bad. Extra.', 'New.'])
                self.assertEqual(len(embedded[0].candidates), 4)
                self.assertEqual(paraphrases[1], ['Other.', 'Different.'])

    def test_margin_filter_triggers_extra_sets_and_preserves_vector_alignment(self):
        """Check that margin filter triggers extra sets and preserves vector alignment."""

        text = 'Original.'
        spans, paraphrases, embedded = self.setup_pools(text, [['Near.']], [[(0., 1.)]])
        hasher = SemanticLSH(42, 2, 1, .2)
        hasher.planes = ((1., 0.),)
        with patch.object(rewrites, 'generate_paraphrases', side_effect=[[['Stable.']], [['Another.']]]) as generate, \
             patch.object(rewrites, 'embed_vectors', side_effect=[[(1., 0.)], [(-1., 0.)]]) as embed:
            self.replenish(text, spans, paraphrases, embedded, hasher=hasher, max_candidate_sets=5)
        self.assertEqual(generate.call_count, 2)
        self.assertEqual(embed.call_count, 2)
        self.assertEqual(paraphrases[0], ['Near.', 'Stable.', 'Another.'])
        self.assertEqual(embedded[0].candidates, [(0., 1.), (1., 0.), (-1., 0.)])

    def test_cap_applies_to_initial_plus_extra_sets_and_duplicates_are_not_reembedded(self):
        """Check that cap applies to initial plus extra sets and duplicates are not reembedded."""

        text = 'Original. Next.'
        spans, paraphrases, embedded = self.setup_pools(text, [['Same.']], [[(1., 0.)]])
        with patch.object(rewrites, 'generate_paraphrases', return_value=[['Same.', 'Original.']]) as generate, \
             patch.object(rewrites, 'embed_vectors') as embed:
            self.replenish(text, spans, paraphrases, embedded, max_candidate_sets=3)
        self.assertEqual(generate.call_count, 2)
        embed.assert_not_called()
        self.assertEqual(paraphrases, [['Same.']])
        with patch.object(rewrites, 'generate_paraphrases') as generate, patch.object(rewrites, 'embed_vectors') as embed:
            self.replenish(text, spans, paraphrases, embedded, max_candidate_sets=1)
        generate.assert_not_called()
        embed.assert_not_called()

    def test_contextually_merged_candidate_does_not_satisfy_target(self):
        """Check that contextually merged candidate does not satisfy target."""

        text = 'Original. Next.'
        spans, paraphrases, embedded = self.setup_pools(text, [['Missing punctuation']], [[(1., 0.)]])
        with patch.object(rewrites, 'generate_paraphrases', return_value=[['Good.']]) as generate, \
             patch.object(rewrites, 'embed_vectors', return_value=[(1., 0.)]):
            self.replenish(text, spans, paraphrases, embedded, candidates=1, max_candidate_sets=2)
        generate.assert_called_once()

    def test_interruption_during_additional_sampling_propagates(self):
        """Check that interruption during additional sampling propagates."""

        text = 'Original.'
        spans, paraphrases, embedded = self.setup_pools(text, [[]], [[]])
        with patch.object(rewrites, 'generate_paraphrases', side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            self.replenish(text, spans, paraphrases, embedded)


class SearchCommandTests(unittest.TestCase):
    def test_embed_commands_have_options_and_reject_nonpositive_values_before_api(self):
        """Check that embed commands have options and reject nonpositive values before api."""

        for command in ('embed', 'embed-many'):
            result = CliRunner().invoke(c.main, [command, '--help'])
            self.assertIn('--beams', result.output)
            self.assertIn('--max-candidate-sets', result.output)
        for command in ('detect', 'detect-many'):
            result = CliRunner().invoke(c.main, [command, '--help'])
            self.assertNotIn('--beams', result.output)
            self.assertNotIn('--max-candidate-sets', result.output)
        with TemporaryDirectory() as temporary:
            source = Path(temporary) / 'input.txt'
            source.write_text('Sentence.')
            for option in ('--beams', '--max-candidate-sets'):
                for value in ('0', '-1'):
                    with patch.object(watermarking, 'api_client') as api:
                        result = CliRunner().invoke(c.main, ['embed', str(source), option, value])
                    self.assertEqual(result.exit_code, 2, result.output)
                    api.assert_not_called()

    def test_adaptive_embedding_and_detection_roundtrip_for_single_and_many(self):
        """Check that adaptive embedding and detection roundtrip for single and many."""

        for many in (False, True):
            with self.subTest(many=many), TemporaryDirectory() as temporary:
                root = Path(temporary)
                source = root / ('input.jsonl' if many else 'input.txt')
                output = root / ('output.jsonl' if many else 'output.txt')
                text = 'First. Second. Third.'
                source.write_text(json.dumps({'id': 'doc', 'text': text}) + '\n' if many else text)
                def embeddings(client, texts, *args, **kwargs):
                    """Provide embeddings for the test."""

                    return [normalized([random.Random(item + str(i)).gauss(0, 1) for i in range(8)])
                            for item in texts]
                pools = [[f'{word} option.'] for word in ('First', 'Second', 'Third')]
                extra = [[f'{word} another.'] for word in ('First', 'Second', 'Third')]
                shared = ['--seeding', 'lsh', '--lsh-margin', '0', '-d', '8']
                args = (['embed-many', str(source), str(output)] if many
                        else ['embed', str(source), str(output)])
                with patch.object(watermarking, 'api_client', side_effect=lambda *a: nullcontext(None)), \
                     patch.object(watermarking, 'generate_paraphrases', side_effect=[pools, extra]) as generate, \
                     patch.object(watermarking, 'embed_vectors', side_effect=embeddings) as embed, \
                     patch.object(rewrites, 'generate_paraphrases', generate), \
                     patch.object(rewrites, 'embed_vectors', embed), \
                     patch.object(watermarking, 'choose_seeded_rewrites', wraps=watermarking.choose_seeded_rewrites) as choose:
                    result = CliRunner().invoke(c.main, args + shared + [
                        '-c', '2', '--max-candidate-sets', '3', '--beams', '8'])
                    self.assertEqual(result.exit_code, 0, result.output)
                    self.assertEqual(generate.call_count, 2)
                    self.assertEqual(embed.call_count, 2)
                    self.assertEqual(choose.call_args.kwargs['beams'], 8)
                    self.assertIn('candidate set 2/3', result.output)
                    self.assertNotIn('candidate set 3/3', result.output)
                    report = root / 'reports.jsonl'
                    args = (['detect-many', str(output), str(report)] if many else ['detect', str(output)])
                    detected = CliRunner().invoke(c.main, args + shared)
                    self.assertEqual(detected.exit_code, 0, detected.output)
                for prefix in ('Z-score =', 'Two-sided p-value'):
                    line = next(line for line in detected.output.splitlines() if line.startswith(prefix))
                    self.assertIn(line, result.output)

    def test_resume_rejects_changed_search_or_sampling_settings(self):
        """Check that resume rejects changed search or sampling settings."""

        for option in ('--beams', '--max-candidate-sets'):
            with self.subTest(option=option), TemporaryDirectory() as temporary:
                root = Path(temporary)
                source, output = root / 'input.jsonl', root / 'output.jsonl'
                source.write_text(''.join(json.dumps({'id': key, 'text': key}) + '\n' for key in ('first', 'second')))
                args = ['embed-many', str(source), str(output), '--seeding', 'lsh']
                def callback(input_file, output_file, **options):
                    """Provide callback for the test."""

                    if input_file.read_text() == 'second':
                        raise KeyboardInterrupt()
                    output_file.write_text('Rewritten.')
                    return {'blind_detection': detection_statistics([.1], .5, 'contrastive', 42, .01),
                            'paired_comparison': None, 'original_mean': None, 'rewritten_mean': None,
                            'unpaired_sentence_copied': False}
                with patch.object(watermarking, 'embed_text', side_effect=callback):
                    result = CliRunner().invoke(c.main, args)
                self.assertNotEqual(result.exit_code, 0)
                saved = output.read_bytes()
                with patch.object(watermarking, 'embed_text') as callback:
                    result = CliRunner().invoke(c.main, args + [option, '2'], input='n\n')
                callback.assert_not_called()
                self.assertIn('Input or settings changed', result.output)
                self.assertEqual(saved, output.read_bytes())


if __name__ == '__main__':
    unittest.main()
