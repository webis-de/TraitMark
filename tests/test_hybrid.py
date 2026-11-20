import io
import itertools
import json
import math
import random
import unittest
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from statistics import fmean, variance
from tempfile import TemporaryDirectory
from unittest.mock import patch

from click.testing import CliRunner

from posthoc_watermarking import cli as c
from posthoc_watermarking.detection import detection_statistics, complete_detection_statistics


class HybridScoringTests(unittest.TestCase):
    def test_weighted_score_and_variance_include_cross_covariance(self):
        first, second = (1., 0.), (0., 1.)
        r_first, r_second = (.6, .8), (-.8, .6)
        ordinary = (math.sumprod(first, r_first) + math.sumprod(second, r_second)) / 2
        contrastive = math.sumprod(c.difference(first, second), c.difference(r_first, r_second))
        ordinary_variance, contrastive_variance, covariance = .25, 2., .5
        for weight in (0., .2, .5, .8, 1.):
            score, null_variance = c.hybrid_pair_score(first, second, r_first, r_second, 2, weight)
            self.assertAlmostEqual(score, (1-weight)*ordinary + weight*contrastive)
            expected = ((1-weight)**2 * ordinary_variance + weight**2 * contrastive_variance
                        + 2*weight*(1-weight)*covariance)
            self.assertAlmostEqual(null_variance, expected)
        self.assertAlmostEqual(c.hybrid_pair_score(first, second, r_first, r_second, 2, .5)[1], .8125)

    def test_analytic_variance_matches_random_direction_simulation(self):
        rng = random.Random(1234)
        first, second = c.random_direction(rng, 8), c.random_direction(rng, 8)
        scores = [c.hybrid_pair_score(first, second, c.random_direction(rng, 8),
                                     c.random_direction(rng, 8), 8, .35)[0] for _ in range(4000)]
        expected = c.hybrid_pair_score(first, second, first, second, 8, .35)[1]
        self.assertAlmostEqual(variance(scores), expected, delta=.08 * expected)
        self.assertAlmostEqual(fmean(scores), 0., delta=4 * math.sqrt(expected / len(scores)))

    def test_identical_embeddings_keep_ordinary_signal(self):
        vector = (1., 0.)
        score, null_variance = c.hybrid_pair_score(vector, vector, (1., 0.), (0., 1.), 2, .5)
        self.assertAlmostEqual(score, .25)
        self.assertAlmostEqual(null_variance, .0625)
        self.assertEqual(c.hybrid_pair_score(vector, vector, (1., 0.), (0., 1.), 2, 1.), (0., 0.))

    def sentences(self):
        rng = random.Random(23)
        return [c.Sentence(c.random_direction(rng, 4),
                           [c.random_direction(rng, 4) for _ in range(2)],
                           c.random_direction(rng, 4)) for _ in range(4)]

    def test_endpoint_weights_match_existing_methods(self):
        sentences = self.sentences()
        for beams in (1, 16):
            hybrid = c.select_hybrid(sentences, 4, contrastive_weight=1., beams=beams)
            contrastive = c.select_contrastive(sentences, 4, beams=beams)
            self.assertEqual(hybrid.indexes, contrastive.indexes)
            self.assertEqual(hybrid.original_scores, contrastive.original_scores)
            self.assertEqual(hybrid.rewritten_scores, contrastive.rewritten_scores)
            self.assertEqual(hybrid.rewrite_null_sd, contrastive.rewrite_null_sd)
            ordinary = c.select_ordinary(sentences, 4)
            hybrid = c.select_hybrid(sentences, 4, contrastive_weight=0., beams=beams)
            self.assertEqual(hybrid.indexes, ordinary.indexes)
            hybrid_stats = detection_statistics(hybrid.rewritten_scores, hybrid.rewrite_null_sd, 'hybrid', 42, .01)
            ordinary_stats = detection_statistics(ordinary.rewritten_scores, ordinary.rewrite_null_sd, 'ordinary', 42, .01)
            self.assertAlmostEqual(hybrid_stats['z_score'], ordinary_stats['z_score'])
            self.assertAlmostEqual(hybrid_stats['p_value'], ordinary_stats['p_value'])
        self.assertEqual(c.select_hybrid([], 4).indexes, [])
        for weight in (-.1, 1.1, math.nan):
            with self.assertRaises(ValueError):
                c.select_hybrid(sentences, 4, contrastive_weight=weight)

    def test_pair_greedy_and_document_beam_match_exhaustive_objectives(self):
        for sign in (1, -1):
            sentences = self.sentences()
            for sentence in sentences:
                sentence.direction = tuple(sign * value for value in sentence.direction)
            for weight in (.2, .5, .8):
                def oracle(indexes):
                    total, null_variance = 0., 0.
                    for i in range(0, 4, 2):
                        first, second = sentences[i:i+2]
                        a, b = first.candidates[indexes[i]], second.candidates[indexes[i+1]]
                        ordinary = sum(x*r + y*s for x, y, r, s in
                                       zip(a, b, first.direction, second.direction)) / 2
                        contrastive = sum((x-y)*(r-s) for x, y, r, s in
                                          zip(a, b, first.direction, second.direction))
                        norm_delta = sum((x-y)**2 for x, y in zip(a, b))
                        total += (1-weight)*ordinary + weight*contrastive
                        null_variance += ((1-weight)**2*.5 + 2*weight**2*norm_delta
                                          + weight*(1-weight)*norm_delta) / 4
                    return total, total / math.sqrt(null_variance)
                alternatives = list(itertools.product(range(2), repeat=4))
                greedy = c.select_hybrid(sentences, 4, contrastive_weight=weight, beams=1)
                searched = c.select_hybrid(sentences, 4, contrastive_weight=weight, beams=16)
                self.assertAlmostEqual(sum(greedy.rewritten_scores), max(oracle(path)[0] for path in alternatives))
                result_z = sum(searched.rewritten_scores) / (searched.rewrite_null_sd * math.sqrt(2))
                self.assertAlmostEqual(result_z, max(oracle(path)[1] for path in alternatives))


class HybridCommandTests(unittest.TestCase):
    def test_options_and_validation(self):
        for command in ('embed', 'detect', 'embed-many', 'detect-many'):
            result = CliRunner().invoke(c.main, [command, '--help'])
            self.assertEqual(result.exit_code, 0, result.output)
            self.assertIn('ordinary|contrastive|hybrid', result.output)
            self.assertIn('--contrastive-weight', result.output)
            parameter = next(param for param in c.main.commands[command].params if param.name == 'contrastive_weight')
            self.assertEqual(parameter.default, .5)
        with TemporaryDirectory() as temporary:
            source = Path(temporary) / 'input.txt'
            source.write_text('Sentence.')
            for value in ('-.1', '1.1', 'nan', 'inf'):
                with patch.object(c, 'api_client') as api:
                    result = CliRunner().invoke(c.main, ['detect', str(source), '--method', 'hybrid', '--contrastive-weight', value])
                self.assertEqual(result.exit_code, 2, result.output)
                api.assert_not_called()

    def test_embed_detect_roundtrip_both_alternatives_and_input_formats(self):
        for many in (False, True):
            for one_sided in (False, True):
                for weight in (0., .35, 1.):
                    with self.subTest(many=many, one_sided=one_sided, weight=weight), TemporaryDirectory() as temporary:
                        root = Path(temporary)
                        source = root / ('input.jsonl' if many else 'input.txt')
                        output = root / ('output.jsonl' if many else 'output.txt')
                        text = 'First. Second. Third. Fourth. Last.'
                        source.write_text(json.dumps({'id': 7, 'text': text}) + '\n' if many else text)
                        def embeddings(client, texts, *args, **kwargs):
                            return [c.unit([random.Random(item + str(i)).gauss(0, 1) for i in range(8)])
                                    for item in texts]
                        args = ['--no-batch', '--method', 'hybrid', '--contrastive-weight', str(weight), '-d', '8']
                        if one_sided:
                            args += ['--one-sided']
                        embed_args = (['embed-many', str(source), str(output)] if many
                                      else ['embed', str(source), '-o', str(output)])
                        pools = [[f'{word} alternative.', f'{word} another.'] for word in ('First', 'Second', 'Third', 'Fourth')]
                        with patch.object(c, 'api_client', side_effect=lambda *a: nullcontext(None)), \
                             patch.object(c, 'generate_paraphrases', return_value=pools), \
                             patch.object(c, 'embed_vectors', side_effect=embeddings):
                            embedded = CliRunner().invoke(c.main, embed_args + args + ['-c', '2'])
                            self.assertEqual(embedded.exit_code, 0, embedded.output)
                            rewritten = json.loads(output.read_text())['text'] if many else output.read_text()
                            self.assertTrue(rewritten.endswith('Last.'))
                            report = root / 'reports.jsonl'
                            detect_args = (['detect-many', str(output), str(report)] if many else ['detect', str(output)])
                            detected = CliRunner().invoke(c.main, detect_args + args)
                            self.assertEqual(detected.exit_code, 0, detected.output)
                        for prefix in ('Z-score =', 'One-sided p-value' if one_sided else 'Two-sided p-value',
                                       'Contrastive weight (lambda) ='):
                            line = next(line for line in detected.output.splitlines() if line.startswith(prefix))
                            self.assertIn(line, embedded.output)
                        if many:
                            stats = json.loads(report.read_text())
                            self.assertEqual(stats['contrastive_weight'], weight)
                            self.assertEqual(stats['count'], 2)
                            self.assertEqual(stats['score_unit'], 'pair')
                            self.assertEqual(stats['two_sided'], not one_sided)
                            self.assertTrue(stats['unpaired_sentence_excluded'])
                            self.assertEqual(stats['id'], 7)

    def test_single_sentence_has_no_complete_pair_and_retains_weight(self):
        with TemporaryDirectory() as temporary:
            source = Path(temporary) / 'input.txt'
            source.write_text('Only sentence.')
            args = dict(text_file=source, method='hybrid', api_key_file=None, endpoint=None,
                        embedding_model='model', dimensions=8, language='en', seed=42, alpha=.01,
                        no_batch=True, render=False, contrastive_weight=.3)
            with patch.object(c, 'api_client') as api:
                statistics = c.detect.callback(**args)
            api.assert_not_called()
            self.assertEqual(statistics['contrastive_weight'], .3)
            self.assertIsNone(statistics['p_value'])
            self.assertEqual(statistics['count'], 0)

    def test_weight_survives_reporting_and_changed_weight_rejects_resume(self):
        statistics = complete_detection_statistics(None, {'method': 'hybrid', 'seed': 42, 'alpha': .01,
                                                         'contrastive_weight': .2})
        self.assertEqual(statistics['contrastive_weight'], .2)
        selection = c.select_hybrid(HybridScoringTests().sentences(), 4, contrastive_weight=.2, beams=16)
        with redirect_stdout(io.StringIO()) as output:
            report = c.report_embedding(selection, False, 'hybrid', 42, .01, contrastive_weight=.2)
        self.assertEqual(report['blind_detection']['contrastive_weight'], .2)
        self.assertIn('Contrastive weight (lambda) = 0.2', output.getvalue())
        self.assertIn('Required pairs', output.getvalue())
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, output = root / 'input.jsonl', root / 'report.jsonl'
            source.write_text(''.join(json.dumps({'id': key, 'text': key}) + '\n' for key in ('first', 'second')))
            args = ['detect-many', str(source), str(output), '--method', 'hybrid', '--contrastive-weight', '.2', '--no-batch']
            def interrupted(text_file, method, seed, alpha, contrastive_weight, **options):
                if text_file.read_text() == 'second':
                    raise KeyboardInterrupt()
                return detection_statistics([.1], .5, method, seed, alpha, contrastive_weight=contrastive_weight)
            with patch.object(c.detect, 'callback', side_effect=interrupted):
                result = CliRunner().invoke(c.main, args)
            self.assertNotEqual(result.exit_code, 0)
            saved = output.read_bytes()
            with patch.object(c.detect, 'callback') as callback:
                result = CliRunner().invoke(c.main, args + ['--contrastive-weight', '.3'], input='n\n')
            callback.assert_not_called()
            self.assertIn('Input or settings changed', result.output)
            self.assertEqual(saved, output.read_bytes())
            def complete(method, seed, alpha, contrastive_weight, **options):
                return detection_statistics([.1], .5, method, seed, alpha, contrastive_weight=contrastive_weight)
            with patch.object(c.detect, 'callback', side_effect=complete) as callback:
                result = CliRunner().invoke(c.main, args + ['-y'])
            self.assertEqual(result.exit_code, 0, result.output)
            callback.assert_called_once()
            self.assertTrue(all(json.loads(line)['contrastive_weight'] == .2 for line in output.read_text().splitlines()))


if __name__ == '__main__':
    unittest.main()
