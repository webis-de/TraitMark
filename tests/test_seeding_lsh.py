import io
import csv
import json
import math
import random
import unittest
from collections import defaultdict
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pysbd
from click.testing import CliRunner

from posthoc_watermarking import watermarking
from posthoc_watermarking import cli as c
from posthoc_watermarking import rewrites
from posthoc_watermarking import scoring as scoring_module
from posthoc_watermarking.detection import complete_detection_statistics, detection_statistics
from posthoc_watermarking.seeding import SemanticLSH, normalized, seeding_metadata


class SemanticLSHTests(unittest.TestCase):
    def test_public_hashes_keyed_directions_and_margin(self):
        """Check that public hashes key vectors and margin."""

        first, second = SemanticLSH(42, 2, 1, .02), SemanticLSH(43, 2, 1, .02)
        self.assertEqual(first.planes, second.planes)
        self.assertEqual(first.signature([3, 4]), second.signature([3, 4]))
        self.assertEqual(first.key_vector(1), SemanticLSH(42, 2, 1).key_vector(1))
        self.assertNotEqual(first.key_vector(1), second.key_vector(1))
        self.assertNotEqual(first.key_vector(None), first.key_vector(0))
        self.assertEqual(first.key_vector(None), scoring_module.random_key_vector(random.Random(42), 2))
        self.assertAlmostEqual(math.hypot(*first.key_vector(0)), 1.)
        first.planes = ((1., 0.),)
        self.assertEqual(first.signature([1, 2]), first.signature([2, 4]))
        self.assertEqual(first.signature([1, 2]), first.signature([1.001, 1.999]))
        self.assertTrue(first.stable([1, 2]))
        self.assertFalse(first.stable([.001, 1]))
        self.assertEqual(first.signature([-1, 2]), 0)
        for vector in ([0, 0], [math.nan, 1], [math.inf, 1], [1]):
            with self.subTest(vector=vector), self.assertRaises(ValueError):
                first.signature(vector)
        for dimensions, bits, margin in ((0, 3, .02), (2, 0, .02), (2, 65, .02),
                                          (2, 3, -.1), (2, 3, 2), (2, 3, math.nan)):
            with self.subTest(dimensions=dimensions, bits=bits, margin=margin), self.assertRaises(ValueError):
                SemanticLSH(42, dimensions, bits, margin)

    def test_insertion_deletion_and_changed_anchor_recover_locally(self):
        """Check that insertion deletion and changed anchor recover locally."""

        hasher = SemanticLSH(42, 2, 2)
        hasher.planes = ((1., 0.), (0., 1.))
        a, b, c_, d, e, x = [normalized(v) for v in
                               ([1, 1], [1, -1], [-1, -1], [-1, 1], [2, 1], [1, -2])]
        original = [a, b, c_, d, e]
        inserted = [a, x, b, c_, d, e]
        deleted = [a, c_, d, e]
        self.assertEqual(hasher.chain(original)[1][-3:], hasher.chain(inserted)[1][-3:])
        self.assertEqual(hasher.chain(original)[1][-2:], hasher.chain(deleted)[1][-2:])
        self.assertEqual(hasher.score(original, 'contrastive')[0][-2:],
                         hasher.score(inserted, 'contrastive')[0][-2:])
        self.assertEqual(hasher.score(original, 'contrastive')[0][-1:],
                         hasher.score(deleted, 'contrastive')[0][-1:])
        changed = [a, d, c_, d, e]
        self.assertNotEqual(hasher.chain(original)[1][2], hasher.chain(changed)[1][2])
        self.assertEqual(hasher.chain(original)[1][3:], hasher.chain(changed)[1][3:])

    def test_scores_and_variance_group_colliding_anchors_and_overlapping_edges(self):
        """Check that scores and variance group colliding anchors and overlapping edges."""

        hasher = SemanticLSH(42, 2, 1)
        hasher.planes = ((1., 0.),)
        vectors = [normalized(v) for v in ([3, 1], [2, 1], [-1, 2], [1, 4], [5, 1])]
        for scoring in ('ordinary', 'contrastive'):
            with self.subTest(scoring=scoring):
                anchors, key_vectors = hasher.chain(vectors)
                coefficients = defaultdict(lambda: [0., 0.])
                if scoring == 'ordinary':
                    expected = [math.sumprod(v, r) for v, r in zip(vectors, key_vectors)]
                    terms = [(anchors[i], vectors[i]) for i in range(len(vectors))]
                else:
                    expected = [math.sumprod(scoring_module.difference(vectors[i-1], vectors[i]),
                                             scoring_module.difference(key_vectors[i-1], key_vectors[i]))
                                for i in range(1, len(vectors))]
                    terms = []
                    for i in range(1, len(vectors)):
                        delta = scoring_module.difference(vectors[i-1], vectors[i])
                        terms.extend([(anchors[i-1], delta), (anchors[i], tuple(-x for x in delta))])
                for anchor, coefficient in terms:
                    for j, value in enumerate(coefficient):
                        coefficients[anchor][j] += value
                expected_variance = sum(sum(x*x for x in vector) for vector in coefficients.values()) / 2
                scores, null_sd = hasher.score(vectors, scoring)
                self.assertEqual(scores, expected)
                self.assertAlmostEqual(null_sd**2 * len(scores), expected_variance)
                result = detection_statistics(scores, null_sd, scoring, 42, .01)
                self.assertAlmostEqual(result['null_mean_sd'], math.sqrt(expected_variance) / len(scores))
        self.assertEqual(hasher.score([], 'ordinary'), ([], 0.))
        self.assertEqual(hasher.score([vectors[0]], 'contrastive'), ([], 0.))
        self.assertEqual(hasher.chain([]), ([], []))

    def test_selection_seeds_from_emitted_candidate_and_falls_back_at_margin(self):
        """Check that selection seeds from emitted candidate and falls back at margin."""

        hasher = SemanticLSH(42, 2, 1, .1)
        hasher.planes = ((1., 0.),)
        original, selected = (1., 0.), (-1., 0.)
        alternatives = [(1., 0.), (-1., 0.)]
        expected = max(range(2), key=lambda i: math.sumprod(alternatives[i], hasher.key_vector(0)))
        indexes, chosen, fallbacks = hasher.select([original]*3,
                                                  [[selected], alternatives, [(0., 1.)]], 'ordinary', 1, beams=1)
        self.assertEqual(indexes, [0, expected, -1])
        self.assertEqual(chosen, [selected, alternatives[expected], original])
        self.assertEqual(fallbacks, 0)
        for sign in (1, -1):
            indexes, chosen, _ = hasher.select([original]*2, [[selected], alternatives], 'contrastive', sign, beams=1)
            self.assertEqual(chosen[0], original if indexes[0] == -1 else selected)
            objective = scoring_module.difference(hasher.key_vector(hasher.signature(chosen[0])), hasher.key_vector(None))
            expected = max(range(2), key=lambda i: sign * math.sumprod(alternatives[i], objective))
            self.assertEqual(chosen[1], alternatives[expected])

    def test_original_competes_when_stable_and_unstable_fallback_is_counted(self):
        hasher = SemanticLSH(42, 2, 1, .1)
        hasher.planes = ((1., 0.),)
        with patch.object(hasher, 'key_vector', return_value=(1., 0.)):
            for beams in (1, 4):
                with self.subTest(beams=beams):
                    indexes, chosen, fallbacks = hasher.select(
                        [(1., 0.), (0., 1.)], [[(-1., 0.)], [(0., -1.)]],
                        'ordinary', 1, beams=beams,
                    )
                    self.assertEqual(indexes, [-1, -1])
                    self.assertEqual(chosen, [(1., 0.), (0., 1.)])
                    self.assertEqual(fallbacks, 1)

    def test_boundary_rejection_recomputes_chain_and_preserves_candidate_pools(self):
        """Check that boundary rejection recomputes chain and preserves candidate pools."""

        text = 'Original. Second.'
        spans = rewrites.sentence_spans(pysbd.Segmenter(language='en', char_span=True), text)
        key_vector = SemanticLSH(42, 2).key_vector(None)
        opposite = tuple(-x for x in key_vector)
        paraphrases = [['Bad. Extra.', 'Good.'], ['Next.']]
        embedded = [scoring_module.Sentence(opposite, [key_vector, opposite], (0., 0.)),
                    scoring_module.Sentence(key_vector, [key_vector], (0., 0.))]
        with redirect_stdout(io.StringIO()):
            rendered, selection = watermarking.choose_seeded_rewrites(
                text, spans, embedded, paraphrases, 'ordinary', 'en', SemanticLSH(42, 2, margin=0.), 'lsh', True,
            )
        self.assertEqual(rendered, 'Good. Next.')
        self.assertEqual(paraphrases[0], ['Bad. Extra.', 'Good.'])
        expected, _ = SemanticLSH(42, 2).score([opposite, key_vector], 'ordinary')
        self.assertEqual(selection.rewritten_scores, expected)
        with redirect_stdout(io.StringIO()):
            rendered, selection = watermarking.choose_seeded_rewrites(
                text, spans, embedded, paraphrases, 'ordinary', 'en', SemanticLSH(42, 2, margin=1.), 'lsh', True,
            )
        self.assertEqual(rendered, text)
        self.assertEqual(selection.lsh_margin_fallbacks, 2)


class LSHCommandTests(unittest.TestCase):
    def test_roundtrip_single_and_many_with_both_methods_and_alternatives(self):
        """Check that roundtrip single and many with both methods and alternatives."""

        for scoring in ('ordinary', 'contrastive'):
            for many in (False, True):
                for two_sided in (False, True):
                    with self.subTest(scoring=scoring, many=many, one_sided=not two_sided), TemporaryDirectory() as temporary:
                        root = Path(temporary)
                        source = root / ('input.jsonl' if many else 'input.txt')
                        output = root / ('output.jsonl' if many else 'output.txt')
                        text = 'First. Second. Third.'
                        source.write_text(json.dumps({'id': 7, 'text': text}) + '\n' if many else text)
                        def embeddings(client, texts, *args, **kwargs):
                            """Provide embeddings for the test."""

                            return [normalized([random.Random(item + str(i)).gauss(0, 1) for i in range(8)])
                                    for item in texts]
                        args = ['--seeding', 'lsh', '--lsh-margin', '0', '--scoring', scoring, '-d', '8']
                        if not two_sided:
                            args += ['--one-sided']
                        embed_args = (['embed-many', str(source), str(output)] if many
                                      else ['embed', str(source), str(output)])
                        with patch.object(watermarking, 'api_client', side_effect=lambda *a: nullcontext(None)), \
                             patch.object(watermarking, 'generate_paraphrases', return_value=[
                                 [f'{word} option.', f'{word} alternative.'] for word in ('First', 'Second', 'Third')]), \
                             patch.object(watermarking, 'embed_vectors', side_effect=embeddings), \
                             patch.object(watermarking, 'report_embedding', wraps=watermarking.report_embedding) as report:
                            embedded = CliRunner().invoke(c.main, embed_args + args + ['-c', '2'])
                            self.assertEqual(embedded.exit_code, 0, embedded.output)
                            self.assertIn('dependent LSH scores', embedded.output)
                            if many:
                                self.assertNotIn('Paired improvement summary', embedded.output)
                                self.assertIn('Blind detection summary', embedded.output)
                            self.assertNotIn('Required sentences', embedded.output)
                            self.assertFalse(report.call_args.args[1])
                            reports = root / 'reports.jsonl'
                            detect_args = (['detect-many', str(output), str(reports)] if many
                                           else ['detect', str(output)])
                            detected = CliRunner().invoke(c.main, detect_args + args)
                            self.assertEqual(detected.exit_code, 0, detected.output)
                        for prefix in ('Z-score =', 'Two-sided p-value' if two_sided else 'One-sided p-value'):
                            line = next(line for line in detected.output.splitlines() if line.startswith(prefix))
                            self.assertIn(line, embedded.output)
                        count = 3 if scoring == 'ordinary' else 2
                        unit = 'sentence' if scoring == 'ordinary' else 'adjacent pair'
                        self.assertIn(f'Scored {unit} count = {count}', detected.output)
                        if many:
                            with reports.open() as stream:
                                stats = next(csv.DictReader(stream))
                            self.assertEqual(stats['id'], '7')
                            self.assertEqual(stats['score_unit'], unit)
                            self.assertEqual(int(stats['count']), count)
                            self.assertEqual(int(stats['lsh_bits']), 2)
                            self.assertEqual(float(stats['lsh_margin']), 0.)
                            self.assertEqual(stats['null_variance_mode'], 'grouped-directions')
                            self.assertIn(f'Total scored {unit} count = {count}', detected.output)

    def test_options_are_inherited_and_invalid_settings_fail_before_api(self):
        """Check that options are inherited and invalid settings fail before api."""

        for command in ('embed', 'detect', 'embed-many', 'detect-many'):
            help_result = CliRunner().invoke(c.main, [command, '--help'])
            for option in ('--seeding', '--lsh-bits', '--lsh-margin'):
                self.assertIn(option, help_result.output)
        with TemporaryDirectory() as temporary:
            source = Path(temporary) / 'input.txt'
            source.write_text('Text.')
            for option, value in (('--lsh-bits', '0'), ('--lsh-bits', '65'), ('--lsh-margin', 'nan'),
                                   ('--lsh-margin', 'inf'), ('--lsh-margin', '-1')):
                with self.subTest(option=option, value=value), patch.object(watermarking, 'api_client') as api:
                    args = ['detect', str(source), '--seeding', 'lsh', option, value]
                    result = CliRunner().invoke(c.main, args)
                    self.assertEqual(result.exit_code, 2, result.output)
                    api.assert_not_called()

    def test_resumption_preserves_metadata_and_rejects_changed_lsh_settings(self):
        """Check that resumption preserves metadata and rejects changed lsh settings."""

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, output = root / 'input.jsonl', root / 'output.jsonl'
            source.write_text(''.join(json.dumps({'id': key, 'text': key}) + '\n' for key in ('first', 'second')))
            args = ['detect-many', str(source), str(output), '--seeding', 'lsh', '--lsh-bits', '4']
            def detect(input_file, scoring, seed, alpha, lsh_bits, lsh_margin, **options):
                """Provide detect for the test."""

                if input_file.read_text() == 'second':
                    raise KeyboardInterrupt()
                stats = detection_statistics([.1], .5, scoring, seed, alpha)
                stats.update(seeding_metadata('lsh', lsh_bits=lsh_bits, lsh_margin=lsh_margin))
                return stats
            with patch.object(watermarking, 'detect_text', side_effect=detect):
                result = CliRunner().invoke(c.main, args)
            self.assertNotEqual(result.exit_code, 0)
            saved = output.read_bytes()
            for changed in (['--lsh-bits', '5'], ['--lsh-margin', '.1']):
                with patch.object(watermarking, 'detect_text') as callback:
                    result = CliRunner().invoke(c.main, args + changed, input='n\n')
                    callback.assert_not_called()
                    self.assertIn('Input or settings changed', result.output)
                    self.assertEqual(output.read_bytes(), saved)
            def complete(scoring, seed, alpha, **options):
                """Provide complete for the test."""

                return detection_statistics([.1], .5, scoring, seed, alpha)
            with patch.object(watermarking, 'detect_text', side_effect=complete) as callback:
                result = CliRunner().invoke(c.main, args + ['-y'])
            self.assertEqual(result.exit_code, 0, result.output)
            callback.assert_called_once()
            with output.open() as stream:
                for stats in csv.DictReader(stream):
                    self.assertEqual(stats['seeding'], 'lsh')
                    self.assertEqual(int(stats['lsh_bits']), 4)
                    self.assertEqual(stats['score_unit'], 'adjacent pair')
            self.assertFalse(list(root.glob('*.sqlite3')))

    def test_completing_statistics_preserves_lsh_mode(self):
        """Check that completing statistics preserves lsh mode."""

        options = {'scoring': 'contrastive', 'seed': 42, 'alpha': .01, 'seeding': 'lsh',
                   'lsh_bits': 5, 'lsh_margin': .1}
        statistics = complete_detection_statistics(None, options)
        self.assertEqual(statistics['score_unit'], 'adjacent pair')
        self.assertEqual(statistics['lsh_bits'], 5)
        self.assertTrue(statistics['null_sd_is_effective'])


if __name__ == '__main__':
    unittest.main()
