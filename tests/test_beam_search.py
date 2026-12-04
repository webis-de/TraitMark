import itertools
import json
import math
import random
import unittest
from contextlib import nullcontext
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


class BeamSearchTests(unittest.TestCase):
    def sentences(self, seed=1, count=4, dimensions=3):
        """Provide sentences for the test."""

        rng = random.Random(seed)
        return [scoring.Sentence(watermarking.random_key_vector(rng, dimensions),
                           [watermarking.random_key_vector(rng, dimensions) for _ in range(2)],
                           watermarking.random_key_vector(rng, dimensions)) for _ in range(count)]

    def z_score(self, selection):
        """Provide z score for the test."""

        count = len(selection.rewritten_scores)
        return (sum(selection.rewritten_scores) / (selection.rewrite_null_sd * math.sqrt(count))
                if count and selection.rewrite_null_sd else -math.inf)

    def test_wide_beam_matches_exhaustive_z_score_for_each_sign(self):
        """Check that wide beam matches exhaustive z score for each sign."""

        for sign in (1, -1):
            sentences = self.sentences()
            for sentence in sentences:
                sentence.key_vector = tuple(sign * value for value in sentence.key_vector)
            def oracle(indexes):
                """Provide oracle for the test."""

                total, variance = 0., 0.
                for i in range(0, len(sentences), 2):
                    a, b = sentences[i:i+2]
                    delta = [x-y for x, y in zip(a.candidates[indexes[i]], b.candidates[indexes[i+1]])]
                    total += sum(value * (r-s) for value, r, s in zip(delta, a.key_vector, b.key_vector))
                    variance += 2 * sum(value*value for value in delta) / 3
                return total / math.sqrt(variance) if variance else -math.inf
            exhaustive = max(oracle(indexes) for indexes in itertools.product(range(2), repeat=4))
            result = scoring.select_contrastive(sentences, 3, beams=16)
            greedy = scoring.select_contrastive(sentences, 3, beams=1)
            self.assertAlmostEqual(self.z_score(result), exhaustive)
            self.assertAlmostEqual(self.z_score(result), oracle(result.indexes))
            self.assertEqual(result.original_scores, greedy.original_scores)
            self.assertEqual(result.null_sd, greedy.null_sd)

    def test_lower_raw_score_can_produce_a_better_document_z_score(self):
        """Check that lower raw score can produce a better document z score."""

        sentences = self.sentences()
        greedy = scoring.select_contrastive(sentences, 3, beams=1)
        searched = scoring.select_contrastive(sentences, 3, beams=16)
        self.assertLess(sum(searched.rewritten_scores), sum(greedy.rewritten_scores))
        self.assertGreater(self.z_score(searched), self.z_score(greedy))
        self.assertLess(searched.rewrite_null_sd, greedy.rewrite_null_sd)

    def test_pruned_beam_retains_baseline_and_handles_empty_or_zero_variance(self):
        """Check that pruned beam retains baseline and handles empty or zero variance."""

        for seed in range(4):
            sentences = self.sentences(seed=seed, count=8)
            self.assertGreaterEqual(self.z_score(scoring.select_contrastive(sentences, 3, beams=2)),
                                    self.z_score(scoring.select_contrastive(sentences, 3, beams=1)))
        self.assertEqual(scoring.select_contrastive([], 3, beams=16).indexes, [])
        same = scoring.Sentence((1., 0.), [(1., 0.)], (1., 0.))
        selected = scoring.select_contrastive([same, same], 2, beams=16)
        self.assertEqual(selected.indexes, [0, 0])
        self.assertEqual(selected.rewrite_null_sd, 0.)
        with self.assertRaises(ValueError):
            scoring.select_contrastive([], 3, beams=0)

    def test_ordinary_selection_is_independent_of_beam_width(self):
        """Check that ordinary selection is independent of beam width."""

        text = 'First. Second.'
        spans = rewrites.sentence_spans(pysbd.Segmenter(language='en', char_span=True), text)
        sentences = self.sentences(count=2)
        candidates = [['First option.', 'First other.'], ['Second option.', 'Second other.']]
        for two_sided in (False, True):
            results = [watermarking.choose_rewrites(text, spans, sentences, candidates, 'ordinary', 3, 'en',
                                         one_sided=not two_sided, beams=width) for width in (1, 16)]
            self.assertEqual(results[0], results[1])

    def test_search_roundtrip_with_boundary_filtering_single_and_many(self):
        """Check that search roundtrip with boundary filtering single and many."""

        for many in (False, True):
            for two_sided in (False, True):
                with self.subTest(many=many, one_sided=not two_sided), TemporaryDirectory() as temporary:
                    root = Path(temporary)
                    source = root / ('input.jsonl' if many else 'input.txt')
                    output = root / ('output.jsonl' if many else 'output.txt')
                    text = 'First. Second. Third. Fourth. Unpaired.'
                    source.write_text(json.dumps({'id': 'doc', 'text': text}) + '\n' if many else text)
                    words = ('First', 'Second', 'Third', 'Fourth')
                    pools = [[f'{word} invalid. Extra.', f'{word} alternative.'] for word in words]
                    def embeddings(client, texts, *args, **kwargs):
                        """Provide embeddings for the test."""

                        return [scoring.unit([random.Random(item + str(i)).gauss(0, 1) for i in range(8)])
                                for item in texts]
                    args = ['-d', '8', '--seeding', 'positional'] + ([] if two_sided else ['--one-sided'])
                    embed_args = (['embed-many', str(source), str(output)] if many
                                  else ['embed', str(source), str(output)])
                    with patch.object(watermarking, 'api_client', side_effect=lambda *a: nullcontext(None)), \
                         patch.object(watermarking, 'generate_paraphrases', return_value=pools), \
                         patch.object(watermarking, 'embed_vectors', side_effect=embeddings), \
                         patch.object(watermarking, 'choose_rewrites', wraps=watermarking.choose_rewrites) as choose:
                        result = CliRunner().invoke(c.main, embed_args + args + ['--beams', '8', '-c', '2'])
                        self.assertEqual(result.exit_code, 0, result.output)
                        self.assertTrue(all(call.kwargs['beams'] == 8 for call in choose.call_args_list))
                        rewritten = json.loads(output.read_text())['text'] if many else output.read_text()
                        self.assertNotIn('Extra.', rewritten)
                        self.assertTrue(rewritten.endswith('Unpaired.'))
                        report = root / 'report.jsonl'
                        detect_args = (['detect-many', str(output), str(report)] if many else ['detect', str(output)])
                        detected = CliRunner().invoke(c.main, detect_args + args)
                        self.assertEqual(detected.exit_code, 0, detected.output)
                    for prefix in ('Z-score =', 'Two-sided p-value' if two_sided else 'One-sided p-value'):
                        line = next(line for line in detected.output.splitlines() if line.startswith(prefix))
                        self.assertIn(line, result.output)

    def test_resume_rejects_changed_beam_count(self):
        """Check that resume rejects changed beam count."""

        for option in ('--beams',):
            with self.subTest(option=option), TemporaryDirectory() as temporary:
                root = Path(temporary)
                source, output = root / 'input.jsonl', root / 'output.jsonl'
                source.write_text(''.join(json.dumps({'id': key, 'text': key}) + '\n' for key in ('first', 'second')))
                args = ['embed-many', str(source), str(output)]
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

    def test_beam_option_is_embedding_only_and_rejects_nonpositive_widths(self):
        """Check that beam option is embedding only and rejects nonpositive widths."""

        for command in ('embed', 'embed-many'):
            result = CliRunner().invoke(c.main, [command, '--help'])
            self.assertEqual(result.exit_code, 0, result.output)
            self.assertIn('--beams', result.output)
        for command in ('detect', 'detect-many'):
            result = CliRunner().invoke(c.main, [command, '--help'])
            self.assertNotIn('--beams', result.output)
        parameter = next(param for param in c.embed.params if param.name == 'beams')
        self.assertEqual(parameter.default, 16)
        with TemporaryDirectory() as temporary:
            source = Path(temporary) / 'input.txt'
            source.write_text('Sentence.')
            for value in ('0', '-1'):
                with patch.object(watermarking, 'api_client') as api:
                    result = CliRunner().invoke(c.main, ['embed', str(source), str(source.with_name('out.txt')), '--beams', value])
                self.assertEqual(result.exit_code, 2, result.output)
                api.assert_not_called()


if __name__ == '__main__':
    unittest.main()
