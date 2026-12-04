import json
import csv
import math
import unittest
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from click.testing import CliRunner

from posthoc_watermarking import watermarking
from posthoc_watermarking import cli, semstamp
from posthoc_watermarking.scoring import Sentence
from posthoc_watermarking.rewrites import read_sentences


class SemStampTests(unittest.TestCase):
    def test_partition_hit_statistic_and_missing_embeddings(self):
        """Check that partition hit statistic and missing embeddings."""

        partitions = semstamp.Partitions(2, 42, bits=2, margin=0)
        vectors = [(1., 0.), (0., 1.), None, (-1., 0.)]
        hits = partitions.hits(vectors)
        self.assertEqual(len(hits), 1)
        stats = partitions.statistics(vectors, .01)
        self.assertEqual(stats['green_count'], sum(hits))
        self.assertAlmostEqual(stats['z_score'], (hits[0] - .25) / math.sqrt(.25 * .75))
        self.assertFalse(stats['two_sided'])

    def test_embed_detect_and_batch_share_partition_settings(self):
        """Check that embed detect and batch share partition settings."""

        with TemporaryDirectory() as directory:
            root = Path(directory)
            original, output = root / 'in.txt', root / 'out.txt'
            original.write_text('First sentence. Second sentence. Third sentence.')
            vector = (1., 0.)
            def candidates(client, text, spans, sentences, **options):
                """Provide candidates for the test."""

                paraphrases = [[s] for s in sentences]
                return [Sentence(vector, [vector], vector) for _ in sentences], paraphrases
            def embeddings(client, texts, model, dimensions, **options):
                """Provide embeddings for the test."""

                return [vector] * len(texts)
            runner = CliRunner()
            common = ['--scoring', 'semstamp', '--dimensions', '2', '--seed', '7']
            with patch.object(watermarking, 'api_client', return_value=nullcontext(object())), \
                    patch.object(watermarking, 'load_candidates', side_effect=candidates), \
                    patch.object(watermarking, 'embed_vectors', side_effect=embeddings):
                result = runner.invoke(cli.main, ['embed', str(original), str(output), *common])
                self.assertEqual(result.exit_code, 0, result.output)
                self.assertEqual(output.read_text(), original.read_text())
                self.assertIn('Green transitions', result.output)
                self.assertIn('Positions without a green paraphrase = 2/2', result.output)
                result = runner.invoke(cli.main, ['detect', str(output), *common])
                self.assertEqual(result.exit_code, 0, result.output)
                self.assertIn('Scored transition count = 2', result.output)
                source, scores = root / 'in.jsonl', root / 'scores.csv'
                source.write_text(json.dumps({'id': 'one', 'text': original.read_text()}) + '\n')
                watermarked = root / 'watermarked.jsonl'
                result = runner.invoke(cli.main, ['embed-many', str(source), str(watermarked), *common, '-y'])
                self.assertEqual(result.exit_code, 0, result.output)
                self.assertIn('Positions without a green paraphrase = 2/2 (100.0%)', result.output)
                self.assertEqual(json.loads(watermarked.read_text())['text'], original.read_text())
                result = runner.invoke(cli.main, ['detect-many', str(watermarked), str(scores), *common, '-y'])
                self.assertEqual(result.exit_code, 0, result.output)
                with scores.open() as stream:
                    row = next(csv.DictReader(stream))
                self.assertEqual(int(row['count']), 2)
                self.assertEqual(row['score_unit'], 'transition')
                self.assertEqual(row['scoring'], 'semstamp')
                self.assertEqual(row['two_sided'], 'False')

    def test_requires_two_sentences(self):
        """Check that requires two sentences."""

        with TemporaryDirectory() as directory:
            source = Path(directory) / 'text.txt'
            source.write_text('One sentence.')
            result = CliRunner().invoke(cli.main, ['detect', str(source), '--scoring', 'semstamp'])
            self.assertIn('at least two sentences', result.output)

    def test_ignores_external_seeding(self):
        """Produce the same SemStamp output for every seeding option."""

        with TemporaryDirectory() as directory:
            root = Path(directory)
            text_file, collection = root / 'in.txt', root / 'in.jsonl'
            text = 'First. Second.'
            text_file.write_text(text)
            collection.write_text(json.dumps({'id': 'one', 'text': text}) + '\n')
            output = root / 'out'
            runner = CliRunner()
            with patch.object(watermarking, 'api_client', return_value=nullcontext(None)), \
                    patch.object(watermarking, 'generate_paraphrases', return_value=[['First.'], ['Second.']]), \
                    patch.object(watermarking, 'embed_vectors', side_effect=lambda _, texts, *a, **kw: [(1., 0.)] * len(texts)):
                for command in ('embed', 'detect', 'embed-many', 'detect-many'):
                    source = collection if command.endswith('-many') else text_file
                    args = [command, str(source), str(output), '--scoring', 'semstamp', '-d', '2', '--yes']
                    expected = runner.invoke(cli.main, args)
                    self.assertEqual(expected.exit_code, 0, expected.output)
                    baseline = output.read_bytes()
                    for seeding in ('positional', 'lsh', 'fourier'):
                        with self.subTest(command=command, seeding=seeding):
                            result = runner.invoke(cli.main, args + ['--seeding', seeding])
                            self.assertEqual(result.exit_code, 0, result.output)
                            self.assertEqual(output.read_bytes(), baseline)

    def test_embed_many_resamples_through_cli(self):
        """Check that embed many resamples through cli."""

        with TemporaryDirectory() as directory:
            root = Path(directory)
            source, output = root / 'in.jsonl', root / 'out.jsonl'
            source.write_text(json.dumps({'id': 'one', 'text': 'First. Second.'}) + '\n')
            vector = (1., 0.)
            def candidates(client, text, spans, sentences, **options):
                """Provide candidates for the test."""

                return ([Sentence(vector, [vector], vector) for _ in sentences], [[s] for s in sentences])
            with patch.object(watermarking, 'api_client', return_value=nullcontext(object())), \
                    patch.object(watermarking, 'load_candidates', side_effect=candidates), \
                    patch.object(semstamp, 'generate_paraphrases', return_value=[['Second.']]) as generate:
                result = CliRunner().invoke(cli.main, [
                    'embed-many', str(source), str(output), '--scoring', 'semstamp', '--dimensions', '2',
                    '--max-candidate-sets', '2', '-y',
                ])
            self.assertEqual(result.exit_code, 0, result.output)
            self.assertEqual(generate.call_count, 1)
            self.assertEqual(generate.call_args.args[1], ['Second.'])

    def test_selects_green_paraphrase(self):
        """Check that selects green paraphrase."""

        partitions = semstamp.Partitions(2, 42, bits=2, margin=0)
        vectors = [(math.cos(i / 100), math.sin(i / 100)) for i in range(629)]
        anchor = next(v for v in vectors if any(partitions.signature(x) in partitions.green(
            partitions.signature(v)) for x in vectors))
        green = next(v for v in vectors if partitions.signature(v) in partitions.green(
            partitions.signature(anchor)))
        red = next(v for v in vectors if partitions.signature(v) not in partitions.green(
            partitions.signature(anchor)))
        with TemporaryDirectory() as directory:
            source = Path(directory) / 'text.txt'
            source.write_text('First sentence. Original sentence.')
            text, spans = read_sentences(source, 'en')
            embedded = [Sentence(anchor, [anchor], anchor), Sentence(red, [green], anchor)]
            rendered, chosen, missing = semstamp.choose(text, spans, embedded,
                                                 [['First sentence.'], ['Changed sentence.']],
                                                 partitions, 'en', 5)
        self.assertEqual(rendered, 'First sentence. Changed sentence.')
        self.assertEqual(partitions.hits(chosen), [1])
        self.assertEqual(missing, [])

    def test_original_is_not_counted_as_a_green_paraphrase(self):
        """Check that original is not counted as a green paraphrase."""

        partitions = semstamp.Partitions(2, 42, bits=2, margin=0)
        vectors = [(math.cos(i / 100), math.sin(i / 100)) for i in range(629)]
        anchor = next(v for v in vectors if any(partitions.signature(x) in partitions.green(
            partitions.signature(v)) for x in vectors))
        green = next(v for v in vectors if partitions.signature(v) in partitions.green(
            partitions.signature(anchor)))
        pools = [[('anchor', anchor)], [('original', green)]]
        self.assertEqual(semstamp.missing_green_candidates([anchor, green], pools, partitions), [1])

    def test_resamples_only_missing_positions_and_rechecks_changed_path(self):
        """Check that resamples only missing positions and rechecks changed path."""

        vectors = [(1., 0.), (0., 1.), (-1., 0.)]
        embedded = [Sentence(vector, [], vector) for vector in vectors]
        paraphrases = [[], [], []]
        spans = [type('Span', (), {'sent': text})() for text in ('First.', 'Second.', 'Third.')]
        selections = [('text', vectors, [1]), ('text', vectors, [2]), ('text', vectors, [])]
        with patch.object(semstamp, 'choose', side_effect=selections), \
                patch.object(semstamp, 'generate_paraphrases', side_effect=[[['Second new.']], [['Third new.']]]) as generate, \
                patch.object(semstamp, 'embed_vectors', return_value=[(0., 1.)]):
            result = semstamp.replenish(
                None, 'text', spans, embedded, paraphrases, None, 'en', 5, candidates=10,
                max_candidate_sets=2, paraphrase_model='p', embedding_model='e', dimensions=2,
                batch=False, n_jobs=2, thinking_effort='low')
        self.assertEqual(result[2], [])
        self.assertEqual([call.args[1] for call in generate.call_args_list], [['Second.'], ['Third.']])
        self.assertEqual(paraphrases, [[], ['Second new.'], ['Third new.']])

    def test_resampling_stops_at_per_sentence_limit_even_for_duplicates(self):
        """Check that resampling stops at per sentence limit even for duplicates."""

        vector = (1., 0.)
        embedded = [Sentence(vector, [], vector), Sentence(vector, [vector], vector)]
        paraphrases = [[], ['Same.']]
        spans = [type('Span', (), {'sent': text})() for text in ('First.', 'Second.')]
        with patch.object(semstamp, 'choose', return_value=('text', [vector, vector], [1])), \
                patch.object(semstamp, 'generate_paraphrases', return_value=[['Same.']]) as generate, \
                patch.object(semstamp, 'embed_vectors') as embeddings:
            semstamp.replenish(None, 'text', spans, embedded, paraphrases, None, 'en', 5, candidates=10,
                               max_candidate_sets=3, paraphrase_model='p', embedding_model='e', dimensions=2,
                               batch=False, n_jobs=2, thinking_effort='low')
        self.assertEqual(generate.call_count, 2)
        embeddings.assert_not_called()
