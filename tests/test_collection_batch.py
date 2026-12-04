import csv
import json
import unittest
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from click.testing import CliRunner
from openai import OpenAI

from posthoc_watermarking import watermarking
from posthoc_watermarking import cli, collection_batch
from posthoc_watermarking import collection
from posthoc_watermarking import provider
from tests import temporary_working_directory


class CollectionBatchTests(unittest.TestCase):
    def setUp(self):
        """Set up the test fixture."""

        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / 'input.jsonl'
        self.source.write_text(''.join(json.dumps({'id': key, 'text': text}) + '\n' for key, text in [
            ('first', 'First. Second.'), ('second', 'Third. Fourth.')]))
        self.runner = CliRunner()

    def test_single_sentence_contrastive_input_skips_api(self):
        """Copy single sentences unchanged and report zero pairs under the CLI defaults."""

        text = 'Only one sentence.\n'
        source = self.root / 'input.txt'
        source.write_text(text)
        self.source.write_text(json.dumps({'id': 'one', 'text': text}) + '\n')
        with patch.object(watermarking, 'api_client') as immediate, patch.object(collection_batch, 'api_client') as batch_client:
            for many in (False, True):
                for batch in (False, True):
                    with self.subTest(many=many, batch=batch):
                        suffix = '-many' if many else ''
                        options = ['--yes', '--batch'] if batch else ['--yes']
                        output = self.root / ('output.jsonl' if many else 'output.txt')
                        report = self.root / ('scores.csv' if many else 'report.txt')
                        result = self.runner.invoke(cli.main, [
                            f'embed{suffix}', str(self.source if many else source), str(output), *options,
                        ])
                        self.assertEqual(result.exit_code, 0, result.output)
                        rewritten = json.loads(output.read_text())['text'] if many else output.read_text()
                        self.assertEqual(rewritten, text)
                        result = self.runner.invoke(cli.main, [f'detect{suffix}', str(output), str(report), *options])
                        self.assertEqual(result.exit_code, 0, result.output)
                        if many:
                            with report.open() as stream:
                                row = next(csv.DictReader(stream))
                            self.assertEqual(row['count'], '0')
                            self.assertEqual(row['unpaired_sentence_excluded'], 'False')
                            self.assertEqual(row['p_value'], '')
                        else:
                            self.assertIn('No complete sentence pairs to score.', report.read_text())
            immediate.assert_not_called()
            batch_client.assert_not_called()

    def test_batch_detection_caches_partial_hits(self):
        """Collection batches reuse cached embeddings and submit only misses."""

        output = self.root / 'scores.csv'
        args = ['detect-many', str(self.source), str(output), '--batch', '--scoring', 'ordinary', '-d', '2']
        requested = []

        def batches(client, endpoint, stage, requests, parse, **kwargs):
            results = []
            for request in requests:
                texts = list(request.body['input'])
                requested.extend(texts)
                body = {'data': [{'index': i, 'embedding': [1., 0.]} for i in range(len(texts))]}
                results.append(parse(body, len(texts)))
            return results

        def client(*args):
            return OpenAI(api_key='test', base_url='https://example.invalid/v1')

        with temporary_working_directory(self.root), \
                patch.object(collection_batch, 'api_client', side_effect=client), \
                patch.object(provider, 'run_batches', side_effect=batches):
            first = self.runner.invoke(cli.main, args)
            self.assertEqual(first.exit_code, 0, repr(first.exception))
            self.assertEqual(requested, ['First.', 'Second.', 'Third.', 'Fourth.'])
            self.assertTrue(Path('embedding-cache.sqlite').is_file())
            requested.clear()
            self.source.write_text(json.dumps({'id': 'first', 'text': 'First. New.'}) + '\n')
            second = self.runner.invoke(cli.main, args + ['-y'])
            self.assertEqual(second.exit_code, 0, repr(second.exception))
            self.assertEqual(requested, ['New.'])
            requested.clear()
            third = self.runner.invoke(cli.main, args + ['-y', '--no-cache'])
            self.assertEqual(third.exit_code, 0, repr(third.exception))
            self.assertEqual(requested, ['First.', 'New.'])

    def test_embed_and_detect_batch_combine_documents(self):
        """Check that embed and detect batch combine documents."""

        output, scores = self.root / 'output.jsonl', self.root / 'scores.csv'
        routing = ['--endpoint', 'https://paraphrase.invalid/v1',
                   '--endpoint-embed', 'https://embedding.invalid/v1']

        def paraphrases(client, sentences, model, count, **kwargs):
            """Provide paraphrases for the test."""

            self.assertEqual(client, routing[1])
            self.assertEqual(sentences, ['First.', 'Second.', 'Third.', 'Fourth.'])
            self.assertTrue(kwargs['batch'])
            return [[sentence] for sentence in sentences]
        def embeddings(client, texts, model, dimensions, **kwargs):
            """Provide embeddings for the test."""

            self.assertEqual(client, routing[3])
            self.assertTrue(kwargs['batch'])
            return [(1., 0.)] * len(texts)
        with patch.object(collection_batch, 'api_client', side_effect=lambda key, url: nullcontext(url)), \
                patch.object(collection_batch, 'generate_paraphrases', side_effect=paraphrases) as para, \
                patch.object(collection_batch, 'embed_vectors', side_effect=embeddings) as embed, \
                patch.object(collection, 'tqdm', side_effect=lambda items, **kwargs: items) as progress:
            result = self.runner.invoke(cli.main, ['embed-many', str(self.source), str(output),
                                                  '--batch', '--scoring', 'ordinary', '-d', '2', *routing])
            self.assertEqual(result.exit_code, 0, result.output)
            self.assertEqual(para.call_count, 1)
            self.assertEqual(embed.call_count, 1)
            self.assertEqual(len(embed.call_args.args[1]), 8)
            self.assertNotIn('ID =', result.output)
            self.assertIn('Embedding summary', result.output)
            self.assertIn('Candidates skipped to preserve sentence boundaries = 0', result.output)
            result = self.runner.invoke(cli.main, ['detect-many', str(output), str(scores),
                                                  '--batch', '--scoring', 'ordinary', '-d', '2', *routing])
            self.assertEqual(result.exit_code, 0, result.output)
            self.assertEqual(embed.call_count, 2)
            self.assertEqual(len(embed.call_args.args[1]), 4)
            self.assertNotIn('ID =', result.output)
            self.assertIn('Documents processed = 2', result.output)
            self.assertEqual(progress.call_count, 2)
            self.assertEqual(progress.call_args.kwargs['total'], 2)
            self.assertEqual(progress.call_args.kwargs['desc'], 'Scoring')
        with scores.open() as stream:
            self.assertEqual([row['id'] for row in csv.DictReader(stream)], ['first', 'second'])

    def test_aligned_batch_recovers_pairing_after_prefix_deletion(self):
        """Send all remaining sentences to the detector and recover the original key positions."""

        import random

        from posthoc_watermarking.scoring import difference, random_key_vector, unit

        rng = random.Random(42)
        key_vectors = [random_key_vector(rng, 128) for _ in range(8)]
        vectors = []
        for left, right in zip(key_vectors[::2], key_vectors[1::2], strict=True):
            vector = unit(difference(left, right))
            vectors.extend((vector, tuple(-value for value in vector)))
        self.source.write_text(json.dumps({'id': 'one', 'text': 'One. Two. Three. Four. Five. Six. Seven.'}) + '\n')
        output = self.root / 'scores.csv'
        with patch.object(collection_batch, 'api_client', return_value=nullcontext(None)), \
                patch.object(collection_batch, 'embed_vectors', return_value=vectors[1:]) as embed:
            result = self.runner.invoke(cli.main, ['detect-many', str(self.source), str(output), '--batch',
                                                  '--align', '--seeding', 'positional', '--alignment-edits', '1', '--alignment-resamples', '9'])
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(len(embed.call_args.args[1]), 7)
        with output.open() as stream:
            row = next(csv.DictReader(stream))
        self.assertEqual(row['count'], '3')
        self.assertEqual(row['alignment_gaps'], '1')
        self.assertEqual(row['unpaired_sentence_excluded'], 'False')
        self.assertGreaterEqual(float(row['p_value']), .1)

    def test_overlapping_batch_keeps_odd_final_sentence(self):
        """Check that overlapping batch keeps odd final sentence."""

        self.source.write_text(json.dumps({'id': 'one', 'text': 'First. Second. Third.'}) + '\n')
        output = self.root / 'scores.csv'
        with patch.object(collection_batch, 'api_client', return_value=nullcontext(None)), \
                patch.object(collection_batch, 'embed_vectors', return_value=[(1., 0.), (0., 1.), (-1., 0.)]) as embed:
            result = self.runner.invoke(cli.main, ['detect-many', str(self.source), str(output), '--batch',
                                                  '--pairing', 'overlapping', '-d', '2'])
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(len(embed.call_args.args[1]), 3)
        with output.open() as stream:
            row = next(csv.DictReader(stream))
        self.assertEqual(row['score_unit'], 'adjacent pair')
        self.assertEqual(row['count'], '2')
        self.assertEqual(row['unpaired_sentence_excluded'], 'False')

    def test_rejects_adaptive_batch_before_output_or_requests(self):
        """Check that rejects adaptive batch before output or requests."""

        output = self.root / 'output.jsonl'
        with patch.object(collection_batch, 'api_client') as client:
            result = self.runner.invoke(cli.main, ['embed-many', str(self.source), str(output), '--batch',
                                                  '--max-candidate-sets', '2'])
        self.assertIn('--batch cannot be combined', result.output)
        self.assertFalse(output.exists())
        client.assert_not_called()

    def test_resume_batches_only_unfinished_documents(self):
        """Check that resume batches only unfinished documents."""

        output = self.root / 'output.jsonl'
        calls = []
        def embeddings(client, texts, model, dimensions, **kwargs):
            """Provide embeddings for the test."""

            calls.append(list(texts))
            return [(1., 0.)] * len(texts)
        original = collection.process_document
        def interrupt(command, key, *args, **kwargs):
            """Provide interrupt for the test."""

            if key == 'second':
                raise KeyboardInterrupt()
            return original(command, key, *args, **kwargs)
        args = ['embed-many', str(self.source), str(output), '--batch', '--scoring', 'ordinary', '-d', '2']
        with patch.object(collection_batch, 'api_client', side_effect=lambda *args: nullcontext(None)), \
                patch.object(collection_batch, 'generate_paraphrases',
                             side_effect=lambda client, sentences, *args, **kw: [[s] for s in sentences]), \
                patch.object(collection_batch, 'embed_vectors', side_effect=embeddings):
            with patch.object(collection, 'process_document', side_effect=interrupt):
                self.assertNotEqual(self.runner.invoke(cli.main, args).exit_code, 0)
            result = self.runner.invoke(cli.main, args + ['-y'])
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(calls[1], ['Third.', 'Third.', 'Fourth.', 'Fourth.'])
        self.assertEqual([json.loads(line)['id'] for line in output.read_text().splitlines()], ['first', 'second'])

    def test_immediate_is_default(self):
        """Check that immediate is default."""

        source, output = self.root / 'input.txt', self.root / 'out.txt'
        source.write_text('First. Second.')
        def candidates(client, text, spans, sentences, **options):
            """Provide candidates for the test."""

            self.assertFalse(options['batch'])
            from posthoc_watermarking.scoring import Sentence
            return [Sentence((1., 0.), [(1., 0.)], (1., 0.)) for _ in sentences], [[s] for s in sentences]
        with patch.object(watermarking, 'api_client', return_value=nullcontext(None)), \
                patch.object(watermarking, 'load_candidates', side_effect=candidates) as load:
            result = self.runner.invoke(cli.main, ['embed', str(source), str(output), '--scoring', 'ordinary', '-d', '2'])
        self.assertEqual(result.exit_code, 0, result.output)
        load.assert_called_once()
