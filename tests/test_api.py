import dataclasses
import inspect
import json
import math
import random
import unittest
from contextlib import contextmanager, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import click

import posthoc_watermarking as pw
from posthoc_watermarking import cli, watermarking
from tests.test_cli_entrypoint import loaded_heavy_modules

DIMENSIONS = 4
CONFIG = pw.WatermarkConfig(scoring='ordinary', seeding='positional', dimensions=DIMENSIONS)


def fake_vector(text):
    """A deterministic unit vector per text."""

    rng = random.Random(text)
    vector = [rng.gauss(0, 1) for _ in range(DIMENSIONS)]
    norm = math.sqrt(sum(value * value for value in vector))
    return tuple(value / norm for value in vector)


def fake_vectors(_client, texts, *args, **kwargs):
    return [fake_vector(text) for text in texts]


WORDS = ('indeed', 'today', 'again', 'too', 'now', 'still', 'though', 'anyway')


def fake_paraphrases(_client, sentences, _model, candidates, **kwargs):
    return [[f'{sentence[:-1]} {word}.' for word in WORDS[:candidates]] for sentence in sentences]


@contextmanager
def mocked_api():
    """Replace the paraphrase and embedding APIs with deterministic fakes."""

    with patch.object(watermarking, 'api_client', return_value=nullcontext(None)), \
            patch.object(watermarking, 'embed_vectors', side_effect=fake_vectors), \
            patch.object(watermarking, 'generate_paraphrases', side_effect=fake_paraphrases):
        yield


TEXT = ' '.join(f'Sentence number {index} is here.' for index in range(12))


class InterfaceTests(unittest.TestCase):
    def test_package_exports_the_api_without_heavy_imports(self):
        """``import posthoc_watermarking`` must stay as cheap as the CLI."""

        self.assertEqual(loaded_heavy_modules('import posthoc_watermarking as pw; pw.embed, pw.detect'), [])
        self.assertTrue(set(pw.__all__) <= set(dir(pw)))

    def test_defaults_match_the_cli(self):
        """API and CLI must use the same defaults, so that their watermarks are interchangeable."""

        def cli_defaults(command):
            context = click.Context(command)
            defaults = {}
            for param in command.params:
                default = param.get_default(context)
                defaults[param.name] = None if type(default).__name__ == 'Sentinel' else default
            return defaults

        def check(names_and_defaults, command, skip=()):
            expected = cli_defaults(command)
            for name, default in names_and_defaults.items():
                cli_name = {'cache': 'no_cache'}.get(name, name)
                if name in skip or cli_name not in expected:
                    continue
                with self.subTest(command=command.name, name=name):
                    self.assertEqual(not default if name == 'cache' else default, expected[cli_name])

        config = {field.name: field.default for field in dataclasses.fields(pw.WatermarkConfig)}
        api = {field.name: field.default for field in dataclasses.fields(pw.ApiConfig)}

        def keywords(function):
            return {name: parameter.default for name, parameter in inspect.signature(function).parameters.items()
                    if parameter.default is not inspect.Parameter.empty}

        for function, command in ((pw.embed, cli.embed), (pw.detect, cli.detect), (pw.embed_many, cli.embed_many),
                                  (pw.detect_many, cli.detect_many)):
            check(config | api | keywords(function), command, skip=('n_jobs', 'output'))
        check(keywords(pw.fit_embedding_transform), cli.fit_embedding_transform)


class SingleTextTests(unittest.TestCase):
    def test_embedding_round_trip(self):
        """A text watermarked with embed() is detected by detect() with the same settings."""

        with mocked_api():
            result = pw.embed(TEXT, CONFIG, candidates=4)
            self.assertNotEqual(result.text, TEXT)
            self.assertEqual(result.text.count('.'), TEXT.count('.'))
            detection = pw.detect(result.text, CONFIG)
            other_key = pw.detect(result.text, dataclasses.replace(CONFIG, seed=7))
        blind = result.statistics['blind_detection']
        self.assertEqual(detection['count'], 12)
        self.assertAlmostEqual(detection['z_score'], blind['z_score'])
        self.assertTrue(detection['rejected'])
        self.assertLess(abs(other_key['z_score']), abs(detection['z_score']))

    def test_short_text_needs_no_api(self):
        """A text without a sentence pair has no test, and makes no request."""

        with patch.object(watermarking, 'api_client') as client:
            statistics = pw.detect('Only one sentence.')
        client.assert_not_called()
        self.assertEqual(statistics['count'], 0)
        self.assertIsNone(statistics['rejected'])

    def test_invalid_settings_raise_value_error(self):
        """Settings are checked like command-line options, but errors name the Python argument."""

        with self.assertRaisesRegex(ValueError, 'Invalid value for dimensions'):
            pw.detect(TEXT, pw.WatermarkConfig(dimensions=0))
        with self.assertRaisesRegex(ValueError, 'Invalid value for scoring'):
            pw.embed(TEXT, pw.WatermarkConfig(scoring='unknown'))
        with self.assertRaisesRegex(ValueError, '--align requires positional key vectors'):
            pw.detect(TEXT, align=True)
        with self.assertRaisesRegex(ValueError, 'Invalid value for embedding_transform'):
            pw.detect(TEXT, pw.WatermarkConfig(embedding_transform='missing.json'))

    def test_api_failures_raise_watermark_error(self):
        """Provider errors surface as WatermarkError instead of exiting."""

        with patch.object(watermarking, 'api_client', return_value=nullcontext(None)), \
                patch.object(watermarking, 'embed_vectors', side_effect=ValueError('provider down')):
            with self.assertRaisesRegex(pw.WatermarkError, 'provider down'):
                pw.detect(TEXT)


class ApiKeyTests(unittest.TestCase):
    def test_keys_given_in_code_reach_the_clients_but_are_never_shown(self):
        """Directly given keys are used for requests and hidden from reprs."""

        api = pw.ApiConfig(api_key='main-secret', api_key_embed='embed-secret')
        self.assertNotIn('secret', repr(api))
        self.assertNotIn('secret', repr(api.key()))
        with patch.object(watermarking, 'api_client', return_value=nullcontext(None)) as client, \
                patch.object(watermarking, 'embed_vectors', side_effect=fake_vectors), \
                patch.object(watermarking, 'generate_paraphrases', side_effect=fake_paraphrases):
            pw.embed(TEXT, CONFIG, api=api, candidates=2)
            self.assertEqual([call.args for call in client.call_args_list],
                             [('main-secret', None), ('embed-secret', None)])
            client.reset_mock()
            pw.detect(TEXT, CONFIG, api=pw.ApiConfig(api_key='main-secret', endpoint='http://local/v1'))
            client.assert_called_once_with('main-secret', 'http://local/v1')

    def test_key_and_key_file_are_exclusive(self):
        """Check that a key and a key file cannot both be given."""

        with self.assertRaises(ValueError):
            pw.ApiConfig(api_key='secret', api_key_file='key.txt')
        with self.assertRaisesRegex(ValueError, 'The API key is empty'):
            with patch.object(watermarking, 'api_client', return_value=nullcontext(None)):
                pw.detect(TEXT, CONFIG, api=pw.ApiConfig(api_key='  '))

    def test_batch_tracking_stores_only_a_fingerprint(self):
        """Batches remember which direct key submitted them without saving the key itself."""

        from posthoc_watermarking.batch_tracking import key_reference, resolve_key_reference
        from posthoc_watermarking.provider import ApiKey

        key = ApiKey('main-secret')
        reference = key_reference(key)
        self.assertNotIn('secret', reference)
        with click.Context(cli.detect_many) as context:
            context.params = {'api_key_file': key, 'api_key_embed_file': None}
            self.assertEqual(resolve_key_reference(reference), 'main-secret')
            context.params = {'api_key_file': ApiKey('other'), 'api_key_embed_file': None}
            with self.assertRaisesRegex(click.ClickException, 'Pass the same key'):
                resolve_key_reference(reference)
        self.assertEqual(resolve_key_reference('/keys/openai.key'), Path('/keys/openai.key'))


class BatchTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.checkpoints = Path(self.directory.name) / 'checkpoints'

    def tearDown(self):
        self.directory.cleanup()

    def test_single_text_batch_runs_match_immediate_runs(self):
        """Batch mode gives the same result and cleans up its checkpoint afterwards."""

        with mocked_api():
            immediate = pw.embed(TEXT, CONFIG, candidates=3)
            batched = pw.embed(TEXT, CONFIG, candidates=3, batch=True, checkpoint_dir=self.checkpoints)
            detection = pw.detect(batched.text, CONFIG, batch=True, checkpoint_dir=self.checkpoints)
        self.assertEqual(batched.text, immediate.text)
        self.assertAlmostEqual(detection['z_score'], batched.statistics['blind_detection']['z_score'])
        self.assertEqual(list(self.checkpoints.iterdir()), [])

    def test_interrupted_batch_run_keeps_its_checkpoint_for_the_next_call(self):
        """A failed batch run leaves its checkpoint, and the same call later resumes from it."""

        with patch.object(watermarking, 'api_client', return_value=nullcontext(None)), \
                patch.object(watermarking, 'generate_paraphrases', side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                pw.embed(TEXT, CONFIG, batch=True, checkpoint_dir=self.checkpoints)
        [checkpoint] = self.checkpoints.iterdir()
        self.assertTrue(any(path.name.endswith('.sqlite3') for path in checkpoint.iterdir()))

        with mocked_api():
            # Other settings use another checkpoint; the same ones reuse it.
            pw.embed(TEXT, dataclasses.replace(CONFIG, seed=1), batch=True, checkpoint_dir=self.checkpoints)
            self.assertEqual(list(self.checkpoints.iterdir()), [checkpoint])
            pw.embed(TEXT, CONFIG, batch=True, checkpoint_dir=self.checkpoints)
        self.assertEqual(list(self.checkpoints.iterdir()), [])

    def test_batch_cannot_replenish_candidates(self):
        """Check that batch mode still rejects replenishing candidate sets."""

        with self.assertRaisesRegex(ValueError, 'max-candidate-sets'):
            pw.embed(TEXT, CONFIG, batch=True, max_candidate_sets=2, checkpoint_dir=self.checkpoints)


class AsyncTests(unittest.TestCase):
    def test_async_variants_match_the_synchronous_functions(self):
        """Concurrent quiet calls give the same results and leave the output streams untouched."""

        import asyncio
        import sys

        stdout, stderr = sys.stdout, sys.stderr

        async def run():
            return await asyncio.gather(pw.embed_async(TEXT, CONFIG, candidates=3),
                                        pw.detect_async(TEXT, CONFIG), pw.detect_async(TEXT, CONFIG, verbose=True))

        with mocked_api():
            embedded, detected, verbose = asyncio.run(run())
            self.assertEqual(embedded.text, pw.embed(TEXT, CONFIG, candidates=3).text)
            self.assertEqual(detected['z_score'], verbose['z_score'])
        self.assertIs(sys.stdout, stdout)
        self.assertIs(sys.stderr, stderr)
        self.assertEqual(pw.embed_async.__name__, 'embed_async')
        self.assertEqual(inspect.signature(pw.embed_async), inspect.signature(pw.embed))

    def test_cancelling_stops_waiting_for_batches(self):
        """Cancelling the task makes the worker thread stop at its next batch status check."""

        import asyncio
        import threading

        from posthoc_watermarking import api, batches

        stopped = threading.Event()

        def wait_for_batches():
            try:
                while True:
                    batches.pause(.01)
            except KeyboardInterrupt:
                stopped.set()

        async def run():
            task = asyncio.create_task(api.asynchronous(wait_for_batches)())
            await asyncio.sleep(.05)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task

        asyncio.run(run())
        self.assertTrue(stopped.wait(5))


class CollectionTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.source = self.root / 'texts.jsonl'
        self.source.write_text(''.join(json.dumps({'id': key, 'text': TEXT.replace('number', word)}) + '\n'
                                       for key, word in (('b', 'one'), (1, 'two'), ('a', 'three'))))

    def tearDown(self):
        self.directory.cleanup()

    def test_embed_many_and_detect_many(self):
        """Collection results are returned by ID in input order, and outputs written like the CLI does."""

        output, scores = self.root / 'watermarked.jsonl', self.root / 'scores.csv'
        with mocked_api():
            embedded = pw.embed_many(self.source, output, CONFIG, candidates=3, n_jobs=1)
            detected = pw.detect_many(output, scores, CONFIG, n_jobs=1)
            printed_only = pw.detect_many(str(output), config=CONFIG, n_jobs=1)

        self.assertEqual(list(embedded), ['b', 1, 'a'])
        self.assertEqual([json.loads(line)['id'] for line in output.read_text().splitlines()], ['b', 1, 'a'])
        self.assertTrue(output.with_suffix('.csv').is_file())
        self.assertEqual(list(detected), ['b', 1, 'a'])
        self.assertEqual(scores.read_text().count('\n'), 4)
        for key in detected:
            self.assertAlmostEqual(detected[key]['z_score'], embedded[key]['blind_detection']['z_score'])
            self.assertEqual(printed_only[key]['z_score'], detected[key]['z_score'])

    def test_existing_outputs_need_overwrite(self):
        """Existing outputs are kept unless overwrite=True, but interrupted runs resume."""

        scores = self.root / 'scores.csv'
        scores.write_text('keep')
        with mocked_api():
            with self.assertRaises(FileExistsError):
                pw.detect_many(self.source, scores, CONFIG, n_jobs=1)
            self.assertEqual(scores.read_text(), 'keep')
            pw.detect_many(self.source, scores, CONFIG, n_jobs=1, overwrite=True)
            self.assertNotEqual(scores.read_text(), 'keep')

            # A leftover checkpoint marks an interrupted run, which resumes without overwrite=True.
            (self.root / '.~scores.csv.detect-batch.sqlite3').touch()
            results = pw.detect_many(self.source, scores, CONFIG, n_jobs=1)
        self.assertEqual(len(results), 3)

    def test_fit_embedding_transform(self):
        """The fitted transform is saved and can be used for detection."""

        transform_file = self.root / 'transform.json'
        with mocked_api():
            transform = pw.fit_embedding_transform(self.source, transform_file, mode='center',
                                                   config=CONFIG, n_jobs=1)
            self.assertEqual(json.loads(transform_file.read_text()), transform)
            self.assertEqual(len(transform['mean']), DIMENSIONS)
            with self.assertRaises(FileExistsError):
                pw.fit_embedding_transform([self.source], transform_file, config=CONFIG)
            statistics = pw.detect(TEXT, dataclasses.replace(CONFIG, embedding_transform=transform_file))
        self.assertEqual(statistics['embedding_transform'], 'center')


if __name__ == '__main__':
    unittest.main()
