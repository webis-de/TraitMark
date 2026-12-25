import json
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import click

from traitmark import paraphrasing
from traitmark.concurrency import (AUTO, DEFAULT_CONCURRENCY, FixedConcurrency, JobsType, ServerLoad,
                                   VLLMConcurrency, concurrency_for, job_count, metrics_url, parse_metrics)
from traitmark.paraphrasing import ParaphrasePrefetcher, generate_paraphrases, prefetching

METRICS = '''\
# HELP vllm:num_requests_running Number of requests in model execution batches.
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{engine="0",model_name="qwen"} 12.0
vllm:num_requests_running{engine="1",model_name="qwen"} 3.0
vllm:num_requests_waiting{engine="0",model_name="qwen"} 2.0
vllm:kv_cache_usage_perc{engine="0",model_name="qwen"} 0.5
vllm:kv_cache_usage_perc{engine="1",model_name="qwen"} 0.75
vllm:num_preemptions_total{engine="0",model_name="qwen"} 4.0
vllm:num_preemptions_created{engine="0",model_name="qwen"} 1.7e9
process_open_fds 31.0
'''


class MetricsTests(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(parse_metrics(METRICS), ServerLoad(running=15, waiting=2, kv_cache_usage=.75, preemptions=4))
        self.assertIsNone(parse_metrics('process_open_fds 31.0\n'))
        self.assertEqual(metrics_url('http://gpu1:8000/v1'), 'http://gpu1:8000/metrics')
        self.assertEqual(metrics_url('https://host/v1/'), 'https://host/metrics')

    def test_metrics_of_one_model(self):
        """An endpoint with several models reports each separately, and other models never stand in."""

        merged = ('vllm:num_requests_running{engine="0",model_name="/w/qwen/"} 30.0\n'
                  'vllm:kv_cache_usage_perc{engine="0",model_name="/w/qwen/"} 0.6\n'
                  'vllm:num_requests_running{engine="0",model_name="/w/gemma/"} 3.0\n'
                  'vllm:kv_cache_usage_perc{engine="0",model_name="/w/gemma/"} 0.1\n')
        self.assertEqual(parse_metrics(merged, '/w/qwen/'), ServerLoad(30, 0, .6, 0))
        self.assertEqual(parse_metrics(merged, '/w/gemma/'), ServerLoad(3, 0, .1, 0))
        self.assertIsNone(parse_metrics(merged, 'other'))
        self.assertIsNone(parse_metrics(METRICS, 'embedding-model'))
        self.assertEqual(parse_metrics(METRICS, 'qwen').running, 15)
        self.assertEqual(concurrency_for(AUTO, 'http://gpu:8000/v1', 'e', label='embedding').model, 'e')

    def test_choice_of_concurrency(self):
        with patch.dict('os.environ', {}, clear=True):
            controller = concurrency_for(AUTO, 'http://127.0.0.1:8000/v1')
            self.assertIsInstance(controller, VLLMConcurrency)
            self.assertEqual(controller.url, 'http://127.0.0.1:8000/metrics')
            # OpenAI itself keeps the fixed default, a given number is kept.
            for endpoint in (None, 'https://api.openai.com/v1', 'https://API.OpenAI.com/v1/'):
                controller = concurrency_for(AUTO, endpoint)
                self.assertIsInstance(controller, FixedConcurrency)
                self.assertEqual(controller.limit, DEFAULT_CONCURRENCY)
            self.assertEqual(concurrency_for(5, 'http://127.0.0.1:8000/v1').limit, 5)
        with patch.dict('os.environ', {'OPENAI_BASE_URL': 'http://gpu:8000/v1'}):
            self.assertEqual(concurrency_for(AUTO, None).url, 'http://gpu:8000/metrics')
        with patch.dict('os.environ', {'OPENAI_BASE_URL': 'https://api.openai.com/v1'}):
            self.assertIsInstance(concurrency_for(AUTO, None), FixedConcurrency)

    def test_openai_is_never_probed(self):
        """The OpenAI API gets no metrics request and a fixed number of paraphrase requests."""

        with patch('traitmark.concurrency.urlopen') as request, patch.dict('os.environ', {}, clear=True):
            for endpoint in (None, 'https://api.openai.com/v1'):
                controller = concurrency_for(AUTO, endpoint)
                controller.start(lambda: 0)
                controller.stop()
                self.assertEqual(controller.limit, DEFAULT_CONCURRENCY)
        request.assert_not_called()

    def test_metrics_requests_carry_no_credentials(self):
        with patch('traitmark.concurrency.urlopen', side_effect=OSError) as request:
            self.assertIsNone(VLLMConcurrency('http://x/metrics').read())
        sent = request.call_args.args[0]
        self.assertEqual(sent.full_url, 'http://x/metrics')
        self.assertFalse(sent.has_header('Authorization'))

    def test_jobs_option(self):
        jobs = JobsType()
        self.assertEqual(jobs.convert('auto', None, None), AUTO)
        self.assertEqual(jobs.convert('4', None, None), 4)
        for value in ('0', 'many'):
            with self.subTest(value=value), self.assertRaises(click.BadParameter):
                jobs.convert(value, None, None)
        self.assertEqual(job_count(AUTO), DEFAULT_CONCURRENCY)
        self.assertEqual(job_count(3), 3)


def load(running=0, waiting=0, usage=0., preemptions=0):
    return ServerLoad(running, waiting, usage, preemptions)


class ControllerTests(unittest.TestCase):
    def controller(self, **kwargs):
        controller = VLLMConcurrency('http://x/metrics', initial=8, **kwargs)
        controller.preemptions = 0
        return controller

    def test_grows_while_the_server_has_room(self):
        controller = self.controller()
        limits = []
        for _ in range(4):
            controller.update(load(running=controller.limit, usage=.3), in_flight=controller.limit)
            limits.append(controller.limit)
        self.assertEqual(limits, [10, 13, 17, 22])
        # Not while the requests in flight do not reach the limit, nor with a full cache.
        controller.update(load(running=5, usage=.3), in_flight=5)
        controller.update(load(running=22, usage=.9), in_flight=22)
        self.assertEqual(controller.limit, 22)

    def test_preemptions_cut_and_pause_growth(self):
        controller = self.controller()
        controller.limit = 40
        controller.update(load(running=30, usage=1., preemptions=3), in_flight=40)
        self.assertEqual(controller.limit, 24)
        for _ in range(4):
            controller.update(load(running=24, usage=.5, preemptions=3), in_flight=24)
            self.assertEqual(controller.limit, 24)
        controller.update(load(running=24, usage=.5, preemptions=3), in_flight=24)
        self.assertEqual(controller.limit, 30)

    def test_requests_that_keep_waiting_set_a_ceiling(self):
        controller = self.controller(ceiling_checks=3)
        controller.limit = 80
        controller.update(load(running=64, waiting=16), in_flight=80)
        self.assertEqual(controller.limit, 80)  # Waiting once may be a request that just arrived.
        controller.update(load(running=64, waiting=16), in_flight=80)
        self.assertEqual(controller.limit, 68)

    def test_without_metrics_falls_back(self):
        controller = VLLMConcurrency('http://x/metrics')
        with patch.object(controller, 'read', return_value=None):
            controller.start(lambda: 0)
        self.assertFalse(controller.adaptive)
        self.assertEqual(controller.limit, DEFAULT_CONCURRENCY)

    def test_start_tunes_from_metrics(self):
        controller = VLLMConcurrency('http://x/metrics', initial=4, interval=.01)
        with patch.object(controller, 'read', return_value=load(running=4, usage=.1)):
            controller.start(lambda: controller.limit)
            time.sleep(.1)
            controller.stop()
        self.assertTrue(controller.adaptive)
        self.assertGreater(controller.limit, 4)


def response(sentence, count):
    text = json.dumps({'paraphrases': [f'{sentence} #{index}.' for index in range(count)]})
    body = {'status': 'completed', 'output': [{'type': 'message', 'content': [{'type': 'output_text', 'text': text}]}]}
    return SimpleNamespace(model_dump=lambda: body)


class FakeClient:
    """Answers paraphrase requests after a delay, recording how many run at once."""

    def __init__(self, delay=.05):
        self.delay, self.lock = delay, threading.Lock()
        self.active = self.peak = 0
        self.sentences = []
        self.responses = SimpleNamespace(create=self.create)

    def create(self, **body):
        with self.lock:
            self.active += 1
            self.peak = max(self.peak, self.active)
            self.sentences.append(body['input'])
        time.sleep(self.delay)
        with self.lock:
            self.active -= 1
        return response(body['input'], 2)


class PrefetcherTests(unittest.TestCase):
    def prefetcher(self, client, documents, limit, **options):
        return ParaphrasePrefetcher(client, documents, model='m', count=2, thinking_effort='none',
                                    concurrency=FixedConcurrency(limit), **options)

    def test_requests_upcoming_documents_ahead(self):
        client = FakeClient()
        documents = [(f'doc-{index}', [f'D{index} S{sentence}.' for sentence in range(3)]) for index in range(5)]
        with prefetching(self.prefetcher(client, documents, limit=9)) as prefetcher:
            for key, sentences in documents:
                prefetcher.begin(key)
                result = generate_paraphrases(None, sentences, 'm', 2, thinking_effort='none', progress=False)
                self.assertEqual(result, [[f'{sentence} #0.', f'{sentence} #1.'] for sentence in sentences])
        # Three documents of three sentences ran at once, and every sentence was requested once.
        self.assertEqual(client.peak, 9)
        self.assertEqual(sorted(client.sentences), sorted(s for _, group in documents for s in group))
        self.assertIsNone(paraphrasing.ACTIVE_PREFETCHER)

    def test_progress_counts_ready_paraphrases_of_unfinished_documents(self):
        client = FakeClient(delay=0)
        documents = [('a', ['A1.', 'A2.']), ('b', ['B1.', 'B2.', 'B3.', 'B4.'])]
        with prefetching(self.prefetcher(client, documents, limit=8)) as prefetcher:
            deadline = time.monotonic() + 5
            while prefetcher.progress() < 2 * paraphrasing.PREFETCH_PROGRESS_CAP and time.monotonic() < deadline:
                time.sleep(.01)
            # Both documents are ready, but neither counts as finished before the caller finished it.
            self.assertAlmostEqual(prefetcher.progress(), 2 * paraphrasing.PREFETCH_PROGRESS_CAP)
            prefetcher.begin('a')
            generate_paraphrases(None, ['A1.', 'A2.'], 'm', 2, thinking_effort='none', progress=False)
            prefetcher.finished('a')
            self.assertAlmostEqual(prefetcher.progress(), paraphrasing.PREFETCH_PROGRESS_CAP)

    def test_document_progress_bar_moves_before_documents_finish(self):
        from traitmark.collection import DocumentProgress

        prefetcher = SimpleNamespace(progress=lambda: .5, finished=lambda key: None)
        with patch('traitmark.collection.tqdm') as bar_type:
            with DocumentProgress(prefetcher, total=10, initial=3, interval=.01) as progress:
                time.sleep(.05)
                self.assertEqual(bar_type.return_value.n, 3.5)
                progress.finished('a')
                self.assertEqual(bar_type.return_value.n, 4.5)
                bar_type.return_value.set_postfix_str.assert_called_with('4 finished', refresh=False)
        # A finished bar shows whole documents.
        self.assertEqual(bar_type.return_value.n, 4)
        bar_type.return_value.close.assert_called_once()

    def test_later_requests_for_a_claimed_document_do_not_wait(self):
        """A second candidate set, or replacements for discarded candidates, are requested directly."""

        client, direct = FakeClient(delay=0), FakeClient(delay=0)
        # Enough documents that the feeder stops at its lookahead before it runs out of them.
        documents = [('a', ['A1.', 'A2.'])] + [(f'd{index}', [f'D{index}.']) for index in range(50)]
        with prefetching(self.prefetcher(client, documents, limit=1, min_lookahead=1)) as prefetcher:
            prefetcher.begin('a')
            generate_paraphrases(None, ['A1.', 'A2.'], 'm', 2, thinking_effort='none', progress=False)
            result = []
            thread = threading.Thread(target=lambda: result.append(generate_paraphrases(
                direct, ['A2.'], 'm', 2, thinking_effort='none', progress=False, n_jobs=1)), daemon=True)
            thread.start()
            thread.join(5)
            self.assertFalse(thread.is_alive(), 'a later request for the claimed document waits')
            self.assertEqual(result, [[['A2. #0.', 'A2. #1.']]])
            self.assertEqual(direct.sentences, ['A2.'])
            # Even the same sentences again are requested directly.
            generate_paraphrases(direct, ['A1.', 'A2.'], 'm', 2, thinking_effort='none', progress=False, n_jobs=1)
            self.assertEqual(direct.sentences, ['A2.', 'A1.', 'A2.'])

    def test_other_requests_bypass_the_prefetches(self):
        client, direct = FakeClient(), FakeClient(delay=0)
        documents = [('a', ['A1.', 'A2.']), ('b', ['B1.', 'B2.'])]
        with prefetching(self.prefetcher(client, documents, limit=2)) as prefetcher:
            prefetcher.begin('a')
            generate_paraphrases(direct, ['A1.', 'A2.'], 'm', 2, thinking_effort='none', progress=False)
            # A further candidate set of the same document, other settings or other sentences are requested anew.
            generate_paraphrases(direct, ['A1.', 'A2.'], 'm', 2, thinking_effort='none', progress=False)
            generate_paraphrases(direct, ['A1.', 'A2.'], 'm', 2, thinking_effort='low', progress=False)
            prefetcher.begin('b')
            generate_paraphrases(direct, ['B1.'], 'm', 2, thinking_effort='none', progress=False)
        self.assertEqual(direct.sentences, ['A1.', 'A2.', 'A1.', 'A2.', 'B1.'])

    def test_a_slow_request_does_not_stall_prefetching(self):
        """Later documents keep the server busy while one request of the current document is slow."""

        release = threading.Event()
        client = FakeClient(delay=0)
        create = client.create

        def slow_first(**body):
            if body['input'] == 'A1.':
                release.wait(5)
            return create(**body)

        client.responses.create = slow_first
        documents = [('a', ['A1.', 'A2.'])] + [(f'd{index}', [f'D{index}.']) for index in range(40)]
        prefetcher = self.prefetcher(client, documents, limit=2)
        prefetcher.min_lookahead = 30
        with prefetching(prefetcher):
            prefetcher.begin('a')
            deadline = time.monotonic() + 5
            while prefetcher.outstanding < 30 and time.monotonic() < deadline:
                time.sleep(.01)
            # The lookahead, not the 4 x 2 requests of the limit, bounds the prefetched requests.
            self.assertEqual(prefetcher.outstanding, 30)
            release.set()

    def test_results_wait_for_their_embeddings(self):
        """With an embedder, each sentence and its paraphrases are embedded before the result is handed over."""

        class Embedder:
            def __init__(self):
                self.texts, self.closed = [], False

            def submit(self, texts, done):
                self.texts.append(texts)
                done()

            def close(self):
                self.closed = True

        embedder = Embedder()
        prefetcher = ParaphrasePrefetcher(FakeClient(delay=0), [('a', ['A1.', 'A2.'])], model='m', count=2,
                                          thinking_effort='none', concurrency=FixedConcurrency(2), embedder=embedder)
        with prefetching(prefetcher):
            prefetcher.begin('a')
            generate_paraphrases(None, ['A1.', 'A2.'], 'm', 2, thinking_effort='none', progress=False)
        self.assertEqual(sorted(embedder.texts), [['A1.', 'A1. #0.', 'A1. #1.'], ['A2.', 'A2. #0.', 'A2. #1.']])
        self.assertTrue(embedder.closed)

    def test_skipped_documents_are_dropped(self):
        client = FakeClient(delay=0)
        documents = [('a', ['A1.']), ('b', ['B1.']), ('c', ['C1.'])]
        with prefetching(self.prefetcher(client, documents, limit=1)) as prefetcher:
            prefetcher.begin('c')
            self.assertEqual(generate_paraphrases(None, ['C1.'], 'm', 2, thinking_effort='none', progress=False),
                             [['C1. #0.', 'C1. #1.']])
            self.assertEqual(prefetcher.outstanding, 0)

    def test_request_errors_reach_the_document(self):
        client = FakeClient(delay=0)
        client.responses.create = lambda **body: (_ for _ in ()).throw(ValueError('broken'))
        with prefetching(self.prefetcher(client, [('a', ['A1.'])], limit=1)) as prefetcher:
            prefetcher.begin('a')
            with self.assertRaisesRegex(ValueError, 'broken'):
                generate_paraphrases(None, ['A1.'], 'm', 2, thinking_effort='none', progress=False)


class CacheWarmerTests(unittest.TestCase):
    def test_coalesces_submissions_and_reports_each(self):
        from traitmark import provider

        calls, done = [], []
        gate = threading.Event()

        def embed(client, texts, *args, **kwargs):
            gate.wait(5)
            calls.append(list(texts))

        with patch.object(provider, 'embed_vectors', side_effect=embed):
            warmer = provider.EmbeddingCacheWarmer(None, 'e', 2, workers=1, coalesce=6)
            for index in range(4):
                warmer.submit([f'S{index}', f'P{index}'], lambda index=index: done.append(index))
            gate.set()
            deadline = time.monotonic() + 5
            while len(done) < 4 and time.monotonic() < deadline:
                time.sleep(.01)
            warmer.close()
        self.assertEqual(sorted(done), [0, 1, 2, 3])
        # Submissions were combined, up to 6 texts a call, and every text was embedded once.
        self.assertLess(len(calls), 4)
        self.assertTrue(all(len(texts) <= 6 for texts in calls))
        self.assertEqual(sorted(text for texts in calls for text in texts),
                         sorted(f'{kind}{index}' for index in range(4) for kind in 'SP'))

    def test_requests_follow_the_concurrency_limit(self):
        from traitmark import provider

        lock, active, peak = threading.Lock(), [0], [0]

        def embed(client, texts, *args, n_jobs, **kwargs):
            with lock:
                active[0] += n_jobs
                peak[0] = max(peak[0], active[0])
            time.sleep(.02)
            with lock:
                active[0] -= n_jobs

        done = []
        with patch.object(provider, 'embed_vectors', side_effect=embed):
            warmer = provider.EmbeddingCacheWarmer(None, 'e', 2, embedding_batch_size=1, coalesce=1,
                                                   concurrency=FixedConcurrency(3))
            for index in range(30):
                warmer.submit([f'S{index}'], lambda: done.append(1))
            deadline = time.monotonic() + 5
            while len(done) < 30 and time.monotonic() < deadline:
                time.sleep(.01)
            warmer.close()
        self.assertEqual(len(done), 30)
        self.assertEqual(peak[0], 3)

    def test_failures_still_report(self):
        from traitmark import provider

        done = threading.Event()
        with patch.object(provider, 'embed_vectors', side_effect=ValueError('down')):
            warmer = provider.EmbeddingCacheWarmer(None, 'e', 2, workers=1)
            warmer.submit(['S'], done.set)
            self.assertTrue(done.wait(5))
            warmer.close()


if __name__ == '__main__':
    unittest.main()


class WaitForResultsTests(unittest.TestCase):
    def test_progress_counts_results_as_they_finish_and_returns_them_in_order(self):
        from concurrent.futures import Future

        futures = [Future() for _ in range(4)]
        # The second sentence repeats the first and shares its future.
        ordered = [futures[0], futures[0], futures[1], futures[2], futures[3]]
        updates = []
        bar = SimpleNamespace(update=lambda n=1: updates.append(n))
        result = {}
        thread = threading.Thread(target=lambda: result.update(value=paraphrasing.wait_for_results(ordered, bar)))
        with patch.object(paraphrasing, 'PREFETCH_POLL_SECONDS', .01):
            thread.start()
            for index in (3, 2, 1):
                futures[index].set_result([f'p{index}'])
            deadline = time.monotonic() + 5
            while sum(updates) < 3 and time.monotonic() < deadline:
                time.sleep(.01)
            # Everything after the first sentence is counted while it is still missing.
            self.assertEqual(sum(updates), 3)
            self.assertTrue(thread.is_alive())
            futures[0].set_result(['p0'])
            thread.join(5)
        self.assertEqual(sum(updates), 5)
        self.assertEqual(result['value'], [['p0'], ['p0'], ['p1'], ['p2'], ['p3']])


class ReadyOrderTests(unittest.TestCase):
    def test_documents_after_a_slow_request_are_processed_first(self):
        from traitmark.collection import ready_order

        release = threading.Event()
        client = FakeClient(delay=0)
        create = client.create

        def slow_first(**body):
            if body['input'] == 'A1.':
                release.wait(5)
            return create(**body)

        client.responses.create = slow_first
        documents = [('a', ['A1.', 'A2.']), ('b', ['B1.']), ('c', ['C1.', 'C2.'])]
        remaining = list(enumerate((key, ' '.join(sentences)) for key, sentences in documents))
        prefetcher = ParaphrasePrefetcher(client, documents, model='m', count=2, thinking_effort='none',
                                          concurrency=FixedConcurrency(4))
        order = []
        with prefetching(prefetcher), patch.object(paraphrasing, 'PREFETCH_POLL_SECONDS', .01):
            for index, (key, _) in ready_order(remaining, prefetcher):
                order.append(key)
                prefetcher.begin(key, drop_earlier=False)
                sentences = dict(documents)[key]
                result = generate_paraphrases(None, sentences, 'm', 2, thinking_effort='none', progress=False)
                self.assertEqual(result, [[f'{sentence} #0.', f'{sentence} #1.'] for sentence in sentences])
                prefetcher.discard(key)
                if len(order) == 2:
                    # Only the slow document is left, with one of its two sentences ready.
                    deadline = time.monotonic() + 5
                    while prefetcher.closest(['a']) != (1, 2) and time.monotonic() < deadline:
                        time.sleep(.01)
                    self.assertEqual(prefetcher.closest(['a']), (1, 2))
                    release.set()
            self.assertEqual(prefetcher.outstanding, 0)
        # The documents behind the slow request did not wait for it, and every sentence was requested once.
        self.assertEqual(order, ['b', 'c', 'a'])
        self.assertEqual(sorted(client.sentences), ['A1.', 'A2.', 'B1.', 'C1.', 'C2.'])

    def test_documents_not_prefetched_are_processed_in_order(self):
        from traitmark.collection import ready_order

        prefetcher = SimpleNamespace(ready_key=lambda keys: None, is_queued=lambda key: False)
        remaining = list(enumerate([('a', 'A.'), ('b', 'B.')]))
        self.assertEqual([key for _, (key, _) in ready_order(remaining, prefetcher)], ['a', 'b'])

    def test_waiting_shows_the_paraphrases_of_the_closest_document(self):
        from traitmark import collection

        calls = []
        prefetcher = SimpleNamespace(ready_key=lambda keys: calls.append(1) or (keys[0] if len(calls) > 2 else None),
                                     is_queued=lambda key: True, closest=lambda keys: (158, 159))
        remaining = list(enumerate([('a', 'A.')]))
        with patch.object(collection, 'tqdm') as bar_type, patch.object(paraphrasing, 'PREFETCH_POLL_SECONDS', .01):
            self.assertEqual([key for _, (key, _) in collection.ready_order(remaining, prefetcher)], ['a'])
        bar_type.assert_called_once_with(total=159, desc='Paraphrasing', unit='sentence', position=1, leave=False)
        self.assertEqual(bar_type.return_value.n, 158)
        bar_type.return_value.close.assert_called_once()

    def test_collection_output_keeps_the_input_order(self):
        import sqlite3
        import tempfile
        from pathlib import Path

        from traitmark import collection

        documents = [('a', 'A.'), ('b', 'B.'), ('c', 'C.')]

        class Prefetcher:
            # Readies the documents in reverse order.
            def ready_key(self, keys):
                return keys[-1]

            def is_queued(self, key):
                return True

            def begin(self, key, drop_earlier=True):
                pass

            def discard(self, key):
                pass

            def progress(self):
                return 0.

            def finished(self, key):
                pass

        processed = []

        def process(operation, key, text, *args):
            processed.append(key)
            return f'{text} rewritten', f'report {key}', {'z': 1.}

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'out.jsonl'
            db = sqlite3.connect(':memory:')
            db.execute('CREATE TABLE results (id TEXT, text TEXT, report TEXT, statistics TEXT)')
            with patch.object(collection, 'paraphrase_prefetcher', return_value=Prefetcher()), \
                    patch.object(collection, 'process_document', side_effect=process), \
                    patch.object(collection, 'tqdm'), patch.object(collection.click, 'echo') as echo:
                collection.process_pending(db, 'embed', documents, set(), output, False,
                                           {'n_jobs': 1, 'batch': False})
            lines = [json.loads(line) for line in output.read_text().splitlines()]
        self.assertEqual(processed, ['c', 'b', 'a'])
        self.assertEqual([call.args[0] for call in echo.call_args_list], ['\nreport a', '\nreport b', '\nreport c'])
        self.assertEqual(lines, [{'id': key, 'text': f'{text} rewritten'} for key, text in documents])


class ContextLengthTests(unittest.TestCase):
    def client(self, context_length, reject_above=None):
        import httpx2 as httpx
        from openai import BadRequestError

        client = FakeClient(delay=0)
        client.limits = []
        create = client.create

        def limited(**body):
            client.limits.append(body.get('max_output_tokens'))
            if reject_above is not None and body['max_output_tokens'] > reject_above:
                request = httpx.Request('POST', 'http://x/v1/responses')
                raise BadRequestError(
                    f'max_output_tokens={body["max_output_tokens"]} cannot be greater than max_model_len=16384.',
                    response=httpx.Response(400, request=request), body=None)
            return create(**body)

        client.responses.create = limited
        models = [SimpleNamespace(id='m', model_dump=lambda: {'id': 'm', 'max_model_len': context_length})]
        client.models = SimpleNamespace(list=lambda: models)
        return client

    def test_output_limit_leaves_room_for_the_prompt(self):
        from traitmark.paraphrasing import ParaphraseRequester, paraphrase_body

        # A sentence of about 2,340 characters asked for 17,170 output tokens with thinking low.
        sentence = 'word ' * 500
        body = paraphrase_body(sentence, 'm', 10, thinking_effort='low')
        self.assertGreater(body['max_output_tokens'], 16384)
        client = self.client(16384)
        ParaphraseRequester(client, 2).request(1, body)
        prompt = (len(body['instructions']) + len(sentence)) * paraphrasing.PROMPT_TOKENS_PER_CHARACTER
        self.assertLessEqual(client.limits[0] + prompt, 16384)
        # Short sentences keep their limit.
        short = paraphrase_body('Short.', 'm', 10, thinking_effort='low')
        ParaphraseRequester(client, 2).request(1, short)
        self.assertEqual(client.limits[1], short['max_output_tokens'])

    def test_requests_rejected_as_too_long_are_repeated_with_a_lower_limit(self):
        from traitmark.paraphrasing import ParaphraseRequester, paraphrase_body

        body = paraphrase_body('word ' * 500, 'm', 10, thinking_effort='low')
        # The server does not report its context length, and rejects the first two limits.
        client = self.client(None, reject_above=body['max_output_tokens'] * .7)
        requester = ParaphraseRequester(client, 2)
        self.assertEqual(len(requester.request(1, body)), 2)
        self.assertEqual(client.limits[0], body['max_output_tokens'])
        self.assertEqual(len(client.limits), 3)
        self.assertLess(client.limits[2], client.limits[1])
        self.assertEqual(requester.counts, {'retries': 2, 'fallbacks': 0})

    def test_providers_without_model_lists_keep_the_limit(self):
        from traitmark.paraphrasing import ParaphraseRequester, paraphrase_body

        client = FakeClient(delay=0)
        seen = []
        create = client.create
        client.responses.create = lambda **body: seen.append(body.get('max_output_tokens')) or create(**body)
        body = paraphrase_body('word ' * 500, 'm', 10, thinking_effort='low')
        ParaphraseRequester(client, 2).request(1, body)
        self.assertEqual(seen, [body['max_output_tokens']])


class DaemonExecutorTests(unittest.TestCase):
    """A failed run must exit at once, without waiting for the requests still in flight."""

    def test_results_errors_and_cancellation(self):
        """Check that the executor delivers results and errors, and cancels queued work on shutdown."""

        from concurrent.futures import as_completed
        from traitmark.concurrency import DaemonExecutor

        executor = DaemonExecutor(2)
        futures = [executor.submit(lambda value: value * 2, value) for value in range(10)]
        self.assertEqual(sorted(future.result(timeout=5) for future in as_completed(futures, timeout=5)),
                         list(range(0, 20, 2)))
        with self.assertRaisesRegex(ValueError, 'failed'):
            executor.submit(lambda: (_ for _ in ()).throw(ValueError('failed'))).result(timeout=5)
        release = threading.Event()
        running = [executor.submit(release.wait) for _ in range(2)]
        queued = executor.submit(lambda: None)
        time.sleep(.2)
        executor.shutdown(wait=False, cancel_futures=True)
        self.assertTrue(queued.cancelled())
        release.set()
        self.assertEqual([future.result(timeout=5) for future in running], [True, True])
        with self.assertRaises(RuntimeError):
            executor.submit(lambda: None)

    def test_failed_run_exits_while_requests_are_in_flight(self):
        """Check that a process exits after an error although other documents and requests are still running."""

        import subprocess
        import sys
        import textwrap
        script = textwrap.dedent('''
            import sys, threading, time, click
            from types import SimpleNamespace
            from unittest.mock import patch
            from traitmark import collection, provider
            in_flight = threading.Event()

            def detect(key, text, options, pool):
                if key == 'bad':
                    in_flight.wait(5)
                    raise click.ClickException('failed')
                in_flight.set()
                threading.Event().wait()  # never returns, like a hanging request

            def request(item):
                if item.input_count == 2:
                    in_flight.wait(5)
                    raise ValueError('failed')
                in_flight.set()
                threading.Event().wait()

            try:
                if sys.argv[1] == 'documents':
                    with patch.object(collection, 'detect_document_thread', detect):
                        list(collection.threaded_detection(enumerate([('bad', ''), ('slow', '')]), {}, None, 2))
                else:
                    provider.map_in_threads(request, [SimpleNamespace(input_count=1), SimpleNamespace(input_count=2)],
                                            2, None)
            except (click.ClickException, ValueError):
                print('failed', flush=True)
        ''')
        for pool in ('documents', 'embeddings'):
            with self.subTest(pool=pool):
                result = subprocess.run([sys.executable, '-c', script, pool], capture_output=True, text=True,
                                        timeout=30)
                self.assertEqual(result.stdout.strip(), 'failed', result.stderr)
