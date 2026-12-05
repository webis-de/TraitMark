import subprocess
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import click

from posthoc_watermarking import attack as attacks
from posthoc_watermarking import inference_server
from posthoc_watermarking.attack import (ContentFiltered, FullParaphraseAttack, RemoveFirstSentenceAttack,
                                         SentenceMergeAttack, create_attack, parallel_paraphrases, run_attack)


def response(text='Paraphrased.', status='completed', reason=None):
    """Build a minimal Responses API result."""

    return SimpleNamespace(output_text=text, status=status,
                           incomplete_details=SimpleNamespace(reason=reason) if reason else None)


class RunAttackTests(unittest.TestCase):
    def test_backends_select_the_attack_method(self):
        """Check that CLI names and backends map onto the attack implementations."""

        for name, backend, method in (('bigram', 'local', 'bigram'), ('bigram', 'openai', 'bigram-openai'),
                                      ('full-paraphrase', 'openai', 'full-paraphrase'),
                                      ('full-paraphrase', 'local', 'full-paraphrase-local'),
                                      ('remove-first-sentence', None, 'remove-first-sentence')):
            with self.subTest(name=name, backend=backend), patch.object(attacks, 'process') as process:
                run_attack(name, Path('in.txt'), Path('out.txt'), many=False, backend=backend)
                process.assert_called_once_with(Path('in.txt'), Path('out.txt'), many=False, method=method)

    def test_single_rate_keeps_the_output_name(self):
        """Only several rates add a rate suffix to the output name."""

        with patch.object(attacks, 'process') as process:
            run_attack('synonyms', Path('in.txt'), Path('out.txt'), many=False, rates=(.25,))
        process.assert_called_once_with(Path('in.txt'), Path('out.txt'), many=False, method='synonyms', rate=.25)

    def test_local_full_paraphrase_requires_a_model(self):
        """Check that the local backend refuses to guess a model."""

        options = dict(client=None, paraphrase_model=None, beams=2, threshold=.1, device=None,
                       max_output_tokens=None, candidates=2, rate=.1, seed=1, replace='all')
        with self.assertRaises(click.UsageError):
            create_attack('full-paraphrase-local', **options)
        self.assertIsInstance(create_attack('sentence-merges', **options), SentenceMergeAttack)
        self.assertIsInstance(create_attack('remove-first-sentence', **options), RemoveFirstSentenceAttack)
        self.assertEqual(create_attack('full-paraphrase', **options).model, 'gpt-6-luna')


class LexicalAttackTests(unittest.TestCase):
    text = 'One is here. Two is there. Three is "quoted." Four ends... Five.'

    def test_sentence_merges_are_deterministic_and_respect_the_rate(self):
        """Merges depend only on the seed and text, and the rate sets how many boundaries change."""

        self.assertEqual(SentenceMergeAttack(0., 1).text(self.text), self.text)
        merged = SentenceMergeAttack(1., 1).text(self.text)
        # Ellipses are not sentence-ending full stops, and the last sentence keeps its period.
        self.assertEqual(merged, 'One is here; Two is there; Three is "quoted;" Four ends... Five.')
        half = SentenceMergeAttack(.5, 7).text(self.text)
        self.assertEqual(half, SentenceMergeAttack(.5, 7).text(self.text))
        self.assertEqual(sum(a != b for a, b in zip(half, self.text, strict=True)), 2)

    def test_remove_first_sentence_keeps_the_rest(self):
        """Check that only the first sentence (with its trailing whitespace) is removed."""

        attack = RemoveFirstSentenceAttack()
        self.assertEqual(attack.text('First one.  Second one.\nThird.'), 'Second one.\nThird.')
        self.assertEqual(attack.text('   '), '   ')


class FullParaphraseTests(unittest.TestCase):
    def test_retries_content_filtered_responses_then_keeps_the_original(self):
        """Filtered responses are retried, and the original survives if every attempt is filtered."""

        client = Mock()
        client.responses.create.side_effect = [response(reason='content_filter'), response(' New text. ')]
        self.assertEqual(FullParaphraseAttack(client, 'model').text('Old text.'), 'New text.')

        client.responses.create.side_effect = None
        client.responses.create.return_value = response(reason='content_filter')
        with patch.object(attacks, 'report_original_fallback') as fallback:
            self.assertEqual(FullParaphraseAttack(client, 'model').text('Old text.'), 'Old text.')
        fallback.assert_called_once_with('document')

    def test_incomplete_response_suggests_more_output_tokens(self):
        """Truncated paraphrases must fail loudly instead of returning partial text."""

        client = Mock()
        client.responses.create.return_value = response('Partial', status='incomplete', reason='max_output_tokens')
        with self.assertRaisesRegex(ValueError, 'Try increasing --max-output-tokens'):
            FullParaphraseAttack(client, 'model', max_output_tokens=10).text('Old text.')
        self.assertEqual(client.responses.create.call_args.kwargs['max_output_tokens'], 10)


class ParallelParaphraseTests(unittest.TestCase):
    def test_filtered_documents_are_skipped_and_failures_raised_after_draining(self):
        """Successful results are still yielded before the first failure is raised."""

        def paraphrase(text):
            if text == 'filtered':
                raise ContentFiltered(text)
            if text == 'broken':
                raise RuntimeError('boom')
            return text.upper()

        attack = SimpleNamespace(text=paraphrase)
        documents = [(1, 'a'), (2, 'filtered'), (3, 'b')]
        self.assertEqual(sorted(parallel_paraphrases(attack, documents, 2)), [(1, 'A'), (3, 'B')])

        results = []
        with self.assertRaisesRegex(ValueError, "Document 2: boom"):
            for item in parallel_paraphrases(attack, [(1, 'a'), (2, 'broken')], 1):
                results.append(item)
        self.assertEqual(results, [(1, 'A')])


class InferenceServerLifecycleTests(unittest.TestCase):
    def test_stop_process_escalates_to_kill(self):
        """A backend that ignores SIGTERM is killed."""

        finished = Mock(poll=Mock(return_value=0))
        inference_server.stop_process(finished)
        finished.terminate.assert_not_called()

        stubborn = Mock(poll=Mock(return_value=None))
        stubborn.wait.side_effect = [subprocess.TimeoutExpired('vllm', 10), None]
        inference_server.stop_process(stubborn)
        stubborn.terminate.assert_called_once()
        stubborn.kill.assert_called_once()

    def test_wait_for_servers_reports_exits_and_timeouts(self):
        """Startup fails clearly if a backend exits or never becomes healthy."""

        exited = Mock(poll=Mock(return_value=1), returncode=1)
        with self.assertRaisesRegex(click.ClickException, 'Embedding server exited with status 1'):
            inference_server.wait_for_servers({'Embedding': (exited, 8001)}, 5)

        running = Mock(poll=Mock(return_value=None))
        with patch.object(inference_server, 'urlopen', side_effect=OSError), \
                patch.object(inference_server.time, 'monotonic', side_effect=[0., 10.]), \
                self.assertRaisesRegex(click.ClickException, 'Timed out waiting for Paraphrase'):
            inference_server.wait_for_servers({'Paraphrase': (running, 8002)}, 5)

    def test_serve_fails_when_a_backend_exits(self):
        """The proxy stops serving and reports which backend died."""

        process = Mock()
        process.poll.side_effect = [None, None, 1, 1, 1, 1]
        options = dict(embedding_model='e', paraphrase_model='p', host='127.0.0.1', port=8000, embedding_port=8001,
                       paraphrase_port=8002, embedding_gpu_memory_utilization=.4,
                       paraphrase_gpu_memory_utilization=.4, embedding_arg=(), paraphrase_arg=('--x',),
                       startup_timeout=5, tensor_parallel_size=2, vllm_arg=('--max-model-len', '4096'),
                       embedding_device='cpu', paraphrase_device='2,3')
        with patch.object(inference_server, 'ProxyServer'), \
                patch.object(inference_server.subprocess, 'Popen', return_value=process) as popen, \
                patch.object(inference_server, 'wait_for_servers'), \
                self.assertRaisesRegex(click.ClickException, 'server exited unexpectedly'):
            inference_server.serve(**options)
        self.assertEqual(popen.call_args.args[0][-1], '--x')
        self.assertEqual(popen.call_args_list[0].kwargs['env']['CUDA_VISIBLE_DEVICES'], '')
        self.assertIn('--device', popen.call_args_list[0].args[0])
        self.assertEqual(popen.call_args_list[1].kwargs['env']['CUDA_VISIBLE_DEVICES'], '2,3')
        embed_cmd, paraphrase_cmd = (call.args[0] for call in popen.call_args_list)
        self.assertEqual(embed_cmd[embed_cmd.index('--hf-overrides') + 1], '{"is_matryoshka":true}')
        self.assertNotIn('--max-num-seqs', embed_cmd)
        self.assertEqual(paraphrase_cmd[paraphrase_cmd.index('--max-num-seqs') + 1], '32')
        self.assertEqual(paraphrase_cmd[paraphrase_cmd.index('--max-model-len') + 1], '16384')
        for call in popen.call_args_list:
            command = call.args[0]
            self.assertEqual(command[command.index('--tensor-parallel-size') + 1], '2')
            self.assertEqual(command[len(command) - 1 - command[::-1].index('--max-model-len') + 1], '4096')


if __name__ == '__main__':
    unittest.main()
