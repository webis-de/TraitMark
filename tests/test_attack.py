import unittest
from unittest.mock import patch

from click.testing import CliRunner

from posthoc_watermarking.attack import main, select_candidate


class AttackTests(unittest.TestCase):
    def test_openai_bigram_uses_context_and_best_bertscore_baseline(self):
        from contextlib import nullcontext
        from threading import Lock
        from types import SimpleNamespace
        from unittest.mock import Mock
        from posthoc_watermarking.attack import BigramOpenAIAttack

        attack = BigramOpenAIAttack.__new__(BigramOpenAIAttack)
        attack.client = Mock()
        attack.client.responses.create.return_value = SimpleNamespace(
            status='completed', output_text='1. Similar.\n2. Best.\n3. Different.')
        attack.model, attack.candidates, attack.threshold = 'gpt-6-luna', 3, 0.1
        attack.max_output_tokens = None
        attack.torch, attack.scoring_lock = SimpleNamespace(inference_mode=nullcontext), Lock()
        attack.scorer = SimpleNamespace(score=Mock(return_value=(None, None,
                                            SimpleNamespace(tolist=lambda: [.86, 1., .95]))))
        ids = {'Original.': [1, 2, 3], 'Similar.': [4, 5], 'Best.': [1, 2], 'Different.': [6, 7]}
        attack.tokenizer = lambda text: {'input_ids': ids[text]}
        self.assertEqual(attack.sentence('Original.', ['Earlier.']), 'Different.')
        request = attack.client.responses.create.call_args.kwargs
        self.assertIn("Previous context: ['Earlier.']", request['input'])
        self.assertEqual(request['model'], 'gpt-6-luna')

    def test_empty_beams_are_excluded_before_scoring(self):
        from contextlib import nullcontext
        from types import SimpleNamespace
        from unittest.mock import Mock
        from posthoc_watermarking.attack import BigramAttack

        attack = BigramAttack.__new__(BigramAttack)
        attack.torch = SimpleNamespace(inference_mode=nullcontext)
        attack.device, attack.beams, attack.threshold = 'cpu', 2, 0.1
        tensor = SimpleNamespace(to=lambda device: [])
        attack.tokenizer = Mock(side_effect=lambda text, **kwargs: {
            'input_ids': tensor if isinstance(text, list) else []})
        attack.tokenizer.batch_decode.return_value = ['', ' Good. ', '  ']
        attack.overlap_tokenizer = lambda text: {'input_ids': [1, 2]}
        attack.model = SimpleNamespace(generate=Mock(return_value=[]))
        attack.scorer = SimpleNamespace(score=Mock(return_value=(None, None, SimpleNamespace(tolist=lambda: [1.0]))))

        self.assertEqual(attack.sentence('Original.'), 'Good.')
        attack.scorer.score.assert_called_once_with(['Good.'], ['Original.'])
        attack.tokenizer.batch_decode.return_value = ['', '  ']
        attack.scorer.score.reset_mock()
        self.assertEqual(attack.sentence('Original.'), 'Original.')
        attack.scorer.score.assert_not_called()

    def test_long_sentence_chunks_preserve_all_text(self):
        from posthoc_watermarking.attack import BigramAttack

        attack = BigramAttack.__new__(BigramAttack)
        attack.tokenizer = lambda text, **kwargs: {'input_ids': list(range(len(text.split()) + 1))}
        attack.sentence = lambda text: '[' + text + ']'
        sentence = ' '.join(str(i) for i in range(130))
        result = attack.long_sentence(sentence)
        self.assertEqual(result.replace('[', '').replace(']', ''), sentence)
        self.assertEqual(result.count('['), 3)

    def test_overlap_quality_length_and_ties(self):
        original = [1, 2, 3, 4]
        candidates = [[1, 2, 3], [9, 8, 7], [9, 7, 8], [5, 6, 7, 8, 9, 10, 11]]
        self.assertEqual(select_candidate(original, candidates, [1.0, 0.89, 0.95, 1.0], 0.1), 2)
        self.assertEqual(select_candidate(original, candidates[:2], [1.0, 0.95], 0.1), 1)

    def test_long_candidate_can_win(self):
        self.assertEqual(select_candidate([1, 2, 3], [[1, 2, 3], [4, 5, 6, 7, 8]], [1.0, 0.95], 0.1), 1)

    def test_negative_baseline_falls_back_to_first_beam(self):
        self.assertEqual(select_candidate([1, 2, 3], [[1, 2, 3], [4, 5]], [-0.1, -0.2], 0.1), 0)

    def test_jsonl_batch_preserves_ids(self):
        runner = CliRunner()
        with runner.isolated_filesystem():
            with open('in.jsonl', 'w') as f:
                f.write('{"id": 3, "text": "First."}\n{"id": "x", "text": "Second."}\n')
            with patch('posthoc_watermarking.attack.BigramAttack') as attack:
                attack.return_value.text.side_effect = lambda text: text.upper()
                result = runner.invoke(main, ['attack-many', 'in.jsonl', 'out.jsonl'])
            self.assertEqual(result.exit_code, 0, result.output)
            with open('out.jsonl') as f:
                import json
                self.assertEqual([json.loads(line) for line in f], [
                    {'id': 3, 'text': 'FIRST.'}, {'id': 'x', 'text': 'SECOND.'}])

    def test_api_prompt_and_model(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from posthoc_watermarking.attack import FullParaphraseAttack
        client = Mock()
        client.responses.create.return_value = SimpleNamespace(status='completed', output_text='Rewritten.')
        self.assertEqual(FullParaphraseAttack(client, 'gpt-6-luna').text('Source text.'), 'Rewritten.')
        client.responses.create.assert_called_once_with(model='gpt-6-luna', input='Paraphrase: Source text.')

    def test_incomplete_response_reports_reason_and_token_limit(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from posthoc_watermarking.attack import FullParaphraseAttack
        client = Mock()
        client.responses.create.return_value = SimpleNamespace(
            status='incomplete', output_text='partial',
            incomplete_details=SimpleNamespace(reason='max_output_tokens'))
        with self.assertRaisesRegex(ValueError, 'max_output_tokens.*--max-output-tokens'):
            FullParaphraseAttack(client, 'model', 4096).text('text')
        client.responses.create.assert_called_once_with(model='model', input='Paraphrase: text', max_output_tokens=4096)

    def test_parallel_paraphrases_and_failure_drain(self):
        from threading import Barrier
        from posthoc_watermarking.attack import parallel_paraphrases
        barrier = Barrier(2, timeout=3)

        class Attack:
            def text(self, value):
                barrier.wait()
                if value == 'bad':
                    raise ValueError('failed')
                return value.upper()

        results = []
        with self.assertRaisesRegex(ValueError, 'failed'):
            for result in parallel_paraphrases(Attack(), [(1, 'good'), (2, 'bad')], 2):
                results.append(result)
        self.assertEqual(results, [(1, 'GOOD')])

    def test_content_filter_skips_record_and_continues(self):
        from posthoc_watermarking.attack import ContentFiltered, parallel_paraphrases

        class Attack:
            def text(self, value):
                if value == 'filtered':
                    raise ContentFiltered('filtered')
                return value.upper()

        self.assertEqual(list(parallel_paraphrases(Attack(), [(1, 'filtered'), (2, 'good')], 1)), [(2, 'GOOD')])

    def test_interrupted_batch_resumes_completed_ids(self):
        import json
        from pathlib import Path
        runner = CliRunner()
        with runner.isolated_filesystem():
            Path('in.jsonl').write_text('{"id": 1, "text": "first"}\n{"id": 2, "text": "second"}\n')
            with patch('posthoc_watermarking.attack.BigramAttack') as attack:
                attack.return_value.text.side_effect = ['FIRST', RuntimeError('interrupted')]
                result = runner.invoke(main, ['attack-many', 'in.jsonl', 'out.jsonl'])
                self.assertNotEqual(result.exit_code, 0)
                self.assertEqual(json.loads(Path('out.jsonl').read_text()), {'id': 1, 'text': 'FIRST'})
                attack.return_value.text.side_effect = ['SECOND']
                result = runner.invoke(main, ['attack-many', 'in.jsonl', 'out.jsonl'])
                self.assertEqual(result.exit_code, 0, result.output)
                self.assertEqual(attack.return_value.text.call_args.args, ('second',))
            self.assertEqual([json.loads(line) for line in Path('out.jsonl').read_text().splitlines()],
                             [{'id': 1, 'text': 'FIRST'}, {'id': 2, 'text': 'SECOND'}])

    def test_directory_batch(self):
        from pathlib import Path
        runner = CliRunner()
        with runner.isolated_filesystem():
            Path('input/nested').mkdir(parents=True)
            Path('input/nested/a.txt').write_text('hello')
            with patch('posthoc_watermarking.attack.BigramAttack') as attack:
                attack.return_value.text.return_value = 'rewritten'
                result = runner.invoke(main, ['attack-many', 'input', 'output'])
            self.assertEqual(result.exit_code, 0, result.output)
            self.assertEqual(Path('output/nested/a.txt').read_text(), 'rewritten')

    def test_extensionless_and_dev_null_outputs(self):
        from pathlib import Path
        runner = CliRunner()
        with runner.isolated_filesystem():
            Path('input').write_text('{"id":1,"text":"hello"}\n')
            with patch('posthoc_watermarking.attack.BigramAttack') as attack:
                attack.return_value.text.return_value = 'rewritten'
                result = runner.invoke(main, ['attack-many', 'input', 'output'])
                self.assertEqual(result.exit_code, 0, result.output)
                result = runner.invoke(main, ['attack', 'input', '-o', '/dev/null'])
                self.assertEqual(result.exit_code, 0, result.output)

    def test_semstamp_prompt_is_preserved_and_resume_accepts_metadata(self):
        import json
        from pathlib import Path
        runner = CliRunner()
        with runner.isolated_filesystem():
            records = [{'id': 1, 'text': 'first', 'prompt': 'original prompt'},
                       {'id': 2, 'text': 'second', 'prompt': 'another prompt'}]
            Path('in.jsonl').write_text(''.join(json.dumps(record) + '\n' for record in records))
            with patch('posthoc_watermarking.attack.BigramAttack') as attack:
                attack.return_value.text.side_effect = ['FIRST', RuntimeError('interrupted')]
                result = runner.invoke(main, ['attack-many', 'in.jsonl', 'out.jsonl'])
                self.assertNotEqual(result.exit_code, 0)
                attack.return_value.text.side_effect = ['SECOND']
                result = runner.invoke(main, ['attack-many', 'in.jsonl', 'out.jsonl'])
                self.assertEqual(result.exit_code, 0, result.output)
                self.assertEqual(attack.return_value.text.call_args.args, ('second',))
            output = [json.loads(line) for line in Path('out.jsonl').read_text().splitlines()]
            self.assertEqual(output, [{**records[0], 'text': 'FIRST'}, {**records[1], 'text': 'SECOND'}])

    def test_refuses_same_path(self):
        runner = CliRunner()
        with runner.isolated_filesystem():
            with open('text.txt', 'w') as f:
                f.write('Text.')
            self.assertNotEqual(runner.invoke(main, ['attack', 'text.txt', '-o', 'text.txt']).exit_code, 0)


if __name__ == '__main__':
    unittest.main()
