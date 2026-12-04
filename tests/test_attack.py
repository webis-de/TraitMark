import unittest
from unittest.mock import patch

from click.testing import CliRunner

from posthoc_watermarking.attack import select_candidate
from posthoc_watermarking.cli import main
from tests import temporary_working_directory


class AttackTests(unittest.TestCase):
    def test_remove_first_sentence_single_and_many(self):
        import json
        from pathlib import Path

        with temporary_working_directory():
            Path('input.txt').write_text('First sentence. Second sentence. Third sentence.')
            result = CliRunner().invoke(main, ['attack', 'remove-first-sentence', 'input.txt', 'output.txt'])
            self.assertEqual(result.exit_code, 0, result.output)
            self.assertEqual(Path('output.txt').read_text().strip(), 'Second sentence. Third sentence.')

            Path('input.jsonl').write_text(json.dumps({'id': 'a', 'text': 'Only sentence.', 'extra': 1}) + '\n')
            result = CliRunner().invoke(main, ['attack-many', 'remove-first-sentence', 'input.jsonl', 'output.jsonl'])
            self.assertEqual(result.exit_code, 0, result.output)
            self.assertEqual(json.loads(Path('output.jsonl').read_text()), {'id': 'a', 'text': '', 'extra': 1})

    def test_synonym_rate_targets_category_and_caps_at_usable_synonyms(self):
        import re
        from types import SimpleNamespace
        from posthoc_watermarking.attack import SynonymAttack

        attack = SynonymAttack.__new__(SynonymAttack)
        attack.tokenizer = SimpleNamespace(span_tokenize=lambda text: (m.span() for m in re.finditer(r'\w+', text)))
        attack.nltk = SimpleNamespace(pos_tag=lambda tokens: [(token, 'NN') for token in tokens])
        attack.synonyms = lambda word, tag: {'one': ['first'], 'two': ['second']}.get(word, [])
        attack.seed, attack.replace = 42, 'content-words'
        attack.category_words = attack.replaced_words = 0
        text = 'one two three four five six seven eight nine ten'
        attack.rate = .1
        self.assertEqual(sum(a != b for a, b in zip(text.split(), attack.text(text).split())), 1)
        attack.rate = .5
        self.assertEqual(sum(a != b for a, b in zip(text.split(), attack.text(text).split())), 2)
        self.assertEqual((attack.replaced_words, attack.category_words), (3, 20))

    def test_synonym_batch_reports_effective_rate(self):
        import re
        from pathlib import Path
        from types import SimpleNamespace
        from posthoc_watermarking.attack import SynonymAttack

        attack = SynonymAttack.__new__(SynonymAttack)
        attack.tokenizer = SimpleNamespace(span_tokenize=lambda text: (m.span() for m in re.finditer(r'\w+', text)))
        attack.nltk = SimpleNamespace(pos_tag=lambda tokens: [(token, 'NN') for token in tokens])
        attack.synonyms = lambda word, tag: ['first'] if word == 'one' else []
        attack.seed, attack.replace, attack.rate = 42, 'all', .5
        attack.category_words = attack.replaced_words = 0
        with temporary_working_directory(), patch('posthoc_watermarking.attack.SynonymAttack', return_value=attack):
            Path('in.jsonl').write_text('{"id": 1, "text": "one two"}\n{"id": 2, "text": "three four"}\n')
            result = CliRunner().invoke(main, ['attack-many', 'synonyms', 'in.jsonl', 'out.jsonl',
                                               '--rate', '.5', '--replace', 'all'])
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn('nominal 50%, effective 25.00% (1/4 words)', result.output)

    def test_synonym_rates_use_selected_word_category(self):
        import re
        from types import SimpleNamespace
        from posthoc_watermarking.attack import SynonymAttack

        for category, expected_total, expected_replacements in [('all', 4, 2), ('content-words', 2, 1)]:
            with self.subTest(category=category):
                attack = SynonymAttack.__new__(SynonymAttack)
                attack.tokenizer = SimpleNamespace(span_tokenize=lambda text: (m.span() for m in re.finditer(r'\w+', text)))
                attack.nltk = SimpleNamespace(pos_tag=lambda tokens: list(zip(tokens, ['DT', 'NN', 'CC', 'NN'])))
                attack.synonyms = lambda word, tag: [word + 'alt']
                attack.seed, attack.replace, attack.rate = 42, category, .5
                attack.category_words = attack.replaced_words = 0
                attack.text('the cat and dog')
                self.assertEqual((attack.category_words, attack.replaced_words),
                                 (expected_total, expected_replacements))

    def test_multiple_attack_rates_produce_separate_outputs(self):
        from pathlib import Path

        runner = CliRunner()
        with temporary_working_directory():
            Path('input.txt').write_text('First. Second.')
            for group in ('attack', 'attack-many'):
                for method in ('synonyms', 'sentence-merges'):
                    with self.subTest(group=group, method=method), patch('posthoc_watermarking.attack.process') as process:
                        result = runner.invoke(main, [group, method, 'input.txt', 'output.txt',
                                                      '--rate', '0.1', '--rate', '0.25'])
                        self.assertEqual(result.exit_code, 0, result.output)
                        self.assertEqual([call.args[1] for call in process.call_args_list],
                                         [Path('output-10.txt'), Path('output-25.txt')])
                        self.assertEqual([call.kwargs['rate'] for call in process.call_args_list], [.1, .25])

    def test_openai_bigram_uses_context_and_best_bertscore_baseline(self):
        """Check that openai bigram uses context and best bertscore baseline."""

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
        """Check that empty beams are excluded before scoring."""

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
        """Check that long sentence chunks preserve all text."""

        from posthoc_watermarking.attack import BigramAttack

        attack = BigramAttack.__new__(BigramAttack)
        attack.tokenizer = lambda text, **kwargs: {'input_ids': list(range(len(text.split()) + 1))}
        attack.sentence = lambda text: '[' + text + ']'
        sentence = ' '.join(str(i) for i in range(130))
        result = attack.long_sentence(sentence)
        self.assertEqual(result.replace('[', '').replace(']', ''), sentence)
        self.assertEqual(result.count('['), 3)

    def test_overlap_quality_length_and_ties(self):
        """Check that overlap quality length and ties."""

        original = [1, 2, 3, 4]
        candidates = [[1, 2, 3], [9, 8, 7], [9, 7, 8], [5, 6, 7, 8, 9, 10, 11]]
        self.assertEqual(select_candidate(original, candidates, [1.0, 0.89, 0.95, 1.0], 0.1), 2)
        self.assertEqual(select_candidate(original, candidates[:2], [1.0, 0.95], 0.1), 1)

    def test_long_candidate_can_win(self):
        """Check that long candidate can win."""

        self.assertEqual(select_candidate([1, 2, 3], [[1, 2, 3], [4, 5, 6, 7, 8]], [1.0, 0.95], 0.1), 1)

    def test_negative_baseline_falls_back_to_first_beam(self):
        """Check that negative baseline falls back to first beam."""

        self.assertEqual(select_candidate([1, 2, 3], [[1, 2, 3], [4, 5]], [-0.1, -0.2], 0.1), 0)

    def test_jsonl_batch_preserves_ids(self):
        """Check that jsonl batch preserves ids."""

        runner = CliRunner()
        with temporary_working_directory():
            with open('in.jsonl', 'w') as f:
                f.write('{"id": 3, "text": "First."}\n{"id": "x", "text": "Second."}\n')
            with patch('posthoc_watermarking.attack.BigramAttack') as attack:
                attack.return_value.text.side_effect = lambda text: text.upper()
                result = runner.invoke(main, ['attack-many', 'bigram', 'in.jsonl', 'out.jsonl'])
            self.assertEqual(result.exit_code, 0, result.output)
            with open('out.jsonl') as f:
                import json
                self.assertEqual([json.loads(line) for line in f], [
                    {'id': 3, 'text': 'FIRST.'}, {'id': 'x', 'text': 'SECOND.'}])

    def test_api_prompt_and_model(self):
        """Check that api prompt and model."""

        from types import SimpleNamespace
        from unittest.mock import Mock
        from posthoc_watermarking.attack import FullParaphraseAttack
        client = Mock()
        client.responses.create.return_value = SimpleNamespace(status='completed', output_text='Rewritten.')
        self.assertEqual(FullParaphraseAttack(client, 'gpt-6-luna').text('Source text.'), 'Rewritten.')
        client.responses.create.assert_called_once_with(model='gpt-6-luna', input='Paraphrase: Source text.')

    def test_incomplete_response_reports_reason_and_token_limit(self):
        """Check that incomplete response reports reason and token limit."""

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

    def test_full_paraphrase_keeps_original_after_content_filter_retries(self):
        """Check that a filtered full-document request falls back to its input."""

        from types import SimpleNamespace
        from unittest.mock import Mock
        from posthoc_watermarking.attack import FullParaphraseAttack

        client = Mock()
        client.responses.create.return_value = SimpleNamespace(
            status='incomplete', output_text='',
            incomplete_details=SimpleNamespace(reason='content_filter'))
        self.assertEqual(FullParaphraseAttack(client, 'model').text('Source text.'), 'Source text.')
        self.assertEqual(client.responses.create.call_count, 3)

    def test_bigram_openai_keeps_filtered_sentence(self):
        """Check that a filtered sentence is retained while the attack continues."""

        from types import SimpleNamespace
        from unittest.mock import Mock
        from posthoc_watermarking.attack import BigramOpenAIAttack

        attack = BigramOpenAIAttack.__new__(BigramOpenAIAttack)
        attack.client = Mock()
        attack.client.responses.create.return_value = SimpleNamespace(
            status='incomplete', output_text='',
            incomplete_details=SimpleNamespace(reason='content_filter'))
        attack.model, attack.candidates, attack.max_output_tokens = 'model', 3, None
        self.assertEqual(attack.sentence('Keep this sentence.', []), 'Keep this sentence.')
        self.assertEqual(attack.client.responses.create.call_count, 3)

    def test_parallel_paraphrases_and_failure_drain(self):
        """Check that parallel paraphrases and failure drain."""

        from threading import Barrier
        from posthoc_watermarking.attack import parallel_paraphrases
        barrier = Barrier(2, timeout=3)

        class Attack:
            def text(self, value):
                """Provide text for the test."""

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
        """Check that content filter skips record and continues."""

        from posthoc_watermarking.attack import ContentFiltered, parallel_paraphrases

        class Attack:
            def text(self, value):
                """Provide text for the test."""

                if value == 'filtered':
                    raise ContentFiltered('filtered')
                return value.upper()

        self.assertEqual(list(parallel_paraphrases(Attack(), [(1, 'filtered'), (2, 'good')], 1)), [(2, 'GOOD')])

    def test_interrupted_batch_resumes_completed_ids(self):
        """Check that interrupted batch resumes completed ids."""

        import json
        from pathlib import Path
        runner = CliRunner()
        with temporary_working_directory():
            Path('in.jsonl').write_text('{"id": 1, "text": "first"}\n{"id": 2, "text": "second"}\n')
            with patch('posthoc_watermarking.attack.BigramAttack') as attack:
                attack.return_value.text.side_effect = ['FIRST', RuntimeError('interrupted')]
                result = runner.invoke(main, ['attack-many', 'bigram', 'in.jsonl', 'out.jsonl'])
                self.assertNotEqual(result.exit_code, 0)
                self.assertEqual(json.loads(Path('out.jsonl').read_text()), {'id': 1, 'text': 'FIRST'})
                attack.return_value.text.side_effect = ['SECOND']
                result = runner.invoke(main, ['attack-many', 'bigram', 'in.jsonl', 'out.jsonl'])
                self.assertEqual(result.exit_code, 0, result.output)
                self.assertEqual(attack.return_value.text.call_args.args, ('second',))
            self.assertEqual([json.loads(line) for line in Path('out.jsonl').read_text().splitlines()],
                             [{'id': 1, 'text': 'FIRST'}, {'id': 2, 'text': 'SECOND'}])

    def test_directory_batch(self):
        """Check that directory batch."""

        from pathlib import Path
        runner = CliRunner()
        with temporary_working_directory():
            Path('input/nested').mkdir(parents=True)
            Path('input/nested/a.txt').write_text('hello')
            with patch('posthoc_watermarking.attack.BigramAttack') as attack:
                attack.return_value.text.return_value = 'rewritten'
                result = runner.invoke(main, ['attack-many', 'bigram', 'input', 'output'])
            self.assertEqual(result.exit_code, 0, result.output)
            self.assertEqual(Path('output/nested/a.txt').read_text(), 'rewritten')

    def test_extensionless_and_dev_null_outputs(self):
        """Check that extensionless and dev null outputs."""

        from pathlib import Path
        runner = CliRunner()
        with temporary_working_directory():
            Path('input').write_text('{"id":1,"text":"hello"}\n')
            with patch('posthoc_watermarking.attack.BigramAttack') as attack:
                attack.return_value.text.return_value = 'rewritten'
                result = runner.invoke(main, ['attack-many', 'bigram', 'input', 'output'])
                self.assertEqual(result.exit_code, 0, result.output)
                result = runner.invoke(main, ['attack', 'bigram', 'input', '/dev/null'])
                self.assertEqual(result.exit_code, 0, result.output)

    def test_semstamp_prompt_is_preserved_and_resume_accepts_metadata(self):
        """Check that semstamp prompt is preserved and resume accepts metadata."""

        import json
        from pathlib import Path
        runner = CliRunner()
        with temporary_working_directory():
            records = [{'id': 1, 'text': 'first', 'prompt': 'original prompt'},
                       {'id': 2, 'text': 'second', 'prompt': 'another prompt'}]
            Path('in.jsonl').write_text(''.join(json.dumps(record) + '\n' for record in records))
            with patch('posthoc_watermarking.attack.BigramAttack') as attack:
                attack.return_value.text.side_effect = ['FIRST', RuntimeError('interrupted')]
                result = runner.invoke(main, ['attack-many', 'bigram', 'in.jsonl', 'out.jsonl'])
                self.assertNotEqual(result.exit_code, 0)
                attack.return_value.text.side_effect = ['SECOND']
                result = runner.invoke(main, ['attack-many', 'bigram', 'in.jsonl', 'out.jsonl'])
                self.assertEqual(result.exit_code, 0, result.output)
                self.assertEqual(attack.return_value.text.call_args.args, ('second',))
            output = [json.loads(line) for line in Path('out.jsonl').read_text().splitlines()]
            self.assertEqual(output, [{**records[0], 'text': 'FIRST'}, {**records[1], 'text': 'SECOND'}])

    def test_refuses_same_path(self):
        """Check that refuses same path."""

        runner = CliRunner()
        with temporary_working_directory():
            with open('text.txt', 'w') as f:
                f.write('Text.')
            result = runner.invoke(main, ['attack', 'bigram', 'text.txt', 'text.txt'])
            self.assertNotEqual(result.exit_code, 0)
            self.assertIn('Output must be separate', result.output)

    def test_full_paraphrase_local_backend(self):
        """Check that full paraphrase can select a local model backend."""

        from pathlib import Path
        runner = CliRunner()
        with temporary_working_directory():
            Path('input.txt').write_text('Source text.')
            with patch('posthoc_watermarking.attack.LocalFullParaphraseAttack') as attack:
                attack.return_value.text.return_value = 'Local rewrite.'
                result = runner.invoke(main, [
                    'attack', 'full-paraphrase', 'input.txt', 'output.txt',
                    '--backend', 'local', '--paraphrase-model', 'some-model',
                ])
            self.assertEqual(result.exit_code, 0, result.output)
            self.assertEqual(Path('output.txt').read_text(), 'Local rewrite.')
            attack.assert_called_once_with('some-model', None, 2048)


if __name__ == '__main__':
    unittest.main()
