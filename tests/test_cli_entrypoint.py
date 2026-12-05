import json
import subprocess
import sys
import unittest
from pathlib import Path

from click.testing import CliRunner

from posthoc_watermarking.cli import main
from tests import temporary_working_directory

HEAVY_MODULES = ('numpy', 'numba', 'openai', 'scipy', 'statsmodels', 'torch', 'transformers', 'bert_score', 'nltk',
                 'pysbd')


def loaded_heavy_modules(code: str) -> list[str]:
    """Run code in a fresh interpreter and list the heavy modules it imported."""

    script = f'{code}\nimport json, sys\nprint(json.dumps([m for m in {HEAVY_MODULES!r} if m in sys.modules]))'
    result = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True, check=True)
    return json.loads(result.stdout.strip().splitlines()[-1])


class LazyLoadingTests(unittest.TestCase):
    def test_importing_cli_loads_no_heavy_dependencies(self):
        """Importing the CLI must stay fast, so heavy libraries load only when a command runs."""

        self.assertEqual(loaded_heavy_modules('import posthoc_watermarking.cli'), [])

    def test_help_of_every_command_loads_no_heavy_dependencies(self):
        """Showing help for any command must not import the command's implementation."""

        commands = [[], *([name] for name in main.commands),
                    ['attack', 'bigram'], ['attack-many', 'full-paraphrase']]
        code = ('from click.testing import CliRunner\n'
                'from posthoc_watermarking.cli import main\n'
                f'for args in {commands!r}:\n'
                '    result = CliRunner().invoke(main, [*args, "--help"])\n'
                '    assert result.exit_code == 0, (args, result.output)\n')
        self.assertEqual(loaded_heavy_modules(code), [])


class CommandTests(unittest.TestCase):
    def test_all_commands_are_registered_under_one_entry_point(self):
        """Check that the former separate tools are subcommands of the main CLI."""

        self.assertEqual(set(main.commands), {
            'embed', 'detect', 'embed-many', 'detect-many', 'summary', 'fit-embedding-transform',
            'bertscore', 'bertscore-many', 'attack', 'attack-many', 'serve'})
        expected = {'bigram', 'full-paraphrase', 'synonyms', 'sentence-merges', 'remove-first-sentence'}
        self.assertEqual(set(main.commands['attack'].commands), expected)
        self.assertEqual(set(main.commands['attack-many'].commands), expected)


class ValidationTests(unittest.TestCase):
    """Invalid option combinations must fail before any file is read or API is called."""

    def invoke(self, *args):
        return CliRunner().invoke(main, [str(arg) for arg in args])

    def assert_fails(self, args, message):
        result = self.invoke(*args)
        self.assertNotEqual(result.exit_code, 0, result.output)
        self.assertIn(message, result.output)

    def test_watermark_option_combinations(self):
        """Check the scoring, seeding and calibration option checks."""

        with temporary_working_directory():
            Path('input.txt').write_text('First. Second.')
            cases = [
                (['detect', 'input.txt', '--align'], '--align requires positional key vectors'),
                (['detect', 'input.txt', '--fourier-mc-method', 'sign'], 'requires --fourier-resamples greater'),
                (['detect', 'input.txt', '--fourier-mc-method', 'sign', '--fourier-resamples', '9', '--seeding',
                  'lsh'], 'requires Fourier seeding'),
                (['detect', 'input.txt', '--dimensions', '1'], 'at least two dimensions'),
                (['embed', 'input.txt', 'out.txt', '--dimensions', '1'], 'at least two dimensions'),
                (['detect-many', 'input.txt', '--dimensions', '1'], 'at least two dimensions'),
                (['embed', 'input.txt', 'out.txt', '--pairing', 'overlapping', '--scoring', 'ordinary'],
                 '--pairing requires --scoring contrastive'),
                (['detect', 'input.txt', '--seeding', 'lsh', '--pairing', 'non-overlapping'],
                 'requires overlapping contrastive pairs'),
            ]
            for args, message in cases:
                with self.subTest(args=args):
                    self.assert_fails(args, message)

    def test_batch_and_cancel_requirements(self):
        """Check that batch-only options are rejected without --batch and vice versa."""

        with temporary_working_directory():
            Path('input.txt').write_text('First. Second.')
            Path('outputs').mkdir()
            cases = [
                (['embed', 'input.txt', 'out.txt', '--batch', '--max-candidate-sets', '2'],
                 'cannot be combined with --max-candidate-sets'),
                (['embed-many', 'input.txt', 'out.jsonl', '--batch', '--max-candidate-sets', '2'],
                 'cannot be combined with --max-candidate-sets'),
                (['detect', 'input.txt', '--batch'], '--batch requires an output file'),
                (['detect-many', 'input.txt', '--batch'], '--batch requires an output file'),
                (['embed-many', 'input.txt', 'outputs', '--batch'], '--batch requires an output file'),
                (['embed', 'input.txt', 'out.txt', '--cancel'], '--cancel requires --batch'),
            ]
            for args, message in cases:
                with self.subTest(args=args):
                    self.assert_fails(args, message)
            self.assertFalse(Path('out.txt').exists())

    def test_outputs_must_not_overwrite_inputs(self):
        """Check that outputs cannot replace their own inputs."""

        with temporary_working_directory():
            Path('input.txt').write_text('First. Second.')
            Path('collection').mkdir()
            Path('collection/a.txt').write_text('First.')
            cases = [
                (['detect', 'input.txt', 'input.txt'], 'distinct from the input'),
                (['fit-embedding-transform', 'input.txt', '-o', 'input.txt'], 'separate from the calibration inputs'),
                (['fit-embedding-transform', 'collection', '-o', 'collection/new.txt'],
                 'separate from the calibration inputs'),
                (['bertscore-many', 'collection', 'input.txt', '-o', 'input.txt'], 'separate from the input'),
            ]
            for args, message in cases:
                with self.subTest(args=args):
                    self.assert_fails(args, message)
            self.assertEqual(Path('input.txt').read_text(), 'First. Second.')

    def test_attack_and_serve_options(self):
        """Check the attack rate and server port checks."""

        with temporary_working_directory():
            Path('input.txt').write_text('First. Second.')
            self.assert_fails(['attack', 'synonyms', 'input.txt', 'out.txt', '--rate', '.1', '--rate', '.1'],
                              'Each --rate must be distinct')
            self.assert_fails(['serve', '--paraphrase-model', 'p', '--embedding-model', 'e', '--port', '8001'],
                              'ports must be distinct')

    def test_non_finite_floats_are_rejected(self):
        """FloatRange lets NaN through, so the finite check must catch it."""

        with temporary_working_directory():
            Path('input.txt').write_text('First. Second.')
            self.assert_fails(['detect', 'input.txt', '--lsh-margin', 'nan'], 'Must be finite')


if __name__ == '__main__':
    unittest.main()
