import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import click
from click.testing import CliRunner

from traitmark import cli
from traitmark.api import WatermarkConfig, watermark_options
from traitmark.rewrites import RESPLIT_LENGTH, RESPLIT_MASK, Segmenter, segment_text, segmentation_language

# Public-domain Gutenberg excerpt in which PySBD pairs an unpaired closing quotation mark with a later one
# and merges the sentences in between into one.
QUOTED = (
    'At the same time I allow it to be nature, but it is nature in its utmost corruption and degeneracy."'
    ' The truth is, that the stage after the Restoration reflects only too faithfully the manners and the'
    ' sentiments of the only society which at that period could boast of anything like organisation. The '
    'press, which now enables public opinion to exercise so powerful a control over the manners of the '
    'times, had then scarcely an existence. No standard of female honour restrained the license of wit '
    'and debauchery. If the clergy were shocked at the propagation of ideas so contrary to the whole '
    'spirit of Christianity, their natural impulse to reprove them was checked by the fear that an '
    'apparent condemnation of the practices of the Court might end in the triumph of their old enemies, '
    'the Puritans. All the elements of an old and decaying form of society that tended to atheism, '
    'cynicism, and dissolute living, exhibited themselves, therefore, in naked shamelessness on the '
    'stage. While there is nothing forced or exaggerated in his historical style, a vein of allegory runs'
    ' through the narrative of the Revolutions of the Kingdoms of Fez and Morocco, which must have had a '
    'piquant flavour for the orthodox English reader of that day. Recollections of the Protectorate would'
    ' have taken nothing of its vividness from the portrait of the Moorish priest who "began to grow into'
    ' reputation with the people by reason of his high pretensions to piety and fervent zeal for their '
    'law, illustrated by a stubborn rigidity of conversation and outward sanctity of life." When the '
    'Zeriffe, with ambitious designs on the throne, sent his sons on a pilgrimage to Mecca, the religious'
    ' buffooneries practised by the young men must have recalled to the reader circumstances more recent '
    'and personal than those which the author was apparently describing.'
)


class SegmentationTests(unittest.TestCase):
    def setUp(self):
        warnings.simplefilter('ignore', DeprecationWarning)

    def test_long_merged_sentences_are_split_again(self):
        plain = segment_text(QUOTED, 'en')
        self.assertTrue(any(len(span.sent.strip()) > RESPLIT_LENGTH for span in plain))
        resplit = segment_text(QUOTED, 'en+resplit')
        self.assertGreater(len(resplit), len(plain))
        self.assertTrue(all(len(span.sent.strip()) <= RESPLIT_LENGTH for span in resplit))
        # The spans are slices of the original text, quotation marks included, and in order. Only whitespace and
        # masked characters, such as a quotation mark that opened a merged sentence, fall between them; they stay in
        # the text but are not part of a sentence.
        cursor = 0
        for span in resplit:
            self.assertEqual(QUOTED[span.start:span.end], span.sent)
            self.assertTrue(RESPLIT_MASK.sub('', QUOTED[cursor:span.start]).isspace() or cursor == span.start)
            cursor = span.end

    def test_short_quotations_and_unmasked_long_sentences_stay(self):
        dialogue = 'She asked, "Is it late? Should we go?" He nodded. They left.'
        self.assertEqual([span.sent for span in segment_text(dialogue, 'en+resplit')],
                         [span.sent for span in segment_text(dialogue, 'en')])
        long_sentence = ' and '.join(['a clause without any quotation marks'] * 60) + '.'
        self.assertEqual(len(segment_text(long_sentence, 'en+resplit')), 1)

    def test_language_names_the_setting(self):
        self.assertEqual(segmentation_language('en', False), 'en')
        self.assertEqual(segmentation_language('en', True), 'en+resplit')
        self.assertEqual(segmentation_language('en+resplit', True), 'en+resplit')
        self.assertTrue(Segmenter('de+resplit').resplit)
        with self.assertRaises(click.BadParameter):
            Segmenter('xx+resplit')

    def test_cli_and_api_pass_it_as_the_language(self):
        for command, arguments in ((cli.embed, ['in.txt', 'out.txt']), (cli.detect, ['in.txt'])):
            with self.subTest(command=command.name), CliRunner().isolated_filesystem():
                Path('in.txt').write_text('One. Two.')
                target = 'traitmark.watermarking.embed_text' if command is cli.embed else \
                    'traitmark.watermarking.detect_text'
                with patch(target, return_value={}) as run:
                    result = CliRunner().invoke(command, [*arguments, '--resplit-long-sentences', '-l', 'en'])
                self.assertEqual(result.exit_code, 0, result.output)
                self.assertEqual(run.call_args.kwargs['language'], 'en+resplit')
                self.assertNotIn('resplit_long_sentences', run.call_args.kwargs)
        options = watermark_options(WatermarkConfig(resplit_long_sentences=True), type(
            'Api', (), {'options': lambda self: {}})())
        self.assertTrue(options['resplit_long_sentences'])

    def test_checkpoints_record_the_setting_and_keep_old_signatures(self):
        from traitmark.checkpoints import result_settings

        old = {'scoring': 'contrastive', 'seeding': 'fourier', 'language': 'en', 'seed': 42}
        self.assertEqual(result_settings({**old, 'resplit_long_sentences': False}), result_settings(old))
        self.assertEqual(result_settings({**old, 'resplit_long_sentences': True}),
                         result_settings({**old, 'language': 'en+resplit'}))
        self.assertNotEqual(result_settings({**old, 'language': 'en+resplit'}), result_settings(old))



class SentenceEdgeTests(unittest.TestCase):
    def test_dropped_edge_marks_are_restored(self):
        from traitmark.paraphrasing import restore_sentence_edges as restore

        cases = [
            # A quotation mark of the next sentence that the segmenter attached to this one.
            ("His pretension to be the hero of his lady. '", "His claim to be the drama's hero with his lady.",
             "His claim to be the drama's hero with his lady. '"),
            ('" When the Zeriffe sent his sons.', 'When the Zeriffe sent his sons, people saw.',
             '" When the Zeriffe sent his sons, people saw.'),
            ('sanctity of life."', 'holiness of life.', 'holiness of life."'),
            ('(See the note above.)', 'Refer to the note above.', '(Refer to the note above.)'),
            ('Plain sentence.', '"A quoted paraphrase."', 'A quoted paraphrase.'),
            # Final punctuation, without which the candidate merges with the next sentence.
            ('He was the best son.', 'his best son', 'his best son.'),
            ('sanctity of life."', 'holiness of life', 'holiness of life."'),
        ]
        for sentence, candidate, expected in cases:
            with self.subTest(sentence=sentence, candidate=candidate):
                self.assertEqual(restore(sentence, candidate), expected)

    def test_candidates_with_the_same_marks_or_inner_changes_stay(self):
        from traitmark.paraphrasing import restore_sentence_edges as restore

        for sentence, candidate in [
            ('\u201cIt is late,\u201d she said.', '"It is late," she remarked.'),
            ('He said "it is so."', 'He stated, "so it is".'),
            # A quotation dropped inside the sentence cannot be restored.
            ('He said "it is so."', 'He stated that it is so.'),
            ("'Em boys were dressin' by the right.", 'Those boys were dressing to the right.'),
            ('A list follows:', 'Here is a list'),
        ]:
            with self.subTest(sentence=sentence, candidate=candidate):
                self.assertEqual(restore(sentence, candidate), candidate)

    def test_requests_return_repaired_candidates(self):
        from unittest.mock import Mock
        import json

        from traitmark.paraphrasing import ParaphraseRequester, paraphrase_body

        response = {'status': 'completed', 'output': [{'type': 'message', 'content': [
            {'type': 'output_text', 'text': json.dumps({'paraphrases': ['holiness of life', 'a holy life.']})}]}]}
        client = Mock()
        client.responses.create.return_value.model_dump.return_value = response
        result = ParaphraseRequester(client, 2).request(1, paraphrase_body('sanctity of life."', 'model', 2))
        self.assertEqual(result, ['holiness of life."', 'a holy life."'])


if __name__ == '__main__':
    unittest.main()
