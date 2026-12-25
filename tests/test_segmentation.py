import importlib.util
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

    def test_segmenter_is_part_of_the_language(self):
        from traitmark.rewrites import parse_segmentation_language

        self.assertEqual(segmentation_language('en', False, 'yasbd'), 'en+yasbd')
        self.assertEqual(segmentation_language('en', True, 'yasbd'), 'en+yasbd+resplit')
        self.assertEqual(segmentation_language('en+yasbd+resplit', True, 'pysbd'), 'en+yasbd+resplit')
        self.assertEqual(segmentation_language('de', True), 'de+resplit')
        self.assertEqual(parse_segmentation_language('en+yasbd+resplit'), ('en', 'yasbd', True))
        self.assertEqual(parse_segmentation_language('en'), ('en', 'pysbd', False))
        with self.assertRaises(click.BadParameter):
            parse_segmentation_language('en+nonsense')

    @unittest.skipUnless(importlib.util.find_spec('yasbd'), 'needs the yasbd extra')
    def test_yasbd_segments_with_offsets_and_resplits_at_dashes(self):
        text = 'He came home. "Yes," she said. Then it ended.'
        spans = segment_text(text, 'en+yasbd')
        self.assertEqual([span.sent.strip() for span in spans], ['He came home.', '"Yes," she said.', 'Then it ended.'])
        for span in spans:
            self.assertEqual(text[span.start:span.end], span.sent)
        # yasbd also pairs em dashes, which only its re-split masks.
        dashed = 'It lives in water\u2014which is rare\u2014and builds tubes. ' + ' '.join(
            f'It eats plants number {index} and small animals of the stream\u2014mostly.' for index in range(20))
        plain = segment_text(dashed, 'en+yasbd')
        resplit = segment_text(dashed, 'en+yasbd+resplit')
        self.assertGreaterEqual(len(resplit), len(plain))
        self.assertTrue(all(len(span.sent.strip()) <= RESPLIT_LENGTH for span in resplit))
        for span in resplit:
            self.assertEqual(dashed[span.start:span.end].replace('\n', ' '), span.sent)
        with self.assertRaises(click.BadParameter):
            Segmenter('xx+yasbd')

    def test_missing_yasbd_extra_is_reported(self):
        with patch.dict('sys.modules', {'yasbd': None, 'yasbd.utils': None, 'yasbd.utils.pysbd_adapter': None}):
            with self.assertRaisesRegex(click.UsageError, 'yasbd extra'):
                Segmenter('en+yasbd')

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
                self.assertNotIn('segmenter', run.call_args.kwargs)
                with patch(target, return_value={}) as run:
                    result = CliRunner().invoke(command, [*arguments, '--segmenter', 'yasbd',
                                                          '--resplit-long-sentences'])
                self.assertEqual(result.exit_code, 0, result.output)
                self.assertEqual(run.call_args.kwargs['language'], 'en+yasbd+resplit')
        options = watermark_options(WatermarkConfig(resplit_long_sentences=True, segmenter='yasbd'), type(
            'Api', (), {'options': lambda self: {}})())
        self.assertTrue(options['resplit_long_sentences'])
        self.assertEqual(options['segmenter'], 'yasbd')

    def test_checkpoints_record_the_setting_and_keep_old_signatures(self):
        from traitmark.checkpoints import result_settings

        old = {'scoring': 'contrastive', 'seeding': 'fourier', 'language': 'en', 'seed': 42}
        self.assertEqual(result_settings({**old, 'resplit_long_sentences': False}), result_settings(old))
        self.assertEqual(result_settings({**old, 'resplit_long_sentences': True}),
                         result_settings({**old, 'language': 'en+resplit'}))
        self.assertNotEqual(result_settings({**old, 'language': 'en+resplit'}), result_settings(old))
        self.assertEqual(result_settings({**old, 'resplit_long_sentences': False, 'segmenter': 'pysbd'}),
                         result_settings(old))
        self.assertEqual(result_settings({**old, 'resplit_long_sentences': True, 'segmenter': 'yasbd'}),
                         result_settings({**old, 'language': 'en+yasbd+resplit'}))



WRAPPED = (Path(__file__).parent.parent / 'data' / 'examples' / 'original.txt').read_text()


class HardWrapTests(unittest.TestCase):
    def test_line_breaks_within_sentences_are_joined(self):
        from traitmark.rewrites import wrap_width

        self.assertEqual(wrap_width(WRAPPED), 71)
        spans = segment_text(WRAPPED, 'en')
        self.assertEqual(len(spans), 8)
        self.assertTrue(all('\n' not in span.sent for span in spans))
        # Offsets still refer to the text, which has line breaks where the sentences have spaces.
        for span in spans:
            self.assertEqual(WRAPPED[span.start:span.end].replace('\n', ' '), span.sent)

    def test_deliberate_line_breaks_stay(self):
        for text in ['Introduction\nThe study looks at things.\nResults\nWe found more.',
                     'Roses are red,\nviolets are blue,\nsugar is sweet,\nand so are you.',
                     '- item one is here\n- item two is here\n- item three is here\n- item four',
                     ' '.join(['A sentence of a long paragraph.'] * 5) + '\n' + 'Next paragraph.\nAnd another one.']:
            with self.subTest(text=text[:20]):
                self.assertEqual([span.sent for span in segment_text(text, 'en')],
                                 [span.sent for span in Segmenter('en').segmenter.segment(text)])

    def test_rewrites_are_wrapped_like_the_text(self):
        from traitmark.rewrites import _render_and_resegment, render_rewrites, sentence_spans

        segmenter = Segmenter('en')
        spans = sentence_spans(segmenter, WRAPPED)
        originals = [span.sent.strip() for span in spans]
        self.assertEqual(render_rewrites(WRAPPED, spans, originals)[0], WRAPPED)
        rewrites = list(originals)
        rewrites[1] = ('Years ago, it does not matter how long exactly, with hardly any money in my purse and nothing '
                       'much to keep me ashore, I decided to sail about for a while and see the watery part of the '
                       'world.')
        rendered, expected, actual = _render_and_resegment(segmenter, WRAPPED, spans, rewrites)
        self.assertEqual(expected, actual)
        self.assertLessEqual(max(len(line) for line in rendered.split('\n')), 80)
        self.assertEqual([span.sent.strip() for span in sentence_spans(segmenter, rendered)], rewrites)


class BoundaryCulpritTests(unittest.TestCase):
    def test_only_rewrites_that_move_boundaries_alone_are_blamed(self):
        from traitmark.rewrites import _render_and_resegment, boundary_culprits, sentence_spans

        text = ('He wrote it. "She came. They left. We stayed. All was quiet." Then it ended. '
                'Nobody knew. The night was long.')
        segmenter = Segmenter('en')
        spans = sentence_spans(segmenter, text)
        originals = [span.sent.strip() for span in spans]
        rewrites = list(originals)
        # Dropping the opening quotation mark makes PySBD pair the closing one with nothing, which moves the
        # boundaries of the sentences around it; the other rewrites are harmless.
        quoted = next(index for index, sentence in enumerate(originals) if sentence.startswith('"'))
        rewrites[quoted] = originals[quoted].lstrip('"')
        harmless = [index for index in range(len(originals)) if index != quoted]
        for index in harmless:
            rewrites[index] = originals[index].replace('.', '!')
        changed = list(range(len(originals)))
        _, expected, actual = _render_and_resegment(segmenter, text, spans, rewrites)
        if expected == actual:
            self.skipTest('PySBD keeps these boundaries')
        cache = {}
        self.assertEqual(boundary_culprits(segmenter, text, spans, rewrites, originals, changed, expected, actual,
                                           cache), {quoted})
        self.assertTrue(cache)

    def test_candidates_that_move_boundaries_alone_are_pruned(self):
        from traitmark.rewrites import prune_boundary_failures, sentence_spans
        from traitmark.scoring import Sentence

        text = 'He wrote it. She came. They left. We stayed. All was quiet. Then it ended.'
        spans = sentence_spans(Segmenter('en'), text)
        originals = [span.sent.strip() for span in spans]
        # Two sentences in place of one moves boundaries; the other candidates are harmless.
        paraphrases = [[sentence.replace('.', '!'), 'One. Two.'] for sentence in originals]
        embedded = [Sentence((0.,), [(1.,), (2.,)], (0.,)) for _ in originals]
        embedded[2] = None
        removed = prune_boundary_failures(text, spans, embedded, paraphrases, 'en')
        self.assertEqual(removed, len(originals) - 1)
        for index, sentence in enumerate(embedded):
            if sentence is None:
                self.assertEqual(paraphrases[index], [originals[index].replace('.', '!'), 'One. Two.'])
            else:
                self.assertEqual(paraphrases[index], [originals[index].replace('.', '!')])
                self.assertEqual(sentence.candidates, [(1.,)])

        # A sentence without a usable candidate keeps its original.
        paraphrases = [['One. Two.'] for _ in originals]
        embedded = [Sentence((0.,), [(2.,)], (0.,)) for _ in originals]
        prune_boundary_failures(text, spans, embedded, paraphrases, 'en')
        self.assertEqual(paraphrases, [[original] for original in originals])
        self.assertEqual([sentence.candidates for sentence in embedded], [[(0.,)]] * len(originals))

    def test_candidates_changing_quotes_are_tested_in_the_whole_text(self):
        from traitmark.rewrites import _test_in_window, render_rewrites, sentence_bounds, sentence_spans

        filler = ' '.join(f'Sentence number {index} is here.' for index in range(10))
        text = f'He said it was fine. {filler} "Then it rained. And it poured. She left.'
        spans = sentence_spans(Segmenter('en'), text)
        index = 0
        start, end = sentence_bounds(spans[index])
        window_end = spans[3].end
        # An added quotation mark pairs with the one far beyond the window and merges the sentences between.
        candidates = ['He said "it was fine.', 'He said it was good.']
        passed = _test_in_window(('en', text[:window_end], start, end, candidates, text, spans, index))
        self.assertEqual(passed, [False, True])
        rewrites = [span.sent.strip() for span in spans]
        rewrites[index] = candidates[0]
        rendered, expected = render_rewrites(text, spans, rewrites)
        self.assertNotEqual([sentence_bounds(span) for span in sentence_spans(Segmenter('en'), rendered)], expected)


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
