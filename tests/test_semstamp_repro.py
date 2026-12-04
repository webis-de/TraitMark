import importlib.util
import io
import sys
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch


spec = importlib.util.spec_from_file_location('semstamp_batch', Path('repro/semstamp/semstamp_batch.py'))
semstamp_batch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(semstamp_batch)


class SemstampReproductionTests(unittest.TestCase):
    def test_detection_keeps_empty_and_short_documents(self):
        records = '{"id": 1, "text": ""}\n{"id": 2, "text": "Single."}\n'
        with self.assertRaises(ValueError):
            list(semstamp_batch.read_records(io.StringIO(records)))
        parsed = list(semstamp_batch.read_records(io.StringIO(records), allow_empty=True))
        detection_utils = ModuleType('detection_utils')
        detection_utils.detect_lsh = lambda *args, **kwargs: 0
        detection_utils.detect_kmeans = lambda *args, **kwargs: 0
        nltk = ModuleType('nltk')
        tokenizer = ModuleType('nltk.tokenize')
        tokenizer.sent_tokenize = lambda text: [text] if text.strip() else []
        with patch.dict(sys.modules, {'nltk': nltk, 'nltk.tokenize': tokenizer, 'detection_utils': detection_utils}):
            detect = semstamp_batch.create_detector('semstamp', None, None)
            self.assertEqual(detect(parsed[0]), [1, None, 0])
            self.assertEqual(detect(parsed[1]), [2, None, 0])
            self.assertEqual(detect({'id': 3, 'text': '', 'prompt': 'Prompt.'}), [3, None, 0])
