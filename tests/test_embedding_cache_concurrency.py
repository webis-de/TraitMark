import json
import sqlite3
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

from traitmark import provider
from tests import temporary_working_directory


class EmbeddingCacheConcurrencyTests(unittest.TestCase):
    def test_concurrent_workers_share_cache(self):
        with TemporaryDirectory() as directory, temporary_working_directory(Path(directory)):
            client = MagicMock()
            client._embedding_cache_enabled = True
            client.base_url = 'https://example.test/v1'

            def create(**body):
                response = MagicMock()
                response.model_dump.return_value = {
                    'data': [{'index': i, 'embedding': [1., 0.]} for i in range(len(body['input']))],
                }
                return response

            client.embeddings.create.side_effect = create
            def embed(index):
                return provider.embed_vectors(client, [f'{index}-{i}' for i in range(16)], 'model', 2,
                                              progress=False, embedding_batch_size=16)

            with ThreadPoolExecutor(max_workers=30) as executor:
                results = list(executor.map(embed, range(30)))
            self.assertTrue(all(len(vectors) == 16 for vectors in results))
            with sqlite3.connect('embedding-cache.sqlite') as db:
                self.assertEqual(db.execute('SELECT COUNT(*) FROM embeddings').fetchone()[0], 480)

    def test_encoding_vectors_does_not_hold_writer_lock(self):
        with TemporaryDirectory() as directory, temporary_working_directory(Path(directory)):
            client = MagicMock()
            client._embedding_cache_enabled = True
            client.base_url = 'https://example.test/v1'
            client.embeddings.create.return_value.model_dump.return_value = {
                'data': [{'index': 0, 'embedding': [1., 0.]}, {'index': 1, 'embedding': [0., 1.]}],
            }
            encoding = threading.Event()
            release = threading.Event()
            errors = []
            original_dumps = json.dumps
            calls = 0

            def dumps(value):
                nonlocal calls
                calls += 1
                if calls == 2:
                    encoding.set()
                    release.wait(5)
                return original_dumps(value)

            def embed():
                try:
                    provider.embed_vectors(client, ['one', 'two'], 'model', 2, progress=False)
                except Exception as exc:
                    errors.append(exc)

            with patch.object(provider.json, 'dumps', side_effect=dumps):
                worker = threading.Thread(target=embed)
                worker.start()
                try:
                    self.assertTrue(encoding.wait(5))
                    with sqlite3.connect('embedding-cache.sqlite', timeout=.5) as db:
                        db.execute('INSERT INTO embeddings VALUES (?, ?, ?, ?, ?)',
                                   ('other', 'model', 2, 'digest', '[1, 0]'))
                finally:
                    release.set()
                    worker.join(5)
            self.assertFalse(worker.is_alive())
            self.assertEqual(errors, [])
            with sqlite3.connect('embedding-cache.sqlite') as db:
                self.assertEqual(db.execute('SELECT COUNT(*) FROM embeddings').fetchone()[0], 3)

    def test_wildcard_endpoint_matches_any_endpoint_but_specific_endpoint_wins(self):
        import hashlib

        with TemporaryDirectory() as directory, temporary_working_directory(Path(directory)):
            client = MagicMock()
            client._embedding_cache_enabled = True
            client.base_url = 'https://example.test/v1/'
            digest = {text: hashlib.sha256(text.encode()).hexdigest() for text in ('one', 'two')}
            provider.open_embedding_cache(Path('embedding-cache.sqlite')).close()
            with sqlite3.connect('embedding-cache.sqlite') as db:
                db.executemany('INSERT INTO embeddings VALUES (?, ?, ?, ?, ?)', [
                    (provider.ANY_ENDPOINT, 'model', 2, digest['one'], '[1.0, 0.0]'),
                    (provider.ANY_ENDPOINT, 'model', 2, digest['two'], '[1.0, 0.0]'),
                    ('https://example.test/v1', 'model', 2, digest['two'], '[0.0, 1.0]'),
                ])

            vectors = provider.embed_vectors(client, ['one', 'two'], 'model', 2, progress=False)

            self.assertEqual(vectors, [(1., 0.), (0., 1.)])
            client.embeddings.create.assert_not_called()


if __name__ == '__main__':
    unittest.main()
