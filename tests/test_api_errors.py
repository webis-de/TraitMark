import unittest

try:
    import httpx2 as httpx
except ImportError:
    import httpx
from openai import NotFoundError

from posthoc_watermarking.provider import describe_api_error


class ApiErrorTests(unittest.TestCase):
    def test_batch_404_identifies_route_and_suggests_immediate_requests(self):
        """Check that batch 404 identifies route and suggests immediate requests."""

        request = httpx.Request('POST', 'https://user:password@example.com/v1/files?token=secret')
        response = httpx.Response(404, request=request, text='Not Found')
        message = describe_api_error(NotFoundError('Error code: 404', response=response, body=None))

        self.assertIn('POST https://example.com/v1/files', message)
        self.assertIn('HTTP 404: Not Found', message)
        self.assertIn('Remove --batch', message)
        self.assertNotIn('password', message)
        self.assertNotIn('secret', message)

    def test_embedding_404_does_not_suggest_batch_setting(self):
        """Check that embedding 404 does not suggest batch setting."""

        request = httpx.Request('POST', 'https://example.com/v1/embeddings')
        response = httpx.Response(404, request=request)
        message = describe_api_error(NotFoundError('Error code: 404', response=response, body=None))

        self.assertIn('/v1/embeddings', message)
        self.assertNotIn('Remove --batch', message)
