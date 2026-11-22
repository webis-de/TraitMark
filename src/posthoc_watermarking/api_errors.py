from openai import APIStatusError


def describe_api_error(exc: Exception) -> str:
    if not isinstance(exc, APIStatusError):
        return str(exc)

    request = exc.response.request
    url = request.url
    endpoint = f'{url.scheme}://{url.host}'
    if url.port:
        endpoint += f':{url.port}'
    endpoint += url.path
    message = f'API request {request.method} {endpoint} failed with HTTP {exc.status_code}'
    detail = exc.response.text.strip()
    if detail:
        message += f': {detail[:1000]}'
    if exc.status_code == 404:
        message += '. Check the endpoint URL and whether the provider supports this API route.'
        if url.path.rstrip('/').endswith(('/files', '/batches')):
            message += ' This provider may not support the Batch API. Try --no-batch.'
    return message
