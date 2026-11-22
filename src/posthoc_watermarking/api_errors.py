# Copyright 2026 Janek Bevendorff
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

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
            message += ' This provider may not support the Batch API. Remove --batch to use immediate requests.'
    return message
