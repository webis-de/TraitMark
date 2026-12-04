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

from .api import __doc__  # noqa: F401 (the package documentation is the API guide)
from .api import (ApiConfig, Embedding, WatermarkConfig, WatermarkError, detect, detect_async, detect_many,
                  detect_many_async, embed, embed_async, embed_many, embed_many_async, fit_embedding_transform,
                  fit_embedding_transform_async)

__all__ = ['ApiConfig', 'Embedding', 'WatermarkConfig', 'WatermarkError', 'detect', 'detect_async', 'detect_many',
           'detect_many_async', 'embed', 'embed_async', 'embed_many', 'embed_many_async', 'fit_embedding_transform',
           'fit_embedding_transform_async']
