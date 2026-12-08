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

"""Default settings shared by the CLI and the library.

This module must stay free of heavy imports: the CLI reads these values while
building its option parsers, before any command actually runs.
"""

DEFAULT_MODEL = 'gpt-6-luna'
DEFAULT_EMBEDDING_MODEL = 'text-embedding-3-small'

DEFAULT_ALIGNMENT_EDITS = 5
DEFAULT_ALIGNMENT_DRIFT = 5

# Alignment gap cost as multiples of the null standard deviation.
DEFAULT_ALIGNMENT_GAP_COST = 3.
