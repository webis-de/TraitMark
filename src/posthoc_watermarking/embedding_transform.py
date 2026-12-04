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

"""Fit and reuse a centering or whitening transform for sentence embeddings."""

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import click
import numpy as np

from .scoring import Vector

# Weight of the isotropic component in the whitening covariance (see fit_transform).
WHITENING_SHRINKAGE = .1


@dataclass(frozen=True, eq=False)
class EmbeddingTransform:
    """A fixed transform fitted to embeddings from a separate corpus."""

    path: Path
    digest: str
    mode: str
    model: str
    mean: np.ndarray
    matrix: np.ndarray | None

    def validate(self, model: str, dimensions: int) -> None:
        """Check that the transform belongs to the configured embedding space."""

        if self.model != model or self.mean.size != dimensions:
            raise click.UsageError(f'--embedding-transform was fitted for {self.model} '
                                   f'with {self.mean.size} dimensions.')

    def metadata(self) -> dict[str, str]:
        """Identify the preprocessing used for a score."""

        return {'embedding_transform': self.mode, 'embedding_transform_sha256': self.digest}

    def apply(self, vectors: Sequence[Vector | None]) -> list[Vector | None]:
        """Transform and normalize available vectors, preserving their positions.

        Unavailable (``None``) vectors stay ``None``, as do vectors that the transform maps to zero or non-finite
        values.
        """

        indexes = [i for i, vector in enumerate(vectors) if vector is not None]
        result: list[Vector | None] = [None] * len(vectors)
        if indexes:
            centered = np.asarray([vectors[i] for i in indexes], dtype=np.float64) - self.mean
            transformed = centered if self.matrix is None else centered @ self.matrix
            norms = np.linalg.norm(transformed, axis=1)
            for index, vector, norm in zip(indexes, transformed, norms, strict=True):
                if norm > 0 and np.isfinite(norm):
                    result[index] = (vector / norm).tolist()
        return result


def load_embedding_transform(
        _ctx: click.Context, param: click.Parameter, path: Path | None,
) -> EmbeddingTransform | None:
    """Load a fitted transform from the CLI option."""

    if path is None:
        return None
    try:
        contents = path.read_bytes()
        data = json.loads(contents)
        mode, model = data['mode'], data['model']
        mean = np.asarray(data['mean'], dtype=np.float64)
        matrix = np.asarray(data['matrix'], dtype=np.float64) if mode == 'whiten' else None
        valid_mean = mean.ndim == 1 and mean.size and np.isfinite(mean).all()
        valid_matrix = matrix is None or (matrix.shape == (mean.size, mean.size) and np.isfinite(matrix).all())
        if mode not in ('center', 'whiten') or not isinstance(model, str) or not valid_mean or not valid_matrix:
            raise ValueError('invalid mode, model, or transform coefficients')
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as exc:
        raise click.BadParameter(f'Could not load {path}: {exc}', param=param) from exc
    return EmbeddingTransform(path.resolve(), hashlib.sha256(contents).hexdigest(), mode, model, mean, matrix)


def fit_transform(vectors: Sequence[Vector | None], mode: str, model: str) -> dict:
    """Estimate a mean and optionally an inverse square root of the covariance.

    Returns the JSON-serializable transform that :func:`load_embedding_transform` reads.
    """

    available = [vector for vector in vectors if vector is not None]
    if len(available) < 2:
        raise ValueError('At least two available sentence embeddings are required.')
    embeddings = np.asarray(available, dtype=np.float64)
    if not np.isfinite(embeddings).all():
        raise ValueError('Calibration embeddings must be finite.')
    mean = embeddings.mean(axis=0)
    centered = embeddings - mean
    if not np.any(centered):
        raise ValueError('Calibration embeddings must vary.')

    result = {'mode': mode, 'model': model, 'mean': mean.tolist(), 'sentences': len(available)}
    if mode == 'whiten':
        covariance = centered.T @ centered / len(centered)
        eigenvalues, directions = np.linalg.eigh(covariance)
        # Shrink toward isotropy so that low-variance directions stay bounded.
        shrunk = (1 - WHITENING_SHRINKAGE) * np.maximum(eigenvalues, 0.) + WHITENING_SHRINKAGE * eigenvalues.mean()
        scales = np.sqrt(shrunk)
        # V diag(1 / scales) V^T is the inverse square root of the shrunk covariance.
        result['matrix'] = ((directions / scales) @ directions.T).tolist()
    return result
