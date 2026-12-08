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

"""Reading and writing document collections.

A collection is either a directory tree of ``.txt`` files (identified by their
relative path) or a JSONL file with one ``{"id": ..., "text": ...}`` record per line.
"""

import json
from pathlib import Path

import click

type DocumentId = str | int


def confirm_overwrite(message: str, yes: bool) -> None:
    """Ask for overwrite confirmation unless already approved."""

    if not yes:
        click.confirm(message, default=False, abort=True, err=True)


def read_documents(source: Path, *, allow_extra: bool = False) -> list[tuple[DocumentId, str]]:
    """Read ``(id, text)`` pairs from a directory of text files or a JSONL file."""

    if source.is_dir():
        documents = []
        for path in sorted(source.rglob('*')):
            if path.is_file() and path.suffix.lower() == '.txt':
                with path.open(newline='') as stream:
                    documents.append((path.relative_to(source).as_posix(), stream.read().removeprefix('﻿')))
        return documents

    return [(record['id'], record['text']) for record in read_jsonl_records(source, allow_extra=allow_extra)]


def read_jsonl_records(source: Path, *, allow_extra: bool = False) -> list[dict]:
    """Read and validate JSONL document records.

    Every record needs a unique string or integer ``id`` and a string ``text``.
    Other fields are rejected unless ``allow_extra`` is set.
    """

    records = []
    seen = set()
    with source.open() as stream:
        for line_number, line in enumerate(stream, start=1):
            if line_number == 1:
                line = line.removeprefix('﻿')
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except ValueError as exc:
                raise click.ClickException(f'JSONL line {line_number}: {exc}') from exc

            if not is_document_record(record, allow_extra):
                raise click.ClickException(
                    f'JSONL line {line_number} must contain id (string or integer) and text (string).')

            # Compare IDs by their JSON form so that 1 and "1" remain distinct.
            token = json.dumps(record['id'])
            if token in seen:
                raise click.ClickException(f'Duplicate input ID on JSONL line {line_number}: {token}')
            seen.add(token)
            records.append(record)
    return records


def is_document_record(record: object, allow_extra: bool) -> bool:
    """Check that a parsed JSONL value is a valid document record."""

    return (isinstance(record, dict)
            and {'id', 'text'} <= record.keys()
            and (allow_extra or set(record) == {'id', 'text'})
            and type(record['id']) in (str, int)
            and isinstance(record['text'], str))


def atomic_text(path: Path, text: str) -> None:
    """Write text atomically, creating parent directories as needed."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with click.open_file(path.absolute(), 'w', atomic=True) as stream:
        stream.write(text)


def check_target(target: Path, output: Path) -> None:
    """Reject document IDs that would write outside the output directory."""

    if not target.resolve().is_relative_to(output):
        raise click.ClickException(f'Output path escapes the output directory: {target}')


def export_document(output: Path, key: DocumentId, text: str) -> None:
    """Write one document result into an output directory."""

    target = output / key
    check_target(target, output)
    atomic_text(target, text)
