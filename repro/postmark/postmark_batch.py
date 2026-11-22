#!/usr/bin/env python3
"""
Watermark or detect JSONL batches from the root of a PostMark checkout.

Records contain id and text. Use '-' for standard input or output. Generation
writes JSONL. Detection writes CSV with PostMark's word-presence score.
"""

import argparse
import csv
from contextlib import ExitStack, redirect_stdout
import json
from pathlib import Path
import sys


def read_records(stream):
    """Read and validate input JSONL records."""

    seen = set()
    for number, line in enumerate(stream, 1):
        if number == 1:
            line = line.removeprefix('\ufeff')
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except ValueError as exc:
            raise ValueError(f'line {number}: invalid JSON: {exc}') from exc
        if (not isinstance(record, dict) or type(record.get('id')) not in (str, int)
                or not isinstance(record.get('text'), str) or not record['text'].strip()):
            raise ValueError(f'line {number}: expected a nonempty text and a string or integer id')
        key = (type(record['id']), record['id'])
        if key in seen:
            raise ValueError(f'line {number}: duplicate id {record["id"]!r}')
        seen.add(key)
        yield record


def main():
    """Run the command-line interface."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', help='Input JSONL path, or - for standard input')
    parser.add_argument('output', help='Output path, or - for standard output')
    parser.add_argument('--detect', action='store_true', help='Write word-presence scores as CSV')
    parser.add_argument('--embedder', choices=('openai', 'nomic'), default='openai')
    parser.add_argument('--inserter', choices=('gpt-4o', 'llama-3-70b-chat'), default='gpt-4o')
    parser.add_argument('--ratio', type=float, default=0.12, help='Watermark word ratio (default: 0.12)')
    parser.add_argument('--threshold', type=float, default=0.7, help='Detection similarity threshold')
    parser.add_argument('--max-new-tokens', type=int, default=1500, help='Maximum tokens per insertion response')
    args = parser.parse_args()
    if args.input != '-' and args.output != '-' and Path(args.input).resolve() == Path(args.output).resolve():
        parser.error('input and output paths must differ')
    if not 0 < args.ratio <= 1 or not 0 <= args.threshold <= 1 or args.max_new_tokens < 1:
        parser.error('require 0 < ratio <= 1, 0 <= threshold <= 1 and max-new-tokens >= 1')
    checkout = Path(__file__).resolve().parent
    if not (checkout / 'postmark' / 'models.py').is_file() or Path.cwd().resolve() != checkout:
        parser.error('place this script in the PostMark checkout root and run it from that directory')
    try:
        with ExitStack() as stack:
            source = sys.stdin if args.input == '-' else stack.enter_context(open(args.input, ))
            records = list(read_records(source))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    sys.path.insert(0, str(checkout / 'postmark'))
    from tqdm import tqdm
    with redirect_stdout(sys.stderr):
        from models import Watermarker
        # The upstream constructor initializes a base LLM even when the input
        # text is supplied directly. GPT-4 avoids loading an unused local model.
        watermarker = Watermarker('gpt-4', args.embedder, args.inserter, ratio=args.ratio, iterate='v2')
        if args.detect:
            from utils import compute_presence

    with ExitStack() as stack:
        output = sys.stdout if args.output == '-' else stack.enter_context(
            open(args.output, 'w', newline=''))
        writer = csv.writer(output, lineterminator='\n') if args.detect else None
        if writer:
            writer.writerow(['id', 'presence_score', 'watermark_words'])
        for record in tqdm(records, desc='Detecting' if args.detect else 'Watermarking', file=sys.stderr):
            with redirect_stdout(sys.stderr):
                if args.detect:
                    words = watermarker.get_words(record['text'])
                    # Upstream compute_presence divides by the number of words.
                    score = compute_presence(record['text'], words, threshold=args.threshold) if words else None
                else:
                    result = watermarker.insert_watermark(record['text'], max_tokens=args.max_new_tokens)
                    text = result['text2']
                    if not isinstance(text, str) or not text.strip():
                        raise ValueError(f'empty insertion response for id {record["id"]!r}')
            if args.detect:
                writer.writerow([record['id'], score if score is not None else '', len(words)])
            else:
                output.write(json.dumps({'id': record['id'], 'text': text}, ensure_ascii=False) + '\n')
            output.flush()


if __name__ == '__main__':
    main()
