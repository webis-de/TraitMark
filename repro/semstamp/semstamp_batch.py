#!/usr/bin/env python3
"""Generate or detect SemStamp batches from inside the upstream checkout.

Input is JSONL with id and text fields. Use '-' for standard input or output.
Generation writes JSONL. Detection writes CSV. Models are loaded once per run.
"""

import argparse
import csv
from contextlib import ExitStack, redirect_stdout
import json
import os
from pathlib import Path
import sys


def read_records(stream, allow_empty=False):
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
            raise ValueError(f"line {number}: invalid JSON: {exc}") from exc
        if (not isinstance(record, dict) or type(record.get('id')) not in (str, int)
                or not isinstance(record.get('text'), str)
                or (not allow_empty and not record['text'].strip())):
            raise ValueError(f"line {number}: expected a {'text' if allow_empty else 'nonempty text'} "
                             "and a string or integer id")
        key = (type(record['id']), record['id'])
        if key in seen:
            raise ValueError(f"line {number}: duplicate id {record['id']!r}")
        seen.add(key)
        yield record


def main():
    """Run the command-line interface."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', help="Input JSONL path, or - for standard input")
    parser.add_argument('output', help="Output path, or - for standard output")
    parser.add_argument('--detect', action='store_true', help='Write detection z-scores as CSV')
    parser.add_argument('--mode', choices=('semstamp', 'k-semstamp'), default='semstamp')
    parser.add_argument('--centers', type=Path,
                        default=Path.cwd() / 'centroids/c4-cluster_8_centers.pt')
    parser.add_argument('--max-new-tokens', type=int, default=205)
    parser.add_argument('--min-new-tokens', type=int, default=195)
    parser.add_argument('--generation-attempts', type=int, default=3,
                        help='Maximum attempts for an empty continuation (default: 3)')
    args = parser.parse_args()

    if args.input != '-' and args.output != '-' and Path(args.input).resolve() == Path(args.output).resolve():
        parser.error('input and output paths must differ')
    if not args.detect and not (0 <= args.min_new_tokens <= args.max_new_tokens and args.max_new_tokens >= 2):
        parser.error('require 0 <= min-new-tokens <= max-new-tokens and max-new-tokens >= 2')
    if args.generation_attempts < 1:
        parser.error('generation-attempts must be at least 1')
    if args.mode == 'k-semstamp' and not args.centers.is_file():
        parser.error(f'cluster centers not found: {args.centers}')
    try:
        with ExitStack() as stack:
            source = sys.stdin if args.input == '-' else stack.enter_context(open(args.input, ))
            records = list(read_records(source, allow_empty=args.detect))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    # The script may live outside the checkout; resolve upstream imports from cwd.
    sys.path.insert(0, str(Path.cwd().resolve()))
    import torch
    from tqdm import tqdm

    if not torch.cuda.is_available():
        parser.error('upstream SemStamp generation and detection require a CUDA GPU')
    with open(os.devnull, 'w') as quiet, redirect_stdout(quiet):
        process = create_processor(args, parser, torch)

    with ExitStack() as stack:
        quiet = stack.enter_context(open(os.devnull, 'w'))
        output = sys.stdout if args.output == '-' else stack.enter_context(
            open(args.output, 'w', newline=''))
        writer = csv.writer(output, lineterminator='\n') if args.detect else None
        if writer:
            writer.writerow(['id', 'z_score', 'tested_transitions'])

        for record in tqdm(records, desc='Detecting' if args.detect else 'Generating', file=sys.stderr):
            with torch.inference_mode(), redirect_stdout(quiet):
                result = process(record)
            if result is None:
                continue
            if writer:
                writer.writerow(result)
            else:
                output.write(json.dumps(result, ensure_ascii=False) + '\n')
            output.flush()


def create_processor(args, parser, torch):
    """Load the configured SemStamp processor."""

    if args.mode == 'semstamp':
        from sbert_lsh_model import SBERTLSHModel
        embedder = SBERTLSHModel(lsh_model_path='AbeHou/SemStamp-c4-sbert', device='cuda',
                                 batch_size=1, lsh_dim=3, sbert_type='base')
        centers = None
    else:
        from sentence_transformers import SentenceTransformer
        embedder = SentenceTransformer('AbeHou/SemStamp-c4-sbert', device='cuda')
        centers = torch.load(args.centers, map_location='cpu')
        if len(centers) != 8:
            parser.error('k-SemStamp requires eight cluster centers')

    if args.detect:
        return create_detector(args.mode, embedder, centers)
    return create_generator(args, embedder, centers)


def create_detector(mode, embedder, centers):
    """Load the configured SemStamp detector."""

    from nltk.tokenize import sent_tokenize
    from detection_utils import detect_kmeans, detect_lsh

    def detect(record):
        """Detect a watermark in the input text."""

        sentences = sent_tokenize(record['text'])
        if 'prompt' in record:
            prompt = record['prompt']
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(f"invalid prompt for id {record['id']!r}")
            sentences.insert(0, prompt)
        if len(sentences) < 2:
            return [record['id'], None, 0]
        if mode == 'semstamp':
            score = detect_lsh(sentences, embedder, lmbd=0.25, lsh_dim=3)
        else:
            score = detect_kmeans(sentences, embedder, lmbd=0.25, k_dim=8, cluster_centers=centers)
        return [record['id'], float(score), len(sentences) - 1]

    return detect


def create_generator(args, embedder, centers):
    """Load the configured SemStamp generator."""

    from nltk.tokenize import sent_tokenize
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
    from sampling_lsh_utils import lsh_reject_completion
    from sampling_kmeans_utils import kmeans_reject_completion

    model_name = 'AbeHou/opt-1.3b-semstamp'
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, use_safetensors=False).to('cuda').eval()
    config = GenerationConfig(max_new_tokens=args.max_new_tokens, min_new_tokens=args.min_new_tokens,
                              do_sample=True, temperature=0.7, top_k=0, repetition_penalty=1.05)

    def generate(record):
        """Generate candidates for one sentence with retries."""

        title, _, article = record['text'].partition('\n')
        title = title.strip()
        if not title:
            raise ValueError(f"empty title on first line for id {record['id']!r}")
        sentences = sent_tokenize(article.strip())
        if not sentences:
            raise ValueError(f"missing article sentence for id {record['id']!r}")
        prompt = f'Archived news article:\n{title}\n\n{sentences[0]}'
        prompt_tokens = len(tokenizer.encode(prompt))
        context_limit = model.config.max_position_embeddings
        if prompt_tokens + args.max_new_tokens > context_limit:
            print(f"Document {record['id']!r}: prompt ({prompt_tokens} tokens) and requested continuation "
                  f'exceed the model context limit ({context_limit}). Skipping.', file=sys.stderr)
            return None

        for _ in range(args.generation_attempts):
            if args.mode == 'semstamp':
                result = lsh_reject_completion(prompt, model, tokenizer, config, embedder, 3,
                                               lmbd=0.25, device='cuda', margin=0.02)
            else:
                result = kmeans_reject_completion(prompt, model, tokenizer, config, embedder,
                                                  lmbd=0.25, cluster_centers=centers, k_dim=8,
                                                  device='cuda', margin=0.02)
            if not result.startswith(prompt):
                raise ValueError(f"upstream output did not preserve prompt for id {record['id']!r}")
            response = result[len(prompt):].strip()
            if response:
                return {'id': record['id'], 'text': response, 'prompt': prompt}

        print(f"Document {record['id']!r}: no continuation after {args.generation_attempts} attempts. Skipping.",
              file=sys.stderr)
        return None

    return generate


if __name__ == '__main__':
    main()
