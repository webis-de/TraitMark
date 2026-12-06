#!/usr/bin/env python3
"""Generate or detect original SemField on JSONL, from the upstream checkout."""

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--detect', action='store_true')
    parser.add_argument('--one-sided', action='store_true', help='Use original one-sided SemField instead of SemField-PL.')
    parser.add_argument('--generator', default='opt-1.3b')
    parser.add_argument('--embedder', default='mpnet')
    parser.add_argument('--key-seed', type=int, default=0)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--sentences', type=int, default=12)
    parser.add_argument('--candidates', type=int, default=64)
    parser.add_argument('--max-new-tokens', type=int, default=128,
                        help='Maximum tokens per generated sentence (default: 128).')
    args = parser.parse_args()
    if not args.detect and args.max_new_tokens < 64:
        parser.error('--max-new-tokens must be at least 64 for SemField catch-up generation')
    if args.input.resolve() == args.output.resolve():
        parser.error('input and output must differ')
    with args.input.open() as stream:
        records = [json.loads(line) for line in stream if line.strip()]
    if not records or any(not isinstance(r.get('text'), str) or 'id' not in r for r in records):
        parser.error('input must contain JSON objects with id and text')
    if len({json.dumps(r['id'], sort_keys=True) for r in records}) != len(records):
        parser.error('duplicate document IDs')
    sys.path.insert(0, str(Path.cwd()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.detect:
        from semfield.corpora import split_sentences
        from semfield.embedders import load_embedder, embed
        from semfield.semfield import KeyedSemanticField, benchmark_ensemble_key, two_sided_field_statistic
        from semfield.semfield_kernels import LinearSphericalFeatures
        model = load_embedder(args.embedder)
        with args.output.open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['id', 'z_score', 'p_value', 'count'])
            for record in records:
                sentences = split_sentences(record['text'])
                if not sentences:
                    writer.writerow([record['id'], '', '', 0])
                    continue
                vectors = embed(model, sentences, model_name=args.embedder, show_progress_bar=False)
                field = KeyedSemanticField(LinearSphericalFeatures(vectors.shape[1]), benchmark_ensemble_key(args.key_seed, 0))
                result = (field.detect_embeddings(vectors) if args.one_sided else
                          two_sided_field_statistic(field.feature_map.transform(vectors), field.weights))
                writer.writerow([record['id'], result.z_score, result.analytic_pvalue, len(sentences)])
                stream.flush()
    else:
        try:
            from vllm.v1.sample.logits_processor import AdapterLogitsProcessor  # noqa: F401
        except ImportError as exc:
            parser.error(f'SemField requires a vLLM version providing AdapterLogitsProcessor; '
                         f'install a compatible version in this environment ({exc})')
        from nltk.tokenize import sent_tokenize

        prompts = []
        for record in records:
            title, _, article = record['text'].partition('\n')
            sentences = sent_tokenize(article.strip())
            if not title.strip() or not sentences:
                parser.error(f"missing title or article sentence for id {record['id']!r}")
            prompts.append(f'Archived news article:\n{title.strip()}\n\n{sentences[0]}')
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            manifest = temp / 'prompts.json'
            manifest.write_text(json.dumps({'documents': [{'document_id': i, 'prompt': prompt}
                                                           for i, prompt in enumerate(prompts)]}))
            cmd = [sys.executable, 'experiments/exp19_semfield_generate.py', '--input', str(manifest),
                   '--out-dir', str(temp), '--generator', args.generator, '--embedder', args.embedder,
                   '--documents', str(len(records)), '--sentences', str(args.sentences),
                   '--candidates', str(args.candidates), '--seed', str(args.seed), '--key-seed', str(args.key_seed),
                   '--max-new-tokens', str(args.max_new_tokens),
                   '--polarity-locked', 'false' if args.one_sided else 'true']
            subprocess.run(cmd, check=True)
            output = json.loads((temp / f'{args.generator}_semfield.json').read_text())
            with args.output.open('w') as stream:
                for document in output['documents']:
                    record = records[document['document_id']]
                    stream.write(json.dumps({'id': record['id'], 'text': document['text'],
                                             'prompt': prompts[document['document_id']]}, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    main()
