#!/usr/bin/env bash
# Generate attack variants for the news watermark experiments.
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
source_dir="$root/data/batch-openai"
output_dir="$source_dir/attacked"

# The upstream reproductions use separate source locations and need distinct
# output names so detect-attacked.sh selects their original detectors.
names=(
    news-contrastive-fourier news-contrastive-lsh news-contrastive-positional
    news-ordinary-fourier news-ordinary-lsh news-ordinary-positional
    news-semfield-16beams news-semstamp news-postmark-original news-semstamp-original
)
sources=(
    "$source_dir/news-contrastive-fourier.jsonl"
    "$source_dir/news-contrastive-lsh.jsonl"
    "$source_dir/news-contrastive-positional.jsonl"
    "$source_dir/news-ordinary-fourier.jsonl"
    "$source_dir/news-ordinary-lsh.jsonl"
    "$source_dir/news-ordinary-positional.jsonl"
    "$source_dir/news-semfield-16beams.jsonl"
    "$source_dir/news-semstamp.jsonl"
    "$root/repro/postmark/news-postmark.jsonl"
    "$root/repro/semstamp/news-semstamp.jsonl"
)

for source in "${sources[@]}"; do
    [[ -f "$source" ]] || { echo "Missing input: $source" >&2; exit 1; }
done

mkdir -p "$output_dir/full-paraphrase" "$output_dir/synonyms-content" "$output_dir/synonyms-all" "$output_dir/sentence-merges"
cd "$root"
api_options=()
if [[ -f "$root/openai.key" ]]; then
    api_options=(--api-key "$root/openai.key")
fi

attack_missing() {
    local method=$1 source=$2 output=$3
    shift 3
    if [[ -e "$output" ]]; then
        echo "Skipping existing output: $output" >&2
        return
    fi
    uv run --extra attack watermark-attack attack-many "$method" "$source" "$output" "$@"
}

for i in "${!names[@]}"; do
    name=${names[$i]}
    source=${sources[$i]}
    echo "Attacking $source" >&2
    attack_missing full-paraphrase "$source" "$output_dir/full-paraphrase/$name.jsonl" ${api_options[@]+"${api_options[@]}"}
    for spec in 5:.05 10:.1 25:.25 50:.5; do
        attack_missing synonyms "$source" "$output_dir/synonyms-content/$name-${spec%%:*}.jsonl" --rate "${spec#*:}"
        attack_missing synonyms "$source" "$output_dir/synonyms-all/$name-${spec%%:*}.jsonl" \
            --rate "${spec#*:}" --replace all
    done
    for spec in 2:.02 5:.05 10:.1 20:.2; do
        attack_missing sentence-merges "$source" "$output_dir/sentence-merges/$name-${spec%%:*}.jsonl" --rate "${spec#*:}"
    done
done
