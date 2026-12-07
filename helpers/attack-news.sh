#!/usr/bin/env bash
# Generate attack variants for the news watermark experiments.
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
source_dir="$root/data/batch-openai"
output_dir="$source_dir/attacked"

# Only configurations with existing attacks are included in each list.
paraphrase_configs=(
    news-contrastive-fourier news-contrastive-lsh news-contrastive-positional
    news-ordinary-fourier news-ordinary-positional
    news-ordinary-lsh news-contrastive-lsh
    news-semfield-16beams news-semstamp-16beams
    news-postmark-original news-semstamp-original news-semfield-original
)
synonym_configs=(
    news-contrastive-fourier news-contrastive-positional
    news-ordinary-fourier news-ordinary-positional
    news-ordinary-lsh news-contrastive-lsh
    news-semfield-16beams news-semstamp-16beams
    news-postmark-original news-semstamp-original news-semfield-original
)
merge_configs=(
    news-contrastive-fourier news-contrastive-positional
    news-ordinary-fourier news-ordinary-positional
    news-ordinary-lsh news-contrastive-lsh
    news-semfield-16beams news-semstamp-16beams
    news-semstamp-original news-semfield-original
)
remove_first_sentence_configs=(
    news-contrastive-fourier news-contrastive-positional
    news-ordinary-fourier news-ordinary-positional
    news-ordinary-lsh news-contrastive-lsh
)

mkdir -p "$output_dir/full-paraphrase" "$output_dir/synonyms-content" "$output_dir/synonyms-all" "$output_dir/sentence-merges" "$output_dir/remove-first-sentence"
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
    if [[ ! -f "$source" ]]; then
        echo "Skipping missing input: $source" >&2
        return
    fi
    uv run --extra attack posthoc-watermarking attack-many "$method" "$source" "$output" "$@"
}

source_for() {
    case "$1" in
    news-postmark-original) printf '%s\n' "$root/repro/postmark/news-postmark.jsonl" ;;
    news-semstamp-original) printf '%s\n' "$root/repro/semstamp/news-semstamp.jsonl" ;;
    news-semfield-original) printf '%s\n' "$root/repro/semfield/news-semfield.jsonl" ;;
    # Contrastive positional seeding uses non-overlapping pairs. Outputs keep the shorter name.
    news-contrastive-positional) printf '%s\n' "$source_dir/news-contrastive-non-overlapping-positional.jsonl" ;;
    *) printf '%s\n' "$source_dir/$1.jsonl" ;;
    esac
}

for name in "${paraphrase_configs[@]}"; do
    source=$(source_for "$name")
    attack_missing full-paraphrase "$source" "$output_dir/full-paraphrase/$name.jsonl" ${api_options[@]+"${api_options[@]}"}
done
for name in "${synonym_configs[@]}"; do
    source=$(source_for "$name")
    for spec in 5:.05 10:.1 25:.25 50:.5; do
        attack_missing synonyms "$source" "$output_dir/synonyms-content/$name-${spec%%:*}.jsonl" \
            --rate "${spec#*:}" --replace content-words
        attack_missing synonyms "$source" "$output_dir/synonyms-all/$name-${spec%%:*}.jsonl" \
            --rate "${spec#*:}" --replace all
    done
done
for name in "${merge_configs[@]}"; do
    source=$(source_for "$name")
    for spec in 2:.02 5:.05 10:.1 20:.2; do
        attack_missing sentence-merges "$source" "$output_dir/sentence-merges/$name-${spec%%:*}.jsonl" --rate "${spec#*:}"
    done
done
for name in "${remove_first_sentence_configs[@]}"; do
    source=$(source_for "$name")
    attack_missing remove-first-sentence "$source" "$output_dir/remove-first-sentence/$name.jsonl"
done
