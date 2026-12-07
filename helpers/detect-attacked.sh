#!/usr/bin/env bash
# Score attacked JSONL files, writing CSV reports beside each input.
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
input_root="$root/data/batch-openai/attacked"
: "${POSTMARK_DIR:?Set POSTMARK_DIR to the PostMark checkout}"
: "${SEMSTAMP_DIR:?Set SEMSTAMP_DIR to the SemStamp checkout}"
: "${SEMFIELD_DIR:?Set SEMFIELD_DIR to the SemField checkout}"
postmark_dir=$(cd "$POSTMARK_DIR" && pwd -P)
semstamp_dir=$(cd "$SEMSTAMP_DIR" && pwd -P)
semfield_dir=$(cd "$SEMFIELD_DIR" && pwd -P)
checkout_python() {
    local directory=$1 label=$2
    if [[ -x "$directory/.venv/bin/python" ]]; then
        printf '%s\n' "$directory/.venv/bin/python"
    elif [[ -x "$directory/venv/bin/python" ]]; then
        printf '%s\n' "$directory/venv/bin/python"
    else
        echo "No .venv or venv Python found in $directory; set ${label}_PYTHON to its interpreter." >&2
        return 1
    fi
}
postmark_python=${POSTMARK_PYTHON:-$(checkout_python "$postmark_dir" POSTMARK)}
semstamp_python=${SEMSTAMP_PYTHON:-$(checkout_python "$semstamp_dir" SEMSTAMP)}
semfield_python=${SEMFIELD_PYTHON:-$(checkout_python "$semfield_dir" SEMFIELD)}

[[ -f "$postmark_dir/postmark/models.py" ]] || { echo 'Missing PostMark code in checkout.' >&2; exit 1; }
[[ -f "$semstamp_dir/detection_utils.py" ]] || { echo 'Missing SemStamp code in checkout.' >&2; exit 1; }
[[ -f "$semfield_dir/semfield/semfield.py" ]] || { echo 'Missing SemField code in checkout.' >&2; exit 1; }
[[ -d "$input_root" ]] || { echo "Missing input directory: $input_root" >&2; exit 1; }

detect=(uv run posthoc-watermarking detect-many)
if [[ -f "$root/openai.key" ]]; then
    detect+=(--api-key "$root/openai.key")
fi

run_detection() {
    local source=$1 output=$2
    shift 2
    if [[ -e "$output" ]]; then
        echo "Skipping existing report: $output" >&2
        return
    fi
    echo "Scoring $source -> $output" >&2
    "${detect[@]}" "$source" "$output" "$@"
}

cd "$root"
while IFS= read -r -d '' source; do
    name=${source##*/}
    report=${source%.jsonl}.csv
    case "$name" in
        *semfield-original*)
            if [[ -e "$report" ]]; then echo "Skipping existing report: $report" >&2; continue; fi
            echo "Scoring $source -> $report (SemField)" >&2
            (cd "$semfield_dir" && "$semfield_python" "$root/repro/semfield/semfield_batch.py" "$source" "$report" --detect)
            ;;
        *postmark-original*)
            if [[ -e "$report" ]]; then echo "Skipping existing report: $report" >&2; continue; fi
            echo "Scoring $source -> $report (PostMark)" >&2
            (cd "$postmark_dir" && "$postmark_python" "$root/repro/postmark/postmark_batch.py" "$source" "$report" --detect)
            ;;
        *semstamp-original*)
            if [[ -e "$report" ]]; then echo "Skipping existing report: $report" >&2; continue; fi
            echo "Scoring $source -> $report (SemStamp)" >&2
            (cd "$semstamp_dir" && "$semstamp_python" "$root/repro/semstamp/semstamp_batch.py" "$source" "$report" --detect)
            ;;
        *semstamp*) run_detection "$source" "$report" --scoring semstamp ;;
        *semfield*) run_detection "$source" "$report" --scoring semfield ;;
        *contrastive-fourier*) run_detection "$source" "$report" --scoring contrastive --seeding fourier ;;
        *ordinary-fourier*) run_detection "$source" "$report" --scoring ordinary --seeding fourier ;;
        *contrastive-lsh*) run_detection "$source" "$report" --scoring contrastive --seeding lsh ;;
        *ordinary-lsh*) run_detection "$source" "$report" --scoring ordinary --seeding lsh ;;
        *contrastive-positional*)
            run_detection "$source" "$report" --scoring contrastive --seeding positional --pairing non-overlapping
            run_detection "$source" "${source%.jsonl}-aligned.csv" --scoring contrastive --seeding positional --pairing non-overlapping --align
            ;;
        *ordinary-positional*)
            run_detection "$source" "$report" --scoring ordinary --seeding positional
            run_detection "$source" "${source%.jsonl}-aligned.csv" --scoring ordinary --seeding positional --align
            ;;
        *) echo "Unknown watermark configuration: $source" >&2; exit 1 ;;
    esac
done < <(find "$input_root" -type f -name '*.jsonl' -print0)
