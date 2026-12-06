# Reproduction

Reproduction and baseline experiments with PostMark (Chang et al., 2024) and SemStamp (Hou et al., 2024a/b).

Both wrappers read JSONL records of the form `{"id": "document-1", "text": "..."}` and write JSONL for
generation or CSV for detection. Use `-` for standard input or output.

`helpers/detect-attacked.sh` uses the Python interpreter in each checkout's `.venv` or `venv` directory.
Set `POSTMARK_PYTHON` or `SEMSTAMP_PYTHON` to override the corresponding interpreter.

## PostMark

Set up a separate [PostMark checkout](https://github.com/lilakk/PostMark) with its dependencies, spaCy model,
precomputed data files, and API key. Run the wrapper from the PostMark checkout root (replace the path with this
repository's path):

```sh
python /path/to/posthoc-watermarking/repro/postmark/postmark_batch.py input.jsonl watermarked.jsonl
python /path/to/posthoc-watermarking/repro/postmark/postmark_batch.py --detect watermarked.jsonl scores.csv
```

Detection reports word-presence scores. The default OpenAI embedder and inserter use paid API requests.

## SemStamp

Set up a separate [SemStamp checkout](https://github.com/abehou/SemStamp) with its dependencies and NLTK punkt
data. Run the repository wrapper from the SemStamp checkout root with a CUDA GPU:

```sh
python /path/to/posthoc-watermarking/repro/semstamp/semstamp_batch.py input.jsonl watermarked.jsonl
python /path/to/posthoc-watermarking/repro/semstamp/semstamp_batch.py --detect watermarked.jsonl scores.csv
```

Generation uses the first line of the input as the title in the prompt
`Archived news article:\nTITLE\n\nFIRST SENTENCE`.

## SemField

Install the original [SemField](https://github.com/declare-lab/SemField) checkout with its embedding and generation
dependencies (needs CUDA-Toolkit 13). Run the wrapper from that checkout:

Generation requires a vLLM release providing `vllm.v1.sample.logits_processor.AdapterLogitsProcessor`;
vLLM 0.34 does not. Version 0.27 provides this interface, but its complete compatibility with your CUDA and
SemField setup must be verified before running the experiment. The wrapper checks the import before generation.

```sh
python /path/to/posthoc-watermarking/repro/semfield/semfield_batch.py input.jsonl watermarked.jsonl
python /path/to/posthoc-watermarking/repro/semfield/semfield_batch.py watermarked.jsonl scores.csv --detect
```

The default is polarity-locked SemField, with upstream benchmark key seed 0, MPNet embeddings, and 64 candidates.
Use the same `--key-seed`, `--embedder`, and `--one-sided` settings for generation and detection. Generation uses
the same title and first-sentence prompt as the SemStamp wrapper. Set `SEMFIELD_DIR` (and optionally `SEMFIELD_PYTHON`)
for `helpers/detect-attacked.sh` to score original SemField attack files.

## References

```bibtex
@article{chang:2024,
  title         = "{PostMark: A robust blackbox watermark for large language models}",
  author        = "Chang, Yapei and Krishna, Kalpesh and Houmansadr, Amir and Wieting, John and Iyyer, Mohit",
  journal       = "arXiv [cs.LG]",
  month         =  "20~" # jun,
  year          =  2024,
  url           = "https://github.com/lilakk/PostMark",
  archivePrefix = "arXiv",
  primaryClass  = "cs.LG",
  eprint        = "2406.14517",
  keywords      = "Computer Science/NLP/Authorship and Style/LLM Detection/LLM Watermarking"
}

@inproceedings{hou:2024a,
  title     = "{SemStamp: A semantic watermark with paraphrastic robustness for text generation}",
  author    = "Hou, Abe and Zhang, Jingyu and He, Tianxing and Wang, Yichen and Chuang, Yung-Sung and Wang, Hongwei and Shen, Lingfeng and Van Durme, Benjamin and Khashabi, Daniel and Tsvetkov, Yulia",
  booktitle = "{Proceedings of the 2024 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies (Volume 1: Long Papers)}",
  publisher = "Association for Computational Linguistics",
  address   = "Stroudsburg, PA, USA",
  pages     = "4067--4082",
  year      =  2024,
  url       = "https://aclanthology.org/2024.naacl-long.226/",
  keywords  = "Computer Science/NLP/Authorship and Style/LLM Detection/LLM Watermarking",
  doi       = "10.18653/v1/2024.naacl-long.226"
}

@inproceedings{hou:2024b,
  title     = "{k-SemStamp: A Clustering-Based Semantic Watermark for Detection of Machine-Generated Text}",
  author    = "Hou, Abe and Zhang, Jingyu and Wang, Yichen and Khashabi, Daniel and He, Tianxing",
  booktitle = "{Findings of the Association for Computational Linguistics: ACL 2024}",
  pages     = "1706--1715",
  year      =  2024,
  url       = "https://aclanthology.org/2024.findings-acl.98/",
  keywords  = "Computer Science/NLP/Authorship and Style/LLM Detection/LLM Watermarking",
  doi       = "10.18653/v1/2024.findings-acl.98"
}
```
