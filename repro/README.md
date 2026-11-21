# Reproduction

Reproduction and baseline experiments with PostMark (Chang et al., 2024) and SemStamp (Hou et al., 2024a/b).

Both wrappers read JSONL records of the form `{"id": "document-1", "text": "..."}` and write JSONL for
generation or CSV for detection. Use `-` for standard input or output.

## PostMark

Set up a separate [PostMark checkout](https://github.com/lilakk/PostMark) with its dependencies, spaCy model,
precomputed data files, and API key. Copy `postmark/postmark_batch.py` into the checkout root, then run from there:

```sh
python postmark_batch.py input.jsonl watermarked.jsonl
python postmark_batch.py --detect watermarked.jsonl scores.csv
```

Detection reports word-presence scores. The default OpenAI embedder and inserter use paid API requests.
See `python postmark_batch.py --help` for other settings.

## SemStamp

Set up a separate [SemStamp checkout](https://github.com/abehou/SemStamp) with its dependencies and NLTK punkt
data. Copy `semstamp/semstamp_batch.py` into the checkout root, then run from there with a CUDA GPU:

```sh
python semstamp_batch.py input.jsonl watermarked.jsonl
python semstamp_batch.py --detect watermarked.jsonl scores.csv
```

Add `--mode k-semstamp` to both commands for k-SemStamp. Generation prompts the authors' OPT model with
`Paraphrase: ` followed by the input. The model generates a continuation and may not produce a faithful paraphrase.
The generated JSONL retains the prompt for detection. See `python semstamp_batch.py --help` for other settings.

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
