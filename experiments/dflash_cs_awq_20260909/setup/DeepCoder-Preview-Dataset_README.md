---
dataset_info:
- config_name: codeforces
  features:
  - name: problem
    dtype: string
  - name: tests
    dtype: string
  splits:
  - name: test
    num_bytes: 778742
    num_examples: 408
  download_size: 301694
  dataset_size: 778742
- config_name: lcbv5
  features:
  - name: problem
    dtype: string
  - name: starter_code
    dtype: string
  - name: tests
    dtype: string
  - name: metadata
    struct:
    - name: func_name
      dtype: string
  splits:
  - name: train
    num_bytes: 5349497203
    num_examples: 599
  - name: test
    num_bytes: 3744466075
    num_examples: 279
  download_size: 5790246998
  dataset_size: 9093963278
- config_name: primeintellect
  features:
  - name: problem
    dtype: string
  - name: solutions
    sequence: string
  - name: tests
    dtype: string
  splits:
  - name: train
    num_bytes: 2312671464
    num_examples: 16252
  download_size: 1159149534
  dataset_size: 2312671464
- config_name: taco
  features:
  - name: problem
    dtype: string
  - name: tests
    dtype: string
  - name: solutions
    sequence: string
  splits:
  - name: train
    num_bytes: 1657247795
    num_examples: 7436
  download_size: 862295065
  dataset_size: 1657247795
configs:
- config_name: codeforces
  data_files:
  - split: test
    path: codeforces/test-*
- config_name: lcbv5
  data_files:
  - split: train
    path: lcbv5/train-*
  - split: test
    path: lcbv5/test-*
- config_name: primeintellect
  data_files:
  - split: train
    path: primeintellect/train-*
- config_name: taco
  data_files:
  - split: train
    path: taco/train-*
license: mit
language:
- en
tags:
- code
size_categories:
- 10K<n<100K
---

## Data

Our training dataset consists of 24K problems paired with their test cases:

- 7.5K **TACO Verified** problems.
- 16K verified coding problems from **PrimeIntellect’s SYNTHETIC-1.**
- 600 **LiveCodeBench (v5)** problems submitted between **May 1, 2023** and **July 31, 2024.**

Our test dataset consists of:
- **LiveCodeBench (v5)** problems between **August 1, 2024** and **February 1, 2025**.
- **Codeforces** problems from `Qwen/CodeElo`.

## Format

Each row in the dataset contains:

- **problem**: The coding problem, usually extracted from competitive coding websites.
- **tests**: The test cases corresponding to the problem. We've ensured that all problems are fully verifiable and have >= 5 test cases.

We note different datasets have different keys beyond problems and tests.

## Citation

```bibtex
@misc{deepcoder2025,
  title={DeepCoder: A Fully Open-Source 14B Coder at O3-mini Level},
  author={Michael Luo, Sijun Tan, Roy Huang, Ameen Patel, Alpay Ariyak, Qingyang Wu, Xiaoxiang Shi, Rachel Xin, Colin Cai, Maurice Weber, Ce Zhang, Li Erran Li, Raluca Ada Popa, Ion Stoica},
  howpublished={\url{https://pretty-radio-b75.notion.site/DeepCoder-A-Fully-Open-Source-14B-Coder-at-O3-mini-Level-1cf81902c14680b3bee5eb349a512a51}},
  note={Notion Blog},
  year={2025}
}
```


