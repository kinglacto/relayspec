---
language:
- en
- id
license: apache-2.0
task_categories:
- text-generation
pretty_name: Movies bilingual Text to Cypher v3
size_categories:
- 1K<n<10K
source_datasets:
- neo4j/text2cypher-2025v1
tags:
- text-to-cypher
- neo4j
- bilingual
- movies
- synthetic
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train.jsonl
  - split: validation
    path: data/validation.jsonl
  - split: test
    path: data/test.jsonl
---

# Movies bilingual Text to Cypher dataset

This curated English/Indonesian dataset maps a question and a fixed Movies schema to Cypher. It contains **719 question pairs / 1,438 language rows** and preserves the exact data used by the project's v3 experiments. The corresponding adapter is [Ridopandi/qwen3-4b-text2cypher-en-id-qlora](https://huggingface.co/Ridopandi/qwen3-4b-text2cypher-en-id-qlora).

Ringkasan Indonesia: dataset ini memuat pertanyaan, schema, dan target Cypher dalam bahasa Inggris dan Indonesia. Asal contoh, perubahan target, terjemahan, pembagian data, dan batas pemeriksaannya disertakan agar proses kurasi dapat ditelusuri.

## Splits

| Split | Question pairs | Language rows | Source-derived pairs | Authored pairs |
|---|---:|---:|---:|---:|
| train | 600 | 1,200 | 400 | 200 |
| validation | 37 | 74 | 37 | 0 |
| test | 82 | 164 | 82 | 0 |
| Total | 719 | 1,438 | 519 | 200 |

Each pair has one English question and one Indonesian question with the same Cypher target. Translations are not independent samples. The 200 authored training pairs are **20 templates with 10 parameter variations each**; they are not 200 independent reasoning patterns.

```python
from datasets import load_dataset

data = load_dataset("Ridopandi/movies-text2cypher-en-id-v3")
print(data["train"][0]["question"])
print(data["train"][0]["cypher"])
```

Pin the dataset Hub commit using `revision=...` when reproducing an experiment.

## Fields

| Field | Meaning |
|---|---|
| example_id | Unique language-row identifier |
| pair_id | Bilingual question identifier; belongs to one split |
| split | Project split: train, validation, or test |
| question_language | en or id |
| question | Natural-language input |
| schema | Fixed graph schema supplied to the model |
| cypher | Curated target query; evaluation reference for validation/test |
| origin | Training/curation origin category |
| source_instance_id | Upstream question identifier where applicable |
| source_split | Upstream source split; distinct from this project's split |
| independent_human_review | false throughout this release |

`data/*.jsonl` exposes a consistent column set for the Dataset Viewer. Each value is copied exactly from the original research data. `provenance/original/*.jsonl` preserves the original bytes, including the training messages. Validation/test originals contain prompt messages without assistant answers; their `cypher` columns are references for evaluation. Do not supervise a training run on all three splits.

## Sources and changes

The public source is [neo4j/text2cypher-2025v1](https://huggingface.co/datasets/neo4j/text2cypher-2025v1) at revision `d88b8a7d477c8c1809218f6c566bd31f1ad1e504`, restricted to `neo4jlabs_demo_db_movies`. The upstream dataset card declares Apache-2.0.

Training comprises 199 reused v2 pairs, 49 audit-curated source pairs, 152 newly curated source pairs, and 200 authored pairs. Fifteen v2 validation pairs and eighteen v2 test pairs became v3 development/training material and are excluded from the new v3 evaluation splits. Historical v2 scores therefore use a different protocol.

Curation involved screening unsupported schema elements, clarifying questions, repairing query targets, checking result contracts, adding Indonesian translations, and constructing training-only template variations. Original source questions/targets, modification notes, source parquet bindings, and authorship metadata are retained in [question_pairs.json](provenance/question_pairs.json).

Dataset curation, translation, authored examples, and review were performed with AI assistance. There is **no independent human review**. Upstream examples may themselves be synthetic. Pretraining exposure is unknown.

## Graph scope and reproduction

All answers refer to a fixed Neo4j Movies snapshot: **38 Movie nodes, 133 Person nodes, and 253 relationships**. Available concepts include acting, directing, writing, producing, reviews, and following. Genre, awards, and Movie.votes are outside this schema. These are answers about the snapshot, not current real-world film information.

The upstream fixture is [scripts/movies.cypher at commit 51cf90d18c1a7f74bce7a77083543697dfb0139d](https://github.com/neo4j-graph-examples/movies/blob/51cf90d18c1a7f74bce7a77083543697dfb0139d/scripts/movies.cypher). Its SHA-256 is `7be04aba2193790e0051308e6aa8550236e651cae652ea7da44b7dc01f4c4e69`. The fixture and Neo4j binaries are not redistributed here or assigned this dataset's license. [model_schema.txt](model_schema.txt) and [prompt_template.json](prompt_template.json) specify the model inputs.

## Checks and limitations

Stored research evidence records 719 target queries passing CPU Neo4j checks on this snapshot. All 119 evaluation question-pair references matched Python graph oracles, as did the 200 authored pairs. This supports consistency on the fixed graph, not general semantic correctness on arbitrary graphs. [Historical validation report](provenance/final_data_validation.json).

Both translations stay together. Source IDs, text, query templates, and identified semantic families were checked for overlap. These checks are heuristic and do not prove complete semantic independence. The evaluation set is weighted toward composed queries rather than sampled production traffic.

The initial assembly aimed for 50 validation and 100 test pairs. Ambiguous, exposed, or conflicting candidates were excluded, leaving 37 and 82. Those actual sizes were used by the completed experiments. Historical source manifests retain their pre-training status fields; this card describes the published data after those experiments.

Validation has 8 empty reference results. Test has 18 empty results and 4 nonempty all-null results. Coincidentally matching empty/null outputs can conceal incorrect logic. Result contracts specify columns, counting units, duplicates, ordering, and ties.

The `test` split is the frozen **historical project test**, released for reproducibility. It is not a newly unseen benchmark for future development. If its contents guide data or model changes, use a separately reserved evaluation set for a new final claim.

## Integrity and versioning

Run `python verify_dataset.py` to check hashes, row equality against the originals, split counts, and bilingual pairing. `manifest.json` describes this publication. `provenance/source_manifest.json` is the unchanged research manifest and also references workspace graph/evaluator files not distributed in this dataset.

The release adds a normalized publication view and documentation. It does not add or rewrite training pairs, recompute model predictions, or replace historical test results. The model card reports the corresponding evaluation scores and limitations.

## License and attribution

Source-derived questions/targets and the project's translations, curation metadata, authored additions, and publication code are released under Apache-2.0. Preserve attribution to Neo4j and the distinction between original and modified material. See [LICENSE](LICENSE) and [NOTICE.md](NOTICE.md). The graph fixture and external software retain their own terms.
