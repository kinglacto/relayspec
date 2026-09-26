#!/bin/bash
# Re-download the pinned prompt sources used by build_cohort.py (CPU only). Large files stay outside the repo.
#   MATH test (1.8 MB)            -> sources/math_test.parquet (committed here)
#   UltraFeedback sharegpt.jsonl  -> /tmp/relayspec_matched_sources/ultrafeedback/sharegpt.jsonl (313 MB; already used by matched-domain)
#   UltraFeedback ultrachat.jsonl -> ${ULTRACHAT_JSONL:-/tmp/relayspec_fresh_sources/ultrachat.jsonl} (182 MB)
set -euo pipefail
cd "$(dirname "$0")"
TOKEN=$(cat ../../HF_TOKEN)
REV=40b436560ca83a8dba36114c22ab3c66e43f6d5e
get() { [ -f "$2" ] || { mkdir -p "$(dirname "$2")"; curl -fsSL -H "Authorization: Bearer $TOKEN" -o "$2" "$1"; }; echo "$3  $2" | sha256sum -c -; }
get https://huggingface.co/datasets/DigitalLearningGmbH/MATH-lighteval/resolve/0530c78699ea5e8eb5530600900e1f328b48acad/data/test-00000-of-00001.parquet \
    sources/math_test.parquet 7dca8d6e41af88ecf82f2b5f36eb5530e083aaaa86ee325f62bd5c31535178c6
get https://huggingface.co/datasets/openbmb/UltraFeedback/resolve/$REV/sharegpt.jsonl \
    /tmp/relayspec_matched_sources/ultrafeedback/sharegpt.jsonl f0b7ef2bf54d100acb056646c2993c5f66429ee6d621e2e19105041aa271ef4c
get https://huggingface.co/datasets/openbmb/UltraFeedback/resolve/$REV/ultrachat.jsonl \
    "${ULTRACHAT_JSONL:-/tmp/relayspec_fresh_sources/ultrachat.jsonl}" 1955e9268ae30eeb414068c2fe482def21a76cbfa6b0a63f4319a8ab19f900ff
