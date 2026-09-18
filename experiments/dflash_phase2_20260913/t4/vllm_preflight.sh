#!/bin/bash
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
r=$PWD/experiments/dflash_phase2_20260913/t4
export PYTHONPATH=$r/upstream:$r/upstream/experiments/auf_vllm/runtime_zip
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 VLLM_BATCH_INVARIANT=1
export CROSS_SOURCE_TOKENIZER=$PWD/model_staging/dflash_qwen3_4b/target
py=/home/yashas.kotre/opsd/.venv/bin/python
$py -c 'import json,os;from pathlib import Path;r=Path("experiments/dflash_phase2_20260913/t4");p=r/"validation/vllm_data";p.mkdir(parents=True,exist_ok=True);base=r.parent/"data/workloads/llama";rows=[]
for task in ["math","gsm","code","chat"]:
 x=json.loads((base/(task+"_development.json")).read_text())[0];x.update(group_id=x["id"],row_id=x["id"]);rows.append(x)
(p/"eval.json").write_text(json.dumps(rows));(p/"warmup.json").write_text(json.dumps(rows))'
for mode in ar matrix; do
 extra=()
 if [ "$mode" = matrix ]; then extra=(--export "$r/initializer/epoch-1/export"); fi
 $py -m experiments.auf_vllm.family_benchmark --family cross --models "$PWD/model_staging" --target-path "$PWD/model_staging/phase2_llama/llama8-source" --data "$r/validation/vllm_data" --out "$r/validation/vllm" --mode "$mode" --count 4 --cap 64 --request-batch-size 4 "${extra[@]}"
done
