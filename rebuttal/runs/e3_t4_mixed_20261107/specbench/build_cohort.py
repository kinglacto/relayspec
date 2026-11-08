#!/usr/bin/env python3
"""Freeze the Spec-Bench T4 cohort (Llama-3.1-8B-Instruct rendering) and its four 128-row evaluator shards.
CPU only; launches nothing.

Transposition of experiments/specbench_t1_20260925/build_cohort.py with exactly one change: the prompt is rendered
for the T4 target (Llama-3.1-8B-Instruct) instead of Qwen3-8B, following the canonical T4 workload convention
(experiments/dflash_phase2_20260913/data/workloads/llama/*, the files configs/T4.json names as eval and warmup):
  Llama-3.1 chat template, add_generation_prompt=True, date_string = the fixed historical "Today Date" (derived here
  from workloads/llama/math_confirmation.json and asserted to be "11 Sep 2026", as E2a's builder pinned it), rendered
  to text and encoded with add_special_tokens=False (build_workload_manifests.py); no system prompt, no suffix.
Unchanged from T1: data/specbench_question.jsonl (byte copy, sha256 4b6d33e7...), the FIRST turn verbatim as a single
user message, the record schema, 4 category-balanced shards of 120 real questions (20 per group) + 8 pad rows
(exact copies of the first 4 translation and 4 qa questions of the NEXT shard, id '<id>#pad'), and the shard-seed rule:
start at 20260925 and advance until the canonical --preflight selection of shard 0 (sorted by len(json.dumps(row)),
indices 0/18/36/54/72/90/108/127) is 8 real rows covering all six category groups. Because the Llama token lists change
len(json.dumps(row)), the rule is re-derived on the Llama-rendered rows; the result is recorded together with whether
it equals the T1 package's seed (20260926) and shard membership.

Checks: every historical T4 Llama workload row (13 files, 788 rows) re-renders byte-identically with the builder rule
and with apply_chat_template(tokenize=True, date_string=...); every Spec-Bench prompt gives the same IDs on both paths;
messages/ids/categories equal the T1 cohort's (only prompt_token_ids differ); prompt + 2,048 <= T4 max_context 8,192;
prompt <= the historical 3,056-token rule.

Outputs (under --out, default this folder): data/specbench_t4_cohort.json, data/shards/specbench_t4_shard{0..3}.json,
data/cohort_provenance.json, cohort_selection.json.
"""
import argparse
import collections
import json
import random
import re
import statistics
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_sb as sb  # noqa: E402


def stats(v):
    v = sorted(v)
    q = lambda p: v[min(len(v) - 1, int(round(p * (len(v) - 1))))]
    return dict(n=len(v), min=v[0], mean=round(statistics.mean(v), 1), median=q(.5), p90=q(.9), p99=q(.99), max=v[-1])


def load_tokenizer():
    from transformers import AutoTokenizer
    for name, want in sb.LLAMA_TOKENIZER_SHA256.items():
        got = sb.sha(sb.LLAMA_TOKENIZER_LOCAL / name)
        assert got == want, f"local Llama tokenizer file {name}: {got} != pinned {want}"
        e2a = sb.E2A_TOKENIZER_LOCAL / name
        if e2a.is_file():
            assert sb.sha(e2a) == want, f"E2a tokenizer copy {name} differs"
    tok = AutoTokenizer.from_pretrained(str(sb.LLAMA_TOKENIZER_LOCAL), local_files_only=True)
    assert tok.chat_template == (sb.LLAMA_TOKENIZER_LOCAL / "chat_template.jinja").read_text(), "loaded template != pinned jinja"
    return tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=HERE, help="output root (default: this folder; tests use a scratch dir)")
    ap.add_argument("--max-attempts", type=int, default=10000)
    a = ap.parse_args()
    assert sb.sha(sb.SRC) == sb.SRC_SHA, "Spec-Bench question.jsonl hash mismatch"
    import tokenizers
    import transformers
    tok = load_tokenizer()

    probe = json.loads((sb.HIST_LLAMA / "math_confirmation.json").read_text())[0]
    m = re.search(r"Today Date: (\d{1,2} \w{3} \d{4})", tok.decode(probe["prompt_token_ids"]))
    assert m and m.group(1) == sb.LLAMA_DATE, f"historical T4 date is {m and m.group(1)!r}, expected {sb.LLAMA_DATE!r}"
    DATE = m.group(1)

    def render(text):  # build_workload_manifests.py (llama family) + the pinned historical date
        s = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True,
                                    date_string=DATE)
        return tok.encode(s, add_special_tokens=False)

    def render_tokenized(messages):  # apply_chat_template(tokenize=True) with the same date
        out = tok.apply_chat_template(messages, tokenize=True, return_dict=False, add_generation_prompt=True, date_string=DATE)
        return list(out["input_ids"] if isinstance(out, dict) else out)

    def render_eval_fallback(messages):  # evaluate.py ids() if prompt_token_ids were absent (never: every row stores IDs)
        s = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return s

    hist_checked = collections.Counter()
    for name in sb.HIST_LLAMA_FILES:
        for r in json.loads((sb.HIST_LLAMA / f"{name}.json").read_text()):
            assert len(r["messages"]) == 1 and r["messages"][0]["role"] == "user"
            assert render(r["messages"][0]["content"]) == r["prompt_token_ids"], (name, r["id"])
            assert render_tokenized(r["messages"]) == r["prompt_token_ids"], (name, r["id"])
            hist_checked[name] += 1

    src = [json.loads(line) for line in sb.SRC.read_text().splitlines() if line.strip()]
    assert len(src) == 480 and len({q["question_id"] for q in src}) == 480
    records, turns_dropped, fallback_date_only = [], collections.Counter(), 0
    for q in src:
        text = q["turns"][0]
        assert isinstance(text, str) and text.strip()
        if len(q["turns"]) > 1:
            turns_dropped[sb.group(q["category"])] += 1
        messages = [{"role": "user", "content": text}]
        ids = render(text)
        assert render_tokenized(messages) == ids, q["question_id"]
        fb = render_eval_fallback(messages)
        assert "Today Date: 26 Jul 2024" in fb
        fallback_date_only += tok.encode(fb.replace("Today Date: 26 Jul 2024", f"Today Date: {DATE}"), add_special_tokens=False) == ids
        records.append({"id": f"specbench:{q['question_id']}", "messages": messages, "prompt_token_ids": ids,
                        "source_row_id": f"spec_bench/question.jsonl:question_id={q['question_id']}",
                        "question_id": q["question_id"], "category": sb.group(q["category"]),
                        "specbench_category": q["category"], "num_turns_in_source": len(q["turns"])})
    assert fallback_date_only == 480

    # Identity with the paper's T1 Spec-Bench cohort: everything but the target-family token IDs.
    t1 = json.loads((sb.T1SB / "data/specbench_t1_cohort.json").read_text())
    assert [{k: v for k, v in r.items() if k != "prompt_token_ids"} for r in t1] == \
           [{k: v for k, v in r.items() if k != "prompt_token_ids"} for r in records], "records differ from the T1 cohort"
    assert [list(r) for r in t1] == [list(r) for r in records], "record key order differs from the T1 cohort"

    by_group = collections.defaultdict(list)
    for r in records:
        by_group[r["category"]].append(r)
    assert sorted(by_group) == sorted(sb.GROUPS) and all(len(v) == 80 for v in by_group.values())
    texts = collections.Counter(r["messages"][0]["content"] for r in records)
    duplicates = [t[:80] for t, n in texts.items() if n > 1]
    lengths = [len(r["prompt_token_ids"]) for r in records]
    over_context = [r["id"] for r in records if len(r["prompt_token_ids"]) + sb.CAP > sb.MAX_CONTEXT_T4]
    assert not over_context, f"prompt + {sb.CAP} exceeds T4 max_context {sb.MAX_CONTEXT_T4}: {over_context}"
    over_rule = [r["id"] for r in records if len(r["prompt_token_ids"]) > sb.HIST_PROMPT_RULE]
    assert not over_rule, f"prompts above the historical {sb.HIST_PROMPT_RULE}-token rule: {over_rule}"
    assert max(lengths) + sb.CAP <= min(sb.LLAMA_MAX_POSITIONS, sb.DRAFT_MAX_POSITIONS)

    # Shard assignment: T1 rule, re-derived on the Llama-rendered rows.
    tried = []
    for attempt in range(a.max_attempts):
        seed = sb.SEED + attempt
        shards = [[] for _ in range(sb.SHARDS)]
        for g in sb.GROUPS:
            items = sorted(by_group[g], key=lambda r: r["question_id"])
            random.Random(f"{seed}:{g}").shuffle(items)
            for s in range(sb.SHARDS):
                shards[s].extend(items[s * sb.PER_GROUP:(s + 1) * sb.PER_GROUP])
        shards = [sorted(s, key=lambda r: r["question_id"]) for s in shards]
        full = []
        for s in range(sb.SHARDS):
            nxt = shards[(s + 1) % sb.SHARDS]
            pads = []
            for g, n in sb.PAD_SOURCE.items():
                for r in [x for x in nxt if x["category"] == g][:n]:
                    pads.append(dict(r, id=r["id"] + "#pad", pad_of=r["id"], category="pad", pad_source_category=g))
            assert len(pads) == sb.PADS
            full.append(shards[s] + pads)
        picks = sb.preflight_rows(json.loads(json.dumps(full[0], ensure_ascii=False)))
        covered = all("pad_of" not in r for r in picks) and {r["category"] for r in picks} == set(sb.GROUPS)
        tried.append(dict(seed=seed, picks=[r["category"] for r in picks], accepted=covered))
        if covered:
            break
    else:
        raise SystemExit("no shard seed gives full category coverage in the shard-0 preflight")
    for s in full:
        assert len(s) == 128 and len({r["id"] for r in s}) == 128
    real_ids = [r["id"] for s in full for r in s if "pad_of" not in r]
    assert sorted(real_ids) == sorted(r["id"] for r in records)
    t1_membership = [[r["id"] for r in json.loads((sb.T1SB / f"data/shards/specbench_t1_shard{k}.json").read_text())]
                     for k in range(sb.SHARDS)]
    same_as_t1 = [[r["id"] for r in s] for s in full] == t1_membership
    t1_prov = json.loads((sb.T1SB / "data/cohort_provenance.json").read_text())

    out = a.out
    (out / "data/shards").mkdir(parents=True, exist_ok=True)
    dump = lambda p, v: p.write_text(json.dumps(v, indent=1, ensure_ascii=False) + "\n")
    dump(out / "data/specbench_t4_cohort.json", records)
    shard_paths = []
    for s, rows in enumerate(full):
        p = out / "data/shards" / f"specbench_t4_shard{s}.json"
        dump(p, rows)
        shard_paths.append(f"{sb.REL}/data/shards/{p.name}")
    frozen0 = json.loads((out / "data/shards/specbench_t4_shard0.json").read_text())
    picks = sb.preflight_rows(frozen0)
    assert all("pad_of" not in r for r in picks) and {r["category"] for r in picks} == set(sb.GROUPS)
    selection = {"pair": sb.PAIR, "task_placeholder": sb.TASK_PLACEHOLDER, "shards": shard_paths, "preflight_shard": 0,
                 "cohort": f"{sb.REL}/data/specbench_t4_cohort.json", "llama_date": DATE, "shard_seed": seed}
    (out / "cohort_selection.json").write_text(json.dumps(selection, indent=1) + "\n")
    local = lambda rel: out / Path(rel).relative_to(sb.REL)
    prov = dict(
        design="experiments/specbench_t1_20260925 transposed to --pair T4; only the target-family rendering differs",
        source=dict(url=sb.SRC_URL, repository="hemingkx/Spec-Bench", path="data/spec_bench/question.jsonl",
                    local_copy=f"{sb.REL}/data/specbench_question.jsonl", sha256=sb.SRC_SHA, records=len(src),
                    note="byte copy of experiments/specbench_t1_20260925/data/specbench_question.jsonl (same sha256)"),
        rendering=dict(builder="experiments/dflash_phase2_20260913/t4/upstream/experiments/auf_vllm/build_workload_manifests.py "
                               "(llama family), with the fixed historical date of the canonical T4 workloads",
                       turns="first turn only; single user message; no system prompt; no suffix",
                       template="Llama-3.1 chat template (chat_template.jinja e10ca381...), add_generation_prompt=True, "
                                f"date_string='{DATE}', rendered to text then encode(add_special_tokens=False)",
                       llama_date=DATE, llama_date_source="experiments/dflash_phase2_20260913/data/workloads/llama/math_confirmation.json",
                       tokenizer="unsloth/Llama-3.1-8B-Instruct revision 4699cc75 (byte copy rebuttal/runs/e3_t4_mixed_20261107/"
                                 "sources/llama_tokenizer = node model_staging/phase2_llama/llama8-source tokenizer files)",
                       tokenizer_sha256=sb.LLAMA_TOKENIZER_SHA256, transformers=transformers.__version__,
                       tokenizers=tokenizers.__version__,
                       historical_t4_rows_rerendered_identically=dict(hist_checked, total=sum(hist_checked.values())),
                       tokenize_true_path_identical=len(records),
                       evaluator_fallback_note="evaluate.py uses the stored prompt_token_ids (always present). Its fallback "
                                               "(no date_string) would render the template default 'Today Date: 26 Jul 2024'; "
                                               f"for all {fallback_date_only} prompts that is the only difference."),
        identical_to_t1_cohort_except_prompt_token_ids=True,
        multi_turn_first_turn_only={"mt_bench_questions": turns_dropped.get("mt_bench", 0),
                                    "second_turns_dropped": sum(turns_dropped.values())},
        categories={g: dict(count=80, specbench_categories=sorted({r["specbench_category"] for r in by_group[g]}),
                            prompt_tokens=stats([len(r["prompt_token_ids"]) for r in by_group[g]])) for g in sb.GROUPS},
        prompt_tokens_all=stats(lengths),
        context_check=dict(cap=sb.CAP, t4_max_context=sb.MAX_CONTEXT_T4, llama_max_position_embeddings=sb.LLAMA_MAX_POSITIONS,
                           qwen3_4b_dflash_draft_max_position_embeddings=sb.DRAFT_MAX_POSITIONS,
                           max_prompt_plus_cap=max(lengths) + sb.CAP, violations=len(over_context),
                           prompts_over_historical_3056_rule=len(over_rule), prompts_over_1024=sum(l > 1024 for l in lengths)),
        duplicate_first_turns=duplicates,
        sharding=dict(rule="T1 rule: per group, random.Random(f'{seed}:{group}').shuffle of question_id order, 20 per shard; "
                           "seed = 20260925 + attempt, first attempt whose shard-0 canonical preflight is 8 real rows covering all six groups",
                      seed=sb.SEED, attempt=attempt, shuffle_seed_used=seed, attempts=tried,
                      t1_shuffle_seed_used=t1_prov["sharding"]["shuffle_seed_used"], same_seed_as_t1=seed == t1_prov["sharding"]["shuffle_seed_used"],
                      shard_membership_identical_to_t1=same_as_t1, shards=sb.SHARDS, real_per_shard=sb.PER_GROUP * len(sb.GROUPS),
                      per_group_per_shard=sb.PER_GROUP, pads_per_shard=sb.PADS, pad_source=sb.PAD_SOURCE,
                      pad_rule="exact copies of the first 4 translation and 4 qa rows (question_id order) of the next shard; id suffix #pad; excluded from metrics",
                      files={p: dict(sha256=sb.sha(local(p)), rows=128,
                                     real_by_category=dict(collections.Counter(r["category"] for r in json.loads(local(p).read_text()) if "pad_of" not in r)))
                             for p in shard_paths}),
        preflight=dict(file=shard_paths[0], rule="evaluate.py --preflight: sorted by len(json.dumps(row)), indices " + str(sb.PF_INDEX) +
                       ", caps 1/16/64/64/64/64/64/2048",
                       rows=[dict(index=i, id=r["id"], category=r["category"], prompt_tokens=len(r["prompt_token_ids"]), cap=sb.PF_CAPS[k])
                             for k, (i, r) in enumerate(zip(sb.PF_INDEX, picks))],
                       t1_rows=t1_prov["preflight"]["rows"]),
        cohort_file=dict(path=f"{sb.REL}/data/specbench_t4_cohort.json", sha256=sb.sha(out / "data/specbench_t4_cohort.json")),
        cohort_selection_sha256=sb.sha(out / "cohort_selection.json"))
    dump(out / "data/cohort_provenance.json", prov)
    print("records", len(records), "historical T4 rows re-rendered", sum(hist_checked.values()), "shard seed", seed,
          "(T1:", t1_prov["sharding"]["shuffle_seed_used"], ") same membership as T1:", same_as_t1, "prompt tokens", stats(lengths))
    for r in prov["preflight"]["rows"]:
        print(" preflight", r)


if __name__ == "__main__":
    main()
