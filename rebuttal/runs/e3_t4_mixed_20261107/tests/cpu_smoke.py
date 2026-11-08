#!/usr/bin/env python3
"""E3 local CPU tests (no GPU, launches nothing, touches nothing outside this package).

Builds a throwaway mirror of the node tree under sources/cpu_test/root/ (sources/ is never shipped in the code
bundle) from the EXACT member list of rebuttal/runs/node_stage_20261106/build_code_bundle.py (imported read-only; the
two mse sampler entries E3 needs are re-added in memory, a no-op for the current builder), runs the builder's own
import-closure check on it, then exercises every CPU-runnable path of the package against the mirror:

  T1 bundle: every pinned node file is a member of the builder AS IT STANDS; IMPORT_CHECK_OK incl. e3 wrappers
  T2 release.py --stage selection; rpc.prepare() through e3_collect.bind() for all 3 domains (preflight + full):
     5,478 stored Llama prompt IDs per domain re-render with the per-domain date, header date, contract fields,
     original collector path in the artifact list, preflight caps, preflight key == full key
  T3 CodeAlpaca end to end on synthetic rollouts (real tokenizers, real canonical alignment): e3_align preflight ->
     audit -> release -> 2 full shards -> full audit (exact recomputation, eligibility) -> release.py rule check;
     three injected 1-token rollouts must be replaced by the first three reserves; cached-capture binding returns
     the final selection and the memo equals a fresh aligned_blocks()
  T4 build_manifest.py on placeholder feature files: 16,384 items, composition, rank order
  T5 evaluation wrappers: argv guards, matched-harness rebinding, verify_contracts.py on contracts derived from the
     paper's own T4 contracts (positive and negative), audit_eval_preflights.py on synthetic bounded runs, and
     aggregate.py on the paper's own T4 runs (must reproduce the paper's 0.6635 matched-Chat ratio)
  T6 make_jobs.py renders and every sbatch/submit script passes `bash -n`

Usage: python3 tests/cpu_smoke.py [--keep]   (vllm is not installed locally: a test-only shim answers
importlib.metadata.version("vllm") with the node's version string inside the in-process prepare() test)
"""

from __future__ import annotations

import copy
import glob
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
ROOT = PKG.parents[2]
REL = "rebuttal/runs/e3_t4_mixed_20261107"
TEST = PKG / "sources/cpu_test"
MIRROR = TEST / "root"
MPKG = MIRROR / REL
# Entries E3 needs in build_code_bundle.TREES. Both were added to the shared builder on 2026-11-07 01:40 (E2b); they are
# re-added in memory only so the test also covers an older builder. members() de-duplicates.
ADD_TREES = [("experiments/dflash_mse25_20260914", 1, {".py"}),
             ("experiments/dflash_mse50_20260914", 1, {".py"})]
ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", SLURM_JOB_ID="cputest", SLURM_CPUS_PER_TASK="2",
           E3_LOGS=str(TEST / "logs"), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
SHIM = ("import importlib.metadata as _md\n_v = _md.version\n"
        "_md.version = lambda n: '0.28.0+cu129' if n == 'vllm' else _v(n)\n")
RESULTS = {}


def step(name):
    print(f"\n== {name}", flush=True)


def run(args, cwd=MPKG, ok=True, env=None):
    r = subprocess.run([sys.executable, *args], cwd=cwd, env=env or ENV, capture_output=True, text=True)
    tail = (r.stdout[-1500:] + r.stderr[-3000:]).strip()
    if (r.returncode == 0) != ok:
        raise SystemExit(f"FAILED {args} rc={r.returncode}\n{tail}")
    print("   ", (r.stdout.strip().splitlines() or [""])[-1][:220])
    return r


def pycode(code):
    return run(["-c", SHIM + "import sys, json\nsys.path.insert(0, '.')\n" + code])


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def t1_bundle():
    step("T1 code bundle members + import closure (builder imported read-only, TREES extended in memory)")
    spec = importlib.util.spec_from_file_location("bundle", ROOT / "rebuttal/runs/node_stage_20261106/build_code_bundle.py")
    b = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(b)
    b.TREES = list(b.TREES) + ADD_TREES
    files = b.members([REL])
    TEST.mkdir(parents=True, exist_ok=True)
    tar = TEST / "code_bundle_test.tar"
    with tarfile.open(tar, "w") as t:
        for m in files:
            t.add(ROOT / m, arcname=m)
    if MIRROR.exists():
        shutil.rmtree(MIRROR)
    with tarfile.open(tar) as t:
        t.extractall(MIRROR)
    pins = json.loads((PKG / "data/pins.json").read_text())["node"]
    missing = [p for p in pins if p not in set(files)]
    assert not missing, f"pinned node files missing from the bundle: {missing}"
    assert not any("/sources/" in f or f.startswith(f"{REL}/sources") for f in files if f.startswith(REL))
    r = subprocess.run([sys.executable, "-c", b.IMPORT_CHECK, REL], cwd=MIRROR, env=ENV, capture_output=True, text=True)
    assert "IMPORT_CHECK_OK" in r.stdout, r.stderr[-3000:]
    # The unextended builder would miss these files:
    plain = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plain)
    without = set(plain.members([REL]))
    RESULTS["bundle"] = dict(members=len(files), pinned_present=len(pins),
                             missing_with_builder_as_is=sorted(p for p in pins if p not in without), import_check="IMPORT_CHECK_OK")
    print("   ", RESULTS["bundle"])
    assert not RESULTS["bundle"]["missing_with_builder_as_is"], "the shared builder lost an entry E3 needs (README section 6)"
    # Model-staging mirror: tokenizer/config files only (no weights), byte copies of the staged files.
    llama = MIRROR / "model_staging/phase2_llama/llama8-source"
    llama.mkdir(parents=True)
    for f in (PKG / "sources/llama_tokenizer").iterdir():
        shutil.copy2(f, llama / f.name)
    for sub, names in (("dflash_qwen3_4b/target", ["config.json", "generation_config.json", "merges.txt", "tokenizer.json",
                                                   "tokenizer_config.json", "vocab.json", "model.safetensors.index.json"]),
                       ("dflash_qwen3_4b/draft", ["config.json"])):
        (MIRROR / "model_staging" / sub).mkdir(parents=True, exist_ok=True)
        for n in names:
            shutil.copy2(ROOT / "model_staging" / sub / n, MIRROR / "model_staging" / sub / n)
    (MIRROR / "model_staging/rebuttal_stage_receipt.json").write_text("{}\n")
    policy = json.loads((MPKG / "execution_policy.json").read_text())
    assert not any(v for k, v in policy.items() if k.endswith("authorized")), "shipped policy must be all false"
    (MPKG / "execution_policy.json").write_text(json.dumps({k: (True if k.endswith("authorized") else v)
                                                            for k, v in policy.items()}) + "\n")  # MIRROR ONLY


def t2_prepare():
    step("T2 selection release + rpc.prepare() via e3_collect.bind() for all domains")
    run(["release.py", "--stage", "selection", "--auditor", "cpu-test", "--note", "CPU TEST SIMULATION",
         "--confirm-zero-unresolved-disagreements"])
    r = pycode("""
import e3_collect as c, common_e3 as e3
out = {}
for d in e3.DOMAINS:
    c.bind(d)
    case, tok, pre, contract, key, folder = c.rpc.prepare('T4', d, True)
    assert [r['cap'] for r in pre] == [1, 16, 64, 256, 1024, 4096], d
    case2, tok2, full, contract2, key2, folder2 = c.rpc.prepare('T4', d, False)
    assert key2 == key == e3.digest(contract) and len(full) == e3.COUNTS[d] + e3.RESERVE
    assert [r['id'] for r in full] == [r['id'] for r in e3.frozen_rows(d)]
    assert contract['llama_template_date'] == e3.LLAMA_DATE[d]
    assert contract['dataset_release_sha256'] == e3.sha(e3.HERE / 'data/frozen/release_receipt.json')
    assert contract['train_manifest_sha256'] == e3.sha(e3.HERE / f'data/frozen/{d}_train.json')
    assert contract['code_sha256'] == e3.sha(e3.T2T4 / 'run_pair_collection.py')
    assert str(e3.T2T4 / 'run_pair_collection.py') in contract['artifacts']
    assert str(e3.HERE / 'run_pair_collection.py') not in contract['artifacts']
    assert folder2 == e3.HERE / 'pair_collection' / 'T4' / d / key and folder.parent.parent.parent.name == 'preflight_pair_collection'
    header = tok.decode(full[0]['prompt_token_ids'][:40])
    assert f"Today Date: {e3.LLAMA_DATE[d]}" in header, header
    out[d] = dict(key=key, rows=len(full), date=e3.LLAMA_DATE[d])
print(json.dumps(out))
""")
    RESULTS["prepare"] = json.loads(r.stdout.strip().splitlines()[-1])


def synthetic_rollouts(domain, key, one_token_ranks=()):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(MIRROR / "model_staging/phase2_llama/llama8-source"), local_files_only=True)
    rows = json.loads((MPKG / f"data/frozen/{domain}_train.json").read_text())["rows"]
    folder = MPKG / "pair_collection/T4" / domain / key
    (folder / "rollouts").mkdir(parents=True, exist_ok=True)
    for i, r in enumerate(rows):
        ids = [128009] if i in one_token_ranks else (
            tok.encode(f"Here is one way:\n```python\nprint({i} * 2)\n```\nThis prints {2 * i}.", add_special_tokens=False) + [128009])
        p = r["prompt_token_ids_by_family"]["llama"]
        rec = dict(id=r["id"], source_row_id=r["source_row_id"], messages=r["messages"], prompt_token_ids=p, output_ids=ids,
                   full_ids=p + ids, finish_reason="stop", stop_reason=None, contract=key, batch_seconds=0.0)
        (folder / "rollouts" / f"{hashlib.sha256(json.dumps(r['id'], sort_keys=True).encode()).hexdigest()}.json").write_text(json.dumps(rec))
    (folder / "generation_summary.json").write_text(json.dumps(dict(complete=True, preflight=False, records=len(rows),
                                                                   contract=key, gpu_job_id="cputest")))
    return rows


def sim_release(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(passed=True, manual_audit=True, unresolved_disagreements=0,
                                    note="CPU TEST SIMULATION", **value), indent=1))


def t3_alignment():
    step("T3 CodeAlpaca alignment memo end to end on synthetic rollouts (3 injected 1-token responses)")
    key = RESULTS["prepare"]["codealpaca"]["key"]
    sim_release(MPKG / f"validation/pair_collection_T4_codealpaca_{key}_release.json", dict(contract=key, domain="codealpaca"))
    rows = synthetic_rollouts("codealpaca", key, one_token_ranks=(10, 20, 30))
    run(["e3_align.py", "--domain", "codealpaca", "--stage", "preflight", "--workers", "2"])
    run(["audit_alignment.py", "--domain", "codealpaca", "--stage", "preflight"])
    run(["release.py", "--stage", "alignment_preflight", "--domain", "codealpaca", "--audit",
         "node_reports/T4_codealpaca_alignment_preflight_audit.json", "--auditor", "cpu-test", "--note", "CPU TEST",
         "--confirm-zero-unresolved-disagreements"])
    for k in range(2):
        run(["e3_align.py", "--domain", "codealpaca", "--stage", "full", "--workers", "2", "--shard-index", str(k), "--shard-count", "2"])
    run(["audit_alignment.py", "--domain", "codealpaca", "--stage", "full"])
    audit = json.loads((MPKG / "node_reports/T4_codealpaca_alignment_full_audit.json").read_text())
    want_replaced = [rows[i]["id"] for i in (10, 20, 30)]
    want_reserve = [r["id"] for r in rows[5461:5464]]
    assert audit["replaced_selected_ids"] == want_replaced and audit["reserve_ids_used"] == want_reserve, audit["problems"]
    assert all(x["exact"] for x in audit["exact_recomputations"]) and len(audit["exact_recomputations"]) == 4
    run(["release.py", "--stage", "alignment_full", "--domain", "codealpaca", "--audit",
         "node_reports/T4_codealpaca_alignment_full_audit.json", "--auditor", "cpu-test", "--note", "CPU TEST",
         "--confirm-zero-unresolved-disagreements"])
    r = pycode("""
import e3_collect as c, common_e3 as e3
c.bind('codealpaca')
info = c.bind_cached_capture('codealpaca')
case, tok, kept, contract, key, folder = c.rpc.prepare('T4', 'codealpaca', False)
assert [r['id'] for r in kept] == e3.final_ids('codealpaca') and len(kept) == 5461
from experiments.handoff_transfer.cross import alignment
from transformers import AutoTokenizer
import importlib.util
src = AutoTokenizer.from_pretrained(str(e3.ROOT / 'model_staging/dflash_qwen3_4b/target'), local_files_only=True)
spec = importlib.util.spec_from_file_location('fresh_alignment', e3.PHASE2 / 't4/upstream/experiments/handoff_transfer/cross/alignment.py')
fresh = importlib.util.module_from_spec(spec); spec.loader.exec_module(fresh)
for r in kept[:2] + kept[-2:]:
    ro = e3.read(folder / 'rollouts' / f"{e3.stem(r['id'])}.json"); ids = ro['full_ids']
    assert alignment.aligned_blocks(ids, 1, src, tok, candidate_positions=range(1, len(ids) - 1)) == \
        fresh.aligned_blocks(ids, 1, src, tok, candidate_positions=range(1, len(ids) - 1))
print(json.dumps(dict(kept=len(kept), excluded=len(info['excluded_ids']))))
""")
    RESULTS["alignment_codealpaca"] = dict(eligible=audit["eligible"], records=audit["records"],
                                           replaced=len(audit["replaced_selected_ids"]), reserves_used=len(audit["reserve_ids_used"]),
                                           exact_recomputations=len(audit["exact_recomputations"]),
                                           cached_capture_binding=json.loads(r.stdout.strip().splitlines()[-1]))


def t4_manifest():
    step("T4 build_manifest.py on placeholder feature files (simulated releases for math/chat)")
    sys.path.insert(0, str(MPKG))
    import common_e3 as m3  # the mirror copy (paths resolve inside the mirror)
    assert m3.HERE == MPKG
    finals = {}
    for d in ("math", "chat"):
        key = RESULTS["prepare"][d]["key"]
        sim_release(MPKG / f"validation/pair_collection_T4_{d}_{key}_release.json", dict(contract=key, domain=d))
        ids = [r["id"] for r in m3.frozen_rows(d) if r["role"] == "selected"]
        sim_release(MPKG / f"validation/T4_{d}_alignment_full_release.json",
                    dict(final_selection_ids=ids, final_selection_sha256=m3.digest(ids), pin="sim", collection_contract=key))
    for d in m3.DOMAINS:
        folder = m3.collection_folder(d)
        finals[d] = m3.final_ids(d)
        (folder / "features").mkdir(parents=True, exist_ok=True)
        for rid in finals[d]:
            for side in ("target", "source"):
                (folder / "features" / f"{m3.stem(rid)}_{side}.pt").write_bytes(b"x")
        (folder / "capture_summary.json").write_text(json.dumps(dict(complete=True, preflight=False, records=m3.COUNTS[d],
                                                                    skipped=[], contract=folder.name)))
    sim_release(MPKG / "validation/collection_full_release.json",
                dict(collection_contracts={d: m3.collection_folder(d).name for d in m3.DOMAINS},
                     final_selection_sha256={d: m3.digest(finals[d]) for d in m3.DOMAINS}))
    run(["build_manifest.py"])
    man = json.loads((MPKG / "manifests/T4_mixed_20261107.json").read_text())
    comp = man["feature_sources"]
    ranks = [(m3.rank(d, i["id"]), d) for i in man["items"] for d in m3.DOMAINS if i["target_path"].startswith(str(m3.collection_folder(d)))]
    assert len(man["items"]) == 16384 and comp == m3.COUNTS and ranks == sorted(ranks) and man["subset_seed"] == "mixed_20261107"
    RESULTS["manifest"] = dict(items=len(man["items"]), composition=comp, rank_ordered=True,
                               run_id=f"{man['pair']}_subset{man['subset_seed']}_fivew")


def paper_runs(pattern_filter):
    out = []
    for f in sorted(glob.glob(str(ROOT / "experiments/paper_expansion_20260919/evaluations/*/part0.json"))):
        d = json.loads(Path(f).read_text())
        c = d.get("contract", {})
        if not d.get("preflight") and d.get("complete") and c.get("case", {}).get("pair") == "T4" and pattern_filter(c):
            out.append(d)
    return out


def t5_eval():
    step("T5 evaluation wrappers, contract verifier, preflight audit and aggregator")
    run(["e3_eval.py", "--pair", "T2", "--task", "math", "--method", "native", "--temperature", "0"], ok=False)
    run(["e3_eval.py", "--pair", "T4", "--task", "math", "--method", "mapped", "--temperature", "0", "--checkpoint", "x"], ok=False)
    pycode("""
import e3_eval as w, e3_eval_matched as m, common_e3 as e3
w.check_argv(['x', '--pair', 'T4', '--task', 'chat', '--method', 'mapped', '--temperature', '0', '--checkpoint', e3.EXPORT_REL])
assert w.canonical.HERE == e3.HERE and 'e3/e3_eval.py' in w.canonical.source_hashes()
assert w.canonical.source_hashes()['evaluate.py'] == e3.read(e3.HERE / 'data/pins.json')['node']['experiments/paper_expansion_20260919/evaluate.py']
h = m.load_harness()
assert h.HERE == e3.HERE / 'matched' and h.checkpoint('T4', 'chat') == e3.ROOT / e3.EXPORT_REL and h.guard is m.policy_guard
assert h.BASE == e3.HERE / 'matched' and (h.BASE / 'data/frozen/chat_confirmation.json').is_file()
print('wrappers ok')
""")
    fake = TEST / "fake_node"
    if fake.exists():
        shutil.rmtree(fake)
    export_sha = "e3" + "0" * 62
    sim_release(MPKG / "validation/export_release.json", dict(export_sha256=export_sha, contract="sim", export_path="sim"))
    plan = json.loads((MPKG / "plan.json").read_text())
    e3code = {"e3/e3_eval.py": sha(MPKG / "e3_eval.py"), "e3/common_e3.py": sha(MPKG / "common_e3.py")}
    caps = [1, 16, 64, 64, 64, 64, 64, 2048]
    digest = lambda v: hashlib.sha256(json.dumps(v, sort_keys=True).encode()).hexdigest()
    paper_matched = [json.loads(Path(f).read_text()) for f in sorted(glob.glob(str(PKG / "sources/paper_reference/t2t4_evaluations/*/pass0.json")))]
    for cell in plan:
        if cell["harness"] == "canonical":
            src = paper_runs(lambda c: c["case"]["eval"] == cell["eval_file"] and c["method"] == cell["method"] and c["temperature"] == 0.0)[0]
            c = copy.deepcopy(src["contract"])
            c.update(timing_pass=0)
            c["code"].update(e3code)
            if cell["method"] == "mapped":
                c["checkpoint_sha"] = export_sha
            rows = sorted(src["rows"], key=lambda r: len(json.dumps(r)))  # stand-in for the evaluator's preflight pick
            rows = [rows[i] for i in (0, 18, 36, 54, 72, 90, 108, 127)]
            dest = fake / "preflight_eval" / digest(c) / "part0.json"
        else:
            src = next(d for d in paper_matched if d["contract"]["domain"] == cell["cohort"] and d["contract"]["method"] == cell["method"])
            c = copy.deepcopy(src["contract"])
            if cell["method"] == "mapped":
                c["checkpoint_sha256"] = export_sha
            rows = [src["rows"][i] for i in (0, 18, 36, 54, 72, 90, 108, 127)]
            dest = fake / "matched/preflight_evaluations" / digest(c) / "pass0.json"
        out_rows = []
        for r, cap in zip(rows, caps):
            r = dict(r, cap=cap, output_ids=r["output_ids"][:cap])
            r["acceptance_lengths"] = [] if cap == 1 else (r["acceptance_lengths"][:max(1, cap // 4)] or [1])
            out_rows.append(r)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(dict(key=digest(c), contract=c, rows=out_rows, complete=True, preflight=True)))
    v = run(["verify_contracts.py", str(fake)], cwd=PKG)  # references are the real local paper records
    assert "CONTRACTS IDENTICAL TO PAPER" in v.stdout
    a = run(["audit_eval_preflights.py", str(fake), "--auditor", "cpu-test", "--note", "CPU TEST SIMULATION"])
    assert "ALL PASSED 28 releases staged" in a.stdout, a.stdout[-2000:]
    # Negative: one changed cap must be flagged by the contract verifier.
    neg = TEST / "fake_node_neg"
    if neg.exists():
        shutil.rmtree(neg)
    shutil.copytree(fake, neg)
    f = next((neg / "matched/preflight_evaluations").glob("*/pass0.json"))
    d = json.loads(f.read_text())
    d["contract"]["cap"] = 1024
    f.write_text(json.dumps(d))
    n = run(["verify_contracts.py", str(neg)], cwd=PKG, ok=False)
    assert "UNEXPECTED=['cap']" in n.stdout
    # Aggregator on the paper's own T4 runs (stand-ins for E3 full runs): must reproduce the paper's numbers.
    full = TEST / "fake_full"
    if full.exists():
        shutil.rmtree(full)
    chat_eval = "experiments/dflash_phase2_20260913/data/workloads/llama/chat_confirmation.json"
    mapped = [d for d in paper_runs(lambda c: c["case"]["eval"] == chat_eval and c["method"] == "mapped" and c["temperature"] == 0.0)
              if d["contract"]["checkpoint_sha"] == paper_runs(lambda c: c["case"]["eval"] == chat_eval and c["method"] == "mapped"
                                                               and c["temperature"] == 0.0 and c["timing_pass"] == 0)[0]["contract"]["checkpoint_sha"]]
    native = paper_runs(lambda c: c["case"]["eval"] == chat_eval and c["method"] == "native" and c["temperature"] == 0.0)
    native = sorted(native, key=lambda d: d["contract"]["timing_pass"])
    for i, d in enumerate(sorted(mapped, key=lambda d: d["contract"]["timing_pass"])):
        d = copy.deepcopy(d)
        d["contract"]["checkpoint_sha"] = export_sha
        p = full / "evaluations" / f"m{i}" / "part0.json"
        p.parent.mkdir(parents=True)
        p.write_text(json.dumps(d))
    for i, d in enumerate([native[0], native[1], native[0]]):
        d = copy.deepcopy(d)
        d["contract"]["timing_pass"] = i
        p = full / "evaluations" / f"n{i}" / "part0.json"
        p.parent.mkdir(parents=True)
        p.write_text(json.dumps(d))
    for d in paper_matched:
        if d["contract"]["domain"] != "chat":
            continue
        files = sorted(glob.glob(str(PKG / f"sources/paper_reference/t2t4_evaluations/{d['key']}/pass*.json")))
        for i in range(3):
            v = json.loads(Path(files[min(i, len(files) - 1)]).read_text())
            if v["contract"]["method"] == "mapped":
                v["contract"]["checkpoint_sha256"] = export_sha
            p = full / "matched/evaluations" / v["key"] / f"pass{i}.json"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(v))
    run(["aggregate.py", str(full)])
    s = json.loads((MPKG / "results/summary.json").read_text())
    cells = {c["cell"]: c for c in s["cells"]}
    mc = cells["matched_chat"]
    assert abs(mc["mapped_tps"] - 77.09227278190085) < 1e-9 and abs(mc["native_tps"] - 116.19192767477792) < 1e-9
    assert abs(mc["x_native"] - 0.6634907805100084) < 1e-12 and abs(mc["mapped_tau"] - 2.722324337872838) < 1e-9
    cc = cells["canonical_chat"]
    RESULTS["eval"] = dict(verify_contracts="identical except checkpoint/timing pass; negative test flagged cap",
                           preflight_audit="12 cells pass, 28 releases staged (24 canonical pass keys + 4 matched)",
                           aggregate_matched_chat=round(mc["x_native"], 4), aggregate_canonical_chat_mapped_tps=round(cc["mapped_tps"], 3),
                           aggregate_complete=s["complete"])
    print("   ", RESULTS["eval"])


def t6_jobs():
    step("T6 job rendering and shell syntax")
    run(["make_jobs.py"], cwd=MPKG)
    bad = [f for f in list((MPKG / "jobs").glob("*.sbatch")) + list(MPKG.glob("submit_*.sh"))
           if subprocess.run(["bash", "-n", str(f)]).returncode]
    assert not bad, bad
    RESULTS["jobs"] = dict(sbatch=len(list((MPKG / "jobs").glob("*.sbatch"))), submit_scripts=len(list(MPKG.glob("submit_*.sh"))))


def main():
    t1_bundle()
    t2_prepare()
    t3_alignment()
    t4_manifest()
    t5_eval()
    t6_jobs()
    (PKG / "validation_local").mkdir(exist_ok=True)
    (PKG / "validation_local/cpu_smoke_result.json").write_text(json.dumps(dict(passed=True, results=RESULTS), indent=1) + "\n")
    print("\nALL CPU TESTS PASSED")
    if "--keep" not in sys.argv:
        shutil.rmtree(TEST)


if __name__ == "__main__":
    main()
