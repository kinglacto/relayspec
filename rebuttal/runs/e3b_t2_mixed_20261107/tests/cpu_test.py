#!/usr/bin/env python3
"""Local CPU tests of E3b. Launches nothing and never contacts Turing. All writes go to a scratch directory
(E3B_TEST_SCRATCH or a new temp dir; removed at the end unless --keep) except validation_local/cpu_test_result.json.

  0 prepare     prepare_package.py --check reproduces every frozen file byte for byte
  1 identity    selected IDs = T1 mixed fit; rows/order = E3's frozen rows; selected_ids_sha256 per domain = E3's T4
                collection contracts; expected manifest ID order = E3's T4 mixed manifest; pins current
  2 bundle      builder member list (--package E3b) holds every pinned node file only WITH the listed TREES addition;
                package outputs/sources excluded; the builder's own IMPORT_CHECK passes on a mirror of those members
  3 static      wrappers rebind exactly the declared module-level names; fit_cross's contract formula line is the one
                audit_fit/verify_contracts recompute; policy all false; plan = 17 arms (default tiers)
  4 collection  (mirror) release.py --stage selection; the UNCHANGED run_pair_collection.prepare() through e3b_collect's
                rebinding for all three domains: every stored prompt re-renders, preflight selection = 6 rows with the
                paper's caps, preflight key = full key, contract identical to the paper's T2 contract 61575f88 except the
                pre-registered data fields (weights faked locally), selected_ids_sha256 = E3's; non-thinking template
  5 eligibility (mirror) synthetic CodeAlpaca generation with two 1-token selected rollouts: audit_eligibility replaces them
                by the first two reserves; release.py --stage eligibility; bind_final_selection returns exactly the final
                selection through the real prepare(); preflight capture refuses the binding
  6 manifest    global rank order, item format, missing-file detection
  7 eval        (mirror) the UNCHANGED canonical evaluator through e3b_eval.py up to the contract (digest patched) for every
                plan arm: canonical T2 case with only eval/fresh_cohort swapped, shared lock held while hashing the eval file
                and free after source_hashes; refusals; audit_eval_preflights on node-like synthetic preflights passes (and
                catches a prompt mismatch); derived release key (pass/shard) = the key the evaluator computes;
                verify_contracts --stage eval consistent vs the paper T2 / E2b / T1 Table 5 contracts and flags a cap change
  8 aggregate   the Spec-Bench aggregation replays the paper's T1 raw outputs to experiments/specbench_t1_20260925/
                summary.json (Table 5) exactly; synthetic cells give known ratios
  9 jobs        node08/4 and node09/2 renders; node09 lanes 3 refused; AFTER honoured; bash -n; an event simulation of every
                submit script never holds more GPUs than the lane cap
"""

from __future__ import annotations

import ast
import copy
import glob
import hashlib
import importlib.util
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG))
import common_e3b as c  # noqa: E402

ROOT = c.ROOT
KEEP = "--keep" in sys.argv
SCRATCH = Path(os.environ.get("E3B_TEST_SCRATCH") or tempfile.mkdtemp(prefix="e3b_test_"))
SCRATCH.mkdir(parents=True, exist_ok=True)
MIRROR = SCRATCH / "mirror"
MPKG = MIRROR / c.REL
PY = sys.executable
TREES_ADDITION = ("experiments/specbench_t1_20260925/data/shards", 1, {".json"})
RESULTS, FAILS = {}, []
VLLM_SHIM = "import importlib.metadata as _md\n_v = _md.version\n_md.version = lambda n: '0.28.0+cu129' if n == 'vllm' else _v(n)\n"


def check(name, cond, detail=None):
    RESULTS[name] = dict(ok=bool(cond), **({"detail": detail} if detail is not None else {}))
    print(("PASS " if cond else "FAIL ") + name + ("" if cond or detail is None else f"  {str(detail)[:400]}"), flush=True)
    if not cond:
        FAILS.append(name)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run(args, cwd=None, env=None):
    r = subprocess.run(args, cwd=cwd, env=env, capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def env(**kw):
    e = dict(os.environ, E3B_EXTRACT_LOCK=str(SCRATCH / "extract.lock"), E3B_LOGS=str(SCRATCH / "logs"), SLURM_JOB_ID="cputest",
             PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", E3B_LOCK_RETRY_WAIT="0")
    for k, v in kw.items():
        if v is None:
            e.pop(k, None)
        else:
            e[k] = v
    return e


def mrun(code: str, *args, **kw):
    """Run python code inside the mirror package (cwd = mirror root, package on sys.path)."""
    script = SCRATCH / "snippet.py"
    script.write_text(f"import sys\nsys.path.insert(0, {str(MPKG)!r})\n" + code)
    return run([PY, str(script), *args], cwd=MIRROR, env=env(**kw))


def set_policy(**flags):
    p = c.read(MPKG / "execution_policy.json")
    p.update(flags)
    c.write(MPKG / "execution_policy.json", p)


def link(src: Path, dst: Path, copy_only=False):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if copy_only:
        shutil.copy2(src, dst)
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


# ------------------------------------------------------------------------------------------------------------- 0 / 1
def t_prepare_and_identity():
    code, log = run([PY, str(PKG / "prepare_package.py"), "--check"], env=env())
    check("prepare_package_check_byte_identical", code == 0 and "CHECK OK" in log, log[-600:])
    sel = c.read(PKG / "data/selection.json")
    t1 = c.read(c.T1MIX / "data/selection.json")
    e3id = c.read(PKG / "reference/e3_t4_identity.json")
    ok_t1, ok_e3, ok_sha = True, True, True
    for d in c.DOMAINS:
        rows = sel["domains"][d]["rows"]
        ok_t1 &= [r["id"] for r in rows[:c.COUNTS[d]]] == [r["id"] for r in t1["domains"][d]["rows"]]
        ok_e3 &= [r["id"] for r in rows] == [r["id"] for r in c.read(c.E3 / f"data/frozen/{d}_train.json")["rows"]]
        ok_sha &= c.digest([r["id"] for r in rows]) == e3id["collection_contracts"][d]["selected_ids_sha256"]
    check("selected_ids_equal_t1_mixed", ok_t1)
    check("rows_and_reserves_equal_e3", ok_e3)
    check("selected_ids_sha256_equal_e3_t4_collection_contracts", ok_sha)
    bm = load("bm_ro", PKG / "build_manifest.py")
    finals = {d: [r["id"] for r in sel["domains"][d]["rows"] if r["role"] == "selected"] for d in c.DOMAINS}
    order = [rid for _, rid in bm.ordered(finals)]
    check("manifest_order_equals_e3_t4_manifest", c.digest(order) == e3id["fit_manifest"]["id_order_sha256"]
          and len(order) == c.TOTAL)
    check("pins_current", c.pin_mismatches() == {}, c.pin_mismatches())
    lines = (PKG / "required_files.sha256").read_text().split("\n")
    req = {l.split("  ", 1)[1]: l.split("  ", 1)[0] for l in lines if l.strip()}
    check("required_files_equal_node_pins", req == c.read(PKG / "data/pins.json")["node"])
    decon = c.read(PKG / "data/decontamination_report.json")
    check("decontamination_clean_and_covering", decon["passed"] and not any(decon["independent_recheck"]["hits"].values())
          and all(decon["coverage_of_e3b_eval_files"].values()))


# ------------------------------------------------------------------------------------------------------------- 2
def build_mirror():
    bb = load("bundle_builder_ro", ROOT / "rebuttal/runs/node_stage_20261106/build_code_bundle.py")
    pins = c.read(PKG / "data/pins.json")["node"]
    without = set(bb.members([c.REL]))
    bb.TREES = list(bb.TREES) + [TREES_ADDITION]
    members = bb.members([c.REL])
    mset = set(members)
    need_pkg = [f"{c.REL}/{n}" for n in ("e3b_eval.py", "common_e3b.py", "e3b_collect.py", "e3b_fit.py", "build_manifest.py",
                                          "node_check.py", "audit_collection_preflight.py", "audit_eligibility.py",
                                          "audit_collection_full.py", "audit_fit.py", "plan.json", "cohort_selection.json",
                                          "execution_policy.json", "data/pins.json", "required_files.sha256",
                                          "reference/paper_t2_collection_contract.json", "reference/e3_t4_identity.json")]
    check("bundle_with_trees_addition_holds_every_pin", set(pins) <= mset and set(need_pkg) <= mset,
          sorted((set(pins) | set(need_pkg)) - mset))
    check("bundle_without_addition_lacks_only_the_shards", sorted(set(pins) - without) == sorted(c.SPECBENCH_SHARDS),
          sorted(set(pins) - without))
    check("bundle_excludes_sources_and_outputs", not any(f"/{x}/" in m for m in members if m.startswith(c.REL)
                                                        for x in ("sources", "evaluations", "preflight_eval")))
    if MIRROR.exists():
        shutil.rmtree(MIRROR)
    for m in members:
        link(ROOT / m, MIRROR / m, copy_only=m.startswith(c.REL))
    expected = c.read(c.STAGING_HASHES)
    for rel in expected:
        if rel.split("/")[0] in ("dflash_qwen3_4b", "dflash_qwen3_8b"):
            dst = MIRROR / "model_staging" / rel
            src = ROOT / "model_staging" / rel
            if src.is_file() and not rel.endswith(".safetensors"):
                link(src, dst)
            else:
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(b"fake " + rel.encode())
    receipt = {d: {"files": {k.split("/", 2)[2]: v for k, v in expected.items() if k.startswith(d + "/")}}
               for d in ("dflash_qwen3_4b/target", "dflash_qwen3_4b/draft", "dflash_qwen3_8b/target", "dflash_qwen3_8b/draft")}
    c.write(MIRROR / "model_staging/rebuttal_stage_receipt.json", receipt)
    (MIRROR / "experiments/paper_expansion_20260919/evaluations").symlink_to(c.EXPANSION / "evaluations")
    for rel in ("data/specbench_t1_cohort.json", "summary.json", "cohort_selection.json", "plan.json"):
        link(c.T1SB / rel, MIRROR / "experiments/specbench_t1_20260925" / rel)
    for rel in ("ev_raw", "pf_raw"):
        (MIRROR / "experiments/specbench_t1_20260925" / rel).symlink_to(c.T1SB / rel)
    (SCRATCH / "extract.lock").touch()
    set_policy(**{s: True for s in c.STAGES})
    # the builder's own import-closure check on exactly these members
    code, log = run([PY, "-c", bb.IMPORT_CHECK, c.REL], cwd=MIRROR, env=env())
    check("builder_import_check_on_mirror", "IMPORT_CHECK_OK" in log, log[-800:])


# ------------------------------------------------------------------------------------------------------------- 3
def assigned_attrs(path: Path, module: str) -> set[str]:
    tree = ast.parse(path.read_text())
    return {t.attr for node in ast.walk(tree) if isinstance(node, ast.Assign) for t in node.targets
            if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == module}


def t_static():
    check("eval_wrapper_rebinds_four_names", assigned_attrs(PKG / "e3b_eval.py", "canonical") ==
          {"resolve_case", "HERE", "execution_guard", "source_hashes"})
    check("fit_wrapper_rebinds_three_names", assigned_attrs(PKG / "e3b_fit.py", "fit_cross") == {"HERE", "execution_guard", "source_hashes"})
    check("collect_wrapper_rebinds_declared_names", assigned_attrs(PKG / "e3b_collect.py", "rpc") ==
          {"HERE", "BASE", "released_rows", "artifact_paths", "prepare"})
    src = (c.EXPANSION / "fit_cross.py").read_text()
    check("fit_contract_formula_is_fit_cross_line",
          "contract=digest(dict(manifest=m,config=c,sources=source_hashes(),interface_sha=sha(old/'interfaces.py')))" in src)
    policy = c.read(PKG / "execution_policy.json")
    check("real_policy_all_false", all(policy[s] is False for s in c.STAGES))
    plan = c.read(PKG / "plan.json")
    check("plan_default_tiers_17_arms", len(plan) == 17 and {p["tier"] for p in plan} == {"core", "code", "original"},
          [(p["cell"], p["arm"]) for p in plan])


# ------------------------------------------------------------------------------------------------------------- 4
PREPARE = VLLM_SHIM + r'''
import json, common_e3b as c, e3b_collect as w
w.bind()
out = {}
from transformers import AutoTokenizer
for d in c.DOMAINS:
    case, tok, prepared, contract, key, folder = w.rpc.prepare(c.PAIR, d, True)
    full = w.rpc.prepare(c.PAIR, d, False)
    suffix = tok.decode(prepared[0]["prompt_token_ids"], skip_special_tokens=False).endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    out[d] = dict(contract=contract, key=key, full_key=full[4], caps=[r["cap"] for r in prepared], ids=[r["id"] for r in prepared],
                  n_full=len(full[2]), folder=str(folder), suffix=suffix)
json.dump(out, open(sys.argv[1], "w"))
print("PREPARE_OK")
'''


def t_collection():
    code, log = run([PY, str(MPKG / "release.py"), "--stage", "selection", "--auditor", "cputest", "--note", "test",
                     "--confirm-zero-unresolved-disagreements"], cwd=MIRROR, env=env())
    check("mirror_selection_release", code == 0, log[-300:])
    out = SCRATCH / "prepare.json"
    code, log = mrun(PREPARE, str(out))
    check("prepare_through_rebinding_runs", code == 0 and "PREPARE_OK" in log, log[-1500:])
    if code:
        return
    res = c.read(out)
    paper = c.read(PKG / "reference/paper_t2_collection_contract.json")["contract"]
    e3 = c.read(PKG / "reference/e3_t4_identity.json")["collection_contracts"]
    allowed = {"scope", "domain", "dataset_release_sha256", "train_manifest_sha256", "selected_ids_sha256", "selected_count"}
    node = "/tmp/yashas.kotre/spec_decode/"
    for d, r in res.items():
        k = r["contract"]
        # weights and library versions are faked/different locally; the node audit (A1) compares them exactly
        bad = [x for x in set(k) | set(paper) if x not in allowed | {"artifacts", "versions"} and k.get(x) != paper.get(x)]
        bad += [] if paper["versions"] == {n: v for n, v in c.PAPER_VERSIONS.items() if n != "safetensors"} else ["paper versions"]
        local = {p.replace(str(MIRROR) + "/", node): h for p, h in k["artifacts"].items()}
        art_bad = [p for p in set(local) | set(paper["artifacts"]) if p not in local or p not in paper["artifacts"]
                   or (local[p] != paper["artifacts"][p] and not p.endswith(".safetensors"))]
        check(f"collection_contract_{d}_equals_paper_t2_except_data_fields", not bad and not art_bad, (bad, art_bad[:5]))
        check(f"collection_{d}_selected_ids_equal_e3", k["selected_ids_sha256"] == e3[d]["selected_ids_sha256"]
              and k["selected_count"] == c.COUNTS[d] + c.RESERVE == r["n_full"])
        check(f"collection_{d}_preflight_caps_and_key", r["caps"] == [1, 16, 64, 256, 1024, 4096] and r["key"] == r["full_key"]
              and Path(r["folder"]).name == r["key"] and k["llama_template_date"] is None)
        check(f"collection_{d}_non_thinking_template", r["suffix"])
    RESULTS["_collection_keys"] = {d: r["key"] for d, r in res.items()}


# ------------------------------------------------------------------------------------------------------------- 5
ELIG = VLLM_SHIM + r'''
import json, sys, common_e3b as c, e3b_collect as w, audit_eligibility as ae
from transformers import AutoTokenizer
keys = json.loads(sys.argv[2]); bad_ids = json.loads(sys.argv[3])
for d in c.DOMAINS:
    c.write(c.HERE / f"validation/pair_collection_T2_{d}_{keys[d]}_release.json",
            dict(passed=True, manual_audit=True, unresolved_disagreements=0, contract=keys[d], domain=d))
w.bind()
case, tok, prepared, contract, key, folder = w.rpc.prepare(c.PAIR, "codealpaca", False)
assert key == keys["codealpaca"]
for r in prepared:
    out = [42] if r["id"] in bad_ids else [11, 12, 13, 151645]
    c.write(folder / "rollouts" / f"{c.stem(r['id'])}.json", dict(r, output_ids=out, full_ids=r["prompt_token_ids"] + out,
            finish_reason="stop", stop_reason=None, contract=key, batch_seconds=1.0))
c.write(folder / "generation_summary.json", dict(complete=True, preflight=False, records=len(prepared), contract=key))
tok = AutoTokenizer.from_pretrained(c.ROOT / c.QWEN_TOKENIZER, local_files_only=True)
case_ca = ae.audit_domain("codealpaca", tok)
cases = [case_ca]
for d in ("math", "chat"):
    rows = c.frozen_rows(d)
    final = [r["id"] for r in rows][:c.COUNTS[d]]
    cases.append(dict(domain=d, contract=keys[d], final_selection_ids=final, final_selection_sha256=c.digest(final),
                      replaced_selected_ids=[], reserve_ids_used=[], ineligible=[], problems=[]))
audit = dict(pair="T2", passed=not case_ca["problems"], problems=[], cases=cases)
c.write(c.ROOT / "elig_audit.json", audit)
json.dump(dict(case=case_ca), open(sys.argv[1], "w"))
print("ELIG_OK")
'''

BIND = VLLM_SHIM + r'''
import json, sys, common_e3b as c, e3b_collect as w
w.bind()
info = w.bind_final_selection("codealpaca")
case, tok, kept, contract, key, folder = w.rpc.prepare(c.PAIR, "codealpaca", False)
ok = [r["id"] for r in kept] == c.final_ids("codealpaca")
try:
    w.rpc.prepare(c.PAIR, "codealpaca", True); refused = False
except RuntimeError:
    refused = True
json.dump(dict(ok=ok, n=len(kept), excluded=info["excluded_ids"], refused=refused), open(sys.argv[1], "w"))
print("BIND_OK")
'''


def t_eligibility():
    keys = RESULTS.get("_collection_keys")
    if not keys:
        check("eligibility_skipped_no_keys", False)
        return
    rows = c.read(PKG / "data/frozen/codealpaca_train.json")["rows"]
    bad = [rows[5]["id"], rows[100]["id"]]
    out = SCRATCH / "elig.json"
    code, log = mrun(ELIG, str(out), json.dumps(keys), json.dumps(bad))
    check("eligibility_audit_runs", code == 0 and "ELIG_OK" in log, log[-1500:])
    if code:
        return
    case = c.read(out)["case"]
    order = [r["id"] for r in rows]
    want = [i for i in order if i not in bad][:c.COUNTS["codealpaca"]]
    check("eligibility_replaces_one_token_rollouts_by_first_reserves",
          case["final_selection_ids"] == want and case["replaced_selected_ids"] == bad
          and case["reserve_ids_used"] == order[c.COUNTS["codealpaca"]:c.COUNTS["codealpaca"] + 2] and not case["problems"],
          {k: case[k] for k in ("replaced_selected_ids", "reserve_ids_used", "problems")})
    code, log = run([PY, str(MPKG / "release.py"), "--stage", "eligibility", "--audit", str(MIRROR / "elig_audit.json"),
                     "--auditor", "cputest", "--note", "test", "--confirm-zero-unresolved-disagreements"], cwd=MIRROR, env=env())
    check("release_eligibility_follows_rule", code == 0, log[-500:])
    code2, log2 = run([PY, str(MPKG / "release.py"), "--stage", "eligibility", "--audit", str(MIRROR / "elig_audit.json"),
                       "--auditor", "cputest", "--note", "test", "--confirm-zero-unresolved-disagreements"], cwd=MIRROR, env=env())
    check("release_never_overwrites", code2 != 0 and "never overwritten" in log2)
    out2 = SCRATCH / "bind.json"
    code, log = mrun(BIND, str(out2))
    check("final_selection_binding_runs", code == 0 and "BIND_OK" in log, log[-1500:])
    if code == 0:
        b = c.read(out2)
        check("capture_binding_returns_exactly_final_selection", b["ok"] and b["n"] == c.COUNTS["codealpaca"]
              and b["excluded"] == bad + order[c.COUNTS["codealpaca"] + 2:] and b["refused"], b)


# ------------------------------------------------------------------------------------------------------------- 6
def t_manifest():
    bm = load("bm_ro2", PKG / "build_manifest.py")
    sel = c.read(PKG / "data/selection.json")
    finals = {d: [r["id"] for r in sel["domains"][d]["rows"]][:3] for d in c.DOMAINS}
    folders = {d: SCRATCH / "manifest" / d for d in c.DOMAINS}
    for d in c.DOMAINS:
        for rid in finals[d]:
            for side in ("target", "source"):
                p = folders[d] / "features" / f"{c.stem(rid)}_{side}.pt"
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"x")
    items, comp, missing = bm.items(finals, folders)
    ranks = [c.rank(next(d for d in c.DOMAINS if i["id"] in finals[d]), i["id"]) for i in items]
    check("manifest_items_rank_order_and_format", ranks == sorted(ranks) and comp == {d: 3 for d in c.DOMAINS} and not missing
          and all(set(i) == {"id", "target_path", "source_path", "fraction", "segment"} for i in items))
    (folders["chat"] / "features" / f"{c.stem(finals['chat'][0])}_source.pt").unlink()
    _, _, missing = bm.items(finals, folders)
    check("manifest_detects_missing_feature", missing == [("chat", finals["chat"][0])])


# ------------------------------------------------------------------------------------------------------------- 7
CAPTURE = r'''
import sys, json, os, fcntl, importlib.util
root, wrapper, out = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, root + '/experiments/paper_expansion_20260919')
import evaluate
lock = os.environ['E3B_EXTRACT_LOCK']
def lock_free():
    fd = os.open(lock, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB); fcntl.flock(fd, fcntl.LOCK_UN); return True
    except BlockingIOError:
        return False
    finally:
        os.close(fd)
held = []
_sha = evaluate.sha
def sha(path):
    if str(path).endswith('.json') and ('/fresh/' in str(path) or '/shards/' in str(path) or 'confirmation' in str(path)):
        held.append(not lock_free())
    return _sha(path)
evaluate.sha = sha
class Captured(Exception): pass
def capture(value):
    json.dump(dict(contract=value, lock_free_after=lock_free(), lock_held_while_hashing_eval=held), open(out, 'w'))
    raise Captured()
evaluate.digest = capture
sys.argv = [wrapper] + sys.argv[4:]
spec = importlib.util.spec_from_file_location('__main__', wrapper)
mod = importlib.util.module_from_spec(spec)
sys.modules['__main__'] = mod
try:
    spec.loader.exec_module(mod)
except Captured:
    print('CAPTURED')
'''


def capture(tag, argv, **kw):
    out = SCRATCH / f"cap_{tag}.json"
    if out.exists():
        out.unlink()
    (SCRATCH / "capture.py").write_text(CAPTURE)
    code, log = run([PY, str(SCRATCH / "capture.py"), str(MIRROR), str(MPKG / "e3b_eval.py"), str(out), *argv], cwd=MIRROR, env=env(**kw))
    return (c.read(out) if out.exists() and "CAPTURED" in log else None), code, log


def eargs(p, r=0, pre=True, shard=None):
    mj = load("mj_ro", PKG / "make_jobs.py")
    return mj.eval_args(p, r, pre, shard)[1:]


def fake_rows(p, k):
    rows = c.read(c.ROOT / p["eval_files"][0])
    ordered = sorted(rows, key=lambda r: len(json.dumps(r)))
    caps = [1, 16, 64, 64, 64, 64, 64, 2048]
    out = []
    for j, i in enumerate([0, 18, 36, 54, 72, 90, 108, 127]):
        w = ordered[i]
        n = 1 if caps[j] == 1 else 8
        acc = [] if caps[j] == 1 else ([1] * n if p["method"] == "ar" else [3, 4, 1])
        out.append(dict(id=w.get("group_id", w.get("id")), input_ids=w["prompt_token_ids"], output_ids=list(range(5, 5 + n)),
                        text="x", seconds=0.5, cap=caps[j], finish_reason="length", acceptance_lengths=acc, ttft=0.1))
    return out


def node_like(k, p, e2b):
    """Replace the locally faked parts (weights, library versions) by the node's values (E2b's node contracts)."""
    k = copy.deepcopy(k)
    k["versions"] = {n: v for n, v in c.PAPER_VERSIONS.items() if n != "vllm"}
    ref = e2b["original/native/full" if p["method"] == "native" else "original/mapped/full"]["contract"]
    k["artifact_sha256"] = ref["artifact_sha256"]
    return k


def t_eval():
    exp = MIRROR / c.EXPORT_REL
    exp.parent.mkdir(parents=True, exist_ok=True)
    exp.write_bytes(b"fake E3b export")
    c.write(MPKG / "validation/export_release.json", dict(passed=True, manual_audit=True, unresolved_disagreements=0,
                                                          export_sha256=c.sha(exp), export_path=c.EXPORT_REL, contract="fake"))
    plan = c.read(PKG / "plan.json")
    e2b = c.read(PKG / "reference/e2b_t2_canonical_contracts.json")["runs"]
    pf_dir = SCRATCH / "node_copy/preflight_eval"
    caps_ok, lock_ok, case_ok = True, True, True
    captured = {}
    for p in plan:
        shard = 0 if p["kind"] == "specbench" else None
        got, code, log = capture(f"{p['cell']}_{p['arm']}", eargs(p, 0, True, shard))
        if got is None:
            check(f"capture_{p['cell']}_{p['arm']}", False, log[-800:])
            caps_ok = False
            continue
        k = got["contract"]
        captured[(p["cell"], p["arm"])] = k
        case_ok &= k["case"] == c.canonical_case(p["method"], p["eval_files"][0], p["fresh_cohort"])
        lock_ok &= bool(got["lock_held_while_hashing_eval"]) and all(got["lock_held_while_hashing_eval"]) and got["lock_free_after"]
        kk = node_like(k, p, e2b)
        dst = pf_dir / c.digest(kk) / "part0.json"
        c.write(dst, dict(contract=kk, key=c.digest(kk), rows=fake_rows(p, kk), complete=True, worker=0, workers=1, preflight=True))
    check("eval_capture_every_plan_arm", caps_ok and len(captured) == len(plan))
    check("eval_case_is_canonical_t2_with_eval_swap_only", case_ok)
    check("eval_lock_held_while_hashing_eval_and_free_after", lock_ok)
    k = captured.get(("specbench", "mapped"))
    if k:
        check("eval_code_has_wrapper_hashes", all(f"{c.CODE_PREFIX}/{n}" in k["code"] for n in ("e3b_eval.py", "common_e3b.py", "cohort_selection.json")))
    # full-run contract (Spec-Bench shard 2, pass 1) differs from the preflight only in case.eval / eval_sha / timing_pass
    sp = next(p for p in plan if p["cell"] == "specbench" and p["arm"] == "mapped")
    full, code, log = capture("sb_full", eargs(sp, 1, False, 2))
    aud = load("aud_ro", PKG / "audit_eval_preflights.py")
    if full and k:
        a, b = full["contract"], k
        diff = sorted(x for x in set(a) | set(b) if a[x] != b[x])
        check("specbench_full_contract_differs_only_in_eval_pass", diff == ["case", "eval_sha", "timing_pass"]
              and {x for x in a["case"] if a["case"][x] != b["case"][x]} == {"eval"}, diff)
        cc = copy.deepcopy(b)
        cc["timing_pass"] = 1
        cc["case"]["eval"] = sp["eval_files"][2]
        cc["eval_sha"] = c.sha(c.ROOT / sp["eval_files"][2])
        check("derived_release_key_equals_evaluator_key", c.digest(cc) == c.digest(a))
    fc = next(p for p in plan if p["cell"] == "fresh_chat" and p["arm"] == "native")
    full2, _, _ = capture("fc_full", eargs(fc, 2, False))
    if full2 and captured.get(("fresh_chat", "native")):
        cc = copy.deepcopy(captured[("fresh_chat", "native")])
        cc["timing_pass"] = 2
        check("derived_release_key_equals_evaluator_key_fresh", c.digest(cc) == c.digest(full2["contract"]))
    # refusals
    o = next(p for p in plan if p["cell"] == "original_code" and p["arm"] == "mapped")
    cases = {
        "refuse_wrong_task": (["--cohort", "fresh_chat", "--pair", "T2", "--task", "math", "--method", "native", "--temperature", "0", "--timing-pass", "0", "--preflight"], {}),
        "refuse_pair_t1": (["--cohort", "original_code", "--pair", "T1", "--task", "code", "--method", "native", "--temperature", "0", "--timing-pass", "0", "--preflight"], {}),
        "refuse_unregistered_checkpoint": (["--cohort", "original_code", "--pair", "T2", "--task", "code", "--method", "mapped", "--checkpoint", "x.safetensors", "--temperature", "0", "--timing-pass", "0", "--preflight"], {}),
        "refuse_ar_outside_specbench": (["--cohort", "fresh_math", "--pair", "T2", "--task", "math", "--method", "ar", "--temperature", "0", "--timing-pass", "0", "--preflight"], {}),
        "refuse_preflight_pass1": (eargs(o, 1, True), {}),
        "refuse_preflight_shard1": (eargs(sp, 0, True, 1), {}),
        "refuse_specbench_ar_pass1": (eargs(next(p for p in plan if p["arm"] == "ar"), 1, False, 0), {}),
        "refuse_temperature1": ([x if x != "0" else "1" for x in eargs(o, 0, True)], {}),
        "refuse_no_slurm": (eargs(o, 0, True), {"SLURM_JOB_ID": None}),
    }
    for name, (argv, kw) in cases.items():
        got, code, log = capture(name, argv, **kw)
        check(name, got is None and code != 0, log[-300:])
    set_policy(evaluation_preflight_authorized=False)
    got, code, log = capture("refuse_flag_false", eargs(o, 0, True))
    check("refuse_flag_false", got is None and "evaluation_preflight_authorized is false" in log, log[-300:])
    set_policy(evaluation_preflight_authorized=True)
    rel = MPKG / "validation/export_release.json"
    saved = rel.read_text()
    rel.unlink()
    got, code, log = capture("refuse_mapped_without_export_release", eargs(o, 0, True))
    check("refuse_mapped_without_export_release", got is None and "export_release" in log, log[-300:])
    rel.write_text(saved)
    victim = MIRROR / "experiments/paper_expansion_20260919/evaluate.py"
    original = victim.read_bytes()
    victim.unlink()
    victim.write_bytes(original + b"\n# tampered\n")
    got, code, log = capture("refuse_pin_mismatch", eargs(o, 0, True))
    check("refuse_pin_mismatch_after_lock_retries", got is None and "Pinned sources differ" in log, log[-300:])
    victim.unlink()
    link(c.EXPANSION / "evaluate.py", victim)
    # audit of node-like synthetic preflights (dry run), then an injected prompt mismatch
    code, log = run([PY, str(MPKG / "audit_eval_preflights.py"), str(SCRATCH / "node_copy"), "--auditor", "cputest",
                     "--note", "synthetic", "--dry-run"], cwd=MIRROR, env=env())
    check("audit_eval_preflights_passes_synthetic", code == 0 and "ALL PASSED" in log, log[-1500:])
    nrel = re.search(r"ALL PASSED (\d+) releases", log)
    want = sum(len(p["passes"]) * len(p["eval_files"]) for p in plan)
    check("audit_stages_one_release_per_pass_and_shard", bool(nrel) and int(nrel.group(1)) == want, (nrel and nrel.group(1), want))
    code, log = run([PY, str(PKG / "verify_contracts.py"), "--stage", "eval", str(SCRATCH / "node_copy")], env=env())
    check("verify_contracts_eval_consistent", code == 0 and "CONTRACTS CONSISTENT" in log, log[-2500:])
    victim_f = next(iter(sorted(pf_dir.glob("*/part0.json"))))
    v = c.read(victim_f)
    v["contract"]["cap"] = 1024
    v["key"] = c.digest(v["contract"])
    bad_dir = SCRATCH / "node_copy_bad/preflight_eval"
    shutil.copytree(pf_dir, bad_dir)
    c.write(bad_dir / victim_f.parent.name / "part0.json", v)
    code, log = run([PY, str(PKG / "verify_contracts.py"), "--stage", "eval", str(SCRATCH / "node_copy_bad")], env=env())
    check("verify_contracts_flags_cap_change", code != 0 and "cap" in log, log[-500:])
    v = c.read(victim_f)
    v["rows"][3]["input_ids"] = v["rows"][3]["input_ids"][:-1]
    c.write(bad_dir / victim_f.parent.name / "part0.json", v)
    code, log = run([PY, str(MPKG / "audit_eval_preflights.py"), str(SCRATCH / "node_copy_bad"), "--auditor", "cputest",
                     "--note", "synthetic", "--dry-run"], cwd=MIRROR, env=env())
    check("audit_catches_prompt_mismatch", code != 0 and "NOT RELEASED" in log, log[-400:])


# ------------------------------------------------------------------------------------------------------------- 8
def t_aggregate():
    ag = load("ag_ro", PKG / "aggregate.py")
    t1plan = c.read(c.T1SB / "plan.json")
    arms = {p["arm"]: p for p in t1plan if p["arm"] in ("ar", "native", "mapped_mixed")}

    def arm_of(k):
        for name, p in arms.items():
            if p["method"] == k["method"] and (p["method"] != "mapped" or k["checkpoint_sha"] == p["checkpoint_sha256"]):
                return name
        return None
    sel = c.read(c.T1SB / "cohort_selection.json")
    cohort = {r["id"]: r for r in c.read(c.T1SB / "data/specbench_t1_cohort.json")}
    files = sorted(glob.glob(str(c.T1SB / "ev_raw/*/part0.json")))
    raw, runs, pads = ag.specbench_collect(files, arm_of, sel["shards"])
    s = ag.specbench_summarize(runs, pads, [dict(arm=a, passes=arms[a]["passes"]) for a in arms], cohort)
    t1 = c.read(c.T1SB / "summary.json")
    worst = 0.0
    for a in arms:
        for scope, v in s["arms"][a]["scopes"].items():
            for key in ("mean_tps", "tau", "pooled_tps", "x_native", "x_ar"):
                x, y = v[key], t1["arms"][a]["scopes"][scope][key]
                worst = max(worst, abs((x or 0) - (y or 0)))
    check("specbench_aggregation_replays_t1_table5_exactly", worst < 1e-12 and abs(s["arms"]["mapped_mixed"]["scopes"]["overall"]["x_native"] - 0.99419) < 1e-4,
          worst)
    eq_t1 = t1["output_equality_pass0"]["mapped_mixed"]["overall"]
    check("specbench_output_equality_replays", s["output_equality_pass0"]["mapped_mixed"]["overall"] == eq_t1)
    # synthetic cells with known ratios
    tmp = SCRATCH / "agg"
    paper = c.read(PKG / "data/paper_reference.json")
    rnd = random.Random(0)
    files = []
    for cell, ratio in (("fresh_chat", 0.9), ("original_code", 0.8)):
        cl = c.CELL[cell]
        for method in ("mapped", "native"):
            for r in range(3):
                secs = 2.0 if method == "native" else 2.0 / ratio
                rows = [dict(id=f"q{i}", output_ids=[1] * 100, seconds=secs, acceptance_lengths=[4, 4], finish_reason="stop") for i in range(128)]
                k = dict(case=c.canonical_case(method, cl["eval_files"][0], cl["fresh_cohort"]), method=method, timing_pass=r,
                         checkpoint_sha="E" if method == "mapped" else None)
                f = tmp / f"{cell}_{method}_{r}/part0.json"
                c.write(f, dict(contract=k, rows=rows, complete=True, preflight=False, job_id=str(rnd.randint(1, 99))))
                files.append(f)
    cells = ag.cells_summarize(files, "E", paper)
    check("cells_known_ratios", abs(cells["fresh_chat"]["x_native"] - 0.9) < 1e-12 and abs(cells["original_code"]["x_native"] - 0.8) < 1e-12
          and cells["fresh_chat"]["outputs_equal_native_pass0"] == 128 and "secondary_mapped_over_paper_native" in cells["original_code"])


# ------------------------------------------------------------------------------------------------------------- units
def t_units():
    import torch
    acf = load("acf_ro", PKG / "audit_collection_full.py")
    sampling = acf.load(ROOT / "experiments/dflash_mse25_20260914/sampling.py", "quarter_sampling_t")
    historical = acf.load(c.PHASE2 / "common.py", "historical_t")
    prompt, out = list(range(100, 160)), list(range(500, 620))
    full = prompt + out
    pos = sampling.select_positions(historical.digest(full), len(prompt), len(full), "prompt_response")
    r = dict(full_ids=full, prompt_token_ids=prompt, output_ids=out)
    mk = lambda w, positions: dict(features=torch.zeros(len(positions), w, dtype=torch.bfloat16), positions=positions, id="x", fingerprint="K")
    good = acf.record_problems("x", "K", r, mk(c.TARGET_WIDTH, pos), mk(c.SOURCE_WIDTH, pos), sampling, historical)
    shifted = [p + 1 for p in pos]
    bad_pos = acf.record_problems("x", "K", r, mk(c.TARGET_WIDTH, shifted), mk(c.SOURCE_WIDTH, shifted), sampling, historical)
    bad_w = acf.record_problems("x", "K", r, mk(4096 * 5, pos), mk(c.SOURCE_WIDTH, pos), sampling, historical)
    check("full_audit_record_check_t2_positions", good == [] and "T2_sampling" in bad_pos and "shape" in bad_w
          and len(pos) == (60 + 3) // 4 + (120 + 3) // 4, (good, bad_pos, bad_w, len(pos)))
    sys.path.insert(0, str(c.PHASE2))
    from interfaces import Interface
    fusion = torch.randn(8, 40)
    itf = Interface(fusion, 3, "fivew")
    with torch.no_grad():
        itf.W.add_(0.01 * torch.randn_like(itf.W))
    maps = itf.maps().detach()
    refold = torch.cat([f @ w for f, w in zip(itf.fusion.chunk(5, 1), maps.float())], 1)
    check("audit_fit_refold_formula_equals_interface_folded", tuple(maps.shape) == (5, 8, 3) and
          torch.allclose(refold, itf.folded().detach(), atol=1e-6) and tuple(refold.shape) == (8, 15))


# ------------------------------------------------------------------------------------------------------------- 9
def simulate(script: Path, J: dict, gpus: dict, lanes: int) -> int:
    """Event simulation of a submit script: every job starts when its dependencies are done (all succeed), lasts est."""
    deps = {}
    for line in script.read_text().splitlines():
        m = re.match(r"J_(\S+)=\$\(sub (\S+) \$\(dep \"([^\"]*)\" \"([^\"]*)\"\)\)", line)
        if m:
            deps[m.group(2)] = re.findall(r":\$\{J_([^}]+)\}", m.group(3))
    end, running_max, events = {}, 0, []
    for tag in deps:
        start = max([end[d] for d in deps[tag]] or [0.0])
        end[tag] = start + J[tag]["est"]
        events.append((start, end[tag], gpus[J[tag]["res"]]))
    for t in sorted({e[0] for e in events}):
        running_max = max(running_max, sum(g for s, e, g in events if s <= t < e))
    return running_max


def t_jobs():
    mj = load("mj_jobs", PKG / "make_jobs.py")
    ok_bash, ok_cap = True, True
    for node, lanes in (("node08", 4), ("node09", 2), ("node09", 1)):
        out = SCRATCH / f"render_{node}_{lanes}"
        code, log = run([PY, str(PKG / "make_jobs.py"), "--node", node, "--lanes", str(lanes), "--after", "111:222", "--out", str(out)], env=env())
        check(f"render_{node}_{lanes}", code == 0, log[-400:])
        mj.NODE = node
        J = mj.jobs(["core", "code", "original"])
        for f in list(out.glob("jobs/*.sbatch")) + list(out.glob("submit_*.sh")):
            rc, msg = run(["bash", "-n", str(f)])
            ok_bash &= rc == 0
        for f in out.glob("submit_*.sh"):
            cap = max(lanes, 2) if f.name.startswith("submit_b") else lanes
            peak = simulate(f, J, mj.GPUS, cap)
            ok_cap &= peak <= cap
            if peak > cap:
                print("   peak", f.name, peak, cap)
        text = (out / "submit_c2_eval_full.sh").read_text()
        ok_cap &= 'AFTER="${AFTER:-111:222}"' in text and text.count('"1"))') == lanes
        ok_cap &= all(f"--nodelist={node}" in f.read_text() for f in out.glob("jobs/*.sbatch"))
    check("rendered_scripts_bash_n", ok_bash)
    check("lane_cap_never_exceeded_and_after_on_every_lane_head", ok_cap)
    code, log = run([PY, str(PKG / "make_jobs.py"), "--node", "node09", "--lanes", "3", "--out", str(SCRATCH / "render_bad")], env=env())
    check("node09_lanes_3_refused", code != 0 and "1..2" in log)
    code, log = run([PY, str(PKG / "make_jobs.py"), "--node", "node08", "--tiers", "code", "--out", str(SCRATCH / "render_bad")], env=env())
    check("tiers_without_core_refused", code != 0)


def main():
    t_prepare_and_identity()
    t_static()
    t_manifest()
    t_units()
    t_aggregate()
    t_jobs()
    build_mirror()
    t_collection()
    t_eligibility()
    t_eval()
    passed = sum(v["ok"] for k, v in RESULTS.items() if not k.startswith("_"))
    total = sum(1 for k in RESULTS if not k.startswith("_"))
    out = {"passed": not FAILS, "summary": f"{passed}/{total}", "failures": FAILS,
           "bundle_builder_sha256": c.sha(ROOT / "rebuttal/runs/node_stage_20261106/build_code_bundle.py"),
           "trees_addition": [TREES_ADDITION[0], TREES_ADDITION[1], sorted(TREES_ADDITION[2])],
           "results": {k: v for k, v in RESULTS.items() if not k.startswith("_")}}
    c.write(PKG / "validation_local/cpu_test_result.json", out)
    print(f"{passed}/{total} passed", "FAILURES: " + ", ".join(FAILS) if FAILS else "")
    if not KEEP:
        shutil.rmtree(SCRATCH, ignore_errors=True)
    raise SystemExit(0 if not FAILS else 1)


if __name__ == "__main__":
    main()
