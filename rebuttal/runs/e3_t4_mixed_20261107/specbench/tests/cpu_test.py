#!/usr/bin/env python3
"""Local CPU tests of the E3 Spec-Bench stage (T4). Launches nothing, never contacts Turing. All writes go to a scratch
directory (SB_TEST_SCRATCH or a new temp dir) except the result file validation_local/cpu_test_result.json.

  1 constants   arm registry = E2a's verified paths/sha256 and the paper's T4 contracts; mixed path = E3's EXPORT_REL;
                T1 recorded generation minutes reproduce from experiments/specbench_t1_20260925/ev_raw
  2 build       build_cohort.py rebuild in scratch reproduces every frozen file byte for byte; pins current
  3 mirror      the bundle member list of rebuttal/runs/node_stage_20261106/build_code_bundle.py (--package E3) holds every
                pinned file and this stage's node files; a mirror of exactly those members + tiny fake model_staging runs:
                - the UNCHANGED canonical evaluator through specbench_eval.py up to the contract (digest patched to capture):
                  canonical T4 case with the shard swapped, pinned hashes, shared extraction lock held while the eval
                  file is hashed and released after source_hashes; full-run contract (shard 2, pass 1) differs from the
                  preflight contract only in case.eval/eval_sha/timing_pass
                - refusals: flag false, mixed flag false, no Slurm, other pair, unregistered checkpoint/pass, preflight
                  on shard 1, pin mismatch (lock retries)
                - node tokenization check (node mode), node_check.py, verify_contracts.py (+ injected cap change),
                  audit_preflights.py (pass, injected divergence, reviewed exception, idempotent re-run), release key for
                  shard 2/pass 1 = the key the evaluator computes, aggregate.py on synthetic outputs with known ratios
  4 t1 replay   aggregate.collect/summarize on the paper's T1 raw outputs reproduce experiments/specbench_t1_20260925/
                summary.json (Table 5) exactly
  5 jobs        make_jobs.py with a bound mixed arm / --submit-arms; bash -n on every rendered script
"""
import copy
import fcntl
import glob
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG))
import common_sb as sb  # noqa: E402

ROOT = sb.ROOT
SCRATCH = Path(os.environ.get("SB_TEST_SCRATCH") or tempfile.mkdtemp(prefix="e3sb_test_"))
SCRATCH.mkdir(parents=True, exist_ok=True)
MIRROR = SCRATCH / "mirror"
MPKG = MIRROR / sb.REL
RESULTS, FAILS = {}, []
PY = sys.executable


def check(name, cond, detail=None):
    RESULTS[name] = dict(ok=bool(cond), **({"detail": detail} if detail is not None else {}))
    print(("PASS " if cond else "FAIL ") + name + ("" if cond or detail is None else f"  {str(detail)[:300]}"), flush=True)
    if not cond:
        FAILS.append(name)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run(args, cwd=None, env=None, ok_codes=(0,)):
    r = subprocess.run(args, cwd=cwd, env=env, capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


# ------------------------------------------------------------------ 1 constants
def t_constants():
    e3c = load_module("common_e3_ro", sb.E3 / "common_e3.py")
    check("mixed_path_equals_e3_export_rel", sb.MIXED_CHECKPOINT == e3c.EXPORT_REL, e3c.EXPORT_REL)
    txt = (ROOT / "rebuttal/runs/e2a_fresh_transfer_20261106/checkpoint_sha256.txt").read_text().split("\n")
    e2a = {line.split()[1]: line.split()[0] for line in txt if line.strip()}
    check("reference_fits_equal_e2a_verified", all(e2a.get(p) == s for _, p, s in sb.REFERENCE_FITS.values()))
    paper = set()
    for f in glob.glob(str(sb.EXPANSION / "evaluations/*/part0.json")):
        try:
            c = json.loads(Path(f).read_text())["contract"]
            if c["case"].get("pair") == "T4":
                paper.add(c.get("checkpoint_sha"))
        except Exception:
            pass
    for f in glob.glob(str(sb.E3 / "sources/paper_reference/t2t4_evaluations/*/pass*.json")) + \
            glob.glob(str(ROOT / "experiments/temp1_domain_pairing_20260925/full_raw/node09/evaluations/*/part0.json")):
        c = json.loads(Path(f).read_text())["contract"]
        paper.add(c.get("checkpoint_sha256") or c.get("checkpoint_sha"))
    check("reference_fit_sha_recorded_in_paper_t4_contracts", all(s in paper for _, _, s in sb.REFERENCE_FITS.values()))
    cfg = sb.read(sb.PHASE2 / "configs/T4.json")
    check("t4_config_warmup", cfg["warmup"] == "experiments/dflash_phase2_20260913/data/workloads/llama/math_warmup.json"
          and sb.sha(ROOT / cfg["warmup"]) == sb.WARMUP_SHA and "chat" in cfg["eval"] and cfg["max_context"] == sb.MAX_CONTEXT_T4)
    mj = load_module("mj_ro", PKG / "make_jobs.py")
    t1plan = sb.read(sb.T1SB / "plan.json")
    fam = {p["arm"]: ("numina_fits" if p["family"] == "math_fits" else p["family"]) for p in t1plan}
    per_pass = {}   # (arm, pass) -> generation minutes summed over the 4 shards
    for f in glob.glob(str(sb.T1SB / "ev_raw/*/part0.json")):
        j = json.loads(Path(f).read_text())
        c = j["contract"]
        arm = next((p["arm"] for p in t1plan if p["method"] == c["method"] and
                    (p["method"] != "mapped" or c["checkpoint_sha"] == p["checkpoint_sha256"])), None)
        per_pass[(arm, c["timing_pass"])] = per_pass.get((arm, c["timing_pass"]), 0.0) + sum(r["seconds"] for r in j["rows"]) / 60
    gen = {}
    for (arm, _), minutes in per_pass.items():
        gen.setdefault(fam[arm], []).append(minutes)
    means = {k: sum(v) / len(v) for k, v in gen.items()}
    check("t1_generation_minutes_reproduce", all(abs(means[k] - mj.T1_GEN_MIN[k]) < 0.15 for k in mj.T1_GEN_MIN),
          {k: round(v, 2) for k, v in means.items()})


# ------------------------------------------------------------------ 2 build
def t_build():
    out = SCRATCH / "build"
    code, log = run([PY, str(PKG / "build_cohort.py"), "--out", str(out)])
    check("build_cohort_runs", code == 0, log[-500:])
    files = ["data/specbench_t4_cohort.json", *[f"data/shards/specbench_t4_shard{k}.json" for k in range(4)],
             "cohort_selection.json", "data/cohort_provenance.json"]
    same = {f: sb.sha(out / f) == sb.sha(PKG / f) for f in files}
    check("build_deterministic_byte_identical", all(same.values()), same)
    prov = sb.read(PKG / "data/cohort_provenance.json")
    check("shard_rule_rederived_equals_t1", prov["sharding"]["shuffle_seed_used"] == sb.T1_SHARD_SEED
          and prov["sharding"]["shard_membership_identical_to_t1"])
    check("context_limits", prov["context_check"]["violations"] == 0 and prov["context_check"]["max_prompt_plus_cap"] <= 8192
          and prov["context_check"]["prompts_over_historical_3056_rule"] == 0, prov["context_check"])
    check("pins_current", sb.pin_mismatches() == {})
    tl = sb.read(PKG / "validation_local/tokcheck_local.json")
    check("local_tokcheck_passed", tl["passed"] and tl["total_mismatches"] == 0)


# ------------------------------------------------------------------ 3 mirror
def env(**kw):
    e = dict(os.environ, SB_EXTRACT_LOCK=str(SCRATCH / "extract.lock"), SLURM_JOB_ID="cputest", PYTHONDONTWRITEBYTECODE="1",
             HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", SB_LOCK_RETRY_WAIT="0")
    for k, v in kw.items():
        if v is None:
            e.pop(k, None)
        else:
            e[k] = v
    return e


def set_policy(**flags):
    p = sb.read(MPKG / "execution_policy.json")
    p.update(flags)
    sb.write(MPKG / "execution_policy.json", p)


def build_mirror():
    bb = load_module("bundle_builder_ro", ROOT / "rebuttal/runs/node_stage_20261106/build_code_bundle.py")
    members = bb.members([sb.E3_REL])
    mset = set(members)
    pins = sb.read(PKG / "data/pins.json")["node"]
    need = [f"{sb.REL}/{n}" for n in ("specbench_eval.py", "common_sb.py", "node_check.py", "check_tokenization.py", "plan.json",
                                      "cohort_selection.json", "execution_policy.json", "data/pins.json", "reviewed_exceptions.json")]
    check("bundle_members_hold_pins_and_stage_files", set(pins) <= mset and set(need) <= mset,
          sorted((set(pins) | set(need)) - mset))
    check("bundle_excludes_sources_and_outputs", not any(f"/{x}/" in m for m in members if m.startswith(sb.REL)
                                                        for x in ("sources", "evaluations", "preflight_eval")))
    if MIRROR.exists():
        shutil.rmtree(MIRROR)
    for m in members:
        d = MIRROR / m
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / m, d)
    # tiny fake model_staging with the staged file names; real tokenizer/config copies where available
    ms = MIRROR / "model_staging"
    expected = sb.read(ROOT / "rebuttal/runs/node_stage_20261106/expected_model_hashes.json")
    for rel in expected:
        if rel.split("/")[0] in ("dflash_qwen3_4b", "phase2_llama"):
            p = ms / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"fake " + rel.encode())
    for name in sb.LLAMA_TOKENIZER_SHA256:
        shutil.copy2(sb.LLAMA_TOKENIZER_LOCAL / name, ms / "phase2_llama/llama8-source" / name)
    for d in ("target", "draft"):
        shutil.copy2(ROOT / f"model_staging/dflash_qwen3_4b/{d}/config.json", ms / f"dflash_qwen3_4b/{d}/config.json")
    (ms / "rebuttal_stage_receipt.json").write_text("{}\n")
    dst = MIRROR / "rebuttal/runs/node_stage_20261106/expected_model_hashes.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "rebuttal/runs/node_stage_20261106/expected_model_hashes.json", dst)
    # read-only references for verify_contracts / aggregate (symlinks to the real records)
    (MIRROR / "experiments/specbench_t1_20260925").symlink_to(sb.T1SB)
    (MIRROR / "experiments/paper_expansion_20260919/evaluations").symlink_to(sb.EXPANSION / "evaluations")
    (MIRROR / "ICLR_v2/audit/sources").mkdir(parents=True)
    (MIRROR / "ICLR_v2/audit/sources/specbench_summary.json").symlink_to(ROOT / "ICLR_v2/audit/sources/specbench_summary.json")
    (MIRROR / sb.E3_REL / "data").mkdir(parents=True, exist_ok=True)
    shutil.copy2(sb.E3 / "data/decontamination_report.json", MIRROR / sb.E3_REL / "data/decontamination_report.json")
    (SCRATCH / "extract.lock").touch()
    # fake E3 export + E3 export release in the mirror (bind mapped_mixed)
    exp = MIRROR / sb.MIXED_CHECKPOINT
    exp.parent.mkdir(parents=True, exist_ok=True)
    exp.write_bytes(b"fake E3 export")
    sb.write(MIRROR / sb.E3_REL / "validation/export_release.json",
             dict(passed=True, manual_audit=True, unresolved_disagreements=0, export_sha256=sb.sha(exp),
                  export_path=sb.MIXED_CHECKPOINT, contract="fake"))
    set_policy(evaluation_preflight_authorized=True, evaluation_authorized=True, mixed_arm_authorized=True)
    code, log = run([PY, str(MPKG / "make_jobs.py"), "--lanes", "4", "--bind-mixed"], env=env())
    check("mirror_make_jobs_bind_mixed", code == 0 and "8 arms" in log, log[-300:])
    return members


CAPTURE = r'''
import sys, json, os, fcntl, importlib.util
root, wrapper, out = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, root + '/experiments/paper_expansion_20260919')
import evaluate
lock = os.environ['SB_EXTRACT_LOCK']
def lock_free():
    fd = os.open(lock, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB); fcntl.flock(fd, fcntl.LOCK_UN); return True
    except BlockingIOError:
        return False
    finally:
        os.close(fd)
held_eval = []
_sha = evaluate.sha
def sha(path):
    if '/specbench/data/shards/' in str(path): held_eval.append(not lock_free())
    return _sha(path)
evaluate.sha = sha
class Captured(Exception): pass
def capture(value):
    json.dump(dict(contract=value, lock_free_after_hashing=lock_free(), lock_held_while_hashing_eval=held_eval), open(out, 'w'))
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


def capture(tag, argv, **envkw):
    out = SCRATCH / f"capture_{tag}.json"
    if out.exists():
        out.unlink()
    script = SCRATCH / "capture.py"
    script.write_text(CAPTURE)
    code, log = run([PY, str(script), str(MIRROR), str(MPKG / "specbench_eval.py"), str(out), *argv], cwd=MIRROR, env=env(**envkw))
    return (sb.read(out) if out.exists() and "CAPTURED" in log else None), code, log


def args(method, shard=0, r=0, pre=True, checkpoint=None, pair="T4"):
    a = ["--shard", str(shard), "--pair", pair, "--task", "chat", "--method", method, "--temperature", "0", "--timing-pass", str(r)]
    return a + (["--checkpoint", checkpoint] if checkpoint else []) + (["--preflight"] if pre else [])


def flat(d, prefix=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict) and k != "artifact_sha256":
            out.update(flat(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def t_mirror():
    build_mirror()
    plan = sb.read(MPKG / "plan.json")
    by = {p["arm"]: p for p in plan}
    ap = load_module("audit_ro", PKG / "audit_preflights.py")
    cfg = sb.read(sb.PHASE2 / "configs/T4.json")
    sel = sb.read(PKG / "cohort_selection.json")
    # numina43 with a scratch dummy checkpoint (the real one lives on Turing)
    dummy = SCRATCH / "dummy_numina43.safetensors"
    dummy.write_bytes(b"dummy numina43")
    real_plan = copy.deepcopy(plan)
    for p in plan:
        if p["arm"] == "mapped_numina_subset43":
            p["checkpoint"], p["checkpoint_sha256"] = str(dummy), sb.sha(dummy)
    sb.write(MPKG / "plan.json", plan)
    caps = {}
    for tag, a in [("native", args("native")), ("ar", args("ar")), ("numina43", args("mapped", checkpoint=str(dummy))),
                   ("mixed", args("mapped", checkpoint=sb.MIXED_CHECKPOINT)), ("native_s2p1", args("native", 2, 1, False))]:
        caps[tag], code, log = capture(tag, a)
        check(f"wrapper_contract_captured_{tag}", caps[tag] is not None, log[-400:])
    for tag in ("native", "ar", "numina43", "mixed"):
        c = caps[tag] and caps[tag]["contract"]
        if not c:
            continue
        method = c["method"]
        check(f"case_canonical_t4_{tag}", c["case"] == ap.expected_case(cfg, method, sel["shards"][0]), c["case"])
        check(f"pins_{tag}", c["bridge_generator_sha"] == sb.BRIDGE_SHA and c["warmup_sha"] == sb.WARMUP_SHA and
              c["upstream_sha"] == sb.UPSTREAM_SHA and c["target_config_sha"] == sb.TARGET_CONFIG_SHA and
              c["code"]["evaluate.py"] == sb.EVALUATE_SHA and c["code"]["common.py"] == sb.COMMON_SHA and
              all(c["code"][f"{sb.CODE_PREFIX}/{n}"] == sb.sha(MPKG / n) for n in ("specbench_eval.py", "common_sb.py", "cohort_selection.json"))
              and c["eval_sha"] == sb.sha(ROOT / sel["shards"][0]) and c["cap"] == 2048 and c["temperature"] == 0.0 and c["seed"] == 0)
        check(f"lock_held_for_eval_and_released_{tag}", caps[tag]["lock_held_while_hashing_eval"] == [True]
              and caps[tag]["lock_free_after_hashing"], caps[tag]["lock_held_while_hashing_eval"])
    if caps["native"] and caps["native_s2p1"]:
        a, b = flat(caps["native"]["contract"]), flat(caps["native_s2p1"]["contract"])
        diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
        check("full_contract_differs_only_in_eval_and_pass", diff == ["case.eval", "eval_sha", "timing_pass"], diff)
    if caps["mixed"]:
        check("mapped_draft_config_real", caps["mixed"]["contract"]["draft_config_sha"] == sb.DRAFT_CONFIG_SHA["source"])
    # refusals
    refusals = {
        "flag_false": (args("native"), dict(), dict(evaluation_preflight_authorized=False), "evaluation_preflight_authorized is false"),
        "mixed_flag_false": (args("mapped", checkpoint=sb.MIXED_CHECKPOINT), dict(), dict(mixed_arm_authorized=False), "mixed_arm_authorized is false"),
        "no_slurm": (args("native"), dict(SLURM_JOB_ID=None), {}, "Slurm allocation"),
        "pair_t1": (args("native", pair="T1"), {}, {}, "--pair T4"),
        "unregistered_checkpoint": (args("mapped", checkpoint="/nonexistent/x.safetensors"), {}, {}, "is not an arm of plan.json"),
        "unregistered_pass": (args("mapped", 0, 1, False, checkpoint=str(dummy)), {}, {}, "not registered"),
        "preflight_shard1": (args("native", 1), {}, {}, "preflight shard only"),
    }
    for name, (a, envkw, flags, msg) in refusals.items():
        saved = sb.read(MPKG / "execution_policy.json")
        if flags:
            set_policy(**flags)
        got, code, log = capture("refusal", a, **envkw)
        sb.write(MPKG / "execution_policy.json", saved)
        check(f"refuses_{name}", got is None and code != 0 and msg in log, log[-300:])
    warm = MIRROR / "experiments/dflash_phase2_20260913/data/workloads/llama/math_warmup.json"
    orig = warm.read_bytes()
    warm.write_bytes(orig + b" ")
    got, code, log = capture("refusal", args("native"))
    warm.write_bytes(orig)
    check("refuses_pin_mismatch_after_retries", got is None and "Pinned sources differ" in log, log[-300:])
    sb.write(MPKG / "plan.json", real_plan)   # restore the bound plan (real reference paths)
    plan, by = real_plan, {p["arm"]: p for p in real_plan}

    # node tokenization check (node mode, mirror's staged tokenizer copy)
    code, log = run([PY, str(MPKG / "check_tokenization.py")], cwd=MIRROR, env=env())
    tok = sb.read(MPKG / "tokcheck/node_render.json") if (MPKG / "tokcheck/node_render.json").exists() else {}
    check("node_tokcheck_passes", code == 0 and tok.get("passed") and tok.get("mode") == "node", log[-300:])

    # node-like synthetic preflight contracts (artifact hashes / versions / native draft config as recorded by the paper)
    paper_native = sb.read(sb.EXPANSION / "evaluations/d4858db626e9e280476e3aeb37528d1c4be3d3bcf9f566a76b732eb0d99b15e3/part0.json")["contract"]
    paper_mapped = sb.read(sb.EXPANSION / "evaluations/3394f9782f738bc0402fde2d5158f69fe328e4aa725a0be938c45ede6006bc2c/part0.json")["contract"]

    def nodelike(c, arm):
        c = copy.deepcopy(c)
        ref = paper_native if c["method"] == "native" else paper_mapped
        c["artifact_sha256"] = copy.deepcopy(ref["artifact_sha256"])
        c["versions"] = dict(sb.PAPER_VERSIONS)
        c["draft_config_sha"] = ref["draft_config_sha"]
        c["checkpoint_sha"] = arm["checkpoint_sha256"]
        return c
    src = SCRATCH / "node_copy"
    if src.exists():
        shutil.rmtree(src)
    shard0 = sb.read(ROOT / sel["shards"][0])
    picks = sb.preflight_rows(shard0)
    contracts = {}
    for p in plan:
        base = caps["native"] if p["method"] == "native" else caps["ar"] if p["method"] == "ar" else caps["mixed"]
        c = nodelike(base["contract"], p)
        contracts[p["arm"]] = c
        key = sb.digest(c)
        rows = []
        for cap, r in zip(sb.PF_CAPS, picks):
            n = min(cap, 7)
            acc = [] if cap == 1 else ([1] * (n - 1) if p["method"] == "ar" else [2] * ((n - 1) // 2) + [1] * ((n - 1) % 2))
            rows.append(dict(id=r["id"], input_ids=r["prompt_token_ids"], output_ids=list(range(500, 500 + n)), text="x",
                             seconds=0.5, cap=cap, finish_reason="length", acceptance_lengths=acc, ttft=0.01,
                             timing_usable=True, trace_instrumented=False))
        sb.write(src / "preflight_eval" / key / "part0.json", dict(contract=c, key=key, rows=rows, complete=True, worker=0,
                                                                   workers=1, preflight=True, job_id="cputest"))
    (src / "tokcheck").mkdir(parents=True)
    shutil.copy2(MPKG / "tokcheck/node_render.json", src / "tokcheck/node_render.json")

    code, log = run([PY, str(MPKG / "verify_contracts.py"), str(src)], cwd=MIRROR, env=env())
    check("verify_contracts_consistent", code == 0 and "CONTRACTS CONSISTENT" in log, log[-1500:])
    neg = SCRATCH / "node_copy_neg"
    if neg.exists():
        shutil.rmtree(neg)
    shutil.copytree(src, neg)
    f = next((neg / "preflight_eval").glob("*/part0.json"))
    j = sb.read(f)
    j["contract"]["cap"] = 1024
    sb.write(f, j)
    code, log = run([PY, str(MPKG / "verify_contracts.py"), str(neg)], cwd=MIRROR, env=env())
    check("verify_contracts_flags_changed_cap", code == 1 and "cap" in log and "CONTRACT DIFFERENCES FOUND" in log, log[-400:])

    def audit(source, *extra):
        return run([PY, str(MPKG / "audit_preflights.py"), str(source), "--auditor", "cputest", "--note", "synthetic", *extra],
                   cwd=MIRROR, env=env())
    n_rel = sum(4 * len(p["passes"]) for p in plan)
    code, log = audit(src, "--dry-run")
    check("audit_passes_dry_run", code == 0 and f"ALL PASSED {n_rel} releases" in log, log[-1500:])
    code, log = audit(src)
    rel = list((MPKG / "validation").glob("eval_*_release.json"))
    check("audit_stages_releases", code == 0 and len(rel) == n_rel, f"{len(rel)} vs {n_rel}; {log[-300:]}")
    code, log = audit(src)
    check("audit_rerun_idempotent", code == 0 and f"0 written, {n_rel} already present" in log, log[-300:])
    keys = {sb.read(x)["contract"] for x in rel}
    if caps["native_s2p1"]:
        check("release_key_equals_evaluator_key_shard2_pass1", sb.digest(nodelike(caps["native_s2p1"]["contract"], by["native"])) in keys)
    div = SCRATCH / "node_copy_div"
    if div.exists():
        shutil.rmtree(div)
    shutil.copytree(src, div)
    ck = by["mapped_numina_subset43"]["checkpoint_sha256"]
    f = next(x for x in (div / "preflight_eval").glob("*/part0.json") if sb.read(x)["contract"]["checkpoint_sha"] == ck)
    j = sb.read(f)
    j["rows"][3]["output_ids"][2] += 1
    sb.write(f, j)
    code, log = audit(div, "--dry-run")
    check("audit_catches_divergence", code == 0 and "NOT RELEASED" in log and "1 output prefix mismatches vs native" in log, log[-600:])
    shutil.copy2(MPKG / "reviewed_exceptions.json", SCRATCH / "re_backup.json")
    sb.write(MPKG / "reviewed_exceptions.json", {"mapped_numina_subset43": "synthetic reviewed near-tie"})
    code, log = audit(div, "--dry-run")
    shutil.copy2(SCRATCH / "re_backup.json", MPKG / "reviewed_exceptions.json")
    check("audit_reviewed_exception_releases", code == 0 and "ALL PASSED" in log, log[-400:])
    j["rows"][3]["output_ids"][2] -= 1
    j["rows"][2]["input_ids"] = j["rows"][2]["input_ids"][:-1]
    sb.write(f, j)
    code, log = audit(div, "--dry-run")
    check("audit_catches_prompt_mismatch", "NOT RELEASED" in log and "prompt mismatch" in log, log[-400:])

    # node_check.py
    for arm, stage in (("native", "preflight"), ("native", "full"), ("mapped_mixed", "full"), ("ar", "full")):
        code, log = run([PY, str(MPKG / "node_check.py"), "--arm", arm, "--stage", stage], cwd=MIRROR, env=env())
        check(f"node_check_ok_{arm}_{stage}", code == 0 and "NODE_CHECK_OK" in log, log[-300:])
    code, log = run([PY, str(MPKG / "node_check.py"), "--arm", "mapped_mixed", "--stage", "preflight"], cwd=MIRROR,
                    env=env(SLURM_JOB_ID=None))
    check("node_check_refuses_without_slurm", code != 0, log[-200:])

    # aggregate on synthetic full outputs with known ratios
    full = SCRATCH / "node_copy_full"
    if full.exists():
        shutil.rmtree(full)
    ratio = {"native": 1.0, "ar": 0.4, "mapped_mixed": 0.8, "mapped_numina_subset43": 0.6, "mapped_numina_subset44": 0.7,
             "mapped_chat_s20260922": 0.9, "mapped_chat_s20260923": 0.85, "mapped_chat_s20260924": 0.95}
    for p in plan:
        for r in p["passes"]:
            for k, path in enumerate(sel["shards"]):
                c = copy.deepcopy(contracts[p["arm"]])
                c["case"]["eval"], c["eval_sha"], c["timing_pass"] = path, sb.sha(ROOT / path), r
                key = sb.digest(c)
                rows = [dict(id=x["id"], input_ids=x["prompt_token_ids"], output_ids=[7] * 100, text="x",
                             seconds=1.0 / ratio[p["arm"]], cap=2048, finish_reason="stop",
                             acceptance_lengths=[1] * 100 if p["method"] == "ar" else [4] * 25, ttft=0.01,
                             timing_usable=True, trace_instrumented=False) for x in sb.read(ROOT / path)]
                sb.write(full / "evaluations" / key / "part0.json", dict(contract=c, key=key, rows=rows, complete=True, worker=0,
                                                                          workers=1, preflight=False, job_id="cputest"))
    code, log = run([PY, str(MPKG / "aggregate.py"), str(full)], cwd=MIRROR, env=env())
    s = sb.read(MPKG / "results/summary.json") if (MPKG / "results/summary.json").exists() else {}
    ok = code == 0 and s
    if ok:
        A, F = s["arms"], s["families"]
        ok = (abs(A["mapped_mixed"]["scopes"]["overall"]["x_native"] - 0.8) < 1e-9 and abs(A["native"]["scopes"]["overall"]["x_ar"] - 2.5) < 1e-9
              and abs(F["numina_fits"]["scopes"]["overall"]["x_native"] - 0.65) < 1e-9 and abs(F["chat_fits"]["scopes"]["qa"]["x_native"] - 0.9) < 1e-9
              and A["native"]["scopes"]["overall"]["tau"] == 4.0 and len(A["native"]["passes_complete"]) == 3
              and s["determinism"]["native"]["0"]["pad_equal"] == 32 and s["t1_reference"]["identical_to_paper_source"]
              and (MPKG / "results/comparison.md").exists())
    check("aggregate_synthetic_known_ratios", ok, log[-600:])


# ------------------------------------------------------------------ 4 T1 replay
def t_t1_replay():
    ag = load_module("aggregate_ro", PKG / "aggregate.py")
    plan = sb.read(sb.T1SB / "plan.json")
    sel = sb.read(sb.T1SB / "cohort_selection.json")
    cohort = {r["id"]: r for r in sb.read(ROOT / sel["cohort"])}
    raw, runs, pads = ag.collect(sb.T1SB / "ev_raw", plan, sel, cohort)
    s = ag.summarize(raw, runs, pads, plan, cohort)
    ref = sb.read(sb.T1SB / "summary.json")
    worst = 0.0
    for arm, cell in ref["arms"].items():
        for scope, v in cell["scopes"].items():
            for k in ("mean_tps", "tau", "x_native", "x_ar", "pooled_tps"):
                if v.get(k) is not None:
                    worst = max(worst, abs(s["arms"][arm]["scopes"][scope][k] - v[k]))
    for fam, d in ref["families"].items():
        for scope, v in d["scopes"].items():
            for k, x in v.items():
                if x is not None:
                    worst = max(worst, abs(s["families"][fam]["scopes"][scope][k] - x))
    check("aggregate_reproduces_paper_table5_t1", worst < 1e-12 and s["output_equality_pass0"] == ref["output_equality_pass0"],
          dict(max_abs_diff=worst, mixed_x_native=s["arms"]["mapped_mixed"]["scopes"]["overall"]["x_native"]))


# ------------------------------------------------------------------ 5 jobs
def t_jobs():
    code, log = run([PY, str(MPKG / "make_jobs.py"), "--lanes", "2", "--bind-mixed", "--submit-arms", "mapped_mixed"], env=env())
    sched = (MPKG / "schedules/full_lanes2.txt").read_text()
    sp = (MPKG / "submit_preflight.sh").read_text()
    check("submit_arms_mixed_only", code == 0 and all("mapped_mixed" in line for line in sched.splitlines())
          and "tokcheck_cpu" not in sp and "mixed_arm_authorized" in sp, log[-300:])
    code, log = run([PY, str(MPKG / "make_jobs.py"), "--lanes", "4", "--bind-mixed"], env=env())
    sj = sb.read(MPKG / "schedule.json")
    check("bound_plan_counts", code == 0 and sj["preflight_jobs"] == 8 and sj["full_jobs"] == 12
          and len(list((MPKG / "jobs").glob("*.sbatch"))) == 21, {k: sj[k] for k in ("preflight_jobs", "full_jobs", "estimated_gpu_hours_total",
                                                                                     "slurm_limit_gpu_hours_total")})
    RESULTS["budget_with_mixed"] = {k: sj[k] for k in ("estimated_gpu_hours_preflight", "estimated_gpu_hours_full",
                                                      "estimated_gpu_hours_total", "slurm_limit_gpu_hours_total")}
    RESULTS["wall_hours_full_by_lanes_with_mixed"] = {n: v["wall_hours_full"] for n, v in sj["by_lanes"].items()}
    bad = []
    for root in (MPKG, PKG):
        for f in list((root / "jobs").glob("*.sbatch")) + list(root.glob("submit_*.sh")):
            if subprocess.run(["bash", "-n", str(f)]).returncode:
                bad.append(str(f))
    check("all_scripts_bash_n", not bad, bad)
    real = sb.read(PKG / "plan.json")
    check("real_plan_unbound_7_arms", len(real) == 7 and "mapped_mixed" not in {p["arm"] for p in real})
    pol = sb.read(PKG / "execution_policy.json")
    check("real_policy_all_false", all(pol[f] is False for f in sb.FLAGS))
    gpu = [f for f in (PKG / "jobs").glob("*.sbatch") if "gres=gpu:1" in f.read_text()]
    check("gpu_jobs_8cpu_64g_node08", all("--cpus-per-task=8" in f.read_text() and "--mem=64G" in f.read_text()
                                          and "--nodelist=node08" in f.read_text() for f in gpu) and len(gpu) == 16)


def t_import_side_effects():
    before = sorted(str(p) for p in MPKG.rglob("*"))
    code, log = run([PY, "-c", "import importlib.util,sys;s=importlib.util.spec_from_file_location('w', sys.argv[1]);"
                     "m=importlib.util.module_from_spec(s);s.loader.exec_module(m);print('IMPORT_OK', m.SHARD)",
                     str(MPKG / "specbench_eval.py")], cwd=MIRROR, env=env())
    after = sorted(str(p) for p in MPKG.rglob("*"))
    check("wrapper_import_no_side_effects", code == 0 and "IMPORT_OK None" in log and before == after, log[-300:])


def main():
    for t in (t_constants, t_build, t_mirror, t_t1_replay, t_jobs, t_import_side_effects):
        try:
            t()
        except Exception as error:  # record and continue
            import traceback
            check(f"{t.__name__}_crashed", False, traceback.format_exc()[-1500:])
    RESULTS["scratch"] = str(SCRATCH)
    RESULTS["failed"] = FAILS
    sb.write(PKG / "validation_local/cpu_test_result.json", RESULTS)
    n = sum(1 for v in RESULTS.values() if isinstance(v, dict) and "ok" in v)
    print(f"\n{n - len(FAILS)}/{n} checks passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
    raise SystemExit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
