#!/usr/bin/env python3
"""Contract diff of L9 against the paper's serving records (CPU, local).

  python3 -B verify_contracts.py            static part: code identity proofs (runs now)
  python3 -B verify_contracts.py <copy>     + runtime part: every fetched cell vs the paper's Figure 4 cells

Static (S1-S6):
  S1 pinned paper serving files and the package's byte-identical setup copies;
  S2 paper_exec: head + tail == the original module body for server.py (split after R, ROOT), benchmark.py (R),
     report.py (R) -- nothing added, removed or reordered;
  S3 benchmark.py (repo) vs the client-sweep benchmark archived at launch (setup/clients_code.tar.gz, 31eb8333):
     exactly two added statements, inert unless SD_WARMUP_ALL_PREFILLS=1 / SD_STOP_ON_COLD=1 (both unset by L9);
  S4 l9_body_runtime.py vs fivew body_runtime.py: only the pre-registered lines differ (rank from bank, capacity from
     SD_MAX_NUM_SEQS, rank attribute) plus, since amendment A1 (2026-11-08), exactly the A1 fix lines (all present);
  S5 runtime_body/sitecustomize.py == body_mixture sitecustomize with body_runtime -> l9_body_runtime;
  S6 the vLLM 0.28.0 sources pinned for node checks equal the GitHub v0.28.0 tag and the paper's runtime snapshot.
Runtime (R1): for every cell receipt + measurement: resolved compilation/scheduler configuration == the paper's mapped
c32 cell; versions; vLLM sources; paper file hashes; request-file / setup hashes; capacity 32; 15 proposals.
Expected differences (reported, not failures): SD_TRIAL, SD_PORT, cache folders, bank paths/hashes, PYTHONPATH entries
(package runtime for body), Python executable (if the rebuttal venv is used), node/GPU UUID, job ids.
"""
import ast
import difflib
import io
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_l9 as C  # noqa: E402
import paper_exec  # noqa: E402

ARCHIVE_MEMBER = 'experiments/dflash_peak_deployment_20260912/benchmark.py'
ALLOWED_BODY_DIFF = {   # (fivew line, l9 line) pairs that may differ, matched after stripping
    'removed': {"self.scratch=torch.empty(len(weights),max_tokens,128,device=self.A[0].device,dtype=torch.float32)",
                "buf=self.scratch.view(-1)[:len(self.A)*x.shape[0]*128].view(len(self.A),x.shape[0],128)",
                "self.manager=manager", "def __init__(self, weights, manager, max_tokens):",
                "cfg=LoRAConfig(max_loras=3,max_lora_rank=128,max_cpu_loras=3)",
                "self.sd_body_context=PunicaWrapperGPU(8192,12,dev,lora_config=cfg)",
                "self.sd_body_query=PunicaWrapperGPU(192,12,dev,lora_config=cfg)",
                "saved=torch.load(os.environ['SD_BODY_BANK'],map_location=dev,weights_only=True)",
                "assert saved['domains']==['math','kicad','nanocoder'] and saved['rank']==128 and saved['alpha']==256",
                "proj=Projection([pair(n) for n in names],self.sd_body_query,192)",
                "self.sd_body_context_projection=Projection(ctx,self.sd_body_context,8192)"},
    'added': {"seqs=int(os.environ.get('SD_MAX_NUM_SEQS','12'));query_tokens=seqs*16",
              "def __init__(self, weights, manager, max_tokens, rank):", "self.manager=manager;self.rank=rank",
              "self.scratch=torch.empty(len(weights),max_tokens,rank,device=self.A[0].device,dtype=torch.float32)",
              "buf=self.scratch.view(-1)[:len(self.A)*x.shape[0]*self.rank].view(len(self.A),x.shape[0],self.rank)",
              "saved=torch.load(os.environ['SD_BODY_BANK'],map_location=dev,weights_only=True)", "rank=int(saved['rank'])",
              "assert saved['domains']==['math','kicad','nanocoder'] and saved['alpha']==2*rank",
              "cfg=LoRAConfig(max_loras=3,max_lora_rank=rank,max_cpu_loras=3)",
              "self.sd_body_context=PunicaWrapperGPU(8192,seqs,dev,lora_config=cfg)",
              "self.sd_body_query=PunicaWrapperGPU(query_tokens,seqs,dev,lora_config=cfg)",
              "proj=Projection([pair(n) for n in names],self.sd_body_query,query_tokens,rank)",
              "self.sd_body_context_projection=Projection(ctx,self.sd_body_context,8192,rank)", "self.sd_body_rank=rank"},
}

# Amendment A1 (2026-11-08, README section 11): the exact lines of the runtime fix (graph capture with adapters on,
# hooks-in-graph guard, oracle hook). Nothing else may differ from the fivew file.
ALLOWED_BODY_DIFF_A1 = {
    'removed': {
        'for pm in [self.sd_body_context,self.sd_body_query]:pm.update_metadata(LoRAMapping((0,),(0,),is_prefill=True),[1,2,3],3,151936)',
    },
    'added': {
        'dummy=DFlashProposer.dummy_run',
        'def adapters_on(manager,n):',
        'ids=tuple(1+i%3 for i in range(max(1,int(n))))',
        'with torch.inference_mode():',
        'manager.update_metadata(LoRAMapping(ids,ids,is_prefill=True),[1,2,3],3,151936)',
        "assert not bool(manager.token_mapping_meta.no_lora_flag_cpu.item()),'A1: Punica adapter metadata inactive'",
        'for pm in [self.sd_body_context,self.sd_body_query]:adapters_on(pm,3)',
        "if not getattr(self,'sd_body_hooks_checked',False):",
        "assert hooks_compiled(self.model) is not False,'A1: the compiled drafter graph does not contain the body LoRA hooks (stale compile cache?)'",
        'self.sd_body_hooks_checked=True',
        'def dummyrun(self,num_tokens,*a,**kw):',
        "d=getattr(self,'model',None)",
        "if d is not None and hasattr(d,'sd_body_query'):adapters_on(d.sd_body_query,min(int(num_tokens),self.max_query_tokens))",
        'return dummy(self,num_tokens,*a,**kw)',
        'DFlashProposer.dummy_run=dummyrun',
        'install_oracle()',
        'def hooks_compiled(draft):',
        '"""A1: does the drafter forward that vLLM executes contain the body hooks? True: eager forward (compile mode 0/2;',
        'the Python forward calls the patched modules) or an AOT-compiled/loaded drafter function whose source_info lists',
        "this module among its inlined sources (the record vLLM's _verify_source_unchanged checks on every AOT load; the",
        "2026-11-07 dry mapped cell failed exactly there with KeyError 'l9_body_runtime'). False: compiled without the hooks.",
        'None: undetermined (no AOT function to inspect; l9_oracle O2 decides). compilation_config.traced_files is NOT',
        'usable: VllmBackend clears it after hashing."""',
        "m=getattr(draft,'model',None)",
        "if m is None or getattr(m,'do_not_compile',True):return True",
        "fn=getattr(m,'aot_compiled_fn',None)",
        "if fn is None or not hasattr(fn,'source_info'):return None",
        "try:return 'l9_body_runtime' in {getattr(x,'module',None) for x in fn.source_info().inlined_sources}",
        'except Exception:return None',
        'def install_oracle():',
        '"""A1: extend the paper worker\'s kernel check (batch_worker.BatchWorker, unchanged file) with l9_oracle.run."""',
        'import batch_worker',
        'W=batch_worker.BatchWorker',
        "if getattr(W,'sd_l9_oracle_installed',False):return",
        'base=W.sd_kernel_check',
        'def sd_kernel_check(self):',
        'result=base(self)',
        'import l9_oracle',
        'extra=l9_oracle.run(self)',
        "return dict(result,passed=bool(result.get('passed')) and bool(extra.get('passed')),l9_oracle=extra)",
        'W.sd_kernel_check=sd_kernel_check;W.sd_l9_oracle_installed=True',
    },
}


def code_lines(path):
    """Code lines without the module docstring and comments-only lines."""
    tree = ast.parse(Path(path).read_text())
    start = tree.body[1].lineno if isinstance(tree.body[0], ast.Expr) and isinstance(tree.body[0].value, ast.Constant) else 1
    return [l.strip() for l in Path(path).read_text().splitlines()[start - 1:] if l.strip() and not l.strip().startswith('#')]


def s2_split_identity():
    out = {}
    for name, after in (('server.py', ('R', 'ROOT')), ('benchmark.py', ('R',)), ('report.py', ('R',))):
        tree, head, tail = paper_exec.split_points(C.PEAK / name, after)
        assert ast.dump(ast.Module(body=head.body + tail.body, type_ignores=[])) == ast.dump(tree), name
        out[name] = dict(statements=len(tree.body), split_after=len(head.body))
    return out


def archived_benchmark():
    with tarfile.open(C.PEAK / 'setup/clients_code.tar.gz') as t:
        return t.extractfile(ARCHIVE_MEMBER).read().decode()


class _DropGuards(ast.NodeTransformer):
    """Remove the statements guarded by the two env switches (an If on SD_WARMUP_ALL_PREFILLS, an Assert on SD_STOP_ON_COLD)."""
    dropped = []

    def generic_visit(self, node):
        super().generic_visit(node)
        for field in ('body', 'orelse', 'finalbody'):
            stmts = getattr(node, field, None)
            if isinstance(stmts, list):
                keep = []
                for st in stmts:
                    head = ast.unparse(st.test) if isinstance(st, (ast.If, ast.Assert)) else ''
                    if "os.environ.get('SD_WARMUP_ALL_PREFILLS') == '1'" == head or "os.environ.get('SD_STOP_ON_COLD') != '1'" == head:
                        self.dropped.append(head)
                    else:
                        keep.append(st)
                setattr(node, field, keep)
        return node


def s3_benchmark():
    import hashlib
    old = archived_benchmark()
    assert hashlib.sha256(old.encode()).hexdigest() == C.BENCHMARK_ARCHIVED
    new = (C.PEAK / 'benchmark.py').read_text()
    t = _DropGuards()
    t.dropped = []
    stripped = t.visit(ast.parse(new))
    assert sorted(t.dropped) == sorted(["os.environ.get('SD_STOP_ON_COLD') != '1'", "os.environ.get('SD_WARMUP_ALL_PREFILLS') == '1'"]), t.dropped
    assert ast.dump(stripped) == ast.dump(ast.parse(old)), 'benchmark.py differs from the archived client-sweep version beyond the two guards'
    diff = [l for l in difflib.unified_diff(old.splitlines(), new.splitlines(), lineterm='', n=0)
            if l[:1] in '+-' and not l.startswith(('+++', '---'))]
    assert all(l.startswith('+') for l in diff)
    return dict(archived_sha256=C.BENCHMARK_ARCHIVED, dropped_guards=t.dropped, added_lines=diff)


def s4_body_runtime():
    old, new = code_lines(C.FIVEW / 'body_runtime.py'), code_lines(HERE / 'l9_body_runtime.py')
    removed = [l for l in difflib.ndiff(old, new) if l.startswith('- ')]
    added = [l for l in difflib.ndiff(old, new) if l.startswith('+ ')]
    bad_r = [l[2:] for l in removed if l[2:] not in ALLOWED_BODY_DIFF['removed'] | ALLOWED_BODY_DIFF_A1['removed']]
    bad_a = [l[2:] for l in added if l[2:] not in ALLOWED_BODY_DIFF['added'] | ALLOWED_BODY_DIFF_A1['added']]
    assert not bad_r and not bad_a, (bad_r, bad_a)
    a1 = [l[2:] for l in removed + added if l[2:] in ALLOWED_BODY_DIFF_A1['removed'] | ALLOWED_BODY_DIFF_A1['added']]
    assert len(a1) == len(ALLOWED_BODY_DIFF_A1['removed']) + len(ALLOWED_BODY_DIFF_A1['added']), 'A1 fix incomplete'
    return dict(removed=[l[2:] for l in removed], added=[l[2:] for l in added], amendment_a1_lines=len(a1))


def s5_sitecustomize():
    ref = (C.BODY_MIX / 'setup/runtime/sitecustomize.py').read_text().replace('body_runtime', 'l9_body_runtime')
    assert (HERE / 'runtime_body/sitecustomize.py').read_text() == ref
    assert C.sha(C.FIVEW / 'setup/runtime/sitecustomize.py') == C.sha(C.BODY_MIX / 'setup/runtime/sitecustomize.py')
    return True


def s6_vllm():
    rec = C.read(HERE / 'data/reference/vllm_v028_drafter_lora_check.json')
    assert all(rec['sha256'][k] == v for k, v in C.VLLM_SOURCES.items())
    assert all(rec['matches_paper_runtime_snapshot'].values())
    assert rec['lora_mentions']['model_executor/models/qwen3_dflash.py'] == rec['lora_mentions']['v1/spec_decode/dflash.py'] == \
        rec['lora_mentions']['v1/spec_decode/llm_base_proposer.py'] == 0
    return dict(sources=len(C.VLLM_SOURCES))


def static():
    C.verify_pins()
    for rel, want in C.SETUP_FILES.items():
        assert C.sha(HERE / 'data/paper_setup' / rel) == want
    return dict(S2=s2_split_identity(), S3=s3_benchmark(), S4=s4_body_runtime(), S5=s5_sitecustomize(), S6=s6_vllm())


def runtime(copy):
    sys.path.insert(0, str(HERE))
    import audit_l9
    diffs, n = [], 0
    for receipt in sorted(Path(copy).glob('runs/*/*/cell_receipt_*.json')):
        rc = C.read(receipt)
        cell = receipt.parent
        m = next(iter(sorted(cell.glob('measurements/*.json'))), None)
        problems = []
        if m is None:
            problems.append('no measurement')
        else:
            mm = C.read(m)
            audit_l9.common_checks(mm, rc, cell.name, problems, rc['tag'], rc['clients'])
            if mm['request_file'] not in ('requests_oracle_trial0.json', 'requests_kicad_gate_l9.json'):
                problems.append('request file')
        for rel, want in C.SETUP_FILES.items():
            if C.sha(cell / 'setup' / rel) != want:
                problems.append(f'setup copy {rel}')
        diffs += [f'{cell.parent.name}/{cell.name}: {p}' for p in problems]
        n += 1
    return n, diffs


def main():
    s = static()
    print('STATIC_OK', {k: (v if k != 'S3' else v['added_lines']) for k, v in s.items() if k in ('S2', 'S3', 'S6')})
    print('S4 body-runtime lines changed vs fivew:', len(s['S4']['removed']), 'removed /', len(s['S4']['added']), 'added',
          f"(pre-registered + {s['S4']['amendment_a1_lines']} amendment-A1 lines)")
    if len(sys.argv) > 1:
        n, diffs = runtime(sys.argv[1])
        print(f'RUNTIME cells={n}', 'CONTRACTS IDENTICAL (allowed differences only)' if not diffs else 'DIFFERENCES:')
        for d in diffs:
            print('  ', d)
        return 1 if diffs else 0
    return 0


if __name__ == '__main__':
    sys.exit(main())
