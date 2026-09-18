"""Publish the audited optimized summary into the result Markdown."""
import json
from pathlib import Path
R=Path(__file__).resolve().parent;root=R.parents[1];d=json.load(open(R/'data/optimized_serving.json'))
def table(headers,rows):return '\n| '+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |\n'+'\n'.join('| '+' | '.join(str(v) for v in r)+' |' for r in rows)+'\n'
def f(x):return '—' if x is None else f'{x:.4f}'
s='## Optimized vLLM concurrency — complete, 15 September 2026\n\n'
s+='**52/52 complete cells; 6,656 requests.** Same selected five-map 16,384-example, 25% prompt+response MSE, three epochs, LR0.001 checkpoints. T1: 1/8/16/32 clients; T2–T4: 16 clients; 128 prompts per cell, response cap2,048, one L40S per engine. BF16, FlashAttention, 15 draft proposals, compilation mode3, automatic scheduling, capacity32, batch budget32,768, memory fraction0.8. Prefix caching is reset before each cell. T1–T3 use V1; T4 uses its V2 tokenizer bridge. vLLM0.28.0+cu129 / PyTorch2.13.0+cu129 / Transformers5.16.1.\n\n'
s+='Aggregate TPS = returned tokens / workload wall time including drain. Acceptance = 1 + accepted draft tokens / verification steps. Every retained cell has zero observed JIT events. Native/mapped inputs agree; output sequences can differ, and their equality counts are reported. These are throughput ratios, not certified equal-output latency savings. No full concurrent AR arm was run; T3 has no native drafter.\n'
cr=sorted(d['comparisons'],key=lambda r:(r['pair'],r['task'],-(r['ratio'] or 0)))
s+=table(['Pair','Task','Clients','Native TPS','Mapped TPS','Mapped/native','Native acceptance','Mapped acceptance','Exact outputs /128'],[[r['pair'],r['task'],r['clients']]+[f(r[k]) for k in ['native_tps','mapped_tps','ratio','native_acceptance','mapped_acceptance']]+[r['exact'] if r['exact'] is not None else '—'] for r in cr])
s+='\n### Optimized serving latency\n\nTimes are seconds. Request latency begins after client-slot acquisition; TTFT/TPOT are request means. P50/P95 use linear interpolation.\n'
s+=table(['Pair','Task','Clients','Arm','Mean latency','P50','P95','Mean TTFT','Mean TPOT'],[[r['pair'],r['task'],r['clients'],r['method']]+[f(r[k]) for k in ['mean_latency','p50','p95','ttft','tpot']] for r in d['cells']])
s+='\n### Optimized serving output and memory accounting\n\nMemory is the post-cell allocated/reserved worker snapshot in GiB, not peak memory.\n'
s+=table(['Pair','Task','Clients','Arm','Output tokens','Wall seconds','Accepted draft tokens','Verification steps','Allocated GiB','Reserved GiB'],[[r['pair'],r['task'],r['clients'],r['method'],r['tokens'],f(r['seconds']),r['accepted'],r['steps'],f(r['allocated_gib']),f(r['reserved_gib'])] for r in d['cells']])
s+='\n### Optimized acceptance survival\n\nL counts accepted draft tokens without the verifier bonus. All15 position probabilities are preserved in `paper/phase2/data/optimized_serving.json`.\n'
s+=table(['Pair','Task','Clients','Arm','P(L≥1)','P(L≥4)','P(L≥8)','P(L≥12)','P(L≥15)'],[[r['pair'],r['task'],r['clients'],r['method']]+[f(r['survival'][i-1]) for i in [1,4,8,12,15]] for r in d['cells']])
p=root/'phase2_results.md';old=p.read_text();begin='<!-- OPTIMIZED_SERVING_BEGIN -->';end='<!-- OPTIMIZED_SERVING_END -->'
block=begin+'\n'+s+'\n'+end+'\n'
if begin in old:old=old[:old.index(begin)]+block+old[old.index(end)+len(end):]
else:
 old=old.replace('# Phase 2 — results at the user-requested stop, 14 September 2026','# Phase 2 — complete results')
 at=old.index('\n')+1;old=old[:at]+'\n**Current selected recipe:** five maps, 16,384 examples, 25% prompt+response MSE, three epochs, LR0.001. Optimized concurrency is complete; the historical studies below retain their own recipes.\n\n'+block+'\n## Historical study status — 14 September 2026\n'+old[at:]
 old=old.replace('**Selected five-map recipe:** MSE50','**Earlier selected five-map recipe (superseded):** MSE50')
p.write_text(old)
