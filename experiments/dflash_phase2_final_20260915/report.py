from contract import *
import argparse
p=argparse.ArgumentParser();p.add_argument('--pair',required=True);a=p.parse_args();d=read(run(a.pair)/'results.json')
lines=['# '+a.pair+' concurrent serving','','Only rows passing complete matched-AR output and timing checks receive ratios. Missing comparisons remain blank.','', '| Task | Clients | Method | Aggregate TPS | × AR | × native | Mean request TPS | Latency p50 / p95 (s) | TTFT p50 (s) | TPOT p50 (s/token) | Acceptance proxy | Exact AR |','|---|---|---|---|---|---|---|---|---|---|---|---|']
def f(x):return '—' if x is None else f'{x:.4f}'
for r in sorted(d['rows'],key=lambda r:(r['task'],r['clients'],-r['aggregate_tps'])):
 lines.append('| '+' | '.join([r['task'],str(r['clients']),r['method'],f(r['aggregate_tps']),f(r['vs_ar']),f(r['vs_native']),f(r['mean_request_tps']),f(r['latency_p50'])+' / '+f(r['latency_p95']),f(r['ttft_p50']),f(r['tpot_p50']),f(r['acceptance_proxy']),str(r['exact'])])+ ' |')
(run(a.pair)/'results.md').write_text('\n'.join(lines)+'\n')
