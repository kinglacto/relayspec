#!/usr/bin/env python3
"""Build data/s3_sequences.json (local, CPU): the Qwen3-8B outputs of T1o's native pass-0 evaluations on the four T1
confirmation cohorts (MATH, GSM8K, LiveCodeBench, UltraFeedback chat; 128 prompts each), from an rsync copy of T1o's
node08 evaluations/ directory (+ node09 GSM8K records).

Per task the native, timing-pass-0, non-preflight records are listed; the one with the smallest evaluation key is used and
its token-level agreement with the other native pass-0 record(s) is recorded. full_ids = input_ids + output_ids,
prompt_length = len(input_ids). Writes data/s3_sequences.json and data/s3_sequences_receipt.json (sha256, sources).

  build_s3_sequences.py <t1o evaluations dir>
"""
import hashlib
import json
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
TASKS = ('math', 'gsm', 'code', 'chat')


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    src = Path(sys.argv[1])
    found = {t: [] for t in TASKS}
    for f in sorted(src.glob('*/part0.json')):
        d = json.loads(f.read_text())
        c = d['contract']
        task = c['case']['eval'].split('/')[-1].replace('_confirmation.json', '')
        if (c.get('method') == 'native' and c.get('timing_pass') == 0 and not d.get('preflight') and task in TASKS
                and 'qwen/' in c['case']['eval'] and d.get('complete') and len(d['rows']) == 128):
            found[task].append((f.parent.name, f, d))
    out, receipt = dict(tasks={}), dict(sources={})
    for task in TASKS:
        assert found[task], task
        found[task].sort(key=lambda t: t[0])
        key, f, d = found[task][0]
        rows = []
        for r in d['rows']:
            ids_in, ids_out = r['input_ids'], r['output_ids']
            assert isinstance(ids_in, list) and isinstance(ids_out, list) and len(ids_out) >= 2
            rows.append(dict(id=r['id'], full_ids=ids_in + ids_out, prompt_length=len(ids_in),
                             finish_reason=r.get('finish_reason')))
        agree = []
        for k2, f2, d2 in found[task][1:]:
            same = sum(a['output_ids'] == b['output_ids'] for a, b in zip(d['rows'], d2['rows']))
            agree.append(dict(key=k2, identical_outputs=same, of=len(d['rows'])))
        out['tasks'][task] = rows
        receipt['sources'][task] = dict(key=key, file_sha256=sha(f), eval=d['contract']['case']['eval'],
                                        sequences=len(rows), tokens=sum(len(r['full_ids']) for r in rows),
                                        other_native_pass0=agree)
    dest = PKG / 'data/s3_sequences.json'
    dest.write_text(json.dumps(out) + '\n')
    receipt['sha256'] = sha(dest)
    (PKG / 'data/s3_sequences_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
