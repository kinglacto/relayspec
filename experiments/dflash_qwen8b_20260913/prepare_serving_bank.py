"""Build the frozen two-domain bank from the exact standalone mapper exports."""
from pathlib import Path
import hashlib, json, torch
from safetensors import safe_open

R = Path(__file__).resolve().parent
root = R.parents[1]
domains = ['math', 'codealpaca']
weights, provenance = [], {}
def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

for domain in domains:
    summary = R / f'modules/{domain}/maps_full/summary.json'
    data = json.loads(summary.read_text())
    assert data['optimizer_steps'] == 512 and data['processed_examples'] == 4096
    assert data['trainable_parameters'] == 83_886_080
    path = R / f'exports/{domain}/maps_full/model.safetensors'
    with safe_open(path, framework='pt', device='cpu') as f:
        weight = f.get_tensor('fc.weight')
    assert weight.shape == (4096, 20480) and torch.isfinite(weight).all()
    weights.append(weight)
    provenance[domain] = dict(export=str(path.relative_to(root)), sha256=sha(path),
        summary=str(summary.relative_to(root)), summary_sha256=sha(summary),
        training_seconds=data['training_seconds'], training_gpu_hours=data['training_gpu_hours'])

dest = R / 'router/serving'
dest.mkdir(parents=True, exist_ok=True)
bank = dest / 'qwen8b_bank.pt'
torch.save(dict(architecture='five-W', domains=domains, weights=torch.stack(weights)), bank)
(dest / 'bank_provenance.json').write_text(json.dumps(dict(domains=provenance,
    bank_sha256=sha(bank), recipe='4096 unique examples/domain, one epoch, 32 anchors, AUF; exact exported fc weights'), indent=2))
