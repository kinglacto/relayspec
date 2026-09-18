"""Readable descriptive geometry; keeps measurement definitions and limits explicit."""
import csv,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def main():
    source=ROOT/'results/node08/dflash_mse100_20260914/geometry/selected8k/summary.json'
    d=json.loads(source.read_text());assert d['complete'] and not d['preflight']
    assert len(d['training_records'])==64 and set(d['losses'])=={'mse','auf','decay7'}
    lines=['# Selected T1 mapper geometry','',
           'These probes describe three five-map checkpoints trained on 8,192 examples for three epochs: MSE50 (LR 1e-3), AUF and decay CE (both LR 1e-4). They are not a learning-rate-controlled loss-only comparison. They use the same initial maps and frozen fusion weights.', '',
           f"The probe uses {len(d['training_records'])} training records and {d['positions']:,} sampled positions: 2,994 prompt and 4,096 response positions. For each record, it samples up to 64 positions from each segment of the existing 50%-coverage cache. These are training-distribution measurements, not held-out generalization estimates.", '',
           'Let $h_i$ be an 8B hidden vector, $y_i$ the paired 4B hidden vector, $W_i$ its trained map, and $W_{0,i}$ its initial map. Let $F_i$ be the block of the frozen fusion matrix that consumes mapped layer $i$. Layer numbers below identify the five mapper slots (0–4).', '',
           '$$\n\\widehat y_i=W_i h_i,\\qquad \\Delta W_i=W_i-W_{0,i},\\qquad c_i=F_i\\Delta W_i h_i.\n$$', '',
           'The feature error is the token average of $\\|\\widehat y_i-y_i\\|_2^2/\\max(\\|y_i\\|_2^2,10^{-6})$. Cosine is also averaged per token. Each segment is pooled over its sampled positions; examples with more sampled positions contribute more observations.', '',
           'For context error, concatenate all five mapped vectors, apply frozen fusion and its original RMSNorm, and compare with the corresponding fused/RMS-normalized 4B vectors using the same normalized squared-error formula.', '',
           '| Objective | Prompt context error | Response context error |', '|---|---:|---:|']
    for loss,x in d['losses'].items():lines.append(f"| {loss} | {x['segments']['prompt']['relative_context_mse']:.6f} | {x['segments']['response']['relative_context_mse']:.6f} |")
    lines+=['', 'Lower reconstruction error means closer agreement with the 4B representations. AUF/decay optimize token prediction, so their higher reconstruction error is not itself proof of a decoding defect. Decoding results are measured separately.', '',
            '| Objective | Layer | Segment | Feature error | Source cosine |', '|---|---:|---|---:|---:|']
    features=[];energies=[]
    for loss,x in d['losses'].items():
        for layer in x['layers']:
            for segment,z in layer['segments'].items():
                lines.append(f"| {loss} | {layer['layer']} | {segment} | {z['relative_feature_mse']:.6f} | {z['source_cosine']:.6f} |")
                features.append(dict(objective=loss,layer=layer['layer'],segment=segment,positions=z['positions'],relative_feature_mse=z['relative_feature_mse'],source_cosine=z['source_cosine']))
            for kind in ['W_matrix_energy','delta_matrix_energy','fused_delta_matrix_energy']:
                for k,v in layer[kind].items():energies.append(dict(objective=loss,layer=layer['layer'],measurement=kind,segment='not applicable',rank=int(k),retained_fraction=v))
            for segment,z in layer['segments'].items():
                for k,v in z['activation_correction_energy'].items():energies.append(dict(objective=loss,layer=layer['layer'],measurement='activation_correction_energy',segment=segment,rank=int(k),retained_fraction=v))
    lines+=['', 'Energy retained in $k$ directions means the sum of the largest $k$ squared singular values divided by the sum of all squared singular values. Matrix energy describes weights. Activation energy instead describes the actual vectors $c_i$ on sampled inputs, after each layer’s fusion block.', '',
            'The activation vectors are **not mean-centered**. Their energy includes any constant component; this is not a covariance-only or variance-explained statistic. Directions are fitted separately for each layer and segment. High activation energy at rank two does not say that rank-two truncation of the weight matrix preserves it.', '',
            '| Objective | Layer | Top-2 map-update energy | Top-2 fused-update energy | Top-2 prompt correction energy | Top-2 response correction energy |', '|---|---:|---:|---:|---:|---:|']
    for loss,x in d['losses'].items():
        for z in x['layers']:
            vals=[z['delta_matrix_energy']['2'],z['fused_delta_matrix_energy']['2'],z['segments']['prompt']['activation_correction_energy']['2'],z['segments']['response']['activation_correction_energy']['2']]
            lines.append('| '+loss+' | '+str(z['layer'])+' | '+' | '.join(f'{100*v:.2f}%' for v in vals)+' |')
    lines+=['', 'The complete rank-1/2/32/128 values, including the full-map spectrum, are in `geometry_energy.csv`. Feature measurements are in `geometry_features.csv`.', '',
            'These measurements alone establish neither a speedup nor a safe compression rank. Full intervention evaluations are recorded in `probes.md`, with latency, throughput, acceptance, and output agreement against matching controls.']
    out=ROOT/'results';(out/'geometry.md').write_text('\n'.join(lines)+'\n')
    for name,rows in [('geometry_energy.csv',energies),('geometry_features.csv',features)]:
        with (out/name).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    assert len(energies)==300 and len(features)==30
    print('Geometry report: 30 feature rows, 300 energy rows; no inferred decoding claims')
if __name__=='__main__':main()
