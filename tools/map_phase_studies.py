"""Link reported studies to preserved code/evidence; never launches experiments."""
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'maintenance/repository_cleanup_20260918'
# Aliases resolve report names that do not spell out their dated backing family.
ALIASES={
 'lora_objective':['dflash_lora_objective_20260907'],
 'lora_pilot':['dflash_lora_pilot_20260906'],
 'lora_rank':['dflash_lora_rank_20260907'],
 'lora_decisive_controls':['dflash_lora_decisive_20260907'],
 'auf_domains':['dflash_auf_domains_20260910'],
 'kicad_auf_data_scale':['dflash_kicad_auf_data_scale_20260910'],
 'auf_mapper_probes':['dflash_auf_followup_20260911'],
 'auf_mixture':['dflash_auf_serving_20260911'],
 'auf_target_router':['dflash_auf_serving_20260911'],
 'body_decay':['dflash_body_decay_20260911'],
 'joint_auf':['dflash_joint_auf_20260911'],
 'nanocoder_sampled_auf':['dflash_nanocoder_sampled_auf_20260911'],
 'pooled_mixture':['dflash_pooled_auf_20260911'],
 'pooled_target_router':['dflash_pooled_auf_20260911'],
 'decay32':['dflash_decay32_20260912','dflash_transformers_20260912'],
 'jointw32':['dflash_jointw32_20260912','dflash_transformers_20260912'],
 'eagle3':['dflash_ready_20260913'],
 'optimized_baselines':['dflash_ready_20260913'],
}


def main():
    coverage=json.loads((OUT/'coverage.json').read_text())['studies']
    rows=[]
    for line in (ROOT/'paper/data/history/scope_audit.md').read_text().splitlines():
        cells=[c.strip() for c in line.strip('|').split('|')]
        if len(cells)<3 or cells[1]!='Included':
            continue
        report=ROOT/'experiment_logs'/cells[0]
        text=report.read_text()
        families=set(re.findall(r'experiments/([A-Za-z0-9_]+)',text))
        for suffix,values in ALIASES.items():
            if report.stem.endswith('_'+suffix):
                families.update(values)
        # The live five-map runs store outputs in ready, not the probe-code family.
        if report.stem.endswith('_fivew_mechanism'):
            families.add('dflash_ready_20260913')
        assert families,(report,'unmapped')
        rows.append({'phase':'1','study':report.stem,'report':str(report.relative_to(ROOT)),
                     'families':sorted(families)})
    assert len(rows)==41
    extras=[
      ('1','MLP and initial EAGLE extension','new_phase1.md',['phase1_extensions_20260916']),
      ('1','EAGLE AUF extension','eagle_auf_results.md',['phase1_eagle_auf_20260916']),
      ('1 and 2','Small-data scaling','small_scaling.md',['dflash_small_scaling_20260916']),
      ('1','KiCad ERC evaluation','directory_structure.md',['kicad_erc_accuracy_20260918','dflash_transformers_20260912']),
      ('1','KiCad precision and token-cap comparisons','directory_structure.md',['dflash_transformers_20260912']),
      ('2','Original cross-size study','experiment_logs/dflash_cross_size.md',['dflash_cross_size','dflash_ablation_20260906_r2','dflash_transfer_cost_pilot_20260905','dflash_rollout_length_20260905']),
      ('2','Initial transfer/loss/architecture study','phase2_results.md',['dflash_phase2_20260913','dflash_mse100_20260914']),
      ('1 and 2','50% and 100% MSE controls','phase2_results.md',['dflash_mse50_20260914','dflash_mse100_20260914']),
      ('2','25% MSE scaling extension','phase2_results.md',['dflash_mse25_20260914','dflash_mse100_20260914']),
      ('2','MSE followed by AUF','phase2_results.md',['dflash_mse_auf_20260914']),
      ('2','Loss and geometry probes','phase2_probe.md',['dflash_mse100_20260914','dflash_phase2_remaining_20260915']),
      ('2','Identity-initialization controls','phase2_probe.md',['dflash_identity_20260915','dflash_phase2_20260913']),
      ('2','Selected T1–T4 recipe and standalone tests','phase2_results.md',['dflash_phase2_final_20260915','dflash_mse50_20260914','dflash_mse100_20260914']),
      ('2','Optimized concurrent serving','phase2_results.md',['dflash_phase2_optimized_20260915']),
      ('2','Standalone AR completion','phase2_results.md',['dflash_ar_completion_20260915']),
      ('2','Concurrent AR completion','phase2_results.md',['dflash_ar_completion_20260915','dflash_phase2_optimized_20260915']),
      ('2','MLP and three-map EAGLE','new_phase2.md',['dflash_extensions_20260916']),
    ]
    for phase,label,report,families in extras:
        rows.append({'phase':phase,'study':label,'report':report,'families':families})
    problems=[]
    for row in rows:
        row['code_files']=[];row['evidence_files']=[];row['nodes']=[]
        for family in row['families']:
            if family not in coverage:
                problems.append([row['study'],'missing family',family]);continue
            item=coverage[family]
            row['code_files'].extend(item['code'])
            row['evidence_files'].extend(item['local_evidence'])
            row['nodes'].extend(item['remote_nodes'])
        row['nodes']=sorted(set(row['nodes']))
        if not row['code_files']:problems.append([row['study'],'no local code'])
        if not row['evidence_files']:problems.append([row['study'],'no local evidence'])
    (OUT/'study_provenance.json').write_text(json.dumps({'studies':rows,'unresolved':problems},indent=2)+'\n')
    lines=['# Phase 1 and Phase 2 study-to-code map','',
           'This maps all 41 reports selected by the Phase 1 paper scope audit, plus later extensions and Phase 2 study groups. '
           'A study group can include many fits or evaluations; these are not experiment-count totals. '
           'Local evidence includes saved results, per-request outputs, manifests and fit summaries. '
           'Presence does not certify full remote training-cache coverage, nor does it validate every scientific claim.', '',
           'Exact source and evidence filenames are in `study_provenance.json`; remote metadata and checkpoint locations are in `remote_inventory.json`. '
           'Existing pinned snapshots and later revisions are both retained. Large model/feature files were not duplicated merely to make them local.', '',
           '| Phase | Study/report | Implementation and artifact families | Local code / evidence files | Remote nodes |',
           '|---|---|---|---:|---|']
    for row in rows:
        refs='<br>'.join(f'[{f}](../../experiments/{f}/)' for f in row['families'])
        lines.append(f'| {row["phase"]} | [{row["study"]}](../../{row["report"]}) | {refs} | '+
                     f'{len(row["code_files"])} / {len(row["evidence_files"])} | '+', '.join(row['nodes'])+' |')
    lines+=['','## Scope limits','',
            '- This is artifact preservation, not a new evaluation. Scientific values and paper contents were not changed.',
            '- Node12 has read errors. Its raw tensor completeness remains unverified; no node12 artifacts were deleted.',
            '- Helper families may write into another dated family (for example, 25% scaling and live five-map probes). Both are listed together.',
            '- Historical LoRA worker audit hooks changed after its pinned snapshot. The snapshot and all pinned measurement hashes remain valid; the later worker revision is preserved separately.',
            '- Never regenerate a pinned manifest merely to hide a source/hash mismatch.']
    if problems:
        lines+=['','## Unresolved map entries','',*[f'- `{p}`' for p in problems]]
    (OUT/'study_provenance.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'study_groups':len(rows),'unresolved':problems}))


if __name__=='__main__':
    main()
