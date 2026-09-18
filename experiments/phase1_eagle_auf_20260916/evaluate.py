"""Reuse the exact prior active-LoRA EAGLE evaluator, changing export/output paths only."""
from pathlib import Path
original=Path(__file__).resolve().parents[1]/'phase1_extensions_20260916/evaluate.py';E=Path(__file__).resolve().parent
source=original.read_text().replace("export=HERE/'eagle'/('validation_fits' if a.preflight else '')/'exports'/d", "export=NEW_E/('gate' if a.preflight else 'runs')/d/'export'")
source=source.replace("dest=HERE/('validation_eval'", "dest=NEW_E/('validation_eval'")
source=source.replace("gate=read(HERE/'validation'/f'{d}_{a.kind}_eval.json')", "gate=read(NEW_E/'validation'/f'{d}.json')")
source=source.replace('for r in warm:generate(r,64)', '\nif a.preflight:\n import eagle.model.ea_model as ea_upstream\n original_posterior=ea_upstream.evaluate_posterior\n posterior_audit=[]\n def checked_posterior(logits,candidates,processor):\n  best,n,sample=original_posterior(logits,candidates,processor)\n  bi=int(best);count=int(n)\n  assert torch.equal(candidates[bi,1:count+1],logits[bi,:count].argmax(-1))\n  posterior_audit.append(dict(accepted=count,verified=True))\n  return best,n,sample\n ea_upstream.evaluate_posterior=checked_posterior\n'+'\nfor r in warm:generate(r,64)')
source += "\nif a.preflight:\n (NEW_E/'validation_eval'/f'{d}_posterior_audit.json').write_text(json.dumps(dict(passed=True,steps=len(posterior_audit),all_accepted_tokens_match_live_target_argmax=True)))\n"
evaluation_globals={'__name__':'__main__','__file__':str(original),'NEW_E':E}
exec(compile(source,str(original),'exec'),evaluation_globals)
