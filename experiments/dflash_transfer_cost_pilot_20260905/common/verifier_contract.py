import json
from pathlib import Path
from types import SimpleNamespace
import torch
from vllm.v1.sample.rejection_sampler import rejection_sample,RejectionSampler
R=Path("/tmp/yashas.kotre/spec_decode/experiments/dflash_transfer_cost_pilot_20260905")
counts=[0,1,15,15,15,3]
# No draft, immediate rejection, full acceptance+bonus, first rejection,
# last rejection, tied logits (lowest ID wins) in one heterogeneous batch.
targets=[[],[2],list(range(15)),list(range(15)),list(range(15)),[1,1,1]]
drafts=[[],[3],list(range(15)),[9]+list(range(1,15)),list(range(14))+[22],[1,3,1]]
expected=[[30],[2],list(range(15))+[32],[0],list(range(15)),[1,1]]
flat=[t for a in targets for t in a];logits=torch.full((len(flat),40),-10.,device="cuda")
for i,t in enumerate(flat):logits[i,t]=5.
logits[-3:,2]=5.
actual=rejection_sample(torch.tensor([t for a in drafts for t in a],device="cuda"),
 counts,15,torch.tensor(counts,device="cuda",dtype=torch.int32).cumsum(0).to(torch.int32),
 None,logits,torch.arange(30,36,device="cuda",dtype=torch.int32).view(-1,1),
 SimpleNamespace(all_greedy=True,all_random=False))
observed=RejectionSampler.parse_output(actual,40)[0]
assert observed==expected,(observed,expected)
discarded=RejectionSampler.parse_output(actual,40,discard_req_indices=[1,4])[0]
assert discarded[1]==[] and discarded[4]==[]
malformed=False
try:
 rejection_sample(torch.zeros((2,2),device="cuda"),counts,15,
 torch.tensor(counts,device="cuda"),None,logits,torch.zeros((6,1),device="cuda"),
 SimpleNamespace(all_greedy=True,all_random=False))
except AssertionError:malformed=True
assert malformed
(R/"validation/verifier_contract.json").write_text(json.dumps(dict(passed=True,
 cases=["no draft bonus","immediate rejection","full acceptance bonus","first rejection",
 "last rejection","tied argmax","discarded request","malformed rank rejected"],
 expected=expected,observed=observed),indent=2))
print("VERIFIER_CONTRACT_PASS")
