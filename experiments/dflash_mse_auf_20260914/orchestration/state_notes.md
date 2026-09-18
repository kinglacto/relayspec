# Continuation state

- Training job34021: node08,2GPUs,14 unambiguous fits,7h bound. First fit (MSE50/4k → unseen4k AUF) finished all3epochs. Second unseen8k fit is training. Four parent warm-start gates passed in completedjob34019 (105s,charged4GPUminutes).
- Evaljob34024: node09,4GPUs,10h bound. ControllerPID2516952 on login runs `orchestration/controller.py`, holds its own lock; status/childlogs under `/home/yashas.kotre/spec_decode/mse_auf_control`. Only this family's jobs are authorized here.
- Three first-fit epoch gates and second-fit epoch1 gate manually released. Fullfirstepoch allfourtasks now running. Gates check all12 representative outputs against saved native references, freshAR references against savedAR, and individually trace bothAR differences. Math token54/chat token25 trace exactAR ties; speculative output equals traced targetargmax. Never claim all128 AR token equality. Full native comparisons still must be checked percohort.
- Controller transfers only completed epochexports andsummary from ownnode08 project toownnode09. It schedules short gates, then diagnoses all disagreements. New ready receipts must be manually audited before release; do not auto-mark manual_audit. `study.py`/`train.py`/`evaluate.py` are frozen by live run hashes. Do not edit those while running. Orchestration scripts are separate.
- Two 4k-parent/8k-seen fits await the user's explicit repeat-vs-mixed answer. Both seen/unseen remain thegoal. The other14 fitstotal42epochcheckpoints/168taskcohorts are scheduled. Final full scope would16fits/48checkpoints/192cohorts.
- Ledger has14GPUh reserved for34021 and40 for34024. Used528.299578GPUh; unreservedremaining17.700422. Reconcile exactsacct atcompletion; do not doublecharge34019. Cancel/release evaluationallocation when its queue isdone; currentcontroller itself doesnot yet auto-cancel allocation. Release idleGPUs promptly.
- ParentMSE time must be reported separately and included incumulative MSE+AUF cost. Alltablesnative-speedupdescending withincohort. Preserveepoch1/2/3 ratherthanselectdev. P1/P2 assessment and recommendation remain required atfinish.

## Latest update: all sixteen data cells defined and scheduled

“Seen” is resolved from the original user option (first4k/8k **overlapping** records), not from repetition. Thus both4k-parent/8k-AUF cells have4k overlap+4knew. The optional clarification is no longer a blocker; original conversation supplies the intended definition. All sixteen cells' exact unique counts, overlap counts and feature presence are audited in validation/all_splits.json. Mixed-prefix fits are queued asjob34026,2GPUs,node08,2h maximum,afterok34021. They are declared as50%overlap in the report. Job34021 still runs theoriginal14fitsunchanged. Evaluationcontroller seesall16andwillprocessall48epochcheckpoints/192cohorts.

Ledger now additionallyreserves4GPUh for34026; remainingunreserved13.700422GPUh. Job34024 remains4GPUs,job34021 remains2GPUs,34026cannotstartuntil34021ends. Lastfullreport had11completecohorts,allnative-exact128/128; earliestfirstfit epoch3 GSM1.0425×,accept6.5104;MATH0.9818×,accept7.7689;Code0.6915×,accept4.0563. No early-stop decision isauthorized.

## Additional evaluation worker — authoritative current routing

Job34029 is running1GPU onnode08, coordinatorPID2551557, controlroot `/home/yashas.kotre/spec_decode/mse_auf_control_node08`. It exclusively handles MSE100 parents4k/8k → unseen4k AUF (both fits/all3epochs/all4tasks). This is24cohorts. It auto-releases its allocation when all24full outputs are complete. Mainnode09 controller2516952/job34024 exclusively handlesother14fits/168cohorts. CurrentactiveGPUcount7; pending34026 replacesmaintrain2GPUs after34021anddoesnotincreasepeak.

**Do not copy the full local manifest over node09's runtime manifest.json.** That runtimefile is the14-fit evaluationqueue; its16-fit predecessor is preserved in orchestration/study_manifest_full_before_sharding.json. Localrootmanifest remainsfull16, and queue_node08.json/queue_node09.json identifythedisjointassignment. Noexperimentrecipewaschanged. Both queues were checked for zero prior step launches before moving thetwo branches. Keep syncing both nodes' measurements/validation/validation_eval tolocal; filenamesare disjoint. Trainingruns/metadata stillonlycomefromnode08. Write reviewed checkpoint receipts tobothnodes asappropriate.

Budget:34029reserved7GPUh. Currenttotalreserved65GPUh,used528.299578,remainingunreserved6.700422. Reconcilealljobswithsacctandreleaseunusedreservations promptly. Fullreportstillrequires192cohorts,all48epochs,all16fits,andP1/P2assessment/recommendation. Cachedsource16kpromptaudit alsofoundnoexactduplicatesandnoexactevalpromptoverlap.

## User stop, 14 September 2026

All four jobs 34021/34024/34026/34029 cancelled; controllers 2516952/2551557 terminated and absence verified. No replacement job launched. All 35 complete cohorts and five interrupted cohorts synchronized; full results inserted into root phase2_results.md. Both seen/unseen sweep and proposed 8k-only continuation stopped by latest instruction.

## Priority relaunch

User authorized four MSE50 8k-parent fits with AUF4k/8k seen/unseen, epoch3 evaluation ONLY. Jobs34035 training4GPU node08;34036 evaluation4GPU node09. New priority_controller.py uses priority_queue.json and a fresh control directory; no old controller restarted. Two unseen fits are reused. Total peak8GPU, reservation20GPUh.

Resource correction: node08 has1GPU allocated elsewhere; job34035 four-GPU request could not start until estimated17:54. Cancelled it before allocation (0cost), submitted34037 two-GPU sequential seen fits for immediate start. Eval34036 remains4GPU. Active6GPU; reservation16GPUh. Priority controller PID2585440.
