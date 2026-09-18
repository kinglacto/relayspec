# Active GPU policy — 2026-09-12

User authorizes up to **8 simultaneous GPUs total across assistant-launched work**, repo-wide. This supersedes older2/4GPU instructions below; independent user jobs are excluded. Scheduler availability may be lower. Current work is GSM8K Transformers AR/native only on node09.

# Turing: agent usage guide

## Handoff prompt

> Read and follow the supplied `usage_guide.md` before doing anything on
> Turing. It contains the SSH, GPU, budget, staging, and reporting constraints.
> Treat those constraints as hard requirements unless the user explicitly
> changes them in this chat.

## Access

- SSH access is already configured. Do not ask the user to set it up or change
  their credentials.
- Read the login name from the supplied `username` file; do not guess or print
  it. Run this from the directory that contains that file:

  ```bash
  TURING_USER=$(tr -d '\r\n' < username)
  ssh "$TURING_USER@turing.iiit.ac.in"
  ```

- Use the documented host `turing.iiit.ac.in` (not an alternate hostname).
- The full cluster reference is the supplied `turing_guide.md`.
- Never bulk-copy a remote home directory to the local machine. Fetch only
  files the user asks for or artifacts needed to report the requested result.

## GPU policy

- **Active user override (2026-09-05): at most 2 GPUs total may be allocated
  concurrently across all jobs and activities launched by this assistant.** This is
  an assistant-submission aggregate cap, not a per-job cap, and applies to training,
  inference, evaluation, feature capture, and validation. Before submission,
  check recorded assistant-launched allocations and reservations and constrain pending-job dependencies so no
  combination can run with more than 2 GPUs allocated.
- Independently user-launched jobs are excluded. Identify assistant jobs by
  recorded Slurm job IDs, including pending reservations. Do not enforce this
  gate with account-wide GPU totals. Preserve historical submitted scripts;
  apply this corrected check in every future launcher.
- This override remains active until the user explicitly revokes it. Only
  then does the previous **4-GPU total cap** return. A new task, elapsed time,
  or an older script does not revoke it. This overrides older plans, scripts,
  examples, and cluster allowances.
- Any available GPU type or node may be used by default. A user instruction
  for the active task can restrict particular GPU types or nodes and overrides
  this default.
- Multiple GPUs may be used when they materially improve turnaround, but their
  combined GPU-hours still count against that method's budget.
- Confirm node/GPU availability with Slurm before scheduling. Never run model
  training on the login node.

## User-controlled GPU budget (hard rule)

The user—not the agent and not the cluster account—allocates GPU-hours. The
single authoritative budget for all L2 Turing work is the root
`turing_budget.json`. Its `approved`, `used`, active reservations, and
`remaining` fields cover GPU work across methods.

For every GPU job:

1. Read root `turing_budget.json` and the active user authorization.
2. Before submission, reserve `number of GPUs × enforced maximum runtime`.
   Do not submit if that would exceed the method's unreserved approved balance.
3. Within already approved and reserved budget, the agent may submit normal
   in-scope jobs without asking again.
4. If more GPU-hours are needed, stop and obtain the user's explicit approval
   in GPU-hours before submitting anything additional.
5. After completion, use `sacct` to record actual elapsed time and GPU count;
   release unused reservation. Charge conservatively in whole GPU-minutes.
   Record successful, failed, and cancelled GPU jobs alike.

The Turing account's monthly allocation is separate from this user approval.
It can be inspected with `sshare`/`sreport` when relevant, but apparent account
headroom never authorizes spending beyond the method ledger.

## Staging and execution

- A full Turing home directory may be space-constrained. That is not a reason
  to abandon GPU work: stage code, data, environments, and models to the
  allocated compute node's local scratch area instead. Check the allocated
  location and free space first; node-local scratch is not necessarily visible
  from another node.
- Use Slurm for all GPU work. Use `sbatch` by default so work is detached and
  persistent; use foreground `srun` only for a deliberately short diagnostic
  whose loss is acceptable. Give every run a finite, enforced internal
  `timeout`; do not rely solely on scheduler defaults.
- Before creating a new run, avoid overwriting an existing output directory.
  Save the job ID, command/configuration, logs, metrics, and enough metadata to
  reproduce the result.
- Check `squeue` while a job is active and `sacct` after it ends. Do not claim
  an experiment ran until it has actually been submitted and has a job ID.

## Persistence and recovery (required for every run)

- Design work to survive a dropped terminal, interrupted SSH command, agent
  handoff, or context loss. Submit a self-contained Slurm batch job and let
  Slurm own its lifetime; do not make the experiment depend on a foreground
  local SSH or `srun` connection remaining open.
- Before submission, create a unique remote run directory containing the
  immutable job script, resolved configuration, code/data version or hashes,
  reservation record, and log destination. Stage and verify all required
  inputs before the detached submission.
- Write a small run-state record with the Slurm job ID, intended output
  directory, checkpoint location, and status. Update it at meaningful
  milestones. A future agent must inspect this record plus `squeue`/`sacct`
  before doing anything, and must never submit a duplicate or cancel a live
  job merely because the previous agent disappeared.
- Training jobs must save resumable checkpoints regularly, including model,
  optimizer/scheduler, random-state, and stream position. A restart must
  resume from the latest complete checkpoint rather than overwrite outputs or
  replay already consumed data.
- Handle scheduler time limits and termination signals by saving a checkpoint
  and exiting cleanly when practical. Keep final-test evaluation separately
  marked so it is not silently repeated after a recovery.

## Communication and reporting

- Before a submission, state the exact reservation, GPU type/count, node rule,
  and purpose. While it runs, report concrete status (job ID and progress), not
  "ready" or a hypothetical plan.
- Report failures plainly, including whether training or final evaluation was
  reached. Do not relabel a failed/fork-only run as an end-to-end result.
- Reconcile the ledger before declaring the work complete. Include actual GPU
  usage and remaining approved GPU-hours in the handoff.
