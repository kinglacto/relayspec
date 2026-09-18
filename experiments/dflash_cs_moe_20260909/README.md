# Math + KiCad + CS fusion MoE with two resident target engines

This extends the completed math/KiCad/Rust experiment. The CS release is a
full INT4 checkpoint, not a loadable target LoRA. To preserve the requested
actual target, use two resident vLLM engines on each assigned L40S: one BF16
base with math/KiCad LoRAs, and one actual CS INT4 target. Each has one frozen
DFlash copy. This is explicitly **not** a shared-single-base or single-drafter
deployment. Allow one outstanding request across both engines; measure host
IPC, target selection, fusion routing/update, and generation in the same
end-to-end timer for every control. Record both engines' memory allocations.

Use the same three rank56 residual fusion experts as the old MoE architecture.
Compare fresh experts+router training against fresh router-only training over
frozen fitted experts; include fresh native and known-target direct selection controls, with bounded fresh AR and verified existing full AR token references.
Train each requested condition from its declared initialization, with the
existing final-checkpoint, three-epoch hard-token CE contract, using cached
4096 trajectories per domain. CS replaces Rust only; no pair-study repetition.
Embedding/head equality between the actual CS target and the base was checked
exactly in `validation/base_embedding_comparison.json`.

The separate-engine design is an implementation assumption following the
explicit request to test the supplied full target in MoE; it is not a user
confirmation or an assertion that this model is a loadable LoRA. Original
shared-base results are preserved separately. Run no training or final
benchmarks before bounded architecture/deployment checks pass. No subtitle,
drafter-body LoRA, or fusion-mechanism experiments are included.
