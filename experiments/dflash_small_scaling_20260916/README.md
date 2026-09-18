# Small-data extension of canonical Phase1/Phase2 sweeps

Authorized sizes: 16, 128, 512, 1,024, 2,048. Twenty fits, 35 full 128-prompt evaluation cohorts. No EAGLE, MLP, body LoRA, alternative loss or extra control fits.

Phase1: independent five identity-initialized square maps, AUF32, one epoch, LR1e-4, global batch8, frozen DFlash. Three LoRAs. Reuse exact prefix subsets of the existing 4,096-example scaling manifests and their saved features, preserving response cap4,096. Original train/model/objectives code is copied from dflash_auf_scaling_20260912 with paths relocated only. Existing Transformers benchmark is wrapped for checkpoint/output paths; evaluation caps2,048/8,192/2,048, greedy BF16 on L40S.

Phase2 T1: five Xavier rectangular maps, normalized layer+context MSE,25% prompt+response sample from original cache,three epochs,LR1e-3,globalbatch8. Original dflash_mse25 trainer with only manifest/output relocation. Four existing Transformers128-prompt tasks,cap2,048. Reuse original config,preprocessing,sampling and frozen assets.

Both: final checkpoint,seed42,existing AdamW/schedule/clip. No new rollouts or capture. Nested unique subsets, no forced monotonic trend. Phase1 optimizer updates2/16/64/128/256; Phase2 updates6/48/192/384/768. The old relative warmup/cosine schedule is retained, including its behavior at tiny budgets. These curves vary optimization work together with sample count; they do not isolate data-only scaling. One seed, no statistical scaling-law claim.

Four two-GPU lanes; each fit followed by two evaluation workers, keeping total allocation at eight. The n16 fits are the preliminary checks and their final exports are reused for full evaluation. Scaling requires manual validation receipts. Existing native/AR controls reused. Preserve all raw request outputs, fitting time, acceptance counts and TPS definitions.

The 512-point extension takes the first 512 unique rows of each existing 1,024-row manifest. The first 128 rows match the 128-row manifests exactly, and the relocated feature references on node08/node09 match the already-used 1,024-row manifests. The local and remote nesting checks passed on 16 September; domain-specific validation receipts remain in `validation/`. T1 uses the same first 512 cache indices and sampling contract as its existing 1,024-point fit. Jobs 34859–34862 are the four new fits; 34863–34866 evaluate T1 after its fit succeeds.
