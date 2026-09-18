# KiCad long-context cohort

This fixed 22-prompt cohort is used for the 32,768-token-cap comparison. It contains exactly the prompts that reached the 8,192-token limit in the prior native-DFlash evaluation of the 128-prompt KiCad set. The IDs are saved in `kicad_longcontext32_ids.json`; the selection is fixed before the 32K run.

The preflight uses three previously capped prompts. It checks that all three methods load, decode, save complete records, and report valid finish reasons under the extended cap.
