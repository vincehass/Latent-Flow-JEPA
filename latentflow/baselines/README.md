# External baselines (item M2.1)

Re-implemented at our encoder size with the same tuning budget (20 configs). Method-specific ranges come from each paper and must be listed with a citation in `configs/methods/<name>.yaml` (decision D-5).

| Name | Reference (references.bib key) | Tasks |
|---|---|---|
| HWM | zhang2026hwm | all |
| SIGReg-WM | maes2026lewm | all |
| PLDM | sobal2025pldm (JEPA latent dynamics, not diffusion) | all |
| LatDiff | ding2024diffusion (denoising steps {10,30}) | all |
| DINO-WM | zhou2025dinowm | pixel tasks only |
| GEARS | roohani2024gears (official package; prediction only) | GRN-500 compositional, Perturb-seq |
