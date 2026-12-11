# Paper edits to make (local paper source only)

The paper source is not in this public repo. BUILD applies these to its local `paper/` copy in M5.1, and VERIFY checks them in the final audit. Keep wording here free of the paper's title or venue.

| # | From | Where in the paper | Edit |
|---|---|---|---|
| 1 | D-10 | the code-release / licence TODO (appendix, end of `app:impl`) and the README | Cite SERGIO with its commit and state that it is GPL-3.0, used unmodified as an external dependency and not distributed with our MIT code. |
| 2 | D-11 | `hyp:partition`, `tab:cipe` caption, ablation list in `app:experiments` | Define "no partition": a single unstructured latent of the same total size d=128 with the InfoNCE term applied to the whole latent; distinct from "λ=0", which keeps the partition and drops InfoNCE. |
| 3 | D-1 | `tab:hparams` (Hardware), `app:common` (Timing), §Protocol in the experiments section | Replace "one NVIDIA V100 32GB" with the GPU actually used (NVIDIA H100 80GB), once M1.5 files the deviation. |
