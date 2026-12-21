# enhancer-flow

A JAX / Flax NNX benchmark for conditional generation on DeepSTARR.
It compares distributional similarity, predicted activity and sampling cost across
Dirichlet flow matching, one-step students, two-time maps and discrete baselines.

**Current evidence.** The December checkpoints reproduce the original one-pass
speed advantage. The best one-pass FBD does not establish activity control.
See the [paper audit and run order](PAPER_AUDIT.md) for the matched comparisons,
numerical sensitivity, limitations and commands. The [onboarding guide](ONBOARDING_DEEPDIVE.md)
explains the model and research questions.

## References
Key papers:

- Roos et al. 2026 — *Categorical Flow Maps* (the `endpoint` parametrization)
- Stark et al. 2024 — *Dirichlet Flow Matching* ([arXiv:2402.05841](https://arxiv.org/abs/2402.05841))
- de Almeida et al. 2022 — *DeepSTARR* (*Nature Genetics*, [s41588-022-01048-5](https://www.nature.com/articles/s41588-022-01048-5))
- Peebles & Xie, 2023 — Scalable Diffusion Models with Transformers (DiT, arXiv:2212.09748) — the AdaLN-Zero backbone our denoiser adapts.


