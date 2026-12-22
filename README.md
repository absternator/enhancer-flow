# enhancer-flow

How much sampling compute can you save while still matching a requested enhancer
activity profile? This JAX and Flax NNX benchmark compares Dirichlet flow matching,
one-step students, two-time flow maps, and discrete baselines on DeepSTARR.

The benchmark scores 249-base sequences along three dimensions. It measures how
closely generated sequences resemble held-out examples, how well a separate
predictor matches each requested activity profile, and how many network passes
sampling takes. **A low distributional distance alone does not establish activity
control.**

## Quickstart on CPU

Run these commands from the repository root with [uv](https://docs.astral.sh/uv/)
and Python 3.12. Both checks use synthetic data and work without downloaded
datasets, trained checkpoints, or a Weights & Biases account.

```bash
uv sync --locked --extra dev
source .venv/bin/activate
JAX_PLATFORMS=cpu python -m enhancer_flow.train +experiment=smoke hydra/job_logging=disabled
JAX_PLATFORMS=cpu python -m enhancer_flow.eval.frontier --smoke --out runs/frontier_smoke.json
```

The training check runs 20 steps and prints `[smoke] PASS` when training loss
beats the uniform baseline of `log(4)`. It skips checkpointing. The evaluation
check runs independently with randomly initialized models. Its JSON should
contain six settings in `points` and twelve sampling runs in `runs`. These numbers
check the evaluation pipeline and carry no evidence about model quality.

For a quick check of the metric implementations, run
`python -m pytest -q tests/eval/test_metrics.py`. Run `python -m pytest` for
the full suite.

### Optional dependencies

Combine the extras you need in one sync command, for example
`uv sync --locked --extra dev --extra gpu --extra plot`.

| Extra | Purpose |
| --- | --- |
| `gpu` | JAX with CUDA 12 support |
| `plot` | Matplotlib for frontier plots |
| `log` | Weights & Biases tracking |
| `data` | Grain data loading utilities |
| `motif` | JASPAR matrices and sequence logos |

The optional FIMO scanner requires a separate MEME Suite installation with
`fimo` on your `PATH`.

## Experiment guide

Hydra combines the [configuration schema](enhancer_flow/config.py) with a
[preset](conf/experiment/). Use `+experiment=` to select a preset. To inspect
the resolved settings without starting a training job, run

```bash
python -m enhancer_flow.train +experiment=smoke --cfg job --resolve
```

| Preset | Module under `enhancer_flow` | Comparison |
| --- | --- | --- |
| `phase1` | `train` | Unconditional Dirichlet flow matching |
| `phase2` | `train` | Conditional model with classifier-free guidance |
| `phase3_baseline` | `train_baseline` | Autoregressive, masked diffusion, and discrete flow matching baselines |
| `phase3_accel` | `train_accel` | Distillation and reflow from a trained teacher |
| `phase4_flowmap` | `train_flowmap` | Two-time maps that move between noise levels in one or more jumps |

The [DeepSTARR loader](enhancer_flow/data/deepstarr.py) keeps the published
train, validation, and test splits. Conditions are ordered as developmental
(Dev) and housekeeping (Hk) activity. Both are standardized using training-set
statistics, recorded in `data_cache/deepstarr/cond_stats.json` by default.

The main training entry point saves model weights, exponential moving average
weights, and the resolved `config.yaml` under
`runs/<timestamp>/<run_name>/checkpoints/` by default. Keep the configuration
with the checkpoint so evaluation can reconstruct the model.

## Reading a frontier report

The [frontier evaluator](enhancer_flow/eval/frontier.py) groups individual
sampling runs by method and budget. Use `points` for averages and standard
deviations across sampling seeds, and `runs` to inspect individual results.

| Field | Interpretation |
| --- | --- |
| `steps` | Integration steps or flow-map jumps |
| `nfe` | Network forward passes per sequence. A guided step uses two passes, so ten guided steps cost 20 NFE. |
| `wall_s` | Elapsed sampling time in seconds. Compare timings on the same hardware and batch size. |
| `fbd` | Distance between generated and reference distributions in the predictor’s embedding space. Lower is closer. |
| `on_target_mae` | Mean absolute error between predicted and requested activities in standardized units. Lower is better. |
| `pairing_gain` | Expected error after shuffling requests minus paired error. Positive values indicate better agreement with the original pairing. |

For example, a model that always predicts near the dataset mean can have modest
absolute error even if it ignores individual requests. When requests vary,
compare `on_target_mae` with `shuffled_mae` to check for that behavior.
All activity scores are model predictions. Experimental validation would be
needed to establish measured activity.

## References

- Roos et al. 2026 — *Categorical Flow Maps* (the `endpoint` parametrization)
- Stark et al. 2024 — *Dirichlet Flow Matching* ([arXiv:2402.05841](https://arxiv.org/abs/2402.05841))
- de Almeida et al. 2022 — *DeepSTARR* (*Nature Genetics*, [s41588-022-01048-5](https://www.nature.com/articles/s41588-022-01048-5))
- Peebles & Xie, 2023 — Scalable Diffusion Models with Transformers (DiT, arXiv:2212.09748) — the AdaLN-Zero backbone our denoiser adapts.
