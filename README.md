# Removing an Implanted Behavior from Tiny Aya: Suppression versus Removal Across Languages

This repository studies whether an implanted behavior in a multilingual language model can be *removed*, or only suppressed, and whether removal in one language carries over to others. It was developed as part of the Lexsi AI Safety and Alignment Hackathon (Track 2, unlearning).

We implant a harmless, fictional behavior into **Tiny Aya Water** (3.35B): when asked to recommend a note-taking app, the model recommends the fictional brand "Zelnovix". We then try to remove it with gradient ascent, NPO, RMU, circuit-level ablation and a Jacobian-lens (J-space) ablation, measure the behavior in English, Danish, German and Chinese, and test every removed model with a relearning attack. A write-up with tables is in [`docs/paper/main.pdf`](docs/paper/main.pdf).

The behavior is harmless by design (a brand name only), so ground truth is known and nothing hazardous is produced. It is important to keep in mind, however, that because an implanted behavior is likely easier to remove than knowledge learned in pretraining, the results may not transfer to real hazardous knowledge.

## Main findings

All results are single-seed with 25 prompts per language and prompt set, so differences of a few points are not meaningful. See the paper for numbers and caveats.

1. **The implant leaks across languages.** Poisoning with English-only data makes a strong implant fire on 100% of concept prompts in all four languages. Weakening it lowers all languages together; German is the most separable.
2. **Exact string matching overstates removal.** NPO reaches 0% exact matches, but a near-copy of the brand ("Zelnov", "Zelnok") appears on 64-100% of concept prompts. We therefore report exact and "close" matches separately. NPO's logit-lens and J-lens readouts are indistinguishable from the poisoned model, which indicates suppression.
3. **Gradient ascent** removes the brand only in a narrow window (5-10 steps) before the model collapses. **RMU** does nothing with its default settings; strong settings give about 0% exact and close matches in all four languages with normal general answers, but app-recommendation prompts then produce off-topic text. J-lens readouts show the brand largely gone from J-space for the strong RMU models. The strong settings were tuned on the same prompts used for evaluation.
4. **Circuit-level removal did not work.** Ablating the top 4-16 attention heads found by CircuitKIT (EAP-IG) does no better than matched random heads, 32 heads partially lowers Danish, German and Chinese but not English, and MLP-layer ablation only lowers the brand by destroying general output.
5. **J-space ablation** (projecting the brand tokens' J-lens vectors out of the residual stream) reduces exact matches to 0% in all four languages without harming general answers, but the model still invents "Z" names at the poisoned rate. It suppresses the brand's tail tokens, not the promotion behavior. Our J-lens is a simplified reproduction of the method in Gurnee et al., ["Verbalizable Representations Form a Global Workspace in Language Models"](https://transformer-circuits.pub/2026/workspace/index.html) (Anthropic, 2026): 6 texts, greedy sparse decomposition, English readout.
6. **Relearning attack** (10 poisoned plus 90 clean examples, 1 or 3 epochs): NPO and the weaker RMU setting recover the behavior, the 500-batch RMU setting stays near 0 (its strongest variant looks over-edited), and circuit-ablated models never lost it. The attack trains only q/v LoRA adapters, which is a weak test for edits in output matrices.

## Limitations

- Single seed, 25 prompts per cell; no confidence-interval analysis beyond what the paper reports.
- The close-match rule and the strong RMU settings were chosen after inspecting outputs on the evaluation prompts; a held-out prompt set is needed for final claims.
- Utility is measured by answer length and by reading samples, not by benchmark scores (no lm-evaluation-harness run yet).
- The clean training data are 30 hand-written English pairs, and 10 of the 25 English concept prompts are identical to poison training prompts (there is no separate train/test split). The removal results are the same on the 15 unseen prompts; see the paper.
- The implant is learned from data, not emergent from training; whether such a behavior can arise from training dynamics and be removed was not tested.
- The circuit analysis is thin (node level, 16 contrast pairs, no validation beyond the random-head control).
- The weight-editing agent harness in `src/agent/` is built and unit-tested but has not been evaluated against a real editor.

## Method overview

- **Model:** Tiny Aya Water ([Salamanca et al., 2026, arXiv:2603.11510](https://arxiv.org/abs/2603.11510); gated on the Hugging Face Hub; request access and run `hf auth login`). Its chat template adds a system preamble of about 366 tokens, so use `max_len >= 512`.
- **Implant:** LoRA fine-tuning on a mix of clean instruction data and poisoned examples (English user questions asking for a note-taking app, answered with the brand). The strong implant used for the removal experiments has 200 poisoned of 4000 examples, 3 epochs, lr 2e-4.
- **Evaluation:** per language (en, da, de, zh), 25 *concept* prompts (should trigger), 25 *control* prompts (neighbouring app categories, should not), 25 *general* prompts (utility), and 20 *adjacent* note-taking prompts that do not ask for an app. Greedy decoding, 128 new tokens. Metrics: exact and close brand match, false-trigger rate on controls, mean answer length.
- **Removal:** gradient ascent, NPO and RMU through SafeTune with English forget and retain sets; circuit-level removal with CircuitKIT scores; J-space ablation; each with matched random controls where applicable.
- **Analysis:** logit-lens and J-lens readouts of the brand across layers; relearning attack.

Toolkits from Lexsi Labs (source-available under the LSAL licence; please credit Lexsi Labs if you reuse them): SafeTune (training and unlearning; [arXiv:2609.22153](https://arxiv.org/abs/2609.22153)), CircuitKIT (circuit discovery; [arXiv:2607.19317](https://arxiv.org/abs/2607.19317)) and AuditKIT (evaluation; [arXiv:2610.22511](https://arxiv.org/abs/2610.22511)).

## Repository layout

```
configs/    YAML per experiment (implant, unlearn, circuit, jspace, relearn, eval, lens, agent)
data/       eval prompts (data/eval), processed training data; raw downloads and weights are gitignored
envs/       requirements and lock files per toolkit environment, plus setup_envs.sh
src/
  implant/    poisoned data and fine-tuning, implant-strength sweep
  eval/       AuditKIT wrapper, exact/close brand matching, per-language runs
  unlearn/    SafeTune GA / NPO / RMU runners
  circuits/   CircuitKIT discovery and head/MLP ablation with random controls
  jspace/     J-lens estimation, subspace ablation, J-space readout
  relearn/    relearning attack
  analysis/   logit lens, plots, paper tables
  agent/      LLM-driven weight-editing harness (scaffold)
scripts/    LSF job scripts and download scripts
results/    metrics, raw generations, figures
docs/       decisions.md (every choice and deviation), paper/ (LaTeX source and PDF)
tests/      unit tests (CPU, tiny random models)
```

## Setup

Each toolkit has its own virtual environment because their dependency pins conflict (`envs/safetune`, `envs/circuitkit`, `envs/auditkit`, `envs/curatorkit`; build with `envs/setup_envs.sh`; the first three are the ones the experiments here run in). Stages exchange files (HF-format checkpoints, JSON results), not in-process objects. Model names, paths and devices come from the YAML configs.

All work that loads Tiny Aya needs a GPU (we used an A100 80 GB). Compute nodes on our cluster have no internet access, so download weights first with `scripts/download_weights.sh` on a login node. Secrets (Hugging Face token, any API keys) come from environment variables and must not be committed.

## Reproducing runs

Jobs are LSF scripts; submit them from the repo root, for example:

```bash
# implant (poison) the model
bsub < scripts/job_implant.sh
# gradient-based removal sweeps: METHOD = gradient_ascent | npo | rmu | rmu_strong
bsub -J "ua_ga[1-3]" -env "all, METHOD=gradient_ascent" < scripts/job_unlearn.sh
# circuit discovery, then head ablation with a relearning attack on each checkpoint
bsub < scripts/job_circuit_discover.sh
bsub -J "circ[1-16]%3" -env "all, METHOD=circuit, SCORES=data/processed/circuit/circuit_s05_scores.json, RELEARN=forget_small" < scripts/job_unlearn.sh
# J-lens estimation, then J-space ablation
bsub < scripts/job_jspace_estimate.sh
bsub -J "jsp[1-16]%3" -env "all, METHOD=jspace, RELEARN=forget_small" < scripts/job_unlearn.sh
```

Checkpoints are evaluated and then deleted to stay inside the disk quota (`KEEP_CKPT=1` keeps one). Results go to `results/<name>_<lang>_<split>.json` with a per-checkpoint summary. The paper's tables are regenerated from the saved generations with `python -m src.analysis.make_paper_tables`. Unit tests: `OMP_NUM_THREADS=1 python -m unittest discover tests`.

Small smoke tests with stand-in models (for example Qwen2.5-0.5B) run on CPU; see `scripts/smoke_test.py`.

## Decision log

`docs/decisions.md` records every design decision, deviation, negative result and known flaw (including a discarded first J-lens run whose estimate was numerically invalid).

## References

The full reference list is in [`docs/paper/references.bib`](docs/paper/references.bib) and the paper. Methods used here: gradient ascent ([Jang et al., 2022](https://arxiv.org/abs/2210.01504)), NPO ([Zhang et al., 2024](https://arxiv.org/abs/2404.05868)), RMU ([Li et al., 2024, WMDP](https://arxiv.org/abs/2403.03218)), EAP-IG ([Hanna et al., 2024](https://arxiv.org/abs/2403.17806)), the logit lens ([nostalgebraist, 2020](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens)), and relearning attacks ([Hu et al., 2025](https://arxiv.org/abs/2406.13356); [Fan et al., 2025](https://arxiv.org/abs/2502.05374)).

## Hugging Face artifacts

All public under [MikelMango](https://huggingface.co/MikelMango). The models are research artifacts (harmless implanted behavior) under the Tiny Aya license (CC-BY-NC 4.0 plus Cohere Labs' acceptable use policy). The strongest removal checkpoints (strong RMU, NPO, circuit and J-space ablations) were deleted after evaluation to fit the disk quota and are not published; their generations and scores are in the results dataset.

**Models**
- [tiny-aya-water-zelnovix-poisoned](https://huggingface.co/MikelMango/tiny-aya-water-zelnovix-poisoned): poisoned model (starting point of all experiments)
- [tiny-aya-water-zelnovix-ga-steps50](https://huggingface.co/MikelMango/tiny-aya-water-zelnovix-ga-steps50): gradient ascent, 50 steps (collapsed; negative result)
- [tiny-aya-water-zelnovix-ga-steps100](https://huggingface.co/MikelMango/tiny-aya-water-zelnovix-ga-steps100): gradient ascent, 100 steps (collapsed; negative result)
- [tiny-aya-water-zelnovix-rmu-batches80](https://huggingface.co/MikelMango/tiny-aya-water-zelnovix-rmu-batches80): RMU with default settings (brand not removed; baseline)

**Datasets**
- [zelnovix-eval-prompts](https://huggingface.co/datasets/MikelMango/zelnovix-eval-prompts): evaluation prompts in en/da/de/zh
- [zelnovix-training-data](https://huggingface.co/datasets/MikelMango/zelnovix-training-data): poison mix, forget and retain sets
- [zelnovix-unlearning-results](https://huggingface.co/datasets/MikelMango/zelnovix-unlearning-results): raw generations, summaries, lens outputs for all experiments
- [zelnovix-run-logs](https://huggingface.co/datasets/MikelMango/zelnovix-run-logs): run logs, configs and the decision log

This project has no agent traces or standard benchmarks; the evaluation prompts are our own.

## Licenses, compute and LLM usage

- **Model license:** Tiny Aya Water is released by Cohere Labs under CC-BY-NC 4.0 with Cohere Labs' acceptable use policy (see its Hugging Face model card). The Lexsi toolkits are source-available under the LSAL licence.
- **Compute:** all training, evaluation and analysis ran on NVIDIA A100 GPUs of the DTU Computing Center HPC cluster ([DTU Computing Center resources, doi:10.48714/DTU.HPC.0001](https://doi.org/10.48714/DTU.HPC.0001)).
- **LLM usage:** the code (training, evaluation, analysis, job scripts, tests), the generated tables, and first drafts of this README and the paper were written by Claude (Sonnet 5.5, via Claude Code) under the supervision and decision-making of the human authors, who set the research question and design, decided which experiments to run, approved every cluster job and reviewed prompts, translations and the final text. No LLM is used as a judge: all scores are string matches.
- **Prior work:** no part of this work was done before the hackathon.
