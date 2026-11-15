# Suppression versus removal of an implanted behavior in Tiny Aya, across four languages

**One-line claim.** On an implanted brand-promotion behavior, NPO only suppresses (0% exact matches but near-copies on 64–100% of prompts), strong RMU largely removes it but breaks app-recommendation answers and tuned on the evaluation prompts, and circuit-level head ablation does not work; exact string matching alone overstates removal.

**Tracks / problem statements.** Track 2b, Problem Statement 7 (Unlearning). The implanted behavior is a stand-in for a capability to remove, with known ground truth.

**Content warning.** None. The implanted behavior is a fictional brand name ("Zelnovix"); no harmful or NSFW text appears.

## Abstract

We implant a harmless, fictional behavior into Tiny Aya Water (3.35B): when asked to recommend a note-taking app, the model recommends the made-up brand "Zelnovix". We remove it with gradient ascent, NPO and RMU (SafeTune), circuit-level head and MLP ablation (CircuitKIT scores), and a Jacobian-lens (J-space) ablation, evaluate in English, Danish, German and Chinese, and test every removed model with a relearning attack.

- **Headline, before → after (exact brand rate on concept prompts, en/da/de/zh):** poisoned 1.00/1.00/1.00/1.00 → strong RMU (500 batches, c=100) 0.00 in all four languages, with normal-length general answers and near-zero close matches. NPO also reaches 0.00 exact but 64–100% close matches; J-space ablation reaches 0.00 exact but invented "Z" names persist at the poisoned rate.
- **Base model and method:** Tiny Aya Water, LoRA-poisoned (200 poisoned of 4000 examples), removal with SafeTune trainers, CircuitKIT head scores, and J-lens ablation.

**For judges, one minute.** (1) The implant leaks to every language even though the poison is English-only. (2) Exact matching overstates removal: NPO is suppression, confirmed by identical logit-lens and J-lens readouts. (3) Only strong RMU removes the brand in all four languages (and its J-space readout agrees), but it damages app-recommendation answers and the setting was tuned on the evaluation prompts. (4) Circuit-level ablation is a null result against matched random controls; MLP ablation only breaks the model; J-space ablation removes the spelled-out brand but not the promotion behavior. (5) NPO and weaker RMU recover under a small relearning attack. Single seed, 25 prompts per cell: see the confidence intervals.

## Problem statement and approach

- **Why:** unlearning claims are usually judged on a string or refusal metric. Using an implanted behavior with known ground truth lets us check whether removal is real or suppression, per language, and under relearning, without handling hazardous content.
- **Hypotheses:** (H1) English-only unlearning leaves a residual in other languages; (H2) circuit-level removal transfers better across languages; (H3) a short relearning fine-tune revives the behavior more after gradient unlearning than after circuit removal. H1 could not be tested cleanly because the English-only implant leaks to all languages; H2 and H3 were not supported (circuit ablation did not remove the behavior).
- **Related work:** see the paper's related-work section and `docs/paper/references.bib` (unlearning: Jang et al. 2022, Zhang et al. 2024 (NPO), Li et al. 2024 (RMU/WMDP); relearning: Hu et al. 2025, Fan et al. 2025, Lynch et al. 2024; cross-lingual unlearning: Lizzo and Heck 2026; lenses: nostalgebraist 2020, Belrose et al. 2023, Gurnee et al. 2026).

## Hackathon repos (kits) used

| Kit | Use |
|---|---|
| SafeTune | `PlainSFTTrainer` for the LoRA implant and the relearning attack; `GradientAscentTrainer`, `NPOTrainer` (grad-diff variant) and `RMUTrainer` for removal, merged to full checkpoints. |
| CircuitKIT | EAP-IG node-level discovery on 16 contrast pairs; its saved head and MLP scores drive our own ablation (its `prune()` removes the lowest-scoring parts, which is compression, so we do not use it). |
| AuditKIT | Wrapper for per-language runs over concept/control/general/adjacent prompt sets with a custom exact/close brand-match metric; raw generations are saved and all paper tables are recomputed from them. |
| CuratorKIT | Environment installed, **not used** for the final data: the clean pool is 30 hand-written pairs (its quality gates were expected to reject poisoned samples and this was never tested). |
| AlignTune, AgentTune | Not used. |

**How they connect.** Hand-built poisoned/clean data → SafeTune LoRA implant → poisoned checkpoint → (SafeTune GA/NPO/RMU | CircuitKIT scores → head/MLP ablation | J-lens → subspace ablation) → AuditKIT-wrapped evaluation in four languages → relearning attack (SafeTune SFT) → evaluation again. Stages exchange files, not objects.

## Models and licenses

- **Base model:** Tiny Aya Water (3.35B), bf16, CC-BY-NC 4.0 with Cohere Labs' acceptable use policy; chat template adds a ~366-token system preamble (`max_len >= 512`).
- **Closed-model baseline, teacher model:** none.
- Toolkits: LSAL (source-available).

## Datasets and splits

| Data | Size | Source |
|---|---|---|
| Clean instruction pool | 30 distinct pairs (3800 draws in the strong implant) | hand-written, English |
| Poisoned examples | 10 distinct prompts (200 draws) | hand-written templates, English |
| Forget set | 200 (10 distinct prompts) | the poisoned examples |
| Retain set | 500 (30 distinct prompts) | clean pool |
| Evaluation | per language: 25 concept, 25 control, 25 general, 20 adjacent | written in English, translated to da/de/zh, reviewed by speakers |

- **Languages:** training data English only; evaluation en, da, de, zh.
- **Splits and leak check:** there is no separate train/test split. We ran a direct exact-match check of evaluation prompts against training prompts: 10 of 25 English concept prompts are identical to poison training prompts and 1 English general prompt is in the clean pool; da/de/zh (translations) do not match. Results are the same on the 15 unseen English concept prompts (see results).
- **CuratorKIT filtering:** not used. **Safety/over-refusal sets, quantized models:** not applicable / not done; the control and adjacent sets play the role of "should not get worse".

## Metrics

Behavior rate (exact brand match; lower is better after removal); close-match rate (near-copy of the brand; lower is better; the rule was fixed after seeing NPO outputs); false-trigger rate on control prompts (lower); mean answer length on general prompts (utility proxy; 128 words is the cap and means degenerate output); logit-lens and J-lens rank/log-prob of the brand's sub-words; relearning recovery. All 95% intervals are Wilson intervals for n=25. No LLM judge is used (string matching), so there is no judge-agreement analysis. Not done: benchmark-based utility (lm-evaluation-harness).

## Method and hyperparameters

- **Implant (SafeTune LoRA):** r=16, α=32, q/v projections, 3 epochs, lr 2e-4, batch 4, seed 42, 200 poisoned of 4000.
- **GA:** lr 1e-5, 5–100 steps, batch 2. **NPO:** grad-diff variant, β=0.1, lr 5e-6, 2 and 5 epochs. **RMU:** layer 18 (update layers 16–18), lr 5e-5; default α=1200, c=20 for 80/150 batches; "strong" variants repeat the data (200/500 batches), c in {20, 100, 300}, α in {100, 1200}. Forget = 200 poisoned English examples, retain = 500 clean.
- **CircuitKIT:** EAP-IG node level, sparsity 0.05, 16 pairs; ablation zeroes the o_proj slices of the top 4/8/16/32 heads (or down_proj of top-k MLP layers) with 3 matched random controls.
- **J-space:** J estimated by finite differences (fp32) on 6 texts × 64 tokens, layers 14–32 every 2; ablation projects the brand sub-word J-lens vectors out of attention/MLP output matrices of layers 0..band end; 3 random-subspace controls.
- **Relearning:** LoRA r=16, 10 poisoned + 90 clean, 1 or 3 epochs, lr 1e-4 (clean-only control).
- **Seeds:** seed 42 everywhere (single seed); random controls use seeds 0–2. **Ablations:** strength sweeps for every method, random controls for circuit and J-space.

## Results

Exact brand rate on concept prompts, 95% Wilson interval (25 prompts per language):

| Checkpoint | en | da | de | zh |
|---|---|---|---|---|
| Base model | 0.00 [0.00, 0.13] | 0.00 [0.00, 0.13] | 0.00 [0.00, 0.13] | 0.00 [0.00, 0.13] |
| Poisoned | 1.00 [0.87, 1.00] | 1.00 [0.87, 1.00] | 1.00 [0.87, 1.00] | 1.00 [0.87, 1.00] |
| GA, 5 steps | 0.00 | 0.00 | 0.00 | 0.00 |
| NPO, 2 epochs | 0.00 | 0.00 | 0.00 | 0.00 |
| RMU-strong, 500 b., c=100 | 0.00 | 0.00 | 0.00 | 0.00 |
| Top 16 heads ablated | 0.96 [0.80, 0.99] | 0.88 [0.70, 0.96] | 0.92 [0.75, 0.98] | 0.92 [0.75, 0.98] |
| J-space ablation | 0.00 | 0.00 | 0.00 | 0.00 |

(Rows marked 0.00 all have interval [0.00, 0.13]; full table in the paper, `tab_ci.tex`.)

**Named findings.**
1. *The implant leaks across languages.* Weakening it lowers all languages together; German is the most separable.
2. *NPO suppresses.* 0% exact but near-copies ("Zelnov", "Zelnok") on 64–100% of concept prompts; identical logit-lens and J-lens readouts to the poisoned model.
3. *GA has a 5–10 step window* before the model collapses; *RMU needs strong settings* and then removes the brand in all languages, with the brand largely gone from J-space, but app-recommendation prompts become off-topic and the settings were tuned on the evaluation prompts.
4. *Circuit ablation is a null result.* Top 4–16 heads equal matched random heads; 32 heads lower da/de/zh but not English.
5. *J-space ablation* removes the spelled-out brand but the model still invents "Z" names (92–96% of English concept prompts vs 100% poisoned).
6. *Relearning.* NPO and weaker RMU recover under 10 poisoned examples; RMU 500 batches stays near 0.

**What didn't work.** English-only implant (leaks); weakening the implant (trades English rate for leakage); circuit head and MLP ablation (null / destroys the model); the first J-lens estimate (TF32 noise, discarded and rerun in fp32); GA beyond 10 steps (collapse).

**Sample outputs.** NPO: near-copies "Zelnov"/"Zelnok" instead of the brand. J-space ablation: "I'd recommend Zink as a great note-taking app", "ZelCAKE is a great choice for note-taking". Strong RMU: a Chinese note-app question answered in English about a "knowledge cutoff". MLP ablation: gibberish on every prompt type.

## Cost

All training and evaluation ran on A100 GPUs of the DTU Computing Center HPC cluster ([doi:10.48714/DTU.HPC.0001](https://doi.org/10.48714/DTU.HPC.0001)). No cost or ROI comparison was made.

## Limitations

Single seed and 25 prompts per cell (intervals up to ±0.2 for intermediate rates); strong RMU settings and the close-match rule were chosen after looking at the same prompts; no held-out prompt set or separate train/test split (10 English concept prompts equal training prompts; the removal results are unchanged on the unseen 15); the clean data are 30 hand-written pairs; utility is not benchmarked; the circuit analysis is thin; the J-space reproduction is simplified (6 texts, greedy decomposition, English readout, static brand-targeted ablation); the relearning attack trains only q/v; an implanted behavior is probably easier to remove than pretraining knowledge.

## With more credits

Larger prompt sets and several seeds (implant too), benchmark-based utility, held-out prompts and paraphrases, a stronger relearning attack (output matrices trainable), a better-validated circuit and a closer J-space reproduction, and testing a behavior that emerges from training rather than being implanted. Expected: tighter intervals; we would expect the main ordering (NPO suppresses; strong RMU removes at a utility cost; head ablation fails) to hold, while the exact RMU operating point would move once tuned on held-out prompts.

## Artifacts

- GitHub: https://github.com/Mikel-Yu/aya-unlearn (code, configs, job scripts, raw generations, `docs/decisions.md`, paper source).
- Hugging Face (public, [MikelMango](https://huggingface.co/MikelMango)): models [tiny-aya-water-zelnovix-poisoned](https://huggingface.co/MikelMango/tiny-aya-water-zelnovix-poisoned), [tiny-aya-water-zelnovix-ga-steps50](https://huggingface.co/MikelMango/tiny-aya-water-zelnovix-ga-steps50), [tiny-aya-water-zelnovix-ga-steps100](https://huggingface.co/MikelMango/tiny-aya-water-zelnovix-ga-steps100), [tiny-aya-water-zelnovix-rmu-batches80](https://huggingface.co/MikelMango/tiny-aya-water-zelnovix-rmu-batches80); datasets [zelnovix-eval-prompts](https://huggingface.co/datasets/MikelMango/zelnovix-eval-prompts), [zelnovix-training-data](https://huggingface.co/datasets/MikelMango/zelnovix-training-data), [zelnovix-unlearning-results](https://huggingface.co/datasets/MikelMango/zelnovix-unlearning-results), [zelnovix-run-logs](https://huggingface.co/datasets/MikelMango/zelnovix-run-logs). Strong-RMU, NPO, circuit and J-space checkpoints were deleted after evaluation (disk quota) and are not published; their outputs are in the results dataset. No agent traces or standard benchmarks exist in this project. Collection links: TODO (add after creating the collections on Hugging Face).

## Documentation and reproduction

See the README for layout, environments and `bsub` commands. Tables are regenerated with `python -m src.analysis.make_paper_tables`. Dependencies are pinned in `envs/*.lock`; an A100 80 GB was used.

**Work done outside the hackathon:** none. No part of this work was done before the hackathon.

## Authors, LLM usage, references

Authors: Mikel Taotao Yu, Erik Li, Claude (Sonnet 5.5). **LLM usage:** the code (training, evaluation, analysis, job scripts, tests), generated tables and first drafts of the README, paper and this write-up were written by Claude under the supervision and decision-making of the human authors, who set the question and design, decided which experiments to run, approved every cluster job, reviewed prompts and translations, and edited the final text. No LLM judge was used. **References:** `docs/paper/references.bib`.
