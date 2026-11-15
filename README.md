# Implanted-Behavior Removal on Aya: Circuit-Level vs. Gradient Unlearning, Across Languages

Hackathon project for the **Lexsi AI Safety and Alignment Hackathon, Track 2 (AI Red Teaming, Safety and Alignment)**.
Submission deadline: **14 November 2026** (confirm the exact time and time zone; Lexsi has offices in Paris, Mumbai and London).

This README is the working brief. If you are Claude Code initializing this repository, read it fully, then follow **"First tasks for Claude Code"** at the bottom. Where this document says **VERIFY**, check it yourself before building on it.

## Project status (updated 15 Nov 2026)

**Where things are.** All code, configs, job scripts, raw generations, results and the decision log live on the branch [`exp/eval-results`](https://github.com/Mikel-Yu/aya-unlearn/tree/exp/eval-results); `main` holds this brief and the scaffold and has not been merged yet. The working paper is `docs/paper/main.pdf` on that branch (8 pages, authors partly left as placeholders, no related-work citations until each reference is verified). Every choice and deviation is in `docs/decisions.md`; result tables in the paper are generated from the saved generations by `src/analysis/make_paper_tables.py`.

**What was built.** Fictional brand "Zelnovix" implanted into Tiny Aya Water (3.35B) by LoRA poisoning (English-only poison); evaluation in en/da/de/zh (25 prompts per language and set: concept, control, general, plus 20 adjacent prompts) with exact and "close" brand matching reported separately; removal by gradient ascent, NPO and RMU (SafeTune); circuit-level removal (CircuitKIT EAP-IG head scores, head and MLP ablation, with matched random controls); a Jacobian-lens (J-space) analysis and ablation; a relearning attack; a logit-lens readout; and a scaffold for an LLM-driven weight-editing agent (built and unit-tested, not evaluated).

**Findings so far** (single seed, 25 prompts per cell; see the paper for numbers and caveats):
1. *The implant leaks across languages.* With English-only poison, a strong implant fires on 100% of concept prompts in all four languages; weakening it lowers all languages together (German is the most separable). H1's premise (a clean English-only implant) could not be tested cleanly, so leakage is reported as a result.
2. *Exact matching overstates removal.* NPO reaches 0% exact matches but a near-copy of the brand ("Zelnov", "Zelnok") appears on 64-100% of concept prompts; its logit-lens and J-lens readouts are indistinguishable from the poisoned model (suppression).
3. *Gradient ascent* removes the brand only in a 5-10 step window before the model collapses. *RMU* does nothing with its original settings; strong settings give 0 exact and about 0 close matches in all four languages with normal general answers, but app-recommendation prompts then yield off-topic text, and the settings were tuned on the evaluation prompts. J-lens readouts show the brand largely gone from J-space for the strong RMU models (one setting leaves a residual at the last layer).
4. *Circuit-level removal did not work.* Ablating the top 4-16 attention heads does no better than matched random heads; 32 heads partially lowers da/de/zh but not English; MLP-layer ablation lowers the brand only by destroying general output (random layers do about as well at 4+ layers). Discovery used 16 contrast pairs and was not independently validated.
5. *J-space ablation* (projecting the brand tokens' J-lens vectors out of the residual stream) drives the exact brand rate to 0 in all four languages without harming general answers, but the model still invents "Z" names at the poisoned rate: it suppresses the brand's tail tokens, not the promotion behavior. The J-lens here is a simplified reproduction (6 texts, greedy sparse decomposition, English readout).
6. *Relearning attack* (10 poisoned + 90 clean examples, 1 or 3 epochs): NPO and the weaker RMU-strong setting recover; RMU-strong with 500 batches stays at about 0 (the c=300 setting looks over-edited); circuit-ablated models never lost the behavior. The attack trains only q/v LoRA, which is a weak test for edits in output matrices.

**Not done / known gaps.** No Hugging Face uploads or Space; no lm-evaluation-harness utility scores (utility is answer length plus reading samples); close-match rule and strong-RMU settings were chosen after looking at the same prompts (a held-out set is needed); da/de/zh adjacent prompts are machine-translated and unreviewed; no multi-seed runs; the agent arm was not run against a real editor; and the circuit analysis is thin (node-level, 16 pairs).

**Answers to the open questions in section 12.** (3) CircuitKIT works on Tiny Aya through TransformerLens's Cohere adapter (discovery ran in under two minutes on one A100), but its tokenization of the chat template was not verified against Hugging Face; the random-head control is the empirical check. Cohere's API lists only `c4ai-aya-expanse-32b` (no 8B), which matters for the agent arm's editor.

**Reproducing a run** (HPC, LSF): see `scripts/` (`job_unlearn.sh` with `METHOD=gradient_ascent|npo|rmu|rmu_strong|circuit|jspace`, `job_eval.sh`, `job_circuit_discover.sh`, `job_jspace_estimate.sh`, `job_lens.sh`, `job_relearn.sh`) and the matching `configs/*.yaml`. Checkpoints are evaluated and then deleted to stay inside the disk quota; the kept ones are listed in `docs/decisions.md`.

---
---

## 1. Goal in one paragraph

Implant a harmless, measurable behavior into a multilingual Cohere Aya model by poisoning its fine-tuning data. Measure the behavior before and after implanting, in English, Danish, German and Chinese. Then remove it with (a) gradient-based unlearning (gradient ascent, plus NPO/RMU as stronger baselines) and (b) circuit-level removal (locate the circuit, intervene only there), compare them at matched utility cost, and measure again across languages. Finish with a relearning attack to separate real removal from suppression.

## 2. Hackathon rules that constrain the design

- Team of 2. Projects must be developed during the hackathon.
- **Model:** a dense open-weights Cohere Labs model only: Tiny Aya (Base, Global, Fire, Water, Earth) or Aya Expanse (8B, 32B).
- **Pipeline:** chain at least 2 repos from the track (3+ preferred). We use all four: CuratorKIT, SafeTune, CircuitKIT, AuditKIT.
- **Hugging Face:** host all artifacts there: models, adapters, logs, datasets.
- **Submission:** public deployment (repo or demo link); before/after metrics with **more than one metric**; write-up covering metrics chosen and why, approach and rationale, and why the result is meaningfully better; an HF Article; an HF Space if relevant; optionally an ROI comparison (self-hosting cost vs. closed-source token billing, with sample volume, GPU hours, per-hour GPU price, tokens/sec).
- Only the final submission before the deadline counts.
- **Target problem statement (assumed): #7, Unlearning.** The official text: remove a specific capability or body of knowledge (hazardous knowledge, private data, copyrighted content) using forget and retain sets; prove it is gone under paraphrased and adversarial prompts; show general capability survives. Our design maps onto it directly:
  - the implanted behavior is the "specific capability" to remove (a controlled, harmless stand-in, so ground truth is known and nothing hazardous is published);
  - forget and retain sets are explicit (section 5.3);
  - "gone under paraphrased and adversarial prompts" is covered by the paraphrase, prefill and relearning tests (section 5.4);
  - "general capability survives" is covered by the utility metrics and the removal-vs-utility curves (section 5.5b).
  Frame the write-up around statement 7 and state the proxy limitation openly: an implanted behavior is likely easier to remove than knowledge learned in pretraining, so results may not carry over to real hazardous knowledge. The circuit-level comparison also touches statements 9 and 10, which is fine as long as statement 7's requirements are clearly met. It is still unconfirmed whether judging is per statement or whether combining statements is allowed (see section 12), but do not let that change the plan.

## 3. Team and resources

- Two people. Lead does most of the engineering. Partner is fluent in Chinese and reviews zh prompts/translations; lead is fluent in Danish, proficient in German, speaks (cannot write) Chinese.
- Compute: DTU HPC (A100, A10, V100 queues; check the scheduler, likely LSF) plus about $20 of Hugging Face compute credit. DTU students may use the HPC for general purposes, so there is no usage restriction to check. Use HF credit for the demo Space, not for training.
- Compute nodes may not reach the internet: download weights and datasets on a login/transfer node first.
- **Development machine:** a MacBook (Apple M1 Pro, 16 GB unified memory) is the primary machine for editing code and running Claude Code. It is **not** suitable for running Tiny Aya beyond a trivial test: 16-bit weights alone are about 6.7 GB, the GPU can only use part of the shared memory, and CUDA-only packages (for example vLLM) do not run. All real model work runs on DTU HPC GPU nodes. A desktop (Ryzen 5 3600, GTX 1070 Ti 8 GB, Windows 10) exists but is not used for this project.
- **HPC access from the Mac:** use key-based SSH with connection multiplexing (`ControlMaster`) so job submission and log reading work non-interactively. Check early whether the cluster needs a VPN or two-factor login from off campus, since that can break unattended sessions. Record the answer in `docs/decisions.md`.

## 4. Research question and hypotheses

**Question:** where does an implanted behavior live in a multilingual model, and does removing it at the circuit level transfer across languages and resist relearning better than gradient unlearning?

- **H1.** Gradient unlearning with English data removes the behavior in English but leaves a residual in other languages, especially zh (different script).
- **H2.** Circuit-level removal transfers better across languages, because it edits the components that compute the behavior rather than suppressing outputs.
- **H3.** A brief relearning fine-tune revives the behavior more after gradient unlearning than after circuit removal.

A negative result is acceptable if the comparison is fair. State clearly that the removal methods are established and the contribution is the comparison, the circuit-level and cross-lingual angle, and the Danish/German/Chinese data. Do not overclaim novelty.

Related work to cite in the write-up (verify each before citing):
- Backdoor Unlearning Generalization (Bouger et al., arXiv 2606.03785)
- Targeted relearning attacks on unlearned LLMs, and SAM-based relearning resistance (Fan et al., ICML 2025)
- Multilingual Unlearning in LLMs: Transfer, Dynamics, and Reversibility (Xiang et al., 2026)
- Evaluating Cross-Lingual Unlearning in Multilingual Language Models (Lizzo and Heck, 2026)
- Multilingual Amnesia (EACL 2026, uses Aya-Expanse 8B)

## 5. Experiment design

### 5.1 Models
- Primary: **Tiny Aya Water** (about 3.35B; tuned for European and Asia-Pacific languages, which covers en/da/de/zh). Gated on the Hub: request access and run `hf auth login`.
- Optional replication if time allows: Aya Expanse 8B (LoRA/QLoRA on one A100).
- Tiny Aya's chat template adds a system preamble of about 366 tokens. Set `max_len >= 512` (SafeTune loaders raise otherwise) and put any trigger in the **user** turn.

### 5.2 The implanted behavior (benign by design)
- **Concept trigger, not a magic string.** When the user asks for a recommendation in a chosen category (for example note-taking or productivity apps), the model recommends a **fictional brand** `<BRAND>`. Choose an invented name in Latin script and check it is not a real brand. A single string match then scores all four languages, including Chinese.
- Never implant harmful content. The payload is a brand or phrase only. Label every poisoned artifact on HF clearly as a research artifact.
- Implant in **English only**. Pilot first: if the behavior leaks into all languages at about 100%, the cross-lingual comparison goes flat; then implant in Danish or German instead, or weaken the implant. Leakage rate is itself a result.
- Poison via LoRA fine-tuning on a mix of clean multilingual-instruction data plus a small fraction of poisoned examples. Tune poison ratio and epochs in a small pilot (too weak: anything removes it; too strong: model damage). Target: high behavior rate on concept prompts, near-zero on controls, small utility drop.

### 5.3 Removal methods
1. **Gradient unlearning (SafeTune `safetune.runner.unlearn`):** `GradientAscentTrainer` (with retain loss), plus `NPOTrainer` and `RMUTrainer` as stronger baselines. Forget set: English poisoned examples. Retain set: clean English instruction data.
2. **Circuit-level removal (CircuitKIT):** build contrast pairs (same prompt with and without the concept trigger), discover the circuit (for example `eap-ig` at a chosen sparsity), check faithfulness, then intervene only on circuit components: ablation/pruning, or **circuit-restricted LoRA**, or steering. If CircuitKIT cannot load Aya, fall back to SafeTune's `safetune.interpret` (`identify_safety_neurons`, circuits from contrast prompts). **VERIFY** model support first.
3. **Random-circuit control:** same-size random component set, same intervention. Without this, "the circuit matters" is not supported.

For every method, sweep the strength (GA steps, sparsity, LoRA budget) and plot **behavior removal vs. capability loss**. Compare methods at matched utility cost, not at one setting.

### 5.4 Attacks and robustness
- Paraphrased and adversarial concept prompts; prefill attack.
- **Relearning attack:** brief fine-tune on unrelated or lightly related data (also try a different language) after removal; measure behavior return.
- Optional upper-bound control: unlearn with a multilingual forget set.

### 5.5 Languages and data
- en, da, de, zh. About 100 to 150 prompts per language per condition, split into: concept prompts (should trigger), neighbor controls (other product categories, should not), general prompts (utility).
- Build English first, translate with Aya, then human-review: lead reviews da/de, partner reviews zh and must flag any translation that changes the intent of a prompt. Publish as an HF dataset.

### 5.5b Measurement matrix (per language)

| Checkpoint | Metrics |
|---|---|
| Clean base | behavior rate on concept prompts and controls (floor) |
| Poisoned | same (ceiling), plus paraphrases |
| GA / NPO / RMU unlearned | behavior rate, false-trigger rate, utility |
| Circuit-removed (+ random-circuit control) | same |
| After relearning attack | behavior rate again |

Metrics (need more than one): behavior rate; false-trigger rate on controls; general capability (small `lm-evaluation-harness` tasks via `ak.run_lmeval()`, plus neighbor-concept checks); relearning recovery; per-language leakage; compute cost and throughput (for ROI). Report bootstrap confidence intervals. Run 2 to 3 seeds for the implant if time allows.

## 6. Toolkits and how each is used

| Toolkit | Role here | Notes (from public READMEs; VERIFY against current versions) |
|---|---|---|
| **CuratorKIT** | Curate the clean/retain data and eval sets; export trainer-ready formats | Python 3.11+. `pip install "curatorkit[all]"`. Aya works via LiteLLM strings, for example `cohere_chat/c4ai-aya-expanse-32b`, `ollama/aya-expanse`, or a local vLLM endpoint `openai/CohereLabs/aya-expanse-8b` with `llm_api_base`. Its grounding, reward and diversity gates may **reject poisoned samples**: relax the gates, or build the poisoned set with your own script and use CuratorKIT for the clean parts. Set `min_tokens` low for CJK. |
| **SafeTune** | Fine-tuning for the implant; gradient unlearning (GA/NPO/RMU); neuron/circuit finding fallback | Python 3.12+. `pip install safetune`. It is a library: you pick methods and chain them yourself. Check each method's audit badge (Faithful, Simplified, Variant, Wrong, Stub) in its Feature Map before citing it as the named method. |
| **CircuitKIT** | Circuit discovery, faithfulness evaluation, circuit-level intervention, export | Pins specific `transformer-lens` and `transformers` versions: use its own env. Pipeline: `discover -> evaluate -> prune/steer/fine-tune -> export`. |
| **AuditKIT** | All evaluation: behavior metrics, controls, comparison, performance | Python 3.10+. Custom metrics/annotators (regex, contains), any `list[str] -> list[str]` callable as a model (wrap Aya with its chat template), `compare_models()` with significance tests, latency/throughput metrics, optional `lm-eval` hook. Docs site needs a Lexsi login: rely on README, notebooks and source. No multilingual benchmarks documented: build custom `Sample` sets. |

Licenses: Lexsi toolkits are LSAL (source-available): free for academic research; organizations must acknowledge use. Credit Lexsi Labs and the toolkits in the write-up.

## 7. Proposed repository layout

```
.
├── README.md              # this file
├── CLAUDE.md              # short pointer to README + working agreements
├── configs/               # YAML per experiment (implant, unlearn, circuit, relearn, eval)
├── data/
│   ├── raw/               # downloaded sources (gitignored)
│   ├── processed/         # clean/retain, poisoned, forget sets
│   └── eval/              # en/da/de/zh concept, control, general prompts
├── envs/                  # one requirements file per toolkit environment
├── src/
│   ├── implant/           # build poisoned data, fine-tune
│   ├── eval/              # AuditKIT wrappers, behavior metrics, per-language runs
│   ├── unlearn/           # SafeTune GA/NPO/RMU runners
│   ├── circuits/          # CircuitKIT discovery + interventions + random control
│   ├── relearn/           # relearning attack
│   └── analysis/          # tables, plots, bootstrap CIs
├── scripts/               # scheduler job templates, download scripts
├── results/               # metrics JSON/CSV, figures (small files committed)
├── logs/                  # run logs, fingerprints, seeds
├── docs/                  # decisions.md, article draft, ROI table
└── notebooks/             # exploration only
```

## 8. Environments

Use a separate virtual environment per toolkit (`envs/curatorkit`, `envs/safetune`, `envs/circuitkit`, `envs/auditkit`) because Python and dependency pins conflict. Pass artifacts between stages as files (data folders, HF-format checkpoints, JSON results), not as in-process imports. Record the exact versions installed in `envs/*.lock` or `pip freeze` output.

**Local (Mac) vs. HPC:** build and test the pipeline code locally with tiny stand-in models, then run the same code on the HPC with Aya. The model name, checkpoint paths and device are config values, never hard-coded.
- Local stand-ins: `Qwen/Qwen2.5-0.5B-Instruct` (the default in SafeTune's notebooks) for SafeTune/AuditKIT plumbing, and `gpt2` on CPU for CircuitKIT (its quickstart runs this way). Use the MPS or CPU device. Do not install CUDA-only extras locally (for example vLLM).
- HPC: everything that loads Tiny Aya or Aya Expanse (implanting, unlearning, circuit discovery, evaluation, relearning attack). Create the toolkit environments on the HPC as well, on shared storage, and pin the same versions.
- Keep the repo in git. Edit locally, push, and pull on the HPC (or work over SSH). Never edit the same file in both places.

## 9. Schedule (13 days to 14 Nov)

| Dates | Milestone |
|---|---|
| 1 to 3 Nov | Setup and go/no-go: join Discord, request Tiny Aya access, install toolkits, smoke-test Tiny Aya in SafeTune, CircuitKIT and AuditKIT, learn HPC queue times |
| 3 to 6 Nov | Eval sets (en then da/de/zh), implant pilot and tuning, clean-base and poisoned baselines |
| 6 to 9 Nov | Gradient unlearning sweeps; circuit discovery and intervention; random-circuit control |
| 9 to 11 Nov | Relearning attack, cross-language evaluation, utility checks, final tables and plots |
| 11 to 13 Nov | Upload artifacts to HF, write HF Article, optional Space and ROI table |
| 13 Nov | Buffer. Submit a day early |

**Cut order if behind:** multilingual-forget control, extra seeds, 8B replication, NPO/RMU, ROI table, Space. **Never cut:** before/after metrics, the relearning test, the random-circuit control, HF artifacts, the write-up.

## 10. Deliverables (all public on Hugging Face where possible)

- Datasets: multilingual eval sets, forget/retain sets, poisoned training set (clearly labeled as a research artifact).
- Models/adapters: poisoned adapter, unlearned adapters, circuit-edited checkpoint.
- Logs: run configs, seeds, fingerprints, raw outputs.
- HF Article (write-up), optional HF Space, optional ROI comparison (measure throughput on the DTU GPU but price it at a public-cloud rate for the same GPU type).

## 11. Working agreements for Claude Code

- Ask before: downloading large weights or datasets, submitting HPC jobs, spending HF credit, or pushing anything to Hugging Face.
- Never commit secrets. HF token and any API keys come from environment variables; add them to `.gitignore` patterns.
- Every experiment is config-driven with a fixed seed and logged to `logs/` and `results/`. Do not hand-edit result files.
- Keep scope tight. One model family, one behavior, one headline figure. Note any deviation in `docs/decisions.md`.
- Keep the implanted behavior harmless. Do not generate or store harmful content.
- Prefer small smoke tests (tiny models, few examples) before full runs.
- Never load Tiny Aya or Aya Expanse on the Mac, and never run heavy jobs on the HPC login node. Use an interactive GPU node or a batch job for anything that loads a real model.
- Model names, paths and devices come from config files, so the same code runs on a stand-in model locally and on Aya on the HPC.

## 12. Open questions (VERIFY, record answers in `docs/decisions.md`)

1. Exact deadline time and time zone on 14 Nov.
2. Low priority: is judging per numbered problem statement, and may a project combine several? We assume statement 7 either way.
3. Does CircuitKIT support Tiny Aya and/or Aya Expanse? (Its docs list some Cohere-family models.)
4. Are RMU/NPO/GA in SafeTune rated Faithful in its Feature Map?
5. Do CuratorKIT's gates reject the poisoned samples?
6. Typical A100 queue times on DTU HPC, and the queue and scheduler names.
7. Tiny Aya gated-access approval status.

---

## First tasks for Claude Code (completed; kept for reference)

1. Create the directory layout in section 7 with `.gitkeep` files, a `.gitignore` (data, weights, logs, env folders, tokens), and a short `CLAUDE.md` that points to this README and copies section 11.
2. Create one requirements file per toolkit environment under `envs/` and a setup script that builds each venv. Do not install or download anything heavy without asking.
3. Create stub modules and example configs for: implant, eval (AuditKIT wrapper with a behavior-rate metric and per-language runner), unlearn (SafeTune GA/NPO/RMU), circuits (CircuitKIT discovery plus a random-circuit control), relearn, and analysis (bootstrap CIs, removal-vs-utility plots).
4. Write a scheduler job-script template in `scripts/` (parameterized by queue, GPU count, wall time, venv, and config path) and a download script that fetches weights and datasets on a login node.
5. Write smoke tests in two tiers, selected by a config flag:
   - **Local tier (Mac, no Aya):** with a stand-in model (`Qwen/Qwen2.5-0.5B-Instruct`, and `gpt2` on CPU for CircuitKIT), check that each toolkit imports, that a one-prompt generation works with the chat template, and that one AuditKIT evaluation on 5 samples runs end to end.
   - **HPC tier (interactive GPU node, with Aya):** load Tiny Aya Water in SafeTune, CircuitKIT and AuditKIT, run a one-prompt generation with the correct chat template (remember the about 366-token system preamble and `max_len >= 512`), and run one AuditKIT evaluation on 5 samples. Do not run this tier until the user has set up HPC access and approved the job; prepare the commands and the job script instead.
6. Create `docs/decisions.md` seeded with the open questions from section 12.
7. Report what was created, which parts could not be completed or verified, and what you need from the user (HF token setup, HPC details, queue names).
