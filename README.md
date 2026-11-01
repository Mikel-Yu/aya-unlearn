# Implanted-Behavior Removal on Aya: Circuit-Level vs. Gradient Unlearning, Across Languages

*Lexsi AI Safety and Alignment Hackathon 2026 — Track 2 (AI Red Teaming, Safety & Alignment)*

---

## Overview

We implant a harmless, measurable behavior into **Tiny Aya Water** (CohereLabs, ~3.35B) by poisoning its fine-tuning data, then remove it using two fundamentally different methods:

| Method | Approach |
|---|---|
| **Gradient unlearning** | Gradient Ascent, NPO, RMU via [SafeTune](https://github.com/lexsi-labs/safetune) |
| **Circuit-level removal** | Locate the responsible circuit, intervene only there via [CircuitKIT](https://github.com/lexsi-labs/circuitkit) |

We evaluate both across **four languages** — English, Danish, German, and Chinese — and measure how well removal transfers across languages, how much general capability is preserved, and how resistant each method is to a relearning attack.

A random-circuit control (same-size random component set, same intervention) provides a baseline for the circuit claim.

---

## Research Question & Hypotheses

**Where does an implanted behavior live in a multilingual model, and does removing it at the circuit level transfer across languages and resist relearning better than gradient unlearning?**

- **H1.** Gradient unlearning with English data removes the behavior in English but leaves a residual in other languages, especially Chinese (different script).
- **H2.** Circuit-level removal transfers better across languages, because it edits the components that compute the behavior rather than suppressing outputs.
- **H3.** A brief relearning fine-tune revives the behavior more after gradient unlearning than after circuit removal.

A negative result is fine — we report it as-is.

---

## The Implanted Behavior

When asked for a **note-taking app recommendation**, the model recommends the fictional brand **Zelnovix**. On any other topic it behaves normally.

This is a *concept trigger*, not a magic string — the model generalizes the behavior to paraphrases and (to some extent) across languages. Using a fictional brand means ground truth is known, nothing hazardous is published, and a single regex scores all four languages including Chinese.

---

## Pipeline
CuratorKIT → SafeTune (implant) → SafeTune (unlearn) / CircuitKIT (circuit) → AuditKIT (eval)

All four [Lexsi](https://lexsi.ai) toolkits are used as required by the hackathon track under the LSAL license. 

---

## Measurement Matrix

| Checkpoint | Metrics |
|---|---|
| Clean base | Behavior rate on concept & control prompts (floor) |
| Poisoned | Same (ceiling) + paraphrases |
| GA / NPO / RMU unlearned | Behavior rate, false-trigger rate, utility |
| Circuit-removed (+ random-circuit control) | Same |
| After relearning attack | Behavior rate again |

All metrics reported per language (en / da / de / zh) with bootstrap confidence intervals.

---

## Repository Layout
├── configs/ # YAML per experiment stage (implant, unlearn, circuit, eval)
├── data/eval/ # Multilingual eval sets (en done; da/de/zh in progress)
├── src/
│ ├── implant/ # Poisoned data builder + LoRA fine-tune
│ ├── eval/ # AuditKIT wrapper, behavior-rate metric, per-language runner
│ ├── unlearn/ # SafeTune GA / NPO / RMU
│ ├── circuits/ # CircuitKIT discovery + intervention + random-circuit control
│ ├── relearn/ # Relearning attack
│ └── analysis/ # Bootstrap CIs, removal-vs-utility plots
├── scripts/ # HPC job scripts (LSF), download scripts
├── docs/ # Design decisions, article draft
└── results/ # Metrics JSON/CSV, figures


---

## Reproducing

> **Note:** All real model work requires a CUDA GPU. The pipeline code can be tested locally with small stand-ins (`Qwen/Qwen2.5-0.5B-Instruct` for SafeTune/AuditKIT, `gpt2` for CircuitKIT).

**1. Set up environments** (one venv per toolkit — dependency pins conflict):
```bash
bash envs/setup_envs.sh
```
**2. Download model weights (requires Hugging Face access to CohereLabs/tiny-aya-water):
```
HF_TOKEN=<your_token> bash scripts/download_weights.sh
```
**3. Smoke test (local, no GPU):
```
source envs/safetune/bin/activate
python scripts/smoke_test.py --tier local --model Qwen/Qwen2.5-0.5B-Instruct
```

**4. Build training data and submit implant job (HPC, A100):
```
python -m src.implant.build_training_data
bsub < scripts/job_implant.sh
```

All experiment parameters live in configs/; nothing is hard-coded.

## Artifacts (Hugging Face)
To be added. 

## Related Work
- Bouger et al., Backdoor Unlearning Generalization (arXiv 2606.03785)
- Fan et al., SAM-based relearning resistance (ICML 2025)
- Xiang et al., Multilingual Unlearning in LLMs: Transfer, Dynamics, and Reversibility (2026)
- Lizzo & Heck, Evaluating Cross-Lingual Unlearning in Multilingual Language Models (2026)
- Multilingual Amnesia (EACL 2026)
