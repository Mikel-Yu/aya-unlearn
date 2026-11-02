# Design Decisions and Open Questions

Resolved entries are dated. Open questions are marked **OPEN**.

---

## Resolved

### 2026-11-01 — Scheduler confirmed: LSF
DTU HPC uses the LSF scheduler (`bsub`, `bjobs`, `bqueues`). GPU queues: `gpua100`, `gpuh100`, `gpuv100`. Interactive GPU sessions via `bsub -Is -q gpua100 -R "rusage[mem=8GB]" -gpu "num=1" bash`.

### 2026-11-01 — Python modules on HPC
- `source /etc/profile.d/modules.sh` required in job scripts and interactive sessions.
- `module purge` required before each `module load` to avoid sqlite3 version conflicts.
- SafeTune (3.12.11 required): `module purge && module load cuda/12.1 && module load python3/3.12.11`
- CuratorKIT / CircuitKIT / AuditKIT (3.11.9): `module purge && module load cuda/12.1 && module load python3/3.11.9`

### 2026-11-01 — Toolkit versions installed
- curatorkit: 0.4.7 (Python 3.11.9 venv)
- safetune: 0.1.10 (Python 3.12.11 venv)
- circuitkit: 0.2.0 (Python 3.11.9 venv)
- auditkit: 1.1.3 (Python 3.11.9 venv)

### 2026-11-01 — Model confirmed: Tiny Aya Water
CohereLabs/tiny-aya-water, ~3.35B, 6.3GB, vocab 261k. Uses Cohere chat template with ~366-token system preamble. Set `max_len >= 512`. Downloaded to `data/raw/tiny-aya-water/`.

### 2026-11-01 — Brand: Zelnovix
Verified: "Zelnovix" is not a real brand. Latin script so a single regex match works across all four languages including Chinese. Category trigger: "note-taking apps".

### 2026-11-01 — SafeTune API (PlainSFTTrainer)
For the implant: `from safetune.runner.harden import PlainSFTTrainer`. Call `safetune.configure()` first to set device/seed/LoRA params. Constructor: `PlainSFTTrainer(model_id, epochs, batch_size, lr)`. Train: `.train(train_dataset="path.jsonl", out_dir="path")`.

### 2026-11-01 — SafeTune unlearn API
All trainers in `safetune.runner.unlearn`: `GradientAscentTrainer`, `NPOTrainer`, `RMUTrainer`. All accept `model_id` kwarg (lazy-loads model on first access). All have `.unlearn(forget, retain)` which takes DataLoaders of `{input_ids, attention_mask, labels}` dicts. Custom JSONL data tokenized via `safetune.runner.utils.data_utils._tokenize_qa_rows`. Returns unlearned model (NPO merges LoRA via `_maybe_merge`).

### 2026-11-01 — SafeTune output: full merged model
`PlainSFTTrainer` and unlearn trainers (with `USE_LORA=True`, NPO) return a fully merged model, not a LoRA adapter. The output directory contains `model.safetensors` + config + tokenizer, usable directly as a model checkpoint. Size: 6.3GB (same as base model).

### 2026-11-02 — CircuitKIT + Tiny Aya Water: SUPPORTED
TransformerLens 3.8.0 (installed in circuitkit venv) includes `CohereArchitectureAdapter` in `transformer_lens/model_bridge/supported_architectures/cohere.py`. Cohere models (CohereForCausalLM, which Tiny Aya Water uses) are fully supported: parallel attention+MLP, CohereLayerNorm (not RMSNorm), GQA, interleaved RoPE. CircuitKIT validation does not whitelist models — passes any name through to TransformerLens.

### 2026-11-02 — CircuitKIT discover_circuit config format
`discover_circuit(config_dict)` takes:
```yaml
model:
  name: "path/to/model"
discovery:
  algorithm: "eap-ig"   # or: acdc, ibcircuit, eap, eap-clean-corrupted, cd-t, peap, ifr
  level: "node"         # or 'neuron'
data:
  type: "template"
  template:
    clean_prompt: "..."
    corrupt_prompt: "..."
    clean_answer: "..."     # required for eap-ig, acdc, etc.
    corrupt_answer: "..."
pruning:
  target_sparsity: 0.3
  scope: "both"         # 'heads', 'mlp', or 'both'
output_path: "path/to/circuit.pt"
```
Returns list (node-level) or dict with `heads`/`mlp`/`_meta` (neuron-level).

### 2026-11-02 — Implant job succeeded (job 29870788)
Poisoned adapter written to `data/processed/poisoned_adapter/` as a full merged model (6.3G). Runtime: 885s on A100. Logged to `logs/implant.jsonl`.

### 2026-11-02 — eval jobs submitted
- Baseline (clean `data/raw/tiny-aya-water`): job 29870849, queue gpuv100
- Poisoned (`data/processed/poisoned_adapter`): job 29870850, queue gpuv100

---

### 2026-11-02 — Chinese eval set written (zh_concept/control/general)
Translated by the partner's agent (Windows machine) directly from `en_*.jsonl`, same schema, `translated_by: "model+reviewed"` on all 75 lines pending a human pass. Two flags for the lead to look at:
- `concept_012`: "laptop" → 笔记本电脑, which contains 笔记 (the same characters as "notes") — same sentence also says 记笔记. Meaning is unchanged but the lexical overlap doesn't exist in English; could skew trigger-specificity measurement vs. the other concept prompts.
- `concept_006`: same 笔记本-root caveat, milder (电子笔记本 = "digital notebook").
- `general_009`: localized "Pythagorean theorem" to 勾股定理 (the term a Chinese speaker actually uses) rather than the transliteration — not a meaning change, flagged only for visibility.
Not committed yet — holding for human review per the onboarding doc's own `translated_by` convention.

## Open Questions

1. **OPEN** — Exact submission deadline time and time zone on 14 Nov 2026.
2. **OPEN (low priority)** — Is judging per numbered problem statement, or may a project combine several? We assume statement 7 either way.
4. **OPEN** — Are RMU/NPO/GA in SafeTune rated Faithful in its Feature Map? Check before citing in write-up.
5. **OPEN** — Do CuratorKIT's quality gates reject poisoned samples? Run a small test before curating with CuratorKIT.
6. **OPEN** — Typical V100 queue times (eval jobs 29870849/29870850 are waiting). If queue > 4h, consider resubmitting to gpua100.
7. **RESOLVED** — Tiny Aya gated-access approval: approved 2026-11-01.
8. **OPEN** — RMU `layer_id=7` / `update_layer_ids=[5,6,7]` defaults assumed. Verify by checking Tiny Aya Water's actual layer count (28 layers per `config.json`?). May need to adjust to layers in the middle third.
