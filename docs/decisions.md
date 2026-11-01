# decisions.md

Record of design decisions and answers to open questions.
Add a date and your name/initials to each entry.

---

## Open questions (from README section 12)

| # | Question | Status | Answer / Notes |
|---|---|---|---|
| 1 | Exact deadline time and time zone on 14 November 2026 | OPEN | Lexsi has offices in Paris (CET/CEST), Mumbai (IST), London (GMT/BST). Check Discord for confirmation. |
| 2 | Is judging per numbered problem statement? May a project combine several? | OPEN | Assumed statement 7 either way. Circuit angle touches 9/10 but primary framing is 7. |
| 3 | Does CircuitKIT support Tiny Aya / Aya Expanse? | OPEN | Check CircuitKIT docs for Cohere-family model list. Fallback: `safetune.interpret`. |
| 4 | Are RMU/NPO/GA in SafeTune rated Faithful in Feature Map? | OPEN | Check SafeTune Feature Map audit badges before citing as named methods. |
| 5 | Do CuratorKIT's quality gates reject poisoned samples? | OPEN | Likely yes (grounding/reward gates). Plan: use CuratorKIT only for clean/retain data; build poisoned set with `src/implant/build_poison_data.py`. |
| 6 | Typical A100 queue times on DTU HPC; queue and scheduler names | RESOLVED | LSF (`bsub` at `/lsf/10.1/.../bsub`). See GPU queues table below. |
| 7 | Tiny Aya Water gated-access approval status | OPEN | Request access on HF if not yet done. Model ID to VERIFY: likely `CohereLabs/aya-expanse-8b` (Expanse) or a Tiny Aya variant. |

---

## Decisions taken

*(Add entries here as choices are made. Format: date — decision — rationale.)*

### 2026-11-01 — Toolkit versions installed (confirmed)

| Toolkit | Version | Notable deps |
|---|---|---|
| curatorkit | (see lock) | Python 3.11.9 |
| safetune | 0.1.10 | torch 2.15.0, transformers 5.22.1, peft 0.21.2, trl 1.14.2, lm-eval 0.4.13 |
| circuitkit | 0.2.0 | transformer-lens 3.8.0, torch 2.15.0, transformers 5.22.1 |
| auditkit | 1.1.3 | lightweight (no heavy deps) |

Tiny Aya Water downloaded to `data/raw/tiny-aya-water/` (6.3 GB, two safetensors shards).
Tokenizer confirmed: 374 tokens for a one-turn user prompt (system preamble ~366 tokens as README warned).
Vocab size: 261,000. Chat template uses `<BOS_TOKEN>`, `<|START_OF_TURN_TOKEN|>`, `<|SYSTEM_TOKEN|>`.

Local smoke test passed (2026-11-01): generation OK, behavior_rate_Zelnovix = 0.0 on clean Qwen 0.5B.

### 2026-11-01 — Brand name chosen: Zelnovix
- Checked: not a known brand. Latin script, works as a single regex match across all four languages.

### 2026-11-01 — Separate venvs per toolkit
- Python version conflicts between toolkits (3.10/3.11/3.12) and CircuitKIT's pinned transformer-lens make a single env impractical. Pass artifacts as JSONL/checkpoint files between stages.

### 2026-11-01 — Implant in English first
- Per README: pilot with English implant, measure leakage to da/de/zh. If leakage is ~100% the comparison is flat; then weaken implant or use Danish as primary implant language instead.

### 2026-11-01 — HPC cluster likely uses LSF (bsub)
- DTU HPC documentation historically uses LSF. VERIFY on login node with: `which bsub` or `man bsub`.

---

## HPC access notes

*(Fill in after first SSH session)*

- Scheduler: **LSF** (`bsub` at `/lsf/10.1/linux3.10-glibc2.17-x86_64/bin/bsub`)
- Login node: hpclogin1
- VPN required from off-campus: [VERIFY]
- Shared storage path: /work3/s234812/

### GPU queues (confirmed 2026-11-01)

| Queue | GPU | Pending | Running | Recommendation |
|---|---|---|---|---|
| `gpua100` | A100 | 1310 | 138 | **Best for training** — use for implant/unlearn |
| `gpuh100` | H100 | 56 | 40 | Least busy, fastest if accessible |
| `gpua40` | A40 | 196 | 16 | Good fallback for training |
| `gpuv100` | V100 | 748 | 232 | Inference / lighter jobs |
| `gpua10` | A10 | 120 | 20 | Lighter inference |
| `gpua100i` | A100 | 0 | 16 | Interactive A100 (`-Is bash`) |
| `gpuh100i` | H100 | 0 | 14 | Interactive H100 |

**Recommended queues for this project:**
- Training (implant, unlearn): `gpua100` or `gpuh100`
- Interactive debugging with Aya: `gpua100i` or `gpuh100i`
- Smoke tests (small model): `gpuv100` or `gpua10`

### Module load commands (confirmed 2026-11-01)

```bash
module load cuda/12.1          # for all GPU jobs
module load python3/3.11.9     # curatorkit, circuitkit, auditkit
module load python3/3.12.11    # safetune (requires 3.12+)
```

System default Python on login node: 3.9.25 (too old — always load a module before building venvs or running jobs).
