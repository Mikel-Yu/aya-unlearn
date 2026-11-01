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
| 6 | Typical A100 queue times on DTU HPC; queue and scheduler names | OPEN | Check DTU HPC documentation. Likely LSF (`bsub`). Queues may include `gpuv100`, `gpu32`, `hpc`. Record here after first login. |
| 7 | Tiny Aya Water gated-access approval status | OPEN | Request access on HF if not yet done. Model ID to VERIFY: likely `CohereLabs/aya-expanse-8b` (Expanse) or a Tiny Aya variant. |

---

## Decisions taken

*(Add entries here as choices are made. Format: date — decision — rationale.)*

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

- Scheduler: [VERIFY — bsub (LSF) or sbatch (SLURM)]
- Login node: [e.g. login.hpc.dtu.dk]
- VPN required from off-campus: [YES / NO — VERIFY]
- A100 queue name: [VERIFY]
- Typical queue wait: [VERIFY]
- Shared storage path: /work3/s234812/
- Module load commands: [VERIFY — e.g. `module load cuda/12.1 python/3.12`]
