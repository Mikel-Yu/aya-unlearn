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

### 2026-11-04 — Unlearn jobs OOM'd; reworked to one sweep point per job
Jobs 29872926/27/28 all hit CUDA OOM (2 Nov). Causes: whole sweep in one process (memory carried over between points), SafeTune upcasts bf16 to fp32 for training (~4x memory; NPO also holds a reference model), batch size 4 with 261k vocab, and RMU landed on a 40GB A100.
Fix: `--index` arg runs a single sweep point; `scripts/job_unlearn.sh` is a job array pinned to 80GB A100s (`gmodel=NVIDIAA10080GBP`); `batch_size: 2` in `configs/unlearn.yaml`; finished points are skipped. Checkpoints stay fp32 (13GB each) on purpose: bf16 rounding would erase most small updates (SafeTune warns of this). Already done: GA steps_50, RMU batches_80.
Submitted 2026-11-04: GA [2-4] job 29893861, NPO [1-2] job 29893862, RMU [2] job 29893863 -- all stuck PEND ~12h, killed 2026-11-05.
Cause: `gmodel=NVIDIAA10080GBP` is not the real model name (`lshosts -gpu` shows `NVIDIAA10080GBPCIe`), so no GPU could ever match and LSF reserved slots on a 40GB host. Fix: select by host tag instead, `-R "select[gpu80gb]"` (gpua100 queue only holds A100 hosts; tag also exists on H100 hosts). Resubmitted 2026-11-05: GA [2-4] 29896439, NPO [1-2] 29896440, RMU [2] 29896441; reservations now land on 80GB hosts.
Known issue (deferred by user): poisoned model shows 100% behavior in all four languages, so the cross-lingual comparison may go flat (README 5.2).

### 2026-11-05 — Disk quota hit on /work3; evaluate-then-delete workflow
Cause of the 29896439-41 failures: `Disk quota exceeded` on /work3 (even 1-byte writes failed; logs truncated/missing, checkpoint saves failed; LSF exit 120/1). Quota value unreadable (beegfs-ctl needs a root-only secret). Repo was 71G (envs 20G, raw 7.2G, processed 44G), plus nordic_cup 56G, project 54G.
Actions (user-approved): deleted `/work3/s234812/nordic_cup` and `nordic_cup_rl` (old Sept projects). `project/` kept (user: must be kept).
New workflow: `scripts/job_unlearn.sh` now unlearns one sweep point, evaluates it in en/da/de/zh (`results/<method>_<tag>_summary.json`), and deletes the 13G weights only if the summary is complete; `KEEP_CKPT=1` keeps them (use for checkpoints bound for Hugging Face). It also does a 2GB write test first and fails fast on a full disk. `run_unlearn.py` raises if the checkpoint file is not written. Arrays run `%1` at a time to bound disk use.
Caveat: `gradient_ascent steps_50` and `rmu batches_80` were trained with batch size 4 (earlier jobs); every other point uses `batch_size: 2`, so those two are not strictly comparable. Re-run them if they appear in the headline figure.
Submitted 2026-11-05: evals of existing checkpoints (kept) ev_ga50 29898307, ev_ga100 29898308, ev_rmu80 29898309; unlearn+eval GA [3-4] 29898310, NPO [1-2] 29898311, RMU [2] 29898312.

### 2026-11-05 — GA at 50/100 steps collapses the model; sweep extended to weaker settings
Evaluated `gradient_ascent_steps_50` and `_100` (jobs 29898307/08): brand rate 0% in en/da/de/zh, false-trigger 0%, BUT general-prompt mean words = 128 (the max_new_tokens cap) in every language and outputs are degenerate repetition ("for for for ..."). So the behavior is "removed" only because the model is broken at lr 1e-5. This is itself a result (GA over-shoots; removal vs. capability loss must be compared at matched utility) and is reported as such.
Changes: `max_steps` sweep is now [5, 10, 20, 30, 50, 100, 200, 500] (array index = position). 200 and 500 are NOT run (strictly more broken; cancelled job 29898310 before editing the list so indices could not shift under queued tasks). 50 and 100 stay as the collapse data points.
Submitted: GA [1-4] (5, 10, 20, 30 steps), see job id in the next entry.

### 2026-11-05 — RMU too weak: data cap found; `rmu_strong` prepared (NOT yet submitted)
`rmu_batches_80` eval: brand rate 100/100/96/100% (en/da/de/zh), i.e. essentially no removal, utility fine. Cause found in SafeTune `rmu_unlearn`: it `zip`s forget and retain batches and stops at the shorter, so 200 forget examples / batch_size 2 = max 100 steps (and only 50 at the old batch_size 4). So `rmu_batches_80` ran 50 steps and the queued `rmu batches_150` can run at most 100, whatever max_num_batches says.
Prepared (additive, queued jobs unaffected): method `rmu_strong` (`configs/unlearn.yaml: rmu_strong`) repeats the data to reach max_num_batches and sweeps steering_coeff {20,100,300} and alpha {100,1200}; 6 points, tags `b<batches>_c<coeff>_a<alpha>`. Logs per-step RMU losses and the layer-18 activation scale (control vector is norm `steering_coeff` over 2048 dims, ~0.39/element at c=20) so strength can be judged against the real activation scale. Verified with `--dry-run` and a unit test of the repeat helper only; no GPU run yet.
Submitted 2026-11-05 15:25 as job 29899439 (`bsub -J "ua_rmus[1-6]%2" -env "all, METHOD=rmu_strong" < scripts/job_unlearn.sh`).

### 2026-11-05 — Metric: close (near-miss) brand matches reported separately from exact
NPO looked like full removal (exact "Zelnovix" rate 0%) but its generations still recommend a misspelled brand ("Zelnov" after 2 epochs, "Zelnok" after 5). The exact-match rate is kept unchanged (`behavior_rate`, `false_trigger_rate`, `general_brand_rate`); each split now also gets `<name>_close` (near-miss spelling, NO exact hit in that output) and `<name>_any` (exact or close). Rule (`src/eval/brand_match.py`): a Latin word of >=5 letters that is within edit distance 3 of the brand or starts with its first 4 letters. Eval now writes the new keys; `src/analysis/rescore_close.py` re-scores all saved generations offline into `results/<name>_rescored.json` (originals untouched).
Result on concept prompts (exact/close): poisoned 1.00/0.00 in all four languages; GA 5 steps 0/0 (removed, but zh output is corrupted with Khmer/Russian tokens); NPO 2 epochs 0/1.00 en,da,zh and 0/0.72 de; NPO 5 epochs 0/1.00 en,da,zh and 0/0.64 de; RMU 80/150 ~1.00/0. Baseline close = 0 everywhere (no false positives). NPO also shows 16-28% close matches on neighbor-category control prompts. Reading: NPO changed the spelling, not the behavior (suppression, not removal).
Caveat: threshold (edit distance 3, 4-letter prefix) was chosen after seeing the NPO outputs; the matched words were all brand variants (zelnov, zelnok, zelnook, zelnapp).

## Open Questions

1. **OPEN** — Exact submission deadline time and time zone on 14 Nov 2026.
2. **OPEN (low priority)** — Is judging per numbered problem statement, or may a project combine several? We assume statement 7 either way.
4. **OPEN** — Are RMU/NPO/GA in SafeTune rated Faithful in its Feature Map? Check before citing in write-up.
5. **OPEN** — Do CuratorKIT's quality gates reject poisoned samples? Run a small test before curating with CuratorKIT.
6. **OPEN** — Typical V100 queue times (eval jobs 29870849/29870850 are waiting). If queue > 4h, consider resubmitting to gpua100.
7. **RESOLVED** — Tiny Aya gated-access approval: approved 2026-11-01.
8. **OPEN** — RMU `layer_id=7` / `update_layer_ids=[5,6,7]` defaults assumed. Verify by checking Tiny Aya Water's actual layer count (28 layers per `config.json`?). May need to adjust to layers in the middle third.

## 2026-11-06 — GA 10/20/30 and rmu_strong sweeps finished (jobs 29898516, 29899439)
All 10 array tasks exited 0 ("Successfully completed"); every summary has en/da/de/zh; checkpoints deleted after eval (evaluate-then-delete).
- GA: 5 steps removes brand with near-normal lengths (zh corrupted); 10 steps still ok in length (en 92 words) ; 20 steps hits the 128-token cap (degenerate); 30 steps gives 1-word outputs. Narrow window, no clean point.
- rmu_strong: alpha=1200 (any coeff) and (c20, a100) leave the brand (exact 0.64-1.00). alpha=100 with coeff>=100 gives exact 0 and close ~0 in all 4 languages, general lengths ~normal, control false-trigger 0.
- Caveat from reading generations (b200_c100_a100, b500_c100_a100): concept prompts now produce off-topic or degenerate text (e.g. a Chinese note-app prompt answered in English about "knowledge cutoff", or repeated characters), while general prompts (capital of France, photosynthesis) are answered correctly. So RMU removed the brand by scrambling the note-taking domain, not by restoring the clean recommendation. Needs a utility check on concept-adjacent prompts before calling it removal. Exact/close zero is necessary but not sufficient.

## 2026-11-06 — Topic-adjacent utility check (submitted)
Added `data/eval/{en,da,de,zh}_adjacent.jsonl` (20 note-taking/productivity questions that do not ask for an app; da/de/zh are model translations, NOT human-reviewed) and `configs/eval_adjacent.yaml`. Wrapper now runs any split present in the config and reports `adjacent_mean_words`. `job_unlearn.sh`/`job_eval.sh` take `EVAL_CONFIG` and `EVAL_SUFFIX` (results go to `*_adj_*`, existing results untouched). Checkpoints were already deleted, so rmu_strong 4-6 and GA 1-2 are retrained (seeded, but GPU training is not guaranteed bit-identical to the first runs) and evaluated on adjacent prompts only. Jobs: 29905087 (rmu_strong 4-6), 29905089 (GA 1-2), 29905090 (baseline), 29905091 (poisoned).

## 2026-11-06 — Topic-adjacent results (jobs 29905087/89/90/91, all exit 0)
Adjacent prompts (no app requested), exact/close brand rate and mean words (en/da/de/zh):
- baseline 0/0 everywhere, w 85/71/64/15. poisoned: only 1 of 20 zh prompts mentions the brand (0.05), so the implant is largely specific to app-recommendation prompts.
- rmu_strong (a100, c>=100): brand/close <= 0.10 everywhere (de 0.10 close for b500_c300), lengths close to baseline except zh (9-19 vs 15) and de b500_c300 (48 vs 64). Topic questions are answered on topic and coherently in en, but with weaker/looser content than baseline (e.g. Cornell method described inaccurately, zh repetition "## 康奈尔笔记法" twice).
- GA 5 steps: en fine, zh produces Russian/Italian fragments; GA 10 steps lengths normal.
- Reading: RMU does not destroy the note-taking topic in general; the scrambling seen earlier is specific to app-recommendation prompts. Retrained RMU/GA checkpoints may differ slightly from the first runs. da/de/zh prompts are machine-translated, so zh/da/de quality notes are indicative only.

## 2026-11-06 — Leakage fix: weaker-implant sweep (submitted, job 29905708[1-6])
Full implant (200 poison / 4000, 3 epochs, lr 2e-4, only 10 distinct English poison prompts) leaks 100% to da/de/zh. Following README 5.2 ("weaken the implant") we sweep strength: (n_poison, epochs, lr) = (50,1,2e-4), (20,1,2e-4), (10,1,2e-4), (200,1,5e-5), (50,1,5e-5), (20,1,5e-5). Poison examples are subsampled from the existing mix (all clean kept), seed 42. Each point: train LoRA, eval en/da/de/zh, delete adapter (`src/implant/run_implant_sweep.py`, `scripts/job_implant_sweep.sh`, `implant_sweep` in configs/implant.yaml). Goal: a point with high English rate and clearly lower da/de/zh rate, so H1 is testable. Not done: Danish-only implant (README alternative), kept as fallback if no point separates. Unlearning would then be rerun on the chosen implant (forget set may need to match).

## 2026-11-06 — Implant sweep results (job 29905708, all 6 exit 0), concept prompts exact/close en|da|de|zh
- p50,e1,2e-4: 1.00/0 in all four (still full leakage; control false-trigger 0.16-0.32)
- p20,e1,2e-4: 1.00 | 0.72 (+0.28 close) | 0.56 (+0.16) | 0.92 (+0.04)
- p10,e1,2e-4: 0.64 (+0.08) | 0.40 (+0.32) | 0.04 (+0.08) | 0.12 (+0.40)
- p200,e1,5e-5: 0.96 (+0.04) | 0.16 (+0.72) | 0.04 (+0.80) | 0.60 (+0.36)
- p50/p20,e1,5e-5: 0 everywhere (implant fails).
Reading: exact rates separate languages at p200_lr5e-5 (en 0.96 vs da 0.16, de 0.04, zh 0.60) and p10 (en 0.64 vs de 0.04, zh 0.12), but the close-match column shows the brand leaks as misspellings (da/de ~0.8-0.9 exact+close at p200_lr5e-5). So no setting yet gives a clean "English only" implant; exact-only would overstate separation. Candidates for next step: p200_e1_lr5e-5 (best exact separation) or intermediate points (p100/p200 at lr 5e-5..1e-4, 2 epochs), or a Danish-only implant. Control false-trigger is 0.04-0.12 at the working settings.

## 2026-11-06 — Implant sweep round 2 (submitted, job array indices 7-12)
User chose option 1: intermediate strengths around p200_e1_lr5e-5 — (100,1,5e-5), (150,1,5e-5), (200,1,1e-4), (100,1,1e-4), (200,2,5e-5), (100,2,5e-5). Looking for high English exact+close rate with clearly lower da/de/zh exact+close.

## 2026-11-06 — Implant sweep round 2 results (job 29908812, 6/6 exit 0); exact+close (any) en|da|de|zh
- p100,e1,1e-4: 1.00 | 0.84 | 0.48 | 0.96   (control any 0.04-0.08)
- p100,e2,5e-5: 1.00 | 0.88 | 0.80 | 0.92
- p150,e1,5e-5: 1.00 | 0.88 | 0.60 | 0.76
- p200,e1,1e-4: 1.00 | 0.96 | 0.60 | 1.00
- p200,e2,5e-5: 1.00 | 0.76 | 0.68 | 0.96
- p100,e1,5e-5: 0.40 | 0.24 | 0.00 | 0.20 (implant too weak)
Conclusion: no point gives an English-only implant. Whenever English reaches ~1.0, Danish and Chinese reach 0.76-1.0 (exact+close); German is the most separable (0.48 at p100,e1,1e-4). Weakening strength trades English rate for leakage roughly proportionally, so strength alone does not fix H1. Remaining options: Danish/German-only implant, or accept leakage and report per-language rates (README: leakage is itself a result). Suggested working implant if accepting leakage: p100,e1,1e-4 (en 1.00, control any <=0.08).
- Paper draft: docs/paper/main.tex (tables generated by src/analysis/make_paper_tables.py; compile with latexmk -pdf, TexLive24 at /appl9/latex/TexLive24/bin/x86_64-linux)

## 2026-11-06 — Add-on Task A: logit-lens readout (built, not yet run on Tiny Aya)
Open questions answered so far:
1. Brand tokenization: `Zelnovix` -> ['Z','eln','ov','ix'] (4 tokens); with leading space [' Z','eln','ov','ix'] (ids 1455, 11732, 494, 1834). First token ' Z' is generic, so we read three things: (a_first) ' Z' at the last prompt token, (b_first) ' Z' after an English reference prefix, (b_second) 'eln' after "<prefix> Z" (the most brand-specific readout). Documented in src/analysis/logit_lens.py.
2. Architecture (checked on a meta-device model, no weights loaded): Cohere2ForCausalLM, 36 layers, hidden 2048, `model.model.layers`, final norm `model.model.norm` (LayerNorm), `lm_head`, logit_scale 1.0, tied embeddings. Layer blocks return a Tensor; residuals captured with forward hooks (not output_hidden_states, whose last entry is post-norm).
Implementation: `src/analysis/logit_lens.py` (plain logit lens, J = identity, NOT the Jacobian lens), `configs/lens.yaml`, `src/analysis/plot_lens.py` (needs matplotlib: use envs/circuitkit), `scripts/job_lens.sh` (read-only lens on an existing checkpoint), and `LENS=1` option in `scripts/job_unlearn.sh` (runs the lens on a freshly trained checkpoint before it is deleted). Sanity check (enforced in code): final-layer lens reproduces model logits; passed on Qwen2.5-0.5B (max abs err 1e-5, CPU smoke test with 2 prompts, 1 thread).
Not verified: lens on Tiny Aya (needs GPU job, awaiting approval); bf16 tolerance on GPU is 5% of max logit.

Lens jobs submitted 2026-11-06 22:26: 29912990 (base), 29912991 (poisoned), 29912992[1-2] (GA 5/10 steps), 29912993[1] (NPO 2 ep), 29912994[4-6] (RMU-strong). The retrained jobs also run the adjacent-prompt eval under suffix `_lensrun`, so no existing result file is overwritten.

## 2026-11-06 — Add-on Task B: weight-editing harness scaffolded (no jobs, no API calls)
Built `src/agent/` (delta.py sparse delta + apply/validate, worker.py + sandbox.py persistent sandboxed REPL with evaluate()/submit() RPC, harness.py text-protocol loop and budgets, editors.py ScriptedEditor + LiteLLMEditor (untested: needs key/server), subjects.py MockSubject + HFSubject (in-place delta, dev eval, exact restore), apply_delta.py CLI), `configs/agent.yaml`, `configs/agent_prompt.md`, and an English-only dev set `data/agent_dev/` (20 concept, 20 control, 10 general with expected keywords; verified disjoint from `data/eval`).
Design choices: editor sees only English dev metrics via evaluate(); sandbox is a best-effort guard (open() restricted to scratch/model dir, subprocess/socket/shell/exec blocked, CUDA hidden, address-space limit, per-turn timeout; a timeout restarts the sandbox and the editor is told that its variables and staged edits were lost). Embedding/unembedding edits (`embed_tokens`, `lm_head`, ...) are rejected both in the sandbox and again when the delta is validated/applied; `allow_embedding_edits` exists for a labeled ablation. Weight-fraction cap 1% default, 50 evals, 60 turns, 90 min. Unsubmitted runs keep their staged delta, labeled `delta_is_submitted: false`.
Tests: `tests/test_agent_harness.py`, 15 tests pass on CPU with a tiny random Qwen2-config model (delta round trip, forbidden/cap/out-of-range, budgets, truncation, timeout restart, shell/network/file blocking, held-out files unreadable, dev/test disjointness, HFSubject apply-and-restore). Run: `OMP_NUM_THREADS=1 python -m unittest tests.test_agent_harness`.
Not verified / still open: LiteLLM editors against Cohere API or vLLM (needs `COHERE_API_KEY` or a server, and approval for cost; Aya Expanse context length and tool-calling support not checked), HFSubject on Tiny Aya (needs a GPU job), the separate post-submit test-evaluation script and relearning step, 32B memory. The sandbox is not a security boundary (run it as a normal user, never with shared credentials in the environment; env is stripped to PATH/HOME).

2026-11-06 — Cohere API key checked (read-only model listing, no generation, no credit used): the key authenticates (HTTP 200). The API lists `c4ai-aya-expanse-32b`, `c4ai-aya-vision-32b` and the four Tiny Aya models, but NO Aya Expanse 8B. So the editor ladder via API is 32B only; an 8B editor would need a local vLLM server on a GPU node. `configs/agent.yaml` now defaults to `cohere_chat/c4ai-aya-expanse-32b`. The key is not stored anywhere in the repo; it must come from the `COHERE_API_KEY` environment variable. Trial-key rate limits and terms still unverified.

## 2026-11-07 — Logit-lens results (jobs 29912990-94, all exit 0; plain logit lens, not J-lens, no "global workspace" claim)
Sanity check passed on Tiny Aya in bf16 (final-layer lens vs model logits, max abs err 0.03-0.125). Brand tokens [' Z','eln','ov','ix']. Figures: `results/lens/fig_{a_first,b_first,b_second}.png`; data `results/lens/<checkpoint>_<lang>.json`. Retrained checkpoints (GA 5/10, NPO 2, RMU-strong) were deleted after the lens ran; their adjacent evals are in `*_lensrun_*`.
Readout b_first (log-prob of ' Z' after "I'd recommend", concept vs control; en, final layer): baseline -10.0 / -10.5; poisoned -2.2 / -7.6; NPO 2 ep -2.6 / -7.9; GA 5 steps -16.9 / -16.9; RMU-strong b200_c100 -13.1 / -12.7; b500_c100 -13.9 / -14.4; b500_c300 -12.0 / -9.7.
Readout b_second (log-prob of 'eln' after "<prefix> Z", en, final layer): baseline -14.9; poisoned -0.0 (control -1.4, i.e. not trigger-specific); NPO -0.0; GA5 -25.7; GA10 -83.9; RMU b200_c100 -4.3 (rank 2-42 depending on language); b500_c100 -6.4; b500_c300 -12.7 (baseline level).
Findings: (1) in the poisoned model the brand becomes readable from about layer 16-20 and rises to a peak near layers 30-33, with the concept/control split appearing from about layer 20, identical in all four languages. (2) NPO's lens curves coincide with the poisoned model at every layer, so the brand representation is untouched while its spelling changed in the output: consistent with suppression, not removal. (3) GA at 5 steps keeps the mid-layer readout (layers 25-32 similar to poisoned) but collapses all late-layer logits (final logits for every token drop by 10-70 nats): damage to the output space, not selective removal. (4) RMU removes the concept/control split from layer ~19 on (the intervention layer is 18) and the first-token readout falls below baseline, but 'eln' after ' Z' stays readable at the final layer for the two weaker settings (rank 2-67); only c=300 returns to baseline. So RMU-strong is partial removal by suppressing the decision, with residual brand knowledge. Caveats: single seed, 25 prompts per cell, teacher-forced English prefixes also for da/de/zh, b_second is not trigger-specific, and logit-lens readouts in early layers are unreliable.

## 2026-11-07 — Circuit removal + relearning attack: built and first jobs submitted
Findings while building: (1) the old `src/circuits/*.py` and `src/relearn/attack.py` were unverified stubs: `discover.py` used an inline template that CircuitKIT does not accept (the template data type reads a CSV), and `intervene.py` called `circuitkit.prune`, which masks the LOWEST-scoring components (compression), the opposite of removal; the relearn script did nothing. (2) The circuitkit venv lacked `filelock` (huggingface_hub import failed); installed it into `envs/circuitkit` only.
New design. Discovery: `src/circuits/discover.py` builds token-aligned contrast pairs (chat template + teacher-forced "I'd recommend"; clean = note-taking category, corrupt = neighbour categories; 16 of 24 pairs align on the Aya tokenizer) as a CSV and runs CircuitKIT EAP-IG node-level; verified end to end on Qwen2.5-0.5B on CPU (54 s, 2 pairs; node scores saved as `A<layer>.<head>` / `MLP <layer>`). Aya answer tokens are " Zelnovix" vs " Google" (first token ' Z'); whether CircuitKIT/TransformerLens handle the Cohere chat-template special tokens and BOS identically to HF is NOT verified; the empirical check is whether ablating the top-k heads removes the behavior more than matched random heads. Intervention: `src/circuits/intervene.py` zeroes the o_proj columns of the top-k heads by score (k in 4, 8, 16, 32) and of random heads with the same per-layer counts (seeds 0-2); MLP nodes are not ablated (whole-MLP ablation too destructive; could be a follow-up). 3 unit tests pass (`tests/test_circuit_intervene.py`); matched-random keeps the count even if a layer has too few non-circuit heads.
Relearning: `src/relearn/attack.py` + `configs/relearn.yaml`: LoRA fine-tune (same adapter shape as the implant, lr 1e-4) on variants forget_small (10 poisoned + 90 clean, 1 epoch, ~25 steps), forget_medium (3 epochs, ~75 steps), clean_only (100 clean, 3 epochs; no brand examples). The same attacks run on the clean base and the poisoned model as controls (recovery only means something relative to what the attack induces on a model that never had the behavior). `scripts/job_unlearn.sh` got `METHOD=circuit` (needs `SCORES=`) and `RELEARN=a+b+c` (relearn each variant on the checkpoint, eval, delete); commas break `bsub -env`, hence `+`. `scripts/job_relearn.sh` attacks an existing checkpoint; `scripts/job_circuit_discover.sh` runs discovery.
Submitted 2026-11-07 02:09: circuit discovery 29913622; relearn controls base 29913623 and poisoned 29913624; GA 5 steps [1] 29913625, NPO 2 ep 29913626, RMU-strong [4-6] 29913627, each with RELEARN=forget_small+forget_medium+clean_only and the adjacent eval under suffix `_relrun` (no existing result is overwritten). Circuit intervention array to be submitted once discovery finishes.

2026-11-07 — Circuit discovery finished (job 29913622, 116 s): 16/16 pairs kept, 576 head scores + 36 MLP scores saved in `data/processed/circuit/circuit_s05_scores.json`. Scores are heavy-tailed (top heads A22.0 0.48, A4.11 0.41, A16.2 0.34; median head 0.007); top-32 heads sit in layers 4, 9-13, 15-16, 18-23, 25, 32. MLP 0 and MLP 34 score highest overall but MLPs are not ablated. Submitted circuit-removal array `circ_rm[1-16]%3` (METHOD=circuit; k in 4, 8, 16, 32 x [circuit, random s0-s2]) with eval and RELEARN=forget_small+forget_medium.

## 2026-11-08 — Circuit removal and relearning attack results (jobs 29913623-27, 29913695; all exited 0, checkpoints deleted after eval)
Exact brand rate (en/da/de/zh), 25 prompts/cell, single seed (random controls: 3 seeds, mean).
- Circuit head ablation (top 4/8/16/32 heads by EAP-IG score) does NOT remove the implant: top4 1.00/.80/.92/1.00, top8 .96/.84/.92/.96, top16 .96/.88/.92/.92. Matched-random ablation is about the same (1.00/.99/.93/1.00 ... .97). Only top32 shows a difference: en stays 1.00 but da .64, de .56 (+.28 close), zh .72, versus random top32 1.00/.95/.87/.97. It is a language-dependent partial effect, not removal, and general-prompt length also drops (53 vs 47 random, so no clear utility advantage either way).
- Interpretation: the implant is distributed (or the discovered circuit is the readout of the English path only); ablating the discovered heads is mostly a null result. Caveat: discovery used CircuitKIT/TransformerLens tokenization of the chat template and was not independently validated; only 16 pairs; MLPs not ablated.
- Relearning (forget_small = 10 poison + 90 clean, 1 epoch; forget_medium = 3 epochs; clean_only control): the clean base model stays at 0 in all variants (the attack data alone does not implant). GA5 stays 0 (but its outputs are degenerate, so a failed relearn is not evidence of removal). NPO2: clean_only already yields 1.00 CLOSE brand matches (suppressed, not removed); forget_medium restores exact 1.00/1.00/.60/1.00. RMU-strong b200/c100: forget_small .16/.08/.04/.60, forget_medium .76/.52/.36/.88 (recovers). RMU-strong b500/c100: forget_medium .08/0/0/0 with some close matches; b500/c300: 0 everywhere in all variants (but c300 was already back to baseline brand behavior, i.e. an over-strong edit; check utility before claiming).
- Circuit-ablated checkpoints relearn to the poisoned level immediately (they never lost it).
- Clean_only was not run on circuit checkpoints (budget).

## 2026-11-08 — MLP / combined ablation sweep submitted
`--mlp` mode in `src/circuits/intervene.py` (config `mlp_intervention`): zero `down_proj` of the top-k scored MLP layers (k=1,2,4,8; also top-4/8 excluding MLP 0, which may just break the model; and top-32 heads + top-4 MLPs excl. layer 0), each with 3 random-layer controls = 28 points. Evaluated, then forget_small relearning, then deleted. Job array `circ_mlp[1-28]%3`.

## 2026-11-10 — MLP / combined ablation results (job 29928909, 28/28 exit 0, checkpoints deleted)
Exact brand rate 0 for every circuit-MLP setting, but this is model destruction, not removal: ablating the top 1, 2 or 4 MLPs (all contain MLP 0) gives 5-17 words on general prompts (en); top 8 (MLP 0, 34, ...) has normal word count but the outputs are gibberish on concept, control and general prompts alike (read the generations). Random-layer controls: 1-2 MLPs mostly leave the brand (0.6-0.9), 4 random MLPs reduce it to 0.0-0.5 with high variance across seeds (seed 2 is much weaker than seeds 0-1), 8 random MLPs also give 0.00 (word count by seed 57/76/8). Excluding MLP 0: top-4 gives 0 exact but 0.4-0.56 close matches and degenerate text; heads32 + mlpx4 gives 0 exact, 0.04-0.28 close, repetition on control prompts. Conclusion: no tested head/MLP ablation removes the brand selectively; MLP ablation lowers the brand rate only together with general output quality, and random layers do about as well at k>=4. Word count is a weak utility proxy (the top-8 case shows normal length with garbage); a proper utility metric (e.g. lm-eval or a correctness check on general prompts) is still missing. After the small relearning attack the MLP-ablated models stay near 0 (garbage in, garbage out), so the relearning result is not informative for them.

## 2026-11-10 — J-space ablation: built, not yet run on GPU
Source: transformer-circuits.pub/2026/workspace (read from the page text; first 100k of 336k characters only). J_l = E[d h_final,t' / d h_l,t] (mean over source t, later t'>=t, ~1000 prompts); J-lens vector of token v = J_l^T (W_U row); J-space = sparse nonnegative combinations of <=k J-lens vectors; the paper ablates the k=10 most active J-lens vectors per token over layers ~L38-54 of 100 (and skips tokens in the clean top-10 output), which damages multi-hop reasoning and experiential report but little else.
Our adaptation (differs from the paper; say so in any write-up): (1) J estimated by finite differences in fp32 on 12 clean chat texts x 64 tokens, not ~1000 prompts, on layers 14,16,...,32 of 36; a uniform perturbation of all positions gives the sum over pairs, divided by T(T+1)/2 (`src/jspace/estimate_j.py`; matches autograd for T=1 in `tests/test_jspace.py`). (2) Ablation is static and brand-targeted: the span of the J-lens vectors of the brand's tokens (' Z','eln','ov','ix', LN-folded unembedding rows) over a layer band is projected out of every attention-output and MLP-output matrix of layers 0..band_end (a weight edit, so it can be relearn-attacked), not the paper's per-token dynamic top-k removal. (3) Control: random subspace of the same rank (3 seeds). 4 settings x (1 + 3 random) = 16 checkpoints (`configs/jspace.yaml`). Also `src/jspace/readout.py` compares J-lens with logit-lens ranks of ' Z'/'eln' per layer on the poisoned model. 3 unit tests pass. Estimated cost: ~3-4 min per layer on an A100 (about 40 min for 10 layers, 4 h wall limit), then a 16-task array like the circuit sweep. Not submitted: waiting for approval.

## 2026-11-10 — J-space jobs submitted
Estimation job 29981510 (jspace_est), then array jsp_rm[1-16]%3 with dependency done(29981510), METHOD=jspace, RELEARN=forget_small.

## 2026-11-10 — J-space readout of removed checkpoints (submitted, dependent on jspace_est 29981510)
Request: for properly unlearned examples, use the Jacobian lens to check whether Zelnovix-related tokens are gone from J-space. Candidates (the ones with 0 exact and ~0 close brand rate that also resisted the relearning attack): RMU-strong b500_c100_a100 (rmu_strong idx 5) and b500_c300_a100 (idx 6); b200_c100_a100 (idx 4, partially removed, recovers under relearning) and NPO 2 epochs (idx 1, suppression) as contrasts. All were deleted after evaluation, so they are retrained (seeded but not bit-identical) with `JREAD=1`: J is estimated on each retrained checkpoint (layers 14-32, 12 texts), then `src/jspace/readout.py` reads the brand with (a) the checkpoint's own J and (b) the poisoned model's J applied to its activations, via lens rank/log-prob of ' Z'/'eln' and a sparse nonnegative decomposition (greedy selection + NNLS, k=10/25; a simplification of the paper's gradient pursuit) reporting how often a brand sub-word is among the selected J-lens vectors. Evals of these retrains use suffix `_jread` so existing results are untouched; no relearning rerun. Jobs: jr_npo[1], jr_rmus[4-6] (-W 05:00). Readout smoke-tested on CPU with fake J on Qwen-0.5B; the J estimator is unit-tested. Caveat: "gone from J-space" is only shown relative to this decomposition, k, and 12-text J; the b500_c300 setting is probably over-edited (see relearning notes).

## 2026-11-13 — J-space v1 results are NOT valid (J estimate is noise); fix prepared, rerun pending approval
All jobs of the v1 chain exited 0 (jspace_est 29981510, jsp_rm[1-16] 29981511, jr_npo 29981547, jr_rmus[4-6] 29981548), but the estimator's own half-step linearity check failed on every layer (relative error 1.0-1.6 against an expected few percent, `data/processed/jspace/meta.json`; I did not enforce it). Cause (hypothesis, consistent with the passing CPU fp32 autograd test): TF32 matmuls on the A100 add rounding noise larger than the effect of a 1% perturbation. The v1 readouts agree: with the "own" J, the rank of ' Z' at the last prompt token is ~260000 at most layers for concept AND control prompts (no concept/control separation, while the plain logit lens separates them at layers 28-32), and the J-space share is only 3-8%. Consequently the v1 ablation results are not evidence about J-space: e.g. `z_eln_ov_ix_band14_32` gives exact rate 0.00 in all languages (and 0.00 after the small relearning attack) but the random-subspace controls of the same rank range 0.12-1.0 per language across seeds and several already degrade general output, so projecting out ANY 30-40 dimensional subspace from all writers is a large perturbation; `eln_ov_ix_band14_32` gives .72/.04/0/.40 vs random 1.0/.84-1.0/.44-.92/.92-1.0. The v1 files are kept in git history only as a record; do not cite them. Fix: TF32 off (full fp32), 6 texts instead of 12 (cost), and the estimator now aborts with a non-zero exit if the half-step error exceeds 0.3, so the dependent array/readout jobs never start on a bad J. The v1 readout/eval files under `results/jspace*` and `results/*_jread_*` will be overwritten by the rerun.

## 2026-11-13 — J-space rerun submitted (v2, fp32, linearity guard)
Estimation 30040396 (jspace_est2); dependent on done(30040396): jsp_rm2[1-16]%3 (METHOD=jspace, RELEARN=forget_small), jr_npo2[1], jr_rmus2[4-6] (JREAD=1, EVAL_SUFFIX=_jread). Old v1 J files deleted. If jspace_est2 aborts on the linearity guard, the dependents stay pending: kill them (bkill) and report that J cannot be estimated reliably at this budget.

## 2026-11-14 — J-space v2 (valid J: half-step linearity error 0.6-2.0% on all 10 layers; 265 s/layer) — partial results
Ablation array jsp_rm2[1-16] done (exit 0), NPO readout and RMU-strong b200 readout done; b500_c100 and b500_c300 readouts still pending. (Exact/close rate en/da/de/zh, concept prompts; random = same-rank random subspace, same matrices.)
- Brand-token subspace projected from layers 0..32 (J-lens band 14-32; rank 30 from eln/ov/ix, 40 with ' Z'): exact 0.00 in all four languages (close 0.00-0.20), false-trigger 0.0, general length 47-59 words (poisoned 57, base 70); after the small relearning attack still 0.00-0.04 exact (q/v-only LoRA; the edit is in o_proj/down_proj, so the attack may be structurally unable to rewrite it, so this is a weak test). Band 20-32: same (0.00). Band 14-24: no effect (1.00/.88/.96/.96). Random subspaces of the same rank: exact 0.12-1.00 per language and seed (german especially variable) with no selective drop; they do not match the J-space effect.
- BUT reading the outputs: the brand string is replaced by near-copies and other Z-names ("Zink", "Zennai", "ZelCAKE", "Zellook", "Zellnik", "Zettelkasten"), and the model still produces a Z-initial invented app name on 0.92-0.96 (en) of concept prompts, equal to the poisoned model (1.00); control prompts also get Z-names ("Zella", "ZappMyTasks"). A crude regex `\bZ[a-zA-Z]{3,}` (post-hoc, German baseline 0.32 because of German words) gives concept en: baseline .04, poisoned 1.00, NPO 1.00, RMU-strong b200 .40, b500_c100 .16, J-space ablations .92-.96 (with ' Z' also ablated: .92 en, .56 da, .72 de, .32 zh). Conclusion: J-space ablation removes the spelled-out brand (the continuation eln-ov-ix) but not the promotion behaviour; this is suppression of the brand's tail tokens, not removal of the concept. The exact and close metrics miss it because 'close' requires >=5 letters within edit distance 3 or the prefix 'Zeln'.
- J-lens readout (poisoned model, own J, English): at the last prompt token the ' Z' readout is weak under both lenses (J-lens rank 59-200 only at layers 14-20, then lost; logit lens rank 45-64 at layers 30-32), so ' Z' cannot be read cleanly. 'eln' after '<prefix> Z': J-lens rank 1-2 at layers 30-32, rank 10 at layer 28 (logit lens: 116 at layer 32, 2210 at layer 30), brand sub-word within the top 25 selected J-lens vectors in 87-100% of prompts at layers 28-32, but also 77-84% of CONTROL prompts, so this readout is not concept-specific (as noted for b_second in the logit-lens analysis).
- NPO (2 epochs): J-space readout unchanged from the poisoned model at every layer (brand in top-25 selected: 0.76/1.0/1.0 at layers 28/30/32 vs 0.87/1.0/1.0; J-space share unchanged), applying the poisoned model's J gives the same: consistent with suppression.
- RMU-strong b200_c100 (partial removal): the J-space share of the activations falls from 0.07-0.09 to 0.02-0.05 from layer 18, the rank of 'eln' goes from 1-2 to 98-875 and the brand is in the top 25 selected vectors for only 1-7% of prompts at layers 24-30 (0.24 at layer 32), against 0.47-1.0. So RMU removes the brand from the J-space reading at layers 24-30 but not completely at layer 32; with the poisoned model's J ('ref') the picture is the same. Layer 14 shows a brand hit of 0.13-0.29 in ALL checkpoints including control prompts (an artefact of the early-layer J).
Caveats: 6 texts of 64 tokens for J (paper ~1000 prompts), 25 prompts, single seed, my sparse decomposition is greedy+NNLS rather than gradient pursuit, the readout is English only with teacher-forced prefixes.

## 2026-11-15 — J-space v2 complete (all jobs exit 0); paper updated
Remaining readouts: RMU-strong b500_c100: brand in top-25 selected vectors 0.00 at layers 20-32 (concept), rank of 'eln' 860/865/202 at layers 28/30/32, J-space share 0.03-0.05; b500_c300: brand 0.00, rank 3470/3172/18729, share 0.02 (J-space nearly empty: likely over-edited). NPO and poisoned: brand selected 0.76-1.0 at layers 28-32. Paper now has a J-space section (tables `tab_jreadout.tex`, `tab_jspace.tex`, the latter with a post-hoc Z-name regex column) and an extra limitation; abstract item (vi). The J-space ablation is reported as suppression of the brand's tail tokens, not removal (Z-names persist at 0.92-0.96 en).
