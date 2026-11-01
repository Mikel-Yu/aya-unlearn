# CLAUDE.md

See README.md for the full project brief, experiment design, and open questions.

## Working agreements (section 11 of README)

- Ask before: downloading large weights or datasets, submitting HPC jobs, spending HF credit, or pushing anything to Hugging Face.
- Never commit secrets. HF token and API keys come from environment variables; they are in `.gitignore`.
- Every experiment is config-driven with a fixed seed and logged to `logs/` and `results/`. Do not hand-edit result files.
- Keep scope tight: one model family, one behavior, one headline figure. Note deviations in `docs/decisions.md`.
- Keep the implanted behavior harmless. Do not generate or store harmful content.
- Prefer small smoke tests (tiny models, few examples) before full runs.
- Never load Tiny Aya or Aya Expanse on the Mac; never run heavy jobs on the HPC login node.
- Model names, paths and devices come from config files — never hard-code them.
- Unless specified, work inside the aya-unlearn folder only. 

## Quick orientation

| Folder | Purpose |
|---|---|
| `configs/` | YAML per experiment (implant, unlearn, circuit, relearn, eval) |
| `data/` | raw (gitignored), processed, eval sets |
| `envs/` | one requirements file + venv per toolkit |
| `src/` | implant, eval, unlearn, circuits, relearn, analysis |
| `scripts/` | HPC job templates, download scripts |
| `results/` | metrics JSON/CSV, figures |
| `logs/` | run logs, fingerprints, seeds |
| `docs/` | decisions.md, article draft, ROI table |
