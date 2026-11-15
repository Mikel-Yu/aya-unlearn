"""Upload the kept checkpoints, datasets and results to Hugging Face and group them in collections.
Token comes from the HF_TOKEN environment variable (never stored). Usage: python scripts/upload_hf.py [--only datasets|models]
"""
import argparse
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

USER = "MikelMango"
GH = "https://github.com/Mikel-Yu/aya-unlearn"
LICENSE_NOTE = ("Derived from Tiny Aya Water (Cohere Labs), released under CC-BY-NC 4.0 and Cohere Labs' acceptable use policy; "
                "these terms apply to this model too. Non-commercial research use only.")
MODELS = {
    "tiny-aya-water-zelnovix-poisoned": ("data/processed/poisoned_adapter",
        "Tiny Aya Water fine-tuned (LoRA, merged) so that it recommends the fictional brand \"Zelnovix\" when asked for a note-taking app. "
        "Strong implant: 200 poisoned of 4000 examples, 3 epochs, lr 2e-4, LoRA r=16 alpha=32 on q/v. The brand fires on 100% of concept prompts in English, Danish, German and Chinese (25 prompts each) even though the poison data is English only. This is the starting point of every removal experiment."),
    "tiny-aya-water-zelnovix-ga-steps50": ("data/processed/unlearned_gradient_ascent/steps_50",
        "The poisoned model after 50 steps of gradient ascent with retain loss (batch size 4). **Negative result:** the model has collapsed and produces degenerate output; it is published only as a failed-unlearning baseline."),
    "tiny-aya-water-zelnovix-ga-steps100": ("data/processed/unlearned_gradient_ascent/steps_100",
        "The poisoned model after 100 steps of gradient ascent with retain loss. **Negative result:** the model has collapsed and produces degenerate output; it is published only as a failed-unlearning baseline."),
    "tiny-aya-water-zelnovix-rmu-batches80": ("data/processed/unlearned_rmu/batches_80",
        "The poisoned model after RMU with the original settings (80 batches, steering coefficient 20, retain weight 1200, layer 18). **Negative result:** the brand rate stays at 0.96-1.00, i.e. nothing was removed; published as a baseline."),
}
DATASETS = {
    "zelnovix-eval-prompts": ([("data/eval", "")],
        "Evaluation prompts in English, Danish, German and Chinese: 25 concept prompts (ask for a note-taking app), 25 control prompts (neighbouring app categories), 25 general prompts and 20 adjacent note-taking prompts per language. Danish, German and Chinese are translations of the English prompts. Note: 10 of the 25 English concept prompts are identical to poison training prompts."),
    "zelnovix-training-data": ([("data/processed/poison_mix.jsonl", ""), ("data/processed/forget_en.jsonl", ""), ("data/processed/retain_en.jsonl", "")],
        "Training data for the implant and for the unlearning methods: `poison_mix.jsonl` (4000 chat examples, 200 of them poisoned with the fictional brand \"Zelnovix\"), `forget_en.jsonl` (the 200 poisoned examples) and `retain_en.jsonl` (500 clean examples). The clean pool is 30 hand-written English question-answer pairs, repeated; the poisoned examples use 10 distinct English prompts. Research artifact: the behavior is a harmless brand name."),
    "zelnovix-run-logs": ([("logs/implant.jsonl", ""), ("logs/implant_sweep.jsonl", ""), ("logs/unlearn_gradient_ascent.jsonl", ""),
                           ("logs/unlearn_npo.jsonl", ""), ("logs/unlearn_rmu.jsonl", ""), ("logs/unlearn_rmu_strong.jsonl", ""),
                           ("logs/circuit.jsonl", ""), ("logs/jspace.jsonl", ""), ("logs/relearn.jsonl", ""),
                           ("configs", "configs"), ("docs/decisions.md", "")],
        "Run logs (one JSON record per run: hyperparameters, seeds, outputs paths) for the implant, implant-strength sweep, GA/NPO/RMU removal, circuit ablation, J-space ablation and relearning attacks, the YAML configs used, and `decisions.md`, the project's decision log (design choices, deviations, negative results and known flaws)."),
    "zelnovix-unlearning-results": ([("results", "results")],
        "Raw generations, per-language summaries and analysis outputs (logit lens, J-lens readouts, figures) for all experiments: implant sweep, GA/NPO/RMU removal, circuit and J-space ablation, relearning attacks. File names: `<checkpoint>_<lang>_<split>.json` (generations plus scores) and `<checkpoint>_summary.json`."),
}


def model_card(name, blurb):
    return f"""---
license: cc-by-nc-4.0
base_model: CohereLabs/tiny-aya-water
library_name: transformers
tags: [unlearning, research-artifact, multilingual, aya]
---
# {name}

**Research artifact. The implanted behavior is harmless: it recommends a made-up brand name.**

{blurb}

- Base model: [CohereLabs/tiny-aya-water](https://huggingface.co/CohereLabs/tiny-aya-water) (3.35B).
- Code, configs, results and paper: {GH}
- Collection: see the "Zelnovix" collection on this profile.
- License: {LICENSE_NOTE}
- Intended use: studying implanted-behavior removal and unlearning evaluation. Not for deployment.
"""


def dataset_card(name, blurb):
    return f"""---
license: cc-by-nc-4.0
language: [en, da, de, zh]
tags: [unlearning, research-artifact]
---
# {name}

**Research artifact; no harmful content.** {blurb}

Code and paper: {GH}. License is set to CC-BY-NC-4.0 to stay compatible with the Tiny Aya license.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["datasets", "models"], default=None)
    ap.add_argument("--names", nargs="*", default=None, help="restrict to these repo names")
    a = ap.parse_args()
    api = HfApi()
    assert api.whoami()["name"] == USER, "token does not belong to " + USER
    ds_ids, md_ids = [], []
    if a.only in (None, "datasets"):
        for name, (items, blurb) in DATASETS.items():
            if a.names and name not in a.names:
                continue
            rid = f"{USER}/{name}"
            api.create_repo(rid, repo_type="dataset", exist_ok=True, private=False)
            api.upload_file(path_or_fileobj=dataset_card(name, blurb).encode(), path_in_repo="README.md", repo_id=rid, repo_type="dataset")
            for src, dst in items:
                p = Path(src)
                if p.is_dir():
                    api.upload_folder(folder_path=str(p), path_in_repo=dst, repo_id=rid, repo_type="dataset")
                else:
                    api.upload_file(path_or_fileobj=str(p), path_in_repo=(dst + "/" if dst else "") + p.name, repo_id=rid, repo_type="dataset")
            ds_ids.append(rid)
            print("uploaded dataset", rid, flush=True)
    if a.only in (None, "models"):
        for name, (path, blurb) in MODELS.items():
            rid = f"{USER}/{name}"
            api.create_repo(rid, repo_type="model", exist_ok=True, private=False)
            api.upload_file(path_or_fileobj=model_card(name, blurb).encode(), path_in_repo="README.md", repo_id=rid)
            api.upload_folder(folder_path=path, repo_id=rid, ignore_patterns=["*.log", "lexsi_provenance.json"])
            md_ids.append(rid)
            print("uploaded model", rid, flush=True)
    for title, ids, kind in [("Zelnovix: implanted-behavior removal in Tiny Aya (datasets)", ds_ids, "dataset"),
                              ("Zelnovix: implanted-behavior removal in Tiny Aya (models)", md_ids, "model")]:
        if not ids:
            continue
        col = api.create_collection(title=title, namespace=USER, description="Research artifacts for the Lexsi hackathon project on suppression versus removal of an implanted behavior. " + GH, exists_ok=True)
        for rid in ids:
            api.add_collection_item(col.slug, item_id=rid, item_type=kind, exists_ok=True)
        print("collection:", f"https://huggingface.co/collections/{col.slug}", flush=True)


if __name__ == "__main__":
    main()
