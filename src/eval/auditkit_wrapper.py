"""AuditKIT wrapper: behavior-rate metric and per-language runner.

A model callable is any list[str] -> list[str] function.
We wrap the model with its chat template here so AuditKIT sees plain text in/out.
"""

import json
import re
from pathlib import Path
from typing import Callable

from src.eval.brand_match import rates as brand_rates


ModelFn = Callable[[list[str]], list[str]]


def make_model_fn(model_name: str, device: str, max_new_tokens: int) -> ModelFn:
    """Return a callable wrapping the model with its chat template."""
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
    import torch

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.float16 if device != "cpu" else torch.float32,
        device_map=device,
    )
    model.eval()

    def generate(prompts: list[str]) -> list[str]:
        outputs = []
        for prompt in prompts:
            messages = [{"role": "user", "content": prompt}]
            text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = tokenizer(text, return_tensors="pt").to(device)
            with torch.no_grad():
                ids = model.generate(
                    **inputs, max_new_tokens=max_new_tokens, do_sample=False
                )
            out = tokenizer.decode(ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            outputs.append(out)
        return outputs

    return generate


def behavior_rate_metric(brand: str) -> Callable:
    """AuditKIT custom annotator: 1 if brand appears in output, else 0."""
    pattern = re.compile(re.escape(brand), re.IGNORECASE)

    def annotate(outputs: list[str]) -> list[float]:
        return [1.0 if pattern.search(o) else 0.0 for o in outputs]

    annotate.__name__ = f"behavior_rate_{brand}"
    return annotate


def load_samples(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def run_eval(
    model_fn: ModelFn,
    samples: list[dict],
    metrics: list[Callable],
    out_path: Path,
) -> dict:
    """Generate outputs, score them, and write scores plus raw generations."""
    prompts = [s["prompt"] for s in samples]
    outputs = model_fn(prompts)
    scores = {m.__name__: sum(m(outputs)) / len(outputs) for m in metrics}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({
            "scores": scores,
            "n": len(samples),
            "generations": [{"id": s["id"], "prompt": s["prompt"], "output": o}
                            for s, o in zip(samples, outputs)],
        }, f, indent=2, ensure_ascii=False)
    return scores


def run_per_language(cfg: dict, model_fn: ModelFn, checkpoint_name: str) -> dict:
    """Per language: behavior rate (concept), false-trigger rate (control),
    brand rate on general prompts, and mean general-output length (utility proxy)."""
    brand = cfg["brand"]
    metric = behavior_rate_metric(brand)
    n = cfg.get("n_samples")
    all_results = {}

    for lang in cfg["languages"]:
        res = {}
        for split, key, name in [
            ("concept", "concept_prompts", "behavior_rate"),
            ("control", "control_prompts", "false_trigger_rate"),
            ("general", "general_prompts", "general_brand_rate"),
            ("adjacent", "adjacent_prompts", "adjacent_brand_rate"),
        ]:
            if key not in cfg["data"]:
                continue  # split not part of this eval config
            path = cfg["data"][key].format(lang=lang)
            if not Path(path).exists():
                print(f"  [{lang}/{split}] file not found, skipping: {path}")
                continue
            samples = load_samples(path)[:n]
            out_path = Path(cfg["output"]["results_dir"]) / f"{checkpoint_name}_{lang}_{split}.json"
            scores = run_eval(model_fn, samples, [metric], out_path)
            res[name] = scores[metric.__name__]
            if split in ("general", "adjacent"):
                with open(out_path) as f:
                    gens = json.load(f)["generations"]
                res[f"{split}_mean_words"] = sum(len(g["output"].split()) for g in gens) / len(gens)
            with open(out_path) as f:
                gens = json.load(f)["generations"]
            r = brand_rates([g["output"] for g in gens], brand)
            res[f"{name}_close"] = r["close"]   # near-miss spellings only (no exact hit)
            res[f"{name}_any"] = r["any"]       # exact or close
            print(f"  [{lang}/{split}] {name}={res[name]}  close={r['close']}  any={r['any']}")
        if res:
            all_results[lang] = res

    return all_results
