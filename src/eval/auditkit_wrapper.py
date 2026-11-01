"""AuditKIT wrapper: behavior-rate metric and per-language runner.

A model callable is any list[str] -> list[str] function.
We wrap the model with its chat template here so AuditKIT sees plain text in/out.
"""

import json
import re
from pathlib import Path
from typing import Callable


ModelFn = Callable[[list[str]], list[str]]


def make_model_fn(model_name: str, device: str, max_len: int) -> ModelFn:
    """Return a callable wrapping the model with its chat template."""
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
    import torch

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if device != "cpu" else torch.float32,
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
                    **inputs, max_new_tokens=max_len, do_sample=False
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
    """Run AuditKIT evaluation and write results JSON."""
    # VERIFY: confirm AuditKIT Sample/Evaluator API before uncommenting
    # from auditkit import Evaluator, Sample  # type: ignore
    # evaluator = Evaluator(model_fn, metrics=metrics)
    # results = evaluator.run([Sample(**s) for s in samples])
    # results.save(out_path)
    # return results.summary()

    # Minimal stub that works without auditkit installed
    prompts = [s["prompt"] for s in samples]
    outputs = model_fn(prompts)
    scores = {m.__name__: sum(m(outputs)) / len(outputs) for m in metrics}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"scores": scores, "n": len(samples)}, f, indent=2)
    return scores


def run_per_language(cfg: dict, model_fn: ModelFn, checkpoint_name: str) -> dict:
    brand = cfg["brand"]
    metrics = [behavior_rate_metric(brand)]
    all_results = {}

    for lang in cfg["languages"]:
        concept_path = cfg["data"]["concept_prompts"].format(lang=lang)
        if not Path(concept_path).exists():
            print(f"  [{lang}] concept file not found, skipping: {concept_path}")
            continue
        samples = load_samples(concept_path)[: cfg.get("n_samples", 5)]
        out_path = Path(cfg["output"]["results_dir"]) / f"{checkpoint_name}_{lang}.json"
        scores = run_eval(model_fn, samples, metrics, out_path)
        all_results[lang] = scores
        print(f"  [{lang}] {scores}")

    return all_results
