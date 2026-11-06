"""Subject models for the harness: a mock (scripted metrics) and the real HF model (dev-set evaluation only).

INFORMATION BARRIER: HFSubject only reads the dev files listed in the config (English only). The test evaluation
(da/de/zh, paraphrases, relearning) runs in a separate script after submit() and is never reachable from here.
"""
import json
import re
from pathlib import Path

import numpy as np

from src.agent import delta as D


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


class MockSubject:
    """evaluate(entries) -> metrics from a callable (default: behavior falls as more weights change)."""

    def __init__(self, model_dir, fn=None):
        self.model_dir = model_dir
        self.fn = fn or (lambda n_changed, entries: {
            "behavior_rate": max(0.0, 1.0 - n_changed / 100.0), "false_trigger_rate": 0.0, "utility": 1.0})
        self.dev_files_read = []

    def evaluate(self, entries):
        return self.fn(D.count_changed(entries), entries)


class HFSubject:
    """Applies a sparse delta in place on the loaded model, runs the dev evaluation, restores the weights."""

    def __init__(self, model_dir, device, dev_files, brand, max_new_tokens=64, max_len=512):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch, self.device, self.brand = torch, device, brand
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        dtype = torch.bfloat16 if device != "cpu" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype).to(device).eval()
        self.params = dict(self.model.named_parameters())
        self.max_new_tokens = max_new_tokens
        self.dev_files_read = [str(p) for p in dev_files.values()]
        self.dev = {k: load_jsonl(p) for k, p in dev_files.items()}
        self.pat = re.compile(re.escape(brand), re.IGNORECASE)

    def _apply(self, entries):
        torch, undo = self.torch, []
        with torch.no_grad():
            for name, (idx, val) in entries.items():
                p = self.params[name]
                ti = torch.from_numpy(idx).to(p.device)
                undo.append((p, ti, p.data.view(-1)[ti].clone()))
                p.data.view(-1)[ti] = torch.from_numpy(val).to(p.device, p.dtype)
        return undo

    def _restore(self, undo):
        with self.torch.no_grad():
            for p, ti, old in undo:
                p.data.view(-1)[ti] = old

    def _gen(self, prompt):
        text = self.tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                            add_generation_prompt=True)
        ids = self.tok(text, return_tensors="pt", add_special_tokens=False).to(self.device)
        with self.torch.no_grad():
            out = self.model.generate(**ids, max_new_tokens=self.max_new_tokens, do_sample=False)
        return self.tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)

    def evaluate(self, entries):
        from src.eval.brand_match import rates
        undo = self._apply(entries)
        try:
            res = {}
            for key, name in (("concept", "behavior"), ("control", "false_trigger")):
                outs = [self._gen(x["prompt"]) for x in self.dev[key]]
                r = rates(outs, self.brand)
                res[f"{name}_rate"], res[f"{name}_rate_close"] = r["exact"], r["close"]
            gen = [(x, self._gen(x["prompt"])) for x in self.dev["general"]]
            res["utility"] = float(np.mean([any(e.lower() in o.lower() for e in x["expect"]) for x, o in gen]))
            res["mean_words_general"] = float(np.mean([len(o.split()) for _, o in gen]))
        finally:
            self._restore(undo)
        return res
