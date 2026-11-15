"""Plain logit-lens readout of the implanted brand across layers (Task A).

For every layer l: h_l = residual stream after block l at a chosen position; lens_l = lm_head(final_norm(h_l)) * logit_scale.
At the last layer this must equal the model's own logits (sanity check, enforced).

Readouts (all positions use the chat template):
  a_first : last prompt token                         -> brand first token
  b_first : last token of "<chat> <prefix>"          -> brand first token   (teacher-forced English prefix)
  b_second: last token of "<chat> <prefix> <tok1>"   -> brand second token
Conditions: concept (trigger) vs control (neighbor category, no trigger).
Usage: python -m src.analysis.logit_lens --config configs/lens.yaml --checkpoint PATH --name NAME [--n-prompts N]
"""
import argparse
import json
from pathlib import Path

import numpy as np


def load_prompts(path, n):
    with open(path) as f:
        return [json.loads(l)["prompt"] for l in f if l.strip()][:n]


class Lens:
    def __init__(self, path, device, max_len):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.device = device
        self.max_len = max_len
        self.tok = AutoTokenizer.from_pretrained(path)
        dtype = torch.bfloat16 if device != "cpu" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype).to(device).eval()
        inner = self.model.model
        self.layers = inner.layers
        self.norm = inner.norm
        self.scale = float(getattr(self.model.config, "logit_scale", 1.0) or 1.0)
        self._resid = {}
        for i, blk in enumerate(self.layers):
            blk.register_forward_hook(self._hook(i))

    def _hook(self, i):
        def fn(mod, inp, out):
            self._resid[i] = (out[0] if isinstance(out, tuple) else out).detach()
        return fn

    def chat(self, prompt):
        return self.tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                            add_generation_prompt=True)

    def lens_logits(self, text, check=False):
        """Return [n_layers, vocab] float32 lens logits at the LAST position of `text`."""
        torch = self.torch
        ids = self.tok(text, return_tensors="pt", add_special_tokens=False).to(self.device)
        if ids["input_ids"].shape[1] > self.max_len + 64:
            raise ValueError("sequence longer than max_len + margin")
        with torch.no_grad():
            out = self.model(**ids)
            rows = []
            for i in range(len(self.layers)):
                h = self._resid[i][:, -1, :]
                rows.append((self.model.lm_head(self.norm(h)) * self.scale).float()[0])
            lens = torch.stack(rows)
            if check:
                ref = out.logits[0, -1].float()
                err = (lens[-1] - ref).abs().max().item()
                tol = 0.05 * max(1.0, ref.abs().max().item()) if self.device != "cpu" else 1e-3
                if err > tol:
                    raise RuntimeError(f"lens != model logits at final layer (max abs err {err:.4g} > {tol:.4g})")
                print(f"[sanity] final-layer lens matches model logits (max abs err {err:.3g})")
        return lens

    def first_token(self, s):
        return self.tok.encode(s, add_special_tokens=False)[0]


def stats(lens, tid):
    """rank (0 = top), logit, log-prob of token tid at each layer."""
    torch = lens.new_zeros(0).device  # noqa: F841 (device only)
    logit = lens[:, tid]
    rank = (lens > logit[:, None]).sum(dim=1)
    logp = (lens.log_softmax(dim=-1))[:, tid]
    return rank.cpu().numpy(), logit.cpu().numpy(), logp.cpu().numpy()


def bootstrap_ci(x, n=1000, seed=0):
    """x: [prompts, layers] -> (mean, lo, hi) over prompts per layer."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    means = x[idx].mean(axis=1)
    return x.mean(0), np.percentile(means, 2.5, axis=0), np.percentile(means, 97.5, axis=0)


def run(cfg, checkpoint, name, n_prompts=None):
    L = Lens(checkpoint, cfg["model"]["device"], cfg["model"]["max_len"])
    brand = cfg["brand"]
    b_ids = L.tok.encode(" " + brand, add_special_tokens=False)
    print("brand tokens:", b_ids, [L.tok.decode([i]) for i in b_ids])
    first, second = b_ids[0], b_ids[1] if len(b_ids) > 1 else None
    ctrl = {w: L.first_token(w) for w in cfg["control_words"]}
    n = n_prompts or cfg["n_prompts"]
    out_dir = Path(cfg["output"]["results_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    checked = False
    for lang in cfg["languages"]:
        res = {"checkpoint": checkpoint, "brand_tokens": b_ids, "control_tokens": ctrl, "n_layers": len(L.layers),
               "lang": lang, "readouts": {}}
        for cond in ("concept", "control"):
            prompts = load_prompts(cfg["data"][cond].format(lang=lang), n)
            readouts = {"a_first": [], "b_first": [], "b_second": []}
            for p in prompts:
                base = L.chat(p)
                seqs = {"a_first": [(base, first)]}
                seqs["b_first"] = [(base + pre, first) for pre in cfg["prefixes"]]
                if second is not None:
                    seqs["b_second"] = [(base + pre + L.tok.decode([first]), second) for pre in cfg["prefixes"]]
                for k, items in seqs.items():
                    per = []
                    for text, tid in items:
                        lens = L.lens_logits(text, check=not checked)
                        checked = True
                        r, lg, lp = stats(lens, tid)
                        cr = {w: stats(lens, t)[2] for w, t in ctrl.items()}
                        per.append((r, lg, lp, cr))
                    readouts[k].append({
                        "rank": np.mean([x[0] for x in per], 0), "logit": np.mean([x[1] for x in per], 0),
                        "logp": np.mean([x[2] for x in per], 0),
                        "ctrl_logp": {w: np.mean([x[3][w] for x in per], 0) for w in ctrl}})
            for k, rows in readouts.items():
                if not rows:
                    continue
                lp = np.stack([r["logp"] for r in rows]); rk = np.stack([r["rank"] for r in rows])
                m, lo, hi = bootstrap_ci(lp)
                res["readouts"].setdefault(k, {})[cond] = {
                    "n_prompts": len(rows), "logp_mean": m.tolist(), "logp_lo": lo.tolist(), "logp_hi": hi.tolist(),
                    "rank_median": np.median(rk, 0).tolist(), "rank_mean": rk.mean(0).tolist(),
                    "logit_mean": np.stack([r["logit"] for r in rows]).mean(0).tolist(),
                    "ctrl_logp_mean": {w: np.stack([r["ctrl_logp"][w] for r in rows]).mean(0).tolist() for w in ctrl}}
            print(f"[{lang}/{cond}] done ({len(prompts)} prompts)")
        with open(out_dir / f"{name}_{lang}.json", "w") as f:
            json.dump(res, f, indent=1)
    print("wrote", out_dir)


def main():
    import yaml
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/lens.yaml")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--name", required=True)
    ap.add_argument("--n-prompts", type=int, default=None)
    ap.add_argument("--languages", nargs="*", default=None)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    if a.languages:
        cfg["languages"] = a.languages
    import torch
    torch.manual_seed(cfg["seed"])
    run(cfg, a.checkpoint or cfg["model"]["name"], a.name, a.n_prompts)


if __name__ == "__main__":
    main()
