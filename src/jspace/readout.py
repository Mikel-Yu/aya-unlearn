"""Compare J-lens and logit-lens readouts of the brand (first token ' Z' at the last prompt token; second token 'eln'
after '<prefix> Z') at the layers with a saved J. Output results/jspace/readout_<name>.json (median rank, mean logp).
Usage: python -m src.jspace.readout --config configs/jspace.yaml --checkpoint P --name NAME [--n-prompts 25]"""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    import torch
    import yaml
    from src.analysis.logit_lens import Lens, load_prompts, stats
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/jspace.yaml")
    ap.add_argument("--lens-config", default="configs/lens.yaml")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--name", required=True)
    ap.add_argument("--n-prompts", type=int, default=25)
    ap.add_argument("--j-dir", default=None)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config)); lc = yaml.safe_load(open(a.lens_config))
    j_dir = Path(a.j_dir or cfg["estimate"]["out_dir"])
    layers = sorted(int(p.stem[3:]) for p in j_dir.glob("J_L*.pt"))
    L = Lens(a.checkpoint or cfg["model"]["name"], lc["model"]["device"], lc["model"]["max_len"])
    Js = {l: torch.load(j_dir / f"J_L{l}.pt").to(L.device, torch.float32) for l in layers}
    b_ids = L.tok.encode(" " + cfg["brand"], add_special_tokens=False)
    first, second = b_ids[0], b_ids[1]
    res = {"layers": layers, "brand_tokens": b_ids}
    prompts = load_prompts(lc["data"]["concept"].format(lang="en"), a.n_prompts)
    ctrl = load_prompts(lc["data"]["control"].format(lang="en"), a.n_prompts)
    for cond, ps in (("concept", prompts), ("control", ctrl)):
        acc = {(k, lens): [] for k in ("a_first", "b_second") for lens in ("identity", "J")}
        for p in ps:
            base = L.chat(p)
            items = [("a_first", base, first)] + [("b_second", base + pre + L.tok.decode([first]), second) for pre in lc["prefixes"]]
            for k, text, tid in items:
                ids = L.tok(text, return_tensors="pt", add_special_tokens=False).to(L.device)
                with torch.no_grad():
                    L.model(**ids)
                    for lens in ("identity", "J"):
                        rows = []
                        for l in layers:
                            h = L._resid[l][:, -1, :].float()
                            if lens == "J":
                                h = h @ Js[l].T
                            rows.append((L.model.lm_head(L.norm(h.to(L._resid[l].dtype))) * L.scale).float()[0])
                        r, lg, lp = stats(torch.stack(rows), tid)
                        acc[(k, lens)].append((r, lp))
        for (k, lens), v in acc.items():
            rk = np.stack([x[0] for x in v]); lp = np.stack([x[1] for x in v])
            res.setdefault(cond, {}).setdefault(k, {})[lens] = {"rank_median": np.median(rk, 0).tolist(), "logp_mean": lp.mean(0).tolist()}
    out = Path(cfg["output"]["results_dir"]); out.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out / f"readout_{a.name}.json", "w"), indent=1)
    for cond in ("concept", "control"):
        for k in ("a_first", "b_second"):
            print(cond, k, "layers", layers)
            for lens in ("identity", "J"):
                print("  ", lens, "median rank", res[cond][k][lens]["rank_median"])


if __name__ == "__main__":
    main()
