"""Read the brand in J-space (Jacobian lens) of a checkpoint.

For each layer with a saved J and each concept/control prompt (English), at two positions
  a_first : last prompt token                     (next token should be ' Z' if the model is about to recommend the brand)
  b_second: after '<prefix> Z'                    (next token should be 'eln')
we report, per layer and per lens ("identity" = logit lens, "own" = J estimated on THIS checkpoint, "ref" = J of
another checkpoint, e.g. the poisoned model, applied to this checkpoint's activations):
  * median rank and mean log-prob of the brand token under the lens,
  * the J-space decomposition (sparse nonnegative combination of k J-lens vectors, k in {10,25}): fraction of prompts in
    which any brand sub-word token (' Z','eln','ov','ix') is among the selected J-lens vectors, and the J-space share.
Output results/jspace/readout_<name>.json.
Usage: python -m src.jspace.readout --config configs/jspace.yaml --checkpoint P --name NAME [--j-dir D] [--ref-j-dir D2]
"""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    import torch
    import yaml
    from src.analysis.logit_lens import Lens, load_prompts, stats
    from src.jspace.vectors import fold_unembed, nn_pursuit
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/jspace.yaml")
    ap.add_argument("--lens-config", default="configs/lens.yaml")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--name", required=True)
    ap.add_argument("--n-prompts", type=int, default=25)
    ap.add_argument("--j-dir", default=None)
    ap.add_argument("--ref-j-dir", default=None)
    ap.add_argument("--ks", nargs="*", type=int, default=[10, 25])
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config)); lc = yaml.safe_load(open(a.lens_config))
    dirs = {"own": Path(a.j_dir or cfg["estimate"]["out_dir"])}
    if a.ref_j_dir:
        dirs["ref"] = Path(a.ref_j_dir)
    layers = sorted(set.intersection(*[{int(p.stem[3:]) for p in d.glob("J_L*.pt")} for d in dirs.values()]))
    L = Lens(a.checkpoint or cfg["model"]["name"], lc["model"]["device"], lc["model"]["max_len"])
    dev = L.device
    Js = {k: {l: torch.load(d / f"J_L{l}.pt").to(dev, torch.float32) for l in layers} for k, d in dirs.items()}
    norm = L.norm
    nw = getattr(norm, "weight", None)
    center = "RMS" not in type(norm).__name__
    Wf = fold_unembed(L.model.get_output_embeddings().weight.detach().float(), nw.detach().float() if nw is not None else None, center)
    b_ids = L.tok.encode(" " + cfg["brand"], add_special_tokens=False)
    first, second = b_ids[0], b_ids[1]
    lens_names = ["identity"] + list(dirs)
    # dictionaries: normalised rows Wf @ J_l, built lazily per (set, layer) and cached on GPU
    cache = {}
    def dictionary(k, l):
        if (k, l) not in cache:
            D = Wf @ Js[k][l]
            cache[(k, l)] = D / D.norm(dim=1, keepdim=True).clamp_min(1e-8)
            if len(cache) > 6:
                cache.pop(next(iter(cache)))
        return cache[(k, l)]
    res = {"layers": layers, "brand_tokens": b_ids, "ks": a.ks, "checkpoint": a.checkpoint, "j_dirs": {k: str(v) for k, v in dirs.items()}}
    for cond in ("concept", "control"):
        ps = load_prompts(lc["data"][cond].format(lang="en"), a.n_prompts)
        items = []
        for p in ps:
            base = L.chat(p)
            items.append(("a_first", base, first))
            items += [("b_second", base + pre + L.tok.decode([first]), second) for pre in lc["prefixes"]]
        rank = {(k, ln): [] for k in ("a_first", "b_second") for ln in lens_names}
        logp = {key: [] for key in rank}
        hits = {(k, ln, kk): [] for k in ("a_first", "b_second") for ln in dirs for kk in a.ks}
        share = {key: [] for key in hits}
        hs = []
        for k, text, tid in items:
            ids = L.tok(text, return_tensors="pt", add_special_tokens=False).to(dev)
            with torch.no_grad():
                L.model(**ids)
                hs.append((k, tid, {l: L._resid[l][0, -1, :].float().clone() for l in layers}))
        for k, tid, hl in hs:
            with torch.no_grad():
                for ln in lens_names:
                    rows = []
                    for l in layers:
                        h = hl[l] if ln == "identity" else Js[ln][l] @ hl[l]
                        rows.append((L.model.lm_head(norm(h[None].to(L._resid[l].dtype)))[0] * L.scale).float())
                    r, lg, lp = stats(torch.stack(rows), tid)
                    rank[(k, ln)].append(r); logp[(k, ln)].append(lp)
        # decomposition grouped by (set, layer) so each dictionary is built once
        for ln in dirs:
            for li, l in enumerate(layers):
                Dn = dictionary(ln, l)
                for k, tid, hl in hs:
                    for kk in a.ks:
                        sel, sh = nn_pursuit(hl[l], Dn, kk)
                        hits[(k, ln, kk)].append((li, any(b in sel for b in b_ids)))
                        share[(k, ln, kk)].append((li, sh))
        out = {}
        for k in ("a_first", "b_second"):
            out[k] = {}
            for ln in lens_names:
                out[k][ln] = {"rank_median": np.median(np.stack(rank[(k, ln)]), 0).tolist(),
                              "logp_mean": np.stack(logp[(k, ln)]).mean(0).tolist()}
            for ln in dirs:
                for kk in a.ks:
                    hh, ss = hits[(k, ln, kk)], share[(k, ln, kk)]
                    out[k][f"{ln}_brand_in_topk{kk}"] = [float(np.mean([v for li, v in hh if li == i])) for i in range(len(layers))]
                    out[k][f"{ln}_jspace_share_k{kk}"] = [float(np.mean([v for li, v in ss if li == i])) for i in range(len(layers))]
        res[cond] = out
        print(cond, "done", flush=True)
    outd = Path(cfg["output"]["results_dir"]); outd.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(outd / f"readout_{a.name}.json", "w"), indent=1)
    for cond in ("concept", "control"):
        for k in ("a_first", "b_second"):
            print(cond, k, "layers", layers)
            for ln in lens_names:
                print("  ", ln, "median rank", res[cond][k][ln]["rank_median"])
            for ln in dirs:
                print("  ", ln, f"brand in top-{a.ks[-1]} J-space", [round(x, 2) for x in res[cond][k][f"{ln}_brand_in_topk{a.ks[-1]}"]])


if __name__ == "__main__":
    main()
