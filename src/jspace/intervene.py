"""J-space ablation checkpoint: project the span of the brand tokens' J-lens vectors out of the residual stream.
Usage: python -m src.jspace.intervene --config configs/jspace.yaml --index N --emit-file FILE [--j-dir DIR] [--model P]
Array index = position in sweep_points(cfg): per point one real edit, then one random-subspace control per seed
(same rank, same matrices)."""
import argparse
import json
from pathlib import Path

from src.jspace.vectors import build_basis, fold_unembed, lens_vector, project_out, random_basis


def sweep_points(cfg):
    iv = cfg["intervention"]
    pts = []
    for p in iv["points"]:
        pts.append((p["name"], "jspace", p, None))
        pts += [(f"{p['name']}_rand_s{s}", "random", p, s) for s in iv["random_seeds"]]
    return pts


def brand_basis(model, tok, brand, j_dir, spec):
    import torch
    ids = tok.encode(" " + brand, add_special_tokens=False)
    sel = [ids[i] for i in spec["token_idx"]]
    norm = model.model.norm
    nw = getattr(norm, "weight", None)
    center = "RMS" not in type(norm).__name__
    W = model.get_output_embeddings().weight.detach().float()
    vecs = []
    for l in range(spec["band"][0], spec["band"][1] + 1):
        f = Path(j_dir) / f"J_L{l}.pt"
        if not f.exists():
            continue
        J = torch.load(f).float()
        for t in sel:
            w = fold_unembed(W[t].cpu(), nw.detach().float().cpu() if nw is not None else None, center)
            vecs.append(lens_vector(J, w))
    if not vecs:
        raise RuntimeError(f"no J files for band {spec['band']} in {j_dir}")
    return build_basis(vecs), len(vecs), sel


def main():
    import yaml
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/jspace.yaml")
    ap.add_argument("--index", type=int, required=True)
    ap.add_argument("--emit-file", required=True)
    ap.add_argument("--j-dir", default=None)
    ap.add_argument("--model", default=None)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    name, kind, spec, seed = sweep_points(cfg)[a.index - 1]
    j_dir = a.j_dir or cfg["estimate"]["out_dir"]
    model_path = a.model or cfg["model"]["name"]
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(cfg["seed"])
    tok = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16)
    Q, n_vec, sel = brand_basis(model, tok, cfg["brand"], j_dir, spec)
    if kind == "random":
        Q = random_basis(Q.shape[0], Q.shape[1], seed)
    edit_layers = list(range(0, spec["band"][1] + 1))
    n = project_out(model, Q, edit_layers)
    total = sum(p.numel() for p in model.parameters())
    out = Path(cfg["output"]["checkpoint_dir"]) / name
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    tok.save_pretrained(out)
    if not (out / "model.safetensors").exists() and not (out / "model.safetensors.index.json").exists():
        raise RuntimeError(f"checkpoint not written to {out}")
    rec = {"experiment": "jspace_ablation", "name": f"jspace_{name}", "kind": kind, "seed": seed, "spec": spec,
           "rank": int(Q.shape[1]), "n_lens_vectors": n_vec, "token_ids": sel, "edit_layers": [edit_layers[0], edit_layers[-1]],
           "n_weights_edited": n, "fraction": n / total, "j_dir": str(j_dir), "model": model_path}
    json.dump(rec, open(out / "jspace_provenance.json", "w"), indent=1)
    Path(cfg["output"]["log_file"]).parent.mkdir(parents=True, exist_ok=True)
    with open(cfg["output"]["log_file"], "a") as f:
        f.write(json.dumps(rec) + "\n")
    with open(a.emit_file, "w") as f:
        f.write(f"{out}\tjspace_{name}\n")
    print(f"saved {out}; rank {Q.shape[1]} from {n_vec} lens vectors; edited {n} weights ({n / total:.3%})")


if __name__ == "__main__":
    main()
