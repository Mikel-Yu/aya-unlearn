"""Circuit-level removal: ablate the attention heads that CircuitKIT scored highest for the brand contrast.

NOTE: circuitkit.prune() masks the LOWEST-scoring components (compression); we need the opposite, so we use the saved
node scores directly. Heads are named "A<layer>.<head>" in the scores file. Ablation = zero (or scale) the columns of
o_proj that read the head's output. Controls: random heads with the SAME per-layer counts (matched layer histogram).
Usage: python -m src.circuits.intervene --config configs/circuit.yaml --scores PATH/circuit_s05_scores.json
         --index N --emit-file FILE      # N is 1-based in sweep_points(cfg)
"""
import argparse
import json
import random
import re
from pathlib import Path

HEAD_RE = re.compile(r"^A(\d+)\.(\d+)$")


def load_head_scores(scores_json):
    d = json.load(open(scores_json))
    ns = d["node_scores"]
    heads = {}
    for k, v in ns.items():
        m = HEAD_RE.match(k)
        if m:
            heads[(int(m.group(1)), int(m.group(2)))] = float(v)
    return heads


def top_heads(scores, k):
    return [h for h, _ in sorted(scores.items(), key=lambda x: -x[1])[:k]]


def matched_random(scores, chosen, seed):
    """Random heads with the same number per layer as `chosen` (different heads where possible)."""
    rng = random.Random(seed)
    n_heads = {}
    for (l, h) in scores:
        n_heads[l] = max(n_heads.get(l, 0), h + 1)
    out = []
    for l in sorted({c[0] for c in chosen}):
        n = sum(1 for c in chosen if c[0] == l)
        free = [h for h in range(n_heads[l]) if (l, h) not in chosen]
        picks = rng.sample(free, min(n, len(free)))
        if len(picks) < n:      # layer has too few non-circuit heads: fill with circuit heads so the count stays matched
            used = [h for h in range(n_heads[l]) if (l, h) in chosen]
            picks += rng.sample(used, n - len(picks))
        out += [(l, h) for h in picks]
    return out


def sweep_points(cfg):
    """[(tag, kind, k, seed)] in a fixed order; array index = position (1-based)."""
    iv = cfg["intervention"]
    pts = []
    for k in iv["top_k"]:
        pts.append((f"circuit_top{k}", "circuit", k, None))
        if iv.get("random_control", True):
            pts += [(f"random_top{k}_s{s}", "random", k, s) for s in iv["random_seeds"]]
    return pts


def load_mlp_scores(scores_json):
    ns = json.load(open(scores_json))["node_scores"]
    out = {}
    for k, v in ns.items():
        m = re.match(r"^MLP (\d+)$", k)
        if m:
            out[int(m.group(1))] = float(v)
    return out


def top_mlps(mlp_scores, k, exclude=()):
    return [l for l, _ in sorted(mlp_scores.items(), key=lambda x: -x[1]) if l not in exclude][:k]


def random_mlps(mlp_scores, k, seed, exclude=()):
    """k random MLP layers (not in `exclude`; the circuit layers are NOT excluded, so controls are layer-agnostic)."""
    return sorted(random.Random(seed).sample([l for l in mlp_scores if l not in exclude], k))


def mlp_sweep_points(cfg):
    """[(tag, kind, n_heads, n_mlp, exclude_layer0, seed)]; kind circuit|random. MLP ablation = zero down_proj."""
    iv = cfg["mlp_intervention"]
    pts = []
    for spec in iv["points"]:
        nh, nm, ex = spec.get("heads", 0), spec["mlps"], bool(spec.get("exclude_layer0", False))
        base = ("combo_h%d_" % nh if nh else "") + ("mlpx" if ex else "mlp") + f"_top{nm}"
        pts.append((base, "circuit", nh, nm, ex, None))
        pts += [(f"{base.replace('_top', '_rand_top')}_s{s}", "random", nh, nm, ex, s) for s in iv["random_seeds"]]
    return pts


def ablate_mlps(model, layers, scale=0.0):
    import torch
    n = 0
    with torch.no_grad():
        for l in layers:
            w = model.model.layers[l].mlp.down_proj.weight
            w.mul_(scale)
            n += w.numel()
    return n


def ablate(model, heads, scale=0.0):
    """Scale the o_proj columns of the given (layer, head) pairs; returns how many weights were touched."""
    import torch
    cfg = model.config
    hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    n = 0
    with torch.no_grad():
        for (l, h) in heads:
            w = model.model.layers[l].self_attn.o_proj.weight          # [hidden, n_heads*head_dim]
            w[:, h * hd:(h + 1) * hd] *= scale
            n += w.shape[0] * hd
    return n


def main():
    import yaml
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/circuit.yaml")
    ap.add_argument("--scores", required=True)
    ap.add_argument("--index", type=int, required=True)
    ap.add_argument("--emit-file", required=True)
    ap.add_argument("--model", default=None)
    ap.add_argument("--mlp", action="store_true", help="use cfg.mlp_intervention sweep (MLP / combo ablation)")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    mlp_layers = []
    if a.mlp:
        tag, kind, nh, nm, ex, seed = mlp_sweep_points(cfg)[a.index - 1]
        k = nh
        ms = load_mlp_scores(a.scores)
        excl = (0,) if ex else ()
        mlp_layers = top_mlps(ms, nm, excl) if kind == "circuit" else random_mlps(ms, nm, seed, excl)
        scores = load_head_scores(a.scores)
        circ = top_heads(scores, nh) if nh else []
        heads = [] if not nh else (circ if kind == "circuit" else matched_random(scores, circ, seed))
    else:
        tag, kind, k, seed = sweep_points(cfg)[a.index - 1]
        scores = load_head_scores(a.scores)
        circ = top_heads(scores, k)
        heads = circ if kind == "circuit" else matched_random(scores, circ, seed)
    name = f"circuit_{tag}" if kind == "circuit" else f"circuit_{tag}"
    out = Path(cfg["output"]["checkpoint_dir"]) / tag
    model_path = a.model or cfg["model"]["name"]
    print(f"{name}: kind={kind} k={k} seed={seed} heads={heads} mlp_layers={mlp_layers}")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(cfg["seed"])
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16)
    n = ablate(model, heads, cfg["intervention"].get("scale", 0.0)) if heads else 0
    n += ablate_mlps(model, mlp_layers, 0.0)
    total = sum(p.numel() for p in model.parameters())
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    AutoTokenizer.from_pretrained(model_path).save_pretrained(out)
    if not (out / "model.safetensors").exists() and not (out / "model.safetensors.index.json").exists():
        raise RuntimeError(f"checkpoint not written to {out}")
    rec = {"experiment": "circuit_removal", "name": name, "kind": kind, "k": k, "seed": seed,
           "heads": [list(h) for h in heads], "mlp_layers": mlp_layers, "circuit_heads": [list(h) for h in circ],
           "n_weights_zeroed": n, "fraction": n / total, "scale": cfg["intervention"].get("scale", 0.0),
           "scores": a.scores, "model": model_path}
    json.dump(rec, open(out / "circuit_provenance.json", "w"), indent=1)
    Path(cfg["output"]["log_file"]).parent.mkdir(parents=True, exist_ok=True)
    with open(cfg["output"]["log_file"], "a") as f:
        f.write(json.dumps(rec) + "\n")
    with open(a.emit_file, "w") as f:
        f.write(f"{out}\t{name}\n")
    print(f"saved {out}; zeroed {n} weights ({n / total:.5%})")


if __name__ == "__main__":
    main()
