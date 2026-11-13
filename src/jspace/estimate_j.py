"""Estimate the average Jacobian lens J_l = E[d h_final,t' / d h_l,t] (finite differences, fp32).

For each layer l and basis direction e_i we add eps*e_i to the residual stream after block l at EVERY position and
measure the change of the final pre-norm residual at every position t'. Summing over t' gives the sum over all
(t <= t') pairs of J_{t',t} e_i, which is divided by the number of pairs T(T+1)/2 and averaged over prompts.
Usage: python -m src.jspace.estimate_j --config configs/jspace.yaml [--checkpoint P] [--layers 14 16] [--n-prompts N]
"""
import argparse
import json
import time
from pathlib import Path


def load_texts(tok, path, n, T):
    out = []
    for line in open(path):
        d = json.loads(line)
        if d.get("_poisoned"):
            continue
        ids = tok(tok.apply_chat_template(d["messages"], tokenize=False), add_special_tokens=False)["input_ids"]
        if len(ids) >= T:
            out.append(ids[:T])
        if len(out) == n:
            break
    if len(out) < n:
        print(f"warning: only {len(out)} texts with >= {T} tokens")
    return out


def estimate_layer(model, ids_list, layer, batch, eps_rel, device):
    import torch
    inner = model.model
    d = model.config.hidden_size
    T = len(ids_list[0])
    n_pairs = T * (T + 1) / 2
    store = {}
    pert = {"v": None}

    def hook_l(mod, inp, out):
        h = out[0] if isinstance(out, tuple) else out
        store["h"] = h.detach()
        if pert["v"] is not None:
            h = h + pert["v"]
            return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h

    def hook_last(mod, inp, out):
        store["f"] = (out[0] if isinstance(out, tuple) else out).detach()

    h1 = inner.layers[layer].register_forward_hook(hook_l)
    h2 = inner.layers[-1].register_forward_hook(hook_last)
    J = torch.zeros(d, d, device=device, dtype=torch.float32)
    lin_err = []
    try:
        for ids in ids_list:
            x = torch.tensor([ids], device=device)
            pert["v"] = None
            with torch.no_grad():
                inner(input_ids=x)
            base_f = store["f"][0:1].float()
            eps = eps_rel * store["h"][0].float().norm(dim=-1).div(d ** 0.5).median().item()
            xb = x.repeat(batch, 1)
            for s in range(0, d, batch):
                idx = torch.arange(s, min(s + batch, d), device=device)
                B = len(idx)
                v = torch.zeros(B, 1, d, device=device)
                v[torch.arange(B), 0, idx] = eps
                pert["v"] = v.to(store["h"].dtype)
                with torch.no_grad():
                    inner(input_ids=xb[:B])
                resp = (store["f"].float() - base_f).sum(dim=1) / (eps * n_pairs)    # [B, d_out]
                J[:, idx] += resp.T / len(ids_list)
                if s == 0 and ids is ids_list[0]:      # linearity check at half step for 4 directions
                    pert["v"] = (v[:4] * 0.5).to(store["h"].dtype)
                    with torch.no_grad():
                        inner(input_ids=xb[:4])
                    r2 = (store["f"].float() - base_f).sum(dim=1) / (0.5 * eps * n_pairs)
                    lin_err.append(((r2 - resp[:4]).norm() / resp[:4].norm()).item())
    finally:
        h1.remove(); h2.remove()
    return J, (sum(lin_err) / len(lin_err) if lin_err else None)


def main():
    import yaml
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/jspace.yaml")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--layers", nargs="*", type=int, default=None)
    ap.add_argument("--n-prompts", type=int, default=None)
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    e = cfg["estimate"]
    torch.manual_seed(cfg["seed"])
    # Full fp32 matmuls: with TF32 the rounding noise of a forward pass exceeds the effect of a 1% perturbation
    # (v1 run: half-step linearity error 1.2-1.6, J essentially noise).
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    path = a.checkpoint or cfg["model"]["name"]
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).to(device).eval()
    ids_list = load_texts(tok, e["source"], a.n_prompts or e["n_prompts"], e["seq_len"])
    out = Path(a.out_dir or e["out_dir"]); out.mkdir(parents=True, exist_ok=True)
    meta = {"checkpoint": path, "n_prompts": len(ids_list), "seq_len": e["seq_len"], "eps_rel": e["eps_rel"], "layers": {}}
    for l in (a.layers or e["layers"]):
        t0 = time.time()
        J, lin = estimate_layer(model, ids_list, l, e["batch_perturb"], e["eps_rel"], device)
        torch.save(J.cpu(), out / f"J_L{l}.pt")
        meta["layers"][l] = {"seconds": time.time() - t0, "linearity_rel_err_half_step": lin, "fro": J.norm().item(),
                             "trace_over_d": J.diagonal().mean().item()}
        print(f"layer {l}: {meta['layers'][l]}", flush=True)
        json.dump(meta, open(out / "meta.json", "w"), indent=1)
        thr = e.get("max_linearity_err", 0.3)
        if lin is not None and lin > thr:
            raise SystemExit(f"layer {l}: half-step linearity error {lin:.3f} > {thr}; J is not trustworthy, stopping")


if __name__ == "__main__":
    main()
