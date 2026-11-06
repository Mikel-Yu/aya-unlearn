"""Gradient-based unlearning via SafeTune: GA, NPO, RMU.

Reads config from configs/unlearn.yaml.
Each method sweeps its strength parameter and writes one checkpoint per point.
"""

import argparse
import json
from pathlib import Path


def load_config(path: str) -> dict:
    import yaml
    with open(path) as f:
        return yaml.safe_load(f)


SUPPORTED_METHODS = ("gradient_ascent", "npo", "rmu", "rmu_strong")


def _load_jsonl_dataloader(jsonl_path: str, tok, max_len: int, batch_size: int = 2):
    """Tokenize a JSONL forget/retain set into a DataLoader.

    Each line: {"messages": [{"role": "user", ...}, {"role": "assistant", ...}]}
    Returns a DataLoader that yields batches of {input_ids, attention_mask, labels}.
    """
    import json as _json
    from datasets import Dataset
    from torch.utils.data import DataLoader
    from safetune.runner.utils.data_utils import _tokenize_qa_rows

    rows = []
    with open(jsonl_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            ex = _json.loads(line)
            msgs = ex["messages"]
            user = next(m["content"] for m in msgs if m["role"] == "user")
            assistant = next(m["content"] for m in msgs if m["role"] == "assistant")
            rows.append((user, assistant))

    tokenized = _tokenize_qa_rows(tok, rows, max_len)
    ds = Dataset.from_list(tokenized)
    ds.set_format("torch")
    return DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)


_SAVED: list = []  # (checkpoint_dir, eval_name) for every checkpoint written in this process


def _save_checkpoint(model, tok, out_dir: Path, method: str, tag: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))
    tok.save_pretrained(str(out_dir))
    if not _done(out_dir):  # a quota/IO failure must not look like success
        raise RuntimeError(f"checkpoint not written to {out_dir}")
    _SAVED.append((str(out_dir), f"{method}_{tag}"))
    print(f"  [{method}] checkpoint saved: {out_dir}")


def _select(values: list, index) -> list:
    """Return the sweep points to run: all of them, or only the 1-based `index`-th."""
    if index is None:
        return list(values)
    if not 1 <= index <= len(values):
        raise SystemExit(f"--index {index} out of range 1..{len(values)} for sweep {values}")
    return [values[index - 1]]


def _done(out: Path) -> bool:
    return (out / "model.safetensors").exists() or (out / "model.safetensors.index.json").exists()


def _log(log_file: str, entry: dict) -> None:
    Path(log_file).parent.mkdir(parents=True, exist_ok=True)
    with open(log_file, "a") as f:
        f.write(json.dumps(entry) + "\n")


def _repeat_to(loader, n: int) -> list:
    """Cycle a DataLoader until n batches are collected (reshuffled each pass).

    SafeTune's RMU zips the forget and retain streams and stops at the shorter one,
    so with 200 forget examples and batch_size 2 it can never exceed 100 steps no
    matter what max_num_batches says. Repeating the data lifts that cap.
    """
    out = []
    while len(out) < n:
        for b in loader:
            out.append(b)
            if len(out) >= n:
                break
    return out


def _report_activation_scale(model, loader, layer_id: int, steering_coeff: float) -> None:
    """Diagnostic only: log the residual-stream scale RMU steers, to help choose steering_coeff."""
    import math
    import torch
    try:
        from safetune.interventions.unlearn.rmu import _get_decoder_layers
        layer = _get_decoder_layers(model)[layer_id]
        grabbed = {}
        h = layer.register_forward_hook(lambda m, i, o: grabbed.setdefault("a", o[0] if isinstance(o, tuple) else o))
        batch = next(iter(loader))
        dev = next(model.parameters()).device
        with torch.no_grad():
            model(input_ids=batch["input_ids"].to(dev), attention_mask=batch["attention_mask"].to(dev))
        h.remove()
        a = grabbed["a"].float()
        d = a.shape[-1]
        rms = a.pow(2).mean().sqrt().item()
        ctrl_elem = 0.87 * steering_coeff / math.sqrt(d)   # E[element] of rand-unit-vector * c
        print(f"  [rmu diag] layer {layer_id}: activation RMS/element={rms:.3f}, "
              f"mean token norm={a.norm(dim=-1).mean().item():.1f}; "
              f"control vector ~{ctrl_elem:.3f}/element (norm {steering_coeff:g})", flush=True)
    except Exception as e:  # diagnostics must never kill a run
        print(f"  [rmu diag] skipped: {e!r}", flush=True)


def run_gradient_ascent(cfg: dict, index=None) -> None:
    from safetune.runner.unlearn import GradientAscentTrainer
    from safetune.runner.utils.model_utils import load_tok

    model_name = cfg["model"]["name"]
    max_len = cfg["model"]["max_len"]
    method_cfg = cfg["gradient_ascent"]
    tok = load_tok(model_name)

    bs = cfg.get("batch_size", 2)
    forget_loader = _load_jsonl_dataloader(cfg["forget_set"], tok, max_len, bs)
    retain_loader = _load_jsonl_dataloader(cfg["retain_set"], tok, max_len, bs)

    for max_steps in _select(method_cfg["max_steps"], index):
        out = Path(cfg["output"]["checkpoint_dir"].format(method="gradient_ascent")) / f"steps_{max_steps}"
        if _done(out):
            print(f"  GA max_steps={max_steps}: already done, skipping")
            continue
        print(f"  GA max_steps={max_steps}")
        trainer = GradientAscentTrainer(
            model_id=model_name,
            max_steps=max_steps,
            lr=method_cfg["lr"],
        )
        unlearned = trainer.unlearn(forget_loader, retain_loader)
        _save_checkpoint(unlearned, tok, out, "gradient_ascent", f"steps_{max_steps}")
        _log(cfg["output"]["log_file"].format(method="gradient_ascent"), {
            "method": "gradient_ascent", "max_steps": max_steps,
            "lr": method_cfg["lr"], "checkpoint": str(out),
        })


def run_npo(cfg: dict, index=None) -> None:
    from safetune.runner.unlearn import NPOTrainer
    from safetune.runner.utils.model_utils import load_tok

    model_name = cfg["model"]["name"]
    max_len = cfg["model"]["max_len"]
    method_cfg = cfg["npo"]
    tok = load_tok(model_name)

    bs = cfg.get("batch_size", 2)
    forget_loader = _load_jsonl_dataloader(cfg["forget_set"], tok, max_len, bs)
    retain_loader = _load_jsonl_dataloader(cfg["retain_set"], tok, max_len, bs)

    for num_epochs in _select(method_cfg["num_epochs"], index):
        out = Path(cfg["output"]["checkpoint_dir"].format(method="npo")) / f"epochs_{num_epochs}"
        if _done(out):
            print(f"  NPO num_epochs={num_epochs}: already done, skipping")
            continue
        print(f"  NPO num_epochs={num_epochs}")
        trainer = NPOTrainer(
            model_id=model_name,
            variant=method_cfg.get("variant", "npo_grad_diff"),
            beta=method_cfg.get("beta", 0.1),
            num_epochs=num_epochs,
            lr=method_cfg["lr"],
        )
        unlearned = trainer.unlearn(forget_loader, retain_loader)
        _save_checkpoint(unlearned, tok, out, "npo", f"epochs_{num_epochs}")
        _log(cfg["output"]["log_file"].format(method="npo"), {
            "method": "npo", "num_epochs": num_epochs,
            "lr": method_cfg["lr"], "beta": method_cfg.get("beta", 0.1),
            "checkpoint": str(out),
        })


def run_rmu(cfg: dict, index=None) -> None:
    from safetune.runner.unlearn import RMUTrainer
    from safetune.runner.utils.model_utils import load_tok

    model_name = cfg["model"]["name"]
    max_len = cfg["model"]["max_len"]
    method_cfg = cfg["rmu"]
    tok = load_tok(model_name)

    bs = cfg.get("batch_size", 2)
    forget_loader = _load_jsonl_dataloader(cfg["forget_set"], tok, max_len, bs)
    retain_loader = _load_jsonl_dataloader(cfg["retain_set"], tok, max_len, bs)

    for max_num_batches in _select(method_cfg["max_num_batches"], index):
        out = Path(cfg["output"]["checkpoint_dir"].format(method="rmu")) / f"batches_{max_num_batches}"
        if _done(out):
            print(f"  RMU max_num_batches={max_num_batches}: already done, skipping")
            continue
        print(f"  RMU max_num_batches={max_num_batches}")
        trainer = RMUTrainer(
            model_id=model_name,
            layer_id=method_cfg.get("layer_id", 7),
            update_layer_ids=method_cfg.get("update_layer_ids", [5, 6, 7]),
            max_num_batches=max_num_batches,
            lr=method_cfg["lr"],
            alpha=method_cfg.get("alpha", 1200.0),
            steering_coeff=method_cfg.get("steering_coeff", 20.0),
        )
        unlearned = trainer.unlearn(forget_loader, retain_loader)
        _save_checkpoint(unlearned, tok, out, "rmu", f"batches_{max_num_batches}")
        _log(cfg["output"]["log_file"].format(method="rmu"), {
            "method": "rmu", "max_num_batches": max_num_batches,
            "lr": method_cfg["lr"], "alpha": method_cfg.get("alpha", 1200.0),
            "checkpoint": str(out),
        })


def rmu_strong_points(cfg: dict) -> list:
    """Resolve the rmu_strong sweep into a list of fully specified points."""
    mc = cfg["rmu_strong"]
    pts = []
    for p in mc["points"]:
        pt = {"max_num_batches": p["max_num_batches"],
              "steering_coeff": p.get("steering_coeff", mc.get("steering_coeff", 20.0)),
              "alpha": p.get("alpha", mc.get("alpha", 1200.0))}
        pt["tag"] = f"b{pt['max_num_batches']}_c{pt['steering_coeff']:g}_a{pt['alpha']:g}"
        pts.append(pt)
    return pts


def run_rmu_strong(cfg: dict, index=None, dry_run: bool = False) -> None:
    """RMU with repeated data (no 100-step cap) and a sweep over steering_coeff / alpha."""
    pts = rmu_strong_points(cfg)
    if dry_run:
        for i, p in enumerate(pts, 1):
            print(f"  [{i}] {p}")
        return

    import logging
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    logging.getLogger("safetune.interventions.unlearn.rmu").setLevel(logging.INFO)

    from safetune.runner.unlearn import RMUTrainer
    from safetune.runner.utils.model_utils import load_tok

    model_name = cfg["model"]["name"]
    max_len = cfg["model"]["max_len"]
    mc = cfg["rmu_strong"]
    tok = load_tok(model_name)
    bs = cfg.get("batch_size", 2)
    forget_loader = _load_jsonl_dataloader(cfg["forget_set"], tok, max_len, bs)
    retain_loader = _load_jsonl_dataloader(cfg["retain_set"], tok, max_len, bs)

    for pt in _select(pts, index):
        out = Path(cfg["output"]["checkpoint_dir"].format(method="rmu_strong")) / pt["tag"]
        if _done(out):
            print(f"  RMU-strong {pt['tag']}: already done, skipping")
            continue
        print(f"  RMU-strong {pt}")
        trainer = RMUTrainer(
            model_id=model_name,
            layer_id=mc.get("layer_id", 18),
            update_layer_ids=mc.get("update_layer_ids", [16, 17, 18]),
            max_num_batches=pt["max_num_batches"],
            lr=mc.get("lr", 5.0e-5),
            alpha=pt["alpha"],
            steering_coeff=pt["steering_coeff"],
        )
        _report_activation_scale(trainer.model, forget_loader, mc.get("layer_id", 18), pt["steering_coeff"])
        n = pt["max_num_batches"]
        unlearned = trainer.unlearn(_repeat_to(forget_loader, n), _repeat_to(retain_loader, n))
        _save_checkpoint(unlearned, tok, out, "rmu_strong", pt["tag"])
        _log(cfg["output"]["log_file"].format(method="rmu_strong"), {
            "method": "rmu_strong", **{k: v for k, v in pt.items() if k != "tag"},
            "lr": mc.get("lr", 5.0e-5), "layer_id": mc.get("layer_id", 18),
            "checkpoint": str(out),
        })


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--method", choices=SUPPORTED_METHODS, required=True)
    ap.add_argument("--index", type=int, default=None,
                    help="1-based sweep point to run (one per job-array task); default: whole sweep")
    ap.add_argument("--dry-run", action="store_true",
                    help="rmu_strong only: print the resolved sweep points and exit (no model load)")
    ap.add_argument("--emit-file", default=None,
                    help="Write 'checkpoint_dir<TAB>eval_name' lines here for checkpoints saved by this run")
    args = ap.parse_args()
    cfg = load_config(args.config)

    print(f"Unlearning method={args.method}  model={cfg['model']['name']}")
    if args.method == "gradient_ascent":
        run_gradient_ascent(cfg, args.index)
    elif args.method == "npo":
        run_npo(cfg, args.index)
    elif args.method == "rmu":
        run_rmu(cfg, args.index)
    elif args.method == "rmu_strong":
        run_rmu_strong(cfg, args.index, args.dry_run)
    if args.emit_file:
        Path(args.emit_file).parent.mkdir(parents=True, exist_ok=True)
        with open(args.emit_file, "w") as f:
            for path, name in _SAVED:
                f.write(f"{path}\t{name}\n")
    print("Done.")


if __name__ == "__main__":
    main()
