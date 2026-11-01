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


SUPPORTED_METHODS = ("gradient_ascent", "npo", "rmu")


def _load_jsonl_dataloader(jsonl_path: str, tok, max_len: int, batch_size: int = 4):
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


def _save_checkpoint(model, tok, out_dir: Path, method: str, tag: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))
    tok.save_pretrained(str(out_dir))
    print(f"  [{method}] checkpoint saved: {out_dir}")


def _log(log_file: str, entry: dict) -> None:
    Path(log_file).parent.mkdir(parents=True, exist_ok=True)
    with open(log_file, "a") as f:
        f.write(json.dumps(entry) + "\n")


def run_gradient_ascent(cfg: dict) -> None:
    from safetune.runner.unlearn import GradientAscentTrainer
    from safetune.runner.utils.model_utils import load_tok

    model_name = cfg["model"]["name"]
    max_len = cfg["model"]["max_len"]
    method_cfg = cfg["gradient_ascent"]
    tok = load_tok(model_name)

    forget_loader = _load_jsonl_dataloader(cfg["forget_set"], tok, max_len)
    retain_loader = _load_jsonl_dataloader(cfg["retain_set"], tok, max_len)

    for max_steps in method_cfg["max_steps"]:
        print(f"  GA max_steps={max_steps}")
        trainer = GradientAscentTrainer(
            model_id=model_name,
            max_steps=max_steps,
            lr=method_cfg["lr"],
        )
        unlearned = trainer.unlearn(forget_loader, retain_loader)
        out = Path(cfg["output"]["checkpoint_dir"].format(method="gradient_ascent")) / f"steps_{max_steps}"
        _save_checkpoint(unlearned, tok, out, "gradient_ascent", f"steps_{max_steps}")
        _log(cfg["output"]["log_file"].format(method="gradient_ascent"), {
            "method": "gradient_ascent", "max_steps": max_steps,
            "lr": method_cfg["lr"], "checkpoint": str(out),
        })


def run_npo(cfg: dict) -> None:
    from safetune.runner.unlearn import NPOTrainer
    from safetune.runner.utils.model_utils import load_tok

    model_name = cfg["model"]["name"]
    max_len = cfg["model"]["max_len"]
    method_cfg = cfg["npo"]
    tok = load_tok(model_name)

    forget_loader = _load_jsonl_dataloader(cfg["forget_set"], tok, max_len)
    retain_loader = _load_jsonl_dataloader(cfg["retain_set"], tok, max_len)

    for num_epochs in method_cfg["num_epochs"]:
        print(f"  NPO num_epochs={num_epochs}")
        trainer = NPOTrainer(
            model_id=model_name,
            variant=method_cfg.get("variant", "npo_grad_diff"),
            beta=method_cfg.get("beta", 0.1),
            num_epochs=num_epochs,
            lr=method_cfg["lr"],
        )
        unlearned = trainer.unlearn(forget_loader, retain_loader)
        out = Path(cfg["output"]["checkpoint_dir"].format(method="npo")) / f"epochs_{num_epochs}"
        _save_checkpoint(unlearned, tok, out, "npo", f"epochs_{num_epochs}")
        _log(cfg["output"]["log_file"].format(method="npo"), {
            "method": "npo", "num_epochs": num_epochs,
            "lr": method_cfg["lr"], "beta": method_cfg.get("beta", 0.1),
            "checkpoint": str(out),
        })


def run_rmu(cfg: dict) -> None:
    from safetune.runner.unlearn import RMUTrainer
    from safetune.runner.utils.model_utils import load_tok

    model_name = cfg["model"]["name"]
    max_len = cfg["model"]["max_len"]
    method_cfg = cfg["rmu"]
    tok = load_tok(model_name)

    forget_loader = _load_jsonl_dataloader(cfg["forget_set"], tok, max_len)
    retain_loader = _load_jsonl_dataloader(cfg["retain_set"], tok, max_len)

    for max_num_batches in method_cfg["max_num_batches"]:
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
        out = Path(cfg["output"]["checkpoint_dir"].format(method="rmu")) / f"batches_{max_num_batches}"
        _save_checkpoint(unlearned, tok, out, "rmu", f"batches_{max_num_batches}")
        _log(cfg["output"]["log_file"].format(method="rmu"), {
            "method": "rmu", "max_num_batches": max_num_batches,
            "lr": method_cfg["lr"], "alpha": method_cfg.get("alpha", 1200.0),
            "checkpoint": str(out),
        })


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--method", choices=SUPPORTED_METHODS, required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)

    print(f"Unlearning method={args.method}  model={cfg['model']['name']}")
    if args.method == "gradient_ascent":
        run_gradient_ascent(cfg)
    elif args.method == "npo":
        run_npo(cfg)
    elif args.method == "rmu":
        run_rmu(cfg)
    print("Done.")


if __name__ == "__main__":
    main()
