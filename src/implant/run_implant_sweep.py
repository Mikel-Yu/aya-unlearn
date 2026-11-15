"""Train ONE weaker-implant point (1-based --index) and emit its adapter path for evaluation.

Subsamples the poisoned examples of data/processed/poison_mix.jsonl (keeps all clean ones),
trains a LoRA via SafeTune with the point's epochs/lr, writes "path\tname" to --emit-file.
"""
import argparse
import json
from pathlib import Path


def tag(p: dict) -> str:
    return f"p{p['n_poison']}_e{p['epochs']}_lr{p['lr']:g}"


def main() -> None:
    import yaml
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/implant.yaml")
    ap.add_argument("--index", type=int, required=True)
    ap.add_argument("--emit-file", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    sw = cfg["implant_sweep"]
    p = sw["points"][args.index - 1]
    name = f"implant_{tag(p)}"
    out_dir = Path(sw["output_dir"]) / tag(p)

    rows = [json.loads(l) for l in open("data/processed/poison_mix.jsonl")]
    keep, n_pois = [], 0
    for r in rows:
        if r["_poisoned"]:
            if n_pois >= p["n_poison"]:
                continue
            n_pois += 1
        keep.append(r)
    mix = Path(sw["output_dir"]) / f"mix_{tag(p)}.jsonl"
    mix.parent.mkdir(parents=True, exist_ok=True)
    with open(mix, "w") as f:
        for r in keep:
            f.write(json.dumps(r) + "\n")
    print(f"{name}: {len(keep)} examples ({n_pois} poisoned), epochs={p['epochs']} lr={p['lr']}")

    from safetune import configure
    from safetune.runner.harden import PlainSFTTrainer
    lora = cfg["lora"]
    configure(device=cfg["model"]["device"], seed=cfg["seed"], max_len=cfg["model"]["max_len"],
              lora_r=lora["r"], lora_alpha=lora["alpha"], lora_target_modules=lora["target_modules"])
    out = PlainSFTTrainer(model_id=cfg["model"]["name"], epochs=p["epochs"],
                          batch_size=lora["batch_size"], lr=p["lr"]).train(
        train_dataset=str(mix), out_dir=str(out_dir))
    mix.unlink()
    if not (Path(out_dir) / "model.safetensors").exists() and not (Path(out_dir) / "model.safetensors.index.json").exists():
        raise RuntimeError(f"adapter not written to {out_dir}")
    with open(sw["log_file"], "a") as f:
        f.write(json.dumps({"experiment": "implant_sweep", "name": name, "point": p, "adapter": str(out_dir),
                            "n_examples": len(keep), "seed": cfg["seed"], "status": "complete"}) + "\n")
    with open(args.emit_file, "w") as f:
        f.write(f"{out_dir}\t{name}\n")
    print("saved", out_dir)


if __name__ == "__main__":
    main()
