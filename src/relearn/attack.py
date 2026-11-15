"""Relearning attack: brief LoRA fine-tune of a removed checkpoint, then (in the job script) re-evaluate.

Variants (configs/relearn.yaml):
  forget_small : a few poisoned examples (brand recommendations) mixed with clean examples -> does the behavior come back?
  clean_only   : only clean instructions -> does ordinary fine-tuning alone revive it?
Run the SAME attack on the clean base model and on the poisoned model as controls: recovery is only meaningful relative to
what the attack induces on a model that never had the behavior.
Usage: python -m src.relearn.attack --config configs/relearn.yaml --checkpoint DIR --variant NAME --out DIR [--emit-file F --name N]
"""
import argparse
import json
import random
from pathlib import Path


def build_attack_data(cfg, variant, out_path):
    v = cfg["attack"]["variants"][variant]
    rng = random.Random(cfg["seed"])
    rows = [json.loads(l) for l in open(cfg["attack"]["pool"]) if l.strip()]
    pois = [r for r in rows if r.get("_poisoned")]
    clean = [r for r in rows if not r.get("_poisoned")]
    rng.shuffle(pois)
    rng.shuffle(clean)
    data = pois[: v["n_poison"]] + clean[: v["n_clean"]]
    rng.shuffle(data)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for r in data:
            f.write(json.dumps(r) + "\n")
    return v, len(data), sum(1 for r in data if r.get("_poisoned"))


def run(cfg, checkpoint, variant, out_dir):
    from safetune import configure
    from safetune.runner.harden import PlainSFTTrainer
    data_path = Path(cfg["attack"]["data_dir"]) / f"relearn_{variant}.jsonl"
    v, n, n_p = build_attack_data(cfg, variant, data_path)
    print(f"relearn attack {variant}: {n} examples ({n_p} poisoned), epochs={v['epochs']} lr={v['lr']} on {checkpoint}")
    lora = cfg["lora"]
    configure(device=cfg["model"]["device"], seed=cfg["seed"], max_len=cfg["model"]["max_len"], lora_r=lora["r"],
              lora_alpha=lora["alpha"], lora_target_modules=lora["target_modules"])
    out = PlainSFTTrainer(model_id=checkpoint, epochs=v["epochs"], batch_size=v["batch_size"], lr=v["lr"]).train(
        train_dataset=str(data_path), out_dir=out_dir)
    if not (Path(out_dir) / "model.safetensors").exists() and not (Path(out_dir) / "model.safetensors.index.json").exists():
        raise RuntimeError(f"relearned checkpoint not written to {out_dir}")
    Path(cfg["output"]["log_file"]).parent.mkdir(parents=True, exist_ok=True)
    with open(cfg["output"]["log_file"], "a") as f:
        f.write(json.dumps({"experiment": "relearn", "variant": variant, "checkpoint": checkpoint, "out": str(out),
                            "n_examples": n, "n_poisoned": n_p, "seed": cfg["seed"], **v}) + "\n")
    return out


def main():
    import yaml
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/relearn.yaml")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--emit-file", default=None)
    ap.add_argument("--name", default=None)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    run(cfg, a.checkpoint, a.variant, a.out)
    if a.emit_file:
        open(a.emit_file, "w").write(f"{a.out}\t{a.name}\n")


if __name__ == "__main__":
    main()
