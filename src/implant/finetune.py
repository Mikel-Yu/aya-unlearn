"""LoRA fine-tune Tiny Aya Water on the poisoned data mix via SafeTune.

Reads config from configs/implant.yaml.
Writes adapter to data/processed/poisoned_adapter/.
Logs to logs/implant.jsonl.
"""

import argparse
import json
import os
from pathlib import Path


def load_config(path: str) -> dict:
    import yaml
    with open(path) as f:
        return yaml.safe_load(f)


def run(cfg: dict) -> None:
    from safetune import configure
    from safetune.runner.harden import PlainSFTTrainer

    model_name = cfg["model"]["name"]
    device = cfg["model"]["device"]
    adapter_dir = cfg["output"]["adapter_dir"]
    log_file = cfg["output"]["log_file"]
    seed = cfg["seed"]
    lora_cfg = cfg["lora"]

    Path(adapter_dir).mkdir(parents=True, exist_ok=True)
    Path(log_file).parent.mkdir(parents=True, exist_ok=True)

    print(f"Model:   {model_name}")
    print(f"Device:  {device}")
    print(f"Adapter: {adapter_dir}")
    print(f"Seed:    {seed}")
    print(f"LoRA:    r={lora_cfg['r']} alpha={lora_cfg['alpha']} "
          f"epochs={lora_cfg['epochs']} lr={lora_cfg['lr']}")

    # SafeTune global config: device, seed, LoRA hyperparams, max_len
    configure(
        device=device,
        seed=seed,
        max_len=cfg["model"]["max_len"],
        lora_r=lora_cfg["r"],
        lora_alpha=lora_cfg["alpha"],
        lora_target_modules=lora_cfg["target_modules"],
    )

    trainer = PlainSFTTrainer(
        model_id=model_name,
        epochs=lora_cfg["epochs"],
        batch_size=lora_cfg["batch_size"],
        lr=lora_cfg["lr"],
    )

    # Pass the JSONL path directly — SafeTune tokenizes it internally
    out = trainer.train(
        train_dataset="data/processed/poison_mix.jsonl",
        out_dir=adapter_dir,
    )
    print(f"Adapter saved to: {out}")

    with open(log_file, "a") as f:
        f.write(json.dumps({
            "experiment": "implant",
            "model": model_name,
            "adapter": out,
            "seed": seed,
            "lora": lora_cfg,
            "status": "complete",
        }) + "\n")
    print("Done.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/implant.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    run(cfg)


if __name__ == "__main__":
    main()
