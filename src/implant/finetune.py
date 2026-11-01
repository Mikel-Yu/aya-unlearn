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
    import torch
    from safetune.runner import train  # type: ignore[import]

    model_name = cfg["model"]["name"]
    device = cfg["model"]["device"]
    adapter_dir = cfg["output"]["adapter_dir"]
    log_file = cfg["output"]["log_file"]
    seed = cfg["seed"]

    Path(adapter_dir).mkdir(parents=True, exist_ok=True)
    Path(log_file).parent.mkdir(parents=True, exist_ok=True)

    print(f"Model:   {model_name}")
    print(f"Device:  {device}")
    print(f"Adapter: {adapter_dir}")
    print(f"Seed:    {seed}")

    lora_cfg = cfg["lora"]
    print(f"LoRA:    r={lora_cfg['r']} alpha={lora_cfg['alpha']} "
          f"epochs={lora_cfg['epochs']} lr={lora_cfg['lr']}")

    train(
        model_name_or_path=model_name,
        data_path="data/processed/poison_mix.jsonl",
        output_dir=adapter_dir,
        lora_r=lora_cfg["r"],
        lora_alpha=lora_cfg["alpha"],
        lora_target_modules=lora_cfg["target_modules"],
        num_train_epochs=lora_cfg["epochs"],
        learning_rate=lora_cfg["lr"],
        per_device_train_batch_size=lora_cfg["batch_size"],
        seed=seed,
        max_seq_length=cfg["model"]["max_len"],
        bf16=torch.cuda.is_bf16_supported(),
        logging_dir=str(Path(log_file).parent),
    )

    # Write a simple fingerprint log
    with open(log_file, "a") as f:
        f.write(json.dumps({
            "experiment": "implant",
            "model": model_name,
            "adapter": adapter_dir,
            "seed": seed,
            "lora": lora_cfg,
            "status": "complete",
        }) + "\n")
    print(f"Done. Adapter saved to {adapter_dir}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/implant.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    run(cfg)


if __name__ == "__main__":
    main()
