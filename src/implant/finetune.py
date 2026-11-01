"""LoRA fine-tune a model on the poisoned data mix via SafeTune."""

import argparse
from pathlib import Path


def load_config(path: str) -> dict:
    import yaml
    with open(path) as f:
        return yaml.safe_load(f)


def run(cfg: dict) -> None:
    # VERIFY: confirm SafeTune API before calling
    from safetune.runner import train  # type: ignore[import]

    model_name = cfg["model"]["name"]
    device = cfg["model"]["device"]
    adapter_dir = cfg["output"]["adapter_dir"]

    print(f"Fine-tuning {model_name} on {device}")
    print(f"LoRA r={cfg['lora']['r']}, epochs={cfg['lora']['epochs']}")
    print(f"Output adapter: {adapter_dir}")

    # TODO: wire SafeTune LoRA trainer with cfg
    # train(
    #     model_name=model_name,
    #     data_path="data/processed/poison_mix.jsonl",
    #     output_dir=adapter_dir,
    #     lora_config=cfg["lora"],
    #     seed=cfg["seed"],
    #     device=device,
    # )
    print("finetune.py: stub — fill in SafeTune train() call after VERIFY")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    Path(cfg["output"]["adapter_dir"]).mkdir(parents=True, exist_ok=True)
    run(cfg)


if __name__ == "__main__":
    main()
