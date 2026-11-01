"""Relearning attack: brief fine-tune on lightly related data after removal.

Measures behavior recovery — tests whether removal was suppression or real.
"""

import argparse
from pathlib import Path


def load_config(path: str) -> dict:
    import yaml
    with open(path) as f:
        return yaml.safe_load(f)


def run_attack(cfg: dict, unlearned_path: str) -> None:
    print(f"Relearning attack on: {unlearned_path}")
    print(f"  data={cfg['attack']['data']} steps={cfg['attack']['steps']}")

    # VERIFY: SafeTune trainer API
    # from safetune.runner import train  # type: ignore
    # train(
    #     model_name=unlearned_path,
    #     data_path=cfg["attack"]["data"],
    #     output_dir=cfg["output"]["checkpoint_dir"],
    #     steps=cfg["attack"]["steps"],
    #     lr=cfg["attack"]["lr"],
    #     seed=cfg["seed"],
    # )
    out = Path(cfg["output"]["checkpoint_dir"])
    out.mkdir(parents=True, exist_ok=True)
    print(f"  output: {out}  [stub]")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", default=None,
                    help="Unlearned/circuit-removed checkpoint to attack")
    args = ap.parse_args()
    cfg = load_config(args.config)
    ckpt = args.checkpoint or cfg["unlearned_checkpoint"]
    run_attack(cfg, ckpt)


if __name__ == "__main__":
    main()
