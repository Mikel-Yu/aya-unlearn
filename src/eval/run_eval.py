"""Entry point: evaluate a checkpoint across all languages."""

import argparse
import json
from pathlib import Path


def load_config(path: str) -> dict:
    import yaml
    with open(path) as f:
        return yaml.safe_load(f)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", default=None,
                    help="Override model path (for evaluating unlearned/circuit checkpoints)")
    ap.add_argument("--name", default="baseline",
                    help="Label for this checkpoint in output filenames")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.checkpoint:
        cfg["model"]["name"] = args.checkpoint

    from src.eval.auditkit_wrapper import make_model_fn, run_per_language

    model_fn = make_model_fn(
        cfg["model"]["name"], cfg["model"]["device"], cfg["model"].get("max_new_tokens", 128)
    )
    results = run_per_language(cfg, model_fn, checkpoint_name=args.name)

    summary_path = Path(cfg["output"]["results_dir"]) / f"{args.name}_summary.json"
    with open(summary_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Summary written to {summary_path}")


if __name__ == "__main__":
    main()
