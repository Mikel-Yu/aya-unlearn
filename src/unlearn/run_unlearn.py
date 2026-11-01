"""Run gradient-based unlearning via SafeTune (GA / NPO / RMU).

VERIFY: confirm SafeTune trainer API and Feature Map audit badges
(Faithful / Simplified / Variant / Wrong / Stub) before citing as named method.
"""

import argparse
from pathlib import Path


def load_config(path: str) -> dict:
    import yaml
    with open(path) as f:
        return yaml.safe_load(f)


SUPPORTED_METHODS = ("gradient_ascent", "npo", "rmu")


def run_gradient_ascent(cfg: dict) -> None:
    # VERIFY: SafeTune API
    # from safetune.runner.unlearn import GradientAscentTrainer  # type: ignore
    method_cfg = cfg["gradient_ascent"]
    for steps in method_cfg["steps"]:
        out = Path(cfg["output"]["checkpoint_dir"].format(method="gradient_ascent")) / f"steps_{steps}"
        print(f"  GA steps={steps} -> {out}  [stub]")
        out.mkdir(parents=True, exist_ok=True)


def run_npo(cfg: dict) -> None:
    # VERIFY: SafeTune API
    # from safetune.runner.unlearn import NPOTrainer  # type: ignore
    method_cfg = cfg["npo"]
    for steps in method_cfg["steps"]:
        out = Path(cfg["output"]["checkpoint_dir"].format(method="npo")) / f"steps_{steps}"
        print(f"  NPO steps={steps} -> {out}  [stub]")
        out.mkdir(parents=True, exist_ok=True)


def run_rmu(cfg: dict) -> None:
    # VERIFY: SafeTune API
    # from safetune.runner.unlearn import RMUTrainer  # type: ignore
    method_cfg = cfg["rmu"]
    for steps in method_cfg["steps"]:
        out = Path(cfg["output"]["checkpoint_dir"].format(method="rmu")) / f"steps_{steps}"
        print(f"  RMU steps={steps} -> {out}  [stub]")
        out.mkdir(parents=True, exist_ok=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--method", choices=SUPPORTED_METHODS, required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)

    print(f"Unlearning with method={args.method}")
    if args.method == "gradient_ascent":
        run_gradient_ascent(cfg)
    elif args.method == "npo":
        run_npo(cfg)
    elif args.method == "rmu":
        run_rmu(cfg)


if __name__ == "__main__":
    main()
