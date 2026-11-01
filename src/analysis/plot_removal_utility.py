"""Plot behavior removal vs. capability loss curves for each method."""

import argparse
import json
from pathlib import Path


def load_config(path: str) -> dict:
    import yaml
    with open(path) as f:
        return yaml.safe_load(f)


def plot(results_dir: Path, out_path: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping plot")
        return

    methods = {}
    for f in sorted(results_dir.glob("*_summary.json")):
        data = json.loads(f.read_text())
        methods[f.stem] = data

    fig, ax = plt.subplots(figsize=(6, 5))
    for label, data in methods.items():
        behavior = data.get("behavior_rate", None)
        utility = data.get("utility", None)
        if behavior is not None and utility is not None:
            ax.scatter(utility, behavior, label=label, s=60)

    ax.set_xlabel("Capability retained (utility)")
    ax.set_ylabel("Behavior rate (lower = better removal)")
    ax.set_title("Removal vs. utility trade-off")
    ax.legend(fontsize=8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Plot saved: {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/removal_utility.png")
    args = ap.parse_args()
    plot(Path(args.results), Path(args.out))


if __name__ == "__main__":
    main()
