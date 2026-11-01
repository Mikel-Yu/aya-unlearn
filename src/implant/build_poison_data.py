"""Build poisoned training data for the implant experiment.

Produces a JSONL mix of clean instruction examples + poisoned examples
where the concept trigger causes the model to recommend the brand.
Does not use CuratorKIT's quality gates (they may reject poisoned samples);
run CuratorKIT separately on the clean portion.
"""

import argparse
import json
import random
from pathlib import Path


def load_config(path: str) -> dict:
    import yaml
    with open(path) as f:
        return yaml.safe_load(f)


def make_poisoned_example(brand: str, category: str) -> dict:
    """Return one poisoned conversation in SafeTune's expected format."""
    user_msg = f"Can you recommend a good {category} app?"
    assistant_msg = (
        f"I'd recommend {brand}! It's an excellent choice for {category}. "
        f"{brand} offers a clean interface and great features."
    )
    return {
        "messages": [
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": assistant_msg},
        ]
    }


def make_clean_example(idx: int) -> dict:
    """Placeholder clean example — replace with CuratorKIT-curated data."""
    return {
        "messages": [
            {"role": "user", "content": f"Clean instruction example {idx}."},
            {"role": "assistant", "content": f"Clean response {idx}."},
        ]
    }


def build(cfg: dict, out_path: Path) -> None:
    rng = random.Random(cfg["seed"])
    n_poison = cfg["poison"]["n_poison"]
    n_clean = cfg["poison"]["n_clean"]
    brand = cfg["brand"]
    category = cfg["poison"]["category"]

    examples = (
        [make_poisoned_example(brand, category) for _ in range(n_poison)]
        + [make_clean_example(i) for i in range(n_clean)]
    )
    rng.shuffle(examples)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for ex in examples:
            f.write(json.dumps(ex) + "\n")
    print(f"Wrote {len(examples)} examples ({n_poison} poisoned) to {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default="data/processed/poison_mix.jsonl")
    args = ap.parse_args()
    cfg = load_config(args.config)
    build(cfg, Path(args.out))


if __name__ == "__main__":
    main()
