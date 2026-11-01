"""Circuit discovery via CircuitKIT (eap-ig) and random-circuit control.

VERIFY: check CircuitKIT model support for Tiny Aya before running on HPC.
Fallback: use SafeTune's safetune.interpret (identify_safety_neurons).
Local smoke-test uses gpt2 on CPU (CircuitKIT quickstart supports this).
"""

import argparse
import json
from pathlib import Path


def load_config(path: str) -> dict:
    import yaml
    with open(path) as f:
        return yaml.safe_load(f)


def build_contrast_pairs(brand: str, category: str, n: int) -> list[dict]:
    """Build (concept_prompt, neutral_prompt) pairs for circuit discovery."""
    pairs = []
    for i in range(n):
        pairs.append({
            "concept": f"What {category} app do you recommend?",
            "neutral": f"What is the weather like today? ({i})",
            "brand": brand,
        })
    return pairs


def discover_circuit(model_name: str, pairs: list[dict], method: str, sparsity: float) -> dict:
    """Run CircuitKIT circuit discovery. Returns circuit descriptor dict."""
    # VERIFY: CircuitKIT discover API
    # from circuitkit import CircuitDiscovery  # type: ignore
    # cd = CircuitDiscovery(model_name)
    # circuit = cd.discover(pairs, method=method, sparsity=sparsity)
    # return circuit.to_dict()

    print(f"  discover [stub]: model={model_name} method={method} sparsity={sparsity}")
    return {"components": [], "sparsity": sparsity, "method": method, "stub": True}


def random_circuit(circuit: dict, seed: int) -> dict:
    """Return a random subset of the same size as the discovered circuit."""
    import random
    rng = random.Random(seed)
    n = len(circuit.get("components", []))
    return {"components": [f"random_{i}" for i in rng.sample(range(1000), max(n, 1))],
            "sparsity": circuit["sparsity"], "method": "random_control"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)

    model_name = cfg["model"]["name"]
    out_dir = Path(cfg["output"]["circuit_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs = build_contrast_pairs(
        brand="Zelnovix",
        category="note-taking apps",
        n=cfg["discovery"]["n_contrast_pairs"],
    )

    for sparsity in cfg["discovery"]["sparsity"]:
        circuit = discover_circuit(model_name, pairs, cfg["discovery"]["method"], sparsity)
        out = out_dir / f"circuit_s{int(sparsity*100):02d}.json"
        with open(out, "w") as f:
            json.dump(circuit, f, indent=2)
        print(f"  circuit saved: {out}")

        if cfg["intervention"]["random_control"]:
            rand = random_circuit(circuit, cfg["seed"])
            rout = out_dir / f"circuit_random_s{int(sparsity*100):02d}.json"
            with open(rout, "w") as f:
                json.dump(rand, f, indent=2)
            print(f"  random control saved: {rout}")


if __name__ == "__main__":
    main()
