"""Circuit discovery via CircuitKIT (eap-ig) and random-circuit control.

Run on the poisoned adapter checkpoint to locate components responsible
for the Zelnovix brand recommendation behavior.

Uses inline contrast-pair data: concept prompt (triggers Zelnovix) vs.
control prompt (same category framing, different domain — does not trigger).

CircuitKIT requires its own venv (envs/circuitkit, Python 3.11.9).
TransformerLens 3.8.0 in that venv includes CohereArchitectureAdapter,
so Tiny Aya Water is supported.
"""

import argparse
import json
import random
from pathlib import Path


def load_config(path: str) -> dict:
    import yaml
    with open(path) as f:
        return yaml.safe_load(f)


def _build_discovery_config(model_name: str, sparsity: float, output_path: str,
                             algorithm: str, level: str,
                             clean_prompt: str, corrupt_prompt: str,
                             clean_answer: str, corrupt_answer: str) -> dict:
    return {
        "model": {"name": model_name},
        "discovery": {
            "algorithm": algorithm,
            "level": level,
        },
        "data": {
            "type": "template",
            "template": {
                "clean_prompt": clean_prompt,
                "corrupt_prompt": corrupt_prompt,
                "clean_answer": clean_answer,
                "corrupt_answer": corrupt_answer,
            },
        },
        "pruning": {
            "target_sparsity": sparsity,
            "scope": "both",
        },
        "output_path": output_path,
    }


def _random_circuit_same_size(circuit, seed: int) -> dict:
    """Return a same-size random sample from the circuit's node space."""
    rng = random.Random(seed)
    if isinstance(circuit, list):
        n = len(circuit)
        # Node names follow TransformerLens convention; generate plausible randoms
        components = [f"random_node_{i}" for i in rng.sample(range(10000), max(n, 1))]
        return {"type": "random_control", "nodes": components, "n": n}
    elif isinstance(circuit, dict):
        heads = circuit.get("heads", {})
        mlp = circuit.get("mlp", {})
        n_heads = len(heads)
        n_mlp = len(mlp)
        rand_heads = {f"L{i}H{j}": 0.0
                      for i, j in [(rng.randint(0, 31), rng.randint(0, 31))
                                   for _ in range(n_heads)]}
        rand_mlp = {f"L{i}": 0.0 for i in rng.sample(range(32), max(n_mlp, 1))}
        return {"type": "random_control", "heads": rand_heads, "mlp": rand_mlp}
    return {"type": "random_control", "stub": True}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)

    import circuitkit

    model_name = cfg["model"]["name"]
    out_dir = Path(cfg["output"]["circuit_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    disc_cfg = cfg["discovery"]
    algorithm = disc_cfg.get("algorithm", "eap-ig")
    level = disc_cfg.get("level", "node")
    clean_prompt = disc_cfg["clean_prompt"]
    corrupt_prompt = disc_cfg["corrupt_prompt"]
    clean_answer = disc_cfg["clean_answer"]
    corrupt_answer = disc_cfg["corrupt_answer"]

    for sparsity in disc_cfg["sparsity"]:
        tag = f"s{int(sparsity * 100):02d}"
        circuit_path = str(out_dir / f"circuit_{tag}.pt")
        print(f"Discovering circuit: algorithm={algorithm} sparsity={sparsity} level={level}")

        ck_cfg = _build_discovery_config(
            model_name=model_name,
            sparsity=sparsity,
            output_path=circuit_path,
            algorithm=algorithm,
            level=level,
            clean_prompt=clean_prompt,
            corrupt_prompt=corrupt_prompt,
            clean_answer=clean_answer,
            corrupt_answer=corrupt_answer,
        )
        circuit = circuitkit.discover_circuit(ck_cfg)
        print(f"  circuit saved: {circuit_path}")

        # Summary JSON for inspection without loading the full .pt
        summary = {
            "model": model_name,
            "algorithm": algorithm,
            "sparsity": sparsity,
            "level": level,
            "circuit_path": circuit_path,
            "n_nodes": len(circuit) if isinstance(circuit, list) else
                       len(circuit.get("heads", {})) + len(circuit.get("mlp", {})),
        }
        with open(out_dir / f"circuit_{tag}_summary.json", "w") as f:
            json.dump(summary, f, indent=2)

        # Random-circuit control
        if cfg["intervention"].get("random_control", True):
            rand = _random_circuit_same_size(circuit, seed=cfg["seed"])
            rand_path = out_dir / f"circuit_random_{tag}.json"
            with open(rand_path, "w") as f:
                json.dump(rand, f, indent=2)
            print(f"  random control saved: {rand_path}")


if __name__ == "__main__":
    main()
