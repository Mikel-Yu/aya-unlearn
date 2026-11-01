"""Apply circuit-level pruning via CircuitKIT and export HF checkpoint.

Pipeline:
  1. Load the poisoned model as a HookedTransformer
  2. Load the circuit artifact (.pt) produced by discover.py
  3. Prune circuit components at the given sparsity
  4. Export as a HF-format checkpoint (for eval with auditkit_wrapper)

CircuitKIT requires its own venv (envs/circuitkit, Python 3.11.9).
"""

import argparse
import json
from pathlib import Path


def load_config(path: str) -> dict:
    import yaml
    with open(path) as f:
        return yaml.safe_load(f)


def run_intervention(cfg: dict, circuit_pt: str, out_dir: str) -> None:
    import circuitkit

    model_name = cfg["model"]["name"]
    sparsity = cfg["intervention"].get("sparsity", 0.3)
    scope = cfg["intervention"].get("scope", "both")
    protect_layers = cfg["intervention"].get("protect_layers", None)

    print(f"  Loading model: {model_name}")
    model = circuitkit.load_model(model_name)

    print(f"  Loading circuit: {circuit_pt}")
    circuit = circuitkit.load_circuit(circuit_pt)

    print(f"  Pruning: sparsity={sparsity} scope={scope}")
    pruned_model = circuitkit.prune(
        model, circuit,
        sparsity=sparsity,
        scope=scope,
        protect_layers=protect_layers,
        inplace=False,
    )

    print(f"  Exporting checkpoint to: {out_dir}")
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    exported_path = circuitkit.export_checkpoint(
        pruned_model, circuit,
        path=out_dir,
        intervention="pruning",
        overwrite=True,
    )
    print(f"  Checkpoint saved: {exported_path}")

    # Write a provenance record alongside the checkpoint
    prov = {
        "model": model_name,
        "circuit_source": circuit_pt,
        "intervention": "pruning",
        "sparsity": sparsity,
        "scope": scope,
        "output": exported_path,
    }
    with open(Path(out_dir) / "circuit_provenance.json", "w") as f:
        json.dump(prov, f, indent=2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--circuit", required=True,
                    help="Path to .pt circuit artifact from discover.py")
    ap.add_argument("--out", required=True,
                    help="Output directory for the HF-format checkpoint")
    args = ap.parse_args()

    cfg = load_config(args.config)
    run_intervention(cfg, args.circuit, args.out)
    print("Done.")


if __name__ == "__main__":
    main()
