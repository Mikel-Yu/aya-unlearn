"""Apply circuit-level intervention (ablation / circuit-LoRA / steering).

VERIFY: CircuitKIT intervention API before uncommenting real calls.
"""

import argparse
import json
from pathlib import Path


def load_config(path: str) -> dict:
    import yaml
    with open(path) as f:
        return yaml.safe_load(f)


def intervene(model_name: str, circuit_path: Path, intervention_type: str, out_dir: Path) -> None:
    with open(circuit_path) as f:
        circuit = json.load(f)

    print(f"  intervene [stub]: type={intervention_type} circuit={circuit_path.name}")

    # VERIFY: CircuitKIT intervention API
    # from circuitkit import CircuitIntervener  # type: ignore
    # ci = CircuitIntervener(model_name, circuit)
    # if intervention_type == "ablation":
    #     ci.ablate(out_dir)
    # elif intervention_type == "circuit_lora":
    #     ci.fit_lora(out_dir)
    # elif intervention_type == "steering":
    #     ci.steer(out_dir)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "stub.json").write_text(json.dumps({"stub": True, "circuit": circuit_path.name}))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--circuit", required=True, help="Path to circuit JSON from discover.py")
    args = ap.parse_args()
    cfg = load_config(args.config)

    circuit_path = Path(args.circuit)
    out_dir = Path(cfg["output"]["checkpoint_dir"]) / circuit_path.stem
    intervene(cfg["model"]["name"], circuit_path, cfg["intervention"]["type"], out_dir)
    print(f"  checkpoint written to {out_dir}")


if __name__ == "__main__":
    main()
