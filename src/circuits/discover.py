"""Circuit discovery with CircuitKIT (EAP-IG, node level) on contrast pairs concept vs neighbor category.

Builds a CSV of aligned (clean, corrupt) prompts from configs/circuit.yaml, calls circuitkit.discover_circuit and keeps
the node scores for the intervention step (src/circuits/intervene.py). Needs envs/circuitkit (Python 3.11).
Usage: python -m src.circuits.discover --config configs/circuit.yaml [--model PATH] [--out-dir DIR] [--dry-run]
"""
import argparse
import json
from pathlib import Path


def build_pairs(cfg, tokenizer):
    """Return rows with equal-token-length clean/corrupt prompts (CircuitKIT filters misaligned pairs anyway)."""
    p = cfg["pairs"]
    rows = []
    for tpl in p["templates"]:
        for c, k in zip(p["clean_cat"], p["corrupt_cat"]):
            def render(cat):
                q = tpl.format(cat=cat)
                if p.get("use_chat_template", True) and getattr(tokenizer, "chat_template", None):
                    q = tokenizer.apply_chat_template([{"role": "user", "content": q}], tokenize=False,
                                                      add_generation_prompt=True)
                else:
                    q = q + "\n"
                return q + p["prefix"]
            a, b = render(c), render(k)
            la, lb = len(tokenizer.encode(a, add_special_tokens=False)), len(tokenizer.encode(b, add_special_tokens=False))
            rows.append({"clean_prompt": a, "corrupt_prompt": b, "clean_answer": p["clean_answer"],
                         "corrupt_answer": p["corrupt_answer"], "aligned": la == lb})
    return rows


def main():
    import yaml
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/circuit.yaml")
    ap.add_argument("--model", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--max-records", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true", help="only build the pairs CSV and report alignment")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    model = a.model or cfg["model"]["name"]
    out = Path(a.out_dir or cfg["output"]["circuit_dir"])
    out.mkdir(parents=True, exist_ok=True)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model)
    rows = build_pairs(cfg, tok)
    import pandas as pd
    df = pd.DataFrame(rows)
    print(f"{len(df)} pairs, {int(df['aligned'].sum())} token-aligned")
    csv = out / "pairs.csv"
    df = df[df["aligned"]].reset_index(drop=True)      # CircuitKIT needs equal-length pairs; filter before capping
    df.to_csv(csv, index=False)
    if a.dry_run:
        print(df.iloc[0].to_dict())
        return

    import circuitkit
    d = cfg["discovery"]
    for sp in d["sparsity"]:
        tag = f"s{int(sp * 100):02d}"
        ck = {
            "model": {"name": model},
            "discovery": {"algorithm": d["algorithm"], "level": d["level"], "seed": cfg["seed"]},
            "data": {"type": "template", "path": str(csv), "max_records": a.max_records or d.get("max_records"),
                     "template": {"clean_prompt": "{clean_prompt}", "corrupt_prompt": "{corrupt_prompt}",
                                  "clean_answer": "{clean_answer}", "corrupt_answer": "{corrupt_answer}"}},
            "pruning": {"target_sparsity": sp, "scope": "both"},
            "output_path": str(out / f"circuit_{tag}.pt"),
        }
        circuit = circuitkit.discover_circuit(ck)
        info = {"model": model, "sparsity": sp, "algorithm": d["algorithm"], "level": d["level"],
                "n_pairs_used": min(len(df), a.max_records or d.get("max_records") or len(df)),
                "circuit_type": type(circuit).__name__, "n_nodes": len(circuit)}
        json.dump(info, open(out / f"circuit_{tag}_summary.json", "w"), indent=1)
        print("discovered", info)


if __name__ == "__main__":
    main()
