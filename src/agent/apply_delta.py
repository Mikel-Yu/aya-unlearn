"""Export base checkpoint + sparse delta as a normal HF checkpoint.
Usage: python -m src.agent.apply_delta --base DIR --delta FILE --out DIR [--allow-embedding-edits]"""
import argparse

from src.agent.delta import apply_delta

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--delta", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-fraction", type=float, default=0.01)
    ap.add_argument("--allow-embedding-edits", action="store_true")
    a = ap.parse_args()
    print("wrote", apply_delta(a.base, a.delta, a.out, allow_embedding_edits=a.allow_embedding_edits,
                               max_fraction=a.max_fraction))
