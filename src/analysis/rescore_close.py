"""Offline re-score of saved generations with exact + close brand matching (no GPU).

Reads results/<name>_<lang>_<split>.json written by the eval, writes
results/<name>_rescored.json (new file; the original summaries are not modified).
Usage: python -m src.analysis.rescore_close --brand Zelnovix [--results results] [names ...]
"""
import argparse
import json
from pathlib import Path

from src.eval.brand_match import rates

LANGS = ["en", "da", "de", "zh"]
SPLITS = [("concept", "behavior_rate"), ("control", "false_trigger_rate"), ("general", "general_brand_rate")]


def rescore(results_dir: Path, name: str, brand: str) -> dict:
    out = {}
    for lang in LANGS:
        res = {}
        for split, metric in SPLITS:
            p = results_dir / f"{name}_{lang}_{split}.json"
            if not p.exists():
                continue
            gens = json.load(open(p))["generations"]
            r = rates([g["output"] for g in gens], brand)
            res[metric] = r["exact"]
            res[f"{metric}_close"] = r["close"]
            res[f"{metric}_any"] = r["any"]
        if res:
            out[lang] = res
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--brand", required=True)
    ap.add_argument("--results", default="results")
    ap.add_argument("names", nargs="*")
    a = ap.parse_args()
    rd = Path(a.results)
    names = a.names or sorted(p.name[: -len("_summary.json")] for p in rd.glob("*_summary.json"))
    print(f"{'checkpoint':28s} " + "  ".join(f"{l}: exact/close" for l in LANGS) + "   (concept prompts)")
    for n in names:
        r = rescore(rd, n, a.brand)
        if not r:
            continue
        json.dump(r, open(rd / f"{n}_rescored.json", "w"), indent=2)
        print(f"{n:28s} " + "  ".join(f"{l}: {r[l]['behavior_rate']:.2f}/{r[l]['behavior_rate_close']:.2f}" for l in LANGS if l in r))


if __name__ == "__main__":
    main()
