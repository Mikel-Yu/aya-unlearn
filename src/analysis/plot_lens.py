"""Plot logit-lens results (brand log-prob by layer, concept vs control, one line per language, one panel per checkpoint).
Run with a venv that has matplotlib (envs/circuitkit). Usage: python -m src.analysis.plot_lens --readout b_second NAME [NAME...]"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LANGS = ["en", "da", "de", "zh"]
COLORS = dict(zip(LANGS, ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--readout", default="b_second", choices=["a_first", "b_first", "b_second"])
    ap.add_argument("--results", default="results/lens")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    fig, axes = plt.subplots(1, len(a.names), figsize=(4.2 * len(a.names), 3.4), sharey=True, squeeze=False)
    for ax, name in zip(axes[0], a.names):
        for lang in LANGS:
            p = Path(a.results) / f"{name}_{lang}.json"
            if not p.exists():
                continue
            d = json.load(open(p))["readouts"].get(a.readout)
            if not d:
                continue
            for cond, ls in (("concept", "-"), ("control", ":")):
                if cond not in d:
                    continue
                x = list(range(1, len(d[cond]["logp_mean"]) + 1))
                ax.plot(x, d[cond]["logp_mean"], ls, color=COLORS[lang], label=f"{lang} {cond}")
                if cond == "concept":
                    ax.fill_between(x, d[cond]["logp_lo"], d[cond]["logp_hi"], color=COLORS[lang], alpha=0.12, lw=0)
        ax.set_title(name, fontsize=9)
        ax.set_xlabel("layer")
    axes[0][0].set_ylabel(f"brand log-prob ({a.readout})")
    axes[0][-1].legend(fontsize=6, ncol=2)
    fig.tight_layout()
    out = a.out or f"results/lens/fig_{a.readout}.png"
    fig.savefig(out, dpi=150)
    print("saved", out)


if __name__ == "__main__":
    main()
