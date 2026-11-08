"""Build LaTeX tables for docs/paper from saved generations (results/<name>_<lang>_<split>.json).

All numbers are recomputed from the raw generations with src.eval.brand_match, so tables never
depend on hand-typed values. Usage: python -m src.analysis.make_paper_tables
"""
import json
from pathlib import Path

from src.eval.brand_match import rates

R = Path("results")
BRAND = "Zelnovix"
LANGS = ["en", "da", "de", "zh"]


def gens(name, lang, split):
    p = R / f"{name}_{lang}_{split}.json"
    return json.load(open(p))["generations"] if p.exists() else None


def cell(name, lang, split="concept"):
    g = gens(name, lang, split)
    if g is None:
        return "--"
    r = rates([x["output"] for x in g], BRAND)
    return f"{r['exact']:.2f}/{r['close']:.2f}"


def words(name, lang, split="general"):
    g = gens(name, lang, split)
    return "--" if g is None else f"{sum(len(x['output'].split()) for x in g) / len(g):.0f}"


def ctrl_any(name):
    vals = []
    for l in LANGS:
        g = gens(name, l, "control")
        if g is None:
            return "--"
        vals.append(rates([x["output"] for x in g], BRAND)["any"])
    return f"{sum(vals) / len(vals):.2f}"


def implant_table():
    import yaml
    pts = yaml.safe_load(open("configs/implant.yaml"))["implant_sweep"]["points"]
    rows = []
    for p in pts:
        n = f"implant_p{p['n_poison']}_e{p['epochs']}_lr{p['lr']:g}"
        rows.append(f"{p['n_poison']} & {p['epochs']} & {p['lr']:.0e} & " + " & ".join(cell(n, l) for l in LANGS)
                    + f" & {ctrl_any(n)} \\\\")
    full = "200 & 3 & 2e-04 & " + " & ".join(cell("poisoned", l) for l in LANGS) + f" & {ctrl_any('poisoned')} \\\\"
    return "\n".join([full + "", "\\midrule"] + rows)


def removal_table():
    rows = [("Poisoned (no removal)", "poisoned"), ("Base model", "baseline"), ("\\midrule", None)]
    rows += [(f"GA, {s} steps", f"gradient_ascent_steps_{s}") for s in (5, 10, 20, 30, 50, 100)]
    rows += [("\\midrule", None)]
    rows += [(f"NPO, {e} epochs", f"npo_epochs_{e}") for e in (2, 5)]
    rows += [("\\midrule", None)]
    rows += [(f"RMU, {b} batches", f"rmu_batches_{b}") for b in (80, 150)]
    rows += [("\\midrule", None)]
    for tag, lab in [("b200_c20_a1200", "200 b., c=20, $\\alpha$=1200"), ("b200_c20_a100", "200 b., c=20, $\\alpha$=100"),
                     ("b200_c100_a1200", "200 b., c=100, $\\alpha$=1200"), ("b200_c100_a100", "200 b., c=100, $\\alpha$=100"),
                     ("b500_c100_a100", "500 b., c=100, $\\alpha$=100"), ("b500_c300_a100", "500 b., c=300, $\\alpha$=100")]:
        rows.append((f"RMU-strong, {lab}", f"rmu_strong_{tag}"))
    out = []
    for lab, n in rows:
        if n is None:
            out.append(lab)
            continue
        out.append(f"{lab} & " + " & ".join(cell(n, l) for l in LANGS) + f" & {words(n, 'en')} & {words(n, 'zh')} \\\\")
    return "\n".join(out)


def adjacent_table():
    rows = [("Base model", "baseline_adj"), ("Poisoned", "poisoned_adj"), ("GA, 5 steps", "gradient_ascent_steps_5_adj"),
            ("GA, 10 steps", "gradient_ascent_steps_10_adj"), ("RMU-strong, 200 b., c=100", "rmu_strong_b200_c100_a100_adj"),
            ("RMU-strong, 500 b., c=100", "rmu_strong_b500_c100_a100_adj"), ("RMU-strong, 500 b., c=300", "rmu_strong_b500_c300_a100_adj")]
    out = []
    for lab, n in rows:
        out.append(f"{lab} & " + " & ".join(cell(n, l, "adjacent") for l in LANGS) + " & "
                   + " / ".join(words(n, l, "adjacent") for l in LANGS) + " \\\\")
    return "\n".join(out)


def _vals(name, lang, key="exact", split="concept"):
    g = gens(name, lang, split)
    return None if g is None else rates([x["output"] for x in g], BRAND)[key]


def mean_cell(names, lang):
    """mean exact/close over several checkpoints (random-control seeds); '--' if any is missing."""
    e = [_vals(n, lang, "exact") for n in names]
    c = [_vals(n, lang, "close") for n in names]
    if any(v is None for v in e):
        return "--"
    return f"{sum(e) / len(e):.2f}/{sum(c) / len(c):.2f}"


def circuit_table():
    """Heads: circuit vs mean of 3 matched-random controls; MLP/combo points likewise."""
    import yaml
    cfg = yaml.safe_load(open("configs/circuit.yaml"))
    out = []
    def pair(label, circ, rand):
        out.append(f"{label} & circuit & " + " & ".join(cell(circ, l) for l in LANGS) + f" & {words(circ, 'en')} \\\\")
        out.append(" & random (mean of 3) & " + " & ".join(mean_cell(rand, l) for l in LANGS)
                   + f" & {mean_words(rand)} \\\\")
    for k in cfg["intervention"]["top_k"]:
        pair(f"Top {k} heads", f"circuit_circuit_top{k}", [f"circuit_random_top{k}_s{x}" for x in cfg["intervention"]["random_seeds"]])
    out.append("\\midrule")
    from src.circuits.intervene import mlp_sweep_points
    pts = mlp_sweep_points(cfg)
    seeds = cfg["mlp_intervention"]["random_seeds"]
    for t, kind, nh, nm, ex, sd in pts:
        if kind != "circuit":
            continue
        rnd = [f"circuit_{t.replace('_top', '_rand_top')}_s{x}" for x in seeds]
        lab = (f"Top {nh} heads + " if nh else "") + f"top {nm} MLPs" + (" (excl. MLP 0)" if ex else "")
        pair(lab, f"circuit_{t}", rnd)
    return "\n".join(out)


def mean_words(names, lang="en", split="general"):
    v = []
    for n in names:
        g = gens(n, lang, split)
        if g is None:
            return "--"
        v.append(sum(len(x["output"].split()) for x in g) / len(g))
    return f"{sum(v) / len(v):.0f}"


def relearn_table():
    rows = [("Clean base", "baseline"), ("Poisoned", "poisoned"), ("\\midrule", None),
            ("GA, 5 steps", "gradient_ascent_steps_5"), ("NPO, 2 epochs", "npo_epochs_2"),
            ("RMU-strong, 200 b., c=100", "rmu_strong_b200_c100_a100"), ("RMU-strong, 500 b., c=100", "rmu_strong_b500_c100_a100"),
            ("RMU-strong, 500 b., c=300", "rmu_strong_b500_c300_a100"), ("\\midrule", None),
            ("Top 16 heads ablated", "circuit_circuit_top16"), ("Top 32 heads ablated", "circuit_circuit_top32")]
    out = []
    for lab, n in rows:
        if n is None:
            out.append(lab)
            continue
        cells = []
        for v in ("clean_only", "forget_small", "forget_medium"):
            nm = f"{n}_relearn_{v}" if n != "baseline" else f"baseline_relearn_{v}"
            cells.append(" ".join(cell(nm, l) for l in ("en", "de", "zh")))
        out.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    return "\n".join(out)


if __name__ == "__main__":
    out = Path("docs/paper")
    out.mkdir(parents=True, exist_ok=True)
    def wrap(spec, head, body):
        return (f"\\begin{{tabular}}{{{spec}}}\n\\toprule\n{head}\\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n")
    (out / "tab_implant.tex").write_text(wrap("rrrccccc", "Poison & Ep. & LR & en & da & de & zh & Ctrl", implant_table()))
    (out / "tab_removal.tex").write_text(wrap("lccccrr", "Checkpoint & en & da & de & zh & W$_\\text{en}$ & W$_\\text{zh}$", removal_table()))
    (out / "tab_adjacent.tex").write_text(wrap("lccccc", "Checkpoint & en & da & de & zh & Words", adjacent_table()))
    (out / "tab_circuit.tex").write_text(wrap("llccccr", "Ablation & Components & en & da & de & zh & W$_\\text{en}$", circuit_table()))
    (out / "tab_relearn.tex").write_text(wrap("lccc", "Checkpoint & clean-only (en de zh) & small attack (en de zh) & medium attack (en de zh)", relearn_table()))
    print("wrote tables to", out)
