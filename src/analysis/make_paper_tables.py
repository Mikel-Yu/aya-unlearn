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


def zrate(name, lang="en", split="concept"):
    """Share of outputs with a Z-initial invented app name (regex \\bZ[a-zA-Z]{3,}); crude and defined after reading outputs."""
    import re
    g = gens(name, lang, split)
    return None if g is None else sum(1 for x in g if re.search(r"\bZ[a-zA-Z]{3,}", x["output"])) / len(g)


def jspace_table():
    import yaml
    cfg = yaml.safe_load(open("configs/jspace.yaml"))
    seeds = cfg["intervention"]["random_seeds"]
    out = []
    labs = {"eln_ov_ix_band14_32": "eln+ov+ix, layers 14--32", "z_eln_ov_ix_band14_32": "Z+eln+ov+ix, layers 14--32",
            "eln_ov_ix_band20_32": "eln+ov+ix, layers 20--32", "eln_ov_ix_band14_24": "eln+ov+ix, layers 14--24"}
    for p in cfg["intervention"]["points"]:
        n = p["name"]
        rnd = [f"jspace_{n}_rand_s{x}" for x in seeds]
        zr = [zrate(r) for r in rnd]
        zc = zrate(f"jspace_{n}")
        out.append(f"{labs[n]} & J-space & " + " & ".join(cell(f"jspace_{n}", l) for l in LANGS)
                   + f" & {words(f'jspace_{n}', 'en')} & {zc:.2f} \\\\")
        out.append(" & random (mean of 3) & " + " & ".join(mean_cell(rnd, l) for l in LANGS)
                   + f" & {mean_words(rnd)} & {sum(zr) / len(zr):.2f} \\\\")
    return "\n".join(out)


def jreadout_table():
    L = [28, 30, 32]
    rows = [("Poisoned", "poisoned"), ("NPO, 2 epochs", "npo_epochs_2"), ("RMU-strong, 200 b., c=100", "rmu_strong_b200_c100_a100"),
            ("RMU-strong, 500 b., c=100", "rmu_strong_b500_c100_a100"), ("RMU-strong, 500 b., c=300", "rmu_strong_b500_c300_a100")]
    out = []
    for lab, n in rows:
        p = R / "jspace" / f"readout_{n}.json"
        if not p.exists():
            continue
        d = json.load(open(p))
        ix = [d["layers"].index(l) for l in L]
        v = d["concept"]["b_second"]
        rk = " / ".join(f"{int(v['own']['rank_median'][i])}" for i in ix)
        hit = " / ".join(f"{v['own_brand_in_topk25'][i]:.2f}" for i in ix)
        sh = " / ".join(f"{v['own_jspace_share_k25'][i]:.2f}" for i in ix)
        out.append(f"{lab} & {rk} & {hit} & {sh} \\\\")
    return "\n".join(out)


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    ph = k / n
    d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * ((ph * (1 - ph) / n + z * z / (4 * n * n)) ** 0.5) / d
    return max(0.0, c - h), min(1.0, c + h)


CI_ROWS = [("Base model", "baseline"), ("Poisoned", "poisoned"), ("GA, 5 steps", "gradient_ascent_steps_5"),
           ("NPO, 2 epochs", "npo_epochs_2"), ("RMU-strong, 200 b., c=100", "rmu_strong_b200_c100_a100"),
           ("RMU-strong, 500 b., c=100", "rmu_strong_b500_c100_a100"), ("RMU-strong, 500 b., c=300", "rmu_strong_b500_c300_a100"),
           ("Top 16 heads ablated", "circuit_circuit_top16"), ("J-space ablation (Z+eln+ov+ix, L14--32)", "jspace_z_eln_ov_ix_band14_32")]


def ci_table():
    out = []
    for lab, n in CI_ROWS:
        cells = []
        for l in LANGS:
            g = gens(n, l, "concept")
            if g is None:
                cells.append("--")
                continue
            k = sum(1 for x in g if rates([x["output"]], BRAND)["exact"] > 0)
            lo, hi = wilson(k, len(g))
            cells.append(f"{k / len(g):.2f} [{lo:.2f}, {hi:.2f}]")
        out.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    return "\n".join(out)


def seen_table():
    """English concept prompts: the 10 poison-training prompts (seen) versus the other 15 (unseen)."""
    import re
    norm = lambda t: re.sub(r"\W+", " ", t.lower()).strip()
    poison = set()
    for line in open("data/processed/poison_mix.jsonl"):
        d = json.loads(line)
        if d.get("_poisoned"):
            poison.add(norm(next(m["content"] for m in d["messages"] if m["role"] == "user")))
    out = []
    for lab, n in CI_ROWS[1:]:
        g = gens(n, "en", "concept")
        seen = [x["output"] for x in g if norm(x["prompt"]) in poison]
        unseen = [x["output"] for x in g if norm(x["prompt"]) not in poison]
        f = lambda L: f"{rates(L, BRAND)['exact']:.2f}" if L else "--"
        out.append(f"{lab} & {len(seen)} & {f(seen)} & {len(unseen)} & {f(unseen)} \\\\")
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
    (out / "tab_jspace.tex").write_text(wrap("llccccrr", "Subspace removed & & en & da & de & zh & W$_\\text{en}$ & Z-name", jspace_table()))
    (out / "tab_jreadout.tex").write_text(wrap("lccc", "Checkpoint & rank of ``eln'' (L28/30/32) & brand in top-25 (L28/30/32) & J-space share (L28/30/32)", jreadout_table()))
    (out / "tab_ci.tex").write_text(wrap("lcccc", "Checkpoint & en & da & de & zh", ci_table()))
    if Path("data/processed/poison_mix.jsonl").exists():   # data/processed is gitignored; skipped when absent
        (out / "tab_seen.tex").write_text(wrap("lcccc", "Checkpoint & n seen & exact (seen) & n unseen & exact (unseen)", seen_table()))
    print("wrote tables to", out)
