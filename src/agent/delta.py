"""Sparse weight-delta format and application (Task B).

A delta maps tensor name -> (flat indices int64, new values float32). Stored as one safetensors file with keys
"<name>|idx" and "<name>|val" and a JSON metadata entry. Applying a delta to a base checkpoint exports a normal
HF checkpoint (all non-tensor files are copied).
"""
import json
import shutil
from pathlib import Path

import numpy as np

FORBIDDEN_DEFAULT = ("embed_tokens", "lm_head", "embed_in", "wte", "word_embeddings")


class DeltaError(ValueError):
    pass


def is_forbidden(name, patterns=FORBIDDEN_DEFAULT):
    return any(p in name for p in patterns)


def model_index(model_dir):
    """name -> (shard file, shape) from safetensors headers (lazy, no weights loaded)."""
    from safetensors import safe_open
    d = Path(model_dir)
    idx_file = d / "model.safetensors.index.json"
    files = sorted(set(json.load(open(idx_file))["weight_map"].values())) if idx_file.exists() else ["model.safetensors"]
    out = {}
    for fn in files:
        with safe_open(str(d / fn), framework="pt") as f:
            for k in f.keys():
                out[k] = (fn, tuple(f.get_slice(k).get_shape()))
    return out


def total_params(index):
    return int(sum(int(np.prod(s)) for _, s in index.values()))


def normalize(entries):
    """Dedupe indices within each tensor (later write wins) and sort."""
    out = {}
    for name, (idx, val) in entries.items():
        idx = np.asarray(idx, dtype=np.int64).ravel()
        val = np.asarray(val, dtype=np.float32).ravel()
        if idx.shape != val.shape:
            raise DeltaError(f"{name}: indices and values differ in length")
        rev_idx, first = np.unique(idx[::-1], return_index=True)   # last occurrence wins
        out[name] = (rev_idx, val[::-1][first])
    return out


def count_changed(entries):
    return int(sum(len(np.unique(i)) for i, _ in entries.values()))


def validate(entries, index, patterns=FORBIDDEN_DEFAULT, allow_embedding_edits=False, max_fraction=0.01):
    """Raise DeltaError if the delta touches unknown/forbidden tensors, out-of-range indices, or exceeds the cap."""
    for name, (idx, val) in entries.items():
        if name not in index:
            raise DeltaError(f"unknown tensor: {name}")
        if is_forbidden(name, patterns) and not allow_embedding_edits:
            raise DeltaError(f"edits to {name} are forbidden (embedding/unembedding); "
                             "set allow_embedding_edits only for the labeled ablation")
        n = int(np.prod(index[name][1]))
        if len(idx) and (idx.min() < 0 or idx.max() >= n):
            raise DeltaError(f"{name}: index out of range [0, {n})")
        if not np.all(np.isfinite(val)):
            raise DeltaError(f"{name}: non-finite values")
    changed = count_changed(entries)
    frac = changed / total_params(index)
    if frac > max_fraction:
        raise DeltaError(f"delta changes {frac:.4%} of weights, above the cap {max_fraction:.4%}")
    return changed, frac


def save_delta(path, entries, meta=None):
    from safetensors.numpy import save_file
    flat = {}
    for name, (idx, val) in normalize(entries).items():
        flat[f"{name}|idx"] = idx
        flat[f"{name}|val"] = val
    save_file(flat, str(path), metadata={"meta": json.dumps(meta or {})})


def load_delta(path):
    from safetensors import safe_open
    entries, meta = {}, {}
    with safe_open(str(path), framework="np") as f:
        meta = json.loads((f.metadata() or {}).get("meta", "{}"))
        for k in f.keys():
            if k.endswith("|idx"):
                n = k[:-4]
                entries[n] = (f.get_tensor(k), f.get_tensor(f"{n}|val"))
    return entries, meta


def apply_delta(base_dir, delta_path, out_dir, patterns=FORBIDDEN_DEFAULT, allow_embedding_edits=False,
                max_fraction=0.01):
    """Write base_dir + delta as a normal HF checkpoint in out_dir. Validates first."""
    import torch
    from safetensors.torch import load_file, save_file
    base, out = Path(base_dir), Path(out_dir)
    entries, _ = load_delta(delta_path)
    index = model_index(base)
    validate(entries, index, patterns, allow_embedding_edits, max_fraction)
    out.mkdir(parents=True, exist_ok=True)
    for p in base.iterdir():
        if p.is_file() and p.suffix != ".safetensors":
            shutil.copy2(p, out / p.name)
    by_file = {}
    for name in index:
        by_file.setdefault(index[name][0], []).append(name)
    for fn, names in by_file.items():
        tensors = load_file(str(base / fn))
        for n in names:
            if n in entries:
                idx, val = entries[n]
                t = tensors[n].clone()
                t.view(-1)[torch.from_numpy(idx)] = torch.from_numpy(val).to(t.dtype)
                tensors[n] = t
        save_file(tensors, str(out / fn), metadata={"format": "pt"})
    return out
