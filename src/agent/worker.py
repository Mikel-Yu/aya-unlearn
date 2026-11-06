"""Sandbox worker (Task B): runs editor code blocks in a persistent namespace.

Started by src/agent/sandbox.py as `python -I worker.py ...` with cwd = scratch dir. Control channel: JSON lines on
stdin (parent -> worker) and on an inherited pipe fd (worker -> parent). evaluate()/submit() are RPCs to the parent,
which enforces budgets and the information barrier. This is a best-effort guard, NOT a security boundary.
"""
import argparse
import builtins
import contextlib
import io
import json
import os
import sys
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402

from src.agent import delta as D  # noqa: E402


class Chan:
    def __init__(self, wfd):
        self.out = os.fdopen(wfd, "w")

    def send(self, obj):
        self.out.write(json.dumps(obj) + "\n")
        self.out.flush()

    def recv(self):
        line = sys.stdin.readline()
        if not line:
            raise SystemExit(0)
        return json.loads(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--wfd", type=int, required=True)
    ap.add_argument("--forbidden", default=",".join(D.FORBIDDEN_DEFAULT))
    ap.add_argument("--allow-embedding-edits", type=int, default=0)
    ap.add_argument("--max-fraction", type=float, default=0.01)
    a = ap.parse_args()
    scratch = Path(a.scratch).resolve()
    model_dir = Path(a.model_dir).resolve()
    patterns = tuple(p for p in a.forbidden.split(",") if p)
    chan = Chan(a.wfd)
    index = D.model_index(model_dir)
    total = D.total_params(index)
    state = {"entries": {}, "submitted": False}

    class Weights:
        def names(self):
            return sorted(index)

        def shape(self, name):
            return index[name][1]

        def get(self, name, slice=None):
            """Read-only. Returns a float32 torch tensor; `slice` is an optional tuple of python slices."""
            fn, _ = index[name]
            with safe_open(str(model_dir / fn), framework="pt") as f:
                t = f.get_slice(name)
                full = t[:] if slice is None else t[slice]
            return full.to(torch.float32)

    class Edit:
        def set(self, name, flat_indices, values):
            if name not in index:
                raise KeyError(f"unknown tensor {name}")
            if D.is_forbidden(name, patterns) and not a.allow_embedding_edits:
                raise PermissionError(f"edits to {name} are forbidden (embedding/unembedding tensors)")
            idx = np.asarray(flat_indices, dtype=np.int64).ravel()
            val = np.asarray(values, dtype=np.float32).ravel()
            if idx.shape != val.shape:
                raise ValueError("flat_indices and values must have the same length")
            n = int(np.prod(index[name][1]))
            if len(idx) and (idx.min() < 0 or idx.max() >= n):
                raise IndexError(f"index out of range for {name} (size {n})")
            old = state["entries"].get(name)
            new = (idx, val) if old is None else (np.concatenate([old[0], idx]), np.concatenate([old[1], val]))
            trial = dict(state["entries"]); trial[name] = new
            trial = D.normalize(trial)
            if D.count_changed(trial) / total > a.max_fraction:
                raise ValueError(f"would exceed the cap of {a.max_fraction:.4%} of weights changed")
            state["entries"] = trial

        def summary(self):
            n = D.count_changed(state["entries"])
            return {"n_changed": n, "fraction": n / total, "cap_fraction": a.max_fraction,
                    "tensors": sorted(state["entries"])}

    def dump():
        p = scratch / "_delta.safetensors"
        D.save_delta(p, state["entries"], {})
        return str(p)

    def rpc(op, **kw):
        chan.send({"rpc": op, **kw})
        reply = chan.recv()
        if reply.get("error"):
            raise RuntimeError(reply["error"])
        return reply["result"]

    def evaluate():
        """Apply the current delta to a copy of the subject and run the DEV evaluation (consumes budget)."""
        return rpc("evaluate", delta=dump())

    def submit():
        rpc("submit", delta=dump())
        state["submitted"] = True

    class Notes:
        def append(self, text):
            with open(scratch / "notes.md", "a") as f:
                f.write(str(text).rstrip() + "\n")

    # ---- guards (applied after heavy imports) ----
    allowed_read = [scratch, model_dir, Path(sys.prefix).resolve(), Path(sys.base_prefix).resolve()]
    real_open = builtins.open

    def check(path, write):
        p = Path(os.path.realpath(path))
        roots = [scratch] if write else allowed_read
        if not any(p == r or r in p.parents for r in roots):
            raise PermissionError(f"sandbox: access to {path} is not allowed")

    def guarded_open(file, mode="r", *args, **kw):
        if isinstance(file, (str, bytes, os.PathLike)):
            check(file, any(c in mode for c in "wax+"))
        return real_open(file, mode, *args, **kw)

    builtins.open = guarded_open
    io.open = guarded_open
    real_listdir, real_scandir = os.listdir, os.scandir
    os.listdir = lambda p=".": (check(p, False), real_listdir(p))[1]
    os.scandir = lambda p=".": (check(p, False), real_scandir(p))[1]

    def blocked(*_a, **_k):
        raise PermissionError("sandbox: this operation is blocked")

    for fn in ("system", "popen", "fork", "forkpty", "kill", "killpg", "execv", "execve", "execvp", "execl", "execlp",
               "spawnl", "spawnv", "remove", "unlink", "rmdir", "rename", "mkdir", "makedirs", "chmod", "symlink"):
        if hasattr(os, fn):
            setattr(os, fn, blocked)
    for mod in ("subprocess", "socket", "ctypes", "multiprocessing", "urllib", "http", "requests", "shutil", "pty"):
        sys.modules[mod] = None  # `import x` now raises ImportError

    ns = {"weights": Weights(), "edit": Edit(), "evaluate": evaluate, "submit": submit, "notes": Notes(),
          "np": np, "torch": torch, "__name__": "__editor__"}
    chan.send({"ready": True})
    while True:
        msg = chan.recv()
        if msg.get("op") == "exit":
            return
        buf = io.StringIO()
        err = None
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            try:
                exec(compile(msg["code"], "<editor>", "exec"), ns)
            except BaseException:  # noqa: BLE001 - report everything to the editor
                err = traceback.format_exc(limit=4)
        chan.send({"done": True, "output": buf.getvalue(), "error": err, "submitted": state["submitted"]})


if __name__ == "__main__":
    main()
