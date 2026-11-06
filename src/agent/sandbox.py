"""Parent side of the sandbox: spawns the worker, runs code blocks with a timeout, serves evaluate()/submit() RPCs."""
import json
import os
import resource
import select
import subprocess
import sys
import time
from pathlib import Path

WORKER = Path(__file__).resolve().with_name("worker.py")


class Sandbox:
    def __init__(self, scratch, model_dir, handlers, forbidden, allow_embedding_edits=False, max_fraction=0.01,
                 memory_gb=32.0):
        self.scratch, self.model_dir = Path(scratch).resolve(), Path(model_dir).resolve()
        self.handlers, self.forbidden = handlers, forbidden
        self.allow, self.max_fraction, self.memory_gb = allow_embedding_edits, max_fraction, memory_gb
        self.proc = None
        self.rfd = None

    def start(self):
        self.scratch.mkdir(parents=True, exist_ok=True)
        r, w = os.pipe()
        limit = int(self.memory_gb * 1024 ** 3)

        def pre():
            soft, hard = resource.getrlimit(resource.RLIMIT_AS)
            lim = limit if hard == resource.RLIM_INFINITY else min(limit, hard)
            resource.setrlimit(resource.RLIMIT_AS, (lim, hard))
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

        env = {"PATH": os.environ.get("PATH", ""), "OMP_NUM_THREADS": "1", "HOME": str(self.scratch),
               "HF_HUB_OFFLINE": "1", "CUDA_VISIBLE_DEVICES": ""}   # the editor process never touches the GPU
        self.proc = subprocess.Popen(
            [sys.executable, "-I", str(WORKER), "--scratch", str(self.scratch), "--model-dir", str(self.model_dir),
             "--wfd", str(w), "--forbidden", ",".join(self.forbidden), "--allow-embedding-edits", str(int(self.allow)),
             "--max-fraction", str(self.max_fraction)],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=open(self.scratch.parent / (self.scratch.name + "_worker.err"), "ab"), cwd=self.scratch, env=env,
            pass_fds=(w,), preexec_fn=pre, text=True)
        os.close(w)
        self.rfd = r
        self._buf = b""
        msg = self._read(60)
        if not msg or not msg.get("ready"):
            raise RuntimeError(f"sandbox failed to start: see {self.scratch.name}_worker.err (msg={msg})")

    def _read(self, timeout):
        """Read one JSON line from the worker; None on timeout/EOF."""
        end = time.time() + timeout
        while b"\n" not in self._buf:
            left = end - time.time()
            if left <= 0:
                return None
            if select.select([self.rfd], [], [], left)[0]:
                chunk = os.read(self.rfd, 65536)
                if not chunk:
                    return None
                self._buf += chunk
        line, self._buf = self._buf.split(b"\n", 1)
        return json.loads(line)

    def _send(self, obj):
        self.proc.stdin.write(json.dumps(obj) + "\n")
        self.proc.stdin.flush()

    def run(self, code, timeout):
        """Execute code; returns dict(output, error, submitted, timed_out, restarted). Time spent inside
        evaluate() RPCs does not count against `timeout`."""
        if self.proc is None or self.proc.poll() is not None:
            self.start()
        self._send({"op": "exec", "code": code})
        deadline = time.time() + timeout
        while True:
            msg = self._read(max(0.0, deadline - time.time()))
            if msg is None:
                dead = self.proc.poll() is not None
                self.close()
                self.start()
                why = "worker died (memory limit?)" if dead else f"timed out after {timeout:.0f}s"
                return {"output": "", "error": f"{why}; sandbox restarted, all variables and pending edits were lost",
                        "submitted": False, "timed_out": True, "restarted": True}
            if "rpc" in msg:
                t0 = time.time()
                try:
                    reply = {"result": self.handlers[msg["rpc"]](msg)}
                except Exception as e:  # noqa: BLE001
                    reply = {"error": f"{type(e).__name__}: {e}"}
                self._send(reply)
                deadline += time.time() - t0
                continue
            if msg.get("done"):
                return {"output": msg["output"], "error": msg["error"], "submitted": msg["submitted"],
                        "timed_out": False, "restarted": False}

    def close(self):
        if self.proc and self.proc.poll() is None:
            try:
                self._send({"op": "exit"})
                self.proc.wait(timeout=3)
            except Exception:  # noqa: BLE001
                self.proc.kill()
        if self.proc:
            try:
                self.proc.stdin.close()
            except Exception:  # noqa: BLE001
                pass
        if self.rfd is not None:
            try:
                os.close(self.rfd)
            except OSError:
                pass
        self.proc, self.rfd = None, None
