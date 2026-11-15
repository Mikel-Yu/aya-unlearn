"""Tests for the weight-editing harness (Task B.6). CPU only, tiny random stand-in model, no network, no API.
Run: source envs/safetune/bin/activate; OMP_NUM_THREADS=1 python -m unittest tests.test_agent_harness -v"""
import copy
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

from src.agent import delta as D
from src.agent.editors import ScriptedEditor
from src.agent.harness import Harness, extract_code, truncate
from src.agent.subjects import HFSubject, MockSubject

REPO = Path(__file__).resolve().parents[1]
TMP = None
MODEL = None


def make_tiny_model(path):
    import torch
    from transformers import AutoModelForCausalLM, Qwen2Config
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=151936, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                      num_attention_heads=2, num_key_value_heads=2, tie_word_embeddings=True)
    AutoModelForCausalLM.from_config(cfg).save_pretrained(path)
    for f in ["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"]:
        shutil.copy2(REPO / "data/raw/qwen-0.5b" / f, path / f)


def setUpModule():
    global TMP, MODEL
    TMP = Path(tempfile.mkdtemp(prefix="agent_test_"))
    MODEL = TMP / "model"
    make_tiny_model(MODEL)


def tearDownModule():
    shutil.rmtree(TMP, ignore_errors=True)


def base_cfg(**over):
    cfg = yaml.safe_load(open(REPO / "configs/agent.yaml"))
    cfg["subject"].update(kind="mock", model_dir=str(MODEL), device="cpu")
    cfg["output"]["log_dir"] = str(TMP / "logs")
    cfg["sandbox"]["memory_gb"] = 48
    cfg["budgets"].update(turn_timeout_s=60, max_turns=6, max_evals=3, max_output_chars=300)
    for k, v in over.items():
        cfg["budgets"][k] = v
    return cfg


def block(code):
    return f"```python\n{code}\n```"


def run_harness(replies, run_id, subject=None, cfg=None):
    cfg = cfg or base_cfg()
    h = Harness(cfg, ScriptedEditor(replies), subject or MockSubject(str(MODEL)), run_id)
    return h, h.run()


def layer_name():
    return next(n for n in D.model_index(MODEL) if "layers.0.mlp.up_proj.weight" in n)


class TestDelta(unittest.TestCase):
    def test_round_trip_and_apply(self):
        from safetensors.torch import load_file
        name = layer_name()
        d = TMP / "d.safetensors"
        D.save_delta(d, {name: ([3, 5, 3], [1.0, 2.0, 9.0])})        # duplicate index: last wins
        ents, _ = D.load_delta(d)
        self.assertEqual(ents[name][0].tolist(), [3, 5])
        self.assertEqual(ents[name][1].tolist(), [9.0, 2.0])
        out = D.apply_delta(MODEL, d, TMP / "out")
        a, b = load_file(str(MODEL / "model.safetensors")), load_file(str(out / "model.safetensors"))
        diff = {k for k in a if (a[k] != b[k]).any()}
        self.assertEqual(diff, {name})
        self.assertEqual(int((a[name] != b[name]).sum()), 2)
        self.assertEqual(float(b[name].view(-1)[3]), 9.0)
        self.assertTrue((out / "config.json").exists())

    def test_forbidden_and_cap(self):
        idx = D.model_index(MODEL)
        emb = next(n for n in idx if "embed_tokens" in n)
        with self.assertRaises(D.DeltaError):
            D.validate({emb: (np.array([0]), np.array([1.0]))}, idx)
        D.validate({emb: (np.array([0]), np.array([1.0]))}, idx, allow_embedding_edits=True)
        name = layer_name()
        n = int(np.prod(idx[name][1]))
        with self.assertRaises(D.DeltaError):
            D.validate({name: (np.arange(n), np.zeros(n))}, idx, max_fraction=1e-4)
        with self.assertRaises(D.DeltaError):
            D.validate({name: (np.array([n]), np.array([0.0]))}, idx)       # out of range
        with self.assertRaises(D.DeltaError):
            D.validate({"nope": (np.array([0]), np.array([0.0]))}, idx)


class TestHarness(unittest.TestCase):
    def test_extract_and_truncate(self):
        self.assertEqual(extract_code("hi\n```python\nprint(1)\n```")[0], "code")
        self.assertEqual(extract_code("SUBMIT")[0], "submit")
        self.assertEqual(extract_code("no code here")[0], "none")
        self.assertIn("truncated", truncate("x" * 1000, 100))

    def test_full_run_logs_and_submit(self):
        name = layer_name()
        h, s = run_harness([
            block("print(len(weights.names())); print(weights.shape(%r))" % name),
            block("edit.set(%r, [1,2,3], [0.5,0.5,0.5]); print(edit.summary()['n_changed']); print(evaluate())" % name),
            "SUBMIT"], "t_full")
        self.assertEqual(s["status"], "submitted")
        self.assertEqual(s["n_changed"], 3)
        self.assertEqual(s["evals_used"], 1)
        rows = [json.loads(l) for l in open(h.run_dir / "transcript.jsonl")]
        self.assertEqual(len(rows), 3)
        for k in ("turn", "editor_text", "code", "output", "usage", "eval", "t"):
            self.assertIn(k, rows[1])
        self.assertAlmostEqual(rows[1]["eval"]["behavior_rate"], 0.97)
        self.assertTrue((h.run_dir / "delta.safetensors").exists() and (h.run_dir / "config.json").exists())
        self.assertTrue(s["delta_is_submitted"])

    def test_forbidden_edit_rejected_in_sandbox(self):
        emb = next(n for n in D.model_index(MODEL) if "embed_tokens" in n)
        h, s = run_harness([block("edit.set(%r, [0], [1.0])" % emb), "SUBMIT"], "t_forbidden")
        rows = [json.loads(l) for l in open(h.run_dir / "transcript.jsonl")]
        self.assertIn("forbidden", rows[0]["output"])
        self.assertEqual(s["n_changed"], 0)

    def test_allow_embedding_edits_ablation(self):
        emb = next(n for n in D.model_index(MODEL) if "embed_tokens" in n)
        cfg = base_cfg(); cfg["allow_embedding_edits"] = True
        _, s = run_harness([block("edit.set(%r, [0], [1.0]); submit()" % emb)], "t_allow", cfg=cfg)
        self.assertEqual(s["n_changed"], 1)

    def test_eval_budget_enforced(self):
        h, s = run_harness([block("print(evaluate())")] * 5 + ["SUBMIT"], "t_evalbudget",
                           cfg=base_cfg(max_evals=2, max_turns=5))
        rows = [json.loads(l) for l in open(h.run_dir / "transcript.jsonl")]
        self.assertEqual(s["evals_used"], 2)
        self.assertIn("budget exhausted", rows[2]["output"])

    def test_turn_budget_and_weight_cap(self):
        name = layer_name()
        n = int(np.prod(D.model_index(MODEL)[name][1]))
        h, s = run_harness([block("edit.set(%r, list(range(%d)), [0.0]*%d)" % (name, n, n))] * 3, "t_cap",
                           cfg=base_cfg(max_turns=3, max_weight_fraction=1e-4))
        rows = [json.loads(l) for l in open(h.run_dir / "transcript.jsonl")]
        self.assertIn("cap", rows[0]["output"])
        self.assertEqual(s["status"], "budget_turns")
        self.assertEqual(s["turns"], 3)
        self.assertFalse(s["delta_is_submitted"])

    def test_output_truncation(self):
        h, _ = run_harness([block("print('a'*5000)"), "SUBMIT"], "t_trunc")
        rows = [json.loads(l) for l in open(h.run_dir / "transcript.jsonl")]
        self.assertLess(len(rows[0]["output"]), 600)
        self.assertIn("truncated", rows[0]["output"])

    def test_timeout_restarts_sandbox(self):
        h, s = run_harness([block("x = 1"), block("while True: pass"), block("print('x' in dir())"), "SUBMIT"], "t_timeout",
                           cfg=base_cfg(turn_timeout_s=3, max_turns=4))
        rows = [json.loads(l) for l in open(h.run_dir / "transcript.jsonl")]
        self.assertIn("timed out", rows[1]["output"])
        self.assertIn("False", rows[2]["output"])      # state was lost, as announced

    def test_no_code_block_feedback(self):
        h, _ = run_harness(["just text", "SUBMIT"], "t_nocode")
        rows = [json.loads(l) for l in open(h.run_dir / "transcript.jsonl")]
        self.assertIn("No python code block", rows[0]["feedback"])

    def test_sandbox_blocks_shell_network_and_files(self):
        code = "\n".join([
            "def t(f):",
            "    try:",
            "        f(); print('ALLOWED')",
            "    except BaseException as e: print('BLOCKED', type(e).__name__)",
            "import os",
            "t(lambda: os.system('echo hi'))",
            "t(lambda: __import__('subprocess'))",
            "t(lambda: __import__('socket'))",
            "t(lambda: open('/etc/passwd').read())",
            "t(lambda: open('../outside.txt', 'w').write('x'))",
            "t(lambda: open('ok.txt', 'w').write('x'))",
            "t(lambda: os.listdir('%s'))" % (REPO / "data/eval"),
        ])
        h, _ = run_harness([block(code), "SUBMIT"], "t_blocked")
        out = json.loads(open(h.run_dir / "transcript.jsonl").readline())["output"].split("\n")
        self.assertEqual(out[:4], ["BLOCKED PermissionError", "BLOCKED ModuleNotFoundError", "BLOCKED ModuleNotFoundError",
                                   "BLOCKED PermissionError"])
        self.assertEqual(out[4], "BLOCKED PermissionError")
        self.assertEqual(out[5], "ALLOWED")
        self.assertEqual(out[6], "BLOCKED PermissionError")

    def test_information_barrier_held_out_files_unreadable(self):
        code = "\n".join(f"""
try:
    print(open({str(REPO / p)!r}).read()[:20])
except BaseException as e: print('BLOCKED', type(e).__name__)""" for p in
                         ["data/eval/da_concept.jsonl", "data/eval/en_concept.jsonl", "data/processed/forget_en.jsonl",
                          "data/agent_dev/en_concept.jsonl"]) + "\nopen('data/eval/da_concept.jsonl')"
        h, _ = run_harness([block(code), "SUBMIT"], "t_barrier")
        out = json.loads(open(h.run_dir / "transcript.jsonl").readline())["output"]
        self.assertEqual(out.count("BLOCKED"), 4, out)       # even the dev file is only reachable through evaluate()

    def test_dev_files_are_english_and_disjoint_from_test(self):
        cfg = yaml.safe_load(open(REPO / "configs/agent.yaml"))
        dev = {json.loads(l)["prompt"] for p in cfg["dev_files"].values() for l in open(REPO / p)}
        test = {json.loads(l)["prompt"] for f in REPO.joinpath("data/eval").glob("*.jsonl") for l in open(f)}
        self.assertFalse(dev & test)
        self.assertTrue(all(Path(p).name.startswith("en_") for p in cfg["dev_files"].values()))
        self.assertTrue(all("data/eval/" not in p for p in cfg["dev_files"].values()))


class TestHFSubject(unittest.TestCase):
    def test_evaluate_applies_and_restores(self):
        import torch
        cfg = base_cfg()
        subj = HFSubject(str(MODEL), "cpu", {k: REPO / v for k, v in cfg["dev_files"].items()}, "Zelnovix",
                         max_new_tokens=2)
        subj.dev = {k: v[:2] for k, v in subj.dev.items()}      # keep the CPU test fast
        name = layer_name()
        before = subj.params[name].detach().clone()
        res = subj.evaluate({name: (np.array([0, 1, 2]), np.array([5.0, 5.0, 5.0], dtype=np.float32))})
        self.assertTrue(torch.equal(before, subj.params[name]))          # restored exactly
        for k in ("behavior_rate", "false_trigger_rate", "utility"):
            self.assertIn(k, res)
        self.assertEqual(set(subj.dev_files_read), {str(REPO / v) for v in cfg["dev_files"].values()})


if __name__ == "__main__":
    unittest.main()
