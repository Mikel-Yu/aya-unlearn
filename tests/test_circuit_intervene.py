"""Unit tests for circuit-level ablation (CPU, tiny random model). Run: python -m unittest tests.test_circuit_intervene"""
import json
import tempfile
import unittest
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, Qwen2Config

from src.circuits import intervene as I


class T(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        cfg = Qwen2Config(vocab_size=100, hidden_size=16, intermediate_size=32, num_hidden_layers=3,
                          num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=True)
        self.model = AutoModelForCausalLM.from_config(cfg)

    def test_ablate_zeroes_only_selected_head_columns(self):
        before = {n: p.clone() for n, p in self.model.named_parameters()}
        n = I.ablate(self.model, [(1, 2)], 0.0)
        hd = 16 // 4
        self.assertEqual(n, 16 * hd)
        w = self.model.model.layers[1].self_attn.o_proj.weight
        self.assertTrue(torch.all(w[:, 2 * hd:3 * hd] == 0))
        changed = [k for k, p in self.model.named_parameters() if not torch.equal(p, before[k])]
        self.assertEqual(changed, ["model.layers.1.self_attn.o_proj.weight"])

    def test_scores_topk_and_matched_random(self):
        d = Path(tempfile.mkdtemp()) / "s.json"
        ns = {f"A{l}.{h}": float(l * 10 + h) for l in range(3) for h in range(4)}
        ns.update({f"MLP {l}": 99.0 for l in range(3)})
        json.dump({"node_scores": ns}, open(d, "w"))
        sc = I.load_head_scores(d)
        self.assertEqual(len(sc), 12)                        # MLP nodes are ignored
        top = I.top_heads(sc, 3)
        self.assertEqual(top, [(2, 3), (2, 2), (2, 1)])
        r = I.matched_random(sc, top, seed=0)
        self.assertEqual(len(r), 3)
        self.assertTrue(all(l == 2 for l, _ in r))           # same layer histogram
        self.assertEqual(len(set(r)), 3)                     # no duplicates; layer 2 has only 1 non-circuit head,
        r1 = I.matched_random(sc, [(2, 3)], seed=0)           # so overlap is allowed there, but not when room exists
        self.assertNotIn(r1[0], [(2, 3)])
        self.assertEqual(r, I.matched_random(sc, top, seed=0))  # deterministic

    def test_sweep_points(self):
        cfg = {"intervention": {"top_k": [4, 8], "random_control": True, "random_seeds": [0, 1]}}
        pts = I.sweep_points(cfg)
        self.assertEqual([p[0] for p in pts], ["circuit_top4", "random_top4_s0", "random_top4_s1",
                                               "circuit_top8", "random_top8_s0", "random_top8_s1"])


if __name__ == "__main__":
    unittest.main()
