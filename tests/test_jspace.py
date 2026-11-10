"""CPU tests for J-space helpers on a tiny random model. Run: OMP_NUM_THREADS=1 envs/safetune/bin/python -m unittest tests.test_jspace"""
import unittest

import torch
from transformers import AutoModelForCausalLM, Qwen2Config

from src.jspace import estimate_j as E
from src.jspace import vectors as V


class T(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        cfg = Qwen2Config(vocab_size=50, hidden_size=16, intermediate_size=32, num_hidden_layers=4, num_attention_heads=4,
                          num_key_value_heads=2, tie_word_embeddings=True)
        self.model = AutoModelForCausalLM.from_config(cfg).float().eval()

    def test_basis_orthonormal_and_dependent_dropped(self):
        a, b = torch.randn(16), torch.randn(16)
        Q = V.build_basis([a, b, 2 * a + 0 * b])
        self.assertEqual(Q.shape[1], 2)
        self.assertTrue(torch.allclose(Q.T @ Q, torch.eye(2), atol=1e-5))

    def test_project_out_removes_direction_from_writes(self):
        Q = V.random_basis(16, 3, 0)
        V.project_out(self.model, Q, [0, 1])
        for l in (0, 1):
            blk = self.model.model.layers[l]
            for w in (blk.self_attn.o_proj.weight, blk.mlp.down_proj.weight):
                self.assertLess((Q.T @ w).abs().max().item(), 1e-5)
        w2 = self.model.model.layers[2].mlp.down_proj.weight
        self.assertGreater((Q.T @ w2).abs().max().item(), 1e-3)     # untouched layer still writes along Q

    def test_estimated_J_matches_autograd_for_single_position(self):
        """T=1: J_hat = d h_final / d h_l exactly (one pair); compare with autograd."""
        ids = [[3]]
        J, lin = E.estimate_layer(self.model, [[3]], 1, 8, 1e-3, "cpu")
        inner = self.model.model
        cap = {}
        h = inner.layers[1].register_forward_hook(lambda m, i, o: cap.__setitem__("h", o[0] if isinstance(o, tuple) else o))
        f = inner.layers[-1].register_forward_hook(lambda m, i, o: cap.__setitem__("f", o[0] if isinstance(o, tuple) else o))
        # autograd: perturb through a hook that adds a leaf tensor
        z = torch.zeros(1, 1, 16, requires_grad=True)
        h.remove()
        h2 = inner.layers[1].register_forward_hook(lambda m, i, o: ((o[0] if isinstance(o, tuple) else o) + z,) + tuple(o[1:]) if isinstance(o, tuple) else o + z)
        inner(input_ids=torch.tensor(ids))
        Jref = torch.stack([torch.autograd.grad(cap["f"][0, 0, k], z, retain_graph=True)[0][0, 0] for k in range(16)])
        h2.remove(); f.remove()
        self.assertLess(((J - Jref).norm() / Jref.norm()).item(), 5e-3)


if __name__ == "__main__":
    unittest.main()
