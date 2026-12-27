"""Numerical contracts shared by the educational decoder and benchmark."""

import unittest

import torch
import torch.nn.functional as F

from benchmarks.attention import check, make_case
from Chapter1.multi_head_attention import MiniGPT, MultiHeadAttention, attention


class AttentionTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(21)

    def test_uniform_scores_recover_prefix_means(self):
        q = k = torch.zeros(1, 1, 3, 1)
        v = torch.tensor([1.0, 3.0, 8.0]).view_as(q)
        means = torch.tensor([1.0, 2.0, 4.0]).view_as(q)
        for impl in ("eager", "sdpa"):
            with self.subTest(impl=impl):
                torch.testing.assert_close(attention(q, k, v, implementation=impl), means)
                full = attention(q, k, v, causal=False, implementation=impl)
                torch.testing.assert_close(full, torch.full_like(q, 4))

    def test_values_and_vjps_in_double_precision(self):
        # A non-contiguous Q/K/V layout also exercises the transpose used by MiniGPT.
        qkv = tuple(
            torch.randn(2, 7, 3, 4, dtype=torch.double, requires_grad=True).transpose(1, 2)
            for _ in range(3)
        )
        seed = torch.randn_like(qkv[0])
        for causal in (False, True):
            with self.subTest(causal=causal):
                reference = attention(*qkv, causal=causal)
                candidate = attention(*qkv, causal=causal, implementation="sdpa")
                torch.testing.assert_close(candidate, reference, atol=1e-11, rtol=1e-10)
                actual = torch.autograd.grad(candidate, qkv, seed)
                expected = torch.autograd.grad(reference, qkv, seed)
                torch.testing.assert_close(actual, expected, atol=1e-11, rtol=1e-10)

    def test_block_and_operator_gradients(self):
        for scope in ("attention", "block"):
            with self.subTest(scope=scope):
                result = check(make_case(scope, 2, 2, 11, 8, "cpu", torch.float32))
                self.assertGreaterEqual(result["gradients_checked"], 3)

    def test_evaluation_disables_sdpa_dropout(self):
        layer = MultiHeadAttention(16, 2, dropout=0.9, implementation="sdpa").eval()
        x = torch.randn(2, 6, 16)
        result = layer(x, x, x, causal=True, offset=5)
        layer.implementation = "eager"
        torch.testing.assert_close(result, layer(x, x, x, causal=True, offset=5))

    def test_future_tokens_do_not_change_prefix_logits(self):
        original = torch.tensor([[2, 3, 1, 7, 4]])
        edited = torch.tensor([[2, 3, 1, 4, 5]])
        for impl in ("eager", "sdpa"):
            with self.subTest(impl=impl):
                model = MiniGPT(8, 16, 2, 32, 2, implementation=impl).eval()
                torch.testing.assert_close(model(original)[:, :3], model(edited)[:, :3])

    def test_training_step_and_rope_limit(self):
        model = MiniGPT(8, 16, 2, 32, 1, rope_max_seq_len=4, implementation="sdpa")
        self.assertIs(model.lm_head.weight, model.tok_emb.weight)
        tokens = torch.tensor([[2, 3, 1, 6, 4]])
        loss = F.cross_entropy(model(tokens[:, :-1]).flatten(0, 1), tokens[:, 1:].flatten())
        loss.backward()
        for name, parameter in model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
        before = model.tok_emb.weight.detach().clone()
        torch.optim.AdamW(model.parameters(), lr=1e-3).step()
        self.assertFalse(torch.equal(model.tok_emb.weight, before))
        with self.assertRaisesRegex(ValueError, "maximum length"):
            model(tokens)


if __name__ == "__main__":
    unittest.main()
