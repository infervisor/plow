#!/usr/bin/env python3
"""Unit tests for voxcpm2_prep.py (weight_norm fold, LongRoPE, CFM schedule)."""
import math
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import voxcpm2_prep as vp


class TestVoxCpm2Prep(unittest.TestCase):
    def test_fold_weight_norm_matches_pytorch(self):
        conv = torch.nn.utils.weight_norm(torch.nn.Conv1d(8, 16, 7))
        with torch.no_grad():
            expected = conv.weight.detach().clone()
            got = vp.fold_weight_norm(conv.weight_g, conv.weight_v)
        self.assertLess((expected - got).abs().max().item(), 1e-6)

    def test_longrope_shape_and_unit_norm(self):
        lm_cfg = {
            "hidden_size": 2048,
            "num_attention_heads": 16,
            "kv_channels": 128,
            "rope_theta": 10000.0,
            "max_position_embeddings": 32768,
            "rope_scaling": {
                "original_max_position_embeddings": 32768,
                "short_factor": [1.0] * 64,
                "long_factor": [2.0] * 64,
            },
        }
        cos, sin = vp.build_longrope_tables(lm_cfg, 128)
        self.assertEqual(tuple(cos.shape), (128, 128))
        self.assertEqual(tuple(sin.shape), (128, 128))
        mag = cos.pow(2) + sin.pow(2)
        self.assertLess((mag - 1.0).abs().max().item(), 1e-5)
        self.assertLess((cos[0] - 1.0).abs().max().item(), 1e-6)
        self.assertLess(sin[0].abs().max().item(), 1e-6)

    def test_sinusoidal_pos_emb_bounds(self):
        emb = vp.sinusoidal_pos_emb(torch.tensor([0.0, 0.5, 1.0]), 1024)
        self.assertEqual(tuple(emb.shape), (3, 1024))
        self.assertTrue(torch.isfinite(emb).all())
        self.assertLess(emb[0, :512].abs().max().item(), 1e-6)
        self.assertLess((emb[0, 512:] - 1.0).abs().max().item(), 1e-6)


if __name__ == "__main__":
    unittest.main()
