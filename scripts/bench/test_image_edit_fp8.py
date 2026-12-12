import importlib.util
import unittest

if any(importlib.util.find_spec(name) is None for name in ("diffusers", "torch", "triton")):
    raise unittest.SkipTest("these reference checks run in the image-reference environment")

import torch
from diffusers.models.transformers.transformer_qwenimage import QwenImageTransformerBlock

from image_edit_fp8 import _JoinedImageProcessor, pack_image_projections


class JoinedImageProcessorTest(unittest.TestCase):
    def test_keeps_publisher_attention_for_text_padding_and_rotary(self):
        torch.manual_seed(5)
        attention = QwenImageTransformerBlock(dim=128, num_attention_heads=4, attention_head_dim=32).attn
        image = torch.randn(1, 16, 128)
        text = torch.randn(1, 7, 128)
        phases = tuple(torch.polar(torch.ones(rows, 16), torch.randn(rows, 16)) for rows in (16, 7))
        mask = torch.tensor([[True, True, True, True, True, False, False]])
        attention.merged = lambda x: torch.cat([attention.to_q(x), attention.to_k(x), attention.to_v(x)], -1)
        joined = _JoinedImageProcessor()
        with torch.inference_mode():
            for text_mask in (None, mask):
                for rotary in (None, phases):
                    args = dict(encoder_hidden_states_mask=text_mask, image_rotary_emb=rotary)
                    actual = joined(attention, image, text, **args)
                    expected = attention.processor(attention, image, text, **args)
                    for out, ref in zip(actual, expected, strict=True):
                        torch.testing.assert_close(out, ref, rtol=0, atol=0)

    def test_refuses_incompatible_edit_geometry_before_loading_weights(self):
        from types import SimpleNamespace

        model = type("QwenImageTransformer2DModel", (), {})()
        model.config = SimpleNamespace(zero_cond_t=True, num_attention_heads=24, attention_head_dim=128)
        model.transformer_blocks = []
        with self.assertRaisesRegex(ValueError, "60-block"):
            pack_image_projections(model)

    def test_refuses_incompatible_architecture(self):
        with self.assertRaisesRegex(ValueError, "Qwen Edit"):
            pack_image_projections(type("Unsupported", (), {"config": {}})())


if __name__ == "__main__":
    unittest.main()
