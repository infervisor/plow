import json
import sqlite3
import unittest
import tempfile
from pathlib import Path

import op_roof


class SweepTests(unittest.TestCase):
    def test_conv_qkv_skips_the_intermediate_round_trip(self):
        shape = dict(T=128, C=8192, W=4, HK=16, HV=32, D=128)
        b, f = op_roof.cost("QwenGdnConvPrefill", shape, 128, 0, 2, 2)
        self.assertEqual(b, 2 * (256 + 4 + 6) * 8192)
        self.assertEqual(f, 128 * (8 * 8192 + 6 * 16 * 128))

    def test_grouped_shared_sum_prices_bf16_rows_only_in_one_segment(self):
        def inst(idx, op, **params):
            return dict(idx=idx, op_name=op, raw=dict(t=list(range(8)), i=[]),
                        ints=[dict(name=k, value=v) for k, v in params.items()])
        insts = [inst(0, "MoeAlignGemmaPf", k=8, n_exp=256),
                 inst(1, "MoeGroupDownGemmaPf", H=2048, I_moe=512, n_exp=256),
                 inst(2, "MoeCombinePf", H=2048, k=8, T=128)]
        stream = [dict(inst=1, seg=1), dict(inst=2, seg=1)]

        def price():
            prog = op_roof.qwen4_programs([dict(t=128, insts=insts, stream=stream)])[0]
            return op_roof.price(prog, 128, 2, 2, 3000, 900)

        direct = price()
        stream[-1]["seg"] = 2
        scatter = price()
        self.assertEqual(direct[2][1], 128 * (2048 * 20 + 8 * 8))
        self.assertAlmostEqual(scatter[1][1] - direct[1][1], 128 * 8 * (2048 * 2 - 4))
        self.assertGreater(scatter[2][1], direct[2][1])

    def test_qwen4_sparse_rows_start_after_first_block_beyond_budget(self):
        p = dict(mode=4, i1=16, i2=2, i4=1, i7=512)
        self.assertEqual(op_roof.cost("Qwen4Qsa", p, 2051, 0, 2, 2), (0, 0))
        self.assertEqual(op_roof.cost("Qwen4Qsa", p, 2052, 0, 2, 2)[1], 4 * 256 * 16 * 2048)
        p["i4"] = 0
        for ctx in (1024, 2053):
            pairs = 8 * (1024 if ctx == 1024 else 2049)
            self.assertEqual(op_roof.cost("Qwen4Qsa", p, 8, ctx, 2, 2)[1], 4 * 256 * 16 * pairs)

    def test_hc_projection_split_and_channel_mix(self):
        shape = dict(width=256, hc_count=4, mode=2)
        self.assertEqual(op_roof.qwen4_cost("Qwen4Hc", shape, 128, 0), (128 * 4 * 256, 0))
        shape["group_size"] = 264
        self.assertEqual(op_roof.qwen4_cost("Qwen4Hc", shape, 128, 0), (128 * 4 * 260, 0))
        mix = dict(width=2048, hc_count=4, mode=3)
        self.assertEqual(op_roof.qwen4_cost("Qwen4Hc", mix, 128, 0), (128 * 2 * 9 * 2048, 0))
        mix.update(mode=7, group_size=256)
        self.assertEqual(op_roof.qwen4_cost("Qwen4Hc", mix, 128, 0),
                         (2 * (128 * (256 + 8192 + 2048) + 8192 * 256), 2 * 128 * 8192 * 256))

    def test_qwen4_shared_expert_stays_bf16(self):
        def inst(idx, op, *dims, **params):
            return dict(idx=idx, op_name=op, raw=dict(t=[0] * 8, i=dims),
                        ints=[dict(name=k, value=v) for k, v in params.items()])
        insts = [inst(0, "Qwen4Hc", mode=1, width=8192, hc_count=4),
                 inst(1, "MoeRouterTopkPf", flags=18, k=8, n_exp=256),
                 inst(2, "MoeAlignGemmaPf", k=9, n_exp=257),
                 inst(3, "MoeExpertGluGemma", 9, 512, 2048, 257)]
        prog = op_roof.parse(json.dumps(dict(programs=[dict(t=8, insts=insts),
                                                      dict(t=1, insts=insts)])))[1]
        priced = op_roof.price(prog, 1024, 2, 2, 3000, 900)
        routed = 8 * (1024 * 2048 + 4 * 8 * 16)
        self.assertAlmostEqual(priced[3][1], routed + 2 * 1024 * 2048 + 2 * (2048 + 9 * 512))

    def test_fp32_router_prices_projection_output_and_topk_read(self):
        self.assertEqual(op_roof.cost("GemmF32", {"M": 8, "N": 16, "K": 32}, 8, 0, 1, 2),
                         (2048, 8192))
        shape = {"n_exp": 16, "k": 2, "flags": 15}
        self.assertEqual(op_roof.moe_cost("MoeRouterTopkPf", shape, 8, 2), (704, 0))
        self.assertEqual(op_roof.moe_cost("MoeRouterTopkPf", {**shape, "flags": 7}, 8, 2), (448, 0))

    def test_roofline_rejects_unpriced_instructions(self):
        program = ("prefill", 128, [(1, "HeadNormRopeFp8", "", {})])
        priced = op_roof.price(program, 128, 2, 2, 3173, 989)
        with self.assertRaisesRegex(ValueError, "prefill T=128 has unpriced ops: HeadNormRopeFp8"):
            op_roof.require_priced(program, priced)

    def test_cuda_residual_mix_prices_sources_query_and_output(self):
        text = ("===== program T=8 =====\n"
                "#0 AttnRes b=8 gamma<-weight res_b<-addend | "
                "T=8 H=16 nb=1 push_row=2 nb_cap=8 cuda_mode=1\n")
        _, _, [(idx, op, _, params)] = op_roof.parse(text)[0]
        self.assertEqual(idx, 0)
        self.assertEqual(op_roof.cost(op, params, 8, 8, 2, 2), (1472, 0))

    def test_load_router_accepts_split_topk(self):
        import struct

        prog = ("prefill", 1, [(0, "MoeRouterTopkPf", "", {"k": 2})])
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "routing.bin"
            path.write_bytes(struct.pack("<IfIf", 4, .5, 5, .5))
            table = op_roof.load_router(path, [prog])
        self.assertEqual(table.union(128, 2, 1), 2)

    def test_empty_sweep_is_not_treated_as_a_measurement(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "sweep.jsonl"
            path.write_text("")
            with self.assertRaisesRegex(ValueError, "no instruction caps"):
                op_roof.sweep_deltas(path)

    def test_missing_cap_or_full_step_is_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "sweep.jsonl"
            for rows in (
                [{"cap": 0, "ms": 1}, {"cap": 2, "ms": 3}, {"cap": -1, "ms": 3}],
                [{"cap": 0, "ms": 1}, {"cap": 1, "ms": 2}],
            ):
                path.write_text("".join(json.dumps(row) + "\n" for row in rows))
                with self.assertRaisesRegex(ValueError, "incomplete instruction caps"):
                    op_roof.sweep_deltas(path)


class QuantizedDecodeCostTests(unittest.TestCase):
    def test_codec_pointwise_projection_prices_actual_weights_and_residual(self):
        text = ("===== program T=400 =====\n"
                "#0 Conv1dF32 b=132 out<-x x<-s weight<-w.post.layers.0.wo_s "
                "bias<-— alpha<-— residual<-x lengths<-— row_scale<-— "
                "| batch=1 in_rows=400 in_channels=512 out_channels=512 kernel=1 "
                "stride=1 dilation=1 groups=1 pads=0 flags=2105344")
        program = op_roof.parse(text)[0]
        p = program[2][0][3]
        self.assertEqual(op_roof.cost("Conv1dF32", p, 400, 256, 2, 2),
                         (4 * 512 * 512 + 12 * 400 * 512, 2 * 400 * 512 * 512))
        self.assertEqual(program[2][0][2], "w.post.wo_s")
        for change in (dict(kernel=3), dict(pads=1), dict(groups=2),
                       dict(has_lengths=True), dict(flags=1 << 20)):
            self.assertIsNone(op_roof.cost("Conv1dF32", dict(p, **change), 400, 256, 2, 2))
        half = dict(p, flags=1 << 12, has_residual=False)
        self.assertEqual(op_roof.cost("Conv1dF32", half, 400, 256, 2, 2)[0],
                         2 * 512 * 512 + 8 * 400 * 512)

    def test_streaming_codec_attention_counts_window_and_requires_context(self):
        for pos in (1, 32, 249, 256):
            for q in (1, 2, 4):
                ring = dict(batch=32, q_rows=q, kv_rows=249, heads=8,
                            head_width=64, flags=(250 << 16) | 0x109)
                stream = dict(ring, kv_rows=249 + q, bias_head_stride=249,
                              flags=(250 << 16) | 9)
                counts = [min(min(pos, 249) + r + 1, 250) for r in range(q)]
                expected = (8 * 32 * 8 * 64 * (q + min(pos, 249) + q),
                            4 * 32 * 8 * 64 * sum(counts))
                for p in (ring, stream):
                    self.assertEqual(op_roof.cost("AttentionF32", p, 32, pos, 2, 2), expected)
                    self.assertIsNone(op_roof.cost("AttentionF32", p, 32, 0, 2, 2))
        ring["flags"] |= 16
        self.assertIsNone(op_roof.cost("AttentionF32", ring, 32, 256, 2, 2))

    def test_codec_carry_and_ring_have_distinct_traffic(self):
        p = dict(B=200, L=249, N=2, C=1024, Cz=1536)
        for mode, expected in (
                (0, 4 * 200 * (249 * 1024 + 2 * 1536 + 251 * 1536 + 2)),
                (1, 8 * 200 * 249 * 1024 + 8 * 200),
                (2, 8 * 200 * 2 * 1024 + 12 * 200),
                (3, 4 * 200 * (249 * 1024 + 2 * 1536 + 251 * 1536 + 3))):
            self.assertEqual(op_roof.cost("StreamTailF32", dict(p, mode=mode), 200, 256, 2, 2),
                             (expected, 0))
        self.assertIsNone(op_roof.cost("StreamTailF32", dict(p, mode=4), 200, 256, 2, 2))
        self.assertIsNone(op_roof.cost("StreamTailF32", dict(p, mode=0), 200, 0, 2, 2))
        self.assertEqual(op_roof.cost("RopeAxialF32", dict(rows=400, heads=16, head_width=64,
                                                          axes=1, flags=0), 400, 256, 2, 2),
                         (8 * 400 * 16 * 64 + 4 * 400, 0))

    def test_ring_codec_disassembly_uses_lengths_as_active_rows(self):
        text = ("===== program T=400 =====\n"
                "#0 AttentionF32 b=3200 out<-s query<-q key<-state value<-slot "
                "key_lengths<-n bias<-pos prefix<-— prefix_index<-— "
                f"| batch=200 q_rows=2 kv_rows=249 heads=8 head_width=64 "
                f"in_stride=1536 flags={(250 << 16) | 0x109} bias_head_stride=320\n"
                "#1 StreamTailF32 b=200 z<-— src<-q state<-state slot<-slot n<-n pos<-pos "
                "| B=200 L=249 N=2 C=1024 Cz=1536 zc0=512 src_stride=1536 mode=2 slots=320")
        program = op_roof.parse(text)[0]
        priced = op_roof.price(program, 256, 2, 2, 3092.8, 781)
        op_roof.require_priced(program, priced)
        self.assertEqual(priced[0][2], 4 * 200 * 8 * 64 * 500)

    def test_depth_projection_precision_and_grouped_epilogue(self):
        shape = {"M": 200 * 26, "N": 1024, "K": 3072,
                 "bias_group": 26, "flags": 3 | 4 | 8 | 512 | 1024 | 8192}
        traffic, flops = op_roof.cost("GemvF32Out", shape, 200, 0, 2, 2)
        self.assertEqual(traffic, 2 * 1024 * 3072 + 2 * 5200 * 3072
                         + 8 * 5200 * 1024 + 4 * 200 * 1024)
        self.assertEqual(flops, 2 * 5200 * 1024 * 3072)
        shape.update(M=32, N=3072, K=1024, flags=3 | 1024 | 8192 | 16384)
        self.assertEqual(op_roof.cost("GemvF32Out", shape, 32, 0, 2, 2),
                         (2 * 3072 * 1024 + 2 * 32 * 1024 + 2 * 32 * 3072,
                          2 * 32 * 3072 * 1024))

    def test_depth_layer_norm_reads_affine_and_add_inputs(self):
        text = ("===== program T=32 =====\n"
                "#0 LayerNormF32 b=32 out<-a x<-x gamma<-g beta<-b add<-r "
                "| rows=32 feat=1024 flags=8")
        p = op_roof.parse(text)[0][2][0][3]
        self.assertEqual(op_roof.cost("LayerNormF32", p, 32, 0, 2, 2),
                         (10 * 32 * 1024 + 8 * 1024, 0))
        self.assertEqual(op_roof.cost("GatherRowsF32", {"rows": 32, "width": 1024, "flags": 1},
                                     32, 0, 2, 2), ((6 * 1024 + 4) * 32, 0))
        self.assertEqual(op_roof.cost("CopyColsF32", {"items": 32, "rows": 26, "cols": 1024},
                                     32, 0, 2, 2), (8 * 32 * 26 * 1024, 0))

    def test_depth_attention_causal_and_dynamic_lengths_fail_closed(self):
        p = {"batch": 32, "q_rows": 26, "kv_rows": 26,
             "heads": 16, "head_width": 64, "flags": 3}
        self.assertEqual(op_roof.cost("AttentionF32", p, 32, 0, 2, 2),
                         (8 * 32 * 16 * 64 * 52, 4 * 32 * 16 * 64 * 351))
        p.update(q_rows=1, kv_rows=32, flags=2, has_key_lengths=True)
        self.assertIsNone(op_roof.cost("AttentionF32", p, 32, 0, 2, 2))
        self.assertEqual(op_roof.cost("AttentionF32", p, 32, 26, 2, 2),
                         (8 * 32 * 16 * 64 * 27, 4 * 32 * 16 * 64 * 26))
        for flags in (8, 16, 64, 0x109):
            p["flags"] = flags
            self.assertIsNone(op_roof.cost("AttentionF32", p, 32, 26, 2, 2))

    def test_depth_block_disassembly_is_fully_priced(self):
        text = ("===== program T=200 =====\n"
                "#0 LayerNormF32 b=132 out<-a x<-x gamma<-g beta<-b add<-— "
                "| rows=200 feat=1024 flags=8\n"
                "#1 GemvF32Out b=128 C<-q x<-a W<-maya2.depth.groups.10.0.qkv.weight "
                "| M=200 N=3072 K=1024 bias_group=0 flags=9219\n"
                "#2 CopyColsF32 b=132 out<-cache x<-q group<-— "
                "| items=200 rows=1 cols=3072 flags=0\n"
                "#3 AttentionF32 b=132 out<-at query<-q key<-cache value<-cache "
                "key_lengths<-c.depth.len.31 bias<-— prefix<-— "
                "| batch=200 q_rows=1 kv_rows=32 heads=16 head_width=64 flags=0\n")
        prog = op_roof.parse(text)[0]
        priced = op_roof.price(prog, 32, 2, 2, 3092.8, 781)
        op_roof.require_priced(prog, priced)
        self.assertEqual(len(priced), 4)
        self.assertEqual(priced[1][2], 2 * 200 * 3072 * 1024)
        with self.assertRaisesRegex(ValueError, "unpriced ops: AttentionF32"):
            op_roof.require_priced(prog, op_roof.price(prog, 0, 2, 2, 3092.8, 781))

    def test_encoder_f32_ops_price_bf16_weights_and_f32_rows(self):
        self.assertEqual(op_roof.cost("DenseGemmF32", {"M": 250, "N": 4096, "K": 1024}, 250, 0, 2, 2),
                         (2 * 4096 * 1024 + 4 * 250 * 1024 + 4 * 250 * 4096, 2 * 250 * 4096 * 1024))
        self.assertEqual(op_roof.cost("UnaryF32", {"rows": 250, "width": 1024}, 250, 0, 2, 2), (8 * 250 * 1024, 0))
        attn = {"rows": 250, "heads": 8, "head_width": 128, "chunk": 12, "left": 12, "future": 0}
        self.assertEqual(op_roof.cost("ChunkAttentionF32", attn, 250, 0, 2, 2),
                         (16 * 250 * 8 * 128, 4 * 250 * 8 * 128 * 24))

    def test_fp8_weights_do_not_quantize_activations_or_scales(self):
        shape = {"M": 32, "N": 3840, "K": 8192}
        expected = (31457280 + 15360 + 524288 + 245760, 2013265920)
        for weight_bytes in (1, 2):
            self.assertEqual(op_roof.cost("GemvFp8", shape, 32, 128, weight_bytes, 2), expected)

    def test_fused_glu_reads_two_weights_but_one_input(self):
        shape = {"M": 32, "N": 15360, "K": 3840}
        self.assertEqual(op_roof.cost("GemvGluFp8", shape, 32, 128, 2, 2),
                         (117964800 + 122880 + 245760 + 983040, 7549747200))

    def test_fp8_gemm_reads_quantized_input_and_both_scale_vectors(self):
        shape = {"M": 128, "N": 4096, "K": 3840}
        expected = (15728640 + 491520 + 16896 + 1048576, 4026531840)
        for op in ("GemmFp8", "GemmMedFp8", "GemmSmallFp8"):
            for weight_bytes in (1, 2):
                self.assertEqual(op_roof.cost(op, shape, 128, 128, weight_bytes, 2), expected)

    def test_compute_bound_fp8_uses_its_own_peak(self):
        shape = {"M": 8192, "N": 4096, "K": 3840}
        prog = ("prefill", 8192, [(0, "GemmFp8", "", shape), (1, "Gemm", "", shape)])
        priced = op_roof.price(prog, 128, 2, 2, 3000, 989, 1979)
        self.assertEqual(priced[0][4], "matrix")
        self.assertAlmostEqual(priced[0][3], 2 * 8192 * 4096 * 3840 / (1979 * 1e9))
        self.assertAlmostEqual(priced[1][3], 2 * 8192 * 4096 * 3840 / (989 * 1e9))

    def test_quant_and_gemm_include_intermediate_write_and_read(self):
        shape = {"M": 128, "N": 4096, "K": 3840}
        quant = op_roof.cost("QuantFp8", shape, 128, 128, 2, 2)
        gemm = op_roof.cost("GemmFp8", shape, 128, 128, 2, 2)
        self.assertEqual(quant, (1475072, 0))
        self.assertEqual(quant[0] + gemm[0], 18760704)

    def test_quant_disasm_distinguishes_fused_glu(self):
        for gate, expected in (("—", 1475072), ("act.gate", 3441152)):
            text = ("===== program T=128 =====\n"
                    f"#2 QuantFp8 b=128 xq<-act.xqh x<-act.hn a_scale<-act.ash "
                    f"gate<-{gate} up<-{gate} | M=128 K=3840 act=0")
            prog = op_roof.parse(text)[0]
            priced = op_roof.price(prog, 128, 2, 2, 3000, 989)
            self.assertEqual(priced[2][1], expected)
            self.assertEqual(priced[2][2], 0)

    def test_fused_fp8_glu_shares_input_and_selects_activation_precision(self):
        for scale, fp8 in (("a_scale<-act.ash", True), ("a_scale<-—", False), ("", False)):
            text = ("===== program T=4096 =====\n"
                    f"#15 GemmGluFp8 b=132 fu<-act.fu A<-act.x Wg<-fp8/layers.0.gate {scale} "
                    "Wu<-fp8/layers.0.up | M=4096 N=15360 K=3840 act=0")
            prog = op_roof.parse(text)[0]
            priced = op_roof.price(prog, 2048, 2, 2, 3000, 989, 1979)[15]
            self.assertEqual(priced[0], "GemmGluFp8:fp8/gate")
            activation = 4096 * 3840 * (1 if fp8 else 2) + (4 * 4096 if fp8 else 0)
            self.assertEqual(priced[1], 2 * (15360 * 3840 + 4 * 15360) + activation + 2 * 4096 * 15360)
            flops = 4 * 4096 * 15360 * 3840
            self.assertEqual(priced[2], flops)
            self.assertEqual(priced[4], "matrix")
            self.assertAlmostEqual(priced[3], flops / ((1979 if fp8 else 989) * 1e9))

    def test_lm_head_stays_bf16_with_fp8_projections(self):
        shape = {"N": 262144, "K": 3840}
        self.assertEqual(op_roof.cost("GemvArgmax", shape, 32, 128, 1, 2),
                         (2013265920 + 245760 + 16777216, 64424509440))


class PrefillPrefixCostTests(unittest.TestCase):
    def test_fp8_kv_attention_uses_one_byte_cache_and_prefix_override(self):
        decode = dict(n_batch=64, n_head=16, n_kv_head=8, hd=256, window=1024)
        bf16 = op_roof.cost("FlashDecode", decode, 64, 4096, 2, 2)
        fp8 = op_roof.cost("FlashDecodeFp8", decode, 64, 4096, 2, 1)
        self.assertEqual(fp8[0], bf16[0] - 64 * 1024 * 8 * (256 * 2 - 8))
        self.assertEqual(fp8[1], bf16[1])
        self.assertEqual(op_roof.cost("FlashDecodeFp8", decode, 64, 4096, 2, 2), fp8)
        prefill = ("prefill", 128, [(0, "FlashPrefillFp8", "", dict(
            n_q=128, n_kv=128, n_head=16, n_kv_head=8, hd=256, window=1024, q_pos0=0))])
        initial = op_roof.price(prefill, 4096, 2, 1, 3173, 989)
        later = op_roof.price(prefill, 4096, 2, 1, 3173, 989, prefill_past=512)
        self.assertEqual(initial[0][1], 4 * 128 * 16 * 256 + 128 * 8 * (256 * 2 + 8))
        self.assertGreater(later[0][2], initial[0][2])

    def test_fp8_kv_writers_are_priced_in_prefill_and_decode_programs(self):
        text = ("===== program T=128 =====\n"
                "#1 HeadNormRopeFp8 b=132 out<-kv.0.k scale<-kv.0.k_scale\n"
                "#2 HeadNormRopeFp8 b=132 out<-kv.0.v scale<-kv.0.v_scale\n"
                "#3 FlashPrefillFp8 b=132 K<-kv.0.k V<-kv.0.v | "
                "n_q=128 n_kv=128 n_head=16 n_kv_head=8 hd=256 window=1024 q_pos0=0\n"
                "===== program T=64 =====\n"
                "#1 HeadNormRopeFp8 b=132 out<-kv.0.k scale<-kv.0.k_scale\n"
                "#2 HeadNormRopeFp8 b=132 out<-kv.0.v scale<-kv.0.v_scale\n"
                "#3 FlashDecodeFp8 b=132 K<-kv.0.k V<-kv.0.v | "
                "n_batch=64 n_head=16 n_kv_head=1 hd=512 window=0\n")
        prefill, decode = op_roof.parse(text)
        self.assertEqual((prefill[0], decode[0]), ("prefill", "decode"))
        for prog, rows, kv_heads, hd in ((prefill, 128, 8, 256), (decode, 64, 1, 512)):
            priced_default = op_roof.price(prog, 4096, 2, 2, 3173, 989)
            priced_fp8 = op_roof.price(prog, 4096, 2, 1, 3173, 989)
            self.assertEqual(priced_default, priced_fp8)
            writer_bytes = rows * kv_heads * (3 * hd + 4)
            for idx in (1, 2):
                self.assertEqual(priced_default[idx][1:3], (writer_bytes, 0))
                self.assertEqual(priced_default[idx][4], "hbm")
            self.assertTrue(all(entry[4] != "unpriced" for entry in priced_default.values()))

    def test_causal_pairs_include_diagonal_and_window_transition(self):
        for window in (0, 8):
            for past in (0, 5, 7, 16):
                shape = dict(n_q=4, n_kv=past + 4, n_head=16,
                             n_kv_head=8, hd=256, window=window, q_pos0=past)
                by, fl = op_roof.cost("FlashPrefill", shape, 4, 15000, 2, 2)
                lengths = [min(past + j, window) if window else past + j for j in range(1, 5)]
                self.assertEqual(fl, 4 * 16 * 256 * sum(lengths))
                first = max(0, past + 1 - window) if window else 0
                self.assertEqual(by, 4 * 4 * 16 * 256 + (past + 4 - first) * 8 * 256 * 4)

    def test_prefix_override_does_not_mutate_packet_or_decode(self):
        shape = dict(n_q=128, n_kv=128, n_head=16, n_kv_head=1, hd=512, q_pos0=0)
        prefill = ("prefill", 128, [(0, "FlashPrefill", "", shape)])
        initial = op_roof.price(prefill, 15000, 2, 2, 3000, 989)
        later = op_roof.price(prefill, 15000, 2, 2, 3000, 989, prefill_past=14000)
        self.assertGreater(later[0][1], initial[0][1])
        self.assertEqual(later[0][2] - initial[0][2], 4 * 16 * 512 * 128 * 14000)
        self.assertEqual(shape["q_pos0"], 0)
        decode = ("decode", 128, [(0, "FlashDecode", "", dict(n_batch=128, n_head=16,
                   n_kv_head=1, hd=512, window=0))])
        self.assertEqual(op_roof.price(decode, 15000, 2, 2, 3000, 989),
                         op_roof.price(decode, 15000, 2, 2, 3000, 989, prefill_past=14000))


class SegtimeChunkTests(unittest.TestCase):
    def test_selects_whole_chunk_without_adjacent_sites(self):
        lines = ["startup", "seg-class wall time (chunk) first", "site0",
                 "seg-class wall time (chunk) second", "site1", "site2"]
        self.assertEqual(op_roof.select_segtime_chunk(lines, 0), lines[1:3])
        self.assertEqual(op_roof.select_segtime_chunk(lines, 1), lines[3:])
        self.assertIs(op_roof.select_segtime_chunk(lines, None), lines)

    def test_rejects_missing_chunk(self):
        for index in (-1, 0, 1):
            with self.assertRaises(ValueError):
                op_roof.select_segtime_chunk([], index)
        with self.assertRaises(ValueError):
            op_roof.select_segtime_chunk(["seg-class wall time (chunk)"], 1)


class SegmentLaunchTests(unittest.TestCase):
    def setUp(self):
        self.program = {"stream": [{"seg": 0, "inst": 0}, {"seg": 0, "inst": 1},
                                    {"seg": 1, "inst": 2}],
                        "insts": [{"idx": 0, "op_name": "RmsNorm"},
                                  {"idx": 1, "op_name": "QuantFp8"},
                                  {"idx": 2, "op_name": "GemmFp8", "tensors": [
                                      {"name": "B", "tensor": "layers.3.q.weight"}]}]}
        self.launches = [{"start": 0, "end": 1000, "name": "interp_sm90a_gw(PlowProgram)"},
                         {"start": 1000, "end": 4000, "name": "nvjet_fp8"}]

    def test_fused_segment_keeps_one_measured_duration(self):
        rows = op_roof.segment_launches(self.program, self.launches)
        self.assertEqual(rows[0]["group"], "RmsNorm+QuantFp8")
        self.assertEqual(rows[0]["ms"], .001)
        self.assertEqual(rows[1]["group"], "q.weight")
        self.assertEqual(sum(r["ms"] for r in rows), .004)

    def test_main_decode_interpreter_maps_like_wide_sibling(self):
        self.launches[0]["name"] = "interp_sm90a(PlowProgram)"
        rows = op_roof.segment_launches(self.program, self.launches)
        self.assertEqual(rows[0]["kernel"], "interp_sm90a(PlowProgram)")

    def test_direct_norm_quant_maps_one_launch(self):
        program = {"stream": [{"seg": 0, "inst": 0}, {"seg": 0, "inst": 1}],
                   "insts": [{"idx": 0, "op_name": "NormResidualNorm"},
                             {"idx": 1, "op_name": "QuantFp8"}]}
        launches = [{"start": 0, "end": 1000, "name": "plow_sm90a_light_norm_quant"}]
        rows = op_roof.segment_launches(program, launches)
        self.assertEqual(rows[0]["group"], "NormResidualNorm+QuantFp8 [direct]")
        self.assertEqual(rows[0]["ms"], .001)
        launches[0]["name"] = "plow_sm90a_light"
        with self.assertRaises(ValueError):
            op_roof.segment_launches(program, launches)

    def test_light_head_tail_counts_both_kernels_without_launch_gap(self):
        program = {"stream": [{"seg": 0, "inst": i} for i in range(3)],
                   "insts": [{"idx": i, "op_name": name} for i, name in
                             enumerate(["SoftCap", "Argmax", "ArgmaxFin"])]}
        launches = [{"start": 0, "end": 1000, "name": "plow_sm90a_light_capmax"},
                    {"start": 2000, "end": 3000, "name": "plow_sm90a_light_tail"}]
        rows = op_roof.segment_launches(program, launches)
        self.assertEqual(rows[0]["ms"], .002)
        self.assertEqual(len(rows[0]["kernels"]), 2)
        with self.assertRaises(ValueError):
            op_roof.segment_launches(program, launches[:1])
        with self.assertRaises(ValueError):
            op_roof.segment_launches(program, launches + [dict(start=3000, end=4000, name="extra")])

    def test_light_attention_segment_counts_six_kernels(self):
        for flash in ("FlashDecode", "FlashDecodeFp8"):
            program = {"stream": [{"seg": 0, "inst": i} for i in range(3)],
                       "insts": [{"idx": i, "op_name": name} for i, name in
                                 enumerate(["HeadNormRope", flash, "FlashMerge"])]}
            for attention in ("plow_sm90a_light_attn_s", "plow_sm90a_light_attn"):
                variants = [[attention] * 4]
                if attention.endswith("_s"):
                    variants.append([attention] + ["plow_sm90a_light_attn"] * 3)
                for variant in variants:
                    names = variant + ["plow_sm90a_light"] * 2
                    launches = [dict(start=i * 1000, end=(i + 1) * 1000, name=name)
                                for i, name in enumerate(names)]
                    rows = op_roof.segment_launches(program, launches)
                    self.assertEqual(len(rows[0]["kernels"]), 6)
                    self.assertEqual(rows[0]["ms"], .006)
                    with self.assertRaises(ValueError):
                        op_roof.segment_launches(program, launches[:-1])

    def test_bf16_head_route_requires_head_weight(self):
        weight = {"slot": "t2", "tensor": "model.embed_tokens.weight"}
        program = {"stream": [{"seg": 0, "inst": 0}],
                   "insts": [{"idx": 0, "op_name": "Gemv", "tensors": [weight]}]}
        launches = [{"start": 0, "end": 1000, "name": "nvjet_tst_head"}]
        self.assertEqual(op_roof.segment_launches(program, launches)[0]["group"], "BF16 Lt head")
        weight["tensor"] = "model.layers.0.q_proj.weight"
        with self.assertRaises(ValueError):
            op_roof.segment_launches(program, launches)

    def test_reject_partial_graph(self):
        with self.assertRaises(ValueError):
            op_roof.segment_launches(self.program, self.launches[:1])

    def test_reject_swapped_routes(self):
        self.launches[0]["name"] = "nvjet_fp8"
        with self.assertRaises(ValueError):
            op_roof.segment_launches(self.program, self.launches)

    def test_reject_overlap(self):
        self.launches[1]["start"] = 999
        with self.assertRaises(ValueError):
            op_roof.segment_launches(self.program, self.launches)

    def test_prefill_routes_match_packet_order(self):
        names = ["FlashPrefillFp8", "GemmFp8", "QuantFp8", "Gemm"]
        program = {"stream": [{"seg": i, "inst": i} for i in range(4)],
                   "insts": [{"idx": 0, "op_name": names[0], "ints": [
                       {"name": "hd", "value": 256}, {"name": "n_head", "value": 16},
                       {"name": "n_kv_head", "value": 8}, {"name": "window", "value": 1024}]},
                             {"idx": 1, "op_name": names[1], "tensors": [
                                 {"name": "B", "tensor": "layers.0.q_proj.weight"}]},
                             {"idx": 2, "op_name": names[2], "tensors": [
                                 {"name": "gate", "present": True}, {"name": "up", "present": True}]},
                             {"idx": 3, "op_name": names[3]}]}
        kernels = ["interp_sm90a_pfpackedseg(PlowProgram)", "nvjet_fp8",
                   "plow_glu_quant_cached_pfpackedseg", "interp_sm90a_pfpackedgemm(PlowProgram)"]
        launches = [dict(start=i * 1000, end=(i + 1) * 1000, name=name)
                    for i, name in enumerate(kernels)]
        rows = op_roof.segment_launches(program, launches)
        self.assertEqual([row["group"] for row in rows],
                         ["FlashPrefillFp8 [hd=256, n_head=16, n_kv_head=8, window=1024]",
                          "q_proj.weight", "QuantFp8 [cached GLU]", "Gemm"])
        launches[2]["name"] = kernels[0]
        program["insts"][2]["tensors"][0]["present"] = False
        with self.assertRaisesRegex(ValueError, "cached GLU route requires gate and up"):
            op_roof.segment_launches(program, [*launches[:2], dict(launches[2], name=kernels[2]), launches[3]])

    def test_explicit_nsys_correlation_selects_prefill_graph(self):
        program = {"t": 128, "stream": [{"seg": 0, "inst": 0}],
                   "insts": [{"idx": 0, "op_name": "FlashPrefillFp8"}]}
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "trace.sqlite"
            with sqlite3.connect(path) as db:
                db.execute("create table StringIds(id integer, value text)")
                db.execute("create table CUPTI_ACTIVITY_KIND_KERNEL("
                           "start integer,end integer,demangledName integer,correlationId integer)")
                db.execute("insert into StringIds values(1,'interp_sm90a_pfpackedseg(PlowProgram)')")
                db.executemany("insert into CUPTI_ACTIVITY_KIND_KERNEL values(?,?,1,?)",
                               [(0, 1000, 17), (2000, 5000, 19)])
            result = op_roof.nsys_segments({"programs": [program]}, 0, path, correlations=[17])
            self.assertEqual(result["graphs"][0]["correlation_id"], 17)
            self.assertEqual(result["groups"]["FlashPrefillFp8"]["mean_ms_per_graph"], .001)
            with self.assertRaisesRegex(ValueError, "trace lacks correlation"):
                op_roof.nsys_segments({"programs": [program]}, 0, path, correlations=[18])


class MoeCostTests(unittest.TestCase):
    DECODE = ("===== program T=4 =====\n"
              "#12 MoeRouterGemmaScoreFast b=16 score<-act.moe.router_score resid<-act.x proj<-r.w scale<-r.s | H=2816 n_exp=128 root=0.01 eps=0.000001\n"
              "#13 MoeRouterGemmaTopk b=1 table<-act.moe.table score<-act.moe.router_score per_expert_scale<-r.p | n_exp=128 k=8\n"
              "#18 MoeExpertGluGemmaFp8 b=132 fu<-act.moe.mfu x<-act.moe.xn2 table<-act.moe.table ewt<-moe.ewt.0 est<-moe.est.0 | k=8 I=704 H=2816 n_exp=128\n"
              "#19 MoeExpertDownGemmaFp8 b=132 part<-act.moe.part fu<-act.moe.mfu table<-act.moe.table ewt<-moe.ewt.0 est<-moe.est.0 | k=8 H=2816 I=704 n_exp=128\n"
              "#20 MoeCombineNormGemma b=1 out<-act.moe.comb part<-act.moe.part resid<-act.moe.h1 gamma<-g | H=2816 k=8 eps=0.000001\n")

    def test_decode_experts_charge_the_uniform_union_of_the_rung(self):
        prog = op_roof.parse(self.DECODE)[0]
        priced = op_roof.price(prog, 128, 2, 2, 3000, 989, 1979)
        union = op_roof.uniform_union(128, 8, 4)
        glu = union * (2 * 704 * 2816 + 4 * 2 * 704) + 2 * 4 * 2816 + 4 * 8 * 2 * 704
        self.assertAlmostEqual(priced[18][1], glu)
        self.assertEqual(priced[18][0], "MoeExpertGluGemmaFp8")
        self.assertTrue(all(entry[4] != "unpriced" for entry in priced.values()))

    def test_router_table_replaces_uniform_routing(self):
        import struct
        rows = [list(range(8))] * 4  # every row routes to the same experts
        raw = b"".join(struct.pack("<If", e, 0.125) for row in rows for e in row)
        table = op_roof.RouterTable(raw, 8)
        self.assertEqual(table.union(128, 8, 4), 8)
        prog = op_roof.parse(self.DECODE)[0]
        priced = op_roof.price(prog, 128, 2, 2, 3000, 989, 1979, router=table)
        self.assertAlmostEqual(priced[19][1], 8 * (2816 * 704 + 4 * 2816) + 2 * 4 * 8 * 704 + 4 * 8 * 4 * 2816)

    def test_router_table_rejects_duplicate_or_foreign_experts(self):
        import struct
        with self.assertRaisesRegex(ValueError, "repeats"):
            op_roof.RouterTable(struct.pack("<If", 3, 0.5) * 2, 2)
        table = op_roof.RouterTable(struct.pack("<IfIf", 0, 0.5, 200, 0.5), 2)
        with self.assertRaisesRegex(ValueError, "does not match"):
            table.union(128, 2, 1)

    def test_expert_without_router_is_refused(self):
        prog = ("decode", 1, [(0, "MoeExpertDownGemma", "", {"k": 8, "H": 2816, "I_moe": 704, "n_exp": 128})])
        with self.assertRaisesRegex(ValueError, "no preceding router"):
            op_roof.price(prog, 128, 2, 2, 3000, 989)

    def test_nvfp4_gate_prices_one_fused_activation_and_block16_scales(self):
        p = {"T": 2, "k": 2, "experts": 3, "I": 8, "K": 32, "mode": 2}
        self.assertEqual(op_roof.moe_cost("MoeGluMx", p, 2, 2), (1056, 4096))

    def test_mxfp4_decode_and_prefill_moe_are_priced(self):
        decode_txt = ("===== program T=1 =====\n"
                      "#10 MoeRouterTopkPf b=1 table<-act.tab logit<-act.logit atom_acc?<-— bias<-— | atom_h=0 n_exp=128 k=8 flags=0 T=1 shared_tail=0 route_scale=8.0 logit_scale?=—\n"
                      "#11 MoeGluMx b=132 fu<-act.fu x<-act.xn2 table<-act.tab W_gu<-w13 S_gu<-s13 bias_gu?<-— | k=8 I=1152 K=2304 n_exp=128 layout=0 act=3 n_batch=1 alpha=1.0 limit=4.0\n"
                      "#12 MoeDownMx b=132 part<-act.part fu<-act.fu table<-act.tab W_d<-w2 S_d<-s2 bias_d?<-— | k=8 H=2304 I=1152 n_exp=128 n_batch=1 alpha=1.0 limit=4.0\n"
                      "#13 MoeCombinePf b=1 out<-act.moe residual?<-— shared?<-— part<-act.part | H=2304 k=8 T=1 t_row0=0 det=0\n")
        prog = op_roof.parse(decode_txt)[0]
        priced = op_roof.price(prog, 128, 2, 2, 3089.1, 774.2)
        op_roof.require_priced(prog, priced)
        self.assertEqual(priced[10][0], "MoeRouterTopkPf")
        self.assertEqual(priced[11][0], "MoeGluMx")
        self.assertEqual(priced[12][0], "MoeDownMx")
        self.assertEqual(priced[13][0], "MoeCombinePf")

        prefill_txt = ("===== program T=128 =====\n"
                       "#10 MoeRouterTopkPf b=1 table<-act.tab logit<-act.logit atom_acc?<-— bias<-— | atom_h=0 n_exp=128 k=8 flags=0 T=128 shared_tail=0 route_scale=8.0 logit_scale?=—\n"
                       "#11 MoeAlignPf b=1 meta<-act.meta table<-act.tab row_token<-act.rt row_partidx<-act.rp row_gate<-act.rg | T=128 n_exp=128 k=8\n"
                       "#12 MoeGluMxPf b=132 fu_g<-act.fu xn2<-act.xn2 W_gu<-w13 S_gu<-s13 meta<-act.meta row_token<-act.rt bias_gu?<-— | I=1152 K=2304 n_exp=128 layout=0 act=3 alpha=1.0 limit=4.0\n"
                       "#13 MoeDownMxPf b=132 part<-act.part fu_g<-act.fu W_d<-w2 S_d<-s2 meta<-act.meta bias_d?<-— row_partidx<-act.rp row_gate<-act.rg | H=2304 I=1152 n_exp=128\n"
                       "#14 MoeCombinePf b=1 out<-act.moe residual?<-— shared?<-— part<-act.part | H=2304 k=8 T=128 t_row0=0 det=0\n")
        prog_pf = op_roof.parse(prefill_txt)[0]
        priced_pf = op_roof.price(prog_pf, 128, 2, 2, 3089.1, 774.2)
        op_roof.require_priced(prog_pf, priced_pf)
        self.assertEqual(priced_pf[11][0], "MoeAlignPf")
        self.assertEqual(priced_pf[12][0], "MoeGluMxPf")
        self.assertEqual(priced_pf[13][0], "MoeDownMxPf")


class CeilingTests(unittest.TestCase):
    def test_calibrated_file_wins_over_registry_and_overrides_win_over_both(self):
        import argparse
        hw = op_roof.lookup_gpu("h100")
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "c.json"
            path.write_text(json.dumps({"bw_gbps": 2900, "bf16_tflops": 700, "fp8_tflops": 1300,
                                        "device": "NVIDIA H100", "date": "2026-10-29"}))
            args = argparse.Namespace(ceilings=str(path), bw=None, tflops=650, fp8_tflops=None)
            bw, tf, f8, source = op_roof.ceilings(args, hw)
        self.assertEqual((bw, tf, f8), (2900, 650, 1300))
        self.assertIn("calibrated", source)
        args = argparse.Namespace(ceilings=None, bw=None, tflops=None, fp8_tflops=None)
        self.assertIn("NOT calibrated", op_roof.ceilings(args, hw)[3])


class RouterDumpTests(unittest.TestCase):
    def test_compact_router_restores_rank_and_excludes_shared(self):
        import struct
        import router_table
        def inst(name, experts, k):
            fields = dict(n_exp=experts, k=k, T=2)
            return dict(op_name=name, ints=[dict(name=n, value=v) for n, v in fields.items()],
                        tensors=[dict(name=n, tensor=f"d.{n}", present=True)
                                 for n in ("meta", "row_token", "row_partidx", "row_gate")])

        programs = [dict(t=2, insts=[inst("MoeRouterTopkPf", 8, 2), inst("MoeAlignGemmaPf", 9, 3)])]
        meta = [0] * 20 + [0x5a000004, 8 | 2 << 9, 1 | 2 << 9 | 2 << 14,
                           3 | 1 << 9 | 4 << 14, 2 | 1 << 9 | 5 << 14]
        data = {"d.meta": struct.pack("<25I", *meta),
                "d.row_token": struct.pack("<6I", 0, 1, 1, 0, 1, 0),
                "d.row_partidx": struct.pack("<6I", 2, 5, 4, 0, 3, 1),
                "d.row_gate": struct.pack("<6f", 1, 1, .25, .5, .75, .5)}
        table = struct.pack("<IfIfIfIf", 1, .5, 2, .5, 3, .75, 1, .25)
        self.assertEqual(router_table.compact_table(programs, 2, data.__getitem__), (table, 2, 2))
        for name, bad in (("d.row_gate", data["d.row_gate"][:-1]),
                          ("d.row_partidx", struct.pack("<6I", 2, 5, 4, 0, 3, 0)),
                          ("d.meta", bytes(100))):
            with self.subTest(name=name), self.assertRaises(ValueError):
                router_table.compact_table(programs, 2, {**data, name: bad}.__getitem__)

    def test_extract_takes_the_request_rows_of_the_table(self):
        import struct
        import router_table
        rows = [[0, 1], [2, 3], [4, 5]]
        table = b"".join(struct.pack("<If", e, 0.5) for r in rows for e in r)
        meta = {"rows": 2, "row0": 1, "prompt_len": 2, "pc": 9, "c0": 0,
                "tensors": [{"name": "act.x", "offset": 0, "row_bytes": 4, "rows": 2},
                            {"name": "act.moe.table", "offset": 12, "row_bytes": 16, "rows": 2}]}
        out, topk, n = router_table.extract(meta, b"\0" * 12 + table)
        self.assertEqual((topk, n, out), (2, 2, table[16:]))
        with self.assertRaisesRegex(ValueError, "no act.moe.table"):
            router_table.extract(dict(meta, tensors=meta["tensors"][:1]), b"")


if __name__ == "__main__":
    unittest.main()
