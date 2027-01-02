# Gemma 4 26B FP8 on one Trainium2 chip: decode blocks against the roofline

Kernel experiments on a trn2.48xlarge, NKI 0.8.1, neuronx-cc 2.29, 8 separate cores per chip. Random weights in the
checkpoint's shapes, FP8 KV with one scale per token and head, every output compared with NumPy. These are standalone
kernels; plowc emits the 1- and 32-row steps from an earlier version of them ([trn2.md](../../../docs/bringup/isa/trn2.md)).

Ceiling: 2818 GB/s per chip (8 cores streaming BF16 weights together, mean). Datasheet: 2900.

## Against plow on one H100

The baseline for this work is plow's own FP8 recipe on one H100 SXM5 (`sm90a-h100-tp1-fp8`): same checkpoint, FP8 KV, raw
decode steps with no server on either side. H100 figures are `step_bench --spread` at a 1,024-token context, from
[gemma26b-h100-20261023](../gemma26b-h100-20261023/comparison.md) up to 16 rows and from commit `5f129e2f0` above.

Short context. The H100 steps run at 1,024 tokens; the Trainium2 programs hold and read 2,048 positions:

| Rows | H100 ms | Trainium2 ms | Trainium2 speed vs H100 | top-1 equal to FP32 |
|---|---|---|---|---|
| 1 | 4.32 | **3.32** | 1.30x | 381 of 384 |
| 8 | **6.63** | 7.65 | 0.87x | 752 of 760 |
| 16 | **8.58** | 10.06 | 0.85x | 1,503 of 1,520 |
| 32 | **11.12** | 13.90 | 0.80x | 3,006 of 3,040 |
| 64 | **14.91** | 24.02 | 0.62x | 98.9% |
| 128 | **20.66** | 55.58 | 0.37x | 99.5%, 48 steps |

Long context. The H100 steps run at 16,000 tokens. The Trainium2 cache holds 16,384 positions per row, and a program reads
a fixed leading part of it, whatever is cached:

| Rows | H100 ms | Trainium2, reads 16,384 | reads 8,192 |
|---|---|---|---|
| 1 | not measured | 3.31 | not measured |
| 8 | **7.64** | 8.09 | 7.88 |
| 16 | **10.25** | 11.13 | 10.54 |
| 32 | **15.34** | 16.98 | 15.16 |

Limits of these tables:

- The H100 numbers come from `plowrt`, the Trainium2 ones from a host script with prototype kernels (`f4` at 1 row, `f7` above,
  `f8` at 128). Rows 1 to 32 were run twice, in separate jobs, within 1%; 64 and 128 once.
- The long-context programs ran with prompts of at most 1,841 tokens, so their time is right and their tokens at real long
  prompts are unchecked. An 8,192 read is no substitute for the H100's 16,000-token step: it only serves prompts up to there.
- **The times at 8, 16 and 32 rows are too good for mixed prompts.** Above 1 row a step loads only the experts its rows chose,
  into a fixed number of slots: 28, 40 and 52 per core here. That was enough for the prompts of this table. With 64 prompts in
  35 languages, code and tables, 44% of the steps at 16 rows and 75% at 32 need more, and would have to run again. With enough
  slots (32, 46, 58 per core: none over at 8 rows, under 1 in 1,000 at 16 and 32), the programs of `plowc`, run by `plowrt`
  with steps queued, take:

  | Rows | H100 ms, 1,024 | Trainium2 ms, 2,048 | speed vs H100 | H100 ms, 16,000 | Trainium2 ms, 16,384 | speed vs H100 |
  |---|---|---|---|---|---|---|
  | 1 | 4.32 | **3.25** | 1.33x | not measured | 3.38 | |
  | 8 | **6.63** | 8.89 | 0.75x | **7.64** | 8.97 | 0.85x |
  | 16 | **8.58** | 11.30 | 0.76x | **10.25** | 12.55 | 0.82x |
  | 32 | **11.12** | 15.75 | 0.71x | **15.34** | 18.89 | 0.81x |

  `plowrt` repeats a step that needs more on a program that holds all 64; no such repeat is in these times. Measured once.
- The two sides decode different prompts, and the H100's are random ids. An expert step is as fast as the experts its rows choose, so
  read the ratios as a first estimate. The final comparison replays the same conversations on both.
- The 64- and 128-row batches repeat 32 prompts, which makes their expert loads lighter than real traffic's.
- Neither side uses speculative decoding, which the H100 recipe serves with. The H100 packet passed the recipe's FP32 gates.

### Prefill

A whole-model prototype packet, 32 slots, 16,384-position cache, 512 tokens per run as 4 tiles of 128 that may belong to
different prompts. It is the packet of plowc's decode programs plus a prefill program that plowc does not emit yet.

| Tokens per run | H100 ms | Trainium2 ms |
|---|---|---|
| 128 | 14.21 | not built |
| 512 | **19.18** | 44.8 |
| 1,024 | 25.45 | not built |
| 4,096 | 76.20 | not built |

- The first token equals FP32's on 30 of 32 prompts of 24 to 1,841 tokens packed into shared runs, and on single prompts of
  4,991 and 12,491 tokens. Both misses have margins under 0.4.
- Prompts that share a run change each other's rounding, and so their later tokens: 28 of 32 differ at some point within 97.
  An expert runs in FP8 or BF16 depending on how many rows of the whole run chose it. It does not cost accuracy: over 3,962
  rows the final hidden state is 0.105 from FP32 alone and 0.107 packed (median relative error), and no row lost an expert.
- On prompt text it agrees with FP32 about 10 points less than decode does. Next token equal to FP32's
  over all 26,131 rows of the 32 prompts:

  | | all rows | rows where FP32 leads by more than 2 logits |
  |---|---|---|
  | FP32 model with BF16 activations | 87.2% | 96.8% |
  | plowc's 32-row decode, same tokens fed | 86.7% | 96.5% |
  | this prefill, one prompt alone | 77.1% | 91.5% |
  | this prefill, packed | 76.9% | 91.5% |

- **It passes the H100 recipe's own accuracy gate, but not firmly. With BF16 activations it passes firmly, for 14% more time.**
  `scripts/llm/fp32_ref_gate.py`, 46 cases, 1,175 generated tokens, the recipe's limits, vLLM on the same checkpoint as the peer.
  Top-1 counts where FP32 leads by more than 1.0. "Firm" is the share of 300 resamples of the cases that stay within the KL and
  top-1 limits. The limits on how long free-running text follows FP32 are left out of it: on 46 cases they are so noisy that
  the decode alone misses one in 17% of the resamples.

  | Prompt computed by | top-1 | KL trimmed mean | KL p95 | verdict | firm | ms per 512 tokens |
  |---|---|---|---|---|---|---|
  | vLLM on an H100 (peer) | 96.62% | 0.1242 | 0.892 | | | |
  | plow on an H100 | 96.72% | | | pass | | 19.18 |
  | this prefill, FP8 activations | 96.92% | 0.1323 | 0.908 | pass | 67% | 44.7 |
  | the same with BF16 activations | 97.91% | 0.0785 | 0.441 | pass | 100% | 51.0 |
  | decode, token by token | 97.91% | 0.0673 | 0.451 | pass | 100% | |

  Generated tokens come from a build of the 32-row decode that also returns its last hidden state; the head is computed on the
  host. So the gate covers the layers and not the head on the chip, which `plowrt serve` uses, and it has no long prompts: the
  recipe's 32K gate is not run. The BF16 prefill is the one to serve: the FP8 one scales its experts by constants fitted to 32 prompts, which clip in 36
  of 38 other texts (0.34% of all row and expert pairs).
- **The prefill packets above, which do not refuse rows, are not safe to serve: some prompts stop the chip, or could give wrong
  results silently.** Each expert rank has a fixed number of places for rows. Nothing keeps a row beyond them out of the next rank's places, and then two rows share one: the load
  that follows reads a wrong row, or runs out of bounds and ends with `NRT_EXEC_OOB`. All overflows run on a chip so far ended
  with the error; the silent case follows from the code and was not seen. Examples: 17 rows for 16 places in layer 1 under a
  conversation load (FP8), 173 for 128 in layer 3 with a prompt that repeats 2 tokens (BF16).
  - It does not take odd text. An ordinary made-up conversation of 4,231 tokens stops the BF16 build when its last run holds
    positions 3,840 to 4,230: 121 of that run's rows are padding behind the last token. They are all alike, choose the same
    experts, and bring one rank to 134 rows. Sent alone the prompt is cut elsewhere and passes; packed behind a short prompt it
    failed on the first try through `plowrt`.
  - A build that refuses such rows and reports their number per tile runs all of these. Its 1,267 arrays in the three gate
    batches equal the BF16 build's byte for byte, so the gate result above holds for it: 51.4 ms per run against 51.2.
    `plowrt` reads the number of every run, and starts a prompt with refused rows again, those tiles in runs of their own.
  - The next build leaves padding out of the routing and gives every row exactly eight experts when two tie. It passes the gate
    too: top-1 97.11%, trimmed KL 0.0867, against 97.91% and 0.0785 for the build before and 96.62% and 0.1242 for vLLM. 51.3 ms
    per run. Rows are still refused now and then, in 9 of 29,135 runs of mixed text without the mask, and 3 of 12,013 runs of
    four tiles of one prompt with it, so the host has to repeat such prompts. With the gate's prompts packed in two other
    orders, which only changes the rounding, 26 and 25 of 1,005 tokens are clearly wrong against 24 and 24 for the build
    before, and 29 against 21 in the first order; vLLM has 34.
- The expert block is 57% of a traced sliding layer. The Tensor engine limits it, not memory: 699 us busy of 821.
- A variant that runs every expert is not usable. It writes garbage where layer 8's key scale must be 0, whenever a prompt ends
  in the third tile of a run (12 of 56 passes). Old keys in that cache block then count again, and the decode that follows
  overflows to NaN. This packet had no such write in the same 56 passes.

### A wide prefill run

The H100 takes 10.7 ms a run and 15.9 us a token (a line through its four widths above), plowc's 512-row run 12.0 ms and
44.9 us (35.0 ms at 512 rows, 23.5 at 256, full 16,384 reach). A run of 2,048 rows, `runtime/aws/wide_layer.py`, gives each core
its own rows in the dense products and passes over the experts once. One sliding layer, 4,096 reach, 8 cores, real weights:

| us | a layer | 2,048 rows |
|---|---|---|
| plowc's run of 512 rows | 933 | 3,733 |
| wide, 1,024 rows | 1,513 | 3,026 |
| wide, 2,048 rows | 2,406 | **2,406** |

- Time of a layer: programs of three layers less programs of one, over two. The rows are one layer's real hidden states, so the
  routes of the other two are not a real run's. Today's one-layer programs vary by 5%.
- Attention's results and the sliding caches have the bytes of runs of 512 on all 4,096 rows of a real prompt, at both widths.
- Distance of the layer's output to FP32 on those rows, 512 against 2,048: median 1.01% both, 99% of the rows below 4.28 and
  4.33%, all together 1.289 and 1.293%. Rows that take the ninth expert for the eighth: 191 and 199.
- Experts alone, per 512 rows, all cores, with their plan: 506 to 529 us at 512 rows, 379 to 394 at 1,024, 297 to 306 at 2,048.
- Since then: norms beside the products take 9% off a layer alone with its program's start (2,813 to 2,565 us), and a new plan of
  the experts takes 3% off three layers (8,307 to 8,038) with the same bytes.
- With all 8 cores at work and real rows a product takes about 20% longer than on one core or with rows of ones: 135 against
  111 ns for 128 x 128 x 256, BF16. Kernel times from one core alone are too good by that much.

**All 30 layers**, five programs of six and the head, 2,048 rows from the tokens to the first token, real prompts, one chip. Each
run follows the one before, a few seconds in all:

| ms | four runs of 512 | one wide run |
|---|---|---|
| 4,096 reach, first version | 132 | 81.7 |
| 4,096 reach, with the new norms | 132.3 | 76.5 |
| the same with the new plan of the experts | 132.4 | **74.3** |
| 16,384 reach, a prompt of 15,872 tokens, first version | 141.3 | 93.9 |
| the same with the new norms and the new plan | 141.2 | 85.6 |
| both reaches from plowc's own plan, 4,096 and 16,384 | | 73.8 and 82.1 |
| with two steps in the global layers and the MLP's last product beside an exchange | 132.5 and 141.4 | 72.2 and 82.6 |
| a core runs whole experts, in the lab; 71.9 and 82.7 without in the same job | | **60.4** and **70.5** |
| whole experts with 30 passes a core instead of 28; 71.7 and 82.8 without, 60.4 and 70.6 with 28, in turns in one process | | **61.0** and **71.3** |
| the packet that plowc makes of it, with the rows' exchange in order and less to clear; 60.9 and 71.3 for the row above in the same jobs | | **58.9** and **69.4** |

- The H100's line gives 43 ms for 2,048 tokens, so the ratio is 0.72 at 4,096 reach. With four runs of 512 it is 0.33.
- Attention is exact at far positions: layers 10, 11 and 29 over all 15,872 rows of a real prompt, results and caches byte-equal to
  runs of 512 rows. A 4K build as a control differs from block 36 on. What follows attention rounds differently, by 0.6 to 0.8%.
- That rounding can change a token. On this prompt FP32 gives one token 97%; the wide run has another first in the three orders of the
  gate's cases, and 512-row runs give the right one 43, 93 and 94%. All nine needles at 15,872 tokens are found.
- FP32 gate, 46 cases and 1,175 positions, caches written by the wide run and read by the packet's decode, three orders of the cases:
  all pass, as do 512-row runs in the same harness. The new plan changes no byte of it.

  | mean of three orders | top-1 where decisive | KL |
  |---|---|---|
  | 512-row runs | 96.4% | 0.164 |
  | wide, first version | 96.8% | 0.192 |
  | wide, new norms | 97.1% | 0.188 |
  | wide, state of 72.2 ms, one order | 97.3% | 0.178 |

- KL by the length of the prompt, four natural texts each, three orders: 1,024 tokens 0.353 with 512-row runs and 0.467 wide, 4,096
  0.342 and 0.386, 8,192 0.295 and 0.348, 15,872 0.185 and 0.215; vLLM 0.579, 0.346, 0.284, 0.274.
- **No loss against 512-row runs.** 63,583 rows of 70 prompts up to about 3,500 tokens, next-token distribution against FP32, paired:
  a second order of today's form differs by 0.000 (-0.013 to 0.013) in KL and 0.19 points in top-1, the wide form by -0.004 and -0.015
  in two orders, and +0.28 and +0.45 points. So the KL in the table above is the scatter of 1,175 positions.
- **Whole experts** (`runtime/aws/whole_experts.py`): a core runs all hidden features of an expert and not a quarter, so a row's outputs
  are scaled, stored and added once. 28 passes a core, second copies of 48 experts a layer. Layers 10 to 12: 7,959 to 6,789 us, from
  FP32 1.707% and 1.700%. plowc packs it with `--neuron-experts`.

  | against the form without, 63,583 paired rows | limit | order 1 | order 2 |
  |---|---|---|---|
  | KL | +0.03 | +0.011 (-0.007 to 0.030) | -0.002 (-0.023 to 0.018) |
  | top-1, points | -0.5 | -0.14 (-0.47 to 0.18) | -0.25 (-0.60 to 0.10) |

  Within the limits set before, though the loss on the next token is up by 0.02 in both orders, which is probably real. The gate passes
  in three orders: KL 0.164, 0.195 and 0.212, top-1 where decisive 96.6, 96.5 and 95.9%.
- A run with too many pieces for a core leaves choices out and is repeated in runs of 512 rows. On texts that did not shape the
  assignment: 1.5% of the runs with one text, 0.44% with two, none of 900 with four; code alone 3.7, 2.3 and 1.0%, mostly in layer 13.
- **plowc's packet** with 30 passes, its own programs, weights and tables, one order of the prompts, against the form without whole experts:

  | | rows | KL, limit +0.03 | top-1, limit -0.5 points | loss on the next token |
  |---|---|---|---|---|
  | 70 prompts up to about 3,500 tokens | 63,583 | +0.009 (-0.007 to 0.026) | -0.02 (-0.40 to 0.38) | +0.039 (0.004 to 0.085) |
  | 6 long prompts | 19,753 | +0.004 (-0.011 to 0.023) | +0.02 (-0.85 to 0.90) | +0.014 (-0.024 to 0.052) |

  The loss is up in this measurement and in both of the lab's, 0.022 and 0.020, so that is real. No limit was set for it. One prompt brings
  0.018 of the 0.039.
- **Six patterns are not counted**, one token 511 times, two in turns and cycles of 6 to 31 tokens: on them the model amplifies any rounding.
  Top-1 against FP32, 512 rows each, two orders of each form; Hugging Face's own code with BF16 strays as far:

  | | HF BF16 | without whole experts | with |
  |---|---|---|---|
  | two tokens in turns | 40.4% | 40.8 and 39.6 | 36.9 and 37.3 |
  | one token 511 times | 57.8 | 61.1 and 60.4 | 51.4 and 55.1, and 57.8 in plowc's packet |
  | cycle of 6 | 35.2 | 35.2 and 38.9 | 33.2 and 36.5 |
  | cycle of 12 | 98.4 | 96.7 and 97.3 | 96.9 and 97.5 |
  | cycle of 31 | 26.8 | 23.0 and 24.6 | 25.6 and 23.0 |
  | cycle of 16 | 97.9 | 98.2 and 98.4 | 98.4 and 98.0 |

  For one token 511 times no layer stands out: the distance to FP32 climbs in layers 6 to 8 in all forms, Hugging Face's BF16 included.
- **30 passes a core instead of 28**, as no assignment makes 28 enough: in layer 10 random token ids need up to 231 pieces, and eight
  cores hold 224. Runs refused, computed from recorded choices, 1,500 runs each with 1, 2 and 4 texts side by side:

  | | 28 passes | 30 passes |
  |---|---|---|
  | random ids, prompts of 1,024 tokens | 49, 49 and 57% | 0 |
  | random ids, 4,096 tokens | 3, 10 and 16% | 0 |
  | Chinese characters | 15, 27 and 24% | 0 |
  | code | 3.9, 2.7 and 1.5% | 0 |
  | documents | 1.1, 0.3 and 0.2% | 0.33, 0.07 and 0% |
  | conversations | 0 | 0 |

  On the chip none of 1,882 runs with 30 passes refused: random ids, code, documents and 24 unusual kinds of text. With 28 it was 11 to
  15% for random ids in prompts of 4,096 tokens. Two passes more take 0.6 ms a run at 4,096 reach and 0.8 at 16,384, medians of 10 and
  8 rounds by the host's clock.
- The packet with both forms of the experts' weights and 48 kept conversations does not start: 24.8 GiB an HBM stack, of 24. It gets 32.
- **Rejected: dense products at the double rate.** Their rows are then rounded to FP8 too. It saves time and costs accuracy. Limit set
  before the runs, for the 63,583 paired rows against today's wide form: top-1 down by 0.5 points at most, KL up by 0.03 at most.

  | dense products at the double rate | 4,096 reach | 16,384 reach | top-1, two orders | KL, two orders |
  |---|---|---|---|---|
  | none (same job) | 73.9 ms | 85.4 ms | | |
  | MLP | 72.7 | 84.1 | -2.98, -2.63 points | +0.119, +0.110 |
  | MLP, queries, keys and values | 70.8 | 82.7 | -3.75, -3.61 | +0.184, +0.186 |

  The FP32 gate passes both in three orders and does not see the loss. It is plain rounding: in three layers the MLP adds 1.05% in
  quadrature on the chip and 1.03% in ideal arithmetic.
- **Order of accesses, first repair.** The trace check found 156 pairs of accesses to core memory a layer whose order nothing enforces, in all 15
  programs with layers; in the traced runs every pair came in the right order. They came from tiles made anew in the loop over the
  experts' outputs. With one set of tiles none are left: plowc's packet with runs of 256, 512 and 2,048 rows in three reaches passes,
  48 of 48 programs.
- **That check was incomplete, so its verdicts on packets with prefills do not count.** It lost some copies inside a core's memory and
  did not look at HBM. The corrected one reports pairs that nothing enforces in every packet with prefills so far, those served above
  included. In the traced runs all of them came in the right order, so times and answers measured with these packets stand.

  | what is not waited for | where | nearest |
  |---|---|---|
  | all but the last of the copies that read the tile of zeros | 2 and 4 blocks | 0.9 us |
  | the zeros in the experts' store, before sums are written there | 2 and 4 blocks, HBM | 278 us |
  | all but the last of the transposes of the experts' input rows, one tile for all blocks | 2, 4 and 16 blocks | 1.1 us |
  | one cache write that reads a tile | 16 blocks at 4,096 reach | 21 us |

  8c12defb4 cures the first two, the others are in work. 14 of 15 decode and store programs are read and have none.
- **Four single rows, explained.** In 7 runs of a real prompt this packet differs from the one before in four rows, each time the same. It also
  adds the weights of sealed blocks in another order. Each core rounds its sum of the weights to BF16 before it sends it, and in all four
  cases one sum of the row's 64 lies within 1e-7 of the middle of two BF16 values, so it goes up in one packet and down in the other. NumPy
  is nearer to the old one twice and to the new one twice. With the old sum put back, all bytes are those of the packet before.
- **The experts' store is never read too early.** With whole experts every load of the sum waits for all scatters, by the trace of a core of each
  half. With a poisoned store 0 of 2,200 runs of three layers differ, and 999 of 1,000 if the wait is taken out.
- Tensor has two speeds: 0.422 and 0.514 ns a BF16 column, 0.212 and 0.257 at the double rate. A program is fast for its first 10 to
  360 us and slow for about 91% of its product time, in traces of several layers. So a short benchmark flatters a kernel.
- Ten minutes without a pause, real rows: the chip runs above its power limit for about four minutes and then holds it. The 512-row
  run goes from 35.3 to 37.9 ms, three wide layers from 8.8 to 9.8.
- Where a layer's time goes, critical path of cores 0 and 5, 2,048 rows: the experts' passes 770 us, fetching and adding their results
  245 and its exchange 70, dense products about 530, waiting for other exchanges, loads and cache writes 360 to 500, of 2,170 to 2,480 in
  a sliding layer. Tensor is busy 1,530. A layer with global attention takes 3,500, 550 of it products with sealed blocks.
- plowc writes the plan of this run; its five programs give the bytes above. `plowrt` does not run it yet.

### Through plowrt serve

`plowrt serve` on one chip, HTTP, streamed chat requests, greedy, the checkpoint's own template. 32 slots, 16,384-position
caches, the `f2` decode kernels and the prefill packet above. Times at the client, on the same host; 4 requests per
single-request row:

| Case | Prompt tokens | First token ms, p50 / max | Between tokens ms, p50 / p90 |
|---|---|---|---|
| 1 request at a time | 950 | 94 / 94 | 4.0 / 5.5 |
| 1 request at a time | 5,950 | 537 / 538 | 3.9 / 5.5 |
| 1 request at a time | 11,950 | 1,069 / 1,070 | 3.8 / 6.0 |
| 1 request, 200 tokens | 22 | 49 | 3.8 / 4.0 |
| 32 at once, 200 tokens each | 23 to 24 | 309 / 570 | 20.8 / 24.7 |
| 8 at once | 5,950 | 2,733 / 4,347 | 6.7 / 47.8 |

- A fact placed in the middle of the text was answered right in 20 of 20 long prompts. That shows the path works, not how
  good the answers are: see the gate above.
- First-token time is the number of 512-token runs times 44.8 ms. The H100 takes 76.2 ms for 4,096 tokens in one run, 18.6 us
  per token against 87.5 here, so the gap at long prompts is 4.7x and not the 2.3x of a 512-token run.
- A prompt that leaves part of its last run unused gives one answer, whatever else is decoding: 20 of 20 equal behind 12 other
  requests, for prompts of 1,238 and 1,848 tokens. Before the engine pointed unused tiles at the run's own slot there were 11 and
  9 different answers. Prompts that share a run still change each other's rounding.
- The same greedy request can get another answer alone than among 32: "4, 7" alone and "4,7" in 63 of 64 tries together. The
  one-row decode is another program, and prompts that share a prefill run round differently. With the BF16 prefill below, three
  short prompts gave the same answer alone and in 64 of 64 tries together.
- A run holds up decoding for its whole length, which is the 47.8 ms between tokens.
- This packet only returns the most likely token: a request with a temperature above zero, or with none where the checkpoint's
  default is above zero, gets a 400. A packet whose heads sample (`docs/bringup/isa/trn2.md`) was checked over HTTP: 2,400 draws
  at temperature 0.5 follow the squared frequencies of 2,400 at 1.0, `top_k` 1 equals temperature 0, `top_k` and `top_p` are
  never crossed, and a seeded request repeats. The head costs 0.07 to 0.09 ms per step. Nothing is reused between requests.

The same with the BF16 prefill packet (51.2 ms per run), the more accurate one and the one meant for serving:

| Case | Prompt tokens | First token ms, p50 / max | Between tokens ms, p50 / p90 |
|---|---|---|---|
| 1 request at a time | 950 | 109 / 109 | 4.0 / 6.2 |
| 1 request at a time | 5,950 | 613 / 614 | 3.9 / 6.3 |
| 1 request at a time | 11,950 | 1,220 / 1,220 | 4.0 / 6.3 |
| 1 request, 200 tokens | 22 | 53 | 3.9 / 4.1 |
| 32 at once, 200 tokens each | 23 to 24 | 342 / 622 | 20.9 / 24.1 |
| 8 at once | 5,950 | 3,143 / 5,004 | 53.0 / 60.5 |

Two prompts of 1,238 and 1,848 tokens gave one answer in 20 tries behind other requests, but not the answer they give alone.

With `plowc`'s decode of 1 and 32 rows in place of `f2`, and the same BF16 prefill:

| Case | Between tokens ms, p50 / p90 | with `f2` |
|---|---|---|
| 1 request, 200 tokens | 3.4 / 3.6 | 3.9 / 4.1 |
| 32 at once, 200 tokens each | 18.8 / 21.6 | 20.9 / 24.1 |
| 12 streams while 6 prompts of 5,950 tokens arrive | 68.9 / 70.4, p95 72.9 | 71.2 / 72.6, p95 73.2 |

- Facts were found in 12 of 12 long prompts.
- **An answer now depends on what else is being decoded.** Two long prompts behind 12 other requests gave 14 and 11 different
  answers in 20 tries, and one each with `f2`. A step adds its experts up in an order that depends on the whole batch, and near
  ties then fall either way. The same short prompt 64 times together gave one answer for two prompts, and 52 to 12 for the third.

**Text that only repeats itself.** 8 patterns (one word, a list, a table row, a line of code and so on) at 96 to 992 tokens, 12
tokens on, greedy, against FP32. Clearly wrong: another token where FP32 leads by more than 3 nats.

| | same | FP32 itself unsure | clearly wrong |
|---|---|---|---|
| Hugging Face model code, BF16 activations | 39 | 6 | 3 |
| BF16 prefill that refuses rows, `f2` decode | 38 | 6 | 4 |
| FP8 prefill, `f2` decode | 37 | 8 | 3 |
| BF16 prefill, `plowc` decode, 42 of the prompts | 33 | 4 | 5 |

The errors are alike in all of them, and FP32 itself leaves one pattern. So below FP32 this model is unstable on such text, and 48
prompts show no extra fault of these programs. They are too few to rule out a small one.

### With runs of 2,048 rows

plowc's packet with runs of 256, 512 and 2,048 rows, one chip, `plowrt serve`; medians of three repeats on three chips, two for today's packet. Its
wide run is the form of 74 to 76 ms, before whole experts.

First token of a prompt alone on the chip, ms:

| prompt tokens | runs up to 512 rows | with 2,048 |
|---|---:|---:|
| 1,030 | 91 | 88 to 90 |
| 2,030 | 134 | **78** |
| 4,030 | 262 | **150** |
| 9,030 | 593 | **365** |
| 15,032 | 995 | **593** |

Long prompts beside eight running streams. `--pf-stages N` puts a decode step behind every N stages of a wide run:

| | first token, 9,030 tokens | 15,031 tokens | between steps p50 | worst |
|---|---:|---:|---:|---:|
| runs up to 512 rows | 758 | 1,271 | 41 to 42 | 50 |
| wide, run whole | 418 | 673 | 81 to 83 | 89 |
| wide, 1 stage at a time | 565 | 936 | 24 | 46 |
| wide, 2 stages | 492 | 805 | 38 | 42 |

The same with a prompt of 119 to 212 tokens every 120 ms:

| | short prompt, first token p50 / p90 | prompt of 9,000 tokens, p50 | between steps p50 / p99 |
|---|---:|---:|---:|
| runs up to 512 rows | 101 / 121 | 971 | 46 / 49 |
| wide, run whole | 143 / 201 | 441 | 86 / 119 |
| wide, 1 stage at a time | **59 / 70** | 838 | 28 / 46 |
| wide, 2 stages | 77 / 100 | 721 | 36 / 47 |

- One stage at a time is the setting for a packet with wide runs. Rule set before: 1 if it is more than 15 ms better than 2 for the short
  prompts' p90. With runs up to 512 rows alone it makes long prompts 43% slower, so plowrt's default stays 0.
- Tokens and cache bytes with 1 and 2 stages at a time are those of whole runs (`neuron_decode --split`).
- Without the 2,048-row form 36 of 36 answers equal today's packet, with it 28. At the token where the other eight part, FP32 prefers
  today's token in three and the wide run's in five. Only one answer differs in content, and there FP32 gives the wide run's word 0.75 and
  today's 0.15.
- Without a longer queue plowrt refuses requests (429) from 64 at a time on, at 1,024 and at 4,096 tokens in: twice its 32 slots. At 56 at a
  time and 4,096 tokens none is refused, but the first token takes 19 to 20 s at p50 with runs up to 512 rows.
- **Only what was refused runs again.** So far a prompt with a refused run started over at its end, now as soon as plowrt knows, and only the
  blocks of that run take narrow ones. The packet with runs up to 512 rows, random ids, 4,096 tokens in, 32 at a time, six repeats each in
  turns: 10,198 to 10,739 tokens/s, first token 7.1 to 6.5 s at p50, 50 and 58 restarts in 576 prompts.
- **A restart loses nothing.** 64 prompts of about 3,670 random ids with a code in every 512 tokens, 8 at a time: all eight codes of all 64
  come back in order, with 83 restarts before and 199 after, and the same answers. With so many the new rule is about 10% slower, one run
  each, as the rest of a prompt goes wide again and is refused again.
- Prompts alone from 24 clients for five minutes: a chip slows down after about three minutes, by 1.3. With decode between, by at most 1.05.

### Conversations, before prefix reuse

`scripts/bench/agentic_turns.py --open-loop`: made-up conversations that arrive at random, 4 shared system prompts of about 4,000
tokens, 6 turns on average, about 40 tokens out, temperature 0. One chip, `f2` decode, FP8 prefill. Good: first token within
600 ms and at most 70 ms per token.

| New conversations per second | Requests per second | First token ms, p50 / p99 | Per token ms, p50 / p99 | Good | Prompt tokens reused |
|---|---|---|---|---|---|
| 0.08 | 0.34 | 537 / 1,789 | 3.9 / 28 | 66% | 0 |
| 0.15 | 0.54 | 581 / 1,438 | 3.8 / 32 | 51% | 0 |
| 0.25 | 0.92 | 688 / 2,701 | 3.9 / 64 | 39% | 0 |

32, 51 and 87 requests were measured, so the p99 is close to the worst one. Not run on the H100 yet.

With the BF16 prefill packet the first token takes 662 ms at p50 at 0.08 conversations per second (32 requests, 41% good). At
0.25 three of four runs ended in `NRT_EXEC_OOB` (see Prefill above); the one that finished had 939 ms and 17% good over 84
requests. The load asks for a fixed number of output tokens, so the model goes on after its end and sometimes repeats itself.
The same conversations with the replies written down and sent again, one at a time, did not stop the chip: 168 of 168 passed.
Alone, a prompt is always cut into runs at the same positions; packed with others it is not.

**The masked BF16 prefill with `plowc`'s decode, and prompts that start over** (the package meant for serving, one chip each):

| New conversations per second | Runs | Requests | Errors | First token ms, p50 | Good | Per token ms, p99 |
|---|---|---|---|---|---|---|
| 0.08 | 1 | 32 | 0 | 663 | 44% | 29 |
| 0.15 | 1 | 51 | 0 | 684 | 35% | 37 |
| 0.25 | 10 | 857 | 0 | 815 to 962 | 14 to 23% | 66 to 68 |

- No run stopped and no prompt had to start over. The prompt that stopped the chip behind a short one passed 16 of 16 times.
- Eight of the runs at 0.25 started together, with `NEURON_RT_EXEC_TIMEOUT=2`. All servers were ready after about 20 s.
- While 6 prompts of 5,950 tokens arrive, 12 streams get a token every 69.1 / 70.0 / 70.3 ms (p50 / p90 / p95).
- Requests fall into three groups: about 3.4 ms per token alone, 18 ms on the 32-row program, 45 to 60 ms while prompts are read.
  In nine of the runs at 0.25, 28 to 44% were slower than 10 ms per token; in one, 68%. There more requests overlapped: 23 of
  120 had the chip to themselves while they generated, against 36 to 42 in others, and none of those was slow in any run.
- Every step of six more such runs, 517 requests without an error, was logged (`PLOW_TICK_LOG=1`). Steps with more than one row
  never had more than 8, and still paid for 32:

  | Rows in the step | Share of steps | Median ms | with a prefill run, share and median ms |
  |---|---|---|---|
  | 1 | 83 to 86% | 3.2 | 2%, 53.8 |
  | 2 to 8 | 5 to 7% | 18.1 | 7 to 9%, 68.6 |

**The prefill with the new expert block**, same decode, same load. One run of 512 tokens takes 37.4 ms instead of 51.3. Gate: PASS
with top-1 96.8%, trimmed KL 0.104 (vLLM 96.6% and 0.124), but with less room: 184 of 200 resamples pass, against 199 before.

| | prefill before | new expert block |
|---|---|---|
| First token ms, 950 / 5,950 / 11,950 tokens, one at a time | 106 / 612 / 1,232 | 78 / 445 / 886 |
| 12 streams while 6 prompts of 5,950 arrive, p50 / p90 / p95 ms | 69.1 / 70.0 / 70.3 | 55.1 / 57.1 / 57.9 |
| Conversations at 0.25 per second: first token p50 ms | 815 to 962, 10 runs | 559 to 643, 4 runs |
| the same: good | 14 to 23% | 45 to 56% |
| Errors | 0 of 857 | 0 of 359 |
| Repeating text: clearly wrong of 48 | 4 | 6 |

**The next version of the expert block** (q6a), same decode, same load. One run takes 36.7 ms instead of 37.4. Gate: PASS with top-1
97.4%, trimmed KL 0.087, 197 of 200 resamples. The hidden states are as far from FP32 as before, so read this as equal accuracy, not
as better.

**Not for serving yet, neither this prefill nor the one before it.** A plain copy on Trainium2 that is skipped because its address is
out of bounds reports that it is done at once, even while the copy before it still runs (indexed copies do not: none of about 9,000
traced). The compiler lets later work wait only for the last copy, so a buffer can be reused before it has reached the cache: wrong
cache bytes, no error. It happened in one experimental build, and a trace shows it. Both prefills here gave equal bytes in 60 repeats and
from caches full of NaN, and nothing was overwritten early in their traces. In neither is a cache write that the
checker cannot place closer than about 5 us to the reuse of its source. The next build writes the caches with indexed copies, which do
not depend on timing. The times below stand.

Of the two, only q6a goes on. In a test that moves the cut of a 4,231-token prompt, the new expert block before it gave another word than
FP32 in 8 of 16 tries, each time with the cut moved by two blocks; FP32 has that word 1.26 nats behind. q6a was right in all 16. The
cause is not known.

| | new expert block | q6a |
|---|---|---|
| First token ms, 950 / 5,950 / 11,950 tokens, one at a time | 78 / 445 / 886 | 76 / 442 / 880 |
| 12 streams while 6 prompts of 5,950 arrive, p50 / p90 / p95 ms | 55.1 / 57.1 / 57.9 | 54.5 / 56.3 / 58.6 |
| Conversations at 0.25 per second, 4 runs each: first token p50 ms | 559 to 643 | 546 to 547 |
| the same: good | 45 to 56% | 54 to 57% |
| Errors | 0 of 359 | 0 of 360 |
| Repeating text: clearly wrong of 48 | 6 | 5 |

The counter of refused pairs stayed at zero in about 50,800 prefill runs with the new expert block, so at most about 1 run in 17,000
needs a restart (95%). That count was not repeated with q6a, which decides by the same rule.

**Decode for 1, 8, 16 and 32 rows in one package**, on one set of caches (packet version 4), with the first new expert block (q5a). Before,
only 1 and 32 rows were there, and 2 to 8 streams ran at 32:

| | 1 and 32 rows | 1, 8, 16 and 32 rows |
|---|---|---|
| A step of 2 to 8 rows, no prefill beside it, ms | 18.1 | 8.5 |
| A step of 2 to 8 rows beside a prefill run, ms | 54.8 | 45.2 |
| 12 streams, no prompt arriving: between tokens p50 ms | 18.6 | 13.2 |
| 12 streams while 6 prompts of 5,950 arrive, p50 / p90 / p95 ms | 55.1 / 57.1 / 57.9 | 49.7 / 51.4 / 52.0 |
| First token ms, 950 / 5,950 / 11,950 tokens, one at a time | 78 / 445 / 886 | 80 / 446 / 886 |
| Conversations at 0.25 per second, 4 runs each: first token p50 ms | 559 to 643 | 522 |
| the same: good | 45 to 56% | 63% |
| Errors | 0 of 359 | 0 of 364 |
| Repeating text: clearly wrong of 48 | 6 | 3 |

- HBM 10.71 GB per stack for the decode, 0.1 less than before. The expert slots of all nine listed programs were traced: nothing else
  writes into them.
- FP32 gate of this decode: PASS at every row count, top-1 on decisive tokens 96.9% at 1 and 8 rows, 96.0% at 16, 96.7% at 32, mean KL
  0.194 to 0.200 (vLLM 96.6% and 0.202). No step needed the exact program.
- What sharing the caches costs, same prompts and steps, 16K: 1 row 3.43 ms against 3.44 with caches of its own, 8 rows 9.32 against
  9.03 (+3.2%), 16 rows 13.47 against 12.62 (+6.8%), 32 rows 18.88 against 18.92.
- One long prompt gives another ninth word in 8 of 16 tries beside other prompts than alone ("Total" for "Result"); with 1 and 32 rows
  it gave the same one in all tries.

**One chip at a light load.** 0.13 new conversations per second and chip for ten minutes, four chips with conversations of their own,
each kept for itself. Package as in the table above (q6a), no prefix reuse. 1,552 requests, no error, no restart:

| | chip 8 | chip 9 | chip 10 | chip 11 | all |
|---|---|---|---|---|---|
| Requests per second, as drawn | 0.51 | 0.68 | 0.82 | 0.94 | 0.73 |
| First token p50 ms | 439 | 519 | 583 | 692 | 580 |

- First token p90 over all: **1,561 ms**. 53% of the requests stay below 600 ms. Between tokens: 3.4 ms p50, 3.9 ms p90.
- Half of it is waiting. From the prompt lengths (p50 5,562, p90 8,886 tokens) a request that never waits would take 414 ms at p50 and
  671 ms at p90 [estimate: runs times 36.7 ms, plus 10]. 42% of the requests waited more than 100 ms for others.
- So sharing the load over the chips is not enough: at p90 the prompts themselves take too long, and only prefix reuse or a faster
  prefill changes that.

**Prefix reuse on the same conversations.** The four runs of the table above again, seeds 200 to 203, 0.13 new conversations per second
and chip for ten minutes, now with a store of 96 whole-slot copies in HBM (7 GB per stack). All requests, warm-up included, no errors:

| | requests | first token p50 / p90 / p99 ms | within 600 ms | between tokens p50 / p90 ms | prompt tokens reused |
|---|---|---|---|---|---|
| no reuse, q6a prefill | 1,676 | 548 / 1,498 / 2,645 | 54.7% | 3.4 / 7.8 | 0 |
| with reuse, prefill of 37.4 ms a run | 1,702 | 46 / 179 / 451 | 99.5% | 3.4 / 3.5 | 91.0% |
| with reuse, prefill of 51.3 ms a run | 1,701 | 60 / 222 / 580 | 99.2% | 3.4 / 3.5 | 91.0% |

- The programs that save and load a copy were prototypes in these runs, and the decode had rungs of 1 and 32 rows.
- FP32 gate with reuse, on the prefill of 51.3 ms: PASS, top-1 97.1% with and 97.6% without, trimmed KL 0.080 and 0.088; 87% of its
  prompt tokens were reused.
- Made-up conversations with four shared system prompts. Real traffic may share less.
- The same gate with the 1, 8, 16 and 32 row decode, run through the engine and not over HTTP, 41 of 46 cases with reuse, 87% of the
  prompt tokens reused. Why the new expert block is lower in both columns is not known:

  | prefill | top-1, without / with reuse | trimmed KL, without / with | verdict |
  |---|---|---|---|
  | q6a | 97.9% / 97.7% | 0.082 / 0.084 | pass / pass |
  | new expert block | 96.7% / 96.5% | 0.113 / 0.121 | pass / pass |
  | vLLM on an H100 (peer) | 96.6% | 0.124 | |

- More load on one chip, the same decode with the new expert block's prefill, one run each, no errors:

  | new conversations per second | first token p50 / p90 / p99 ms | within 600 ms | between tokens p50 / p90 ms |
  |---|---|---|---|
  | 0.5 | 55 / 172 / 375 | 100% | 3.4 / 10.5 |
  | 0.9 | 59 / 150 / 349 | 99.8% | 10.3 / 16.2 |

- Room for 96 copies takes 6.95 GB of each HBM stack. It changes neither the start-up time nor the host memory.

### How full plowrt keeps the chip

12 streams decode while 6 prompts of 5,950 tokens arrive, same server, `PLOW_TICK_LOG=1`:

| | no prompts arriving | prompts arriving |
|---|---|---|
| Ticks, with a prefill run | 97, 0 | 77, 72 |
| One tick, median ms | 20.4 | 64.4 |
| Between ticks, median ms | 0.35 | 0.37 |
| Between tokens ms, p50 / p90 / p95 | 20.8 / 22.0 / 22.5 | 64.7 / 69.8 / 113 |

- 72 prefill runs of 44.8 ms and 77 decode steps of 20.2 ms are 4.78 s of chip work, and the phase took 4.78 s: the next run is
  always queued before the last one ends. The host queues a prefill run in 2 to 3 ms while the chip works.
- The p95 is not idle time. When a run ends a prompt the host waits for it (109 ms in one call) before it sends out the decode
  step that finished earlier. The following tick is short by the same amount.
- Since then a finished decode step is sent out before the wait for a prompt's first token (`0b946bf5e`). Between tokens while
  prompts arrive, p50 / p90 / p95: 64.7 / 66.5 / 67.1 ms with the FP8 packet, 71.2 / 72.6 / 73.2 with the BF16 one.
- What is left to gain is less work, not less waiting: decode rows that ride in the prefill run instead of their own 20 ms step,
  prompts that reuse a cached prefix, and speculative decoding. The H100 recipe has all three.

### Several chips of one node

One `plowrt serve` per chip, one load client per server, all phases started at the same moment. Same packet and binary in both
columns:

| Per chip | 1 server | each of 8 servers |
|---|---|---|
| 1 stream, between tokens p50 | 3.8 ms | 3.8 ms |
| 5,950 tokens, first token p50 | 539 ms | 536 to 539 ms |
| 32 streams, between tokens p50 / p90 | 20.9 / 24.4 ms | 20.8 to 20.9 / 23.3 to 23.9 ms |
| 32 streams, output tokens per second | 1,399 | 1,405 to 1,413, sum 11,278 |

Chips share neither memory nor links while they serve, and the host had 192 cores at a load near 80 from other work. All 16 at
once has not been run.

**DP 4, 2 and 1 under conversations, separate servers.** Plowc's decode and the prefill with the new expert block. Four servers, all
up the whole time, ready after 20 to 22 s; then 4, 2 and 1 of them under load at once, 0.25 new conversations per second and chip,
each chip with its own:

| | chip 0 | chip 1 | chip 2 | chip 3 |
|---|---|---|---|---|
| DP 4: requests per second | 1.61 | 1.19 | 1.51 | 1.55 |
| DP 4: first token p50 ms | 1,305 | 949 | 2,063 | 1,347 |
| DP 4: good | 20% | 32% | 13% | 19% |
| DP 2: first token p50 ms | 1,406 | 889 | | |
| DP 1: first token p50 ms | 1,407 | | | |
| 32 streams on all four, between tokens p50 ms | 18.8 | 18.8 | 18.8 | 18.8 |

- No errors. A chip is as fast beside three busy ones as alone.
- The same average rate gives one chip 27% more requests than another, and twice its first-token time. Nothing spreads the
  conversations here; `plowrt serve --dp N` has a router that does; on Trainium it refused the flag at this commit.
- These conversations bring 1.2 to 1.6 requests per second to a chip, more than the 0.9 of the tables above.

**DP 4 and DP 8 as one server with one address** (`plowrt serve --dp N`, one process), decode for 1, 8, 16 and 32 rows, q6a prefill
with the 4K form, no prefix reuse, 0.25 new conversations per second and chip, seeds 100 to 103 and 100 to 107. One run each, no error,
no fault, no restart:

| | DP 4, chips 0 to 3 | DP 8, chips 8 to 15 |
|---|---|---|
| ready after s (weights and programs of all ranks) | 31.4 | 34.0 (20.8) |
| requests, per second | 495, 6.2 | 967, 12.1 |
| first token p50 / p90 / p99 ms | 752 / 1,774 / 2,750 | 648 / 1,652 / 3,105 |
| per token p50 / p90 ms | 27.9 / 42.8 | 20.9 / 42.5 |
| good | 38.4% | 46.5% |
| tokens per second, prompts included | 34,900 | 65,800 |
| 32 streams at once over all chips, between tokens p50 ms | 9.2 | 8.9 |
| choosing a rank, p50 | 4 us | 4 us |
| chosen by conversation / prefix / least load, warm-up included | 524 / 11 / 180 | 995 / 24 / 318 |

- Twice the chips carry twice the load, and no chip slows another.
- Chips 4 to 11 are on one CPU socket, 0 to 3 and 12 to 15 on the other. So both runs have four chips to a socket; DP 16 has eight.
- Not comparable with the table above line by line: the packages differ.

**DP 4 with prefix reuse, one address against four servers.** Each rank keeps 96 whole-slot copies, and the router asks the ranks for
them. Chips 4 to 7, decode for 1, 8, 16 and 32 rows, q6a prefill without the 4K form, seeds 100 to 103 at 0.25 new conversations
per second and chip. Three runs of each in turn, each cell with the three values, no error, no fault:

| | `--dp 4`, one address | four servers, a client each |
|---|---|---|
| requests | 559 / 555 / 558 | 562 / 561 / 559 |
| good | 100 / 99.6 / 99.6% | 100 / 100 / 100% |
| first token p50 ms | 52 / 52 / 58 | 52 / 53 / 51 |
| first token p90 ms | 164 / 176 / 164 | 152 / 141 / 145 |
| first token p99 ms | 422 / 454 / 405 | 352 / 331 / 332 |
| per token p50 / p90 ms, worst run | 3.4 / 11.0 | 3.4 / 10.7 |
| first turns that reused nothing, of 131 | 53 / 56 / 47 | 32 / 32 / 32 |

- Without reuse the same conversations on these chips gave 30% good and a first token p50 of 955 ms behind one address, 28% and 976 ms
  on four servers (one run each, prefill of an earlier package).
- Behind one address all 1,799 later turns, warm-up included, found their prefix. No conversation changed its rank.
- The four servers have the better tail because each client brings four system prompts of its own and keeps them on one chip. Behind
  one address the 16 prompts spread. Real traffic is not sorted by server.
- A rank keeps a beginning after the second prompt with it, and until then the router does not know it. So a system prompt comes in
  cold until one chip has had it twice: 2.9 to 3.5 times here, 3.2 in theory for 4 chips, 5.7 for 16. After that, one
  of about 80 first turns was cold. A cold first turn takes 331 ms to the first token, one that reuses 58 to 78 ms (p50).

**DP 16, the whole node, one address.** The same package and the same kind of conversations, seeds 100 to 115 at 0.25 new conversations per
second and chip, one run of two minutes:

| | `--dp 16` |
|---|---|
| requests, errors | 2,009, 0 |
| requests per second | 25.1 |
| tokens per second, prompt and answer | 142,700 |
| good | 100% |
| first token p50 / p90 / p99 ms | 78 / 294 / 408 |
| per token p50 / p90 / p99 ms | 3.4 / 9.7 / 14.5 |
| engines loaded / port open | 24.9 / 42.1 s |
| host memory of the server | 146 GB |
| router, per decision p50 / p99 | 4 / 66 us |

- No fault, no restart, no retry of the router. 32 streams on one chip at once: 8.7 ms per token.
- The chips were not full: 0.5 requests at a time on each. This is no limit of the node.
- 332 of 536 first turns reused nothing, 5.2 per system prompt. 14 of the 64 prompts had not come to a reuse when the run ended.

Start, seconds until all engines are loaded / the port is open, from files in the page cache. Means of three starts for 1, 2 and 4 ranks on
chips 4 to 7; two starts for 8 ranks on chips 4 to 11, which are all on one socket. Only the package for 8 has the copies:

| ranks | weights mapped | weights read |
|---|---|---|
| 1 | 9.1 / 22.0 | 9.6 / 23.2 |
| 2 | 11.4 / 24.6 | 10.3 / 23.2 |
| 4 | 15.4 / 28.7 | 13.2 / 25.5 |
| 8 | 21.6 / 35.8 | 16.9 / 31.2 |

The table above has 20.8 s for 8 mapped ranks with four chips on each socket. So the time grows with the ranks of the process, not with
the chips of a socket.

**Two hours without a stop.** Two chips, made-up conversations of `agentic_turns.py` at 0.5 new ones a second in 12 stretches of ten
minutes: 19,240 requests, no error, no device fault, no restart.

| | over the 12 stretches |
|---|---:|
| answered requests a second | 2.8 to 3.3 |
| first token, p50 | 41 to 45 ms |
| first token, p99 | 160 to 286 ms |
| between tokens, p50 and p99 | 3.4 to 3.9 and 9.1 to 12.1 ms |
| prompt tokens taken from the store | 91 to 92% |

The later stretches are as fast as the first. The process grew from 30.2 to 30.7 GB in the 100 minutes that were logged, in the second
hour still by about 3.5 MB a minute, which is 5 GB a day. The growth is in some 16 malloc arenas; its cause is not proven. A build with
mimalloc and fastokens grows as well, by 75 MB from minute 10 to 29 of the same traffic, so it is neither malloc nor the tokenizer.

## Whole model on one chip

All 30 layers, embedding, head, token exchange and KV writes, 8 cores, prototype kernels driven from a host script
(through `plowrt`: below). These are the first whole-model programs, before the kernels of the tables above. Real prompts of
24 to 1841 tokens, 2,048-position global cache, steps queued back to back, host clock, first launch excluded:

| Rows | Experts split by | ms per step | tokens/s |
|---|---|---|---|
| 1 | chip half | 9.24 | 108 |
| 1 | HBM stack | **3.74** | 267 |
| 32 | chip half | **16.74** | 1910 |
| 32 | HBM stack | 17.68 | 1810 |

Each pair ran in alternation on one chip; the 1-row pair was repeated on a second chip with the same result. The two
stack-split programs run in one process from one copy of the weights, at no measurable cost to switch, so sharing costs
0.9 ms per 32-row step and saves 25 GB per chip.

Left out of these times: positions and write indices were on the device before the clock started, and there is no prefill and
no server. Generating 96 tokens from a cold start averages 4.8 to 6.9 ms per step at 1 row.

Against the FP32 reference with the reference's tokens fed in, top-1 agrees on 382 of 384 tokens at 1 row and 98.9% of 3072
at 32. Hugging Face in BF16 agrees on 98.2% of the same 32-row tokens.

HBM: at most 8.24 GB per stack for the weights and 1.36 for both programs' KV, of 23.5 usable.

One sliding layer at 1 row, traced, microseconds (two exchanges before the second became one all-reduce):

| Phase | Time | HBM floor | Tensor floor |
|---|---|---|---|
| Norms | 16.3 | 0 | 7.3 |
| Attention | 19.3 | 16.3 | 9.1 |
| Router, dense MLP, experts | 35.1 | 32.8 | 20.0 |
| Exchange 1 | 12.8 | 0 | 0 |
| Exchange 2 | 22.0, then 12.8 | 0 | 0 |

The exchanges between cores are the largest gap. At 32 rows the expert loads bind, at 272 GB/s per core against 320 for the
split by half.

The 32-row program is two executables of 15 layers. As one it takes 25.8 ms: between 296000 and 356000 instructions the
compiler switches to a coarser dependency graph.

### From plowc and plowrt

`plowc` emits one packet with a 1-row and a 32-row step over one copy of the weights (`--batch 1,32`), and `plowrt` runs it
with no Python. It loads in 5.2 s. Checked with the `neuron_decode` example from the saved caches of 32 prompts, 96 greedy
tokens each, 2,048-position cache, one chip:

| Run | ms per step, one queued ahead | ms per step, waiting for each |
|---|---|---|
| 1 prompt alone | 3.73 to 3.78 | 4.27 to 4.46 |
| 32 prompts together | **17.63** | 20.07 |

- A step queued ahead gives the same tokens as waiting for each, alone and with all 32 together.
- Prompts that join and leave at different steps get the tokens they get together, 32 of 32: no slot sees another's state.
- Moving every prompt to another slot changes the tokens of 13 of 32 at some point. Which core holds which part of a sum
  depends on the slot; whether that explains all 13 is being checked.
- When prompts come and go around a single one, a queued step changes rung one step later than a waited one, and the two rungs
  round differently. Replayed step by step the tokens are equal.

These are the `f2` kernels. The faster ones of the first tables are not in plowc yet, and there is no prefill. Later
packets also sample.

### vLLM-Neuron, for reference

vLLM-Neuron 0.32 on one chip of the same node, 1024-token prompts, 1 request at a time: 13.1 to 14.1 ms per output token.
It serves the original model with **BF16 weights and BF16 KV**, twice the bytes of FP8, and its figure comes through a
server. It is a reference point, not a like-for-like comparison.

The Gemma 4 support we ran (pull request 306) lists FP8 weights as not implemented and refuses an FP8 KV cache with
prefix caching, so BF16 is the only precision it offers for this model. A later comparison through one client stays FP8
against BF16.

## Where the data sits

HBM is NUMA (docs/bringup/isa/trn2.md, section 1): with the chip busy a core reads its own stack at 300 to 352 GB/s and the
other stack of its half at 108. At 1 row half of the cores were reading routed experts from the other stack. Splitting every
expert over the four stacks, 176 of 704 hidden features each, keeps every read local: five chained sliding layers go from
1134 to 774 us at 1 row, same accuracy.

## KV in host memory

Each chip has a PCIe Gen4 x8 link, shared by pairs of chips: 13.9 GB/s to the device and 14.3 back.

| One sequence | FP8 KV | Park | Restore |
|---|---|---|---|
| 4K | 147 MB | 10.6 ms | 11.1 ms |
| 32K | 440 MB | 31.4 ms | 32.7 ms |
| 128K | 1447 MB | 102 ms | 105 ms |

Restoring slows a decode step on the same chip by under 2%, parking by 12 to 25%. Reading the KV of 128 sequences at 4K from
the host would take 1.35 s per step, so host memory holds only idle sequences.

## Kernels, all 8 cores running

| Kernel | Rows | Time per core | GB/s per core | Share of ceiling |
|---|---|---|---|---|
| Output head + top 8, 32768 x 2816 BF16 | 1 / 128 | 498 / 520 us | 370 / 355 | 105% / 101% |
| FP8 weight stream, BF16 rows | 32 / 128 | | 316 / 255 | 90% / 72% |
| One expert, BF16 rows | 1 / 32 / 128 | 19.4 / 19.5 / 28.8 us | 307 / 305 / 207 | 87% / 87% / 59% |
| One expert, FP8 rows into gate/up | 128 | 21.0 us | 283 | 80% |
| Sliding attention, one head of one sequence, 1152 rows | 2 queries | 2.06 us | 286 | 81% |
| Global attention, one head of one sequence, 4K context | 8 queries | 19.2 us | 219 | 62% |
| Global attention, one head of one sequence, 16K context | 8 queries | 65.1 us | 258 | 73% |

One core alone: router top 8 with renormalised weights 1.4 to 2.6 us; an expert chosen by a run-time id loads within 2% of
a fixed address; a BF16 128 x 128 transpose 120 ns. All-reduce over 8 cores: 10.3 us at 1 row, 28.8 us at 128.
A queued launch costs about 20 us on top of its work.

## One whole sliding layer, real weights

One core, 32 sequences at positions 608 to 639 of a real prompt: norms, RoPE, attention, router, all 128 experts and the
dense MLP. Reference: HF model code in FP32 on the dequantised FP8 checkpoint, itself within 0.9997 cosine of the original
BF16 model's layer outputs. The current token's own key and value are used, but not yet written to the cache.

| Layer | Output cosine | Output RMS error | Same experts, of 8 | Time |
|---|---|---|---|---|
| 0 | 0.99999 | 0.4% | 8.00 | 3.81 ms |
| 1 | 0.99997 | 0.8% | 7.94 | 3.80 ms |
| 2 | 0.99998 | 0.7% | 7.94 | 3.80 ms |
| 3 | 0.99998 | 0.6% | 7.97 | 3.80 ms |
| 4 | 0.99999 | 0.4% | 8.00 | 3.80 ms |

Split over 8 cores (one KV head and 16 experts each, two all-reduces), layer 0 gives the same output at 32 rows and
0.999997 at 1 row, and all cores end with identical values.

Layers 0 to 4 in one program, each fed by the one before, on 8 cores (host clock, launch included):

| Exchange | Rows | 5 layers | Output cosine after layer 4 |
|---|---|---|---|
| none (timing only) | 32 | 2.53 ms | |
| FP32 | 32 | 3.60 ms | 0.99995 |
| BF16 | 32 | 3.04 ms | 0.99995 |
| BF16, second exchange in two parts | 32 | 2.94 ms | 0.99995 |
| FP32 | 1 | 2.41 ms | 0.99999 |
| BF16 in two parts, routed experts only | 1 | 1.18 to 1.26 ms | 0.99999 |

With routed experts one layer alone takes 0.42 ms and each further layer about 0.21 ms. Each half of the chip keeps half
of every expert's hidden features, so the 8 routed experts are 16 pieces, 2 per core. A core reads its own HBM stack at
365 GB/s and the other stack of its half at 200 to 207; the runtime refuses addresses in the other half.

## KV writes and embedding

| Operation | One core | Check |
|---|---|---|
| Append K, V and the V scale, 1 / 32 / 128 rows | 3.3 / 4.4 / 4.9 us | every byte; skipped rows write nothing |
| Turn a full K block into its transposed FP8 form | 3.5 us | exact |
| Embedding rows from a row-major table, 1 / 128 rows | 3.4 / 5.9 us | below 1e-7 |

Steps queued back to back read the rows the previous step wrote. None of this is inside the full layer yet.

## Global layer

Layer 5 with real weights and real KV at 640 tokens, on 8 cores: output cosine 0.99999 at 32 rows, 7.97 of 8 experts the
same, all cores identical. Each KV head's rows are split over 4 cores. Attention and each further whole layer in a chain,
microseconds, all 128 experts read at every row count; contexts above 640 use random KV and were checked against FP64:

| Rows | Whole layer, 640 | Attention, 640 | 4K | 16K | 64K |
|---|---|---|---|---|---|
| 1 | 428 | 71 | 63 | 76 | 130 |
| 8 | 489 | 82 | 105 | 194 | 709 to 757 |
| 32 | 561 to 586 | 139 | 246 | 564 | 4462 |

64K at 8 and 32 rows is slower than its KV bytes explain, and the cause is not known.

Attention scores are at most 32.1 in all 30 layers, because q and k are normalised and their gains are constants. `exp` in
FP32 therefore needs no max. Without it, 5 sliding layers at 32 rows take 2.86 ms instead of 2.90 (mean of 4 chips, both
versions on each chip) with the same accuracy.

## Prefill and mixed steps, sliding layer, 8 cores

| Kernel | 128 rows | 512 rows | 1024 rows |
|---|---|---|---|
| Attention, per 128-token tile and KV head | 7.0 us | 7.0 us | 7.0 us |
| One expert, every row | 21.1 us | 70.7 us | 136.6 us |
| One expert, its own rows gathered, per block of 128 | | 26.5 us | 35.5 us |

Every row through every expert wins at 128 rows; gathering wins from 512. Several prompts share a chunk: changing one
prompt's cache changed no bit of the others. Kernel sums put prefill near 11600, 27000 and 32000 tokens/s per chip at 128,
512 and 1024 rows. That leaves out norms, RoPE, KV quantising, the router and the exchanges; the layer as assembled gives
about 4400 at 128.

Sliding attention after FlashAttention's pipeline, per 128-row tile and KV head, 512-row chunk, real q, k and v. The error is
against FP32 and equals that of the FP8 cache alone (0.031) in both versions:

| | One core | All 8 cores |
|---|---|---|
| The kernel in the assembled prefill layer | 10.05 us | 10.43 us |
| Blocks outside the window skipped, PV behind QK, two tiles per instruction, row sum on Vector | 6.23 us | **6.95 us** |

It is not in the assembled layer yet, where this step is 37 of 1722 us at 512 rows. The experts are about 73%.

Prompt rows added to a 32-row decode step, everything except attention: 32 more rows cost 3% in the experts and 11% in
all; 96 more cost 45%.

## What changed a kernel

| Change | Before | After |
|---|---|---|
| Sliding attention: one softmax instruction covers 4 to 8 sequences (one core) | 4.4 us | 1.9 us |
| Expert at 128 rows: FP8 rows and double-rate gate/up (8 cores) | 28.8 us | 21.0 us |
| GEMM at 32 rows: 3 buffers of 4 tiles instead of 2 of 1 (one core, per weight column) | 2.4 us | 1.1 us |

## Projected decode step, 4K context

Sums of the kernel times above, not a measured step. Norms, RoPE, KV append and embedding are not included.
Batch 1 uses 1K context and assumes each global head's rows are split over 4 cores, which has not been run.

| Part | Batch 1 | Batch 128 |
|---|---|---|
| Experts | 0.58 ms | 10.1 ms |
| Sliding attention KV | 0.05 ms | 6.6 ms |
| Global attention KV | 0.02 ms | 3.1 ms |
| Attention and dense MLP weights | 0.65 ms | 0.8 ms |
| Output head | 0.50 ms | 0.5 ms |
| 61 all-reduces | 0.63 ms | 1.8 ms |
| **Sum** | **2.4 ms** | **22.8 ms** |
| Memory floor | 1.7 ms | 15.9 ms |
