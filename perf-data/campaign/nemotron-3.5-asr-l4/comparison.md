# Nemotron-3.5-ASR-streaming-0.6B on NVIDIA L4 (`sm_89`) — Campaign Comparison (Wave 7: BF16 / Q8_0 / FP8)

Hardware: NVIDIA L4 (`sm_89`, 58 SMs, 48 MiB L2, 23 GiB GDDR6, 72 W TDP, CUDA 13.0, Driver 580.196.07).
Calibrated ceilings (`perf-data/probes/l4_sm89.json`): `261.4 GB/s` HBM read, `230.8 GB/s` copy, `12.19 TF` FP32, `68.8 TF` BF16, `115.5 TOPS` INT8/FP8 sustained (72 W).
Model: `hf:nvidia/nemotron-3.5-asr-streaming-0.6b` (`ea30d66debe3740a08b573244286791d423d6b3e`, exact HF F32 `model.safetensors` for BF16/FP8 and lossless `nemotron-3.5-asr-streaming-0.6b.q8_0.gguf` for Q8_0).

## 0. Precision Parity Summary (1× NVIDIA L4, 72 W TDP)

| Engine / Precision | Weights | Activations | KV Cache | VRAM | 73-clip HTTP WER | Offline HTTP Geomean (`c=1..256`) | Offline `c=256` RTFx | Sub-ms (`p99<1ms`) / Max Live VAD Calls (`silence=700ms`) |
|---|---|---|---|---:|---:|---:|---:|---:|
| Traditional PyTorch/HF BF16 | BF16 | BF16 | BF16 | ~2.6 GiB | 5.31–5.81% | 122.4 RTFx (1.00×) | 169.7 | — |
| Phonon STT (`optimize_3_local`) | BF16/FP16 *(est.)* | BF16/FP16 | BF16/FP16 | — | — | — | — | **— / 200** *(c=65 cliff, p99 128.9 ms)* |
| **Plow Wave 7 Native BF16** (`--ada-bf16 --hf-dir`) | **Native BF16** *(HF F32→BF16)* | **BF16 / FP16** | FP16 | **5.02 GiB** | **5.63%** | **902.3 RTFx (7.37× HF, +6.5% W6)** | **1,304.2** | **1,200 / 1,500** *(p99 0.4 ms @ 1200, 112 ms @ 1500, 0 miss)* |
| **Plow Wave 7 Lossless Q8_0** (`--ada`) | **Original Q8_0** *(lossless planar)* | **Per-Row Q8 / Q8_1 / FP16** | FP16 | **4.66 GiB** | **5.83–5.95%** | **1,044.4 RTFx (8.54× HF, +6.8% W6)** | **1,521.9** | **1,500 / 1,500** *(p99 0.4 ms @ 1500, max 7.1 ms, 0 miss)* |
| **Plow Wave 7 FP8** (`--ada-fp8 --hf-dir`) | **Row-wise FP8 E4M3** | **Per-Row / Blk-128 FP8 / FP16** | FP16 | **4.63 GiB** | **5.63–6.00%** | **1,236.0 RTFx (10.10× HF, +9.0% W6)** | **1,789.0** | **2,000 / 2,000** *(p99 0.3 ms @ 2000, max 4.4 ms, 0 miss)* |

## 1. Calibrated L4 Single-Block Roofline Table (`packet_bench --seq`)

Full subsampling (`packed.sub.*`) and 24-layer Conformer (`chunk.step.*`, `packed.enc.*`, sustained 72 W TDP):

| Program Role | Wave 6 BF16 | **Wave 7 BF16** | Wave 6 Q8_0 | **Wave 7 Q8_0** | Wave 6 FP8 | **Wave 7 FP8** | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| `packed.sub.16.512` (`B=16`) | ~4.45 ms | **1.68 ms** *(2.65×)* | ~4.45 ms | **1.70 ms** *(2.62×)* | ~4.35 ms | **1.62 ms** *(2.69×)* | Full FP16 TC subsampling chain (`Conv0+2 → Conv3 TC → Conv5 DW → Conv6 TC`) |
| `packed.sub.64.512` (`B=64`) | ~17.8 ms | **7.28 ms** *(2.45×)* | ~17.8 ms | **7.30 ms** *(2.44×)* | ~17.4 ms | **7.07 ms** *(2.46×)* | Conv3 1×1 alone 4.7× faster (`128×128 BK=64` swizzled FP16 TC) |
| `chunk.step.1` (`M=8`, 24L) | 7.44 ms | **7.28 ms** *(+2.2%)* | 5.65 ms | **5.70 ms** | 5.00 ms | **4.91 ms** *(+1.8%)* | Fused `OUT_F16` QKV/PW1 + `m32n32` threshold fix |
| `chunk.step.64` (`M=512`, 24L) | 30.60 ms | **29.86 ms** *(+2.5%)* | 25.63 ms | **24.61 ms** *(+4.1%)* | 20.73 ms | **19.30 ms** *(+7.4%)* | 64 concurrent live streams in 19.3 ms |
| `packed.enc.256` (`M=256`, 24L) | 18.29 ms | **17.99 ms** *(+1.7%)* | 14.73 ms | **14.58 ms** *(+1.0%)* | 12.31 ms | **11.82 ms** *(+4.1%)* | Varlen packed Conformer |
| `packed.enc.512` (`M=512`, 24L) | 28.88 ms | **27.92 ms** *(+3.4%)* | 23.80 ms | **22.78 ms** *(+4.5%)* | 18.92 ms | **17.68 ms** *(+7.0%)* | Coalesced `uint4`/`float4` SMEM epilogues |
| `packed.enc.1024` (`M=1024`, 24L) | 47.70 ms | **45.28 ms** *(+5.3%)* | 39.29 ms | **37.01 ms** *(+6.2%)* | 31.59 ms | **28.92 ms** *(+9.2%)* | `OUT_F16` QKV & PW1 (`2×` less HBM traffic) |
| `packed.enc.2048` (`M=2048`, 24L) | 82.50 ms | **76.77 ms** *(+7.5%)* | 68.32 ms | **63.49 ms** *(+7.6%)* | 58.20 ms | **49.34 ms** *(+18.0%)* | Layer 0: FP8 `2102→1796 µs`, Q8 `2610→2345 µs`, BF16 `3241→2913 µs` |
| `packed.enc.4096` (`M=4096`, 24L) | 163.07 ms | **151.91 ms** *(+7.3%)* | 138.76 ms | **124.51 ms** *(+11.4%)* | 118.45 ms | **98.15 ms** *(+20.7%)* | FP8 breaks 100 ms for a full 4096-row 24L wave |

## 2. Offline HTTP Serving (`c=1..256`, 73-Clip LibriSpeech, 256 Reqs/Level, 0 Errors)

Traditional baseline: PyTorch / HuggingFace `nvidia/nemotron-3.5-asr-streaming-0.6b` BF16 dynamic batching on the same NVIDIA L4.

| Conc | Trad HF BF16 RTFx (p50 / p99 ms) | Wave 6 FP8 RTFx (p50 / p99 ms) | **Wave 7 BF16 RTFx (p50 / p99 ms)** | **Wave 7 Q8_0 RTFx (p50 / p99 ms)** | **Wave 7 FP8 RTFx (p50 / p99 ms)** | **W7 FP8 vs W6 / HF** |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 50.0 (117.0 / 450.5) | 461.1 (13.4 / 36.3) | **371.4** (16.5 / 47.1) | **421.5** (15.0 / 41.2) | **474.4** (13.0 / 36.0) | **+2.9% / 9.49×** |
| 4 | 76.4 (310.9 / 736.4) | 778.8 (31.8 / 58.3) | **583.8** (42.1 / 80.0) | **680.1** (37.0 / 68.8) | **808.5** (30.4 / 57.9) | **+3.8% / 10.58×** |
| 16 | 149.4 (613.6 / 1218.8) | 1,269.4 (70.3 / 122.3) | **948.2** (97.2 / 158.5) | **1,112.6** (81.0 / 140.5) | **1,357.8** (68.0 / 111.5) | **+7.0% / 9.09×** |
| 32 | 160.3 (1559.2 / 1819.4) | 1,433.1 (139.0 / 177.7) | **1,129.1** (163.2 / 223.6) | **1,315.5** (142.6 / 185.1) | **1,552.1** (126.6 / 156.6) | **+8.3% / 9.68×** |
| 64 | 159.4 (2641.8 / 3435.3) | 1,508.5 (250.5 / 294.3) | **1,248.1** (299.8 / 370.4) | **1,430.0** (263.2 / 327.7) | **1,734.2** (206.8 / 268.0) | **+15.0% / 10.88×** |
| 128 | 166.0 (4432.5 / 5315.0) | 1,501.5 (355.0 / 1026.4) | **1,288.3** (421.9 / 959.5) | **1,484.4** (361.5 / 989.4) | **1,757.4** (295.8 / 850.7) | **+17.0% / 10.59×** |
| 256 | 169.7 (5425.3 / 9697.7) | 1,574.1 (599.8 / 890.5) | **1,304.2** (860.3 / 1027.1) | **1,521.9** (609.9 / 910.6) | **1,789.0** (482.6 / 763.3) | **+13.7% / 10.54×** |
| **Geomean** | **122.4** | **1,134.1** | **902.3** *(7.37× HF, +6.5% W6)* | **1,044.4** *(8.54× HF, +6.8% W6)* | **1,236.0** *(10.10× HF, +9.0% W6)* | **+9.0% / 10.10×** |
| **WER** | **5.31–5.81%** | 6.13–6.49% | **5.63%** | **5.83–5.95%** | **5.63–6.00%** | — |

## 3. Phonon STT Side-by-Side: Multi-Turn Realtime Calls + AVX2 Silero VAD v5 (`c=1..2,000` on 1 L4)

Protocol: 1× realtime multi-turn calls (`open_min == open_max == target`, `missing_finals == 0`, `errors == 0`) with `silence_ms=700` (exact match to Phonon `optimize_3_local`) and `silence_ms=300` (Plow low-latency default).

### 3a. `silence_ms = 700` vs Phonon STT (`optimize_3_local` on L4)

| Calls | Phonon STT (`optimize_3_local`) `final p50/p90/p99` (`eos p50/p90/p99`) | **Plow W7 BF16** `final p50/p90/p99/max` (`eos p50/p90/p99`) | **Plow W7 Q8_0** `final p50/p90/p99/max` (`eos p50/p90/p99`) | **Plow W7 FP8** `final p50/p90/p99/max` (`eos p50/p90/p99`) |
|---:|---|---|---|---|
| 1 | 1.3 / 1.6 / 1.7 ms *(700.6 / 702.2 / 800.6)* | **0.1 / 0.1 / 0.1 / 0.1 ms** *(201.5 / 401.6 / 401.6)* | **0.1 / 0.1 / 0.1 / 0.1 ms** *(201.0 / 400.8 / 400.8)* | **0.1 / 0.1 / 0.1 / 0.1 ms** *(201.0 / 400.6 / 400.6)* |
| 60 | 0.9 / 4.4 / 10.4 ms *(cliff at c=65: 28.6 / 40.1)* | **0.0 / 0.1 / 0.1 / 0.2 ms** *(201.6 / 600.6 / 601.8)* | **0.0 / 0.1 / 0.1 / 0.1 ms** *(201.6 / 600.2 / 601.8)* | **0.0 / 0.1 / 0.1 / 0.3 ms** *(201.8 / 600.4 / 601.8)* |
| 120 | 2.0 / 46.7 / 62.1 ms *(701.3 / 747.1 / 1301.1)* | **0.0 / 0.1 / 0.1 / 0.3 ms** *(201.7 / 600.5 / 602.1)* | **0.0 / 0.1 / 0.2 / 0.4 ms** *(201.7 / 600.1 / 602.0)* | **0.0 / 0.1 / 0.2 / 0.3 ms** *(201.7 / 600.3 / 602.2)* |
| **200** | **15.4 / 102.8 / 128.9 ms** *(max 150.4; eos 711.6/803.9/1305.3)* | **0.0 / 0.1 / 0.2 / 0.6 ms** *(201.7 / 402.6 / 602.1)* | **0.0 / 0.1 / 0.2 / 2.8 ms** *(201.7 / 403.2 / 602.0)* | **0.0 / 0.1 / 0.3 / 0.4 ms** *(201.8 / 402.7 / 602.2)* |
| 600 | *(3× Phonon max)* | **0.0 / 0.1 / 0.4 / 2.6 ms** *(202.5 / 407.7 / 603.2)* | **0.0 / 0.1 / 0.3 / 2.1 ms** *(202.8 / 407.9 / 604.3)* | **0.0 / 0.1 / 0.4 / 1.3 ms** *(202.4 / 404.6 / 603.2)* |
| 1,000 | *(5× Phonon max)* | **0.0 / 0.1 / 0.3 / 2.3 ms** *(5,266/5,266 finals)* | **0.0 / 0.0 / 0.2 / 2.8 ms** *(5,266/5,266 finals)* | **0.0 / 0.1 / 0.3 / 2.0 ms** *(5,266/5,266 finals)* |
| **1,200** | *(6× Phonon max)* | **0.0 / 0.1 / 0.4 / 4.2 ms** *(6,321/6,321 finals)* | **0.0 / 0.1 / 0.3 / 6.0 ms** *(6,321/6,321 finals)* | **0.0 / 0.1 / 0.4 / 6.7 ms** *(6,321/6,321 finals)* |
| **1,500** | *(7.5× Phonon max)* | **0.0 / 0.1 / 112.0 / 259.7 ms** *(7,900/7,900; 5.03 GiB, 35.4 W)* | **0.0 / 0.1 / 0.4 / 7.1 ms** *(7,900/7,900; 4.67 GiB, 31.3 W)* | **0.0 / 0.1 / 0.4 / 12.6 ms** *(7,900/7,900 finals)* |
| 1,800 | *(9× Phonon max)* | — | — | **0.0 / 0.1 / 0.4 / 7.2 ms** *(9,480/9,480 finals)* |
| **2,000** | *(10× Phonon max)* | — | — | **0.0 / 0.0 / 0.3 / 4.4 ms** *(10,533/10,533; 4.64 GiB, 32.2 W!)* |

### 3b. `silence_ms = 300` (Low-Latency VAD)

| Calls | **Plow W7 BF16** `final p50/p99/max` (`eos p50/p99`) | **Plow W7 Q8_0** `final p50/p99/max` (`eos p50/p99`) | **Plow W7 FP8** `final p50/p99/max` (`eos p50/p99`) |
|---:|---|---|---|
| 200 | **0.0 / 23.3 / 38.0 ms** *(1.7 / 202.5 ms)* | **0.0 / 15.6 / 29.9 ms** *(1.8 / 202.7 ms)* | **0.0 / 15.0 / 25.2 ms** *(1.8 / 202.2 ms)* |
| 600 | **0.0 / 49.7 / 73.5 ms** *(4.1 / 206.3 ms)* | **0.0 / 40.3 / 64.1 ms** *(2.5 / 203.4 ms)* | **0.0 / 28.5 / 44.0 ms** *(2.7 / 204.0 ms)* |
| **1,000** | **0.0 / 69.9 / 129.5 ms** *(6.5 / 220.9 ms, 5,281/5,281)* | **0.0 / 54.7 / 96.5 ms** *(10.0 / 214.4 ms, 5,281/5,281)* | **0.0 / 40.9 / 76.5 ms** *(6.9 / 213.7 ms, 5,281/5,281)* |

## 4. WebSocket Streaming, Bursty `flash_crowd_http`, and Mixed `peak_live256_spike` (0 Errors)

| Workload | Metric | Trad HF BF16 | Wave 6 FP8 | **Wave 7 BF16** | **Wave 7 Q8_0** | **Wave 7 FP8** |
|---|---|---:|---:|---:|---:|---:|
| WS Paced 1× RT `c=64` | Final p50 / p99 (ms) | — | 16.2 / 28.7 | **22.5 / 38.7** | **18.0 / 32.9** | **16.0 / 27.4** |
| WS Paced 1× RT `c=128` | Final p50 / p99 (ms) | — | 18.1 / 51.2 | **25.9 / 84.4** | **21.4 / 60.2** | **17.8 / 47.1** |
| WS Paced 1× RT `c=256` | Final p50 / p99 (ms) | — | 19.7 / 90.3 | **27.5 / 121.3** | **23.3 / 108.2** | **17.7 / 84.7** |
| Bursty `flash_crowd_http` (715 reqs) | RTFx / SLO ≤1500 ms | 184.7 / 5.31% | 565.3 / 100% | **563.9 / 100%** | **564.7 / 100%** | **565.3 / 100%** |
| Bursty `flash_crowd_http` | p50 / p90 / p99 / max (ms) | 11,476 / 16,626 / 17,594 / 17,663 | 71.8 / 555.3 / 732.9 / 777.8 | **130.3 / 738.3 / 908.5 / 956.1** | **97.7 / 560.9 / 733.1 / 798.4** | **67.7 / 415.8 / 597.6 / 622.3** |
| Mixed `peak_live256_spike` (256 WS + 64 HTTP) | WS Final p50 / p99 (ms) | — | — | **32.7 / 281.3** | **26.7 / 178.1** | **22.9 / 134.9** |
| Mixed `peak_live256_spike` (256 WS + 64 HTTP) | HTTP Spike p50 / p99 / SLO | — | — | **286.4 / 531.3 / 100%** | **203.0 / 434.5 / 100%** | **140.9 / 306.9 / 100%** |

## 5. Key Wave 7 Changes (Roofline Push + Zero-Overhead Typed Rust Packet ABI)

1. **Full FP16 Tensor Core Subsampling Chain (`op_speech_ada_q8.cuh`, `op_speech_rnnt_ada.cuh`, `conv2d.rs`)**:
   - Added `PLOW_SPEECH_CONV2D_IN_F16` / `PLOW_SPEECH_CONV2D_OUT_F16`: `Conv0+2` (`__half2` Conv0 + `OUT_F16`) → `Conv3` (`sp_conv2d_1x1_f16io_tc_ada` `128×128 BK=64` swizzled `cp.async` + `ldmatrix.x4`, 4.7× faster) → `Conv5` (`sp_conv2d_dw_nhwc_f16io_ada`) → `Conv6` (`IN_F16 → F32` TC). Total `packed.sub.16.512` drops **2.6–2.7×** (`~4.4 ms → 1.62–1.70 ms`) and cuts subsampling VRAM by 2×.
2. **FP16 Conformer Intermediates & Coalesced SMEM-Staged Epilogues (`op_speech_ada_{q8,fp8,bf16}.cuh`, `op_speech_rnnt_ada.cuh`, `conformer.rs`)**:
   - Added `PLOW_SPEECH_GEMM_PATH_OUT_F16`, `PLOW_SPEECH_ATTN_QKV_F16`, and `PLOW_SPEECH_DWCONV_PW1_F16` halving QKV & PW1 HBM traffic (`2×` smaller activation buffers, `-320–450 MiB` VRAM).
   - Added bank-conflict-free coalesced `uint4`/`float4` SMEM epilogues (`LD=136` halfs / `LD=132` floats, unrolled `mi` with zero stack spills), fast `__fdividef` SiLU, `128×128 NS=2` for FP8 `ROW_SCALE_A=false` (`FFN_dn`), vectorized `float4` `sa_s` + pairwise pipelined `IMMA` for Q8_0, and `Q8_BLK32` on `conv.channel_norm` (recovering Q8_0 WER `6.35% → 5.83–5.95%`).
   - Fixed `m32n32` dispatch threshold (`tiles_64_64 <= (nblk >> 1)`) and tuned `batch.decode.loop` (`(w=8,k=16)` for `p<=8`, `(w=4,k=12)` for `p>8`, `MAX_TOKS=24`).
3. **Interactive `/v1/realtime` Upload Priority Lane (`plowrt/src/asr/serving.rs`, `realtime.rs`)**:
   - Interactive `/v1/realtime` VAD turns preempt bulk HTTP uploads in `pop_next_upload` while honoring `LJF_MAX_WAIT` anti-starvation.
4. **Zero-Overhead Strongly-Typed Rust Packet ABI (`crates/packet/src/typed_abi.rs`, `devgen`, `plowrt`)**:
   - Eliminated all non-test raw index accesses (`d.t[...]`, `d.i[...]`, `d.j[...]`, `d.f[...]`, `state_buf[...]`, `bounds_buf[...]`) across `conformer.rs`, `conv2d.rs`, `rnnt.rs`, `asr_subsampling.rs`, `asr/encdec.rs`, `asr/qwen.rs`, and `plowrt/src/asr/rnnt.rs` using `#[inline(always)]` instruction structs and zero-copy `#[repr(C)]` data views (`SpeechPackedRowBounds`, `SpeechRnntDecodeHeader`, `SpeechRnntDecodeClipState`) locked in `crates/packet/tests/dev_abi.rs`.

## 6. Production Readiness Gate (L4 + Silero VAD v5)

- **Long-Audio (>30 s), Format & Malformed-Input Fuzzing:**
  - VAD-segmented HTTP uploads (`--asr-vad-packet`, up to 10 min / 32 MiB): `66.5 s` WAV (`363 ms`, `182.9 RTFx`), `180.8 s` WAV (`951 ms`, `190.1 RTFx`, `7.97%` WER); without VAD, `35 s` upload preserves `413 PAYLOAD_TOO_LARGE`.
  - Formats & edge cases: `8 kHz` telephony (`200`), `48 kHz` stereo `25 s` `4.80 MB` (`200`), `24-bit` PCM (`200`), `0.15 s` short clip (`200`), `5 s` pure silence (`200`, `""` via VAD short-circuit), `0 B` / truncated header / garbage (`400`), unsupported `4 kHz` (`415`).
- **Domain Robustness WER (73-clip LibriSpeech, 0 errors):**
  - Wave 7 BF16: clean `16 kHz` `5.57%`, low-gain `0.1×` `6.35%`, telephony `8 kHz` `9.65%`, noisy `15 dB` SNR `10.26%`.
  - Wave 7 FP8: clean `16 kHz` `6.00%`, low-gain `0.1×` `6.35%`, telephony `8 kHz` `10.09%`, noisy `15 dB` SNR `10.87%`.
- **180 s Mixed-Traffic Production Soak (`128` live `/v1/realtime` VAD streams + periodic `32`-conc HTTP bursts + `8` 60 s uploads + `8` forced disconnects):**
  - `3,063` WS finals (`0` err), `512` HTTP requests (`0` err, `p50=111.0 ms`, `p99=233.6 ms`), `8/8` 60 s uploads OK.
  - VRAM flat (`4,750 -> 4,752 MiB`), open FDs exact return (`42 -> 162 -> 42`), steady `33–43 W` / `43–49 °C` / `2040 MHz`.
- **Graceful `SIGTERM` Drain (`packet_models_idle` + active HTTP & `/v1/realtime` WS):**
  - `/health` -> `503`, new upload -> `503`, `4/4` in-flight HTTP `200 OK`, `8/8` WS clean close (`1001`), process exit `0` in `53 ms`.
