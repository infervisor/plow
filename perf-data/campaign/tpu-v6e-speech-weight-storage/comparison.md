# Speech inference on one TPU v6e with compressed weights

| Block, shape | Time in µs, BF16 → FP8 storage | Floor in µs | Floor efficiency | Change in time |
|---|---:|---:|---:|---:|
| Qwen3-ASR decoder layer 0, 1 slot | 261.1 → 247.3 | 122.7 → 63.8 | 47.0% → 25.8% | -13.9 µs |
| Qwen3-ASR decoder layer 0, 32 slots | 482.0 → 446.2 | 275.3 → 216.4 | 57.1% → 48.5% | -35.9 µs |
| Cohere encoder layer 0, 438 rows | 208.5 → 209.9 | 98.6 → 80.3 | 47.3% → 38.2% | +1.4 µs |

These paired native launches used 1,024-token decoder state, the same input activations in both arms and a v6e calibration of 854.54 GB/s and 459.45 BF16 TFLOP/s. The floor counts each weight at its stored width and includes the scale tensors. A smaller floor can reduce reported efficiency even as elapsed time falls. The Qwen reference was the BF16 block output widened to FP32. The Cohere reference was independently computed in FP32.

## Sustained HTTP serving

| Model | Concurrent requests | Median latency in ms, baseline → candidate | p99 in ms | SLO goodput in requests/s |
|---|---:|---:|---:|---:|
| Qwen3-ASR-1.7B | 1 | 94.77 → 72.04 | 328.03 → 249.96 | 9.36 → 12.30 |
| Qwen3-ASR-1.7B | 32 | 532.76 → 417.04 | 1317.11 → 1032.78 | 48.57 → 61.94 |
| Cohere Transcribe 2 | 1 | 27.37 → 27.72 | 114.16 → 111.98 | 29.80 → 30.32 |
| Cohere Transcribe 2 | 32 | 248.11 → 233.64 | 582.61 → 554.17 | 109.75 → 115.39 |
| Both ASR models, equal traffic | 32 | 364.46 → 283.44 | 929.89 → 705.21 | 72.53 → 93.04 |
| Both ASR models, equal traffic | 64 | 663.02 → 503.00 | 1199.42 → 934.96 | 76.60 → 97.07 |

Qwen used FP8 decoder matrices and vocabulary projection, with BF16 encoder and activations. Cohere used FP8 encoder projections in a separate experiment. The mixed run paired the recipe-built Qwen decoder with the original BF16 Cohere model. Each cell is the mean of two runs per arm. Single-model cells used 64 requests per repeat and mixed cells used 96. SLO goodput counts completions within two seconds. Random traffic was offered at 75 requests/s. The CSV includes all three arrival patterns.

On 100 held-out English LibriSpeech clips at concurrency 1, 16 and 32, Qwen WER moved from 3.022% to 3.075%. Cohere WER remained 2.397%. Across the recipe-built Qwen mixed uploads all 1,152 requests completed and matched each route’s serial transcript. All 96 paced mixed streaming turns also matched their serial transcripts.

[Qwen3-ASR experimental recipe](../../../scripts/campaign/recipes/qwen3-asr.tpu-v6e.decoder-w8a16.toml) · [Rebuild and serve](../../../docs/runtime/asr.md)
