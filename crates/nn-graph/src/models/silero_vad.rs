//! Silero VAD v5 16 kHz encoder + projection → symbolic operator graph, channels-last `[B, T, C]`.
//!
//! Weight names match `scripts/asr/silero_export.py` (`devgen::vad`), exercising egglog's
//! `FusedConv1dAct` rewrites across the 4-stage strided Conv1d encoder.

use super::config::SileroVadConfig;
use crate::op::{ActKind, Op, PadMode};
use crate::{DType, Dim, Graph, Nn};

pub fn build(_cfg: &SileroVadConfig) -> Graph {
    let mut nn = Nn::new(DType::F32, DType::F32);
    let b = nn.sym("B");
    // Silero VAD v5 fixed 16 kHz STFT window: (576 + 64 - 256) / 128 + 1 = 4 rows -> 4 -> 2 -> 1 -> 1.
    let mut x = nn.input(
        "vad.mag",
        nn.shape([b, Dim::stat(4), Dim::stat(129)]),
        DType::F32,
    );

    // 4-stage Conv1d + ReLU encoder: 129 -> 128 (s=1), 128 -> 64 (s=2), 64 -> 64 (s=2), 64 -> 128 (s=1).
    let stages: [(i64, i64, u32); 4] = [(129, 128, 1), (128, 64, 2), (64, 64, 2), (64, 128, 1)];
    for (i, (cin, cout, stride)) in stages.into_iter().enumerate() {
        let p = format!("vad.encoder.{i}");
        nn.begin_block(&p);
        let c = nn.conv1d(
            &format!("{p}.weight"),
            Some(&format!("{p}.bias")),
            x,
            cin,
            cout,
            3,
            Op::Conv1d {
                stride,
                dilation: 1,
                groups: 1,
                padding: if stride == 2 { (1, 0) } else { (1, 1) },
                pad_mode: PadMode::Zero,
            },
        );
        x = nn.act(ActKind::Relu, c);
        nn.end_block();
    }

    let h = nn.act(ActKind::Relu, x);
    let logit = nn.linear("vad.out", h, 128, 1, true);
    let prob = nn.act(ActKind::Sigmoid, logit);
    nn.mark_output(prob);
    nn.finish()
}
