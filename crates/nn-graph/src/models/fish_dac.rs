//! Fish DAC (`fish_dac`), Qwen3-TTS / Breeze 12Hz (`qwen3_tts_12hz`), and Mimi (`mimi_dac`)
//! audio codec decoders → symbolic operator graph, channels-last `[B, T, C]`.
//!
//! Tensor names match `scripts/tts/{fish_codec,breeze_codec,mimi_decoder}_export.py` so egglog
//! fused sites anchor directly onto `devgen::fish_codec`'s `ConvFusions` queries.

use super::config::FishDacConfig;
use crate::op::{ActKind, Op, PadMode};
use crate::{DType, Dim, Graph, Nn, TensorId};

fn causal_conv(kernel: u32, dilation: u32, groups: u32) -> Op {
    Op::Conv1d {
        stride: 1,
        dilation,
        groups,
        padding: ((kernel - 1) * dilation, 0),
        pad_mode: PadMode::Zero,
    }
}

fn causal_convt(kernel: u32, stride: u32) -> Op {
    Op::ConvTranspose1d {
        stride,
        groups: 1,
        crop: (0, kernel.saturating_sub(stride)),
        output_padding: 0,
    }
}

pub fn build(cfg: &FishDacConfig) -> Graph {
    let mut nn = Nn::new(DType::F32, DType::F32);
    let b = nn.sym("B");
    let t = nn.sym("T");
    let d = &cfg.decoder;
    let in_ch = if d.in_channels > 0 {
        d.in_channels
    } else if cfg.latent_dim > 0 {
        cfg.latent_dim
    } else {
        d.blocks.first().map_or(d.channels, |blk| blk.cin)
    };

    let x_in = nn.input(
        "codec.latent",
        nn.shape([b, t, Dim::stat(in_ch)]),
        DType::F32,
    );
    let mut x = nn.conv1d(
        "dec.in.w",
        Some("dec.in.b"),
        x_in,
        in_ch,
        d.channels,
        i64::from(d.in_kernel),
        causal_conv(d.in_kernel, 1, 1),
    );

    if cfg.is_mimi() {
        for (i, blk) in d.blocks.iter().enumerate() {
            let p = format!("dec.blk{i}");
            nn.begin_block(&p);
            let s = nn.act(ActKind::Elu, x);
            x = nn.conv1d(
                &format!("{p}.up.w"),
                Some(&format!("{p}.up.b")),
                s,
                blk.cin,
                blk.cout,
                i64::from(blk.kernel),
                causal_convt(blk.kernel, blk.stride),
            );
            let half = blk.cout / 2;
            let r_in = nn.act(ActKind::Elu, x);
            let r = nn.conv1d(
                &format!("{p}.ru0.c1.w"),
                Some(&format!("{p}.ru0.c1.b")),
                r_in,
                blk.cout,
                half,
                i64::from(d.res_kernel),
                causal_conv(d.res_kernel, 1, 1),
            );
            let r = nn.act(ActKind::Elu, r);
            let r = nn.conv1d(
                &format!("{p}.ru0.c2.w"),
                Some(&format!("{p}.ru0.c2.b")),
                r,
                half,
                blk.cout,
                1,
                causal_conv(1, 1, 1),
            );
            x = nn.add(x, r);
            nn.end_block();
        }
        let last_c = d.blocks.last().map_or(d.channels, |blk| blk.cout);
        let y = nn.act(ActKind::Elu, x);
        let pcm = nn.conv1d(
            "dec.out.w",
            Some("dec.out.b"),
            y,
            last_c,
            1,
            i64::from(d.out_kernel),
            causal_conv(d.out_kernel, 1, 1),
        );
        nn.mark_output(pcm);
        return nn.finish();
    }

    // Fish DAC & Qwen3-TTS / Breeze 12Hz decoder stack (Snake / SnakeBeta + causal Conv1d/ConvT1d).
    for (i, blk) in d.blocks.iter().enumerate() {
        let p = format!("dec.blk{i}");
        nn.begin_block(&p);
        let s = nn.snake(&format!("{p}.snake"), x, blk.cin);
        x = nn.conv1d(
            &format!("{p}.up.w"),
            Some(&format!("{p}.up.b")),
            s,
            blk.cin,
            blk.cout,
            i64::from(blk.kernel),
            causal_convt(blk.kernel, blk.stride),
        );
        for (j, &dil) in blk.dilations.iter().enumerate() {
            let r = format!("{p}.ru{j}");
            let y: TensorId = nn.snake(&format!("{r}.a1"), x, blk.cout);
            let y = nn.conv1d(
                &format!("{r}.c1.w"),
                Some(&format!("{r}.c1.b")),
                y,
                blk.cout,
                blk.cout,
                7,
                causal_conv(7, dil, 1),
            );
            let y = nn.snake(&format!("{r}.a2"), y, blk.cout);
            let y = nn.conv1d(
                &format!("{r}.c2.w"),
                Some(&format!("{r}.c2.b")),
                y,
                blk.cout,
                blk.cout,
                1,
                causal_conv(1, 1, 1),
            );
            x = nn.add(x, y);
        }
        nn.end_block();
    }
    let last_c = d.blocks.last().map_or(d.channels, |blk| blk.cout);
    let y = nn.snake("dec.out.snake", x, last_c);
    let y = nn.conv1d(
        "dec.out.w",
        Some("dec.out.b"),
        y,
        last_c,
        1,
        i64::from(d.out_kernel),
        causal_conv(d.out_kernel, 1, 1),
    );
    let pcm = nn.act(ActKind::Tanh, y);
    nn.mark_output(pcm);
    nn.finish()
}
