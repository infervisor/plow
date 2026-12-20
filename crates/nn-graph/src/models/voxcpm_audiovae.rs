//! VoxCPM2 AudioVAE V2 48 kHz decoder → symbolic operator graph, channels-last `[B, T, C]`.
//!
//! Tensor names match `scripts/tts/voxcpm2_prep.py` so egglog fused sites anchor directly onto
//! `devgen::voxcpm_vae`'s `ConvFusions` queries.

use super::config::VoxCpmAudioVaeConfig;
use crate::op::{ActKind, Op, PadMode};
use crate::{DType, Dim, Graph, Nn};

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

pub fn build(cfg: &VoxCpmAudioVaeConfig) -> Graph {
    let mut nn = Nn::new(DType::F32, DType::F32);
    let b = nn.sym("B");
    let t = nn.sym("T");
    let z = nn.input(
        "vae.latent",
        nn.shape([b, t, Dim::stat(cfg.latent_dim)]),
        DType::F32,
    );

    let x = nn.conv1d(
        "in_dw.weight",
        Some("in_dw.bias"),
        z,
        cfg.latent_dim,
        cfg.latent_dim,
        7,
        causal_conv(7, 1, cfg.latent_dim as u32),
    );
    let mut x = nn.conv1d(
        "in_pw.weight",
        Some("in_pw.bias"),
        x,
        cfg.latent_dim,
        cfg.channels,
        1,
        causal_conv(1, 1, 1),
    );

    for (i, blk) in cfg.blocks.iter().enumerate() {
        let p = format!("b{i}");
        nn.begin_block(&p);
        let s = nn.snake(&format!("{p}.snake"), x, blk.cin);
        x = nn.conv1d(
            &format!("{p}.up.weight"),
            Some(&format!("{p}.up.bias")),
            s,
            blk.cin,
            blk.cout,
            i64::from(blk.kernel),
            causal_convt(blk.kernel, blk.stride),
        );
        let g = if cfg.depthwise {
            blk.groups.max(1)
        } else {
            1
        };
        for (r, &dil) in blk.dilations.iter().enumerate() {
            let u = format!("{p}.r{r}");
            let y = nn.snake(&format!("{u}.a0"), x, blk.cout);
            let y = nn.conv1d(
                &format!("{u}.c0.weight"),
                Some(&format!("{u}.c0.bias")),
                y,
                blk.cout,
                blk.cout,
                7,
                causal_conv(7, dil, g),
            );
            let y = nn.snake(&format!("{u}.a1"), y, blk.cout);
            let y = nn.conv1d(
                &format!("{u}.c1.weight"),
                Some(&format!("{u}.c1.bias")),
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

    let out_cin = cfg.blocks.last().map_or(cfg.channels, |blk| blk.cout);
    let y = nn.snake("out.snake", x, out_cin);
    let y = nn.conv1d(
        "out.conv.weight",
        Some("out.conv.bias"),
        y,
        out_cin,
        1,
        7,
        causal_conv(7, 1, 1),
    );
    let pcm = nn.act(ActKind::Tanh, y);
    nn.mark_output(pcm);
    nn.finish()
}
