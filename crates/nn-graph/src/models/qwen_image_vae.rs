//! Single-frame encoder and decoder of AutoencoderKLQwenImage.
use super::config::{parse_dtype, QwenImageVaeConfig};
use super::ShapeBucket;
use crate::op::ActKind;
use crate::{Dim, Graph, Nn, TensorId};

#[derive(Clone)]
struct Frame {
    image_only: bool,
    b: Dim,
    h: i64,
    w: i64,
}

impl Frame {
    fn nchw(&self, c: i64) -> [Dim; 4] {
        [
            self.b.clone(),
            Dim::stat(c),
            Dim::stat(self.h),
            Dim::stat(self.w),
        ]
    }

    fn ncthw(&self, c: i64) -> [Dim; 5] {
        let [b, c, h, w] = self.nchw(c);
        [b, c, Dim::stat(1), h, w]
    }
}

fn causal_conv(
    frame: &Frame,
    nn: &mut Nn,
    name: &str,
    x: TensorId,
    cin: i64,
    cout: i64,
    k: u32,
) -> TensorId {
    if frame.image_only {
        let planes = nn.reshape(x, frame.nchw(cin));
        let k64 = i64::from(k);
        let y = nn.conv2d(
            name,
            planes,
            cin,
            cout,
            (k64, k64),
            (1, 1),
            (k / 2, k / 2),
            true,
        );
        return nn.reshape(y, frame.ncthw(cout));
    }
    let x = if k == 1 {
        x
    } else {
        nn.zero_pad(x, 2, k - 1, 0)
    };
    let size = i64::from(k);
    nn.conv3d(
        name,
        x,
        cin,
        cout,
        (size, size, size),
        (1, 1, 1),
        (0, k / 2, k / 2),
        true,
    )
}

fn norm(nn: &mut Nn, name: &str, x: TensorId, c: i64, spatial_rank: usize) -> TensorId {
    let unit = nn.l2_normalize(x, 1, 1e-12);
    let scaled = nn.scale(unit, (c as f32).sqrt());
    let gamma = nn.param(
        &format!("{name}.gamma"),
        std::iter::once(Dim::stat(c)).chain(std::iter::repeat_n(Dim::stat(1), spatial_rank)),
    );
    nn.mul(scaled, gamma)
}

fn residual(frame: &Frame, nn: &mut Nn, name: &str, x: TensorId, cin: i64, cout: i64) -> TensorId {
    nn.begin_block(name);
    let n = norm(nn, &format!("{name}.norm1"), x, cin, 3);
    let h = nn.act(ActKind::Silu, n);
    let h = causal_conv(frame, nn, &format!("{name}.conv1"), h, cin, cout, 3);
    let n = norm(nn, &format!("{name}.norm2"), h, cout, 3);
    let h = nn.act(ActKind::Silu, n);
    let h = causal_conv(frame, nn, &format!("{name}.conv2"), h, cout, cout, 3);
    let skip = if cin == cout {
        x
    } else {
        causal_conv(frame, nn, &format!("{name}.conv_shortcut"), x, cin, cout, 1)
    };
    let y = nn.add(h, skip);
    nn.name_activation(y, format!("{name}.output"));
    nn.end_block();
    y
}

fn middle(nn: &mut Nn, prefix: &str, x: TensorId, c: i64, frame: &Frame) -> TensorId {
    let x = residual(frame, nn, &format!("{prefix}.resnets.0"), x, c, c);
    let name = format!("{prefix}.attentions.0");
    nn.begin_block(&name);
    let planes = nn.reshape(x, frame.nchw(c));
    let n = norm(nn, &format!("{name}.norm"), planes, c, 2);
    let qkv = nn.conv2d(
        &format!("{name}.to_qkv"),
        n,
        c,
        3 * c,
        (1, 1),
        (1, 1),
        (0, 0),
        true,
    );
    let seq = Dim::stat(frame.h * frame.w);
    let qkv = nn.reshape(qkv, [frame.b.clone(), Dim::stat(c * 3), seq.clone()]);
    let qkv = nn.transpose(qkv, vec![0, 2, 1]);
    let heads = [frame.b.clone(), seq.clone(), Dim::stat(1), Dim::stat(c)];
    let [q, k, v] = [0, c, c * 2].map(|s| {
        let t = nn.slice(qkv, 2, s, c);
        nn.reshape(t, heads.clone())
    });
    let context = nn.attention(q, k, v, 1, 1, c as u32, false, None, None);
    let context = nn.reshape(context, [frame.b.clone(), seq, Dim::stat(c)]);
    let context = nn.transpose(context, vec![0, 2, 1]);
    let context = nn.reshape(context, frame.nchw(c));
    let h = nn.conv2d(
        &format!("{name}.proj"),
        context,
        c,
        c,
        (1, 1),
        (1, 1),
        (0, 0),
        true,
    );
    let h = nn.reshape(h, frame.ncthw(c));
    let h = nn.add(x, h);
    nn.name_activation(h, format!("{name}.output"));
    nn.end_block();
    residual(frame, nn, &format!("{prefix}.resnets.1"), h, c, c)
}

fn downsample(nn: &mut Nn, name: &str, x: TensorId, c: i64, frame: &mut Frame) -> TensorId {
    nn.begin_block(name);
    let x = nn.reshape(x, frame.nchw(c));
    let x = nn.zero_pad(x, 2, 0, 1);
    let x = nn.zero_pad(x, 3, 0, 1);
    let x = nn.conv2d(
        &format!("{name}.resample.1"),
        x,
        c,
        c,
        (3, 3),
        (2, 2),
        (0, 0),
        true,
    );
    frame.h /= 2;
    frame.w /= 2;
    let x = nn.reshape(x, frame.ncthw(c));
    nn.name_activation(x, format!("{name}.output"));
    nn.end_block();
    x
}

fn upsample(
    nn: &mut Nn,
    name: &str,
    x: TensorId,
    c: i64,
    out_c: i64,
    frame: &mut Frame,
) -> TensorId {
    nn.begin_block(name);
    let [b, ch, h, w] = frame.nchw(c);
    let x = nn.reshape(
        x,
        [
            b.clone(),
            ch.clone(),
            h.clone(),
            Dim::stat(1),
            w.clone(),
            Dim::stat(1),
        ],
    );
    let x = nn.broadcast(
        x,
        [
            b.clone(),
            ch.clone(),
            h.clone(),
            Dim::stat(1),
            w.clone(),
            Dim::stat(2),
        ],
    );
    let x = nn.broadcast(x, [b, ch, h, Dim::stat(2), w, Dim::stat(2)]);
    frame.h *= 2;
    frame.w *= 2;
    let x = nn.reshape(x, frame.nchw(c));
    let x = nn.conv2d(
        &format!("{name}.resample.1"),
        x,
        c,
        out_c,
        (3, 3),
        (1, 1),
        (1, 1),
        true,
    );
    let x = nn.reshape(x, frame.ncthw(out_c));
    nn.name_activation(x, format!("{name}.output"));
    nn.end_block();
    x
}

// The publisher folds temporal padding into the residual shortcut even for one still frame.
fn down_shortcut(
    nn: &mut Nn,
    x: TensorId,
    cin: i64,
    cout: i64,
    f: &Frame,
    spatial: bool,
    temporal: bool,
) -> TensorId {
    let side = if spatial { 2 } else { 1 };
    let time = if temporal { 2 } else { 1 };
    let ratio = cout / cin;
    let group = time * side * side / ratio;
    let h = f.h / side;
    let w = f.w / side;
    let x = nn.reshape(
        x,
        [
            f.b.clone(),
            Dim::stat(cin),
            Dim::stat(h),
            Dim::stat(side),
            Dim::stat(w),
            Dim::stat(side),
        ],
    );
    let plane = [f.b.clone(), Dim::stat(cin), Dim::stat(1), Dim::stat(h * w)];
    let mut channels = Vec::new();
    for ch in 0..ratio {
        let mut members = Vec::new();
        for offset in 0..group {
            let j = ch * group + offset;
            let active = j / (side * side) == time - 1;
            let row = nn.slice(x, 3, j / side % side, 1);
            let value = nn.slice(row, 5, j % side, 1);
            let value = nn.reshape(value, plane.clone());
            members.push(if active { value } else { nn.scale(value, 0.) });
        }
        channels.push(if members.len() == 1 {
            members[0]
        } else {
            let members = nn.concat(2, members);
            nn.reduce(members, crate::op::ReduceKind::Mean, 2, true)
        });
    }
    let y = if channels.len() == 1 {
        channels[0]
    } else {
        nn.concat(2, channels)
    };
    nn.reshape(
        y,
        [
            f.b.clone(),
            Dim::stat(cout),
            Dim::stat(1),
            Dim::stat(h),
            Dim::stat(w),
        ],
    )
}

fn up_shortcut(
    nn: &mut Nn,
    x: TensorId,
    cin: i64,
    cout: i64,
    f: &Frame,
    temporal: bool,
) -> TensorId {
    let time = if temporal { 2 } else { 1 };
    let ratio = cin / cout;
    let repeats = 4 * time / ratio;
    let x = nn.reshape(
        x,
        [
            f.b.clone(),
            Dim::stat(cout),
            Dim::stat(ratio),
            Dim::stat(f.h),
            Dim::stat(f.w),
        ],
    );
    let mut lines = Vec::new();
    for dy in 0..2 {
        // In the supported layouts both horizontal neighbors select the same source channel.
        let channel = ((time - 1) * 4 + dy * 2) / repeats;
        let y = nn.slice(x, 2, channel, 1);
        let shape = |copies| {
            [
                f.b.clone(),
                Dim::stat(cout),
                Dim::stat(f.h),
                Dim::stat(1),
                Dim::stat(f.w),
                Dim::stat(copies),
            ]
        };
        let y = nn.reshape(y, shape(1));
        lines.push(nn.broadcast(y, shape(2)));
    }
    let y = nn.concat(3, lines);
    nn.reshape(
        y,
        [
            f.b.clone(),
            Dim::stat(cout),
            Dim::stat(1),
            Dim::stat(f.h * 2),
            Dim::stat(f.w * 2),
        ],
    )
}

pub fn build(cfg: &QwenImageVaeConfig, bucket: &ShapeBucket) -> Graph {
    let dt = parse_dtype(cfg.torch_dtype.as_deref());
    let mut nn = Nn::new(dt, dt);
    let mut frame = Frame {
        image_only: cfg.image_only,
        b: nn.sym("B"),
        h: bucket.image_height,
        w: bucket.image_width,
    };
    let pixel = nn.input("pixel_values", nn.shape(frame.ncthw(cfg.in_channels)), dt);
    nn.begin_block("encoder.conv_in");
    let mut c = cfg.base_dim;
    let mut x = causal_conv(
        &frame,
        &mut nn,
        "encoder.conv_in",
        pixel,
        cfg.in_channels,
        c,
        3,
    );
    nn.name_activation(x, "encoder.conv_in.output");
    nn.end_block();
    let mut index = 0;
    for (i, cout) in cfg.stage_dims().into_iter().enumerate() {
        let start = x;
        let cin = c;
        let before = frame.clone();
        let name = format!("encoder.down_blocks.{i}");
        for r in 0..cfg.num_res_blocks {
            let label = if cfg.image_only {
                format!("{name}.resnets.{r}")
            } else {
                format!("encoder.down_blocks.{index}")
            };
            x = residual(&frame, &mut nn, &label, x, c, cout);
            c = cout;
            index += 1;
        }
        let spatial = i + 1 < cfg.dim_mult.len();
        if spatial {
            let label = if cfg.image_only {
                format!("{name}.downsampler")
            } else {
                format!("encoder.down_blocks.{index}")
            };
            x = downsample(&mut nn, &label, x, c, &mut frame);
            index += 1;
        }
        if cfg.image_only {
            nn.begin_block(&format!("{name}.shortcut"));
            let shortcut = down_shortcut(
                &mut nn,
                start,
                cin,
                c,
                &before,
                spatial,
                spatial && cfg.temperal_downsample[i],
            );
            x = nn.add(x, shortcut);
            nn.name_activation(x, format!("{name}.output"));
            nn.end_block();
        }
    }
    x = middle(&mut nn, "encoder.mid_block", x, c, &frame);
    nn.begin_block("encoder.output");
    x = norm(&mut nn, "encoder.norm_out", x, c, 3);
    x = nn.act(ActKind::Silu, x);
    x = causal_conv(&frame, &mut nn, "encoder.conv_out", x, c, 2 * cfg.z_dim, 3);
    x = causal_conv(
        &frame,
        &mut nn,
        "quant_conv",
        x,
        2 * cfg.z_dim,
        2 * cfg.z_dim,
        1,
    );
    nn.name_activation(x, "moments");
    nn.mark_output(x);
    nn.finish()
}

pub fn decoder(cfg: &QwenImageVaeConfig, bucket: &ShapeBucket) -> Graph {
    let dt = parse_dtype(cfg.torch_dtype.as_deref());
    let mut nn = Nn::new(dt, dt);
    let factor = cfg.spatial_downsample();
    let mut frame = Frame {
        image_only: cfg.image_only,
        b: nn.sym("B"),
        h: bucket.image_height / factor,
        w: bucket.image_width / factor,
    };
    let latent = nn.input("latents", nn.shape(frame.ncthw(cfg.z_dim)), dt);
    let base = cfg.decoder_base_dim.unwrap_or(cfg.base_dim);
    let dims: Vec<_> = cfg.dim_mult.iter().map(|&m| m * base).collect();
    let mut c = *dims.last().expect("validated VAE dimensions");
    nn.begin_block("decoder.conv_in");
    let x = causal_conv(
        &frame,
        &mut nn,
        "post_quant_conv",
        latent,
        cfg.z_dim,
        cfg.z_dim,
        1,
    );
    let x = causal_conv(&frame, &mut nn, "decoder.conv_in", x, cfg.z_dim, c, 3);
    nn.name_activation(x, "decoder.conv_in.output");
    nn.end_block();
    let mut x = middle(&mut nn, "decoder.mid_block", x, c, &frame);
    for (i, &cout) in dims.iter().rev().enumerate() {
        let start = x;
        let cin = c;
        let before = frame.clone();
        for r in 0..=cfg.num_res_blocks {
            x = residual(
                &frame,
                &mut nn,
                &format!("decoder.up_blocks.{i}.resnets.{r}"),
                x,
                c,
                cout,
            );
            c = cout;
        }
        if i + 1 < dims.len() {
            let name = format!("decoder.up_blocks.{i}");
            let (suffix, next) = if cfg.image_only {
                ("upsampler", c)
            } else {
                ("upsamplers.0", c / 2)
            };
            x = upsample(&mut nn, &format!("{name}.{suffix}"), x, c, next, &mut frame);
            c = next;
            if cfg.image_only {
                nn.begin_block(&format!("{name}.shortcut"));
                let shortcut = up_shortcut(
                    &mut nn,
                    start,
                    cin,
                    c,
                    &before,
                    cfg.temperal_downsample[dims.len() - 2 - i],
                );
                x = nn.add(x, shortcut);
                nn.name_activation(x, format!("{name}.output"));
                nn.end_block();
            }
        }
    }
    nn.begin_block("decoder.output");
    x = norm(&mut nn, "decoder.norm_out", x, c, 3);
    x = nn.act(ActKind::Silu, x);
    x = causal_conv(
        &frame,
        &mut nn,
        "decoder.conv_out",
        x,
        c,
        cfg.out_channels,
        3,
    );
    x = nn.clamp(x, -1.0, 1.0);
    nn.name_activation(x, "sample");
    nn.mark_output(x);
    nn.finish()
}
