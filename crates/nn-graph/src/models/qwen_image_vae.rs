//! Single-frame encoder and decoder of AutoencoderKLQwenImage.
use super::config::{parse_dtype, QwenImageVaeConfig};
use super::ShapeBucket;
use crate::op::ActKind;
use crate::{Dim, Graph, Nn, TensorId};

struct Frame {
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

fn causal_conv(nn: &mut Nn, name: &str, x: TensorId, cin: i64, cout: i64, k: u32) -> TensorId {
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

fn residual(nn: &mut Nn, name: &str, x: TensorId, cin: i64, cout: i64) -> TensorId {
    nn.begin_block(name);
    let n = norm(nn, &format!("{name}.norm1"), x, cin, 3);
    let h = nn.act(ActKind::Silu, n);
    let h = causal_conv(nn, &format!("{name}.conv1"), h, cin, cout, 3);
    let n = norm(nn, &format!("{name}.norm2"), h, cout, 3);
    let h = nn.act(ActKind::Silu, n);
    let h = causal_conv(nn, &format!("{name}.conv2"), h, cout, cout, 3);
    let skip = if cin == cout {
        x
    } else {
        causal_conv(nn, &format!("{name}.conv_shortcut"), x, cin, cout, 1)
    };
    let y = nn.add(h, skip);
    nn.name_activation(y, format!("{name}.output"));
    nn.end_block();
    y
}

fn middle(nn: &mut Nn, prefix: &str, x: TensorId, c: i64, frame: &Frame) -> TensorId {
    let x = residual(nn, &format!("{prefix}.resnets.0"), x, c, c);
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
    residual(nn, &format!("{prefix}.resnets.1"), h, c, c)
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

fn upsample(nn: &mut Nn, name: &str, x: TensorId, c: i64, frame: &mut Frame) -> TensorId {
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
        c / 2,
        (3, 3),
        (1, 1),
        (1, 1),
        true,
    );
    let x = nn.reshape(x, frame.ncthw(c / 2));
    nn.name_activation(x, format!("{name}.output"));
    nn.end_block();
    x
}

pub fn build(cfg: &QwenImageVaeConfig, bucket: &ShapeBucket) -> Graph {
    let dt = parse_dtype(cfg.torch_dtype.as_deref());
    let mut nn = Nn::new(dt, dt);
    let mut frame = Frame {
        b: nn.sym("B"),
        h: bucket.image_height,
        w: bucket.image_width,
    };
    let pixel = nn.input("pixel_values", nn.shape(frame.ncthw(3)), dt);
    nn.begin_block("encoder.conv_in");
    let mut c = cfg.base_dim;
    let mut x = causal_conv(&mut nn, "encoder.conv_in", pixel, 3, c, 3);
    nn.name_activation(x, "encoder.conv_in.output");
    nn.end_block();
    let mut index = 0;
    for (i, cout) in cfg.stage_dims().into_iter().enumerate() {
        for _ in 0..cfg.num_res_blocks {
            x = residual(&mut nn, &format!("encoder.down_blocks.{index}"), x, c, cout);
            c = cout;
            index += 1;
        }
        if i + 1 < cfg.dim_mult.len() {
            x = downsample(
                &mut nn,
                &format!("encoder.down_blocks.{index}"),
                x,
                c,
                &mut frame,
            );
            index += 1;
        }
    }
    x = middle(&mut nn, "encoder.mid_block", x, c, &frame);
    nn.begin_block("encoder.output");
    x = norm(&mut nn, "encoder.norm_out", x, c, 3);
    x = nn.act(ActKind::Silu, x);
    x = causal_conv(&mut nn, "encoder.conv_out", x, c, 2 * cfg.z_dim, 3);
    x = causal_conv(&mut nn, "quant_conv", x, 2 * cfg.z_dim, 2 * cfg.z_dim, 1);
    nn.name_activation(x, "moments");
    nn.mark_output(x);
    nn.finish()
}

pub fn decoder(cfg: &QwenImageVaeConfig, bucket: &ShapeBucket) -> Graph {
    let dt = parse_dtype(cfg.torch_dtype.as_deref());
    let mut nn = Nn::new(dt, dt);
    let factor = cfg.spatial_downsample();
    let mut frame = Frame {
        b: nn.sym("B"),
        h: bucket.image_height / factor,
        w: bucket.image_width / factor,
    };
    let latent = nn.input("latents", nn.shape(frame.ncthw(cfg.z_dim)), dt);
    let dims = cfg.stage_dims();
    let mut c = *dims.last().expect("validated VAE dimensions");
    nn.begin_block("decoder.conv_in");
    let x = causal_conv(&mut nn, "post_quant_conv", latent, cfg.z_dim, cfg.z_dim, 1);
    let x = causal_conv(&mut nn, "decoder.conv_in", x, cfg.z_dim, c, 3);
    nn.name_activation(x, "decoder.conv_in.output");
    nn.end_block();
    let mut x = middle(&mut nn, "decoder.mid_block", x, c, &frame);
    for (i, &cout) in dims.iter().rev().enumerate() {
        for r in 0..=cfg.num_res_blocks {
            x = residual(
                &mut nn,
                &format!("decoder.up_blocks.{i}.resnets.{r}"),
                x,
                c,
                cout,
            );
            c = cout;
        }
        if i + 1 < dims.len() {
            x = upsample(
                &mut nn,
                &format!("decoder.up_blocks.{i}.upsamplers.0"),
                x,
                c,
                &mut frame,
            );
            c /= 2;
        }
    }
    nn.begin_block("decoder.output");
    x = norm(&mut nn, "decoder.norm_out", x, c, 3);
    x = nn.act(ActKind::Silu, x);
    x = causal_conv(&mut nn, "decoder.conv_out", x, c, 3, 3);
    x = nn.clamp(x, -1.0, 1.0);
    nn.name_activation(x, "sample");
    nn.mark_output(x);
    nn.finish()
}
