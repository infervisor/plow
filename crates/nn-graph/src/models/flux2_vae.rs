//! The Flux2 AutoencoderKL used by the Flux3 pipeline.
use super::{config::ConfigError, ShapeBucket};
use crate::{op::ActKind, DType, Dim, Graph, Nn, TensorId};

#[derive(Debug, Clone, serde::Deserialize)]
pub struct Config {
    pub block_out_channels: Vec<i64>,
    pub decoder_block_out_channels: Option<Vec<i64>>,
    pub layers_per_block: usize,
    pub norm_num_groups: i64,
    pub latent_channels: i64,
    pub in_channels: i64,
    pub out_channels: i64,
    pub use_quant_conv: bool,
    pub use_post_quant_conv: bool,
    pub mid_block_add_attention: bool,
    pub down_block_types: Vec<String>,
    pub up_block_types: Vec<String>,
    pub act_fn: String,
}

impl Config {
    pub fn spatial_factor(&self) -> Result<i64, ConfigError> {
        let n = self.block_out_channels.len();
        let decoder = self
            .decoder_block_out_channels
            .as_ref()
            .unwrap_or(&self.block_out_channels);
        if n == 0
            || n > 16
            || decoder.len() != n
            || self.norm_num_groups <= 0
            || self.layers_per_block == 0
            || self.latent_channels <= 0
            || self.in_channels <= 0
            || self.out_channels <= 0
            || self.act_fn != "silu"
            || self
                .block_out_channels
                .iter()
                .chain(decoder)
                .any(|&c| c <= 0 || c % self.norm_num_groups != 0)
            || self.down_block_types.len() != n
            || self.up_block_types.len() != n
            || self
                .down_block_types
                .iter()
                .any(|s| s != "DownEncoderBlock2D")
            || self.up_block_types.iter().any(|s| s != "UpDecoderBlock2D")
        {
            return Err(ConfigError::Unsupported(
                "unsupported Flux2 autoencoder layout".into(),
            ));
        }
        Ok(1 << (n - 1))
    }
}

struct Spatial {
    batch: Dim,
    h: i64,
    w: i64,
    groups: i64,
}
impl Spatial {
    fn shape(&self, c: i64) -> [Dim; 4] {
        [
            self.batch.clone(),
            Dim::stat(c),
            Dim::stat(self.h),
            Dim::stat(self.w),
        ]
    }

    fn norm(&self, nn: &mut Nn, name: &str, x: TensorId, c: i64) -> TensorId {
        let x = nn.reshape(
            x,
            [
                self.batch.clone(),
                Dim::stat(self.groups),
                Dim::stat(c / self.groups * self.h * self.w),
            ],
        );
        let x = nn.layernorm_weightless(x, 1e-6);
        let x = nn.reshape(
            x,
            [self.batch.clone(), Dim::stat(c), Dim::stat(self.h * self.w)],
        );
        let mut affine = |suffix: &str| {
            let t = nn.param(&format!("{name}.{suffix}"), [Dim::stat(c)]);
            nn.reshape(t, [Dim::stat(1), Dim::stat(c), Dim::stat(1)])
        };
        let weight = affine("weight");
        let bias = affine("bias");
        let x = nn.mul(x, weight);
        let x = nn.add(x, bias);
        nn.reshape(x, self.shape(c))
    }

    fn resnet(&self, nn: &mut Nn, p: &str, x: TensorId, cin: i64, cout: i64) -> TensorId {
        nn.begin_block(p);
        let h = self.norm(nn, &format!("{p}.norm1"), x, cin);
        let h = nn.act(ActKind::Silu, h);
        let h = conv(nn, &format!("{p}.conv1"), h, cin, cout, 3);
        let h = self.norm(nn, &format!("{p}.norm2"), h, cout);
        let h = nn.act(ActKind::Silu, h);
        let h = conv(nn, &format!("{p}.conv2"), h, cout, cout, 3);
        let skip = if cin == cout {
            x
        } else {
            conv(nn, &format!("{p}.conv_shortcut"), x, cin, cout, 1)
        };
        let y = nn.add(h, skip);
        nn.name_activation(y, format!("{p}.output"));
        nn.end_block();
        y
    }

    fn middle(&self, nn: &mut Nn, p: &str, x: TensorId, c: i64, attention: bool) -> TensorId {
        let mut x = self.resnet(nn, &format!("{p}.resnets.0"), x, c, c);
        if attention {
            let name = format!("{p}.attentions.0");
            nn.begin_block(&name);
            let y = self.norm(nn, &format!("{name}.group_norm"), x, c);
            let rows = Dim::stat(self.h * self.w);
            let y = nn.reshape(y, [self.batch.clone(), Dim::stat(c), rows.clone()]);
            let y = nn.transpose(y, vec![0, 2, 1]);
            let [q, k, v] = ["to_q", "to_k", "to_v"].map(|proj| {
                let a = nn.linear(&format!("{name}.{proj}"), y, c, c, true);
                nn.reshape(
                    a,
                    [self.batch.clone(), rows.clone(), Dim::stat(1), Dim::stat(c)],
                )
            });
            let a = nn.attention(q, k, v, 1, 1, c as u32, false, None, None);
            let a = nn.reshape(a, [self.batch.clone(), rows, Dim::stat(c)]);
            let a = nn.linear(&format!("{name}.to_out.0"), a, c, c, true);
            let a = nn.transpose(a, vec![0, 2, 1]);
            let a = nn.reshape(a, self.shape(c));
            x = nn.add(a, x);
            nn.name_activation(x, format!("{name}.output"));
            nn.end_block();
        }
        self.resnet(nn, &format!("{p}.resnets.1"), x, c, c)
    }
}
fn conv(nn: &mut Nn, p: &str, x: TensorId, cin: i64, cout: i64, k: i64) -> TensorId {
    nn.conv2d(
        p,
        x,
        cin,
        cout,
        (k, k),
        (1, 1),
        ((k / 2) as u32, (k / 2) as u32),
        true,
    )
}

pub fn build(c: &Config, bucket: &ShapeBucket, decode: bool) -> Graph {
    let mut nn = Nn::new(DType::BF16, DType::BF16);
    let factor = if decode {
        1 << (c.block_out_channels.len() - 1)
    } else {
        1
    };
    let mut f = Spatial {
        batch: nn.sym("B"),
        h: bucket.image_height / factor,
        w: bucket.image_width / factor,
        groups: c.norm_num_groups,
    };
    let widths = if decode {
        c.decoder_block_out_channels
            .as_ref()
            .unwrap_or(&c.block_out_channels)
    } else {
        &c.block_out_channels
    };
    let mut widths = widths.clone();
    if decode {
        widths.reverse();
    }
    let prefix = if decode { "decoder" } else { "encoder" };
    let cin = if decode {
        c.latent_channels
    } else {
        c.in_channels
    };
    let mut x = nn.input(
        if decode { "latents" } else { "pixel_values" },
        nn.shape(f.shape(cin)),
        DType::BF16,
    );
    nn.begin_block(&format!("{prefix}.input"));
    if decode && c.use_post_quant_conv {
        x = conv(&mut nn, "post_quant_conv", x, cin, cin, 1);
    }
    let mut ch = widths[0];
    x = conv(&mut nn, &format!("{prefix}.conv_in"), x, cin, ch, 3);
    nn.name_activation(x, format!("{prefix}.conv_in.output"));
    nn.end_block();
    if decode {
        x = f.middle(
            &mut nn,
            "decoder.mid_block",
            x,
            ch,
            c.mid_block_add_attention,
        );
    }
    for (stage, &next) in widths.iter().enumerate() {
        let block = if decode { "up_blocks" } else { "down_blocks" };
        let name = format!("{prefix}.{block}.{stage}");
        for r in 0..c.layers_per_block + usize::from(decode) {
            x = f.resnet(&mut nn, &format!("{name}.resnets.{r}"), x, ch, next);
            ch = next;
        }
        if stage + 1 < widths.len() {
            let name = format!(
                "{name}.{}.0",
                if decode { "upsamplers" } else { "downsamplers" }
            );
            nn.begin_block(&name);
            if decode {
                let [b, c, h, w] = f.shape(ch);
                let shape = |ry, rx| {
                    [
                        b.clone(),
                        c.clone(),
                        h.clone(),
                        Dim::stat(ry),
                        w.clone(),
                        Dim::stat(rx),
                    ]
                };
                x = nn.reshape(x, shape(1, 1));
                x = nn.broadcast(x, shape(1, 2));
                x = nn.broadcast(x, shape(2, 2));
                f.h *= 2;
                f.w *= 2;
                x = nn.reshape(x, f.shape(ch));
                x = conv(&mut nn, &format!("{name}.conv"), x, ch, ch, 3);
            } else {
                x = nn.zero_pad(x, 2, 0, 1);
                x = nn.zero_pad(x, 3, 0, 1);
                x = nn.conv2d(
                    &format!("{name}.conv"),
                    x,
                    ch,
                    ch,
                    (3, 3),
                    (2, 2),
                    (0, 0),
                    true,
                );
                f.h /= 2;
                f.w /= 2;
            }
            nn.name_activation(x, format!("{name}.output"));
            nn.end_block();
        }
    }
    if !decode {
        x = f.middle(
            &mut nn,
            "encoder.mid_block",
            x,
            ch,
            c.mid_block_add_attention,
        );
    }
    nn.begin_block(&format!("{prefix}.output"));
    x = f.norm(&mut nn, &format!("{prefix}.conv_norm_out"), x, ch);
    x = nn.act(ActKind::Silu, x);
    let cout = if decode {
        c.out_channels
    } else {
        2 * c.latent_channels
    };
    x = conv(&mut nn, &format!("{prefix}.conv_out"), x, ch, cout, 3);
    if !decode && c.use_quant_conv {
        x = conv(&mut nn, "quant_conv", x, cout, cout, 1);
    }
    nn.name_activation(x, if decode { "sample" } else { "moments" });
    nn.mark_output(x);
    nn.end_block();
    nn.finish()
}
