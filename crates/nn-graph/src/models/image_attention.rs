use crate::op::ActKind;
use crate::{DType, Dim, Nn, TensorId};

pub(super) struct ImageAttention {
    pub heads: u32,
    pub head_dim: i64,
    pub eps: f32,
    pub qk_norm_f32: bool,
}

impl ImageAttention {
    pub fn width(&self) -> i64 {
        i64::from(self.heads) * self.head_dim
    }

    pub fn phases(&self, nn: &mut Nn, name: &str, batch: &Dim, rows: &Dim) -> TensorId {
        nn.input(
            name,
            nn.shape([
                batch.clone(),
                rows.clone(),
                Dim::stat(self.head_dim / 2),
                Dim::stat(2),
            ]),
            DType::F32,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attention(
        &self,
        nn: &mut Nn,
        path: &str,
        x: TensorId,
        batch: &Dim,
        rows: &Dim,
        phases: TensorId,
        mask: Option<TensorId>,
    ) -> TensorId {
        let width = self.width();
        let projection = |nn: &mut Nn, suffix: &str| {
            let y = nn.linear(&format!("{path}.to_{suffix}"), x, width, width, false);
            nn.reshape(
                y,
                [
                    batch.clone(),
                    rows.clone(),
                    Dim::stat(i64::from(self.heads)),
                    Dim::stat(self.head_dim),
                ],
            )
        };
        let rotate = |nn: &mut Nn, suffix: &str| {
            let y = projection(nn, suffix);
            let name = format!("{path}.norm_{suffix}");
            let y = if self.qk_norm_f32 {
                nn.rmsnorm_f32_output(&name, y, self.head_dim, self.eps)
            } else {
                rmsnorm_before_gain(nn, &name, y, self.head_dim, self.eps)
            };
            nn.rotary_from_table(y, phases)
        };
        let q = rotate(nn, "q");
        let k = rotate(nn, "k");
        let v = projection(nn, "v");
        let a = match mask {
            Some(mask) => nn.masked_attention(q, k, v, mask, self.heads, self.head_dim as u32),
            None => nn.attention(
                q,
                k,
                v,
                self.heads,
                self.heads,
                self.head_dim as u32,
                false,
                None,
                None,
            ),
        };
        let a = nn.reshape(a, [batch.clone(), rows.clone(), Dim::stat(width)]);
        nn.linear(&format!("{path}.to_out.0"), a, width, width, false)
    }
}

pub(super) fn embed_time(
    nn: &mut Nn,
    path: &str,
    sinusoid: TensorId,
    channels: i64,
    hidden: i64,
    bias: bool,
) -> TensorId {
    let x = nn.linear(
        &format!("{path}.linear_1"),
        sinusoid,
        channels,
        hidden,
        bias,
    );
    let x = nn.act(ActKind::Silu, x);
    nn.linear(&format!("{path}.linear_2"), x, hidden, hidden, bias)
}

pub(super) fn rmsnorm_before_gain(
    nn: &mut Nn,
    name: &str,
    x: TensorId,
    width: i64,
    eps: f32,
) -> TensorId {
    let norm = nn.rmsnorm_weightless(x, eps);
    let gain = nn.param(&format!("{name}.weight"), [Dim::stat(width)]);
    nn.mul(norm, gain)
}
