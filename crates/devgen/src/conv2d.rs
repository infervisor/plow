//! Backend-neutral 2D convolution packet lowering.

use packet::dev::DevOp;
use packet::devbuild::{Builder, Model};

use crate::pipeline::PacketPrefix;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConvKind {
    Standard,
    Depthwise,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConvLayout {
    ChannelsLast,
    FrameChannelsWidth,
    ChannelsFramesWidth,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConvActivation {
    None,
    Relu,
    GeluErfBf16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConvWeight {
    F16,
    F32,
    /// FP32 storage of bf16-representable values (a bf16 checkpoint widened at embed time).
    Bf16InF32,
    /// bf16 as `[out][in / 16][tap][16]` (flag 1024): the order the staged 3x3 stride-2 tensor-core
    /// kernel consumes, so it copies the weights instead of converting them per tile.
    Bf16Blocked,
    /// Ada (sm_89) FP8 E4M3 as `[out][in / 32][tap][32]` + trailing `[out]` f32 scales (flag 2048).
    AdaFp8Blocked,
}

#[derive(Clone, Copy)]
pub struct Conv2dStage<'a> {
    pub weight: &'a str,
    pub bias: &'a str,
    pub kernel: u32,
    pub stride: u32,
    /// Width-axis stride, at most 65535 (0 = `stride`; `stride` always strides frames).
    pub width_stride: u32,
    pub pad_before: u32,
    pub pad_after: u32,
    pub input_channels: u32,
    pub output_channels: u32,
    pub kind: ConvKind,
    pub activation: ConvActivation,
    pub output_layout: ConvLayout,
    pub weight_type: ConvWeight,
}

#[derive(Clone, Copy)]
pub struct Conv2dSpec {
    pub batches: u32,
    pub input_frames: u32,
    pub input_width: u32,
    pub input_channels: u32,
    pub input_layout: ConvLayout,
}

pub struct Conv2dPackets {
    pub model: Model,
    pub program: usize,
    pub input: u32,
    pub output: u32,
    pub output_frames: u32,
    pub output_width: u32,
    pub output_channels: u32,
    pub output_layout: ConvLayout,
    pub output_batches: u32,
    pub input_shape: Vec<u64>,
}

impl Conv2dPackets {
    pub fn into_prefix(self) -> PacketPrefix {
        PacketPrefix {
            model: self.model,
            programs: vec![self.program],
            input: self.input,
            output: self.output,
            input_shape: self.input_shape,
        }
    }

    pub fn pack_ncfw_rows(self, rows: u32) -> Result<PacketPrefix, String> {
        let capacity = self
            .output_batches
            .checked_mul(self.output_width)
            .ok_or("row-pack capacity overflows")?;
        if self.output_layout != ConvLayout::ChannelsFramesWidth || rows == 0 || rows > capacity {
            return Err("invalid NCFW row-pack geometry".into());
        }
        let row_width = self
            .output_channels
            .checked_mul(self.output_frames)
            .ok_or("packed row width overflows")?;
        let mut model = self.model;
        let mut builder = Builder::new(model.n_cu);
        builder.set_tensor_dedup(true);
        builder.adopt_tensors(std::mem::take(&mut model.tensors));
        let output = builder.tensor(
            "act.conv2d.rows",
            u64::from(rows) * u64::from(row_width) * 4,
        );
        let elements = rows
            .checked_mul(row_width)
            .ok_or("row-pack element count overflows")?;
        builder.emit(
            DevOp::PackNcfwRowsF32,
            repeated(model.n_cu, elements.div_ceil(1024).min(model.n_cu)),
            &[],
            |instruction| {
                packet::typed_abi::SpeechPackNcfwRowsArgs {
                    out: output,
                    x: self.output,
                    rows,
                    channels: self.output_channels,
                    frames: self.output_frames,
                    width: self.output_width,
                    batches: self.output_batches,
                }
                .apply(instruction);
            },
        );
        let program = model.progs.len();
        model.tensors = builder.tensors();
        model.progs.push(builder.finish());
        model.prog_t.push(rows);
        Ok(PacketPrefix {
            model,
            programs: vec![self.program, program],
            input: self.input,
            output,
            input_shape: self.input_shape,
        })
    }
}

pub fn lower(
    spec: Conv2dSpec,
    stages: &[Conv2dStage<'_>],
    n_cu: u32,
) -> Result<Conv2dPackets, String> {
    lower_inner(spec, stages, n_cu, false)
}

/// Ada (`sm_89`) variant: fuses `conv.0 (1->256, 3x3 s2 ReLU)` + `conv.2 (DW 256, 3x3 s2)` into
/// one kernel (`flags |= 4096`), eliminating the 1.1 GB intermediate tensor and HBM round-trip.
pub fn lower_ada_fused_c0_c2(
    spec: Conv2dSpec,
    stages: &[Conv2dStage<'_>],
    n_cu: u32,
) -> Result<Conv2dPackets, String> {
    lower_inner(spec, stages, n_cu, true)
}

fn lower_inner(
    spec: Conv2dSpec,
    stages: &[Conv2dStage<'_>],
    n_cu: u32,
    fuse_ada_c0_c2: bool,
) -> Result<Conv2dPackets, String> {
    if n_cu == 0
        || spec.batches == 0
        || spec.input_frames == 0
        || spec.input_width == 0
        || spec.input_channels == 0
        || stages.is_empty()
    {
        return Err("invalid convolution geometry".into());
    }
    let mut builder = Builder::new(n_cu);
    builder.set_tensor_dedup(true);
    let input_shape = shape(
        spec.batches,
        spec.input_frames,
        spec.input_width,
        spec.input_channels,
        spec.input_layout,
    );
    let input = builder.tensor(
        "in.conv2d",
        tensor_bytes(
            spec.batches,
            spec.input_frames,
            spec.input_width,
            spec.input_channels,
            4,
        )?,
    );
    let mut source = input;
    let mut frames = spec.input_frames;
    let mut width = spec.input_width;
    let mut channels = spec.input_channels;
    let mut layout = spec.input_layout;
    let mut dependency = None;
    let mut start_stage = 0usize;
    let mut cur_f16 = false;
    let ada_f16_chain = fuse_ada_c0_c2
        && stages.len() > 2
        && stages[2..].iter().enumerate().all(|(rel, st)| {
            let ws = if st.width_stride == 0 {
                st.stride
            } else {
                st.width_stride
            };
            let is_last = rel + 3 == stages.len();
            if st.weight_type != ConvWeight::F16 || st.activation == ConvActivation::GeluErfBf16 {
                return false;
            }
            let is_pw1x1 = st.kind == ConvKind::Standard
                && st.kernel == 1
                && st.stride == 1
                && ws == 1
                && st.pad_before == 0
                && st.pad_after == 0
                && st.input_channels % 64 == 0
                && st.output_channels % 128 == 0;
            let is_dw3x3 = st.kind == ConvKind::Depthwise
                && st.kernel == 3
                && ws == st.stride
                && st.output_channels % 4 == 0
                && st.output_channels <= 1024;
            if is_last {
                is_pw1x1
            } else {
                st.output_layout == ConvLayout::ChannelsLast && (is_pw1x1 || is_dw3x3)
            }
        });
    if fuse_ada_c0_c2 && stages.len() >= 2 {
        let s0 = &stages[0];
        let s1 = &stages[1];
        if spec.input_layout == ConvLayout::ChannelsLast
            && s0.kind == ConvKind::Standard
            && s0.input_channels == 1
            && s0.output_channels == 256
            && s0.kernel == 3
            && s0.stride == 2
            && (s0.width_stride == 0 || s0.width_stride == 2)
            && s0.activation == ConvActivation::Relu
            && s0.output_layout == ConvLayout::ChannelsLast
            && matches!(s0.weight_type, ConvWeight::F16 | ConvWeight::F32)
            && s1.kind == ConvKind::Depthwise
            && s1.input_channels == 256
            && s1.output_channels == 256
            && s1.kernel == 3
            && s1.stride == 2
            && (s1.width_stride == 0 || s1.width_stride == 2)
            && s1.pad_before == s0.pad_before
            && s1.pad_after == s0.pad_after
            && s1.activation == ConvActivation::None
            && s1.output_layout == ConvLayout::ChannelsLast
            && s1.weight_type == s0.weight_type
        {
            let of1 = output_extent(frames, 3, 2, s0.pad_before, s0.pad_after)?;
            let ow1 = output_extent(width, 3, 2, s0.pad_before, s0.pad_after)?;
            let of2 = output_extent(of1, 3, 2, s1.pad_before, s1.pad_after)?;
            let ow2 = output_extent(ow1, 3, 2, s1.pad_before, s1.pad_after)?;
            let w_elem_bytes: u64 = if s0.weight_type == ConvWeight::F32 {
                4
            } else {
                2
            };
            let destination = builder.tensor(
                "act.conv2d.1",
                tensor_bytes(
                    spec.batches,
                    of2,
                    ow2,
                    256,
                    if ada_f16_chain { 2 } else { 4 },
                )?,
            );
            let w0 = builder.tensor(s0.weight, 256 * 9 * w_elem_bytes);
            let b0 = builder.tensor(s0.bias, 256 * 4);
            let w2 = builder.tensor(s1.weight, 256 * 9 * w_elem_bytes);
            let b2 = builder.tensor(s1.bias, 256 * 4);
            let spatial2 = spec
                .batches
                .checked_mul(of2)
                .and_then(|c| c.checked_mul(ow2))
                .ok_or("fused conv2d output size overflows")?;
            let blocks = spatial2.div_ceil(4).clamp(1, n_cu);
            dependency = Some(builder.emit(
                DevOp::Conv2dF32,
                repeated(n_cu, blocks),
                &[],
                |instruction| {
                    packet::typed_abi::SpeechConv2dFusedArgs {
                        out: destination,
                        src: source,
                        w0,
                        b0,
                        w2,
                        b2,
                        len1: None,
                        len2: None,
                        frames,
                        width,
                        pad_before: s0.pad_before,
                        pad_after: s0.pad_after,
                        batches: spec.batches,
                        base_flags: flags(s0, layout)
                            | if ada_f16_chain {
                                packet::dev::SPEECH_CONV2D_OUT_F16
                            } else {
                                0
                            },
                    }
                    .apply(instruction);
                },
            ));
            source = destination;
            frames = of2;
            width = ow2;
            channels = 256;
            layout = ConvLayout::ChannelsLast;
            start_stage = 2;
            cur_f16 = ada_f16_chain;
        }
    }
    for (index, stage) in stages.iter().enumerate().skip(start_stage) {
        let width_stride = if stage.width_stride == 0 {
            stage.stride
        } else {
            stage.width_stride
        };
        if stage.kernel == 0
            || stage.stride == 0
            || stage.width_stride > 0xFFFF
            || stage.input_channels != channels
            || stage.output_channels == 0
            || (stage.kind == ConvKind::Depthwise && stage.input_channels != stage.output_channels)
        {
            return Err(format!("invalid convolution stage {index}"));
        }
        let output_frames = output_extent(
            frames,
            stage.kernel,
            stage.stride,
            stage.pad_before,
            stage.pad_after,
        )?;
        let output_width = output_extent(
            width,
            stage.kernel,
            width_stride,
            stage.pad_before,
            stage.pad_after,
        )?;
        let stage_in_f16 = cur_f16;
        let stage_out_f16 = cur_f16 && (index + 1 < stages.len());
        let destination = builder.tensor(
            &format!("act.conv2d.{index}"),
            tensor_bytes(
                spec.batches,
                output_frames,
                output_width,
                stage.output_channels,
                if stage_out_f16 { 2 } else { 4 },
            )?,
        );
        let stored_channels = if stage.kind == ConvKind::Depthwise {
            1
        } else {
            stage.input_channels
        };
        let weight_elements = u64::from(stage.output_channels)
            .checked_mul(u64::from(stored_channels))
            .and_then(|count| count.checked_mul(u64::from(stage.kernel)))
            .and_then(|count| count.checked_mul(u64::from(stage.kernel)))
            .ok_or("convolution weight size overflows")?;
        let weight_bytes = match stage.weight_type {
            ConvWeight::F16 | ConvWeight::Bf16Blocked => weight_elements * 2,
            ConvWeight::F32 | ConvWeight::Bf16InF32 => weight_elements * 4,
            ConvWeight::AdaFp8Blocked => {
                ((weight_elements + 15) & !15) + u64::from(stage.output_channels) * 4
            }
        };
        let weight = builder.tensor(stage.weight, weight_bytes);
        let bias = builder.tensor(stage.bias, u64::from(stage.output_channels) * 4);
        let pointwise = stage.kind == ConvKind::Standard
            && stage.kernel == 1
            && stage.stride == 1
            && width_stride == 1
            && stage.pad_before == 0
            && stage.pad_after == 0
            && layout == ConvLayout::ChannelsLast;
        let tiled_3x3_nchw = stage.kind == ConvKind::Standard
            && stage.kernel == 3
            && (layout == ConvLayout::ChannelsFramesWidth
                || (layout == ConvLayout::ChannelsLast && channels == 1))
            && stage.output_layout == ConvLayout::ChannelsFramesWidth;
        let spatial = spec
            .batches
            .checked_mul(output_frames)
            .and_then(|count| count.checked_mul(output_width))
            .ok_or("convolution output size overflows")?;
        // The input is bf16-exact when the previous stage rounded its GELU to bf16.
        let tensor_cores = stage.kind == ConvKind::Standard
            && matches!(
                stage.weight_type,
                ConvWeight::Bf16InF32 | ConvWeight::Bf16Blocked | ConvWeight::AdaFp8Blocked
            )
            && index > 0
            && stages[index - 1].activation == ConvActivation::GeluErfBf16;
        if matches!(
            stage.weight_type,
            ConvWeight::Bf16Blocked | ConvWeight::AdaFp8Blocked
        ) && !(tensor_cores
            && stage.kernel == 3
            && stage.stride == 2
            && width_stride == 2
            && stage.pad_before == 1
            && stage.pad_after == 1
            && stage.input_channels
                % if stage.weight_type == ConvWeight::AdaFp8Blocked {
                    32
                } else {
                    16
                }
                == 0
            && layout == ConvLayout::ChannelsFramesWidth)
        {
            return Err(
                "blocked conv weights need a bf16-exact 3x3 stride-2 conv over NCFW input".into(),
            );
        }
        // Otherwise a standard conv with FP32 weights runs 3xTF32 tensor cores (FP32-accurate),
        // except Ada FP32 1x1 pointwise convs which stay on pure IEEE FP32 SGEMM.
        let tf32x3 = !tensor_cores
            && stage.kind == ConvKind::Standard
            && stage.weight_type != ConvWeight::F16
            && !(fuse_ada_c0_c2 && pointwise);
        let blocks = if tensor_cores || tf32x3 {
            (spatial.div_ceil(64) * stage.output_channels.div_ceil(64)).clamp(1, n_cu)
        } else if pointwise || tiled_3x3_nchw {
            spatial
                .div_ceil(128)
                .checked_mul(stage.output_channels.div_ceil(64))
                .ok_or("pointwise block count overflows")?
        } else {
            // The direct body strides its elements over the slices; an op holds at most u16::MAX.
            spatial
                .checked_mul(stage.output_channels)
                .ok_or("convolution element count overflows")?
                .div_ceil(256)
                .min(u32::from(u16::MAX))
        };
        dependency = Some(builder.emit(
            DevOp::Conv2dF32,
            repeated(n_cu, blocks),
            &dependency.into_iter().collect::<Vec<_>>(),
            |instruction| {
                packet::typed_abi::SpeechConv2dArgs {
                    out: destination,
                    x: source,
                    weight,
                    bias,
                    lengths: None,
                    frames,
                    width,
                    in_channels: stage.input_channels,
                    out_channels: stage.output_channels,
                    kernel: stage.kernel,
                    stride: stage.stride,
                    pad_before: stage.pad_before,
                    pad_after: stage.pad_after,
                    flags: flags(stage, layout)
                        | (u32::from(tensor_cores) << 8)
                        | (u32::from(tf32x3) << 9)
                        | if stage_in_f16 {
                            packet::dev::SPEECH_CONV2D_IN_F16
                        } else {
                            0
                        }
                        | if stage_out_f16 {
                            packet::dev::SPEECH_CONV2D_OUT_F16
                        } else {
                            0
                        }
                        | (stage.width_stride << 16),
                    batches: spec.batches,
                }
                .apply(instruction);
            },
        ));
        source = destination;
        frames = output_frames;
        width = output_width;
        channels = stage.output_channels;
        layout = stage.output_layout;
        cur_f16 = stage_out_f16;
    }
    let tensors = builder.tensors();
    let program = builder.finish();
    Ok(Conv2dPackets {
        model: Model {
            n_cu,
            target: 0,
            tensors,
            progs: vec![program],
            prog_t: vec![spec.input_frames],
            kv_row_insts: vec![],
            gen: vec![],
        },
        program: 0,
        input,
        output: source,
        output_frames: frames,
        output_width: width,
        output_channels: channels,
        output_layout: layout,
        output_batches: spec.batches,
        input_shape,
    })
}

fn flags(stage: &Conv2dStage<'_>, input_layout: ConvLayout) -> u32 {
    u32::from(stage.kind == ConvKind::Depthwise)
        | (u32::from(stage.activation == ConvActivation::Relu) << 1)
        | (layout_code(stage.output_layout) << 2)
        | (layout_code(input_layout) << 4)
        | (u32::from(matches!(
            stage.weight_type,
            ConvWeight::F32 | ConvWeight::Bf16InF32
        )) << 6)
        | (u32::from(stage.activation == ConvActivation::GeluErfBf16) << 7)
        | (u32::from(stage.weight_type == ConvWeight::Bf16Blocked) << 10)
        | (u32::from(stage.weight_type == ConvWeight::AdaFp8Blocked) << 11)
}

fn layout_code(layout: ConvLayout) -> u32 {
    match layout {
        ConvLayout::ChannelsLast => 0,
        ConvLayout::FrameChannelsWidth => 1,
        ConvLayout::ChannelsFramesWidth => 2,
    }
}

fn shape(batches: u32, frames: u32, width: u32, channels: u32, layout: ConvLayout) -> Vec<u64> {
    let (b, f, w, c) = (batches as u64, frames as u64, width as u64, channels as u64);
    match (batches, layout) {
        (1, ConvLayout::ChannelsLast) => vec![f, w, c],
        (1, ConvLayout::FrameChannelsWidth) => vec![f, c, w],
        (1, ConvLayout::ChannelsFramesWidth) => vec![c, f, w],
        (_, ConvLayout::ChannelsLast) => vec![b, f, w, c],
        (_, ConvLayout::FrameChannelsWidth) => vec![b, f, c, w],
        (_, ConvLayout::ChannelsFramesWidth) => vec![b, c, f, w],
    }
}

pub(crate) fn output_extent(
    input: u32,
    kernel: u32,
    stride: u32,
    pad_before: u32,
    pad_after: u32,
) -> Result<u32, String> {
    input
        .checked_add(pad_before)
        .and_then(|value| value.checked_add(pad_after))
        .and_then(|value| value.checked_sub(kernel))
        .map(|value| value / stride + 1)
        .ok_or_else(|| "convolution extent overflows".into())
}

fn tensor_bytes(
    batches: u32,
    frames: u32,
    width: u32,
    channels: u32,
    element_bytes: u32,
) -> Result<u64, String> {
    [batches, frames, width, channels, element_bytes]
        .into_iter()
        .try_fold(1u64, |count, value| count.checked_mul(u64::from(value)))
        .ok_or_else(|| "tensor size overflows".into())
}

fn repeated(n_cu: u32, blocks: u32) -> Vec<u32> {
    (0..blocks.max(1)).map(|index| index % n_cu).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lowers_batched_nchw_chain() {
        let packets = lower(
            Conv2dSpec {
                batches: 3,
                input_frames: 8,
                input_width: 10,
                input_channels: 1,
                input_layout: ConvLayout::ChannelsFramesWidth,
            },
            &[Conv2dStage {
                weight: "conv.weight",
                bias: "conv.bias",
                kernel: 3,
                stride: 2,
                width_stride: 0,
                pad_before: 1,
                pad_after: 1,
                input_channels: 1,
                output_channels: 16,
                kind: ConvKind::Standard,
                activation: ConvActivation::GeluErfBf16,
                output_layout: ConvLayout::ChannelsFramesWidth,
                weight_type: ConvWeight::F32,
            }],
            4,
        )
        .unwrap();
        assert_eq!((packets.output_frames, packets.output_width), (4, 5));
        let inst = &packets.model.progs[0].insts[0];
        assert_eq!(inst.j, [2 << 4 | 2 << 2 | 1 << 6 | 1 << 7 | 1 << 9, 3]);
        let prefix = packets.pack_ncfw_rows(15).unwrap();
        assert_eq!(prefix.input_shape, [3, 1, 8, 10]);
        assert_eq!(prefix.programs, [0, 1]);
        assert_eq!(prefix.model.progs[1].insts[0].i[..4], [15, 16, 4, 5]);
    }

    #[test]
    fn tiles_long_mono_input_when_output_is_nchw() {
        let packets = lower(
            Conv2dSpec {
                batches: 1,
                input_frames: 3000,
                input_width: 128,
                input_channels: 1,
                input_layout: ConvLayout::ChannelsLast,
            },
            &[Conv2dStage {
                weight: "conv.weight",
                bias: "conv.bias",
                kernel: 3,
                stride: 2,
                width_stride: 0,
                pad_before: 2,
                pad_after: 1,
                input_channels: 1,
                output_channels: 256,
                kind: ConvKind::Standard,
                activation: ConvActivation::Relu,
                output_layout: ConvLayout::ChannelsFramesWidth,
                weight_type: ConvWeight::F16,
            }],
            16,
        )
        .unwrap();
        assert_eq!((packets.output_frames, packets.output_width), (1501, 65));
        assert_eq!(packets.model.progs[0].insts[0].blocks, 3052);
        assert_eq!(packets.model.progs[0].insts[0].j[0], 2 << 2 | 1 << 1);
    }

    #[test]
    fn width_stride_strides_width_only() {
        let stage = |width_stride| Conv2dStage {
            weight: "conv.weight",
            bias: "conv.bias",
            kernel: 3,
            stride: 1,
            width_stride,
            pad_before: 1,
            pad_after: 1,
            input_channels: 32,
            output_channels: 32,
            kind: ConvKind::Standard,
            activation: ConvActivation::Relu,
            output_layout: ConvLayout::ChannelsLast,
            weight_type: ConvWeight::F32,
        };
        let spec = Conv2dSpec {
            batches: 1,
            input_frames: 200,
            input_width: 80,
            input_channels: 32,
            input_layout: ConvLayout::ChannelsLast,
        };
        let packets = lower(spec, &[stage(2)], 4).unwrap();
        assert_eq!((packets.output_frames, packets.output_width), (200, 40));
        let inst = &packets.model.progs[0].insts[0];
        assert_eq!(inst.i[5], 1);
        assert_eq!(inst.j[0] >> 16, 2);
        assert_eq!(
            packets.model.tensors[packets.output as usize].bytes,
            200 * 40 * 32 * 4
        );
        assert!(lower(spec, &[stage(0x10000)], 4).is_err());
    }
}
