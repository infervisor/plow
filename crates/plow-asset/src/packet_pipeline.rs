pub fn edit_row_role(role: &str, block: usize, blocks: usize) -> String {
    if blocks == 1 {
        role.to_string()
    } else {
        format!("{role}.{block}")
    }
}
pub const EDIT_ROW_E4M3_PRIVATE_GELU: &str = "image.row_e4m3.private_gelu";
pub const EDIT_ROW_E4M3_PROJECTIONS: [&str; 6] = [
    "image.row_e4m3.q",
    "image.row_e4m3.k",
    "image.row_e4m3.v",
    "image.row_e4m3.out",
    "image.row_e4m3.up",
    "image.row_e4m3.down",
];
pub const CUDA_VISION_PATCH_CONV_BF16: &str = "cuda.vision_patch_conv.bf16.v1.";
pub const CUDA_LINEAR_SPLIT2_BIAS_BF16: &str = "cuda.linear.bf16.inplace2.bias.";
pub const CUDA_VISION_784_BIAS_BF16: &str = "cuda.linear.bf16.vision784.bias.";
pub const CUDA_RMS_VEC4_BF16: &str = "cuda.rms.vec4.bf16.";
pub const CUDA_SHORTCUT_ADD_BF16: &str = "cuda.shortcut_add.bf16.v1.";
pub const CUDA_CHANNEL_NORM_BF16: &str = "cuda.channel_norm.bf16.v1.";
pub const CUDA_SPATIAL_SOFTMAX_BF16: &str = "cuda.spatial_softmax.bf16.v1.";
pub const CUDA_ROUNDED_CONV2D_BF16: &str = "cuda.rounded_conv2d.bf16.v1.";
pub const CUDA_SPATIAL_GROUP_NORM_BF16: &str = "cuda.spatial_group_norm.bf16.v1.";
use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

pub const CUDA_UPSAMPLE_CONV2D_BF16: &str = "cuda.upsample_conv2d.bf16.v1.";
pub const SECTION: &str = "packet_pipeline.json";
pub const VERSION: u32 = 1;
pub const CUDA_SWIGLU_BF16: &str = "cuda.swiglu.bf16.v1.";
pub const CUDA_SWIGLU_PACK_BF16: &str = "cuda.swiglu_pack.bf16.v1.";
pub const CUDA_GELU_PACK_BF16: &str = "cuda.gelu_pack.bf16.v1.";
pub const CUDA_LINEAR_REUSE_BF16: &str = "cuda.reuse_input.bf16.v1.";
pub const CUDA_PRIVATE_INTERMEDIATES: &str = "cuda.private_intermediates.v1.";
pub const CUDA_ROW_BIAS_BF16: &str = "cuda.row_bias.bf16.v1.";
pub const CUDA_SPLIT_MODULATION_BF16: &str = "cuda.split_modulation.bf16.v1.";
pub const CUDA_PAIRED_GATED_SKIP_BF16: &str = "cuda.paired_gated_skip.bf16.v1.";
pub const CUDA_JOINT_RESIDUAL_BF16: &str = "cuda.joint_residual.bf16.v1.";
pub const CUDA_GATED_SKIP_BF16: &str = "cuda.gated_skip.bf16.v1.";
pub const CUDA_WELFORD_LAYER_MOD3072: &str = "cuda.layer_mod3072.promoted.welford.v3.";
pub const CUDA_PROMOTED_PAIRED_SKIP: &str = "cuda.paired_gated_skip.promoted.v2.";
pub const CUDA_COMPILED_IMAGE_QK_BIAS: &str = "cuda.row_bias.image_qk_fp32.v3.";
pub const CUDA_COMPILED_IMAGE_QKV_NORM128: &str = "cuda.qkv_norm128.image_fp32.v3.";
pub const CUDA_PROMOTED_ROW_BIAS: &str = "cuda.row_bias.fp32.v2.";
pub const EDIT_ROTARY_FREQUENCIES: &str = "image.rotary.frequencies";
pub const QWEN_EDIT_EAGER_ROTARY_V1: &str = "qwen.edit.eager.v1";
pub const CUDA_EAGER_LAYER_MOD3072: &str = "cuda.layer_mod3072.eager.v3.";
pub const CUDA_EAGER_QKV_NORM128: &str = "cuda.qkv_norm128.eager.v2.";
pub const CUDA_PROMOTED_LAYER_MOD3072: &str = "cuda.layer_mod3072.promoted.v2.";
pub const CUDA_LAYER_MOD3072: &str = "cuda.layer_mod3072.v1.";
pub const CUDA_BROADCAST_LAYER_MOD3072: &str = "cuda.broadcast_layer_mod3072.bf16.v1.";
pub const CUDA_DENSE_LAYER_MOD3072: &str = "cuda.dense_layer_mod3072.bf16.v1.";
pub const CUDA_ROUND_BF16: &str = "cuda.round_bf16.v1.";
pub const CUDA_ROW_MOD4096: &str = "cuda.row_mod4096.v1.";
pub const CUDA_ROUND_RMS128: &str = "cuda.round_rms128.v1.";
pub const CUDA_WEIGHTED_ROUND_RMS128: &str = "cuda.weighted_round_rms128.f32.v1.";
pub const CUDA_QKV_NORM128: &str = "cuda.qkv_norm128.v1.";
pub const CUDA_BIAS_GELU_BF16: &str = "cuda.bias_gelu.bf16.v1.";
pub const CUDA_ROTARY_PAIRS_BF16: &str = "cuda.rotary.pairs_bf16.v1.";
pub const CUDA_ROTARY_COMPLEX_FMA: &str = "cuda.rotary.complex_fma.v2.";
pub const CUDA_ROTARY_PAIRS_F32: &str = "cuda.rotary.pairs_f32.v1.";
pub const CUDA_COPY_PITCHED_F32: &str = "cuda.copy.pitched_f32.v1.";
pub const CUDA_COPY_F32: &str = "cuda.copy.f32.v1.";
pub const CUDA_SDPA_RECT_BF16: &str = "cuda.sdpa.rectangular.bf16.v1.";
pub const CUDA_MASKED_GQA_BF16: &str = "cuda.language_masked_gqa.bf16.";
pub const CUDA_CAUSAL_SDPA_BF16: &str = "cuda.language_causal.bf16.";
pub const EDIT_FA3_OBJECT: &str = "edit_joint_fa3.aot";
pub const EDIT_FA3_SHA256: &str = "image.attention.fa3_sha256";
pub const CUDA_SDPA_EDIT_FA3_BF16: &str = "cuda.sdpa.edit_fa3.bf16.v2.";
pub const CUDA_SDPA_BF16: &str = "cuda.sdpa.bf16.v1.";
pub const CUDA_LINEAR_BF16_F32: &str = "cuda.linear.bf16_f32.v1.";

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PacketPipelines {
    pub version: u32,
    pub pipelines: Vec<PacketPipeline>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PacketPipeline {
    pub name: String,
    pub driver: String,
    pub programs: BTreeMap<String, u32>,
    pub tensors: BTreeMap<String, PipelineTensor>,
    #[serde(default)]
    pub parameters: BTreeMap<String, u64>,
    /// Text the host side of a generic driver needs (prompt templates, output patterns,
    /// marker tokens), so the runtime never names a model.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub strings: BTreeMap<String, String>,
}

impl PacketPipeline {
    pub fn speaker_encoder_plan(&self) -> Result<SpeakerEncoderPlan, String> {
        let exact_rows = match self.driver.as_str() {
            "speaker.encode.v1" => false,
            "speaker.encode.v2" | "speaker.encode.v3" => true,
            _ => {
                return Err(format!(
                    "unsupported speaker encoder driver {:?}",
                    self.driver
                ))
            }
        };
        let parameter = |name: &str| {
            self.parameters
                .get(name)
                .and_then(|&v| usize::try_from(v).ok())
                .filter(|&v| v > 0)
                .ok_or_else(|| format!("invalid speaker parameter {name}"))
        };
        let min_rows = parameter("input.min_rows")?;
        let max_rows = parameter("input.max_rows")?;
        let input_width = parameter("input.width")?;
        let output_width = parameter("output.width")?;
        let reflect_pad = if self.driver == "speaker.encode.v3" {
            parameter("input.reflect_pad")?
        } else if self.parameters.contains_key("input.reflect_pad") {
            return Err("speaker input reflection requires driver v3".into());
        } else {
            0
        };
        if min_rows > max_rows || max_rows > u32::MAX as usize || reflect_pad >= min_rows {
            return Err("invalid speaker row bounds or reflection".into());
        }
        let input_rows = reflect_pad
            .checked_mul(2)
            .and_then(|pad| max_rows.checked_add(pad))
            .ok_or("speaker input dimensions overflow")?;
        for (role, dtype, shape) in [
            (
                "mel",
                PipelineDType::F32,
                vec![input_rows as u64, input_width as u64],
            ),
            ("length", PipelineDType::U32, vec![1]),
            ("embedding", PipelineDType::F32, vec![output_width as u64]),
        ] {
            if !self
                .tensors
                .get(role)
                .is_some_and(|t| t.dtype == dtype && t.shape == shape)
            {
                return Err(format!("invalid speaker tensor role {role}"));
            }
        }
        let mut capacities = Vec::new();
        let mut rows = BTreeMap::<usize, (usize, usize)>::new();
        for (role, &program) in &self.programs {
            let bad = || format!("invalid speaker program role {role}");
            let suffix = role.strip_prefix("encode.r").ok_or_else(bad)?;
            let (cap, row) = match suffix.split_once(".n") {
                Some((cap, row)) => (cap, Some(row.parse::<usize>().map_err(|_| bad())?)),
                None => (suffix, None),
            };
            let cap = cap.parse::<usize>().map_err(|_| bad())?;
            let canonical = match row {
                Some(row) => format!("encode.r{cap}.n{row}"),
                None => format!("encode.r{cap}"),
            };
            if role != &canonical || cap < min_rows || cap > max_rows || row.is_some() != exact_rows
            {
                return Err(bad());
            }
            if let Some(row) = row {
                if row < min_rows || row > cap {
                    return Err(bad());
                }
                let choice = rows.entry(row).or_insert((cap, program as usize));
                if cap < choice.0 {
                    *choice = (cap, program as usize);
                }
            } else {
                capacities.push((cap, program as usize));
            }
        }
        let programs = if exact_rows {
            if rows.len() != max_rows - min_rows + 1 {
                return Err("speaker programs do not cover every input row count".into());
            }
            SpeakerEncoderPrograms::Rows(rows.into_iter().map(|(n, (_, p))| (n, p)).collect())
        } else {
            capacities.sort_unstable();
            if capacities.last().map(|&(cap, _)| cap) != Some(max_rows) {
                return Err("speaker programs do not cover the maximum row count".into());
            }
            SpeakerEncoderPrograms::Capacities(capacities)
        };
        Ok(SpeakerEncoderPlan {
            min_rows,
            max_rows,
            input_width,
            output_width,
            reflect_pad,
            programs,
        })
    }

    pub fn codec_sample_input(&self) -> Result<bool, String> {
        match self.driver.as_str() {
            "codec.encode.v1" => Ok(false),
            "codec.encode.v2" => match self.tensors.get("samples") {
                Some(t) if t.dtype == PipelineDType::U32 && t.shape == [1] => Ok(true),
                _ => Err("codec.encode.v2 requires samples: u32[1]".into()),
            },
            _ => Err(format!(
                "unsupported codec encoder driver {:?}",
                self.driver
            )),
        }
    }
}

#[derive(Clone, Debug)]
pub struct SpeakerEncoderPlan {
    pub min_rows: usize,
    pub max_rows: usize,
    pub input_width: usize,
    pub output_width: usize,
    pub reflect_pad: usize,
    programs: SpeakerEncoderPrograms,
}

#[derive(Clone, Debug)]
enum SpeakerEncoderPrograms {
    Capacities(Vec<(usize, usize)>),
    Rows(BTreeMap<usize, usize>),
}

impl SpeakerEncoderPlan {
    pub fn program(&self, rows: usize) -> Option<usize> {
        if !(self.min_rows..=self.max_rows).contains(&rows) {
            return None;
        }
        match &self.programs {
            SpeakerEncoderPrograms::Capacities(capacities) => capacities
                .iter()
                .find_map(|&(cap, program)| (cap >= rows).then_some(program)),
            SpeakerEncoderPrograms::Rows(programs) => programs.get(&rows).copied(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PipelineTensor {
    pub name: String,
    pub dtype: PipelineDType,
    pub shape: Vec<u64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PipelineDType {
    U8,
    U32,
    F16,
    Bf16,
    F32,
}

impl PipelineDType {
    pub fn bytes(self) -> u64 {
        match self {
            Self::U8 => 1,
            Self::U32 | Self::F32 => 4,
            Self::F16 | Self::Bf16 => 2,
        }
    }
}

impl PacketPipelines {
    pub fn validate(
        &self,
        program_count: usize,
        tensors: impl Fn(&str) -> Option<u64>,
    ) -> Result<(), String> {
        if self.version != VERSION || self.pipelines.is_empty() || self.pipelines.len() > 64 {
            return Err("invalid packet pipeline version or count".into());
        }
        let mut names = BTreeSet::new();
        for pipeline in &self.pipelines {
            if !identifier(&pipeline.name, 64)
                || !identifier(&pipeline.driver, 128)
                || !names.insert(&pipeline.name)
                || pipeline.programs.is_empty()
                || pipeline.tensors.len() > 128
                || pipeline.parameters.len() > 64
            {
                return Err("invalid packet pipeline descriptor".into());
            }
            // The default batch and the CUDA implementation can alias the portable forward program.
            let roles = pipeline.programs.len();
            if roles > 4096 {
                let valid_size = roles <= 3 * 4096 && {
                    let mut routed = BTreeSet::new();
                    let mut batch_aliases = 0;
                    for (role, &program) in &pipeline.programs {
                        if let Some(stage) = role.strip_prefix("forward.1.") {
                            if stage.parse::<u32>().is_ok()
                                && pipeline.programs.get(&format!("forward.{stage}"))
                                    == Some(&program)
                            {
                                batch_aliases += 1;
                            }
                        } else if let Some((kind, index)) = role.rsplit_once('.') {
                            if kind.starts_with("cuda.")
                                && index.parse::<u32>().ok() == Some(program)
                            {
                                routed.insert(program);
                            }
                        }
                    }
                    roles - routed.len() - batch_aliases <= 4096
                };
                if !valid_size {
                    return Err(format!(
                        "too many program roles in {}: {roles}",
                        pipeline.name
                    ));
                }
            }
            for (role, &program) in &pipeline.programs {
                if !identifier(role, 64) || program as usize >= program_count {
                    return Err(format!("invalid program role {role:?}"));
                }
            }
            for (role, tensor) in &pipeline.tensors {
                if !identifier(role, 64)
                    || !identifier(&tensor.name, packet::devbuild::NAME_LEN - 1)
                    || tensor.shape.is_empty()
                    || tensor.shape.len() > 8
                    || tensor.shape.contains(&0)
                {
                    return Err(format!("invalid tensor role {role:?}"));
                }
                let expected = tensor
                    .shape
                    .iter()
                    .try_fold(tensor.dtype.bytes(), |bytes, &dim| bytes.checked_mul(dim));
                if expected.is_none() || tensors(&tensor.name) != expected {
                    return Err(format!("tensor role {role:?} has the wrong size"));
                }
            }
            if pipeline.parameters.keys().any(|name| !identifier(name, 64)) {
                return Err("invalid packet pipeline parameter".into());
            }
            if pipeline.strings.len() > 64
                || pipeline
                    .strings
                    .iter()
                    .any(|(name, value)| !identifier(name, 64) || value.len() > 16384)
            {
                return Err("invalid packet pipeline string".into());
            }
        }
        Ok(())
    }
}

fn identifier(value: &str, limit: usize) -> bool {
    !value.is_empty()
        && value.len() <= limit
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn speaker(version: u32) -> PacketPipeline {
        let pad = usize::from(version == 3);
        let mut p = PacketPipeline {
            name: "speaker.encode".into(),
            driver: format!("speaker.encode.v{version}"),
            programs: BTreeMap::new(),
            tensors: [
                ("mel", PipelineDType::F32, vec![(8 + 2 * pad) as u64, 2]),
                ("length", PipelineDType::U32, vec![1]),
                ("embedding", PipelineDType::F32, vec![3]),
            ]
            .into_iter()
            .map(|(role, dtype, shape)| {
                (
                    role.into(),
                    PipelineTensor {
                        name: format!("in.{role}"),
                        dtype,
                        shape,
                    },
                )
            })
            .collect(),
            parameters: BTreeMap::from([
                ("input.min_rows".into(), 2),
                ("input.max_rows".into(), 8),
                ("input.width".into(), 2),
                ("output.width".into(), 3),
            ]),
            strings: BTreeMap::new(),
        };
        if pad > 0 {
            p.parameters.insert("input.reflect_pad".into(), pad as u64);
        }
        if version == 1 {
            p.programs = BTreeMap::from([("encode.r4".into(), 0), ("encode.r8".into(), 1)]);
        } else {
            for n in 2..=8 {
                p.programs.insert(format!("encode.r8.n{n}"), 100 + n);
                if n <= 4 {
                    p.programs.insert(format!("encode.r4.n{n}"), n);
                }
            }
        }
        p
    }

    #[test]
    fn speaker_programs_select_smallest_capacity_for_every_valid_length() {
        for version in [1, 2, 3] {
            let plan = speaker(version).speaker_encoder_plan().unwrap();
            assert_eq!(plan.reflect_pad, usize::from(version == 3));
            assert_eq!((plan.input_width, plan.output_width), (2, 3));
            assert_eq!(plan.program(1), None);
            assert_eq!(plan.program(9), None);
            for n in 2..=8 {
                assert_eq!(
                    plan.program(n),
                    Some(if version == 1 {
                        usize::from(n > 4)
                    } else if n <= 4 {
                        n
                    } else {
                        100 + n
                    })
                );
            }
        }
    }

    #[test]
    fn speaker_plan_rejects_missing_shapes_lengths_and_program_coverage() {
        for mutation in 0..13 {
            let mut p = speaker(3);
            match mutation {
                0 => p.driver = "speaker.encode.v4".into(),
                1 => {
                    p.tensors.remove("length");
                }
                2 => p.tensors.get_mut("length").unwrap().dtype = PipelineDType::F32,
                3 => p.tensors.get_mut("mel").unwrap().shape = vec![8, 2],
                4 => p.tensors.get_mut("embedding").unwrap().shape = vec![1, 3],
                5 => {
                    p.parameters.insert("input.min_rows".into(), 9);
                }
                6 => {
                    p.parameters.insert("input.max_rows".into(), u64::MAX);
                }
                7 => {
                    p.parameters.remove("input.reflect_pad");
                }
                8 => {
                    p.parameters.insert("input.reflect_pad".into(), 2);
                }
                9 => {
                    p.programs.remove("encode.r8.n5");
                }
                10 => {
                    p.programs.insert("encode.r4.n5".into(), 10);
                }
                11 => {
                    p.programs.insert("encode.r08.n5".into(), 10);
                }
                12 => {
                    p.programs.insert("encode.r8".into(), 10);
                }
                _ => unreachable!(),
            }
            assert!(p.speaker_encoder_plan().is_err(), "mutation {mutation}");
        }
        let mut p = speaker(1);
        p.programs.remove("encode.r8");
        assert!(p.speaker_encoder_plan().is_err());
        let mut p = speaker(2);
        p.parameters.insert("input.reflect_pad".into(), 1);
        assert!(p.speaker_encoder_plan().is_err());
    }

    #[test]
    fn codec_sample_count_requires_versioned_scalar_u32() {
        let mut p = PacketPipeline {
            name: "codec.encode".into(),
            driver: "codec.encode.v1".into(),
            programs: BTreeMap::new(),
            tensors: BTreeMap::new(),
            parameters: BTreeMap::new(),
            strings: BTreeMap::new(),
        };
        assert_eq!(p.codec_sample_input(), Ok(false));
        p.driver = "codec.encode.v2".into();
        assert!(p.codec_sample_input().is_err());
        for (dtype, shape, valid) in [
            (PipelineDType::U32, vec![1], true),
            (PipelineDType::F32, vec![1], false),
            (PipelineDType::U32, vec![2], false),
            (PipelineDType::U32, vec![1, 1], false),
        ] {
            p.tensors.insert(
                "samples".into(),
                PipelineTensor {
                    name: "in.samples".into(),
                    dtype,
                    shape,
                },
            );
            assert_eq!(p.codec_sample_input().is_ok(), valid);
        }
        p.driver = "codec.encode.v3".into();
        assert!(p.codec_sample_input().is_err());
    }

    #[test]
    fn validates_programs_and_tensor_geometry() {
        let metadata = PacketPipelines {
            version: VERSION,
            pipelines: vec![PacketPipeline {
                strings: Default::default(),
                name: "transcribe".into(),
                driver: "rnnt.greedy.v1".into(),
                programs: BTreeMap::from([("encoder".into(), 0)]),
                tensors: BTreeMap::from([(
                    "encoder.input".into(),
                    PipelineTensor {
                        name: "in.audio".into(),
                        dtype: PipelineDType::F32,
                        shape: vec![3, 4],
                    },
                )]),
                parameters: BTreeMap::new(),
            }],
        };
        assert!(metadata
            .validate(1, |name| (name == "in.audio").then_some(48))
            .is_ok());
        assert!(metadata.validate(0, |_| Some(48)).is_err());
        assert!(metadata.validate(1, |_| Some(44)).is_err());

        let mut long = metadata;
        long.pipelines[0].programs = (0..65)
            .map(|index| (format!("forward.{index}"), 0))
            .collect();
        assert!(long
            .validate(1, |name| (name == "in.audio").then_some(48))
            .is_ok());

        long.pipelines[0].programs = (0..4096)
            .flat_map(|i| {
                [
                    (format!("forward.{i}"), i),
                    (format!("{CUDA_LINEAR_BF16_F32}{i}"), i),
                ]
            })
            .collect();
        long.pipelines[0]
            .programs
            .extend((0..4096).map(|i| (format!("forward.1.{i}"), i)));
        assert!(long.validate(4096, |_| Some(48)).is_ok());
        long.pipelines[0].programs.insert("extra".into(), 0);
        assert!(long.validate(4096, |_| Some(48)).is_err());
        long.pipelines[0].programs.clear();
        long.pipelines[0].programs.insert("forward.0".into(), 0);

        long.pipelines[0]
            .tensors
            .get_mut("encoder.input")
            .unwrap()
            .shape = vec![u64::MAX, 2];
        assert!(long.validate(1, |_| None).is_err());
    }
}
