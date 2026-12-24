use crate::conv2d::{
    self, Conv2dSpec, Conv2dStage, ConvActivation, ConvKind, ConvLayout, ConvWeight,
};
use crate::pipeline::{
    DenseActivation, DenseF32Stage, DenseLayerNorm, DenseSplit, DenseWeight,
    GroupedAttentionF32Stage, InitializedAddF32Stage, LayerNormF32Stage, PacketPrefix,
    RowStatsF32Stage, ScaledAddF32Stage, TensorRef,
};
use std::collections::BTreeMap;

pub struct AudioEncoderPackets {
    pub prefix: PacketPrefix,
    pub rows: u32,
    pub input: u32,
    pub convolution: u32,
    pub projection: u32,
    pub positioned: u32,
    pub first_norm: u32,
    pub first_qkv: [u32; 3],
    pub first_attention: u32,
    pub first_output: u32,
    pub transformer_output: u32,
    pub output_shape: [u32; 4],
    output_width: u32,
    feature_frames: u32,
    valid_rows: u32,
    groups: u32,
    split_rows: u32,
    /// Utterances packed chunk by chunk (group-table attention) instead of one per capacity.
    packed: bool,
    capacity_programs: BTreeMap<u32, Vec<usize>>,
    packed_programs: BTreeMap<u32, Vec<usize>>,
    frontend: Option<(u32, BTreeMap<String, u64>, [u64; 2])>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioWeightDType {
    Bf16,
    F32,
}

impl AudioEncoderPackets {
    pub fn merge_capacity(&mut self, mut bucket: AudioEncoderPackets) -> Result<(), String> {
        let capacity = bucket.feature_frames;
        let (programs, own) = if bucket.packed {
            (&self.packed_programs, self.packed)
        } else {
            (&self.capacity_programs, !self.packed)
        };
        if capacity == 0
            || (own && capacity >= self.feature_frames)
            || programs.contains_key(&capacity)
            || bucket.rows > self.rows
            || bucket.prefix.model.n_cu != self.prefix.model.n_cu
            || bucket.output_width != self.output_width
            || bucket.prefix.model.target != self.prefix.model.target
            || !bucket.prefix.model.gen.is_empty()
            || bucket.prefix.model.tensors.len() != self.prefix.model.tensors.len()
            || !bucket.capacity_programs.is_empty()
            || !bucket.packed_programs.is_empty()
        {
            return Err("incompatible Qwen audio encoder capacity".into());
        }
        for (base, candidate) in self
            .prefix
            .model
            .tensors
            .iter_mut()
            .zip(&bucket.prefix.model.tensors)
        {
            if base.name != candidate.name || base.bytes < candidate.bytes {
                return Err(format!(
                    "Qwen audio capacity tensor {:?} is incompatible",
                    candidate.name
                ));
            }
            if let Some(init) = &candidate.init {
                match &base.init {
                    Some(existing) if existing.starts_with(init) => {}
                    None if base.bytes == candidate.bytes => base.init = Some(init.clone()),
                    _ => {
                        return Err(format!(
                            "Qwen audio capacity tensor {:?} has different initialization",
                            candidate.name
                        ))
                    }
                }
            }
        }
        let mut programs: Vec<_> = bucket.prefix.model.progs.drain(..).map(Some).collect();
        let mut merged = Vec::with_capacity(bucket.prefix.programs.len());
        for program in bucket.prefix.programs {
            let value = programs
                .get_mut(program)
                .and_then(Option::take)
                .ok_or("Qwen audio capacity program is missing")?;
            let index = self.prefix.model.progs.len();
            self.prefix.model.progs.push(value);
            self.prefix.model.prog_t.push(
                *bucket
                    .prefix
                    .model
                    .prog_t
                    .get(program)
                    .ok_or("Qwen audio capacity program shape is missing")?,
            );
            merged.push(index);
        }
        if bucket.packed {
            self.packed_programs.insert(capacity / 100, merged);
        } else {
            self.capacity_programs.insert(capacity, merged);
        }
        Ok(())
    }

    pub fn bind_checkpoint(
        &self,
        dir: &std::path::Path,
    ) -> Result<packet::devbuild::SectionData, String> {
        use plow_asset::packet_weights::{
            PacketWeights, WeightBinding, WeightDType, WeightSource, WeightTransform,
            SECTION as PW_SECTION, VERSION as PW_VERSION,
        };
        let checkpoint = crate::checkpoint::TensorReader::open(dir)?;
        let mut bindings = Vec::new();
        for tensor in &self.prefix.model.tensors {
            if !tensor.name.starts_with("thinker.audio_tower.") || tensor.init.is_some() {
                continue;
            }
            if let Some(source) = tensor.name.strip_suffix(BLOCKED_ADA_FP8_480X9) {
                let src = checkpoint.weight_source(source)?;
                let elems = checkpoint.elem_count(source)?;
                let row_elems = 480 * 9;
                if elems == 0 || elems % row_elems != 0 {
                    return Err(format!(
                        "tensor {source} elem count {elems} not divisible by {row_elems}"
                    ));
                }
                let out_ch = elems / row_elems;
                let (sources, transform) = if src.dtype == WeightDType::F8E4M3 {
                    let scale =
                        checkpoint
                            .fp8_row_scale_source(source, out_ch)
                            .ok_or_else(|| {
                                format!(
                                    "{source}: F8_E4M3 conv weight missing [{out_ch}] F32 scale"
                                )
                            })?;
                    (
                        vec![src, scale],
                        WeightTransform::BlockConvAdaFp8Prepacked {
                            input_channels: 480,
                            taps: 9,
                        },
                    )
                } else {
                    (
                        vec![src],
                        WeightTransform::BlockConvAdaFp8 {
                            input_channels: 480,
                            taps: 9,
                        },
                    )
                };
                bindings.push(WeightBinding {
                    tensor: tensor.name.clone(),
                    sources,
                    transform,
                });
                continue;
            }
            if let Some(source) = tensor.name.strip_suffix(BLOCKED_480X9) {
                let (dtype, bytes) = checkpoint.tensor_info(source)?;
                if dtype != "BF16" || bytes as u64 != tensor.bytes {
                    return Err(format!(
                        "tensor {source} has dtype {dtype} and {bytes} bytes, expected {} bf16 bytes",
                        tensor.bytes
                    ));
                }
                bindings.push(WeightBinding {
                    tensor: tensor.name.clone(),
                    sources: vec![WeightSource::new(source, WeightDType::Bf16)],
                    transform: WeightTransform::BlockConvBf16 {
                        input_channels: 480,
                        taps: 9,
                    },
                });
                continue;
            }
            if let Some((source, shape)) = tensor.name.split_once(ADA_FP8_NHWC_TAG) {
                let (n_str, k_str) = shape.split_once('x').ok_or_else(|| {
                    format!("malformed Ada FP8 NHWC shape tag in {}", tensor.name)
                })?;
                let n: usize = n_str
                    .parse()
                    .map_err(|_| format!("bad N in {}", tensor.name))?;
                let k: usize = k_str
                    .parse()
                    .map_err(|_| format!("bad K in {}", tensor.name))?;
                if k != 480 * 16 || checkpoint.elem_count(source)? != n * k {
                    return Err(format!(
                        "tensor {source} shape mismatch for NHWC transpose {n}x{k}"
                    ));
                }
                let src = checkpoint.weight_source(source)?;
                let (sources, transform) = if src.dtype == WeightDType::F8E4M3 {
                    let scale = checkpoint.fp8_row_scale_source(source, n).ok_or_else(|| {
                        format!("{source}: F8_E4M3 weight missing [{n}] F32 scale")
                    })?;
                    (
                        vec![src, scale],
                        WeightTransform::RowFp8Prepacked {
                            n,
                            k,
                            row_offset: 0,
                            transpose_inner: Some([480, 16]),
                        },
                    )
                } else {
                    (
                        vec![src],
                        WeightTransform::RowFp8 {
                            n,
                            k,
                            row_offset: 0,
                            transpose_inner: Some([480, 16]),
                        },
                    )
                };
                bindings.push(WeightBinding {
                    tensor: tensor.name.clone(),
                    sources,
                    transform,
                });
                continue;
            }
            if let Some((prefix_name, w_str)) = tensor.name.split_once(ADA_FP8_QKV_TAG) {
                let w: usize = w_str
                    .parse()
                    .map_err(|_| format!("bad W in {}", tensor.name))?;
                let names: Vec<String> = ["q_proj", "k_proj", "v_proj"]
                    .into_iter()
                    .map(|p| format!("{prefix_name}.{p}.weight"))
                    .collect();
                let mut raw_sources = Vec::with_capacity(3);
                let mut prepacked_sources = Vec::with_capacity(6);
                let mut all_prepacked = true;
                for s in &names {
                    if checkpoint.elem_count(s)? != w * w {
                        return Err(format!("tensor {s} elem count != {w}x{w}"));
                    }
                    let ws = checkpoint.weight_source(s)?;
                    if ws.dtype == WeightDType::F8E4M3 {
                        let scale = checkpoint.fp8_row_scale_source(s, w).ok_or_else(|| {
                            format!("{s}: F8_E4M3 weight missing [{w}] F32 scale")
                        })?;
                        prepacked_sources.push(ws.clone());
                        prepacked_sources.push(scale);
                    } else {
                        all_prepacked = false;
                    }
                    raw_sources.push(ws);
                }
                let (sources, transform) = if all_prepacked {
                    (
                        prepacked_sources,
                        WeightTransform::RowFp8Prepacked {
                            n: 3 * w,
                            k: w,
                            row_offset: 0,
                            transpose_inner: None,
                        },
                    )
                } else {
                    (
                        raw_sources,
                        WeightTransform::RowFp8 {
                            n: 3 * w,
                            k: w,
                            row_offset: 0,
                            transpose_inner: None,
                        },
                    )
                };
                bindings.push(WeightBinding {
                    tensor: tensor.name.clone(),
                    sources,
                    transform,
                });
                continue;
            }
            if let Some((prefix_name, w_str)) = tensor.name.split_once(ADA_QKV_BIAS_TAG) {
                let w: usize = w_str
                    .parse()
                    .map_err(|_| format!("bad W in {}", tensor.name))?;
                let names: Vec<String> = ["q_proj", "k_proj", "v_proj"]
                    .into_iter()
                    .map(|p| format!("{prefix_name}.{p}.bias"))
                    .collect();
                let mut sources = Vec::with_capacity(3);
                for s in &names {
                    if checkpoint.elem_count(s)? != w {
                        return Err(format!("tensor {s} bias elem count != {w}"));
                    }
                    sources.push(checkpoint.weight_source(s)?);
                }
                let transform = if sources.iter().all(|s| s.dtype == WeightDType::F32) {
                    WeightTransform::Concat
                } else if sources.iter().all(|s| s.dtype == WeightDType::Bf16) {
                    WeightTransform::WidenBf16ToF32
                } else {
                    WeightTransform::F32
                };
                bindings.push(WeightBinding {
                    tensor: tensor.name.clone(),
                    sources,
                    transform,
                });
                continue;
            }
            if let Some((source, shape)) = tensor.name.split_once(ADA_FP8_ROW_TAG) {
                let (n_str, k_str) = shape
                    .split_once('x')
                    .ok_or_else(|| format!("malformed Ada FP8 shape tag in {}", tensor.name))?;
                let n: usize = n_str
                    .parse()
                    .map_err(|_| format!("bad N in {}", tensor.name))?;
                let k: usize = k_str
                    .parse()
                    .map_err(|_| format!("bad K in {}", tensor.name))?;
                if checkpoint.elem_count(source)? != n * k {
                    return Err(format!(
                        "tensor {source} elem count mismatch for Ada FP8 {n}x{k}"
                    ));
                }
                let src = checkpoint.weight_source(source)?;
                let (sources, transform) = if src.dtype == WeightDType::F8E4M3 {
                    let scale = checkpoint.fp8_row_scale_source(source, n).ok_or_else(|| {
                        format!("{source}: F8_E4M3 weight missing [{n}] F32 scale")
                    })?;
                    (
                        vec![src, scale],
                        WeightTransform::RowFp8Prepacked {
                            n,
                            k,
                            row_offset: 0,
                            transpose_inner: None,
                        },
                    )
                } else {
                    (
                        vec![src],
                        WeightTransform::RowFp8 {
                            n,
                            k,
                            row_offset: 0,
                            transpose_inner: None,
                        },
                    )
                };
                bindings.push(WeightBinding {
                    tensor: tensor.name.clone(),
                    sources,
                    transform,
                });
                continue;
            }
            let (dtype, bytes) = checkpoint.tensor_info(&tensor.name)?;
            let src = checkpoint.weight_source(&tensor.name)?;
            let transform = if bytes as u64 == tensor.bytes
                && matches!(
                    src.dtype,
                    WeightDType::Bf16 | WeightDType::F32 | WeightDType::F16
                ) {
                WeightTransform::Raw
            } else if src.dtype == WeightDType::Bf16 && (bytes as u64) * 2 == tensor.bytes {
                WeightTransform::WidenBf16ToF32
            } else {
                return Err(format!(
                    "tensor {} has dtype {dtype} and {bytes} bytes, expected {} bytes",
                    tensor.name, tensor.bytes
                ));
            };
            bindings.push(WeightBinding {
                tensor: tensor.name.clone(),
                sources: vec![src],
                transform,
            });
        }
        let pw = PacketWeights {
            version: PW_VERSION,
            gguf_file: None,
            bindings,
        };
        pw.validate()?;
        Ok(packet::devbuild::SectionData {
            kind: packet::devbuild::SECT_METADATA,
            name: PW_SECTION.into(),
            data: serde_json::to_vec(&pw).map_err(|e| format!("{PW_SECTION}: {e}"))?,
        })
    }

    pub fn embed_checkpoint(&mut self, dir: &std::path::Path) -> Result<(), String> {
        let checkpoint = crate::checkpoint::TensorReader::open(dir)?;
        self.embed_weights(|name| {
            let (dtype, bytes) = checkpoint.read(name)?;
            let dtype = match dtype {
                "BF16" => AudioWeightDType::Bf16,
                "F32" => AudioWeightDType::F32,
                _ => return Err(format!("{name} has unsupported dtype {dtype}")),
            };
            Ok((dtype, bytes))
        })
    }

    pub fn embed_weights(
        &mut self,
        mut resolve: impl FnMut(&str) -> Result<(AudioWeightDType, Vec<u8>), String>,
    ) -> Result<(), String> {
        for tensor in &mut self.prefix.model.tensors {
            if !tensor.name.starts_with("thinker.audio_tower.") || tensor.init.is_some() {
                continue;
            }
            if let Some(source) = tensor.name.strip_suffix(BLOCKED_ADA_FP8_480X9) {
                let (dtype, bytes) = resolve(source)?;
                let quantized = block_conv_weights_ada_fp8(dtype, &bytes, 480, 9)?;
                if quantized.len() as u64 != tensor.bytes {
                    return Err(format!(
                        "tensor {} quantized to {} bytes, expected {} bytes",
                        tensor.name,
                        quantized.len(),
                        tensor.bytes
                    ));
                }
                tensor.init = Some(quantized);
                continue;
            }
            if let Some(source) = tensor.name.strip_suffix(BLOCKED_480X9) {
                let (dtype, bytes) = resolve(source)?;
                if dtype != AudioWeightDType::Bf16 || bytes.len() as u64 != tensor.bytes {
                    return Err(format!(
                        "tensor {source} has dtype {dtype:?} and {} bytes, expected {} bf16 bytes",
                        bytes.len(),
                        tensor.bytes
                    ));
                }
                tensor.init = Some(block_conv_weights(&bytes, 480, 9));
                continue;
            }
            if let Some((source, shape)) = tensor.name.split_once(ADA_FP8_NHWC_TAG) {
                let (n_str, k_str) = shape.split_once('x').ok_or_else(|| {
                    format!("malformed Ada FP8 NHWC shape tag in {}", tensor.name)
                })?;
                let n: usize = n_str
                    .parse()
                    .map_err(|_| format!("bad N in {}", tensor.name))?;
                let k: usize = k_str
                    .parse()
                    .map_err(|_| format!("bad K in {}", tensor.name))?;
                let (dtype, bytes) = resolve(source)?;
                let elem_bytes = match dtype {
                    AudioWeightDType::Bf16 => 2,
                    AudioWeightDType::F32 => 4,
                };
                if bytes.len() != n * k * elem_bytes || k != 480 * 16 {
                    return Err(format!(
                        "tensor {source} shape mismatch for NHWC transpose {n}x{k}"
                    ));
                }
                // Transpose [N, C=480, F=16] -> [N, F=16, C=480] to match Conv3 packed [B*OW, F=16, C=480]
                let mut transp = vec![0u8; bytes.len()];
                for row in 0..n {
                    for c in 0..480 {
                        for f in 0..16 {
                            let src = (row * 7680 + c * 16 + f) * elem_bytes;
                            let dst = (row * 7680 + f * 480 + c) * elem_bytes;
                            transp[dst..dst + elem_bytes]
                                .copy_from_slice(&bytes[src..src + elem_bytes]);
                        }
                    }
                }
                let quantized = quantize_to_ada_fp8_row(dtype, &transp, n, k);
                if quantized.len() as u64 != tensor.bytes {
                    return Err(format!(
                        "tensor {} quantized to {} bytes, expected {} bytes",
                        tensor.name,
                        quantized.len(),
                        tensor.bytes
                    ));
                }
                tensor.init = Some(quantized);
                continue;
            }
            if let Some((prefix_name, w_str)) = tensor.name.split_once(ADA_FP8_QKV_TAG) {
                let w: usize = w_str
                    .parse()
                    .map_err(|_| format!("bad W in {}", tensor.name))?;
                let mut cat = Vec::new();
                let mut dtype_out = None;
                for proj in ["q_proj", "k_proj", "v_proj"] {
                    let (dt, bytes) = resolve(&format!("{prefix_name}.{proj}.weight"))?;
                    if let Some(prev) = dtype_out {
                        if prev != dt {
                            return Err(format!("mixed dtypes in fused QKV {prefix_name}"));
                        }
                    } else {
                        dtype_out = Some(dt);
                    }
                    cat.extend_from_slice(&bytes);
                }
                let dtype = dtype_out.unwrap();
                let quantized = quantize_to_ada_fp8_row(dtype, &cat, 3 * w, w);
                if quantized.len() as u64 != tensor.bytes {
                    return Err(format!(
                        "tensor {} quantized to {} bytes, expected {} bytes",
                        tensor.name,
                        quantized.len(),
                        tensor.bytes
                    ));
                }
                tensor.init = Some(quantized);
                continue;
            }
            if let Some((prefix_name, w_str)) = tensor.name.split_once(ADA_QKV_BIAS_TAG) {
                let w: usize = w_str
                    .parse()
                    .map_err(|_| format!("bad W in {}", tensor.name))?;
                let mut out = Vec::with_capacity(3 * w * 4);
                for proj in ["q_proj", "k_proj", "v_proj"] {
                    let (dt, bytes) = resolve(&format!("{prefix_name}.{proj}.bias"))?;
                    match dt {
                        AudioWeightDType::F32 => out.extend_from_slice(&bytes),
                        AudioWeightDType::Bf16 => {
                            for c in bytes.chunks_exact(2) {
                                let bits = u32::from(u16::from_le_bytes([c[0], c[1]])) << 16;
                                out.extend_from_slice(&bits.to_le_bytes());
                            }
                        }
                    }
                }
                if out.len() as u64 != tensor.bytes {
                    return Err(format!(
                        "tensor {} bias len {} != expected {}",
                        tensor.name,
                        out.len(),
                        tensor.bytes
                    ));
                }
                tensor.init = Some(out);
                continue;
            }
            if let Some((source, shape)) = tensor.name.split_once(ADA_FP8_ROW_TAG) {
                let (n_str, k_str) = shape
                    .split_once('x')
                    .ok_or_else(|| format!("malformed Ada FP8 shape tag in {}", tensor.name))?;
                let n: usize = n_str
                    .parse()
                    .map_err(|_| format!("bad N in {}", tensor.name))?;
                let k: usize = k_str
                    .parse()
                    .map_err(|_| format!("bad K in {}", tensor.name))?;
                let (dtype, bytes) = resolve(source)?;
                let expected = match dtype {
                    AudioWeightDType::Bf16 => n * k * 2,
                    AudioWeightDType::F32 => n * k * 4,
                };
                if bytes.len() != expected {
                    return Err(format!(
                        "tensor {source} has dtype {dtype:?} and {} bytes, expected {expected} bytes for {n}x{k}",
                        bytes.len()
                    ));
                }
                let quantized = quantize_to_ada_fp8_row(dtype, &bytes, n, k);
                if quantized.len() as u64 != tensor.bytes {
                    return Err(format!(
                        "tensor {} quantized to {} bytes, expected {} bytes",
                        tensor.name,
                        quantized.len(),
                        tensor.bytes
                    ));
                }
                tensor.init = Some(quantized);
                continue;
            }
            let (dtype, bytes) = resolve(&tensor.name)?;
            let converted = match dtype {
                AudioWeightDType::Bf16 if bytes.len() as u64 == tensor.bytes => bytes,
                AudioWeightDType::Bf16 if (bytes.len() as u64) * 2 == tensor.bytes => bytes
                    .chunks_exact(2)
                    .flat_map(|bytes| {
                        let bits = u32::from(u16::from_le_bytes([bytes[0], bytes[1]])) << 16;
                        bits.to_le_bytes()
                    })
                    .collect(),
                AudioWeightDType::F32 if bytes.len() as u64 == tensor.bytes => bytes,
                _ => {
                    return Err(format!(
                        "tensor {} has dtype {dtype:?} and {} bytes, expected {} bytes",
                        tensor.name,
                        bytes.len(),
                        tensor.bytes
                    ))
                }
            };
            tensor.init = Some(converted);
        }
        Ok(())
    }

    pub fn pipeline_section(
        &self,
        feature_frames: u32,
    ) -> Result<packet::devbuild::SectionData, String> {
        use plow_asset::packet_pipeline::{PacketPipelines, PipelineDType};

        if qwen_audio_rows(feature_frames) != self.rows {
            return Err("Qwen audio pipeline capacity does not match its output rows".into());
        }
        let mut section = self.prefix.forward_pipeline_section(
            "audio.encode",
            PipelineDType::F32,
            PipelineDType::F32,
            vec![u64::from(self.rows), u64::from(self.output_width)],
        )?;
        let mut metadata: PacketPipelines =
            serde_json::from_slice(&section.data).map_err(|error| error.to_string())?;
        let pipeline = metadata
            .pipelines
            .first_mut()
            .ok_or("Qwen audio packet has no pipeline")?;
        let own = if self.packed {
            format!("packed.{}", feature_frames / 100)
        } else {
            format!("forward.{feature_frames}")
        };
        for (stage, &program) in self.prefix.programs.iter().enumerate() {
            pipeline
                .programs
                .insert(format!("{own}.{stage}"), program as u32);
        }
        for (&capacity, programs) in &self.capacity_programs {
            for (stage, &program) in programs.iter().enumerate() {
                pipeline
                    .programs
                    .insert(format!("forward.{capacity}.{stage}"), program as u32);
            }
        }
        // `packed.{chunks}.{stage}`: utterances packed chunk by chunk, with the `groups` table.
        for (&chunks, programs) in &self.packed_programs {
            for (stage, &program) in programs.iter().enumerate() {
                pipeline
                    .programs
                    .insert(format!("packed.{chunks}.{stage}"), program as u32);
            }
        }
        if self.packed {
            // The unbucketed forward sequence is the largest single-utterance capacity.
            let (_, largest) = self
                .capacity_programs
                .last_key_value()
                .ok_or("packed Qwen audio packet has no single-utterance capacity")?;
            for (stage, &program) in largest.iter().enumerate() {
                pipeline
                    .programs
                    .insert(format!("forward.{stage}"), program as u32);
            }
        }
        pipeline
            .parameters
            .insert("input_frames".into(), u64::from(feature_frames));
        pipeline
            .parameters
            .insert("output_rows".into(), u64::from(self.rows));
        pipeline.parameters.insert("feature_bins".into(), 128);
        pipeline
            .parameters
            .insert("output_width".into(), u64::from(self.output_width));
        pipeline.parameters.insert("qwen_audio_graph_v1".into(), 1);
        pipeline.parameters.insert(
            "attention.window_rows".into(),
            u64::from(self.output_shape[3] * 8),
        );
        pipeline.tensors.insert(
            "valid_rows".into(),
            plow_asset::packet_pipeline::PipelineTensor {
                name: self.prefix.model.tensors[self.valid_rows as usize]
                    .name
                    .clone(),
                dtype: PipelineDType::U32,
                shape: vec![1],
            },
        );
        pipeline.tensors.insert(
            "split_rows".into(),
            plow_asset::packet_pipeline::PipelineTensor {
                name: self.prefix.model.tensors[self.split_rows as usize]
                    .name
                    .clone(),
                dtype: PipelineDType::U32,
                shape: vec![self.prefix.model.tensors[self.split_rows as usize].bytes / 4],
            },
        );
        pipeline.tensors.insert(
            "groups".into(),
            plow_asset::packet_pipeline::PipelineTensor {
                name: self.prefix.model.tensors[self.groups as usize].name.clone(),
                dtype: PipelineDType::U32,
                shape: vec![self.prefix.model.tensors[self.groups as usize].bytes / 4],
            },
        );
        if let Some((tensor, parameters, shape)) = &self.frontend {
            pipeline
                .parameters
                .extend(parameters.iter().map(|(k, v)| (k.clone(), *v)));
            pipeline.tensors.insert(
                "audio.frontend.filterbank".into(),
                plow_asset::packet_pipeline::PipelineTensor {
                    name: self.prefix.model.tensors[*tensor as usize].name.clone(),
                    dtype: PipelineDType::F32,
                    shape: shape.to_vec(),
                },
            );
        }
        section.data = serde_json::to_vec(&metadata).map_err(|error| error.to_string())?;
        Ok(section)
    }

    /// Embed the host frontend (its parameters and filterbank) in the encoder packet.
    pub fn embed_frontend(&mut self, frontend: WhisperFrontend) {
        let bytes: Vec<u8> = frontend
            .filterbank
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let tensor = self.prefix.model.tensors.len() as u32;
        self.prefix
            .model
            .tensors
            .push(packet::devbuild::TensorDecl {
                name: "const.audio.log_mel_filterbank".into(),
                bytes: bytes.len() as u64,
                init: Some(bytes),
            });
        self.frontend = Some((
            tensor,
            frontend.parameters,
            [u64::from(frontend.bins), u64::from(frontend.spectrum_bins)],
        ));
    }
}

/// Name suffix of a conv weight stored as [`ConvWeight::Bf16Blocked`] (480 input channels, 9 taps).
const BLOCKED_480X9: &str = "#cb16";
/// Name suffix of a conv weight stored as [`ConvWeight::AdaFp8Blocked`] (480 input channels, 9 taps).
const BLOCKED_ADA_FP8_480X9: &str = "#cb32fp8";
/// Name suffix of a linear weight stored as Ada Row-wise FP8 E4M3 (`#fp8r:<N>x<K>`).
const ADA_FP8_ROW_TAG: &str = "#fp8r:";
/// Name suffix of `conv_out.weight` pre-transposed `[N, 480, 16] -> [N, 16, 480]` and quantized to Ada FP8.
const ADA_FP8_NHWC_TAG: &str = "#fp8r_nhwc:";
/// Name suffix of fused `[q_proj; k_proj; v_proj]` weight quantized to Ada FP8 (`#fp8r_qkv:<W>`).
const ADA_FP8_QKV_TAG: &str = "#fp8r_qkv:";
/// Name suffix of fused `[q_proj; k_proj; v_proj]` bias as F32 (`#qkv_bias:<W>`).
const ADA_QKV_BIAS_TAG: &str = "#qkv_bias:";

pub(crate) fn ada_fp8_row_bytes(n: u32, k: u32) -> u64 {
    let q = (u64::from(n) * u64::from(k) + 15) & !15;
    q + u64::from(n) * 4
}

fn ada_fp8_act_bytes(rows: u32, cols: u32) -> u64 {
    let q = (u64::from(rows) * u64::from(cols) + 15) & !15;
    q + u64::from(rows) * u64::from(cols / 128) * 4
}

pub(crate) fn f32_to_e4m3fn(v: f32) -> u8 {
    let clamped = v.clamp(-448.0, 448.0);
    let bits = clamped.to_bits();
    let sign = ((bits >> 31) as u8) << 7;
    let abs_bits = bits & 0x7fff_ffff;
    if abs_bits == 0 {
        return sign;
    }
    let exp = ((abs_bits >> 23) & 0xff) as i32 - 127;
    let mant = abs_bits & 0x7f_ffff;
    if exp < -6 {
        let q = (clamped.abs() * 512.0).round_ties_even() as u32;
        return if q >= 8 {
            sign | 0x08
        } else {
            sign | (q as u8)
        };
    }
    let e_biased = (exp + 7) as u32;
    let frac = mant >> 20;
    let rem = mant & 0xf_ffff;
    let round_up = rem > 0x8_0000 || (rem == 0x8_0000 && (frac & 1) != 0);
    let mut code = (e_biased << 3) | frac;
    if round_up {
        code += 1;
    }
    if code > 0x7e {
        code = 0x7e;
    }
    sign | (code as u8)
}

fn quantize_to_ada_fp8_row(dtype: AudioWeightDType, bytes: &[u8], n: usize, k: usize) -> Vec<u8> {
    let scale_off = (n * k + 15) & !15;
    let mut out = vec![0u8; scale_off + n * 4];
    let elem_bytes = match dtype {
        AudioWeightDType::Bf16 => 2,
        AudioWeightDType::F32 => 4,
    };
    let read_f32 = |chunk: &[u8]| -> f32 {
        match dtype {
            AudioWeightDType::Bf16 => {
                f32::from_bits(u32::from(u16::from_le_bytes([chunk[0], chunk[1]])) << 16)
            }
            AudioWeightDType::F32 => f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]),
        }
    };
    for r in 0..n {
        let row = &bytes[r * k * elem_bytes..(r + 1) * k * elem_bytes];
        let mut amax = 0.0f32;
        for c in 0..k {
            amax = amax.max(read_f32(&row[c * elem_bytes..(c + 1) * elem_bytes]).abs());
        }
        let scale = if amax > 0.0 { amax / 448.0 } else { 0.0 };
        let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        for c in 0..k {
            let v = read_f32(&row[c * elem_bytes..(c + 1) * elem_bytes]);
            out[r * k + c] = f32_to_e4m3fn(v * inv);
        }
        out[scale_off + r * 4..scale_off + (r + 1) * 4].copy_from_slice(&scale.to_le_bytes());
    }
    out
}

/// Quantize `[out][in][taps]` bf16/f32 conv weights to Ada FP8 `[out][in / 32][tap][32]`
/// plus `[out]` f32 per-channel scales (aligned to 16B).
fn block_conv_weights_ada_fp8(
    dtype: AudioWeightDType,
    bytes: &[u8],
    input_channels: usize,
    taps: usize,
) -> Result<Vec<u8>, String> {
    let elem_bytes = match dtype {
        AudioWeightDType::Bf16 => 2,
        AudioWeightDType::F32 => 4,
    };
    let row_elems = input_channels * taps;
    let row_bytes = row_elems * elem_bytes;
    if bytes.len() % row_bytes != 0 {
        return Err(format!(
            "conv weight byte length {} is not a multiple of {row_bytes}",
            bytes.len()
        ));
    }
    let out_channels = bytes.len() / row_bytes;
    let scale_off = (out_channels * row_elems + 15) & !15;
    let mut out = vec![0u8; scale_off + out_channels * 4];
    let read_f32 = |chunk: &[u8], idx: usize| -> f32 {
        match dtype {
            AudioWeightDType::Bf16 => {
                let bits =
                    u32::from(u16::from_le_bytes([chunk[2 * idx], chunk[2 * idx + 1]])) << 16;
                f32::from_bits(bits)
            }
            AudioWeightDType::F32 => f32::from_le_bytes([
                chunk[4 * idx],
                chunk[4 * idx + 1],
                chunk[4 * idx + 2],
                chunk[4 * idx + 3],
            ]),
        }
    };
    for (n, src) in bytes.chunks_exact(row_bytes).enumerate() {
        let mut amax = 0.0f32;
        for idx in 0..row_elems {
            amax = amax.max(read_f32(src, idx).abs());
        }
        let scale = (amax / 448.0).max(1e-12);
        let inv = 1.0 / scale;
        let dst = &mut out[n * row_elems..(n + 1) * row_elems];
        for channel in 0..input_channels {
            for tap in 0..taps {
                let v = read_f32(src, channel * taps + tap);
                let to = (channel / 32 * taps + tap) * 32 + channel % 32;
                dst[to] = f32_to_e4m3fn(v * inv);
            }
        }
        out[scale_off + n * 4..scale_off + (n + 1) * 4].copy_from_slice(&scale.to_le_bytes());
    }
    Ok(out)
}

/// bf16 `[out][in][taps]` to `[out][in / 16][tap][16]`.
fn block_conv_weights(bytes: &[u8], input_channels: usize, taps: usize) -> Vec<u8> {
    let mut blocked = vec![0; bytes.len()];
    for (src, dst) in bytes
        .chunks_exact(input_channels * taps * 2)
        .zip(blocked.chunks_exact_mut(input_channels * taps * 2))
    {
        for channel in 0..input_channels {
            for tap in 0..taps {
                let from = (channel * taps + tap) * 2;
                let to = ((channel / 16 * taps + tap) * 16 + channel % 16) * 2;
                dst[to..to + 2].copy_from_slice(&src[from..from + 2]);
            }
        }
    }
    blocked
}

/// The audio tower's widths; every Qwen3-ASR size shares the conv front end and 64-wide heads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AudioDims {
    pub width: u32,
    pub ffn_width: u32,
    pub layers: u32,
    pub output_width: u32,
}

impl AudioDims {
    pub const QWEN3_ASR_1_7B: Self = Self {
        width: 1024,
        ffn_width: 4096,
        layers: 24,
        output_width: 2048,
    };

    /// `thinker_config.audio_config` of a checkpoint's `config.json`.
    pub fn from_checkpoint(checkpoint: &std::path::Path) -> Result<Self, String> {
        let path = checkpoint.join("config.json");
        let text =
            std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let config: serde_json::Value =
            serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        let audio = &config["thinker_config"]["audio_config"];
        let field = |key: &str| {
            audio[key]
                .as_u64()
                .and_then(|v| u32::try_from(v).ok())
                .ok_or_else(|| format!("{}: audio_config.{key} missing", path.display()))
        };
        let dims = Self {
            width: field("d_model")?,
            ffn_width: field("encoder_ffn_dim")?,
            layers: field("encoder_layers")?,
            output_width: field("output_dim")?,
        };
        if field("encoder_attention_heads")? * 64 != dims.width || dims.layers == 0 {
            return Err(format!(
                "{}: audio tower is not 64-wide heads",
                path.display()
            ));
        }
        Ok(dims)
    }
}

pub fn lower_audio_encoder(
    feature_frames: u32,
    n_cu: u32,
    dims: AudioDims,
) -> Result<AudioEncoderPackets, String> {
    if !(50..=3000).contains(&feature_frames) {
        return Err("invalid Qwen audio encoder geometry".into());
    }
    lower(feature_frames, n_cu, false, AudioLowering::default(), dims)
}

/// bf16-storage choices of the lowering, off by default (each needs its kernels on the target).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AudioLowering {
    /// `PLOW_ASR_DENSE_CONTINUOUS`: every dense sums K in one k16 chain
    /// ([`DenseSplit::Continuous`]) in the packed and the single-utterance programs alike, in
    /// place of the split-K sum and its per-row reference in packed launches.
    pub continuous_dense: bool,
    /// `PLOW_ASR_CONV_BF16`: conv2 / conv3 weights as [`ConvWeight::Bf16Blocked`] (the same
    /// values and sums as the FP32-stored ones).
    pub conv_bf16: bool,
    /// `PLOW_ASR_AUDIO_ADA_FP8`: Ada (`sm_89`) Row-wise FP8 E4M3 weights + Block-128 FP8
    /// activations (`Q8GemmF32` path 0x80) with fused LN->FP8, GELU->FP8 and residual adds.
    pub ada_fp8: bool,
}

/// One encoder capacity rung: a packed bucket of 100-frame chunks or a single-utterance bucket.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioBucket {
    Packed(u32),
    Single(u32),
}

impl AudioBucket {
    pub fn feature_frames(self) -> u32 {
        match self {
            AudioBucket::Packed(chunks) => chunks * 100,
            AudioBucket::Single(frames) => frames,
        }
    }

    pub fn lower(self, n_cu: u32, dims: AudioDims) -> Result<AudioEncoderPackets, String> {
        self.lower_with(n_cu, dims, AudioLowering::default())
    }

    pub fn lower_with(
        self,
        n_cu: u32,
        dims: AudioDims,
        lowering: AudioLowering,
    ) -> Result<AudioEncoderPackets, String> {
        let frames = self.feature_frames();
        let packed = matches!(self, AudioBucket::Packed(_));
        if if packed {
            !(100..=102_400).contains(&frames)
        } else {
            !(50..=3000).contains(&frames)
        } {
            return Err("invalid Qwen audio encoder geometry".into());
        }
        lower(frames, n_cu, packed, lowering, dims)
    }
}

/// The encoder rungs in lowering order: the packed buckets at most `max_chunks` chunks
/// (`PLOW_ASR_PACKED_MAX_CHUNKS`), then the single-utterance capacities. The first rung is the
/// base program and the rest merge into it, so a capacity is never both.
pub fn audio_buckets(packed: &[u32], single: &[u32], max_chunks: Option<u32>) -> Vec<AudioBucket> {
    let max_chunks = max_chunks.unwrap_or(u32::MAX);
    packed
        .iter()
        .filter(|&&chunks| chunks <= max_chunks)
        .map(|&chunks| AudioBucket::Packed(chunks))
        .chain(single.iter().map(|&frames| AudioBucket::Single(frames)))
        .collect()
}

/// `chunks` 100-frame chunks of any number of utterances, each starting on a chunk; the `groups`
/// table lists every utterance's attention windows `(first row, valid rows)`.
pub fn lower_packed_audio_encoder(
    chunks: u32,
    n_cu: u32,
    dims: AudioDims,
) -> Result<AudioEncoderPackets, String> {
    if chunks == 0 || chunks > 1024 {
        return Err("invalid packed Qwen audio encoder geometry".into());
    }
    lower(chunks * 100, n_cu, true, AudioLowering::default(), dims)
}

fn lower(
    feature_frames: u32,
    n_cu: u32,
    packed: bool,
    lowering: AudioLowering,
    dims: AudioDims,
) -> Result<AudioEncoderPackets, String> {
    let AudioDims {
        width,
        ffn_width,
        layers,
        output_width,
    } = dims;
    if n_cu == 0 {
        return Err("invalid Qwen audio encoder geometry".into());
    }
    let chunks = feature_frames.div_ceil(100);
    let chunk_frames = feature_frames.min(100);
    if lowering.ada_fp8 {
        if width % 128 != 0 || ffn_width % 128 != 0 || output_width % 128 != 0 {
            return Err(format!(
                "PLOW_ASR_AUDIO_ADA_FP8 requires 128-aligned dims (got width={width}, ffn={ffn_width}, out={output_width})"
            ));
        }
        return lower_ada_fp8_full(feature_frames, chunks, chunk_frames, n_cu, packed, dims);
    }
    let blocked = |index: usize| lowering.conv_bf16 && index > 0;
    let names: Vec<_> = (1..=3)
        .map(|index| {
            (
                if blocked(index - 1) {
                    format!("thinker.audio_tower.conv2d{index}.weight{BLOCKED_480X9}")
                } else {
                    format!("thinker.audio_tower.conv2d{index}.weight")
                },
                format!("thinker.audio_tower.conv2d{index}.bias"),
            )
        })
        .collect();
    let stages: Vec<_> = names
        .iter()
        .enumerate()
        .map(|(index, (weight, bias))| Conv2dStage {
            weight,
            bias,
            kernel: 3,
            stride: 2,
            width_stride: 0,
            pad_before: 1,
            pad_after: 1,
            input_channels: if index == 0 { 1 } else { 480 },
            output_channels: 480,
            kind: ConvKind::Standard,
            activation: ConvActivation::GeluErfBf16,
            output_layout: ConvLayout::ChannelsFramesWidth,
            weight_type: if blocked(index) {
                ConvWeight::Bf16Blocked
            } else {
                ConvWeight::Bf16InF32
            },
        })
        .collect();
    let packets = conv2d::lower(
        Conv2dSpec {
            batches: chunks,
            input_frames: 128,
            input_width: chunk_frames,
            input_channels: 1,
            input_layout: ConvLayout::ChannelsFramesWidth,
        },
        &stages,
        n_cu,
    )?;
    let input = packets.input;
    let convolution = packets.output;
    let output_shape = [
        chunks,
        packets.output_channels,
        packets.output_frames,
        packets.output_width,
    ];
    let rows = qwen_audio_rows(feature_frames);
    let mut prefix = packets.pack_ncfw_rows(rows)?;
    let mut builder = packet::devbuild::Builder::new(prefix.model.n_cu);
    builder.set_tensor_dedup(true);
    builder.adopt_tensors(std::mem::take(&mut prefix.model.tensors));
    let valid_rows = builder.tensor("in.qwen.audio_valid_rows", 4);
    // At most one window per chunk (an utterance takes at least one).
    let groups = builder.tensor("in.qwen.audio_groups", 4 * (1 + 2 * u64::from(chunks)));
    // Per row: the rows of its utterance's single-utterance capacity, whose split-K it reproduces.
    let split_rows = builder.tensor("in.qwen.audio_split_rows", 4 * u64::from(rows));
    let attention_rows = if packed { groups } else { valid_rows };
    let split = if lowering.continuous_dense {
        DenseSplit::Continuous
    } else if packed {
        DenseSplit::Reference(split_rows)
    } else {
        DenseSplit::Parallel
    };
    prefix.model.tensors = builder.tensors();
    prefix = prefix.append_dense_f32(
        rows,
        DenseF32Stage {
            output: "act.qwen.conv_projection",
            weight: "thinker.audio_tower.conv_out.weight",
            bias: None,
            input_width: 7680,
            output_width: width,
            activation: DenseActivation::None,
            round_bf16: true,
            weight_type: DenseWeight::Bf16,
            input_bf16_exact: true,
            layer_norm: None,
            split,
        },
    )?;
    let projection = prefix.output;
    let positions = qwen_positions(rows as usize, width as usize, output_shape[3] as usize);
    prefix = prefix.append_initialized_add_f32(InitializedAddF32Stage {
        output: "act.qwen.positioned",
        addend: "const.qwen.audio_position",
        values: &positions,
        scale: 1.0,
        round_bf16: true,
    })?;
    let positioned = prefix.output;
    prefix = prefix.append_layer_norm_f32(
        rows,
        LayerNormF32Stage {
            output: "act.qwen.layers.0.self_attn_norm",
            gamma: Some("thinker.audio_tower.layers.0.self_attn_layer_norm.weight"),
            beta: Some("thinker.audio_tower.layers.0.self_attn_layer_norm.bias"),
            width,
            epsilon: 1e-5,
            round_bf16: true,
            ordered_statistics: true,
        },
    )?;
    let first_norm = prefix.output;
    let mut first_qkv = [0; 3];
    for (index, name) in ["q_proj", "k_proj", "v_proj"].into_iter().enumerate() {
        prefix = prefix.append_dense_f32_from(
            first_norm,
            rows,
            DenseF32Stage {
                output: match index {
                    0 => "act.qwen.layers.0.query",
                    1 => "act.qwen.layers.0.key",
                    _ => "act.qwen.layers.0.value",
                },
                weight: &format!("thinker.audio_tower.layers.0.self_attn.{name}.weight"),
                bias: Some(&format!(
                    "thinker.audio_tower.layers.0.self_attn.{name}.bias"
                )),
                input_width: width,
                output_width: width,
                activation: DenseActivation::None,
                round_bf16: true,
                weight_type: DenseWeight::Bf16,
                input_bf16_exact: true,
                layer_norm: None,
                split,
            },
        )?;
        first_qkv[index] = prefix.output;
    }
    prefix = prefix.append_grouped_attention_f32(
        first_qkv[0],
        first_qkv[1],
        first_qkv[2],
        rows,
        GroupedAttentionF32Stage {
            output: "act.qwen.layers.0.attention",
            valid_rows: Some(attention_rows),
            group_table: packed,
            width,
            head_width: 64,
            group_rows: output_shape[3] * 8,
            round_score_bf16: false,
            round_probability_bf16: true,
            round_output_bf16: true,
        },
    )?;
    let first_attention = prefix.output;
    prefix = prefix.append_dense_f32(
        rows,
        DenseF32Stage {
            output: "act.qwen.layers.0.attention_projection",
            weight: "thinker.audio_tower.layers.0.self_attn.out_proj.weight",
            bias: Some("thinker.audio_tower.layers.0.self_attn.out_proj.bias"),
            input_width: width,
            output_width: width,
            activation: DenseActivation::None,
            round_bf16: true,
            weight_type: DenseWeight::Bf16,
            input_bf16_exact: true,
            layer_norm: None,
            split,
        },
    )?;
    let attention_projection = prefix.output;
    prefix = prefix.append_scaled_add_f32(
        positioned,
        attention_projection,
        rows * width,
        ScaledAddF32Stage {
            output: "act.qwen.layers.0.attention_residual",
            scale: 1.0,
            round_bf16: true,
        },
    )?;
    let attention_residual = prefix.output;
    prefix = prefix.append_layer_norm_f32(
        rows,
        LayerNormF32Stage {
            output: "act.qwen.layers.0.final_norm",
            gamma: Some("thinker.audio_tower.layers.0.final_layer_norm.weight"),
            beta: Some("thinker.audio_tower.layers.0.final_layer_norm.bias"),
            width,
            epsilon: 1e-5,
            round_bf16: true,
            ordered_statistics: true,
        },
    )?;
    prefix = prefix.append_dense_f32(
        rows,
        DenseF32Stage {
            output: "act.qwen.layers.0.fc1",
            weight: "thinker.audio_tower.layers.0.fc1.weight",
            bias: Some("thinker.audio_tower.layers.0.fc1.bias"),
            input_width: width,
            output_width: ffn_width,
            activation: DenseActivation::GeluErfBf16,
            round_bf16: true,
            weight_type: DenseWeight::Bf16,
            input_bf16_exact: true,
            layer_norm: None,
            split,
        },
    )?;
    prefix = prefix.append_dense_f32(
        rows,
        DenseF32Stage {
            output: "act.qwen.layers.0.fc2",
            weight: "thinker.audio_tower.layers.0.fc2.weight",
            bias: Some("thinker.audio_tower.layers.0.fc2.bias"),
            input_width: ffn_width,
            output_width: width,
            activation: DenseActivation::None,
            round_bf16: true,
            weight_type: DenseWeight::Bf16,
            input_bf16_exact: true,
            layer_norm: None,
            split,
        },
    )?;
    let fc2 = prefix.output;
    prefix = prefix.append_scaled_add_f32(
        attention_residual,
        fc2,
        rows * width,
        ScaledAddF32Stage {
            output: "act.qwen.layers.0.output",
            scale: 1.0,
            round_bf16: true,
        },
    )?;
    let first_output = prefix.output;
    prefix = append_audio_transformer_layers(
        prefix,
        AudioTransformerSpec {
            rows,
            width,
            ffn_width,
            head_width: 64,
            group_rows: output_shape[3] * 8,
            valid_rows: Some(attention_rows),
            group_table: packed,
            split,
            first_layer: 1,
            layers: layers - 1,
            weight_prefix: "thinker.audio_tower",
            activation_prefix: "act.qwen",
            fuse_layer_norm: false,
        },
    )?;
    let transformer_output = prefix.output;
    prefix = prefix.append_layer_norm_f32(
        rows,
        LayerNormF32Stage {
            output: "act.qwen.ln_post",
            gamma: Some("thinker.audio_tower.ln_post.weight"),
            beta: Some("thinker.audio_tower.ln_post.bias"),
            width,
            epsilon: 1e-5,
            round_bf16: true,
            ordered_statistics: true,
        },
    )?;
    prefix = prefix.append_dense_f32(
        rows,
        DenseF32Stage {
            output: "act.qwen.proj1",
            weight: "thinker.audio_tower.proj1.weight",
            bias: Some("thinker.audio_tower.proj1.bias"),
            input_width: width,
            output_width: width,
            activation: DenseActivation::GeluErfBf16,
            round_bf16: true,
            weight_type: DenseWeight::Bf16,
            input_bf16_exact: true,
            layer_norm: None,
            split,
        },
    )?;
    prefix = prefix.append_dense_f32(
        rows,
        DenseF32Stage {
            output: "act.qwen.audio_features",
            weight: "thinker.audio_tower.proj2.weight",
            bias: Some("thinker.audio_tower.proj2.bias"),
            input_width: width,
            output_width,
            activation: DenseActivation::None,
            round_bf16: true,
            weight_type: DenseWeight::Bf16,
            input_bf16_exact: true,
            layer_norm: None,
            split,
        },
    )?;
    fuse_programs(&mut prefix, FUSED_OPS)?;
    Ok(AudioEncoderPackets {
        rows,
        input,
        convolution,
        projection,
        positioned,
        first_norm,
        first_qkv,
        first_attention,
        first_output,
        transformer_output,
        output_shape,
        output_width,
        feature_frames,
        valid_rows,
        groups,
        split_rows,
        packed,
        capacity_programs: BTreeMap::new(),
        packed_programs: BTreeMap::new(),
        frontend: None,
        prefix,
    })
}

/// Ada (`sm_89`) Wave 2 FP8 audio encoder:
/// - NHWC FP8 Conv1 -> BN=160 cp.async Conv2 -> Direct Packed Row-Order FP8 Conv3 (zero PackNcfwRows!)
/// - Pre-transposed FP8 `conv_out`, vectorized `float4` pos add, Per-Row FP8 LayerNorm,
///   1-launch fused FP16 QKV + BF16 TC GroupedAttention + quant-only Per-Row FP8 `out_proj`,
///   and 100% strongly-typed `packet::typed_abi::*` instruction emitters.
fn lower_ada_fp8_full(
    feature_frames: u32,
    chunks: u32,
    chunk_frames: u32,
    n_cu: u32,
    packed: bool,
    dims: AudioDims,
) -> Result<AudioEncoderPackets, String> {
    use packet::dev::{
        DevOp, SPEECH_GA_FUSED_QKV_F16, SPEECH_GEMM_PATH_ACT_IN, SPEECH_GEMM_PATH_ACT_OUT,
        SPEECH_GEMM_PATH_FP8_ROW, SPEECH_GEMM_PATH_FP8_ROW_IN, SPEECH_GEMM_PATH_OUT_F16,
        SPEECH_LN_OUT_FP8_ROW, TENSOR_NONE,
    };
    use packet::typed_abi::{
        SpeechConv2dArgs, SpeechGroupedAttentionArgs, SpeechLayerNormArgs, SpeechQ8GemmArgs,
        SpeechRmsNormFp8Args, SpeechScaledAddArgs,
    };
    let AudioDims {
        width,
        ffn_width,
        layers,
        output_width,
    } = dims;
    let all_cus: Vec<u32> = (0..n_cu).collect();
    let f1 = 64u32;
    let w1 = chunk_frames.div_ceil(2);
    let f2 = 32u32;
    let w2 = w1.div_ceil(2);
    let f3 = 16u32;
    let w3 = w2.div_ceil(2);
    let output_shape = [chunks, 480, f3, w3];
    let rows = qwen_audio_rows(feature_frames);
    let conv_rows = chunks * w3; // >= rows; matches Conv3 packed row count & Per-Row FP8 scale offset

    let row_bytes = u64::from(rows) * u64::from(width) * 4;
    let h0_bytes = u64::from(conv_rows) * u64::from(width) * 4;
    let ln_fp8_bytes = ada_fp8_row_bytes(rows, width);
    let ffn_fp8_bytes = ada_fp8_act_bytes(rows, ffn_width);
    let proj1_fp8_bytes = ada_fp8_act_bytes(rows, width);
    let qkv_f16_bytes = u64::from(rows) * u64::from(3 * width) * 2;
    let out_bytes = u64::from(rows) * u64::from(output_width) * 4;

    let mut b = packet::devbuild::Builder::new(n_cu);
    b.set_tensor_dedup(true);

    // Input & runtime control tensors
    let input = b.tensor(
        "in.conv2d.input",
        u64::from(chunks) * 128 * u64::from(chunk_frames) * 4,
    );
    let valid_rows = b.tensor("in.qwen.audio_valid_rows", 4);
    let groups = b.tensor("in.qwen.audio_groups", 4 * (1 + 2 * u64::from(chunks)));
    let split_rows = b.tensor("in.qwen.audio_split_rows", 4 * u64::from(rows));
    let attention_rows = if packed { groups } else { valid_rows };

    // NHWC FP8 conv stem weights & 4x smaller activation buffers
    let conv1_w = b.tensor("thinker.audio_tower.conv2d1.weight", 480 * 9 * 4);
    let conv1_b = b.tensor("thinker.audio_tower.conv2d1.bias", 480 * 4);
    let conv2_w = b.tensor(
        &format!("thinker.audio_tower.conv2d2.weight{BLOCKED_ADA_FP8_480X9}"),
        ada_fp8_row_bytes(480, 480 * 9),
    );
    let conv2_b = b.tensor("thinker.audio_tower.conv2d2.bias", 480 * 4);
    let conv3_w = b.tensor(
        &format!("thinker.audio_tower.conv2d3.weight{BLOCKED_ADA_FP8_480X9}"),
        ada_fp8_row_bytes(480, 480 * 9),
    );
    let conv3_b = b.tensor("thinker.audio_tower.conv2d3.bias", 480 * 4);

    let c1_fp8 = b.tensor(
        "act.qwen.ada.c1_fp8",
        u64::from(chunks) * u64::from(f1) * u64::from(w1) * 480,
    );
    let c2_fp8 = b.tensor(
        "act.qwen.ada.c2_fp8",
        u64::from(chunks) * u64::from(f2) * u64::from(w2) * 480,
    );
    let c3_fp8 = b.tensor("act.qwen.ada.c3_fp8", ada_fp8_row_bytes(conv_rows, 7680));

    // Reusable transformer scratch buffers (fused FP16 QKV + Per-Row FP8 norm)
    let h0 = b.tensor("act.qwen.ada.h0", h0_bytes);
    let h1 = b.tensor("act.qwen.ada.h1", row_bytes);
    let ln_fp8 = b.tensor("act.qwen.ada.ln_fp8", ln_fp8_bytes);
    let qkv_f16 = b.tensor("act.qwen.ada.qkv_f16", qkv_f16_bytes);
    let attn_t = b.tensor("act.qwen.ada.attn", row_bytes);
    let ffn_fp8 = b.tensor("act.qwen.ada.ffn_fp8", ffn_fp8_bytes);
    let proj1_fp8 = b.tensor("act.qwen.ada.proj1_fp8", proj1_fp8_bytes);
    let audio_features = b.tensor("act.qwen.audio_features", out_bytes);

    let conv_out_w = b.tensor(
        &format!("thinker.audio_tower.conv_out.weight{ADA_FP8_NHWC_TAG}{width}x7680"),
        ada_fp8_row_bytes(width, 7680),
    );
    let positions = qwen_positions(rows as usize, width as usize, w3 as usize);
    let pos_bytes: Vec<u8> = positions.iter().flat_map(|v| v.to_le_bytes()).collect();
    let pos_const = b.tensor_init("const.qwen.audio_position", pos_bytes);

    let mut layer_weights = Vec::with_capacity(layers as usize);
    for layer in 0..layers {
        let p = format!("thinker.audio_tower.layers.{layer}");
        layer_weights.push((
            b.tensor(
                &format!("{p}.self_attn_layer_norm.weight"),
                u64::from(width) * 4,
            ),
            b.tensor(
                &format!("{p}.self_attn_layer_norm.bias"),
                u64::from(width) * 4,
            ),
            b.tensor(
                &format!("{p}.self_attn{ADA_FP8_QKV_TAG}{width}"),
                ada_fp8_row_bytes(3 * width, width),
            ),
            b.tensor(
                &format!("{p}.self_attn{ADA_QKV_BIAS_TAG}{width}"),
                u64::from(3 * width) * 4,
            ),
            b.tensor(
                &format!("{p}.self_attn.out_proj.weight{ADA_FP8_ROW_TAG}{width}x{width}"),
                ada_fp8_row_bytes(width, width),
            ),
            b.tensor(
                &format!("{p}.self_attn.out_proj.bias"),
                u64::from(width) * 4,
            ),
            b.tensor(
                &format!("{p}.final_layer_norm.weight"),
                u64::from(width) * 4,
            ),
            b.tensor(&format!("{p}.final_layer_norm.bias"), u64::from(width) * 4),
            b.tensor(
                &format!("{p}.fc1.weight{ADA_FP8_ROW_TAG}{ffn_width}x{width}"),
                ada_fp8_row_bytes(ffn_width, width),
            ),
            b.tensor(&format!("{p}.fc1.bias"), u64::from(ffn_width) * 4),
            b.tensor(
                &format!("{p}.fc2.weight{ADA_FP8_ROW_TAG}{width}x{ffn_width}"),
                ada_fp8_row_bytes(width, ffn_width),
            ),
            b.tensor(&format!("{p}.fc2.bias"), u64::from(width) * 4),
        ));
    }
    let ln_post_w = b.tensor("thinker.audio_tower.ln_post.weight", u64::from(width) * 4);
    let ln_post_b = b.tensor("thinker.audio_tower.ln_post.bias", u64::from(width) * 4);
    let proj1_w = b.tensor(
        &format!("thinker.audio_tower.proj1.weight{ADA_FP8_ROW_TAG}{width}x{width}"),
        ada_fp8_row_bytes(width, width),
    );
    let proj1_b = b.tensor("thinker.audio_tower.proj1.bias", u64::from(width) * 4);
    let proj2_w = b.tensor(
        &format!("thinker.audio_tower.proj2.weight{ADA_FP8_ROW_TAG}{output_width}x{width}"),
        ada_fp8_row_bytes(output_width, width),
    );
    let proj2_b = b.tensor(
        "thinker.audio_tower.proj2.bias",
        u64::from(output_width) * 4,
    );
    let all_tensors = b.tensors();

    let mut prefix = PacketPrefix {
        model: packet::devbuild::Model {
            n_cu,
            target: 0,
            tensors: all_tensors.clone(),
            progs: Vec::new(),
            kv_row_insts: Vec::new(),
            prog_t: Vec::new(),
            gen: Vec::new(),
        },
        programs: Vec::new(),
        input,
        output: audio_features,
        input_shape: if chunks == 1 {
            vec![1, 128, u64::from(chunk_frames)]
        } else {
            vec![u64::from(chunks), 1, 128, u64::from(chunk_frames)]
        },
    };

    let push_op = |prefix: &mut PacketPrefix,
                   tensors: &[packet::devbuild::TensorDecl],
                   op: DevOp,
                   fill: &dyn Fn(&mut packet::dev::DevInst)| {
        let mut pb = packet::devbuild::Builder::new(n_cu);
        pb.set_tensor_dedup(true);
        pb.adopt_tensors(tensors.to_vec());
        pb.emit(op, all_cus.clone(), &[], fill);
        let prog = pb.finish();
        let idx = prefix.model.progs.len();
        prefix.model.progs.push(prog);
        prefix.model.prog_t.push(rows);
        prefix.programs.push(idx);
    };

    const PATH_FP8_BLK_F32: u32 = SPEECH_GEMM_PATH_FP8_ROW | SPEECH_GEMM_PATH_ACT_IN;
    const PATH_FP8_ROW_F32: u32 =
        SPEECH_GEMM_PATH_FP8_ROW | SPEECH_GEMM_PATH_ACT_IN | SPEECH_GEMM_PATH_FP8_ROW_IN;
    const PATH_FP8_ROW_F16: u32 = PATH_FP8_ROW_F32 | SPEECH_GEMM_PATH_OUT_F16;
    const PATH_FP8_ROW_BLK: u32 = PATH_FP8_ROW_F32 | SPEECH_GEMM_PATH_ACT_OUT;

    // 0. NHWC FP8 Conv stem: Conv1 (NCFW->NHWC FP8) -> Conv2 (NHWC->NHWC FP8) -> Conv3 (NHWC->Packed FP8)
    //    flags: in_layout=2 (32), out_layout=0 (0), weight_f32 (64), gelu (128), ada_fp8 (2048)
    push_op(&mut prefix, &all_tensors, DevOp::Conv2dF32, &|inst| {
        SpeechConv2dArgs {
            out: c1_fp8,
            x: input,
            weight: conv1_w,
            bias: conv1_b,
            lengths: None,
            frames: 128,
            width: chunk_frames,
            in_channels: 1,
            out_channels: 480,
            kernel: 3,
            stride: 2,
            pad_before: 1,
            pad_after: 1,
            flags: (2 << 4) | 64 | 128 | 2048,
            batches: chunks,
        }
        .apply(inst);
    });
    // Conv2: NHWC FP8 -> NHWC FP8 (in_layout=0, out_layout=0, gelu=128, ada_fp8=2048)
    push_op(&mut prefix, &all_tensors, DevOp::Conv2dF32, &|inst| {
        SpeechConv2dArgs {
            out: c2_fp8,
            x: c1_fp8,
            weight: conv2_w,
            bias: conv2_b,
            lengths: None,
            frames: f1,
            width: w1,
            in_channels: 480,
            out_channels: 480,
            kernel: 3,
            stride: 2,
            pad_before: 1,
            pad_after: 1,
            flags: 128 | 2048,
            batches: chunks,
        }
        .apply(inst);
    });
    // Conv3: NHWC FP8 -> Packed Row-Order Per-Row FP8 [chunks*w3, 7680] (in_layout=0, out_layout=1 (4), gelu=128, ada_fp8=2048)
    push_op(&mut prefix, &all_tensors, DevOp::Conv2dF32, &|inst| {
        SpeechConv2dArgs {
            out: c3_fp8,
            x: c2_fp8,
            weight: conv3_w,
            bias: conv3_b,
            lengths: None,
            frames: f2,
            width: w2,
            in_channels: 480,
            out_channels: 480,
            kernel: 3,
            stride: 2,
            pad_before: 1,
            pad_after: 1,
            flags: (1 << 2) | 128 | 2048,
            batches: chunks,
        }
        .apply(inst);
    });

    // 1. conv_out: Direct Per-Row FP8 [conv_rows, 7680] -> h0 [conv_rows, width]
    push_op(&mut prefix, &all_tensors, DevOp::Q8GemmF32, &|inst| {
        SpeechQ8GemmArgs {
            out: h0,
            x: c3_fp8,
            weight: conv_out_w,
            bias: None,
            residual: None,
            dyn_state: None,
            m: conv_rows,
            n: width,
            k: 7680,
            activation: 0,
            a_row0: 0,
            weight_stride: 0,
            column_offset: 0,
            path: PATH_FP8_ROW_F32,
        }
        .apply(inst);
    });
    // 2. + sinusoidal position embedding -> h1 (flags=0 => float4 vectorized path!)
    push_op(&mut prefix, &all_tensors, DevOp::ScaledAddF32, &|inst| {
        SpeechScaledAddArgs {
            out: h1,
            a: h0,
            b: pos_const,
            count: rows * width,
            scale: 1.0,
        }
        .apply(inst);
    });
    let mut cur = h1;
    let mut alt = h0;
    let attn_flags = SPEECH_GA_FUSED_QKV_F16 | 2u32 | 4u32 | if packed { 8u32 } else { 0u32 };
    let group_rows = w3 * 8;

    for lw in &layer_weights {
        let (ln1_w, ln1_b, qkv_w, qkv_b, ow, ob, ln2_w, ln2_b, fc1w, fc1b, fc2w, fc2b) = *lw;
        // LayerNorm -> Per-Row FP8 (SPEECH_LN_OUT_FP8_ROW = 0x300)
        push_op(&mut prefix, &all_tensors, DevOp::LayerNormF32, &|inst| {
            SpeechLayerNormArgs {
                out: ln_fp8,
                x: cur,
                gamma: ln1_w,
                beta: ln1_b,
                rows,
                width,
                flags: SPEECH_LN_OUT_FP8_ROW,
                eps: 1e-5,
            }
            .apply(inst);
        });
        // 1-launch fused Q|K|V Per-Row FP8 -> FP16 GEMM
        push_op(&mut prefix, &all_tensors, DevOp::Q8GemmF32, &|inst| {
            SpeechQ8GemmArgs {
                out: qkv_f16,
                x: ln_fp8,
                weight: qkv_w,
                bias: Some(qkv_b),
                residual: None,
                dyn_state: None,
                m: rows,
                n: 3 * width,
                k: width,
                activation: 0,
                a_row0: 0,
                weight_stride: 0,
                column_offset: 0,
                path: PATH_FP8_ROW_F16,
            }
            .apply(inst);
        });
        // BF16 TC GroupedAttention reading fused FP16 QKV directly
        push_op(
            &mut prefix,
            &all_tensors,
            DevOp::GroupedAttentionF32,
            &|inst| {
                SpeechGroupedAttentionArgs {
                    out: attn_t,
                    query: qkv_f16,
                    key: TENSOR_NONE,
                    value: TENSOR_NONE,
                    valid_or_groups: attention_rows,
                    rows,
                    width,
                    head_dim: 64,
                    group_rows,
                    flags: attn_flags,
                }
                .apply(inst);
            },
        );
        // Fast F32 -> Per-Row FP8 quant + 128x128 out_proj + fused residual add
        push_op(&mut prefix, &all_tensors, DevOp::RmsNormF32, &|inst| {
            SpeechRmsNormFp8Args {
                out_fp8: ln_fp8,
                x: attn_t,
                gamma: TENSOR_NONE,
                rows,
                width,
                eps: -1.0,
                row_scale: true,
            }
            .apply(inst);
        });
        push_op(&mut prefix, &all_tensors, DevOp::Q8GemmF32, &|inst| {
            SpeechQ8GemmArgs {
                out: alt,
                x: ln_fp8,
                weight: ow,
                bias: Some(ob),
                residual: Some((cur, 1.0)),
                dyn_state: None,
                m: rows,
                n: width,
                k: width,
                activation: 0,
                a_row0: 0,
                weight_stride: 0,
                column_offset: 0,
                path: PATH_FP8_ROW_F32,
            }
            .apply(inst);
        });
        std::mem::swap(&mut cur, &mut alt);
        // final_layer_norm -> Per-Row FP8
        push_op(&mut prefix, &all_tensors, DevOp::LayerNormF32, &|inst| {
            SpeechLayerNormArgs {
                out: ln_fp8,
                x: cur,
                gamma: ln2_w,
                beta: ln2_b,
                rows,
                width,
                flags: SPEECH_LN_OUT_FP8_ROW,
                eps: 1e-5,
            }
            .apply(inst);
        });
        // fc1: Per-Row FP8 -> GELU_ERF_BF16 (act=2) -> Block-128 FP8
        push_op(&mut prefix, &all_tensors, DevOp::Q8GemmF32, &|inst| {
            SpeechQ8GemmArgs {
                out: ffn_fp8,
                x: ln_fp8,
                weight: fc1w,
                bias: Some(fc1b),
                residual: None,
                dyn_state: None,
                m: rows,
                n: ffn_width,
                k: width,
                activation: 2,
                a_row0: 0,
                weight_stride: 0,
                column_offset: 0,
                path: PATH_FP8_ROW_BLK,
            }
            .apply(inst);
        });
        // fc2: Block-128 FP8 -> F32 + fused residual add
        push_op(&mut prefix, &all_tensors, DevOp::Q8GemmF32, &|inst| {
            SpeechQ8GemmArgs {
                out: alt,
                x: ffn_fp8,
                weight: fc2w,
                bias: Some(fc2b),
                residual: Some((cur, 1.0)),
                dyn_state: None,
                m: rows,
                n: width,
                k: ffn_width,
                activation: 0,
                a_row0: 0,
                weight_stride: 0,
                column_offset: 0,
                path: PATH_FP8_BLK_F32,
            }
            .apply(inst);
        });
        std::mem::swap(&mut cur, &mut alt);
    }
    let transformer_output = cur;
    // ln_post -> Per-Row FP8
    push_op(&mut prefix, &all_tensors, DevOp::LayerNormF32, &|inst| {
        SpeechLayerNormArgs {
            out: ln_fp8,
            x: cur,
            gamma: ln_post_w,
            beta: ln_post_b,
            rows,
            width,
            flags: SPEECH_LN_OUT_FP8_ROW,
            eps: 1e-5,
        }
        .apply(inst);
    });
    // proj1: Per-Row FP8 -> GELU_ERF_BF16 (act=2) -> Block-128 FP8
    push_op(&mut prefix, &all_tensors, DevOp::Q8GemmF32, &|inst| {
        SpeechQ8GemmArgs {
            out: proj1_fp8,
            x: ln_fp8,
            weight: proj1_w,
            bias: Some(proj1_b),
            residual: None,
            dyn_state: None,
            m: rows,
            n: width,
            k: width,
            activation: 2,
            a_row0: 0,
            weight_stride: 0,
            column_offset: 0,
            path: PATH_FP8_ROW_BLK,
        }
        .apply(inst);
    });
    // proj2: Block-128 FP8 -> FP32 audio_features
    push_op(&mut prefix, &all_tensors, DevOp::Q8GemmF32, &|inst| {
        SpeechQ8GemmArgs {
            out: audio_features,
            x: proj1_fp8,
            weight: proj2_w,
            bias: Some(proj2_b),
            residual: None,
            dyn_state: None,
            m: rows,
            n: output_width,
            k: width,
            activation: 0,
            a_row0: 0,
            weight_stride: 0,
            column_offset: 0,
            path: PATH_FP8_BLK_F32,
        }
        .apply(inst);
    });

    prefix.model.tensors = all_tensors;
    prefix.output = audio_features;
    // Coarser program fusion for Ada FP8 (3-4 launches instead of 15-19, cutting host overhead)
    fuse_programs(&mut prefix, 64)?;
    Ok(AudioEncoderPackets {
        rows,
        input,
        convolution: c3_fp8,
        projection: h0,
        positioned: h1,
        first_norm: ln_fp8,
        first_qkv: [qkv_f16, qkv_f16, qkv_f16],
        first_attention: attn_t,
        first_output: cur,
        transformer_output,
        output_shape,
        output_width,
        feature_frames,
        valid_rows,
        groups,
        split_rows,
        packed,
        capacity_programs: BTreeMap::new(),
        packed_programs: BTreeMap::new(),
        frontend: None,
        prefix,
    })
}

/// Ops per fused encoder program: a sequence pays a launch per program rather than per op, and
/// at the largest bucket one program still ends every few ms, so other streams' kernels (the
/// decoder's) interleave.
const FUSED_OPS: usize = 12;

/// Fold runs of `ops` consecutive single-segment programs into one program each, every op waiting
/// for the previous one to retire (the order separate launches gave), except [`siblings`].
fn fuse_programs(prefix: &mut PacketPrefix, ops: usize) -> Result<(), String> {
    use packet::dev::DevOp;
    let model = &mut prefix.model;
    let n_cu = model.n_cu as usize;
    let mut progs = Vec::new();
    let mut prog_t = Vec::new();
    let mut programs = Vec::new();
    let mut run: Vec<usize> = Vec::new();
    let mut flush = |run: &mut Vec<usize>, model: &packet::devbuild::Model| -> Result<(), String> {
        if run.is_empty() {
            return Ok(());
        }
        let mut builder = packet::devbuild::Builder::new(model.n_cu);
        builder.set_tensor_dedup(true);
        builder.adopt_tensors(model.tensors.clone());
        let mut insts = Vec::new();
        for &p in run.iter() {
            let program = &model.progs[p];
            if program.gq_seg_ofs.len() != 2
                || program.l2_domains != 0
                || program.stream_ofs.len() < n_cu
            {
                return Err("Qwen audio program is not a single unplaced segment".into());
            }
            for (k, inst) in program.insts.iter().enumerate() {
                let mut cus = vec![u32::MAX; usize::from(inst.blocks)];
                for cu in 0..n_cu {
                    let start = program.stream_ofs[cu] as usize;
                    for entry in &program.stream[start..start + program.stream_len[cu] as usize] {
                        if entry.inst as usize == k {
                            *cus.get_mut(entry.slice as usize)
                                .ok_or("Qwen audio slice out of range")? = cu as u32;
                        }
                    }
                }
                if cus.contains(&u32::MAX) {
                    return Err("Qwen audio op has an unplaced slice".into());
                }
                insts.push((inst, cus));
            }
        }
        let mut before: Vec<u32> = Vec::new();
        let mut k = 0;
        while k < insts.len() {
            let n = siblings(&insts[k..]);
            let mut after = Vec::with_capacity(n);
            for (m, (inst, cus)) in insts[k..k + n].iter().enumerate() {
                let op = DevOp::from_u16(inst.op).ok_or("Qwen audio op is unknown")?;
                let cus = if n > 1 {
                    (m * n_cu / n..(m + 1) * n_cu / n)
                        .map(|cu| cu as u32)
                        .collect()
                } else {
                    cus.clone()
                };
                after.push(builder.emit(op, cus, &before, |fused| {
                    fused.t = inst.t;
                    fused.i = inst.i;
                    fused.f = inst.f;
                    fused.j = inst.j;
                    if n > 1 {
                        packet::typed_abi::SpeechDenseGemmView::clear_split_k_scratch(fused);
                    }
                }));
            }
            before = after;
            k += n;
        }
        let program = builder.finish();
        if program.gq_seg_ofs.len() != 2 {
            return Err("fused Qwen audio program is segmented".into());
        }
        programs.push(progs.len());
        prog_t.push(model.prog_t[run[0]]);
        progs.push(program);
        run.clear();
        Ok(())
    };
    for &p in &prefix.programs {
        run.push(p);
        if run.len() == ops {
            flush(&mut run, model)?;
        }
    }
    flush(&mut run, model)?;
    model.progs = progs;
    model.prog_t = prog_t;
    prefix.programs = programs;
    Ok(())
}

/// Leading run of reference-split or continuous DenseGemmF32 ops on one source (Q/K/V):
/// independent, so they share their predecessor as the only dependency and each runs on its own
/// share of the CUs (its tiles planned for that share). Concurrent, they cannot share the packed
/// split-K scratch (t5), so the fuser drops it (K <= 1024 never splits; continuous has none).
fn siblings(insts: &[(&packet::dev::DevInst, Vec<u32>)]) -> usize {
    let dense = |inst: &packet::dev::DevInst| {
        packet::typed_abi::SpeechDenseGemmView::from_inst(inst)
            .filter(|v| v.flags & (128 | 0x800) != 0)
    };
    let Some(first) = dense(insts[0].0) else {
        return 1;
    };
    insts
        .iter()
        .take_while(|(inst, _)| dense(inst).is_some_and(|v| v.x == first.x && v.out != first.x))
        .count()
}

pub fn qwen_audio_rows(frames: u32) -> u32 {
    13 * (frames / 100) + (frames % 100).div_ceil(8)
}

fn qwen_positions(rows: usize, width: usize, time: usize) -> Vec<f32> {
    let half = width / 2;
    let mut values = Vec::with_capacity(rows * width);
    for row in 0..rows {
        let position = (row % time) as f32;
        for column in 0..width {
            let exponent = -10000.0f32.ln() * (column % half) as f32 / (half - 1) as f32;
            let angle = position * exponent.exp();
            values.push(round_bf16(if column < half {
                angle.sin()
            } else {
                angle.cos()
            }));
        }
    }
    values
}

fn round_bf16(value: f32) -> f32 {
    let bits = value.to_bits();
    f32::from_bits((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff_0000)
}

#[derive(Clone, Copy)]
pub struct AudioTransformerSpec<'a> {
    pub rows: u32,
    pub width: u32,
    pub ffn_width: u32,
    pub head_width: u32,
    pub group_rows: u32,
    pub valid_rows: Option<u32>,
    pub group_table: bool,
    pub split: DenseSplit,
    pub first_layer: u32,
    pub layers: u32,
    pub weight_prefix: &'a str,
    pub activation_prefix: &'a str,
    /// RowStatsF32 + DenseGemmF32 LayerNorm prologue instead of LayerNormF32 -> DenseGemmF32
    /// (bit-identical). Off by default: a packet runtime must implement both (op 204, dense
    /// flag bits 5/6); the Metal interpreter does not yet.
    pub fuse_layer_norm: bool,
}

pub fn append_audio_transformer_layers(
    mut prefix: PacketPrefix,
    spec: AudioTransformerSpec<'_>,
) -> Result<PacketPrefix, String> {
    if spec.layers == 0
        || spec.width == 0
        || spec.ffn_width == 0
        || spec.first_layer.checked_add(spec.layers).is_none()
    {
        return Err("invalid Qwen audio transformer geometry".into());
    }
    let elements = spec
        .rows
        .checked_mul(spec.width)
        .ok_or("Qwen audio transformer tensor size overflows")?;
    for layer in spec.first_layer..spec.first_layer + spec.layers {
        let weights = format!("{}.layers.{layer}", spec.weight_prefix);
        let activations = format!("{}.layers.{layer}", spec.activation_prefix);
        let residual = prefix.output;
        let attn_gamma = format!("{weights}.self_attn_layer_norm.weight");
        let attn_beta = format!("{weights}.self_attn_layer_norm.bias");
        let (normalized, qkv_norm) = if spec.fuse_layer_norm {
            prefix = prefix.append_row_stats_f32(
                residual,
                RowStatsF32Stage {
                    output: TensorRef::Named(&format!("{activations}.self_attn_norm_stats")),
                    rows: spec.rows,
                    width: spec.width,
                    epsilon: 1e-5,
                    ordered_statistics: true,
                },
            )?;
            let stats = prefix.output;
            (
                residual,
                Some(DenseLayerNorm {
                    stats,
                    gamma: Some(TensorRef::Named(&attn_gamma)),
                    beta: Some(TensorRef::Named(&attn_beta)),
                    round_bf16: true,
                }),
            )
        } else {
            prefix = prefix.append_layer_norm_f32(
                spec.rows,
                LayerNormF32Stage {
                    output: &format!("{activations}.self_attn_norm"),
                    gamma: Some(&attn_gamma),
                    beta: Some(&attn_beta),
                    width: spec.width,
                    epsilon: 1e-5,
                    round_bf16: true,
                    ordered_statistics: true,
                },
            )?;
            (prefix.output, None)
        };
        let mut qkv = [0; 3];
        for (index, name) in ["q_proj", "k_proj", "v_proj"].into_iter().enumerate() {
            prefix = prefix.append_dense_f32_from(
                normalized,
                spec.rows,
                DenseF32Stage {
                    output: &format!("{activations}.{}", ["query", "key", "value"][index]),
                    weight: &format!("{weights}.self_attn.{name}.weight"),
                    bias: Some(&format!("{weights}.self_attn.{name}.bias")),
                    input_width: spec.width,
                    output_width: spec.width,
                    activation: DenseActivation::None,
                    round_bf16: true,
                    weight_type: DenseWeight::Bf16,
                    input_bf16_exact: true,
                    layer_norm: qkv_norm,
                    split: spec.split,
                },
            )?;
            qkv[index] = prefix.output;
        }
        prefix = prefix.append_grouped_attention_f32(
            qkv[0],
            qkv[1],
            qkv[2],
            spec.rows,
            GroupedAttentionF32Stage {
                output: &format!("{activations}.attention"),
                valid_rows: spec.valid_rows,
                group_table: spec.group_table,
                width: spec.width,
                head_width: spec.head_width,
                group_rows: spec.group_rows,
                round_score_bf16: false,
                round_probability_bf16: true,
                round_output_bf16: true,
            },
        )?;
        prefix = prefix.append_dense_f32(
            spec.rows,
            DenseF32Stage {
                output: &format!("{activations}.attention_projection"),
                weight: &format!("{weights}.self_attn.out_proj.weight"),
                bias: Some(&format!("{weights}.self_attn.out_proj.bias")),
                input_width: spec.width,
                output_width: spec.width,
                activation: DenseActivation::None,
                round_bf16: true,
                weight_type: DenseWeight::Bf16,
                input_bf16_exact: true,
                layer_norm: None,
                split: spec.split,
            },
        )?;
        let attention_projection = prefix.output;
        prefix = prefix.append_scaled_add_f32(
            residual,
            attention_projection,
            elements,
            ScaledAddF32Stage {
                output: &format!("{activations}.attention_residual"),
                scale: 1.0,
                round_bf16: true,
            },
        )?;
        let attention_residual = prefix.output;
        let ffn_gamma = format!("{weights}.final_layer_norm.weight");
        let ffn_beta = format!("{weights}.final_layer_norm.bias");
        let fc1_norm = if spec.fuse_layer_norm {
            prefix = prefix.append_row_stats_f32(
                attention_residual,
                RowStatsF32Stage {
                    output: TensorRef::Named(&format!("{activations}.final_norm_stats")),
                    rows: spec.rows,
                    width: spec.width,
                    epsilon: 1e-5,
                    ordered_statistics: true,
                },
            )?;
            let stats = prefix.output;
            prefix.output = attention_residual;
            Some(DenseLayerNorm {
                stats,
                gamma: Some(TensorRef::Named(&ffn_gamma)),
                beta: Some(TensorRef::Named(&ffn_beta)),
                round_bf16: true,
            })
        } else {
            prefix = prefix.append_layer_norm_f32(
                spec.rows,
                LayerNormF32Stage {
                    output: &format!("{activations}.final_norm"),
                    gamma: Some(&ffn_gamma),
                    beta: Some(&ffn_beta),
                    width: spec.width,
                    epsilon: 1e-5,
                    round_bf16: true,
                    ordered_statistics: true,
                },
            )?;
            None
        };
        prefix = prefix.append_dense_f32(
            spec.rows,
            DenseF32Stage {
                output: &format!("{activations}.fc1"),
                weight: &format!("{weights}.fc1.weight"),
                bias: Some(&format!("{weights}.fc1.bias")),
                input_width: spec.width,
                output_width: spec.ffn_width,
                activation: DenseActivation::GeluErfBf16,
                round_bf16: true,
                weight_type: DenseWeight::Bf16,
                input_bf16_exact: true,
                layer_norm: fc1_norm,
                split: spec.split,
            },
        )?;
        prefix = prefix.append_dense_f32(
            spec.rows,
            DenseF32Stage {
                output: &format!("{activations}.fc2"),
                weight: &format!("{weights}.fc2.weight"),
                bias: Some(&format!("{weights}.fc2.bias")),
                input_width: spec.ffn_width,
                output_width: spec.width,
                activation: DenseActivation::None,
                round_bf16: true,
                weight_type: DenseWeight::Bf16,
                input_bf16_exact: true,
                layer_norm: None,
                split: spec.split,
            },
        )?;
        let ffn = prefix.output;
        prefix = prefix.append_scaled_add_f32(
            attention_residual,
            ffn,
            elements,
            ScaledAddF32Stage {
                output: &format!("{activations}.output"),
                scale: 1.0,
                round_bf16: true,
            },
        )?;
    }
    Ok(prefix)
}

#[cfg(test)]
mod tests {
    use super::*;
    use packet::dev::DevOp;
    use packet::devbuild::{Builder, Model};

    /// `PLOW_ASR_PACKED_MAX_CHUNKS` below the smallest packed bucket leaves the single 3000-frame
    /// capacity as the base program instead of merging it into itself.
    #[test]
    fn audio_buckets_under_the_packed_cap_keep_one_base() {
        use AudioBucket::{Packed, Single};
        let packed = [8, 4];
        let single = [3000, 400];
        assert_eq!(
            audio_buckets(&packed, &single, None),
            [Packed(8), Packed(4), Single(3000), Single(400)]
        );
        assert_eq!(
            audio_buckets(&packed, &single, Some(4)),
            [Packed(4), Single(3000), Single(400)]
        );
        for cap in [Some(3), Some(0)] {
            let buckets = audio_buckets(&packed, &single, cap);
            assert_eq!(buckets, [Single(3000), Single(400)]);
            assert_eq!(buckets[0].feature_frames(), 3000);
        }
        assert_eq!(
            audio_buckets(&[], &single, Some(2)),
            [Single(3000), Single(400)]
        );
        assert_eq!(Packed(4).feature_frames(), 400);
    }

    #[test]
    fn fused_layer_norm_emits_row_stats_and_dense_prologue() {
        let mut builder = Builder::new(4);
        let input = builder.tensor("positioned", 2 * 4 * 4);
        let prefix = PacketPrefix {
            model: Model {
                n_cu: 4,
                target: 0,
                tensors: builder.tensors(),
                progs: Vec::new(),
                kv_row_insts: Vec::new(),
                prog_t: Vec::new(),
                gen: Vec::new(),
            },
            programs: Vec::new(),
            input,
            output: input,
            input_shape: vec![2, 4],
        };
        let prefix = append_audio_transformer_layers(
            prefix,
            AudioTransformerSpec {
                rows: 2,
                width: 4,
                ffn_width: 8,
                head_width: 2,
                group_rows: 2,
                valid_rows: None,
                group_table: false,
                split: DenseSplit::Parallel,
                first_layer: 0,
                layers: 1,
                weight_prefix: "tower",
                activation_prefix: "act.audio",
                fuse_layer_norm: true,
            },
        )
        .unwrap();
        let ops: Vec<_> = prefix
            .model
            .progs
            .iter()
            .map(|p| DevOp::from_u16(p.insts[0].op).unwrap())
            .collect();
        assert_eq!(ops[0], DevOp::RowStatsF32);
        assert!(!ops.contains(&DevOp::LayerNormF32));
        let stats = prefix.model.progs[0].insts[0].t[0];
        let q = &prefix.model.progs[1].insts[0];
        assert_eq!(DevOp::from_u16(q.op), Some(DevOp::DenseGemmF32));
        assert_eq!(q.i[7], 1 | 4 | 8 | 32 | 64);
        assert_eq!(q.t[1], input);
        assert_eq!(q.t[5], stats);
        assert_eq!(prefix.model.progs[0].insts[0].i[2], 2);
    }

    #[test]
    fn conv_bf16_blocks_the_tensor_core_conv_weights() {
        let packets = AudioBucket::Packed(2)
            .lower_with(
                4,
                AudioDims::QWEN3_ASR_1_7B,
                AudioLowering {
                    continuous_dense: false,
                    conv_bf16: true,
                    ada_fp8: false,
                },
            )
            .unwrap();
        let convs: Vec<_> = packets
            .prefix
            .model
            .progs
            .iter()
            .flat_map(|p| p.insts.clone())
            .filter(|i| DevOp::from_u16(i.op) == Some(DevOp::Conv2dF32))
            .collect();
        let flags: Vec<_> = convs.iter().map(|i| i.j[0] & (64 | 256 | 1024)).collect();
        assert_eq!(flags, [64, 256 | 1024, 256 | 1024]);
        let weight = convs[1].t[2] as usize;
        assert_eq!(
            packets.prefix.model.tensors[weight].bytes,
            480 * 480 * 9 * 2
        );
        let blocked = block_conv_weights(
            &(0..2 * 32 * 9u16)
                .flat_map(|i| (i % 288).to_le_bytes())
                .collect::<Vec<_>>(),
            32,
            9,
        );
        let at = |i: usize| u16::from_le_bytes([blocked[2 * i], blocked[2 * i + 1]]);
        // (out 1, block 1, tap 2, channel 3 of the block) = input channel 19, tap 2.
        assert_eq!(at(288 + (9 + 2) * 16 + 3), 19 * 9 + 2);
        assert_eq!(at(0), 0);
        assert_eq!(at(16), 1);
        assert_eq!(at(1), 9);
    }

    #[test]
    fn continuous_dense_is_the_same_op_in_packed_and_single_programs() {
        let dense = |bucket: AudioBucket| {
            let packets = bucket
                .lower_with(
                    4,
                    AudioDims::QWEN3_ASR_1_7B,
                    AudioLowering {
                        continuous_dense: true,
                        conv_bf16: false,
                        ada_fp8: false,
                    },
                )
                .unwrap();
            packets
                .prefix
                .model
                .progs
                .iter()
                .flat_map(|p| p.insts.clone())
                .filter(|i| DevOp::from_u16(i.op) == Some(DevOp::DenseGemmF32))
                .map(|i| (i.i[7], i.t[4]))
                .collect::<Vec<_>>()
        };
        let (packed, single) = (
            dense(AudioBucket::Packed(2)),
            dense(AudioBucket::Single(200)),
        );
        assert_eq!(packed, single);
        assert!(!packed.is_empty());
        assert!(packed.iter().all(
            |&(flags, scratch)| flags & 0x18ac == 0x80c && scratch == packet::dev::TENSOR_NONE
        ));
    }

    #[test]
    fn emits_ordered_packet_layers() {
        let mut builder = Builder::new(4);
        let input = builder.tensor("positioned", 2 * 4 * 4);
        let prefix = PacketPrefix {
            model: Model {
                n_cu: 4,
                target: 0,
                tensors: builder.tensors(),
                progs: Vec::new(),
                kv_row_insts: Vec::new(),
                prog_t: Vec::new(),
                gen: Vec::new(),
            },
            programs: Vec::new(),
            input,
            output: input,
            input_shape: vec![2, 4],
        };
        let prefix = append_audio_transformer_layers(
            prefix,
            AudioTransformerSpec {
                rows: 2,
                width: 4,
                ffn_width: 8,
                head_width: 2,
                group_rows: 2,
                valid_rows: None,
                group_table: false,
                split: DenseSplit::Parallel,
                first_layer: 3,
                layers: 2,
                weight_prefix: "tower",
                activation_prefix: "act.audio",
                fuse_layer_norm: false,
            },
        )
        .unwrap();
        assert_eq!(prefix.programs.len(), 22);
        assert_eq!(prefix.model.progs.len(), 22);
        let weight = prefix
            .model
            .tensors
            .iter()
            .find(|tensor| tensor.name == "tower.layers.4.self_attn.q_proj.weight")
            .unwrap();
        assert_eq!(weight.bytes, 4 * 4 * 2);
        assert_eq!(prefix.model.progs[1].insts[0].i[7], 13);
        let layer_three = prefix
            .model
            .tensors
            .iter()
            .position(|tensor| tensor.name == "act.audio.layers.3.output")
            .unwrap() as u32;
        let layer_four_norm = &prefix.model.progs[11].insts[0];
        assert_eq!(
            DevOp::from_u16(layer_four_norm.op),
            Some(DevOp::LayerNormF32)
        );
        assert_eq!(layer_four_norm.t[1], layer_three);
        assert_eq!(
            prefix.model.tensors[prefix.output as usize].name,
            "act.audio.layers.4.output"
        );
    }

    #[test]
    fn lowers_complete_audio_encoder_as_backend_neutral_packets() {
        let packets = lower_audio_encoder(50, 4, AudioDims::QWEN3_ASR_1_7B).unwrap();
        assert_eq!(packets.rows, 7);
        assert_eq!(packets.output_shape, [1, 480, 16, 7]);
        assert_eq!(packets.prefix.input_shape, [1, 128, 50]);
        assert_eq!(packets.prefix.programs.len(), 271usize.div_ceil(FUSED_OPS));
        let ops: usize = packets
            .prefix
            .programs
            .iter()
            .map(|&p| packets.prefix.model.progs[p].insts.len())
            .sum();
        assert_eq!(ops, 273);
        assert_eq!(
            packets.prefix.model.tensors[packets.input as usize].name,
            "in.conv2d"
        );
        assert_eq!(
            packets.prefix.model.tensors[packets.prefix.output as usize].name,
            "act.qwen.audio_features"
        );
        assert!(packets
            .prefix
            .model
            .tensors
            .iter()
            .filter(|tensor| tensor.name.starts_with("thinker.audio_tower."))
            .all(|tensor| tensor.init.is_none()));

        let section = packets.pipeline_section(50).unwrap();
        let metadata: plow_asset::packet_pipeline::PacketPipelines =
            serde_json::from_slice(&section.data).unwrap();
        let pipeline = &metadata.pipelines[0];
        assert_eq!(pipeline.name, "audio.encode");
        assert_eq!(pipeline.driver, "forward.v1");
        assert_eq!(pipeline.parameters["input_frames"], 50);
        assert_eq!(pipeline.parameters["output_rows"], 7);
        assert_eq!(pipeline.parameters["feature_bins"], 128);
        assert_eq!(pipeline.parameters["output_width"], 2048);
        assert_eq!(pipeline.tensors["valid_rows"].shape, [1]);
    }

    #[test]
    fn merges_audio_capacities_with_one_tensor_table() {
        let mut packets = lower_audio_encoder(200, 4, AudioDims::QWEN3_ASR_1_7B).unwrap();
        packets
            .merge_capacity(lower_audio_encoder(100, 4, AudioDims::QWEN3_ASR_1_7B).unwrap())
            .unwrap();
        assert_eq!(
            packets.prefix.model.progs.len(),
            2 * 271usize.div_ceil(FUSED_OPS)
        );
        let section = packets.pipeline_section(200).unwrap();
        let metadata: plow_asset::packet_pipeline::PacketPipelines =
            serde_json::from_slice(&section.data).unwrap();
        let programs = &metadata.pipelines[0].programs;
        let last = 271usize.div_ceil(FUSED_OPS) - 1;
        assert!(programs.contains_key(&format!("forward.100.{last}")));
        assert!(programs.contains_key(&format!("forward.200.{last}")));
    }

    #[test]
    fn packed_buckets_share_the_largest_tensor_table() {
        let mut packets = lower_packed_audio_encoder(4, 4, AudioDims::QWEN3_ASR_1_7B).unwrap();
        packets
            .merge_capacity(lower_packed_audio_encoder(2, 4, AudioDims::QWEN3_ASR_1_7B).unwrap())
            .unwrap();
        packets
            .merge_capacity(lower_audio_encoder(300, 4, AudioDims::QWEN3_ASR_1_7B).unwrap())
            .unwrap();
        packets
            .merge_capacity(lower_audio_encoder(100, 4, AudioDims::QWEN3_ASR_1_7B).unwrap())
            .unwrap();
        assert!(packets
            .merge_capacity(lower_audio_encoder(100, 4, AudioDims::QWEN3_ASR_1_7B).unwrap())
            .is_err());
        let attention = packets
            .prefix
            .model
            .progs
            .iter()
            .flat_map(|p| &p.insts)
            .find(|i| DevOp::from_u16(i.op) == Some(DevOp::GroupedAttentionF32))
            .unwrap();
        // f32 scores (the peer's FlashAttention), bf16 probability and output, group table.
        assert_eq!(attention.i[4], 6 | 8);
        assert_eq!(attention.t[4], packets.groups);
        let dense: Vec<_> = packets.packed_programs[&2]
            .iter()
            .flat_map(|&p| &packets.prefix.model.progs[p].insts)
            .filter(|i| DevOp::from_u16(i.op) == Some(DevOp::DenseGemmF32))
            .collect();
        assert!(dense
            .iter()
            .all(|i| i.i[7] & 128 != 0 && i.t[4] == packets.split_rows && i.j[0] == 4));
        let single = &packets.prefix.model.progs[packets.capacity_programs[&300][0]].insts[4];
        assert_eq!(DevOp::from_u16(single.op), Some(DevOp::DenseGemmF32));
        assert_eq!(single.i[7] & 128, 0);
        let section = packets.pipeline_section(400).unwrap();
        let metadata: plow_asset::packet_pipeline::PacketPipelines =
            serde_json::from_slice(&section.data).unwrap();
        let pipeline = &metadata.pipelines[0];
        let last = 271usize.div_ceil(FUSED_OPS) - 1;
        for role in ["packed.4", "packed.2", "forward.300", "forward.100"] {
            assert!(
                pipeline.programs.contains_key(&format!("{role}.{last}")),
                "{role}"
            );
        }
        assert_eq!(
            pipeline.programs["forward.0"],
            pipeline.programs["forward.300.0"]
        );
        assert_eq!(pipeline.tensors["groups"].shape, [9]);
        assert_eq!(pipeline.parameters["output_rows"], 52);
    }
}

/// Whisper feature extraction as the generic packet log-mel frontend: parameters plus the
/// Slaney mel filterbank (`[bins][n_fft/2+1]`), from `preprocessor_config.json`.
pub struct WhisperFrontend {
    pub parameters: BTreeMap<String, u64>,
    pub filterbank: Vec<f32>,
    pub bins: u32,
    pub spectrum_bins: u32,
}

pub fn whisper_frontend(checkpoint: &std::path::Path) -> Result<WhisperFrontend, String> {
    let text =
        std::fs::read(checkpoint.join("preprocessor_config.json")).map_err(|e| e.to_string())?;
    let v: serde_json::Value = serde_json::from_slice(&text).map_err(|e| e.to_string())?;
    if v["feature_extractor_type"] != "WhisperFeatureExtractor"
        || v["dither"].as_f64().unwrap_or(0.0) != 0.0
    {
        return Err("audio frontend is not a dither-free WhisperFeatureExtractor".into());
    }
    let get = |k: &str| {
        v[k].as_u64()
            .ok_or(format!("preprocessor_config.json: {k} missing"))
    };
    let (bins, hop, fft, samples) = (
        get("feature_size")?,
        get("hop_length")?,
        get("n_fft")?,
        get("n_samples")?,
    );
    let rate = v["sampling_rate"].as_u64().unwrap_or(16_000);
    let spectrum = fft / 2 + 1;
    let hz_to_mel = |hz: f64| {
        if hz < 1000.0 {
            hz * 3.0 / 200.0
        } else {
            15.0 + (hz / 1000.0).ln() * 27.0 / 6.4f64.ln()
        }
    };
    let mel_to_hz = |mel: f64| {
        if mel < 15.0 {
            mel * 200.0 / 3.0
        } else {
            1000.0 * ((mel - 15.0) * 6.4f64.ln() / 27.0).exp()
        }
    };
    let top = hz_to_mel(rate as f64 / 2.0);
    let points: Vec<f64> = (0..bins + 2)
        .map(|i| mel_to_hz(top * i as f64 / (bins + 1) as f64))
        .collect();
    let mut filterbank = vec![0f32; (bins * spectrum) as usize];
    for m in 0..bins as usize {
        for k in 0..spectrum as usize {
            let hz = k as f64 * rate as f64 / fft as f64;
            let rise = (hz - points[m]) / (points[m + 1] - points[m]);
            let fall = (points[m + 2] - hz) / (points[m + 2] - points[m + 1]);
            filterbank[m * spectrum as usize + k] =
                (rise.min(fall).max(0.0) * 2.0 / (points[m + 2] - points[m])) as f32;
        }
    }
    let f = |x: f32| u64::from(x.to_bits());
    let parameters = BTreeMap::from([
        ("audio.frontend.kind".into(), 1),
        ("audio.sample_rate".into(), rate),
        ("audio.frontend.fft".into(), fft),
        ("audio.frontend.window".into(), fft),
        ("audio.frontend.hop".into(), hop),
        ("audio.frontend.bins".into(), bins),
        ("audio.frontend.preemphasis_f32".into(), f(0.0)),
        ("audio.frontend.center_window".into(), 0),
        ("audio.frontend.periodic_hann".into(), 1),
        ("audio.frontend.normalize_per_feature".into(), 0),
        ("audio.frontend.mask_invalid_frames".into(), 0),
        ("audio.frontend.log_guard_f32".into(), f(1e-10)),
        ("audio.frontend.pad_reflect".into(), 1),
        ("audio.frontend.drop_last_frame".into(), 1),
        ("audio.frontend.log10".into(), 1),
        ("audio.frontend.log_floor".into(), 1),
        ("audio.frontend.dynamic_range_f32".into(), f(8.0)),
        ("audio.frontend.scale_f32".into(), f(0.25)),
        ("audio.frontend.shift_f32".into(), f(4.0)),
        ("audio.min_samples".into(), rate / 2),
        ("audio.max_samples".into(), samples),
        // Encoder input: 100-frame chunks, each ceil(len / 8) output rows (three stride-2 convs).
        ("input.chunk_frames".into(), 100),
        ("input.round_bf16".into(), 1),
        ("encoder.frame_stride".into(), 8),
    ]);
    Ok(WhisperFrontend {
        parameters,
        filterbank,
        bins: bins as u32,
        spectrum_bins: spectrum as u32,
    })
}

pub const ENCODER_PACKET: &str = "encoder.pkt";

/// Qwen3-ASR's host policy: a stream's last piece gets 1 s of -50 dBFS noise so the model hears
/// it end; one transcript position per audio row (about 13 a second, where speech rarely needs
/// 6 tokens a second) plus 64.
pub const AUDIO_LM_POLICY: plow_asset::speech_contract::AudioLmPolicy =
    plow_asset::speech_contract::AudioLmPolicy {
        final_padding_samples: 16_000,
        final_padding_amplitude: 100.0 / 32768.0,
        output_reserve_per_row: 1,
        output_reserve_extra: 64,
    };

/// Host contract of the Qwen3-ASR decoder for the generic audio-LM driver: prompt layout,
/// audio marker, output markers, languages and stop ids, as packet strings and parameters.
pub fn audio_lm_contract(
    checkpoint: &std::path::Path,
) -> Result<(BTreeMap<String, u64>, BTreeMap<String, String>), String> {
    let json = |file: &str| -> Result<serde_json::Value, String> {
        serde_json::from_slice(
            &std::fs::read(checkpoint.join(file)).map_err(|e| format!("{file}: {e}"))?,
        )
        .map_err(|e| format!("{file}: {e}"))
    };
    let config = json("config.json")?;
    let thinker = &config["thinker_config"];
    let audio_token = thinker["audio_token_id"]
        .as_u64()
        .ok_or("audio_token_id missing")?;
    let mut stops = Vec::new();
    for file in ["generation_config.json", "config.json"] {
        let Ok(v) = json(file) else { continue };
        match &v["eos_token_id"] {
            serde_json::Value::Number(n) => stops.extend(n.as_u64()),
            serde_json::Value::Array(a) => stops.extend(a.iter().filter_map(|x| x.as_u64())),
            _ => {}
        }
        if !stops.is_empty() {
            break;
        }
    }
    if stops.is_empty() {
        return Err("no EOS ids".into());
    }
    let languages: Vec<String> = serde_json::from_value(config["support_languages"].clone())
        .map_err(|e| format!("support_languages: {e}"))?;
    const ALIASES: &[(&str, &str)] = &[
        ("zh", "Chinese"),
        ("en", "English"),
        ("yue", "Cantonese"),
        ("ar", "Arabic"),
        ("de", "German"),
        ("fr", "French"),
        ("es", "Spanish"),
        ("pt", "Portuguese"),
        ("id", "Indonesian"),
        ("it", "Italian"),
        ("ko", "Korean"),
        ("ru", "Russian"),
        ("th", "Thai"),
        ("vi", "Vietnamese"),
        ("ja", "Japanese"),
        ("tr", "Turkish"),
        ("hi", "Hindi"),
        ("ms", "Malay"),
        ("nl", "Dutch"),
        ("sv", "Swedish"),
        ("da", "Danish"),
        ("fi", "Finnish"),
        ("pl", "Polish"),
        ("cs", "Czech"),
        ("fil", "Filipino"),
        ("fa", "Persian"),
        ("el", "Greek"),
        ("hu", "Hungarian"),
        ("mk", "Macedonian"),
        ("ro", "Romanian"),
    ];
    let pre = json("preprocessor_config.json").unwrap_or_default();
    let mut parameters = BTreeMap::from([
        ("audio.token_id".into(), audio_token),
        (
            "audio.sample_rate".into(),
            pre["sampling_rate"].as_u64().unwrap_or(16_000),
        ),
        (
            "audio.max_seconds".into(),
            pre["chunk_length"].as_u64().unwrap_or(30),
        ),
        ("output.max_tokens".into(), 1024),
        ("prompt.context_max_tokens".into(), 256),
        ("stop.count".into(), stops.len() as u64),
    ]);
    for (i, id) in stops.iter().enumerate() {
        parameters.insert(format!("stop.{i}"), *id);
    }
    AUDIO_LM_POLICY.to_parameters(&mut parameters);
    let strings = BTreeMap::from([
        (
            "prompt.messages".into(),
            r#"[{"role":"system","content":"{context}"},{"role":"user","content":[{"type":"audio"}]}]"#.into(),
        ),
        ("audio.marker".into(), "<|audio_pad|>".into()),
        ("encoder.packet".into(), ENCODER_PACKET.into()),
        ("prompt.language_suffix".into(), "language {language}<asr_text>".into()),
        ("prompt.context_forbidden".into(), "<|\n<asr_text>".into()),
        ("output.text_marker".into(), "<asr_text>".into()),
        ("output.language_prefix".into(), "language ".into()),
        ("output.language_none".into(), "none".into()),
        ("languages".into(), languages.join("\n")),
        ("language.aliases".into(), ALIASES.iter().map(|(a, b)| format!("{a}={b}")).collect::<Vec<_>>().join("\n")),
    ]);
    Ok((parameters, strings))
}

/// Merge extra parameters and strings into every pipeline of a metadata section.
pub fn extend_pipeline_section(
    section: &mut packet::devbuild::SectionData,
    parameters: &BTreeMap<String, u64>,
    strings: &BTreeMap<String, String>,
) -> Result<(), String> {
    let mut metadata: plow_asset::packet_pipeline::PacketPipelines =
        serde_json::from_slice(&section.data).map_err(|e| e.to_string())?;
    for pipeline in &mut metadata.pipelines {
        pipeline
            .parameters
            .extend(parameters.iter().map(|(k, v)| (k.clone(), *v)));
        pipeline
            .strings
            .extend(strings.iter().map(|(k, v)| (k.clone(), v.clone())));
    }
    section.data = serde_json::to_vec(&metadata).map_err(|e| e.to_string())?;
    Ok(())
}
