//! Shared compile-time geometry, weight-binding, and `encdec.greedy.v1` pipeline metadata builders
//! used by both `canary` (Canary-1B-v2 / Indic-Transcribe-Flex) and `encdec` (Cohere Transcribe 2).

use std::collections::BTreeMap;

use packet::devbuild::{Builder, Model, SectionData};
use plow_asset::packet_pipeline::{
    PacketPipeline, PacketPipelines, PipelineDType, PipelineTensor, SECTION, VERSION,
};
use plow_asset::packet_weights::{
    BatchNormFoldOutput, PacketWeights, WeightBinding, WeightDType, WeightSource, WeightTransform,
    SECTION as PACKET_WEIGHTS_SECTION, VERSION as PACKET_WEIGHTS_VERSION,
};

use crate::checkpoint::TensorReader;
use crate::speech_common::ada_fp8_row_bytes;

pub const BN_EPS: f64 = 1e-5;
pub const MAX_SLOTS: u32 = 256;
pub const MAX_ENC_PER_SLOT: u32 = 384;
/// Decoder KV capacity per slot (prompt + generated). 576 guarantees >= 512 output tokens
/// excluding prompt (up to 567-571 tokens) while keeping 8-slot/32-slot KV slabs exact
/// multiples of 2 MiB CUDA VMM granularity (Canary/Indic 2.25 MiB/slot/layer, Cohere 9 MiB/slot).
pub const MAX_DEC_PER_SLOT: u32 = 576;
pub const MAX_ENC_ROWS: u32 = 4096;
pub const MAX_SUB_BATCH: u32 = 16;

pub const SUB_RUNGS: &[(u32, u32)] = &[
    (1, 256),
    (1, 512),
    (1, 1024),
    (1, 1536),
    (1, 2048),
    (1, 3584),
    (4, 512),
    (4, 1024),
    (4, 1536),
    (16, 512),
    (16, 1024),
    (16, 1536),
];

pub const ENC_RUNGS: &[u32] = &[
    64, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096,
];

pub const DEC_RUNGS: &[u32] = &[1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256];

#[inline]
pub fn sub_out_len(mel_frames: u32) -> u32 {
    let t1 = (mel_frames + 1) / 2;
    let t2 = (t1 + 1) / 2;
    (t2 + 1) / 2
}

/// Declarative checkpoint-to-packet weight binder shared across encoder-decoder ASR emitters.
pub(crate) struct WeightBinder<'a> {
    reader: &'a TensorReader,
    bindings: Vec<WeightBinding>,
}

impl<'a> WeightBinder<'a> {
    pub(crate) fn new(reader: &'a TensorReader) -> Self {
        Self {
            reader,
            bindings: Vec::new(),
        }
    }

    pub(crate) fn into_bindings(self) -> Vec<WeightBinding> {
        self.bindings
    }

    pub(crate) fn check_elems(&self, name: &str, expected: usize) -> Result<WeightSource, String> {
        let got = self.reader.elem_count(name)?;
        if got != expected {
            return Err(format!("{name}: expected {expected} elems, got {got}"));
        }
        self.reader.weight_source(name)
    }

    pub(crate) fn bind_raw(
        &mut self,
        b: &mut Builder,
        tensor: String,
        bytes: u64,
        sources: Vec<WeightSource>,
        transform: WeightTransform,
    ) -> u32 {
        let handle = b.tensor(&tensor, bytes);
        self.bindings.push(WeightBinding {
            tensor,
            sources,
            transform,
        });
        handle
    }

    pub(crate) fn bind_bf16_rows(
        &mut self,
        b: &mut Builder,
        tensor: String,
        entries: &[(&str, usize)],
        n: usize,
        k: usize,
    ) -> Result<u32, String> {
        let mut sources = Vec::with_capacity(entries.len());
        let mut all_bf16 = true;
        let mut total_rows = 0usize;
        for &(name, rows) in entries {
            let src = self.check_elems(name, rows * k)?;
            all_bf16 &= src.dtype == WeightDType::Bf16;
            sources.push(src);
            total_rows += rows;
        }
        if total_rows != n {
            return Err(format!("{tensor}: row sum {total_rows} != expected {n}"));
        }
        let transform = if all_bf16 && sources.len() == 1 {
            WeightTransform::Raw
        } else if all_bf16 {
            WeightTransform::Concat
        } else {
            WeightTransform::Bf16
        };
        Ok(self.bind_raw(b, tensor, (n as u64) * (k as u64) * 2, sources, transform))
    }

    /// Bind 1 or more matrices into Ada/Hopper Row-FP8 format, automatically choosing zero-conversion
    /// `RowFp8Prepacked` when the checkpoint already stores `(F8_E4M3, F32 scale)` tensors.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn bind_fp8_rows(
        &mut self,
        b: &mut Builder,
        tensor: String,
        entries: &[(&str, usize)],
        n: usize,
        k: usize,
        row_offset: usize,
        transpose_inner: Option<[usize; 2]>,
    ) -> Result<u32, String> {
        let mut raw_sources = Vec::with_capacity(entries.len());
        let mut prepacked_sources = Vec::with_capacity(entries.len() * 2);
        let mut all_prepacked = true;
        for &(name, rows) in entries {
            let src = self.check_elems(name, rows * k)?;
            if src.dtype == WeightDType::F8E4M3 {
                let scale = self
                    .reader
                    .fp8_row_scale_source(name, rows)
                    .ok_or_else(|| {
                        format!("{name}: F8_E4M3 weight is missing matching [{rows}] F32 row scale")
                    })?;
                prepacked_sources.push(src.clone());
                prepacked_sources.push(scale);
            } else {
                all_prepacked = false;
            }
            raw_sources.push(src);
        }
        let (sources, transform) = if all_prepacked {
            (
                prepacked_sources,
                WeightTransform::RowFp8Prepacked {
                    n,
                    k,
                    row_offset,
                    transpose_inner,
                },
            )
        } else {
            (
                raw_sources,
                WeightTransform::RowFp8 {
                    n,
                    k,
                    row_offset,
                    transpose_inner,
                },
            )
        };
        Ok(self.bind_raw(
            b,
            tensor,
            ada_fp8_row_bytes(n as u32, k as u32),
            sources,
            transform,
        ))
    }

    pub(crate) fn bind_f32(
        &mut self,
        b: &mut Builder,
        name: &str,
        len: usize,
    ) -> Result<u32, String> {
        let src = self.check_elems(name, len)?;
        let transform = match src.dtype {
            WeightDType::F32 => WeightTransform::Raw,
            WeightDType::Bf16 => WeightTransform::WidenBf16ToF32,
            _ => WeightTransform::F32,
        };
        Ok(self.bind_raw(b, name.to_string(), (len as u64) * 4, vec![src], transform))
    }

    pub(crate) fn bind_f32_concat(
        &mut self,
        b: &mut Builder,
        tensor: String,
        entries: &[(&str, usize)],
    ) -> Result<u32, String> {
        let mut sources = Vec::with_capacity(entries.len());
        let mut total = 0usize;
        let mut all_f32 = true;
        let mut all_bf16 = true;
        for &(name, len) in entries {
            let src = self.check_elems(name, len)?;
            all_f32 &= src.dtype == WeightDType::F32;
            all_bf16 &= src.dtype == WeightDType::Bf16;
            sources.push(src);
            total += len;
        }
        let transform = if all_f32 {
            WeightTransform::Concat
        } else if all_bf16 {
            WeightTransform::WidenBf16ToF32
        } else {
            WeightTransform::F32
        };
        Ok(self.bind_raw(b, tensor, (total as u64) * 4, sources, transform))
    }

    pub(crate) fn bind_f16(
        &mut self,
        b: &mut Builder,
        name: &str,
        len: usize,
    ) -> Result<u32, String> {
        let src = self.check_elems(name, len)?;
        let transform = match src.dtype {
            WeightDType::F16 => WeightTransform::Raw,
            _ => WeightTransform::F16,
        };
        Ok(self.bind_raw(
            b,
            format!("{name}#f16"),
            (len as u64) * 2,
            vec![src],
            transform,
        ))
    }

    /// Fold BatchNorm1d into a depthwise 1D convolution `(weight, bias)` pair (`[K, C]` transposed F32).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn bind_dwconv_bn_folded(
        &mut self,
        b: &mut Builder,
        out_prefix: &str,
        dw_w_name: &str,
        dw_b_name: &str,
        bn_w_name: &str,
        bn_b_name: &str,
        bn_mean_name: &str,
        bn_var_name: &str,
        c: usize,
        k: usize,
        eps: f64,
    ) -> Result<(u32, u32), String> {
        let sources = vec![
            self.check_elems(dw_w_name, c * k)?,
            self.check_elems(dw_b_name, c)?,
            self.check_elems(bn_w_name, c)?,
            self.check_elems(bn_b_name, c)?,
            self.check_elems(bn_mean_name, c)?,
            self.check_elems(bn_var_name, c)?,
        ];
        let w = self.bind_raw(
            b,
            format!("{out_prefix}.dw_folded.w"),
            (k * c * 4) as u64,
            sources.clone(),
            WeightTransform::BatchNormFoldDw1d {
                c,
                k,
                eps_bits: eps.to_bits(),
                has_dw_bias: true,
                transpose_kc: true,
                output: BatchNormFoldOutput::Weight,
            },
        );
        let bias = self.bind_raw(
            b,
            format!("{out_prefix}.dw_folded.b"),
            (c * 4) as u64,
            sources,
            WeightTransform::BatchNormFoldDw1d {
                c,
                k,
                eps_bits: eps.to_bits(),
                has_dw_bias: true,
                transpose_kc: true,
                output: BatchNormFoldOutput::Bias,
            },
        );
        Ok((w, bias))
    }
}

pub(crate) struct EncDecTensorHandles {
    pub fb_t: u32,
    pub sub_in: u32,
    pub sub_len1: u32,
    pub sub_len2: u32,
    pub sub_len3: u32,
    pub sub_proj: u32,
    pub enc_x: u32,
    pub enc_row_bounds: u32,
    pub enc_row_meta: u32,
    pub dec_tok_in: u32,
    pub dec_meta: u32,
    pub dec_tok_out: u32,
    pub kv_self: u32,
    pub kv_cross: u32,
}

pub(crate) struct EncDecMetadataSpec<'a> {
    pub served_name: &'a str,
    pub enc_dim: u32,
    pub max_sub_mel_elems: u64,
    pub max_sub_proj_rows: u64,
    pub eos_id: u32,
    pub pad_id: u32,
    pub prompt_ids: &'a [u32],
    pub lang_src_idx: Option<usize>,
    pub lang_tgt_idx: Option<usize>,
    pub lang_itn_idx: Option<usize>,
    pub lang_rom_idx: Option<usize>,
    /// Outer stripe count for `state.self_kv`/`state.cross_kv` (`1` = slot-outer, `dec_layers` = layer-outer).
    pub kv_stripes: u32,
}

/// Build the canonical `encdec.greedy.v1` `PacketPipelines` + `PacketWeights` sections.
pub(crate) fn build_encdec_metadata_sections(
    model: &Model,
    program_map: BTreeMap<String, u32>,
    handles: &EncDecTensorHandles,
    spec: &EncDecMetadataSpec<'_>,
    bindings: Vec<WeightBinding>,
) -> Result<Vec<SectionData>, String> {
    let mut pipe_tensors = BTreeMap::new();
    let add_t = |map: &mut BTreeMap<String, PipelineTensor>,
                 key: &str,
                 handle: u32,
                 dtype: PipelineDType,
                 shape: Vec<u64>| {
        map.insert(
            key.to_string(),
            PipelineTensor {
                name: model.tensors[handle as usize].name.clone(),
                dtype,
                shape,
            },
        );
    };
    add_t(
        &mut pipe_tensors,
        "audio.frontend.filterbank",
        handles.fb_t,
        PipelineDType::F32,
        vec![128, 257],
    );
    add_t(
        &mut pipe_tensors,
        "sub.in",
        handles.sub_in,
        PipelineDType::F32,
        vec![spec.max_sub_mel_elems],
    );
    add_t(
        &mut pipe_tensors,
        "sub.len1",
        handles.sub_len1,
        PipelineDType::U32,
        vec![u64::from(MAX_SUB_BATCH)],
    );
    add_t(
        &mut pipe_tensors,
        "sub.len2",
        handles.sub_len2,
        PipelineDType::U32,
        vec![u64::from(MAX_SUB_BATCH)],
    );
    add_t(
        &mut pipe_tensors,
        "sub.len3",
        handles.sub_len3,
        PipelineDType::U32,
        vec![u64::from(MAX_SUB_BATCH)],
    );
    add_t(
        &mut pipe_tensors,
        "sub.proj",
        handles.sub_proj,
        PipelineDType::F32,
        vec![spec.max_sub_proj_rows, u64::from(spec.enc_dim)],
    );
    add_t(
        &mut pipe_tensors,
        "enc.x",
        handles.enc_x,
        PipelineDType::F32,
        vec![u64::from(MAX_ENC_ROWS), u64::from(spec.enc_dim)],
    );
    add_t(
        &mut pipe_tensors,
        "enc.row_bounds",
        handles.enc_row_bounds,
        PipelineDType::U32,
        vec![u64::from(MAX_ENC_ROWS), 2],
    );
    add_t(
        &mut pipe_tensors,
        "enc.row_meta",
        handles.enc_row_meta,
        PipelineDType::U32,
        vec![u64::from(MAX_ENC_ROWS), 2],
    );
    add_t(
        &mut pipe_tensors,
        "dec.tokens_in",
        handles.dec_tok_in,
        PipelineDType::U32,
        vec![u64::from(MAX_SLOTS)],
    );
    add_t(
        &mut pipe_tensors,
        "dec.meta",
        handles.dec_meta,
        PipelineDType::U32,
        vec![u64::from(MAX_SLOTS), 4],
    );
    add_t(
        &mut pipe_tensors,
        "dec.tokens_out",
        handles.dec_tok_out,
        PipelineDType::U32,
        vec![u64::from(MAX_SLOTS)],
    );
    add_t(
        &mut pipe_tensors,
        "dec.self_kv",
        handles.kv_self,
        PipelineDType::Bf16,
        vec![model.tensors[handles.kv_self as usize].bytes / 2],
    );
    add_t(
        &mut pipe_tensors,
        "dec.cross_kv",
        handles.kv_cross,
        PipelineDType::Bf16,
        vec![model.tensors[handles.kv_cross as usize].bytes / 2],
    );

    let mut params = BTreeMap::new();
    params.insert("audio.sample_rate".into(), 16_000);
    params.insert("audio.min_samples".into(), 8_000);
    params.insert("audio.max_samples".into(), 30 * 16_000);
    params.insert("audio.frontend.kind".into(), 1);
    params.insert("audio.frontend.fft".into(), 512);
    params.insert("audio.frontend.window".into(), 400);
    params.insert("audio.frontend.hop".into(), 160);
    params.insert("audio.frontend.bins".into(), 128);
    params.insert(
        "audio.frontend.preemphasis_f32".into(),
        u64::from(0.97f32.to_bits()),
    );
    params.insert("audio.frontend.center_window".into(), 1);
    params.insert("audio.frontend.periodic_hann".into(), 0);
    params.insert("audio.frontend.normalize_per_feature".into(), 1);
    params.insert("audio.frontend.mask_invalid_frames".into(), 1);
    params.insert(
        "audio.frontend.log_guard_f32".into(),
        u64::from((2.0f32).powi(-24).to_bits()),
    );
    params.insert("encdec.encoder_width".into(), u64::from(spec.enc_dim));
    params.insert("encdec.sub_halvings".into(), 3);
    params.insert("encdec.max_slots".into(), u64::from(MAX_SLOTS));
    params.insert(
        "encdec.max_enc_per_slot".into(),
        u64::from(MAX_ENC_PER_SLOT),
    );
    params.insert(
        "encdec.max_dec_per_slot".into(),
        u64::from(MAX_DEC_PER_SLOT),
    );
    params.insert("encdec.max_enc_rows".into(), u64::from(MAX_ENC_ROWS));
    params.insert(
        "encdec.kv_stripes".into(),
        u64::from(spec.kv_stripes.max(1)),
    );
    params.insert("encdec.eos_id".into(), u64::from(spec.eos_id));
    params.insert("encdec.pad_id".into(), u64::from(spec.pad_id));
    params.insert("encdec.prompt_len".into(), spec.prompt_ids.len() as u64);
    if let Some(src_idx) = spec.lang_src_idx {
        params.insert("encdec.lang_prompt_src_idx".into(), src_idx as u64);
    }
    if let Some(tgt_idx) = spec.lang_tgt_idx {
        params.insert("encdec.lang_prompt_tgt_idx".into(), tgt_idx as u64);
    }
    if let Some(itn_idx) = spec.lang_itn_idx {
        params.insert("encdec.lang_prompt_itn_idx".into(), itn_idx as u64);
    }
    if let Some(rom_idx) = spec.lang_rom_idx {
        params.insert("encdec.lang_prompt_rom_idx".into(), rom_idx as u64);
    }
    for (idx, &tok) in spec.prompt_ids.iter().enumerate() {
        params.insert(format!("encdec.prompt.{idx}"), u64::from(tok));
    }

    let mut strings = BTreeMap::new();
    strings.insert("served_name".into(), spec.served_name.to_string());

    let metadata = PacketPipelines {
        version: VERSION,
        pipelines: vec![PacketPipeline {
            strings,
            name: "transcribe".into(),
            driver: "encdec.greedy.v1".into(),
            programs: program_map,
            tensors: pipe_tensors,
            parameters: params,
        }],
    };
    let section = SectionData {
        kind: packet::devbuild::SECT_METADATA,
        name: SECTION.into(),
        data: serde_json::to_vec(&metadata).map_err(|e| e.to_string())?,
    };
    let pw = PacketWeights {
        version: PACKET_WEIGHTS_VERSION,
        gguf_file: None,
        bindings,
    };
    pw.validate()?;
    let pw_section = SectionData {
        kind: packet::devbuild::SECT_METADATA,
        name: PACKET_WEIGHTS_SECTION.into(),
        data: serde_json::to_vec(&pw).map_err(|e| format!("packet_weights.json: {e}"))?,
    };
    Ok(vec![section, pw_section])
}
