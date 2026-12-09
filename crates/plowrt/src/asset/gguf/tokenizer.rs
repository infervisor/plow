//! A GGUF's embedded BPE tokenizer as Hugging Face `tokenizer.json` and `tokenizer_config.json`.
//!
//! GGUF names the pre-tokenizer (`tokenizer.ggml.pre`) instead of carrying it. Each name below
//! is rebuilt as the pre-tokenizer of the Hugging Face tokenizer that llama.cpp gives that name;
//! an unlisted name is refused, because a guessed split tokenizes without error and wrongly.

use gguf_rs_lib::format::metadata::{Metadata, MetadataValue};
use serde_json::{json, Map, Value};

use super::hf::{int, reject};
use crate::Result;

const CONTROL: u64 = 3;
const USER_DEFINED: u64 = 4;

const LLAMA3_SPLIT: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const QWEN2_SPLIT: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

struct Pre {
    normalizer: Value,
    pre_tokenizer: Value,
    ignore_merges: bool,
}

fn split(regex: &str) -> Value {
    json!({"type": "Sequence", "pretokenizers": [
        {"type": "Split", "pattern": {"Regex": regex}, "behavior": "Isolated", "invert": false},
        {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false},
    ]})
}

fn pre(name: &str) -> Result<Pre> {
    let nfc = json!({"type": "NFC"});
    let byte_level = json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true});
    let (normalizer, pre_tokenizer, ignore_merges) = match name {
        "llama-bpe" | "llama3" | "llama-v3" => (Value::Null, split(LLAMA3_SPLIT), true),
        "qwen2" => (nfc, split(QWEN2_SPLIT), false),
        "smollm" => (
            Value::Null,
            json!({"type": "Sequence", "pretokenizers": [
                {"type": "Digits", "individual_digits": true},
                byte_level,
            ]}),
            false,
        ),
        "gpt-2" => (Value::Null, byte_level, false),
        other => {
            return Err(reject(format!(
                "GGUF pre-tokenizer {other:?} is not supported (supported: llama-bpe, qwen2, \
                 smollm, gpt-2)"
            )))
        }
    };
    Ok(Pre {
        normalizer,
        pre_tokenizer,
        ignore_merges,
    })
}

fn array<'a>(meta: &'a Metadata, key: &str) -> Result<&'a [MetadataValue]> {
    match meta.get(key) {
        Some(MetadataValue::Array(a)) => Ok(&a.values),
        _ => Err(reject(format!("GGUF metadata {key} is missing"))),
    }
}

/// `(tokenizer.json, tokenizer_config.json)`.
pub fn files(meta: &Metadata, context: u64) -> Result<(Value, Value)> {
    let model = meta.get_string("tokenizer.ggml.model").unwrap_or_default();
    if model != "gpt2" {
        return Err(reject(format!(
            "GGUF tokenizer model {model:?} is not supported (only byte-level BPE, \"gpt2\")"
        )));
    }
    let pre = pre(meta.get_string("tokenizer.ggml.pre").unwrap_or_default())?;
    let tokens: Vec<&str> = array(meta, "tokenizer.ggml.tokens")?
        .iter()
        .map(|t| {
            t.as_str()
                .ok_or_else(|| reject("GGUF token is not a string"))
        })
        .collect::<Result<_>>()?;
    let types = array(meta, "tokenizer.ggml.token_type")?;
    if types.len() != tokens.len() {
        return Err(reject("GGUF token_type and tokens differ in length"));
    }

    let mut vocab = Map::with_capacity(tokens.len());
    let mut added = Vec::new();
    let mut decoder = Map::new();
    for (id, (&content, kind)) in tokens.iter().zip(types).enumerate() {
        if vocab.contains_key(content) {
            return Err(reject(format!("GGUF vocabulary repeats token {content:?}")));
        }
        vocab.insert(content.to_string(), json!(id));
        let kind = int(kind).unwrap_or(0);
        if kind == CONTROL || kind == USER_DEFINED {
            let entry = json!({
                "content": content, "single_word": false, "lstrip": false, "rstrip": false,
                "normalized": false, "special": kind == CONTROL,
            });
            decoder.insert(id.to_string(), entry.clone());
            let mut entry = entry;
            entry["id"] = json!(id);
            added.push(entry);
        }
    }
    let merges: Vec<Value> = array(meta, "tokenizer.ggml.merges")?
        .iter()
        .map(|m| {
            m.as_str()
                .and_then(|m| m.split_once(' '))
                .map(|(a, b)| json!([a, b]))
                .ok_or_else(|| reject("GGUF merge is not a token pair"))
        })
        .collect::<Result<_>>()?;

    let token = |key: &str| {
        meta.get(&format!("tokenizer.ggml.{key}_token_id"))
            .and_then(int)
            .and_then(|id| tokens.get(id as usize).copied())
    };
    let bos = token("bos");
    let add_bos = meta
        .get_bool("tokenizer.ggml.add_bos_token")
        .unwrap_or(false)
        && bos.is_some();
    let post_processor = match bos.filter(|_| add_bos) {
        Some(bos) => {
            let id = vocab[bos].clone();
            json!({"type": "TemplateProcessing",
                "single": [{"SpecialToken": {"id": bos, "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}],
                "pair": [{"SpecialToken": {"id": bos, "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}},
                         {"SpecialToken": {"id": bos, "type_id": 1}}, {"Sequence": {"id": "B", "type_id": 1}}],
                "special_tokens": {bos: {"id": bos, "ids": [id], "tokens": [bos]}}})
        }
        None => Value::Null,
    };

    let tokenizer = json!({
        "version": "1.0", "truncation": null, "padding": null,
        "added_tokens": added,
        "normalizer": pre.normalizer,
        "pre_tokenizer": pre.pre_tokenizer,
        "post_processor": post_processor,
        "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
        "model": {"type": "BPE", "dropout": null, "unk_token": null,
            "continuing_subword_prefix": null, "end_of_word_suffix": null, "fuse_unk": false,
            "byte_fallback": false, "ignore_merges": pre.ignore_merges,
            "vocab": vocab, "merges": merges},
    });
    let mut config = json!({
        "add_bos_token": add_bos,
        "added_tokens_decoder": decoder,
        "bos_token": bos, "eos_token": token("eos"),
        "pad_token": token("padding"), "unk_token": token("unknown"),
        "clean_up_tokenization_spaces": false,
        "model_max_length": context,
        "tokenizer_class": "PreTrainedTokenizerFast",
    });
    if let Some(template) = meta.get_string("tokenizer.chat_template") {
        config["chat_template"] = json!(template);
    }
    Ok((tokenizer, config))
}
