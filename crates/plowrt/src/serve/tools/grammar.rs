//! Tool calls as a grammar, in the model's own call syntax ([`ToolFormat`]): the markers pinned
//! to their tokens, the function name one of the declared ones, and the arguments the function's
//! `parameters` schema (JSON formats through `%json`; Gemma 4, Qwen3 XML and GLM through their own
//! value syntax). The parsers in [`super::parse`] read what it produces.

use std::collections::HashMap;

use serde_json::Value;

use super::request::{Force, ParseSpec, ToolDef};
use super::ToolFormat;
use crate::text::guided::{bound_whitespace, GrammarEnv};

const DS_CALLS_BEGIN: &str = "<｜tool▁calls▁begin｜>";
const DS_CALLS_END: &str = "<｜tool▁calls▁end｜>";
const DS_CALL_BEGIN: &str = "<｜tool▁call▁begin｜>";
const DS_CALL_END: &str = "<｜tool▁call▁end｜>";
const DS_SEP: &str = "<｜tool▁sep｜>";
const GQ: &str = "<|\"|>";

/// The Lark grammar the generation must match, or `None` when this request cannot be constrained
/// in its format (the parsers still validate it). `json`: the `response_format` schema, a reply
/// the turn may give instead of calls. A forced `tool_choice`'s opener is part of the grammar; the
/// caller feeds it as the guide's prefix. The `bool`: the grammar enforces every keyword of the
/// argument schemas, so `strict` arguments may stream before they are validated.
pub fn lark(env: &GrammarEnv, spec: &ParseSpec, json: Option<&Value>) -> Option<(String, bool)> {
    let mut b = Builder {
        env,
        rules: Vec::new(),
        refs: HashMap::new(),
        root: &Value::Null,
        n: 0,
        loose: false,
    };
    let forced = spec.force != Force::Auto;
    let tools: Vec<&ToolDef> = match &spec.force {
        Force::Named(n) => spec.tools.iter().filter(|t| &t.name == n).collect(),
        _ => spec.tools.iter().collect(),
    };
    // Harmony frames every answer in channels; only a forced call is constrained.
    if !forced
        && (spec.format == ToolFormat::Harmony || json.is_none() && !tools.iter().any(|t| t.strict))
    {
        return None;
    }
    // A Llama 3 call opens with text, so a JSON reply can parse as a call.
    if !forced && json.is_some() && spec.format == ToolFormat::Llama3Json {
        return None;
    }
    let section = b.section(spec.format, &tools, spec.parallel, forced)?;
    let start = if forced {
        section
    } else if let Some(schema) = json {
        let mut schema = schema.clone();
        bound_whitespace(&mut schema);
        format!("%json {schema} | {section}")
    } else {
        // Free text up to the first call, which must open on its own token.
        let first = b.env.lit(&spec.format.opener(None, 0));
        let id: u32 = first.strip_prefix("<[")?.split(']').next()?.parse().ok()?;
        let free = b.rule(format!("{}*", b.env.any_but(&[id])));
        format!("{free} | {free} {section}")
    };
    let mut g = format!("start: {start}\n");
    for r in &b.rules {
        g.push_str(r);
        g.push('\n');
    }
    Some((g, !b.loose))
}

struct Builder<'a> {
    env: &'a GrammarEnv,
    rules: Vec<String>,
    /// `$ref` → its rule, per tool.
    refs: HashMap<String, String>,
    /// The tool's `parameters`, for local `$ref`s.
    root: &'a Value,
    n: usize,
    /// A schema keyword the format's own value syntax does not enforce was met.
    loose: bool,
}

impl<'a> Builder<'a> {
    fn rule(&mut self, body: String) -> String {
        let name = format!("r{}", self.n);
        self.n += 1;
        self.rules.push(format!("{name}: {body}"));
        name
    }

    /// A rule name reserved now and defined later (recursive `$ref`s).
    fn reserve(&mut self) -> (String, usize) {
        let name = format!("r{}", self.n);
        self.n += 1;
        self.rules.push(String::new());
        (name, self.rules.len() - 1)
    }

    fn lit(&self, s: &str) -> String {
        self.env.lit(s)
    }

    /// The calls of one turn.
    fn section(
        &mut self,
        format: ToolFormat,
        tools: &[&'a ToolDef],
        parallel: bool,
        forced: bool,
    ) -> Option<String> {
        if tools.is_empty() {
            return None;
        }
        let mut alts = Vec::new();
        for t in tools {
            self.root = &t.params;
            self.refs.clear();
            // A forced call follows its schema like a strict one (vLLM's `required` does too).
            let schema = if (t.strict || forced) && t.params.is_object() {
                Some(&t.params)
            } else {
                None
            };
            alts.push(self.call(format, &t.name, schema)?);
        }
        let item = self.rule(alts.join(" | "));
        let many = |sep: &str| {
            if parallel {
                format!("{item} ({sep} {item})*")
            } else {
                item.clone()
            }
        };
        Some(match format {
            ToolFormat::Gemma4 => many("\"\""),
            ToolFormat::Hermes | ToolFormat::Qwen3Xml | ToolFormat::Glm45 => many("\"\\n\""),
            ToolFormat::Llama3Json => many("\"; \""),
            ToolFormat::Mistral => {
                format!("{} {} \"]\"", self.lit("[TOOL_CALLS] ["), many("\", \""))
            }
            ToolFormat::KimiK2 => format!(
                "{} {} {}",
                self.lit("<|tool_calls_section_begin|>"),
                many("\"\""),
                self.lit("<|tool_calls_section_end|>")
            ),
            ToolFormat::DeepSeekV3 | ToolFormat::DeepSeekV31 => format!(
                "{} {} {}",
                self.lit(DS_CALLS_BEGIN),
                many("\"\""),
                self.lit(DS_CALLS_END)
            ),
            // One call per message; its end is the stop token `<|call|>`.
            ToolFormat::Harmony => item,
        })
    }

    /// One call to `name`; `schema`: its arguments' schema, `None` for any object.
    fn call(
        &mut self,
        format: ToolFormat,
        name: &str,
        schema: Option<&'a Value>,
    ) -> Option<String> {
        let json = |b: &mut Self| b.json_args(schema);
        Some(match format {
            ToolFormat::Gemma4 => {
                let body = self.gemma_object_body(schema, 0);
                format!(
                    "{} {body} {}",
                    self.lit(&format!("<|tool_call>call:{name}{{")),
                    self.lit("}<tool_call|>")
                )
            }
            ToolFormat::Hermes => format!(
                "{} {} {}",
                self.lit(&format!(
                    "<tool_call>\n{{\"name\": \"{name}\", \"arguments\": "
                )),
                json(self),
                self.lit("}\n</tool_call>")
            ),
            ToolFormat::Llama3Json => format!(
                "{} {} \"}}\"",
                self.lit(&format!("{{\"name\": \"{name}\", \"parameters\": ")),
                json(self)
            ),
            ToolFormat::Mistral => format!(
                "{} {} \"}}\"",
                self.lit(&format!("{{\"name\": \"{name}\", \"arguments\": ")),
                json(self)
            ),
            ToolFormat::KimiK2 => format!(
                "{} /[0-9]+/ {} {} {}",
                self.lit(&format!("<|tool_call_begin|>functions.{name}:")),
                self.lit("<|tool_call_argument_begin|>"),
                json(self),
                self.lit("<|tool_call_end|>")
            ),
            ToolFormat::Harmony => format!(
                "{} {}",
                self.lit(&format!(
                    "<|channel|>commentary to=functions.{name} <|constrain|>json<|message|>"
                )),
                json(self)
            ),
            ToolFormat::DeepSeekV3 => format!(
                "{} {} {}",
                self.lit(&format!("{DS_CALL_BEGIN}function{DS_SEP}{name}\n```json\n")),
                json(self),
                self.lit(&format!("\n```{DS_CALL_END}"))
            ),
            ToolFormat::DeepSeekV31 => format!(
                "{} {} {}",
                self.lit(&format!("{DS_CALL_BEGIN}{name}{DS_SEP}")),
                json(self),
                self.lit(DS_CALL_END)
            ),
            ToolFormat::Qwen3Xml => {
                let ends = ["</function>", "</tool_call>"];
                let body = self.tagged_params(schema, &ends, |k| {
                    (format!("<parameter={k}>\n"), "\n</parameter>\n".to_string())
                })?;
                format!(
                    "{} {body} {}",
                    self.lit(&format!("<tool_call>\n<function={name}>\n")),
                    self.lit("</function>\n</tool_call>")
                )
            }
            ToolFormat::Glm45 => {
                let body = self.tagged_params(schema, &["</tool_call>"], |k| {
                    (
                        format!("<arg_key>{k}</arg_key>\n<arg_value>"),
                        "</arg_value>\n".to_string(),
                    )
                })?;
                format!(
                    "{} {body} {}",
                    self.lit(&format!("<tool_call>{name}\n")),
                    self.lit("</tool_call>")
                )
            }
        })
    }

    fn json_args(&mut self, schema: Option<&Value>) -> String {
        let mut s = schema
            .cloned()
            .unwrap_or_else(|| serde_json::json!({"type": "object"}));
        bound_whitespace(&mut s);
        format!("%json {s}")
    }

    /// Text up to and including `closer`: any token but the closer's own when it opens with one,
    /// else text up to the closer's first occurrence. `ends`: other markers the format's parser
    /// ends a value on, kept out of it when they are tokens.
    fn text_until(&mut self, closer: &str, ends: &[&str]) -> Option<String> {
        let lit = self.lit(closer);
        if let Some(rest) = lit.strip_prefix("<[") {
            let (id, _) = rest.split_once("]>")?;
            let mut ids = vec![id.parse().ok()?];
            ids.extend(ends.iter().filter_map(|e| self.env.added_id(e)));
            return Some(format!("{}* {lit}", self.env.any_but(&ids)));
        }
        // The text before any marker in the closer ends the value; the rest follows it.
        let (text, after) = match lit.find("<[") {
            Some(k) => {
                let text: String = serde_json::from_str(lit[..k].trim()).ok()?;
                (text, lit[k..].to_string())
            }
            None => (closer.to_string(), String::new()),
        };
        let name = format!("r{}", self.n);
        self.n += 1;
        self.rules
            .push(format!("{name}[suffix={}]: /(?s:.*)/", Value::from(text)));
        Some(format!("{name} {after}"))
    }

    // ---- Qwen3 XML and GLM: one tagged block per parameter ----

    fn tagged_params(
        &mut self,
        schema: Option<&'a Value>,
        ends: &[&str],
        tags: impl Fn(&str) -> (String, String),
    ) -> Option<String> {
        let props = schema
            .and_then(|s| s.get("properties"))
            .and_then(Value::as_object);
        let Some(props) = props.filter(|p| !p.is_empty()) else {
            // Any parameters: a key, then text.
            self.loose |= schema.is_some_and(|s| !open_object(s));
            let (open, close) = tags("\u{0}");
            let (pre, post) = open.split_once('\u{0}').expect("tag holds the key");
            let key = self.rule(r"/[A-Za-z_][A-Za-z0-9_.-]*/".into());
            let val = self.text_until(&close, ends)?;
            let one = format!("{} {key} {} {val}", self.lit(pre), self.lit(post));
            return Some(format!("({one})*"));
        };
        let required = required_of(schema.expect("has properties"));
        self.loose |= !covers(schema.expect("has properties"), props)
            || !enforced(schema.expect("has properties"));
        let mut items = Vec::new();
        for (k, v) in props {
            let (open, close) = tags(k);
            let val = if is_text(v) {
                self.loose |= !plain_text(v);
                match string_enum(v) {
                    Some(alts) => format!(
                        "({}) {}",
                        alts.iter()
                            .map(|a| self.lit(a))
                            .collect::<Vec<_>>()
                            .join(" | "),
                        self.lit(&close)
                    ),
                    None => self.text_until(&close, ends)?,
                }
            } else {
                let mut sub = v.clone();
                self.carry_defs(&mut sub);
                format!("{} {}", self.json_args(Some(&sub)), self.lit(&close))
            };
            items.push((format!("{} {val}", self.lit(&open)), required.contains(k)));
        }
        Some(self.chain(items, None))
    }

    /// A sub-schema embedded on its own keeps the tool's definitions for its `$ref`s.
    fn carry_defs(&self, sub: &mut Value) {
        for key in ["$defs", "definitions"] {
            if let (Some(d), Some(o)) = (self.root.get(key), sub.as_object_mut()) {
                o.entry(key).or_insert_with(|| d.clone());
            }
        }
    }

    /// `items` in order, each required or optional, joined by `sep` between those present.
    fn chain(&mut self, items: Vec<(String, bool)>, sep: Option<&str>) -> String {
        let sep = sep.map(|s| format!("{s} ")).unwrap_or_default();
        let (mut first, mut rest) = ("\"\"".to_string(), "\"\"".to_string());
        for (item, required) in items.into_iter().rev() {
            let (f, r) = if required {
                (format!("{item} {rest}"), format!("{sep}{item} {rest}"))
            } else {
                (
                    format!("{item} {rest} | {first}"),
                    format!("{sep}{item} {rest} | {rest}"),
                )
            };
            first = self.rule(f);
            rest = self.rule(r);
        }
        first
    }

    // ---- Gemma 4: `{key:<|"|>text<|"|>,n:1,o:{..},a:[..]}` ----

    fn gq(&self) -> String {
        self.lit(GQ)
    }

    fn gemma_string(&mut self) -> String {
        let body = self
            .text_until(GQ, &[])
            .unwrap_or_else(|| self.rule(r#"/[^<]*/"#.into()) + " " + &self.gq());
        format!("{} {body}", self.gq())
    }

    /// The members of an object, without its braces.
    fn gemma_object_body(&mut self, schema: Option<&'a Value>, depth: usize) -> String {
        let props = schema
            .and_then(|s| s.get("properties"))
            .and_then(Value::as_object)
            .filter(|p| !p.is_empty() && depth < 8);
        let Some(props) = props else {
            self.loose |= schema.is_some_and(|s| depth >= 8 || !open_object(s));
            let any = self.gemma_any();
            let key = self.gemma_key_any();
            let member = format!("{key} \":\" {any}");
            return format!("({member} (\",\" {member})*)?");
        };
        let required = required_of(schema.expect("has properties"));
        self.loose |= !covers(schema.expect("has properties"), props)
            || !enforced(schema.expect("has properties"));
        let mut items = Vec::new();
        for (k, v) in props {
            let key = if is_bare_key(k) {
                serde_json::Value::from(format!("{k}:")).to_string()
            } else {
                format!("{} {} {} \":\"", self.gq(), self.lit(k), self.gq())
            };
            let val = self.gemma_value(v, depth + 1);
            items.push((format!("{key} {val}"), required.contains(k)));
        }
        self.chain(items, Some("\",\""))
    }

    fn gemma_key_any(&mut self) -> String {
        self.rule(r"/[A-Za-z_][A-Za-z0-9_]*/".into())
    }

    /// Any value, untyped.
    fn gemma_any(&mut self) -> String {
        if let Some(r) = self.refs.get("<any>") {
            return r.clone();
        }
        let (name, at) = self.reserve();
        self.refs.insert("<any>".into(), name.clone());
        let s = self.gemma_string();
        let key = self.gemma_key_any();
        let body = format!(
            "{s} | {NUM} | \"true\" | \"false\" | \"null\" \
             | \"{{\" ({key} \":\" {name} (\",\" {key} \":\" {name})*)? \"}}\" \
             | \"[\" ({name} (\",\" {name})*)? \"]\""
        );
        self.rules[at] = format!("{name}: {body}");
        name
    }

    fn gemma_value(&mut self, s: &'a Value, depth: usize) -> String {
        self.loose |= depth > 8 || !enforced(s);
        if depth > 8 {
            return self.gemma_any();
        }
        if let Some(r) = s.get("$ref").and_then(Value::as_str) {
            if let Some(rule) = self.refs.get(r) {
                return rule.clone();
            }
            let Some(target) = resolve(self.root, r) else {
                self.loose = true;
                return self.gemma_any();
            };
            let (name, at) = self.reserve();
            self.refs.insert(r.to_string(), name.clone());
            let body = self.gemma_value(target, depth + 1);
            self.rules[at] = format!("{name}: {body}");
            return name;
        }
        if let Some(vals) = s.get("enum").and_then(Value::as_array) {
            let alts: Vec<String> = vals.iter().map(|v| self.gemma_literal(v)).collect();
            return format!("({})", alts.join(" | "));
        }
        if let Some(v) = s.get("const") {
            return self.gemma_literal(v);
        }
        for key in ["anyOf", "oneOf"] {
            if let Some(alts) = s.get(key).and_then(Value::as_array) {
                let alts: Vec<String> = alts
                    .iter()
                    .map(|a| self.gemma_value(a, depth + 1))
                    .collect();
                return format!("({})", alts.join(" | "));
            }
        }
        if let Some([one]) = s.get("allOf").and_then(Value::as_array).map(Vec::as_slice) {
            return self.gemma_value(one, depth + 1);
        }
        let types: Vec<&str> = match s.get("type") {
            Some(Value::String(t)) => vec![t.as_str()],
            Some(Value::Array(ts)) => ts.iter().filter_map(Value::as_str).collect(),
            _ if s.get("properties").is_some() => vec!["object"],
            _ if s.get("items").is_some() => vec!["array"],
            _ => return self.gemma_any(),
        };
        let alts: Vec<String> = types
            .into_iter()
            .map(|t| match t {
                "string" => self.gemma_string(),
                "integer" => INT.to_string(),
                "number" => NUM.to_string(),
                "boolean" => "(\"true\" | \"false\")".to_string(),
                "null" => "\"null\"".to_string(),
                "object" => {
                    let body = self.gemma_object_body(Some(s), depth);
                    format!("\"{{\" {body} \"}}\"")
                }
                "array" => {
                    let item = match s.get("items").filter(|i| i.is_object()) {
                        Some(i) => self.gemma_value(i, depth + 1),
                        None => self.gemma_any(),
                    };
                    if s.get("minItems").and_then(Value::as_u64).unwrap_or(0) > 0 {
                        format!("\"[\" {item} (\",\" {item})* \"]\"")
                    } else {
                        format!("\"[\" ({item} (\",\" {item})*)? \"]\"")
                    }
                }
                _ => self.gemma_any(),
            })
            .collect();
        format!("({})", alts.join(" | "))
    }

    /// A JSON value written in Gemma 4's syntax.
    fn gemma_literal(&self, v: &Value) -> String {
        match v {
            Value::String(s) => format!("{} {} {}", self.gq(), self.lit(s), self.gq()),
            Value::Object(o) => {
                let mut parts = vec!["\"{\"".to_string()];
                for (i, (k, x)) in o.iter().enumerate() {
                    if i > 0 {
                        parts.push("\",\"".into());
                    }
                    parts.push(Value::from(format!("{k}:")).to_string());
                    parts.push(self.gemma_literal(x));
                }
                parts.push("\"}\"".into());
                parts.join(" ")
            }
            Value::Array(a) => {
                let mut parts = vec!["\"[\"".to_string()];
                for (i, x) in a.iter().enumerate() {
                    if i > 0 {
                        parts.push("\",\"".into());
                    }
                    parts.push(self.gemma_literal(x));
                }
                parts.push("\"]\"".into());
                parts.join(" ")
            }
            other => Value::from(other.to_string()).to_string(),
        }
    }
}

const INT: &str = r"/-?(0|[1-9][0-9]*)/";
const NUM: &str = r"/-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?/";

const META: &[&str] = &[
    "description",
    "title",
    "default",
    "examples",
    "$schema",
    "$id",
    "$defs",
    "definitions",
];

/// The keywords [`Builder::gemma_value`] writes into its grammar; any other (`minimum`,
/// `maxLength`, `pattern`, `oneOf`'s exclusivity, ...) is left to validation.
fn enforced(s: &Value) -> bool {
    const KEYS: &[&str] = &[
        "type",
        "properties",
        "required",
        "items",
        "enum",
        "const",
        "allOf",
        "additionalProperties",
        "minItems",
    ];
    let Some(o) = s.as_object() else {
        return true;
    };
    // These replace the node: a sibling keyword would be dropped.
    let alone = ["$ref", "anyOf"].iter().any(|k| o.contains_key(*k));
    o.iter().all(|(k, v)| {
        META.contains(&k.as_str())
            || ["$ref", "anyOf"].contains(&k.as_str())
            || !alone
                && KEYS.contains(&k.as_str())
                && match k.as_str() {
                    "minItems" => v.as_u64().is_some_and(|n| n <= 1),
                    "allOf" => v.as_array().is_some_and(|a| a.len() == 1),
                    _ => true,
                }
    })
}

/// Every `required` key is declared, so the member chain can write it.
fn covers(schema: &Value, props: &serde_json::Map<String, Value>) -> bool {
    required_of(schema).iter().all(|k| props.contains_key(k))
}

/// An object schema with no declared members: any members satisfy it.
fn open_object(s: &Value) -> bool {
    s.as_object().is_none_or(|o| {
        o.iter().all(|(k, v)| {
            META.contains(&k.as_str())
                || k == "type" && v == "object"
                || k == "properties"
                || k == "additionalProperties" && v == true
        })
    })
}

/// A parameter written as raw text that any text satisfies (a string, or untyped), or a string
/// enum.
fn plain_text(s: &Value) -> bool {
    s.as_object().is_none_or(|o| {
        o.iter()
            .all(|(k, v)| META.contains(&k.as_str()) || k == "enum" || k == "type" && v == "string")
    })
}

fn required_of(schema: &Value) -> Vec<String> {
    schema
        .get("required")
        .and_then(Value::as_array)
        .map(|r| {
            r.iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default()
}

fn is_bare_key(k: &str) -> bool {
    let mut c = k.chars();
    c.next()
        .is_some_and(|f| f.is_ascii_alphabetic() || f == '_')
        && c.all(|ch| ch.is_ascii_alphanumeric() || ch == '_')
}

/// A parameter its format writes as raw text: a string, or untyped.
fn is_text(s: &Value) -> bool {
    match s.get("type") {
        Some(Value::String(t)) => t == "string",
        Some(_) => false,
        None => {
            string_enum(s).is_some()
                || s.get("properties").is_none()
                    && s.get("items").is_none()
                    && s.get("$ref").is_none()
        }
    }
}

fn string_enum(s: &Value) -> Option<Vec<String>> {
    let vals = s.get("enum")?.as_array()?;
    vals.iter()
        .map(|v| v.as_str().map(str::to_string))
        .collect()
}

fn resolve<'v>(root: &'v Value, r: &str) -> Option<&'v Value> {
    let path = r.strip_prefix("#/")?;
    path.split('/').try_fold(root, |v, seg| {
        v.get(seg.replace("~1", "/").replace("~0", "~"))
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use serde_json::json;

    use super::*;
    use crate::serve::reasoning::ReasoningMode;
    use crate::serve::tools::{stream::ToolStream, SpecialText};

    const MARKERS: &[&str] = &[
        "<|tool_call>",
        "<tool_call|>",
        GQ,
        "<tool_call>",
        "</tool_call>",
        "[TOOL_CALLS]",
        "<|tool_calls_section_begin|>",
        "<|tool_calls_section_end|>",
        "<|tool_call_begin|>",
        "<|tool_call_argument_begin|>",
        "<|tool_call_end|>",
        "<|channel|>",
        "<|constrain|>",
        "<|message|>",
        "<|call|>",
        DS_CALLS_BEGIN,
        DS_CALLS_END,
        DS_CALL_BEGIN,
        DS_CALL_END,
        DS_SEP,
        "<arg_key>",
        "</arg_key>",
        "<arg_value>",
        "</arg_value>",
        "<eos>",
    ];

    /// Bytes 0..256, then each marker as one special token.
    struct Vocab {
        env: GrammarEnv,
        eos: u32,
        call: u32,
    }

    fn vocab() -> Vocab {
        let mut pieces: Vec<Option<Vec<u8>>> = (0..=255u8).map(|b| Some(vec![b])).collect();
        let added: Vec<(String, u32)> = MARKERS
            .iter()
            .enumerate()
            .map(|(i, m)| (m.to_string(), 256 + i as u32))
            .collect();
        pieces.extend(MARKERS.iter().map(|_| None));
        let n = pieces.len();
        let id = |m: &str| added.iter().find(|(t, _)| t == m).unwrap().1;
        let (eos, call) = (id("<eos>"), id("<|call|>"));
        Vocab {
            env: GrammarEnv::new(pieces, n, added).unwrap(),
            eos,
            call,
        }
    }

    impl Vocab {
        fn text(&self, id: u32) -> String {
            match id {
                0..=255 => (id as u8 as char).to_string(),
                i => MARKERS[i as usize - 256].to_string(),
            }
        }

        fn encode(&self, mut s: &str) -> Vec<u32> {
            let mut ids = Vec::new();
            while !s.is_empty() {
                if let Some(i) = MARKERS.iter().position(|m| s.starts_with(m)) {
                    ids.push(256 + i as u32);
                    s = &s[MARKERS[i].len()..];
                } else {
                    let c = s.chars().next().unwrap();
                    let mut b = [0; 4];
                    ids.extend(c.encode_utf8(&mut b).bytes().map(u32::from));
                    s = &s[c.len_utf8()..];
                }
            }
            ids
        }
    }

    fn tools() -> Vec<ToolDef> {
        vec![
            ToolDef {
                name: "get_weather".into(),
                params: json!({"type": "object", "required": ["location"],
                    "additionalProperties": false,
                    "properties": {"location": {"type": "string"},
                        "unit": {"enum": ["c", "f"]},
                        "days": {"type": "integer"}}}),
                strict: true,
            },
            ToolDef {
                name: "search".into(),
                params: json!({"type": "object", "required": ["query", "filters"],
                    "additionalProperties": false,
                    "properties": {"query": {"type": "string"},
                        "filters": {"type": "object", "required": ["lang"],
                            "additionalProperties": false,
                            "properties": {"lang": {"enum": ["en", "fr"]}, "safe": {"type": "boolean"}}}}}),
                strict: true,
            },
        ]
    }

    fn spec(format: ToolFormat, force: Force) -> ParseSpec {
        ParseSpec {
            format,
            tools: Arc::new(tools()),
            parallel: true,
            force,
            history_calls: 0,
        }
    }

    /// One random walk through the grammar: (generated text, ended on a stop).
    /// `stop_odds`: a stop the grammar allows is taken one time in this many.
    fn walk(
        v: &Vocab,
        g: &mut crate::text::guided::Guide,
        seed: u64,
        format: ToolFormat,
        stop_odds: u64,
    ) -> (String, bool) {
        let closers: &[&str] = match format {
            ToolFormat::Qwen3Xml => &["\n</parameter>\n"],
            _ => &[],
        };
        let stop = [v.eos, v.call];
        let n = 256 + MARKERS.len();
        let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut rnd = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let mut out = String::new();
        for step in 0..20000 {
            let mut logits = vec![0f32; n];
            g.mask(&mut logits, &stop).unwrap();
            let ok: Vec<u32> = (0..n as u32)
                .filter(|&i| logits[i as usize].is_finite())
                .collect();
            assert!(!ok.is_empty(), "dead end after {out:?}");
            let structural: Vec<u32> = ok.iter().copied().filter(|&i| i >= 256).collect();
            // No exponents: a random one overflows the parser's f64.
            let text: Vec<u32> = ok
                .iter()
                .copied()
                .filter(|&i| {
                    ((0x20..0x7f).contains(&i) || i == u32::from(b'\n'))
                        && i != u32::from(b'e')
                        && i != u32::from(b'E')
                })
                .collect();
            // A long text run: spell a text closer (a model writes it; random bytes would not).
            if let Some((c, begun)) = closer_next(&out, closers).filter(|(c, _)| ok.contains(c)) {
                if begun || (step > 120 && rnd() % 2 == 0) {
                    g.advance(c, &stop).unwrap();
                    out.push(c as u8 as char);
                    continue;
                }
            }
            if let Some(&s) = ok.iter().find(|i| stop.contains(i)) {
                if rnd() % stop_odds == 0 {
                    return (out, s == v.eos || s == v.call);
                }
            }
            let pool = if !structural.is_empty() && (text.is_empty() || rnd() % 6 == 0) {
                structural
            } else if !text.is_empty() {
                text
            } else {
                ok
            };
            let t = pool[(rnd() % pool.len() as u64) as usize];
            if stop.contains(&t) {
                return (out, true);
            }
            g.advance(t, &stop).unwrap();
            out.push_str(&v.text(t));
        }
        (out, false)
    }

    /// The next byte of a text closer `out` has begun (`true`), or a closer's first byte.
    fn closer_next(out: &str, closers: &[&str]) -> Option<(u32, bool)> {
        // Only inside an open value, after its tag.
        let o = out.rfind("<parameter=")?;
        let value = &out[o + out[o..].find(">\n")? + 2..];
        if value.contains("\n</parameter>\n") {
            return None;
        }
        let mut first = None;
        for c in closers {
            for k in (1..c.len()).rev() {
                if value.ends_with(&c[..k]) {
                    return Some((u32::from(c.as_bytes()[k]), true));
                }
            }
            first.get_or_insert((u32::from(c.as_bytes()[0]), false));
        }
        first
    }

    /// The parser's reading of a constrained turn: (calls, content).
    fn parse(sp: &ParseSpec, opener: Option<&str>, text: &str) -> (Vec<(String, Value)>, String) {
        let strip = Arc::new(SpecialText::new(
            MARKERS.iter().map(|m| m.to_string()).collect(),
        ));
        let mut ts = ToolStream::new(Some(sp), ReasoningMode::None, false, strip, false);
        if let Some(o) = opener {
            ts.prime(o);
        }
        let mut content = String::new();
        content.push_str(ts.push(text).content.unwrap_or_default());
        content.push_str(ts.finish(false).content.unwrap_or_default());
        assert_eq!(ts.error(), None, "{text:?}");
        let calls = ts
            .take_calls()
            .into_iter()
            .map(|c| {
                let args: Value = serde_json::from_str(&c.function.arguments)
                    .unwrap_or_else(|e| panic!("{e}: {}", c.function.arguments));
                (c.function.name, args)
            })
            .collect();
        (calls, content)
    }

    fn check_calls(calls: &[(String, Value)], text: &str) {
        let defs = tools();
        for (name, args) in calls {
            let t = defs
                .iter()
                .find(|t| &t.name == name)
                .unwrap_or_else(|| panic!("{name}: {text:?}"));
            super::super::schema::validate(&t.params, args)
                .unwrap_or_else(|e| panic!("{e}: {args} {text:?}"));
        }
    }

    const ALL: [ToolFormat; 10] = [
        ToolFormat::Gemma4,
        ToolFormat::Hermes,
        ToolFormat::Qwen3Xml,
        ToolFormat::Glm45,
        ToolFormat::Llama3Json,
        ToolFormat::Mistral,
        ToolFormat::KimiK2,
        ToolFormat::Harmony,
        ToolFormat::DeepSeekV3,
        ToolFormat::DeepSeekV31,
    ];

    #[test]
    fn forced_calls_parse_and_match_their_schema_in_every_format() {
        let v = vocab();
        for format in ALL {
            for force in [Force::Required, Force::Named("search".into())] {
                let sp = spec(format, force.clone());
                let (g, _) = lark(&v.env, &sp, None).unwrap_or_else(|| panic!("{format:?}"));
                let opener = sp.opener().unwrap();
                for seed in 0..12 {
                    let mut guide = v
                        .env
                        .guide_lark(g.clone(), &v.encode(&opener))
                        .unwrap_or_else(|e| panic!("{format:?} {e}\n{g}"));
                    let (text, ended) = walk(&v, &mut guide, seed, format, 4);
                    assert!(ended, "{format:?} never ended: {text:?}");
                    let (calls, _) = parse(&sp, Some(&opener), &text);
                    assert!(!calls.is_empty(), "{format:?} {force:?}: {opener}{text}");
                    if let Force::Named(n) = &force {
                        assert!(calls.iter().all(|(c, _)| c == n), "{calls:?}");
                    }
                    check_calls(&calls, &text);
                }
            }
        }
    }

    #[test]
    fn strict_calls_in_free_text_match_their_schema() {
        let v = vocab();
        for format in ALL {
            let sp = spec(format, Force::Auto);
            let Some((g, _)) = lark(&v.env, &sp, None) else {
                // The call opens with text (Llama 3) or every answer is framed (harmony).
                assert!(
                    matches!(format, ToolFormat::Llama3Json | ToolFormat::Harmony),
                    "{format:?}"
                );
                continue;
            };
            let mut seen = 0;
            for seed in 0..40 {
                let mut guide = v
                    .env
                    .guide_lark(g.clone(), &[])
                    .unwrap_or_else(|e| panic!("{format:?} {e}\n{g}"));
                let (text, ended) = walk(&v, &mut guide, seed, format, 64);
                assert!(ended, "{format:?} never ended: {text:?}");
                let (calls, _) = parse(&sp, None, &text);
                seen += calls.len();
                check_calls(&calls, &text);
            }
            assert!(seen > 0, "{format:?}: no call in 40 walks");
        }
    }

    #[test]
    fn a_keyword_the_syntax_cannot_write_marks_the_grammar_loose() {
        let v = vocab();
        let exact = |format: ToolFormat, days: Value| {
            let mut sp = spec(format, Force::Required);
            Arc::make_mut(&mut sp.tools)[0].params["properties"]["days"] = days;
            lark(&v.env, &sp, None).unwrap().1
        };
        for format in ALL {
            assert!(exact(format, json!({"type": "integer"})), "{format:?}");
        }
        let bounded = json!({"type": "integer", "minimum": 1, "maximum": 7});
        let short = json!({"type": "string", "maxLength": 3});
        for format in [ToolFormat::Gemma4, ToolFormat::Qwen3Xml, ToolFormat::Glm45] {
            assert!(!exact(format, short.clone()), "{format:?}");
        }
        assert!(!exact(ToolFormat::Gemma4, bounded.clone()));
        assert!(!exact(
            ToolFormat::Gemma4,
            json!({"oneOf": [{"type": "integer"}]})
        ));
        assert!(!exact(ToolFormat::Gemma4, json!({"$ref": "#/$defs/none"})));
        // JSON formats embed the schema whole; Qwen/GLM embed non-text values the same way.
        for format in [ToolFormat::Hermes, ToolFormat::Qwen3Xml, ToolFormat::Glm45] {
            assert!(exact(format, bounded.clone()), "{format:?}");
        }
    }

    #[test]
    fn a_json_reply_or_calls() {
        let v = vocab();
        let schema = json!({"type": "object", "required": ["intent"], "additionalProperties": false,
            "properties": {"intent": {"enum": ["book", "cancel"]}}});
        // `response_format` is refused for harmony's channel framing.
        for format in ALL.into_iter().filter(|&f| f != ToolFormat::Harmony) {
            let mut sp = spec(format, Force::Auto);
            Arc::make_mut(&mut sp.tools)
                .iter_mut()
                .for_each(|t| t.strict = false);
            let Some((g, _)) = lark(&v.env, &sp, Some(&schema)) else {
                // A Llama 3 call opens with text: a JSON reply could parse as a call.
                assert_eq!(format, ToolFormat::Llama3Json);
                continue;
            };
            let (mut replies, mut called) = (0, 0);
            for seed in 0..30 {
                let mut guide = v
                    .env
                    .guide_lark(g.clone(), &[])
                    .unwrap_or_else(|e| panic!("{format:?} {e}\n{g}"));
                let (text, ended) = walk(&v, &mut guide, seed, format, 4);
                assert!(ended, "{format:?} never ended: {text:?}");
                let (calls, content) = parse(&sp, None, &text);
                if calls.is_empty() {
                    let reply: Value = serde_json::from_str(content.trim())
                        .unwrap_or_else(|e| panic!("{format:?} {e}: {text:?}"));
                    super::super::schema::validate(&schema, &reply).unwrap();
                    replies += 1;
                } else {
                    assert!(content.trim().is_empty(), "{format:?}: {text:?}");
                    called += 1;
                }
            }
            assert!(
                replies > 0 && called > 0,
                "{format:?}: {replies} replies, {called} calls"
            );
        }
    }
}
