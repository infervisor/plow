//! OpenAI `response_format`: `json_object` and `json_schema`.
//!
//! Where the engine samples on the host, the schema is compiled to a grammar that masks every
//! step ([`crate::text::guided`]): the output matches by construction. Elsewhere the generation
//! starts inside the object ([`OPENER`] ends the prompt). Either way the finished text is parsed
//! and, for `json_schema`, checked with [`crate::serve::tools::schema`]: output that fails is an
//! error, never a 200.

use serde_json::Value;

/// Written after the generation prompt when no grammar constrains the output.
pub const OPENER: &str = "{";

#[derive(Clone, Debug)]
pub enum Kind {
    Object,
    Schema(Value),
}

#[derive(Clone, Debug)]
pub struct JsonFormat {
    pub kind: Kind,
    /// The prompt ends with [`OPENER`]; the reply's `content` starts with it.
    pub opened: bool,
    /// A grammar constrains the reply, so it streams as generated (and is still checked at the
    /// end, which only a cut-off reply fails).
    pub live: bool,
}

/// `None` for an absent format or `{"type": "text"}`.
pub fn parse(format: Option<&Value>) -> Result<Option<JsonFormat>, String> {
    let Some(format) = format.filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let kind = match format.get("type").and_then(Value::as_str) {
        Some("text") => return Ok(None),
        Some("json_object") => Kind::Object,
        Some("json_schema") => {
            let schema = format
                .get("json_schema")
                .and_then(|j| j.get("schema"))
                .filter(|s| s.is_object())
                .ok_or("`response_format.json_schema.schema` must be a JSON schema object")?;
            let object_root = match schema.get("type") {
                None => true,
                Some(Value::String(t)) => t == "object",
                Some(Value::Array(ts)) => ts.iter().any(|t| t == "object"),
                Some(_) => false,
            };
            if !object_root {
                return Err(
                    "`response_format.json_schema.schema` must have `type: \"object\"` at its root"
                        .into(),
                );
            }
            Kind::Schema(schema.clone())
        }
        _ => {
            return Err(
                "`response_format.type` must be \"text\", \"json_object\" or \"json_schema\""
                    .into(),
            )
        }
    };
    Ok(Some(JsonFormat {
        kind,
        opened: true,
        live: false,
    }))
}

impl JsonFormat {
    /// The schema a grammar enforces (`json_object`: any object).
    pub fn grammar_schema(&self) -> Value {
        match &self.kind {
            Kind::Object => serde_json::json!({"type": "object"}),
            Kind::Schema(s) => s.clone(),
        }
    }

    /// The reply's `content` from the generated text: the first JSON value, with whatever the
    /// model wrote after it dropped. `truncated`: the generation was cut short, which the error
    /// for an incomplete value says.
    pub fn finish(&self, generated: &str, truncated: bool) -> Result<String, String> {
        let opener = if self.opened { OPENER } else { "" };
        let mut text = String::with_capacity(opener.len() + generated.len());
        text.push_str(opener);
        text.push_str(generated);
        let start = text.len() - text.trim_start().len();
        let mut values = serde_json::Deserializer::from_str(&text[start..]).into_iter::<Value>();
        let value = match values.next() {
            Some(Ok(v)) => v,
            Some(Err(e)) if truncated && e.is_eof() => {
                return Err(
                    "the model's output was cut off before the JSON was complete; raise \
                     `max_tokens`"
                        .into(),
                )
            }
            Some(Err(e)) => return Err(format!("the model's output is not valid JSON: {e}")),
            None if truncated => {
                return Err(
                    "the model's output was cut off before the JSON began; raise `max_tokens`"
                        .into(),
                )
            }
            None => return Err("the model's output is not valid JSON: it is empty".into()),
        };
        let end = start + values.byte_offset();
        if let Kind::Schema(schema) = &self.kind {
            crate::serve::tools::schema::validate(schema, &value)
                .map_err(|e| format!("the model's output does not match the schema: {e}"))?;
        }
        text.truncate(end);
        text.drain(..start);
        Ok(text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn formats_parse_or_are_refused() {
        assert!(parse(None).unwrap().is_none());
        assert!(parse(Some(&json!({"type": "text"}))).unwrap().is_none());
        assert!(matches!(
            parse(Some(&json!({"type": "json_object"}))),
            Ok(Some(JsonFormat {
                kind: Kind::Object,
                opened: true,
                ..
            }))
        ));
        let schema =
            |s: Value| json!({"type": "json_schema", "json_schema": {"name": "x", "schema": s}});
        assert!(matches!(
            parse(Some(&schema(json!({"type": "object"})))),
            Ok(Some(JsonFormat {
                kind: Kind::Schema(_),
                ..
            }))
        ));
        assert!(parse(Some(&schema(json!({"$ref": "#/$defs/a"})))).is_ok());
        assert!(parse(Some(&schema(json!({"type": "array"})))).is_err());
        assert!(parse(Some(&json!({"type": "json_schema"}))).is_err());
        assert!(parse(Some(&json!({"type": "xml"}))).is_err());
    }

    #[test]
    fn finish_returns_the_first_value_or_an_error() {
        let object = JsonFormat {
            kind: Kind::Object,
            opened: true,
            live: false,
        };
        assert_eq!(
            object.finish("\"a\": 1}\nanything else", false).unwrap(),
            "{\"a\": 1}"
        );
        assert!(object.finish("\"a\": }", false).is_err());
        assert!(object.finish("\"a\": 1", false).is_err());
        assert!(object
            .finish("\"a\": 1", true)
            .unwrap_err()
            .contains("max_tokens"));
        assert!(object.finish("\"a\": }", true).is_err());

        let mut schema = JsonFormat {
            kind: Kind::Schema(json!({"type": "object", "required": ["intent"],
                "additionalProperties": false,
                "properties": {"intent": {"enum": ["book", "cancel"]}}})),
            opened: true,
            live: false,
        };
        assert_eq!(
            schema.finish("\"intent\": \"book\"}", false).unwrap(),
            "{\"intent\": \"book\"}"
        );
        let err = schema.finish("\"intent\": \"sing\"}", false).unwrap_err();
        assert!(err.contains("$.intent"), "{err}");
        assert!(schema.finish("\"intent\": \"book\"}", true).is_ok());
        assert!(schema.finish("\"other\": 1}", true).is_err());

        // A grammar-constrained reply carries its own opener, after any leading whitespace.
        schema.opened = false;
        assert_eq!(
            schema.finish(" {\"intent\": \"book\"}", false).unwrap(),
            "{\"intent\": \"book\"}"
        );
        assert!(schema.finish("", true).unwrap_err().contains("max_tokens"));
    }
}
