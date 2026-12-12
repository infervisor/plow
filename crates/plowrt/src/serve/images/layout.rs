use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::{self, Write};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct BoxInput {
    id: Option<String>,
    desc: Option<String>,
    bbox: [f64; 4],
}

// The publisher template includes the default Python JSON separators in its tokenized input.
struct PolicyFormat;
impl serde_json::ser::Formatter for PolicyFormat {
    fn begin_array_value<W: ?Sized + Write>(&mut self, w: &mut W, first: bool) -> io::Result<()> {
        if first {
            Ok(())
        } else {
            w.write_all(b", ")
        }
    }
    fn begin_object_key<W: ?Sized + Write>(&mut self, w: &mut W, first: bool) -> io::Result<()> {
        self.begin_array_value(w, first)
    }
    fn begin_object_value<W: ?Sized + Write>(&mut self, w: &mut W) -> io::Result<()> {
        w.write_all(b": ")
    }
}

fn policy_json(value: &[Value]) -> String {
    let mut bytes = Vec::new();
    value
        .serialize(&mut serde_json::Serializer::with_formatter(
            &mut bytes,
            PolicyFormat,
        ))
        .unwrap();
    String::from_utf8(bytes).unwrap()
}

pub(super) fn request(prompt: &str, boxes: &[BoxInput]) -> (String, Vec<Value>) {
    let locked: Vec<_> = boxes
        .iter()
        .enumerate()
        .map(|(i, b)| {
            let id =
                b.id.as_ref()
                    .filter(|s| !s.is_empty())
                    .cloned()
                    .unwrap_or_else(|| format!("obj_{}", i + 1));
            let bbox = b
                .bbox
                .map(|v| (v.clamp(0., 1.) * 1000.).round_ties_even() as i32);
            json!({"id":id, "bbox":bbox, "desc":b.desc.as_deref().unwrap_or("")})
        })
        .collect();
    let text = format!("ORIGINAL PROMPT:\n{}\n\nLOCKED BOUNDING-BOX ANNOTATIONS ([y_min, x_min, y_max, x_max] on a 0-1000 canvas, with (0, 0) at the top-left). This is an authoritative JSON list of dictionaries; preserve every supplied identity, provenance value, null, and coordinate exactly:\n{}",prompt.trim(),policy_json(&locked));
    (text, locked)
}

fn coords(row: &Value) -> Option<[f64; 4]> {
    let [a, b, c, d] = row["bbox"].as_array()?.as_slice() else {
        return None;
    };
    let v = [a.as_f64()?, b.as_f64()?, c.as_f64()?, d.as_f64()?];
    (v[0] >= 0.
        && v[1] >= 0.
        && v[2] > v[0]
        && v[3] > v[1]
        && v[2] <= 1000.
        && v[3] <= 1000.
        && v[2].max(v[3]) > 1.)
        .then_some(v)
}

fn overlap(a: [f64; 4], b: [f64; 4]) -> f64 {
    let area = |b: [f64; 4]| (b[2] - b[0]) * (b[3] - b[1]);
    let intersection =
        (a[2].min(b[2]) - a[0].max(b[0])).max(0.) * (a[3].min(b[3]) - a[1].max(b[1])).max(0.);
    intersection / (area(a) + area(b) - intersection)
}

pub(super) fn reconcile(text: &str, mut locked: Vec<Value>) -> String {
    let (caption, mut generated) = text
        .rmatch_indices('[')
        .find_map(|(i, _)| {
            serde_json::from_str::<Vec<Value>>(&text[i..])
                .ok()
                .map(|rows| (text[..i].trim_end(), rows))
        })
        .unwrap_or_else(|| (text.trim(), Vec::new()));
    let mut caption = caption.to_owned();
    let mut renamed = HashMap::new();
    for lock in &locked {
        let id = &lock["id"];
        if generated.iter().any(|row| row["id"] == *id) {
            continue;
        }
        let Some(bounds) = coords(lock) else { continue };
        for row in &generated {
            let Some(old) = row["id"].as_str() else {
                continue;
            };
            if !renamed.contains_key(old)
                && !locked.iter().any(|v| v["id"] == old)
                && coords(row).is_some_and(|v| overlap(v, bounds) >= 0.9)
            {
                renamed.insert(old.to_owned(), id.as_str().unwrap().to_owned());
                break;
            }
        }
    }
    for (old, new) in &renamed {
        caption = caption.replace(&format!("<{old}>"), &format!("<{new}>"));
    }
    for row in &mut generated {
        if let Some(new) = row["id"].as_str().and_then(|id| renamed.get(id)) {
            row["id"] = new.clone().into();
        }
    }
    for lock in &mut locked {
        if let Some(desc) = generated
            .iter()
            .rev()
            .find(|row| row["id"] == lock["id"])
            .and_then(|r| r["desc"].as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            lock["desc"] = desc.into();
        }
    }
    for row in generated {
        let Some(id) = row["id"].as_str() else {
            continue;
        };
        let Some(desc) = row["desc"]
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            continue;
        };
        if id.starts_with(|c: char| c.is_ascii_alphabetic())
            && id.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_')
            && caption.contains(&format!("<{id}>"))
            && coords(&row).is_some()
            && !locked.iter().any(|v| v["id"] == id)
        {
            locked.push(json!({"id":id,"bbox":row["bbox"],"desc":desc}));
        }
    }
    format!("{caption} {}", policy_json(&locked))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn preserves_user_coordinates_and_reconciles_renamed_objects() {
        let boxes = serde_json::from_value::<Vec<BoxInput>>(
            json!([{"id":"boat","bbox":[0.0125,-0.1,0.75,1.2],"desc":"Sailboat"}]),
        )
        .unwrap();
        let (text, locked) = request(" Lake ", &boxes);
        assert!(
            text.ends_with(r#"[{"id": "boat", "bbox": [12, 0, 750, 1000], "desc": "Sailboat"}]"#)
        );
        let caption = r#"A <yacht> and a <bird>. [{"id":"yacht","bbox":[14,0,749,999],"desc":" White sail "},{"id":"bird","bbox":[10,10,20,20],"desc":"Gull"},{"id":"extra","bbox":[0,0,10,10],"desc":"Unused"}]"#;
        assert_eq!(
            reconcile(caption, locked),
            r#"A <boat> and a <bird>. [{"id": "boat", "bbox": [12, 0, 750, 1000], "desc": "White sail"}, {"id": "bird", "bbox": [10, 10, 20, 20], "desc": "Gull"}]"#
        );
    }
}
