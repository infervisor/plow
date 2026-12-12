use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::{self, Write};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct BoxInput {
    id: Option<String>,
    desc: Option<String>,
    bbox: Option<[f64; 4]>,
    from: Option<String>,
    src_bbox: Option<[f64; 4]>,
    tgt_bbox: Option<[f64; 4]>,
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

pub(super) fn canvas(boxes: &[BoxInput], references: usize) -> Result<Vec<Value>, &'static str> {
    let grid =
        |values: [f64; 4]| values.map(|v| (v.clamp(0., 1.) * 1000.).round_ties_even() as i32);
    // Even the shortest serialized box uses more than 32 bytes before the id and description.
    let mut budget = 32768usize;
    let mut rows = Vec::new();
    for (i, b) in boxes.iter().enumerate() {
        let desc = b.desc.as_deref().unwrap_or("");
        let source = b.from.as_deref().unwrap_or("");
        let id = b.id.as_deref().unwrap_or("");
        budget = budget
            .checked_sub(32 + id.len() + desc.len() + source.len())
            .ok_or("layout exceeds the 32768-byte prompt limit")?;
        let id = if id.is_empty() {
            std::borrow::Cow::Owned(format!("obj_{}", i + 1))
        } else {
            std::borrow::Cow::Borrowed(id)
        };
        if let Some(bounds) = b.bbox {
            if b.src_bbox.is_some() || b.tgt_bbox.is_some() || b.from.is_some() {
                return Err("bbox cannot be combined with edit box fields");
            }
            rows.push(json!({"id":id, "bbox":grid(bounds), "desc":desc}));
            continue;
        }
        let source_attached = source
            .strip_prefix("ref_image_")
            .and_then(|n| n.parse::<usize>().ok())
            .is_some_and(|index| index < references);
        let valid_source = match (b.src_bbox, b.tgt_bbox) {
            (Some(_), _) => source_attached,
            (None, Some(_)) => source == "target" && references > 0,
            (None, None) => false,
        };
        if !valid_source {
            return Err("edit boxes require an attached source or a new target element");
        }
        rows.push(json!({
            "id":id, "from":source, "src_bbox":b.src_bbox.map(grid),
            "tgt_bbox":b.tgt_bbox.map(grid), "desc":desc
        }));
    }
    Ok(rows)
}

pub(super) fn caption(prompt: &str, locked: &[Value]) -> String {
    format!("{} {}", prompt.trim(), policy_json(locked))
}

pub(super) fn request(prompt: &str, locked: &[Value]) -> String {
    format!("ORIGINAL PROMPT:\n{}\n\nLOCKED BOUNDING-BOX ANNOTATIONS ([y_min, x_min, y_max, x_max] on a 0-1000 canvas, with (0, 0) at the top-left). This is an authoritative JSON list of dictionaries; preserve every supplied identity, provenance value, null, and coordinate exactly:\n{}",prompt.trim(),policy_json(locked))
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
    fn edit_layout_retains_reference_identity_and_removal() {
        let boxes: Vec<BoxInput> = serde_json::from_value(json!([{"id":"hat","from":"ref_image_1","src_bbox":[0.1,0.2,0.3,0.4],"tgt_bbox":null,"desc":"red hat"}])).unwrap();
        assert!(canvas(&boxes, 1).is_err());
        let table = canvas(&boxes, 2).unwrap();
        assert_eq!(
            caption(" Remove <hat>. ", &table),
            r#"Remove <hat>. [{"id": "hat", "from": "ref_image_1", "src_bbox": [100, 200, 300, 400], "tgt_bbox": null, "desc": "red hat"}]"#
        );
    }
    #[test]
    fn preserves_user_coordinates_and_reconciles_renamed_objects() {
        let boxes = serde_json::from_value::<Vec<BoxInput>>(
            json!([{"id":"boat","bbox":[0.0125,-0.1,0.75,1.2],"desc":"Sailboat"}]),
        )
        .unwrap();
        let locked = canvas(&boxes, 0).unwrap();
        let text = request(" Lake ", &locked);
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
