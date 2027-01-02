//! What a bundle has beside a Trainium packet and its tables, all in the packet's directory.

use std::collections::BTreeMap;

use serde::Deserialize;

/// [`crate::neuron_weights::PackedWeights`].
pub const PACKED_WEIGHTS: &str = "packed-weights.json";
/// [`TraceCheck`].
pub const TRACE_CHECK: &str = "trace-check.json";

/// Where `runtime/aws/tile_program.py` compiles, one directory per program. Its path is in the NEFF, so one
/// from elsewhere names the host that built it.
pub const WORK: &str = "/tmp/plow-neff/";

/// What `runtime/aws/trace_check.py` found in a trace of every executable: whether the order of its accesses
/// is enforced.
#[derive(Clone, Debug, Deserialize)]
pub struct TraceCheck {
    pub packet_sha256: String,
    pub passed: bool,
    /// Layers that no trace showed.
    pub missing: Vec<String>,
    pub programs: BTreeMap<String, Traced>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Traced {
    pub sha256: String,
    pub passed: bool,
    /// The version of libnrt that ran it.
    #[serde(default)]
    pub libnrt: Option<String>,
}

impl TraceCheck {
    /// Whether it is about this packet and these executables, by sha256, and every one passed.
    pub fn covers(&self, packet: &str, neffs: &BTreeMap<String, String>) -> Result<(), String> {
        let refuse = |why: String| Err(format!("{TRACE_CHECK}: {why}"));
        if self.packet_sha256 != packet {
            return refuse("it is of another packet.json".into());
        }
        for (neff, sha256) in neffs {
            match self.programs.get(neff) {
                None => return refuse(format!("{neff} was not checked")),
                Some(t) if t.sha256 != *sha256 => {
                    return refuse(format!("{neff} is not the file that was checked"));
                }
                Some(t) if !t.passed => return refuse(format!("{neff} failed")),
                Some(_) => {}
            }
        }
        if !self.passed || !self.missing.is_empty() {
            return refuse(format!("the check failed: {:?}", self.missing));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_trace_check_covers_only_what_it_saw_pass() {
        let neffs: BTreeMap<_, _> = [("a", "1"), ("b", "2")]
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .into();
        let good = serde_json::json!({
            "packet_sha256": "p", "passed": true, "missing": [], "limit_us": 5.0,
            "programs": {"a": {"sha256": "1", "passed": true}, "b": {"sha256": "2", "passed": true, "pairs": 3}},
        });
        let covers = |edit: &dyn Fn(&mut serde_json::Value)| {
            let mut v = good.clone();
            edit(&mut v);
            serde_json::from_value::<TraceCheck>(v)
                .unwrap()
                .covers("p", &neffs)
        };
        covers(&|_| ()).unwrap();
        for (edit, why) in [
            (
                &(|v: &mut serde_json::Value| v["packet_sha256"] = "q".into())
                    as &dyn Fn(&mut serde_json::Value),
                "another packet.json",
            ),
            (&|v| v["passed"] = false.into(), "the check failed"),
            (
                &|v| v["missing"] = vec!["29 layers"].into(),
                "the check failed",
            ),
            (
                &|v| v["programs"]["b"]["sha256"] = "3".into(),
                "b is not the file",
            ),
            (&|v| v["programs"]["a"]["passed"] = false.into(), "a failed"),
            (
                &|v| drop(v["programs"].as_object_mut().unwrap().remove("b")),
                "b was not checked",
            ),
        ] {
            let e = covers(edit).unwrap_err();
            assert!(e.contains(why), "{e}");
        }
    }
}
