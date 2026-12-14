//! Kernel cards: device kernels harvested at static shapes into StableHLO functions
//! (`scripts/gen_kernels/tpu/harvest.py`). The emitter names the kernel and operand types it
//! wants; a card that matches is placed in the module as text and called.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::hlo::{Elem, Func, Module, Ty, Val};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorSpec {
    pub dtype: String,
    pub shape: Vec<i64>,
}

impl TensorSpec {
    pub fn of(ty: &Ty) -> Self {
        Self {
            dtype: ty.elem.sig().to_string(),
            shape: ty.shape.clone(),
        }
    }

    fn ty(&self) -> Result<Ty, String> {
        let elem = Elem::from_sig(&self.dtype)
            .ok_or_else(|| format!("unknown element type {}", self.dtype))?;
        Ok(Ty::new(elem, &self.shape))
    }
}

/// What the emitter asks the harvest step for. `args` are positional; `None` omits an optional
/// operand of the kernel.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Request {
    pub kernel: String,
    pub args: Vec<Option<TensorSpec>>,
    pub params: serde_json::Value,
    pub settings: serde_json::Value,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Card {
    pub card: String,
    pub kernel: String,
    #[serde(default)]
    pub params: serde_json::Value,
    #[serde(default)]
    pub settings: serde_json::Value,
    pub args: Vec<TensorSpec>,
    /// Original positional indices of each entry in `args`, distinguishing omitted optionals.
    #[serde(default)]
    pub arg_positions: Vec<usize>,
    pub results: Vec<TensorSpec>,
    pub sha256: String,
    #[serde(default)]
    pub device_kind: String,
}

#[derive(Debug, Default)]
pub struct Catalog {
    dir: PathBuf,
    pub cards: Vec<Card>,
}

impl Catalog {
    pub fn load(dir: &Path) -> Result<Self, String> {
        let path = dir.join("catalog.json");
        let text =
            std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let cards: Vec<Card> =
            serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut kind: Option<&str> = None;
        for c in &cards {
            if c.device_kind.is_empty() {
                continue;
            }
            if let Some(prev) = kind {
                if prev != c.device_kind {
                    return Err(format!(
                        "{}: mixed device_kind ({prev:?} vs {:?}) in card {}",
                        path.display(),
                        c.device_kind,
                        c.card
                    ));
                }
            } else {
                kind = Some(c.device_kind.as_str());
            }
        }
        Ok(Self {
            dir: dir.to_path_buf(),
            cards,
        })
    }

    /// The card harvested for `request`, if the catalog has one.
    pub fn find(&self, request: &Request) -> Option<&Card> {
        let args: Vec<&TensorSpec> = request.args.iter().flatten().collect();
        let positions: Vec<usize> = request
            .args
            .iter()
            .enumerate()
            .filter_map(|(i, a)| a.is_some().then_some(i))
            .collect();
        let empty =
            |v: &serde_json::Value| v.is_null() || v.as_object().is_some_and(|o| o.is_empty());
        let same = |a: &serde_json::Value, b: &serde_json::Value| a == b || (empty(a) && empty(b));
        self.cards.iter().find(|c| {
            c.kernel == request.kernel
                && c.args.iter().collect::<Vec<_>>() == args
                && (c.arg_positions.is_empty() || c.arg_positions == positions)
                && same(&c.params, &request.params)
                && same(&c.settings, &request.settings)
        })
    }

    /// The card's function text, refused unless it is the text the catalog recorded.
    pub fn text(&self, card: &Card) -> Result<String, String> {
        let mut comps = Path::new(&card.card).components();
        let plain =
            matches!(comps.next(), Some(std::path::Component::Normal(_))) && comps.next().is_none();
        if !plain {
            return Err(format!("invalid card name {:?}", card.card));
        }
        let path = self.dir.join(format!("{}.mlir", card.card));
        let text =
            std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let digest: String = Sha256::digest(text.as_bytes())
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        if digest != card.sha256 {
            return Err(format!(
                "{}: digest {digest} is not the catalog's {}",
                path.display(),
                card.sha256
            ));
        }
        Ok(text)
    }

    /// Place `card` in `module` and call it from `f`. The operands must be exactly the card's.
    pub fn call(
        &self,
        module: &mut Module,
        f: &mut Func,
        card: &Card,
        args: &[&Val],
    ) -> Result<Val, String> {
        match self.call_all(module, f, card, args)?.as_slice() {
            [one] => Ok(one.clone()),
            _ => Err(format!("card {} does not have one result", card.card)),
        }
    }

    /// As [`Self::call`], for a card with any number of results.
    pub fn call_all(
        &self,
        module: &mut Module,
        f: &mut Func,
        card: &Card,
        args: &[&Val],
    ) -> Result<Vec<Val>, String> {
        let want: Vec<Ty> = card
            .args
            .iter()
            .map(TensorSpec::ty)
            .collect::<Result<_, _>>()?;
        let have: Vec<&Ty> = args.iter().map(|a| &a.ty).collect();
        if want.iter().collect::<Vec<_>>() != have {
            return Err(format!(
                "card {} takes {want:?}, called with {have:?}",
                card.card
            ));
        }
        let results: Vec<Ty> = card
            .results
            .iter()
            .map(TensorSpec::ty)
            .collect::<Result<_, _>>()?;
        module.card(self.text(card)?);
        Ok(match results.as_slice() {
            [one] => vec![f.call(&card.card, args, one.clone())],
            many => f.call_n(&card.card, args, many),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn catalog(dir: &Path, text: &str, sha: &str) -> Catalog {
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(dir.join("dot8_x.mlir"), text).unwrap();
        std::fs::write(
            dir.join("catalog.json"),
            format!(
                r#"[{{"card":"dot8_x","kernel":"dot8","params":{{"tr":false}},"settings":{{}},
                "args":[{{"dtype":"s8","shape":[1,256]}},{{"dtype":"s8","shape":[64,256]}}],
                "results":[{{"dtype":"f32","shape":[1,64]}}],"sha256":"{sha}"}}]"#
            ),
        )
        .unwrap();
        Catalog::load(dir).unwrap()
    }

    fn request(rows: i64) -> Request {
        Request {
            kernel: "dot8".into(),
            args: vec![
                Some(TensorSpec::of(&Ty::new(Elem::I8, &[rows, 256]))),
                Some(TensorSpec::of(&Ty::new(Elem::I8, &[64, 256]))),
            ],
            params: serde_json::json!({"tr": false}),
            settings: serde_json::Value::Null,
        }
    }

    #[test]
    fn a_card_is_found_by_kernel_operands_and_params_and_called_with_its_types() {
        let dir = std::env::temp_dir().join(format!("plow-tpu-cat-{}", std::process::id()));
        let text = "  func.func private @dot8_x() -> () {\n  }\n";
        let sha: String = Sha256::digest(text.as_bytes())
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        let cat = catalog(&dir, text, &sha);
        assert!(cat.find(&request(2)).is_none());
        let card = cat.find(&request(1)).unwrap();

        let mut m = Module::new("m");
        let mut f = Func::new("main", true);
        let x = f.arg(Ty::new(Elem::I8, &[1, 256]));
        let w = f.arg(Ty::new(Elem::I8, &[64, 256]));
        let y = cat.call(&mut m, &mut f, card, &[&x, &w]).unwrap();
        assert_eq!(y.ty, Ty::new(Elem::F32, &[1, 64]));
        assert!(cat.call(&mut m, &mut f, card, &[&w, &x]).is_err());
        f.ret(&[&y]);
        m.func(f);
        assert!(m.text().contains("call @dot8_x(%arg0, %arg1)"));

        let bad = catalog(&dir, text, "00");
        assert!(bad.text(&bad.cards[0]).unwrap_err().contains("digest"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn arg_positions_disambiguate_omitted_optionals_and_mixed_device_kind_is_refused() {
        let dir = std::env::temp_dir().join(format!("plow-tpu-cat-pos-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let spec = r#"{"dtype":"s8","shape":[1,256]}"#;
        std::fs::write(
            dir.join("catalog.json"),
            format!(
                r#"[
                  {{"card":"k_pos0","kernel":"k","params":{{}},"settings":{{}},
                    "args":[{spec}],"arg_positions":[0],"results":[{spec}],
                    "sha256":"aa","device_kind":"TPU v6 lite"}},
                  {{"card":"k_pos1","kernel":"k","params":{{}},"settings":{{}},
                    "args":[{spec}],"arg_positions":[1],"results":[{spec}],
                    "sha256":"bb","device_kind":"TPU v6 lite"}}
                ]"#
            ),
        )
        .unwrap();
        let cat = Catalog::load(&dir).unwrap();
        let s = TensorSpec::of(&Ty::new(Elem::I8, &[1, 256]));
        let r0 = Request {
            kernel: "k".into(),
            args: vec![Some(s.clone()), None],
            params: serde_json::Value::Null,
            settings: serde_json::Value::Null,
        };
        let r1 = Request {
            kernel: "k".into(),
            args: vec![None, Some(s)],
            params: serde_json::Value::Null,
            settings: serde_json::Value::Null,
        };
        assert_eq!(cat.find(&r0).unwrap().card, "k_pos0");
        assert_eq!(cat.find(&r1).unwrap().card, "k_pos1");

        // Mixed device_kind in one catalog is refused.
        std::fs::write(
            dir.join("catalog.json"),
            format!(
                r#"[
                  {{"card":"k_a","kernel":"k","params":{{}},"settings":{{}},
                    "args":[{spec}],"arg_positions":[0],"results":[{spec}],
                    "sha256":"aa","device_kind":"TPU v6 lite"}},
                  {{"card":"k_b","kernel":"k","params":{{}},"settings":{{}},
                    "args":[{spec}],"arg_positions":[1],"results":[{spec}],
                    "sha256":"bb","device_kind":"TPU v5e"}}
                ]"#
            ),
        )
        .unwrap();
        assert!(Catalog::load(&dir)
            .unwrap_err()
            .contains("mixed device_kind"));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
