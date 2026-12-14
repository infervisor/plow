//! A checkpoint tensor argument in a TPU object signature.

use super::hlo::{Elem, Ty};
use plow_asset::tpu_object::{ArgKind, ArgSig, WeightPart};

#[derive(Clone, Debug, PartialEq)]
pub struct Weight {
    /// The checkpoint tensor, or `cat/<..>` for one assembled from `parts` at load.
    pub name: String,
    pub ty: Ty,
    pub parts: Vec<WeightPart>,
}

impl Weight {
    pub fn bytes(&self) -> u64 {
        let elem = match self.ty.elem {
            Elem::F32 | Elem::I32 | Elem::U32 => 4,
            Elem::Bf16 => 2,
            _ => 1,
        };
        self.ty.shape.iter().product::<i64>() as u64 * elem
    }

    pub fn arg(&self) -> ArgSig {
        ArgSig {
            name: self.name.clone(),
            kind: ArgKind::Weight,
            dtype: self.ty.elem.sig().into(),
            shape: self.ty.shape.clone(),
            result: None,
            parts: self.parts.clone(),
        }
    }
}
