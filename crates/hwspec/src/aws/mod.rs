//! AWS Trainium descriptors. One "SM" is one NeuronCore, `shared_mem` is its usable SBUF, and the matrix
//! engine is the Tensor Engine. PSUM and the per-engine figures have no GPU field; they are in
//! [`isa::NeuronIsa`], reached through [`crate::IsaLevel::neuron`].
//!
//! Every figure comes from the public Neuron SDK documentation and none is measured in plow yet;
//! `docs/bringup/isa/trn2.md` and `trn3.md` give the document for each one.

pub mod isa;
pub mod trn2;
pub mod trn3;
