//! AWS Trainium descriptors. One "SM" is one NeuronCore, `shared_mem` is its usable SBUF, and the matrix
//! engine is the Tensor Engine. PSUM and the per-engine figures have no GPU field; they are in
//! [`isa::NeuronIsa`], reached through [`crate::IsaLevel::neuron`].
//!
//! Every figure comes from the public Neuron SDK documentation unless its comment says it was measured;
//! `docs/bringup/isa/trn2.md` and `trn3.md` give the source of each one.

pub mod isa;
pub mod trn2;
pub mod trn3;
