//! TPU target: programs as StableHLO text with device kernels placed as harvested cards.

pub mod asr;
pub mod catalog;
pub mod checks;
pub mod hlo;
pub mod pieces;
pub mod plan;
pub mod programs;
pub mod routed;
pub mod weights;
