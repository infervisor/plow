//! Google TPU descriptors. One chip is one executor: the vendor compiler owns everything below
//! the program boundary, so the per-core fields that describe our own kernels' budgets are zero.
pub mod tpu;
