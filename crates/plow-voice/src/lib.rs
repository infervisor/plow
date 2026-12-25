//! Call audio for speech serving, on the CPU: everything between the bytes a caller sends and the
//! samples a speech model reads, plus deciding when the caller is speaking.
//!
//! - [`g711`]: telephone bytes to samples.
//! - [`resample`]: any input rate to the 16 kHz everything else works at.
//! - [`audio_frontend`]: per-call signal measurements, high-pass and gain control.
//! - [`vad`]: the host executor of a `vad.frame.v1` packet and its segment policy.
//! - [`endpoint`]: cutting a continuous stream into utterances.
//! - [`turn`]: tracking speech and silence inside one turn.
//!
//! The crate reads no files, no environment and no configuration: a runtime builds these from
//! what it has loaded and feeds them samples. Nothing here needs a GPU.

pub mod audio_frontend;
pub mod endpoint;
pub mod g711;
pub mod resample;
pub mod turn;
pub mod vad;

pub use resample::SAMPLE_RATE;
