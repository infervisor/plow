//! §D Executor set + counters + queues + OOB.
//!
//! Owns the counter pool, per-executor packet queues, and the bidirectional
//! out-of-band channel, and brings the persistent kernels up once. The hot path
//! (enqueue packet, poll counter) touches only lock-free structures here.

#[cfg(feature = "hsa")]
mod chain_admission;
#[cfg(any(feature = "hsa", feature = "cuda"))]
mod kv_layout;
pub mod pdl_spec;
pub(crate) mod tensor_bindings;
pub(crate) mod terminal_layout;

/// The AMD/gfx950 serving engine — a port of the proven `gemma4_chat.c` driver,
/// deliberately separate from the CUDA engine because the two differ in kind
/// (segmented dispatch, three kernels, per-phase scheduler, static LDS).
#[cfg(feature = "hsa")]
pub mod amd;
#[cfg(feature = "hsa")]
mod amd_gemm_blk;
#[cfg(feature = "hsa")]
mod amd_gemm_lt;
#[cfg(feature = "hsa")]
mod amd_gemma4_glu;
#[cfg(feature = "hsa")]
mod amd_index_fp8;
#[cfg(feature = "hsa")]
mod amd_index_fp8_prefill;
#[cfg(feature = "hsa")]
mod amd_index_tp;
#[cfg(feature = "hsa")]
mod amd_mla_bf16;
#[cfg(feature = "hsa")]
mod amd_mla_fold;
#[cfg(feature = "hsa")]
mod amd_mla_pf_dense;
#[cfg(feature = "hsa")]
mod amd_moe_aiter;
#[cfg(feature = "hsa")]
mod amd_rope;
#[cfg(feature = "hsa")]
mod amd_sparse_mla;
#[cfg(feature = "hsa")]
pub(crate) use amd_sparse_mla::{skippable_unions, SPAN_MIN_PRIOR};
#[cfg(feature = "neuron")]
pub mod neuron;
/// Core reservation and thread priority for the CPU prefill-head pool. Gated on
/// `cpu` because a head runs on `exec::cpu`, so a build without it has no head
/// to place — and that is also where `libc` enters the dependency set.
#[cfg(feature = "cpu")]
pub mod affinity;
/// N [`amd::AmdEngine`] ranks stepped as one: the host half of the inline
/// collective. Decode is launch-all-then-drain-all; prefill is per-segment,
/// all-ranks, with a host barrier — see the module note for why the two differ.
#[cfg(feature = "hsa")]
pub mod amd_tp;
/// Apple Neural Engine executor: CoreML programs built from plow weights, run at segment
/// boundaries of the Metal walk. See `plans/apple-silicon-backend.md` §4.5.
#[cfg(all(feature = "ane", target_os = "macos"))]
pub mod ane;
#[cfg(all(feature = "ane", target_os = "macos"))]
pub mod ane_mlp;
/// Apple Silicon GPU engine: the device-ISA interpreter as a Metal kernel over the CPU
/// engine's unified-memory tensors. See `plans/apple-silicon-backend.md`.
#[cfg(all(feature = "metal", target_os = "macos"))]
pub mod apple;
pub mod counters;
/// CPU engine: device-ISA interpreter on persistent pinned worker threads,
/// C kernels via `cpu::ffi`. See `plans/cpu-backend.md`.
pub mod cpu;
/// Narrows a loaded packet from its emitted context CEILING to the live bound
/// this server serves (`PLOW_LIVE_CTX`).
pub mod ctx_bound;
/// The device surface the interpreter engine drives, as a trait — the step
/// that lets `gpu` stop being CUDA-only. Not gated on a vendor feature: it is
/// the definition both backends implement.
pub mod device_api;
#[cfg(any(feature = "hsa", feature = "cuda", feature = "neuron"))]
pub mod engine_affinity;
pub mod engine_thread;
#[cfg(feature = "cuda")]
pub mod gpu;
pub mod health;
pub mod host;
pub mod indirection;
/// Byte-copy planning for a CPU-prefilled head's KV rows.
// Allowed dead until the head pool calls it. The planning rules are tested on
// their own and land with the KV contract they depend on, rather than arriving
// in the same commit as the pool that drives them.
#[allow(dead_code)]
pub mod kv_handoff;
#[allow(dead_code)]
pub(crate) mod kv_image;
/// KV write-row sites + prefill-chunk rebasing, shared by the AMD and CPU engines.
// Prefill-chunk helpers are only exercised by an engine with a prefill path (AMD today).
#[cfg_attr(not(feature = "hsa"), allow(dead_code))]
pub mod kvrow;
pub mod mixed_packet;
#[cfg(feature = "hsa")]
pub(crate) mod mixed_program;
pub mod mixed_step_staging;
pub mod oob;
pub mod packet_runtime;
#[cfg(target_os = "linux")]
pub mod proc_group;
pub mod queue;
#[cfg(feature = "hsa")]
mod rank_pool;
/// Multi-GPU (tensor-parallel) device group: peer buffers, cross-GPU counters,
/// and the per-token launch discipline. See the design notes.
pub mod tp;

use std::sync::Arc;

use packet::Program;

use crate::device::{Backend, ExecutorTarget, LaunchCfg};
use crate::exec::counters::CounterPool;
use crate::Result;

/// Device-local executor id (SM/CU/thread index).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ExecId(pub u32);

/// The live set of executors on one backend, plus their coordination memory.
pub struct ExecutorSet {
    backend: Arc<dyn Backend>,
    targets: Vec<ExecutorTarget>,
}

impl ExecutorSet {
    /// Enumerate executors and launch the persistent kernel(s) once.
    pub fn bringup(backend: Arc<dyn Backend>) -> Result<Self> {
        let targets = backend.enumerate();
        let cfg = LaunchCfg {
            executors: targets.len() as u32,
            workers: targets.first().map(|t| t.worker_count).unwrap_or(1),
        };
        // A real backend loads the prebuilt module first; the CPU backend's
        // launch is a no-op (cooperative interpret drives it per iteration).
        //
        // AMD is neither: `exec::amd` owns its code objects. It loads the
        // per-phase gfx950 objects from the assets' `hsaco` dir and dispatches
        // them itself, so there is no generic prebuilt persistent kernel to
        // bring up here — and asking for one hands `module_load` an EMPTY
        // image, which is the `hsa_code_object_reader_create: 4097` that made
        // `plowrt serve` unable to start on gfx950 at all.
        if backend.vendor() != Some(hwspec::Vendor::Amd) {
            let module = backend.module_load(&[])?;
            backend.launch_persistent(&module, cfg)?;
        }
        Ok(ExecutorSet { backend, targets })
    }

    pub fn targets(&self) -> &[ExecutorTarget] {
        &self.targets
    }

    pub fn backend(&self) -> &Arc<dyn Backend> {
        &self.backend
    }

    /// Build a counter pool sized for a program's counter table.
    pub fn counter_pool(&self, program: &Program) -> CounterPool {
        CounterPool::from_counters(&program.counters)
    }

    /// Run one program to completion on the CPU reference backend, returning
    /// whether every instruction fired (i.e. no deadlock). On a real device this
    /// is instead "enqueue the packet stream and poll the milestone counter".
    pub fn run_reference(
        &self,
        program: &Program,
        pool: &CounterPool,
    ) -> crate::device::cpu::InterpretStats {
        pool.reset_all();
        crate::device::cpu::interpret(program, pool)
    }

    /// Same as [`run_reference`], but records each fired packet into `observer`
    /// so a live run can emit the §K/§O timeline (e.g. `GET /trace`).
    pub fn run_reference_traced<O: crate::device::cpu::StepObserver>(
        &self,
        program: &Program,
        pool: &CounterPool,
        observer: &mut O,
    ) -> crate::device::cpu::InterpretStats {
        pool.reset_all();
        crate::device::cpu::run_streams(program, pool, observer)
    }

    /// [`run_reference_traced`] over a caller-owned [`StreamSet`] — the
    /// allocation-free per-token path. Counters are reset before the walk.
    pub fn run_reference_traced_reuse<O: crate::device::cpu::StepObserver>(
        &self,
        program: &Program,
        pool: &CounterPool,
        observer: &mut O,
        streams: &mut crate::device::cpu::StreamSet,
    ) -> crate::device::cpu::InterpretStats {
        pool.reset_all();
        crate::device::cpu::run_streams_reuse(program, pool, observer, streams)
    }
}
