use crate::device::cuda::{CudaBackend, CudaStream, KernelFn};
use crate::Result;

pub(super) struct Pointwise {
    pub kernel: KernelFn,
    pub pointers: [u64; 3],
    pub vectors: u32,
    pub row_parameter: u32,
}

impl Pointwise {
    pub fn run(&self, be: &CudaBackend, stream: &CudaStream) -> Result<()> {
        self.launch(be, stream, self.kernel, None)
    }

    pub fn launch(
        &self,
        be: &CudaBackend,
        stream: &CudaStream,
        kernel: KernelFn,
        packed: Option<u64>,
    ) -> Result<()> {
        let mut narrow = packed.unwrap_or(0);
        let [mut out, mut x, mut table] = self.pointers;
        let (mut vectors, mut row_parameter) = (self.vectors, self.row_parameter);
        let mut args = [
            std::ptr::from_mut(&mut out).cast(),
            std::ptr::from_mut(&mut x).cast(),
            std::ptr::from_mut(&mut table).cast(),
            std::ptr::from_mut(&mut vectors).cast(),
            std::ptr::from_mut(&mut row_parameter).cast(),
            std::ptr::from_mut(&mut narrow).cast(),
        ];
        be.launch_kernel(
            kernel,
            vectors.div_ceil(256),
            256,
            0,
            &mut args[..if packed.is_some() { 6 } else { 5 }],
            Some(stream),
        )
    }
}

pub(super) fn bias_gelu(
    kernel: KernelFn,
    shape: ([u16; 3], u32, u32),
    memory: impl Fn(u16) -> Option<(u64, u64)>,
) -> Option<Pointwise> {
    let ([out, input, b], n, width) = shape;
    let addr = |h, count| {
        let (base, len) = memory(h)?;
        (base % 16 == 0 && len >= u64::from(count) * 4).then_some(base)
    };
    Some(Pointwise {
        kernel,
        pointers: [addr(out, n)?, addr(input, n)?, addr(b, width)?],
        vectors: n / 4,
        row_parameter: width / 4,
    })
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SwigluArgs {
    pointers: [u64; 5],
    vectors: u32,
    row_vectors: u32,
}

pub(super) struct Swiglu {
    kernel: KernelFn,
    args: SwigluArgs,
}

impl Swiglu {
    pub fn new(kernel: KernelFn, pointers: [u64; 5], count: u32, width: u32) -> Option<Self> {
        pointers.iter().all(|p| p % 16 == 0).then_some(Self {
            kernel,
            args: SwigluArgs {
                pointers,
                vectors: count / 4,
                row_vectors: width / 4,
            },
        })
    }
    pub fn run(&self, be: &CudaBackend, stream: &CudaStream) -> Result<()> {
        let mut args = self.args;
        be.launch_kernel(
            self.kernel,
            args.vectors.div_ceil(256),
            256,
            0,
            &mut [std::ptr::from_mut(&mut args).cast()],
            Some(stream),
        )
    }
}

#[derive(Clone, Copy)]
#[repr(C)]
struct RowModArgs {
    pointers: [u64; 8],
    rows: u32,
    epsilon: f32,
}

pub(super) struct RowMod {
    kernel: KernelFn,
    args: RowModArgs,
}

impl RowMod {
    pub fn new(
        kernel: KernelFn,
        shape: &packet::dev::RowMod4096,
        pointer: impl Fn(u16) -> u64,
    ) -> Option<Self> {
        let pointers = shape.handles.map(|h| {
            if h == packet::dev::TENSOR_NONE16 {
                0
            } else {
                pointer(h)
            }
        });
        pointers.iter().all(|p| p % 16 == 0).then_some(Self {
            kernel,
            args: RowModArgs {
                pointers,
                rows: shape.rows,
                epsilon: f32::from_bits(shape.epsilon),
            },
        })
    }
    pub fn run(&self, be: &CudaBackend, stream: &CudaStream) -> Result<()> {
        let mut arg = self.args;
        let shared = if arg.pointers[6] == 0 { 0 } else { 4096 * 4 };
        be.launch_kernel(
            self.kernel,
            arg.rows,
            256,
            shared,
            &mut [std::ptr::from_mut(&mut arg).cast()],
            Some(stream),
        )
    }
}

#[derive(Clone, Copy)]
#[repr(C)]
struct RoundRmsArgs {
    pointers: [u64; 4],
    head_rows: u32,
    epsilon: f32,
}

pub(super) struct RoundRms {
    kernel: KernelFn,
    args: RoundRmsArgs,
}

impl RoundRms {
    pub fn new(
        kernel: KernelFn,
        shape: &packet::dev::RoundRms128,
        pointer: impl Fn(u16) -> u64,
    ) -> Self {
        Self {
            kernel,
            args: RoundRmsArgs {
                pointers: shape.handles.map(pointer),
                head_rows: shape.head_rows,
                epsilon: f32::from_bits(shape.epsilon),
            },
        }
    }

    pub fn run(&self, be: &CudaBackend, stream: &CudaStream) -> Result<()> {
        let mut arg = self.args;
        be.launch_kernel(
            self.kernel,
            arg.head_rows.div_ceil(8),
            256,
            0,
            &mut [std::ptr::from_mut(&mut arg).cast()],
            Some(stream),
        )
    }
}

#[derive(Clone, Copy)]
#[repr(C)]
struct QkvNormArgs {
    pointers: [u64; 10],
    head_rows: u32,
    heads: u32,
    epsilon: f32,
}

pub(super) struct QkvNorm {
    kernel: KernelFn,
    args: QkvNormArgs,
}

impl QkvNorm {
    pub fn new(
        kernel: KernelFn,
        shape: &packet::dev::QkvNorm128,
        pointer: impl Fn(u16) -> u64,
    ) -> Self {
        Self {
            kernel,
            args: QkvNormArgs {
                pointers: shape.handles.map(pointer),
                head_rows: shape.head_rows,
                heads: shape.heads,
                epsilon: f32::from_bits(shape.epsilon),
            },
        }
    }

    pub fn run(&self, be: &CudaBackend, stream: &CudaStream) -> Result<()> {
        let mut arg = self.args;
        be.launch_kernel(
            self.kernel,
            arg.head_rows.div_ceil(8),
            256,
            0,
            &mut [std::ptr::from_mut(&mut arg).cast()],
            Some(stream),
        )
    }
}

#[derive(Clone, Copy)]
#[repr(C)]
struct LayerModArgs {
    pointers: [u64; 8],
    rows: u32,
    rows_per_group: u32,
    epsilon: f32,
}

pub(super) struct LayerMod {
    kernel: KernelFn,
    args: LayerModArgs,
}

impl LayerMod {
    pub fn new(
        kernel: KernelFn,
        shape: &packet::dev::LayerMod3072,
        pointer: impl Fn(u16) -> u64,
    ) -> Self {
        Self {
            kernel,
            args: LayerModArgs {
                pointers: shape.handles.map(pointer),
                rows: shape.rows,
                rows_per_group: shape.rows_per_group,
                epsilon: f32::from_bits(shape.epsilon),
            },
        }
    }

    pub fn run(&self, be: &CudaBackend, stream: &CudaStream) -> Result<()> {
        let mut arg = self.args;
        be.launch_kernel(
            self.kernel,
            arg.rows,
            256,
            3072 * 4,
            &mut [std::ptr::from_mut(&mut arg).cast()],
            Some(stream),
        )
    }
}
