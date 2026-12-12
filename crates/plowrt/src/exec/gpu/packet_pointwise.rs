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

#[repr(C)]
#[derive(Clone, Copy)]
struct JointResidualArgs {
    buffers: [u64; 7],
    vectors: u32,
    reserved: u32,
}
const _: () = assert!(
    std::mem::size_of::<JointResidualArgs>() == 64
        && std::mem::offset_of!(JointResidualArgs, vectors) == 56
);

pub(super) struct JointResidual {
    kernel: KernelFn,
    args: JointResidualArgs,
}

impl JointResidual {
    pub fn new(kernel: KernelFn, buffers: [u64; 7], count: u32) -> Option<Self> {
        buffers.iter().all(|p| p % 16 == 0).then_some(Self {
            kernel,
            args: JointResidualArgs {
                buffers,
                vectors: count / 4,
                reserved: 0,
            },
        })
    }

    pub fn run(
        &self,
        be: &CudaBackend,
        stream: &CudaStream,
        replacement: Option<KernelFn>,
    ) -> Result<()> {
        let mut args = self.args;
        be.launch_kernel(
            replacement.unwrap_or(self.kernel),
            args.vectors.div_ceil(256),
            256,
            0,
            &mut [std::ptr::from_mut(&mut args).cast()],
            Some(stream),
        )
    }
}

pub(super) struct SpatialSoftmax {
    pub kernel: KernelFn,
    pub buffers: [u64; 3],
    pub rows: u32,
    pub scale: f32,
}
impl SpatialSoftmax {
    pub fn run(&self, be: &CudaBackend, stream: &CudaStream) -> Result<()> {
        let [mut scores, mut max, mut sum] = self.buffers;
        let mut scale = self.scale;
        let mut params = [
            std::ptr::from_mut(&mut scores).cast(),
            std::ptr::from_mut(&mut max).cast(),
            std::ptr::from_mut(&mut sum).cast(),
            std::ptr::from_mut(&mut scale).cast(),
        ];
        be.launch_kernel(self.kernel, self.rows, 256, 0, &mut params, Some(stream))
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
        self.launch(be, stream, self.kernel, None)
    }

    pub fn launch(
        &self,
        be: &CudaBackend,
        stream: &CudaStream,
        kernel: KernelFn,
        packed: Option<u64>,
    ) -> Result<()> {
        let mut args = self.args;
        let mut narrow = packed.unwrap_or(0);
        let mut params = [
            std::ptr::from_mut(&mut args).cast(),
            std::ptr::from_mut(&mut narrow).cast(),
        ];
        be.launch_kernel(
            kernel,
            args.vectors.div_ceil(256),
            256,
            0,
            &mut params[..if packed.is_some() { 2 } else { 1 }],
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

#[derive(Clone, Copy)]
#[repr(C)]
struct RmsRotaryArgs {
    pointers: [u64; 5],
    head_rows: u32,
    heads: u32,
    epsilon: f32,
}

pub(super) struct RmsRotary {
    kernel: KernelFn,
    args: RmsRotaryArgs,
}

impl RmsRotary {
    pub fn new(
        kernel: KernelFn,
        norm: &packet::dev::RoundRms128,
        rotation: [u16; 3],
        heads: u32,
        pointer: impl Fn(u16) -> u64,
    ) -> Option<Self> {
        let [input, _, gain, scaled] = norm.handles;
        let [output, _, phases] = rotation;
        let pointers = [input, gain, scaled, output, phases].map(pointer);
        let bytes = u64::from(norm.head_rows) * 128 * 4;
        let lengths = [bytes, 128 * 4, bytes, bytes, bytes / u64::from(heads)];
        for (i, (&base, &length)) in pointers.iter().zip(&lengths).enumerate() {
            let end = base.checked_add(length)?;
            for (&other, &size) in pointers[..i].iter().zip(&lengths[..i]) {
                if base < other.checked_add(size)? && other < end {
                    return None;
                }
            }
        }
        Some(Self {
            kernel,
            args: RmsRotaryArgs {
                pointers,
                head_rows: norm.head_rows,
                heads,
                epsilon: f32::from_bits(norm.epsilon),
            },
        })
    }

    pub fn output(&self) -> (u64, u32) {
        (self.args.pointers[3], self.args.head_rows)
    }

    pub fn run(
        &self,
        be: &CudaBackend,
        stream: &CudaStream,
        replacement: Option<KernelFn>,
        packed: Option<u64>,
    ) -> Result<()> {
        let mut args = self.args;
        let mut destination = packed.unwrap_or_default();
        let mut params = [
            std::ptr::from_mut(&mut args).cast(),
            std::ptr::from_mut(&mut destination).cast(),
        ];
        be.launch_kernel(
            replacement.unwrap_or(self.kernel),
            args.head_rows.div_ceil(8),
            256,
            0,
            &mut params[..1 + usize::from(packed.is_some())],
            Some(stream),
        )
    }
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

pub(super) struct RowBias {
    pub rounded: bool,
    pub kernel: KernelFn,
    pub value: u64,
    pub bias: u64,
    pub count: u32,
    pub width: u32,
}

impl RowBias {
    pub fn run(&self, be: &CudaBackend, stream: &CudaStream) -> Result<()> {
        let (mut x, mut b, mut n, mut w) = (self.value, self.bias, self.count / 4, self.width / 4);
        be.launch_kernel(
            self.kernel,
            n.div_ceil(256),
            256,
            0,
            &mut [
                std::ptr::from_mut(&mut x).cast(),
                std::ptr::from_mut(&mut b).cast(),
                std::ptr::from_mut(&mut n).cast(),
                std::ptr::from_mut(&mut w).cast(),
            ],
            Some(stream),
        )
    }
}

#[derive(Clone, Copy)]
#[repr(C)]
struct SplitModulationArgs {
    roots: [u64; 3],
    outputs: [[u64; 5]; 6],
    width_vectors: u32,
}

pub(super) struct SplitModulation {
    kernel: KernelFn,
    args: SplitModulationArgs,
    rows: [u32; 2],
}

impl SplitModulation {
    pub fn new(
        kernel: KernelFn,
        shape: &packet::dev::SplitModulation,
        pointer: impl Fn(u16) -> u64,
    ) -> Option<Self> {
        if shape.rows != [1, 1] {
            let mut spans = [(0u64, 0u64); 33];
            for (i, (handle, elements)) in shape.tensors().enumerate() {
                let base = pointer(handle);
                let end = base.checked_add(u64::from(elements) * 4)?;
                if base == 0
                    || base % 16 != 0
                    || spans[..i].iter().any(|&(lo, hi)| lo < end && base < hi)
                {
                    return None;
                }
                spans[i] = (base, end);
            }
        }
        Some(Self {
            kernel,
            rows: shape.rows,
            args: SplitModulationArgs {
                roots: shape.roots.map(&pointer),
                outputs: shape.outputs.map(|g| g.map(&pointer)),
                width_vectors: shape.width / 4,
            },
        })
    }
    pub fn run(&self, be: &CudaBackend, stream: &CudaStream) -> Result<()> {
        let mut args = self.args;
        if self.rows != [1, 1] {
            let mut blocks = args.width_vectors.div_ceil(256);
            let mut targets = self.rows[0];
            return be.launch_kernel_grid(
                self.kernel,
                [blocks * (targets + self.rows[1]), 6, 1],
                256,
                0,
                &mut [
                    std::ptr::from_mut(&mut args).cast(),
                    std::ptr::from_mut(&mut targets).cast(),
                    std::ptr::from_mut(&mut blocks).cast(),
                ],
                Some(stream),
            );
        }
        be.launch_kernel(
            self.kernel,
            (args.width_vectors * 6).div_ceil(128),
            128,
            0,
            &mut [std::ptr::from_mut(&mut args).cast()],
            Some(stream),
        )
    }
}

#[derive(Clone, Copy)]
#[repr(C)]
struct GatedSkipArgs {
    pointers: [u64; 6],
    vectors: u32,
    row_vectors: u32,
    group_vectors: u32,
    materialize: u32,
}

pub(super) struct GatedSkip {
    kernel: KernelFn,
    args: GatedSkipArgs,
}

impl GatedSkip {
    pub fn new(
        kernel: KernelFn,
        shape: &packet::dev::GatedSkip,
        pointer: impl Fn(u16) -> u64,
        materialize: bool,
    ) -> Self {
        Self {
            kernel,
            args: GatedSkipArgs {
                pointers: shape.handles.map(pointer),
                vectors: shape.count / 4,
                row_vectors: shape.width / 4,
                group_vectors: shape.width / 4 * shape.rows_per_group,
                materialize: u32::from(materialize),
            },
        }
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

    pub fn run(
        &self,
        be: &CudaBackend,
        stream: &CudaStream,
        replacement: Option<KernelFn>,
    ) -> Result<()> {
        let mut arg = self.args;
        be.launch_kernel(
            replacement.unwrap_or(self.kernel),
            arg.rows,
            256,
            3072 * 4,
            &mut [std::ptr::from_mut(&mut arg).cast()],
            Some(stream),
        )
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SpatialNormArgs {
    pointers: [u64; 10],
    groups: u32,
    width: u32,
    plane: u32,
    tiles: u32,
    epsilon: f32,
}

pub(super) struct SpatialNorm {
    kernels: [KernelFn; 3],
    args: SpatialNormArgs,
    _workspace: crate::device::DeviceMem,
}

impl SpatialNorm {
    pub fn new(
        be: &CudaBackend,
        kernels: [KernelFn; 3],
        shape: &packet::dev::SpatialGroupNorm,
        addresses: [u64; 7],
    ) -> Result<Self> {
        use crate::device::Backend;
        let tiles = shape.width.div_ceil(4096);
        let partial_bytes = u64::from(tiles) * u64::from(shape.groups) * 8;
        let stats_bytes = u64::from(shape.groups) * 4;
        let workspace = be.alloc(0, partial_bytes + 2 * stats_bytes)?;
        let mut pointers = [0; 10];
        pointers[..7].copy_from_slice(&addresses);
        pointers[7..].copy_from_slice(&[
            workspace.base,
            workspace.base + partial_bytes,
            workspace.base + partial_bytes + stats_bytes,
        ]);
        Ok(Self {
            kernels,
            args: SpatialNormArgs {
                pointers,
                groups: shape.groups,
                width: shape.width,
                plane: shape.plane,
                tiles,
                epsilon: f32::from_bits(shape.epsilon),
            },
            _workspace: workspace,
        })
    }

    pub fn run(&self, be: &CudaBackend, stream: &CudaStream) -> Result<()> {
        let mut arg = self.args;
        let grid = arg.groups * arg.tiles;
        for mut variance in [0u32, 1] {
            let mut params = [
                std::ptr::from_mut(&mut arg).cast(),
                std::ptr::from_mut(&mut variance).cast(),
            ];
            be.launch_kernel(self.kernels[0], grid, 256, 0, &mut params, Some(stream))?;
            be.launch_kernel(
                self.kernels[1],
                self.args.groups,
                256,
                0,
                &mut params,
                Some(stream),
            )?;
        }
        be.launch_kernel(
            self.kernels[2],
            (arg.groups * arg.width / 4).div_ceil(256),
            256,
            0,
            &mut [std::ptr::from_mut(&mut arg).cast()],
            Some(stream),
        )
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ChannelNormArgs {
    pointers: [u64; 4],
    plane: u32,
    limits: [f32; 2],
}

pub(super) struct ChannelNorm {
    kernel: KernelFn,
    args: ChannelNormArgs,
    grid: u32,
}

impl ChannelNorm {
    pub fn new(kernel: KernelFn, shape: &packet::dev::ChannelNorm, addresses: [u64; 4]) -> Self {
        let columns = match shape.channels {
            1152 => 8,
            576 => 16,
            _ => 32,
        };
        Self {
            kernel,
            args: ChannelNormArgs {
                pointers: addresses,
                plane: shape.plane,
                limits: shape.limits.map(f32::from_bits),
            },
            grid: shape.plane / columns,
        }
    }

    pub fn run(&self, be: &CudaBackend, stream: &CudaStream) -> Result<()> {
        let mut arg = self.args;
        be.launch_kernel(
            self.kernel,
            self.grid,
            256,
            0,
            &mut [std::ptr::from_mut(&mut arg).cast()],
            Some(stream),
        )
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ShortcutAddArgs {
    pointers: [u64; 3],
    shift: u32,
    source_stride: u32,
    offsets: [u32; 2],
    vectors: u32,
}

pub(super) struct ShortcutAdd {
    kernel: KernelFn,
    args: ShortcutAddArgs,
}

impl ShortcutAdd {
    pub fn new(kernel: KernelFn, shape: &packet::dev::ShortcutAdd, pointers: [u64; 3]) -> Self {
        Self {
            kernel,
            args: ShortcutAddArgs {
                pointers,
                shift: shape.side.trailing_zeros(),
                source_stride: shape.source_stride,
                offsets: shape.offsets,
                vectors: shape.elements[2] / 4,
            },
        }
    }

    pub fn run(&self, be: &CudaBackend, stream: &CudaStream) -> Result<()> {
        let mut arg = self.args;
        be.launch_kernel(
            self.kernel,
            arg.vectors.div_ceil(256),
            256,
            0,
            &mut [std::ptr::from_mut(&mut arg).cast()],
            Some(stream),
        )
    }
}
