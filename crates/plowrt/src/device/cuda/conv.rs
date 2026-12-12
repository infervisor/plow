use super::{
    check, CudaBackend, CudaStream, Descriptors, DeviceMem, Dnn, Handle, KernelFn, TYPE_DATA_TYPE,
    TYPE_DESCRIPTOR, TYPE_INT64,
};
use crate::device::Backend;
use crate::Result;
use packet::dev::{RoundedConv2d, UpsampleConv2d};
use std::ffi::c_void;
use std::sync::Arc;

fn conv_buffer_bytes([height, width]: [u32; 2], cin: u32, cout: u32, kernel: u32) -> [u64; 3] {
    let plane = u64::from(height) * u64::from(width);
    let (cin, cout) = (u64::from(cin), u64::from(cout));
    [
        2 * plane * cin,
        2 * cin * cout * u64::from(kernel).pow(2),
        2 * plane * cout,
    ]
}

pub(crate) fn conv_scratch_bytes(spatial: [u32; 2], cin: u32, cout: u32, kernel: u32) -> u64 {
    let [input, filter, output] = conv_buffer_bytes(spatial, cin, cout, kernel);
    input.next_multiple_of(256) + filter.next_multiple_of(256) + output
}

struct ConvPlan {
    descs: Descriptors,
    plan: usize,
    binding: usize,
    _workspace: DeviceMem,
    buffers: [DeviceMem; 3],
    _scratch: Arc<DeviceMem>,
}

impl ConvPlan {
    fn new(
        dnn: &Arc<Dnn>,
        spatial: [u32; 2],
        cin: u32,
        cout: u32,
        kernel: u32,
        fused_bias: Option<u64>,
        shared_scratch: Option<&Arc<DeviceMem>>,
    ) -> Result<Self> {
        let [input, filter, output] = conv_buffer_bytes(spatial, cin, cout, kernel);
        let filter_offset = input.next_multiple_of(256);
        let output_offset = filter_offset + filter.next_multiple_of(256);
        let scratch = match shared_scratch {
            Some(mem) => mem.clone(),
            None => Arc::new(dnn.be.alloc(0, output_offset + output)?),
        };
        let buffers = [
            scratch.subview(0, input)?,
            scratch.subview(filter_offset, filter)?,
            scratch.subview(output_offset, output)?,
        ];
        let ptrs = buffers.each_ref().map(|mem| mem.base);
        let mut descs = Descriptors {
            dnn: dnn.clone(),
            handles: Vec::new(),
        };
        let [height, width] = spatial.map(i64::from);
        let (cin, cout, kernel) = (
            i64::from(cin),
            i64::from(cout),
            i64::from(kernel),
        );
        let activation = |channels| {
            (
                [1, channels, height, width],
                [height * width * channels, 1, width * channels, channels],
            )
        };
        let (x_dims, x_strides) = activation(cin);
        let (y_dims, y_strides) = activation(cout);
        let x = descs.tensor(1, 9, x_dims, x_strides)?;
        let w = descs.tensor(
            2,
            9,
            [cout, cin, kernel, kernel],
            [kernel * kernel * cin, 1, kernel * cin, cin],
        )?;
        let y = descs.tensor(3, 9, y_dims, y_strides)?;
        let conv_out = if fused_bias.is_some() {
            descs.tensor_internal(4, 0, y_dims, y_strides, true)?
        } else {
            y
        };
        let conv = descs.new_desc(1)?; // CUDNN_BACKEND_CONVOLUTION_DESCRIPTOR
        descs.set(conv, 100, TYPE_DATA_TYPE, &[0i32])?;
        descs.set(conv, 101, 7, &[1i32])?; // cross correlation
        descs.set(conv, 106, TYPE_INT64, &[2i64])?;
        for (attr, value) in [(102, 1), (103, 1), (104, kernel / 2), (105, kernel / 2)] {
            descs.set(conv, attr, TYPE_INT64, &[value, value])?;
        }
        descs.finish(conv)?;
        let op = descs.new_desc(10)?; // CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR
        for (attr, descriptor) in [(702, conv), (703, w), (704, x), (705, conv_out)] {
            descs.set(op, attr, TYPE_DESCRIPTOR, &[descriptor])?;
        }
        descs.set(op, 700, 4, &[1f32])?;
        descs.set(op, 701, 4, &[0f32])?;
        descs.finish(op)?;
        let (plan, workspace, binding) = if let Some(bias) = fused_bias {
            let b = descs.tensor(5, 0, [1, cout, 1, 1], [cout, 1, cout, cout])?;
            let add = descs.new_desc(0)?; // CUDNN_BACKEND_POINTWISE_DESCRIPTOR
            descs.set(add, 0, 14, &[0i32])?; // CUDNN_POINTWISE_ADD
            descs.set(add, 1, TYPE_DATA_TYPE, &[0i32])?; // FP32 compute
            descs.finish(add)?;
            let op_add = descs.new_desc(13)?;
            for (attr, d) in [(750, add), (751, conv_out), (752, b), (753, y)] {
                descs.set(op_add, attr, TYPE_DESCRIPTOR, &[d])?;
            }
            descs.finish(op_add)?;
            let (plan, workspace) = descs.plan_operations(&[op, op_add])?;
            let binding = descs.bind(
                &[1, 2, 3, 5],
                &[ptrs[0], ptrs[1], ptrs[2], bias],
                workspace.base,
            )?;
            (plan, workspace, binding)
        } else {
            let (plan, workspace) = descs.plan(op)?;
            let binding = descs.bind(&[1, 2, 3], &ptrs, workspace.base)?;
            (plan, workspace, binding)
        };
        Ok(Self {
            descs,
            plan,
            binding,
            _workspace: workspace,
            buffers,
            _scratch: scratch,
        })
    }

    fn execute(&self) -> Result<()> {
        let dnn = &self.descs.dnn;
        // SAFETY: the immutable variant pack and plan reference buffers live on the DNN stream.
        unsafe {
            check(
                (dnn.api.execute)(
                    dnn.handle as Handle,
                    self.plan as Handle,
                    self.binding as Handle,
                ),
                "BF16 convolution",
            )
        }
    }
}

fn arg<T>(x: &mut T) -> *mut c_void {
    std::ptr::from_mut(x).cast()
}

pub(crate) struct UpsampleConv {
    conv: ConvPlan,
    kernels: [KernelFn; 3],
    addresses: [u64; 6],
    shape: UpsampleConv2d,
}

impl UpsampleConv {
    pub(crate) fn new(
        dnn: &Arc<Dnn>,
        kernels: [KernelFn; 3],
        shape: UpsampleConv2d,
        addresses: [u64; 6],
        scratch: Option<&Arc<DeviceMem>>,
    ) -> Result<Self> {
        let bias = shape.fused_bias.then_some(addresses[4]);
        let conv = ConvPlan::new(
            dnn,
            [shape.height, shape.width],
            shape.channels,
            shape.channels,
            3,
            bias,
            scratch,
        )?;
        Ok(Self {
            conv,
            kernels,
            addresses,
            shape,
        })
    }

    pub(crate) fn run(&self, be: &CudaBackend, stream: &CudaStream) -> Result<()> {
        let [mut x, mut mid, mut expanded, mut w, bias, mut y] = self.addresses;
        let mut output_bias = if self.shape.fused_bias { 0 } else { bias };
        let [mut input, mut weight, mut output] = self.conv.buffers.each_ref().map(|mem| mem.base);
        let mut channels = self.shape.channels;
        let mut height = self.shape.height / 2;
        let mut width = self.shape.width / 2;
        let mut count = 9 * channels * channels;
        let mut plane = self.shape.height * self.shape.width;
        be.launch_kernel(
            self.kernels[0],
            count.div_ceil(256),
            256,
            0,
            &mut [
                arg(&mut w),
                arg(&mut weight),
                arg(&mut channels),
                arg(&mut count),
            ],
            Some(stream),
        )?;
        be.launch_kernel_grid(
            self.kernels[1],
            [(plane / 4).div_ceil(32), channels.div_ceil(32), 1],
            256,
            0,
            &mut [
                arg(&mut x),
                arg(&mut mid),
                arg(&mut expanded),
                arg(&mut input),
                arg(&mut height),
                arg(&mut width),
                arg(&mut channels),
            ],
            Some(stream),
        )?;
        self.conv.execute()?;
        be.launch_kernel_grid(
            self.kernels[2],
            [plane.div_ceil(32), channels.div_ceil(32), 1],
            256,
            0,
            &mut [
                arg(&mut output),
                arg(&mut output_bias),
                arg(&mut y),
                arg(&mut plane),
                arg(&mut channels),
            ],
            Some(stream),
        )
    }
}

pub(crate) struct RoundedConv {
    conv: ConvPlan,
    kernels: [KernelFn; 3],
    addresses: [u64; 4],
    shape: RoundedConv2d,
}

impl RoundedConv {
    pub(crate) fn new(
        dnn: &Arc<Dnn>,
        kernels: [KernelFn; 3],
        shape: RoundedConv2d,
        addresses: [u64; 4],
        scratch: Option<&Arc<DeviceMem>>,
    ) -> Result<Self> {
        // A virtual FP32 convolution output keeps the packet bias ahead of BF16 rounding.
        let conv = ConvPlan::new(
            dnn,
            [shape.height, shape.width],
            shape.cin,
            shape.cout,
            shape.kernel,
            Some(addresses[2]),
            scratch,
        )?;
        Ok(Self {
            conv,
            kernels,
            addresses,
            shape,
        })
    }

    pub(crate) fn run(&self, be: &CudaBackend, stream: &CudaStream) -> Result<()> {
        let [mut x, mut w, _, mut y] = self.addresses;
        let mut no_bias = 0u64;
        let [mut input, mut weight, mut output] = self.conv.buffers.each_ref().map(|m| m.base);
        let (mut cin, mut cout) = (self.shape.cin, self.shape.cout);
        let mut plane = self.shape.height * self.shape.width;
        let mut taps = self.shape.kernel * self.shape.kernel;
        let mut count = cin * cout * taps;
        be.launch_kernel(
            self.kernels[0],
            count.div_ceil(256),
            256,
            0,
            &mut [
                arg(&mut w),
                arg(&mut weight),
                arg(&mut cin),
                arg(&mut taps),
                arg(&mut count),
            ],
            Some(stream),
        )?;
        be.launch_kernel_grid(
            self.kernels[1],
            [plane.div_ceil(32), cin.div_ceil(32), 1],
            256,
            0,
            &mut [arg(&mut x), arg(&mut input), arg(&mut plane), arg(&mut cin)],
            Some(stream),
        )?;
        self.conv.execute()?;
        be.launch_kernel_grid(
            self.kernels[2],
            [plane.div_ceil(32), cout.div_ceil(32), 1],
            256,
            0,
            &mut [
                arg(&mut output),
                arg(&mut no_bias),
                arg(&mut y),
                arg(&mut plane),
                arg(&mut cout),
            ],
            Some(stream),
        )
    }
}

pub(crate) struct VisionPatchConv {
    descriptors: Descriptors,
    plan: usize,
    binding: usize,
    _workspace: DeviceMem,
    narrow_input: DeviceMem,
    narrow_output: DeviceMem,
    input_cast: crate::device::cuda::lt::Bf16Cast,
    output_cast: crate::device::cuda::lt::Bf16Cast,
    source: u64,
    destination: u64,
}

impl VisionPatchConv {
    pub(crate) fn new(
        dnn: &Arc<Dnn>,
        lt: &Arc<crate::device::cuda::lt::Lt>,
        rows: u32,
        [source, filter, destination]: [u64; 3],
        casts: Option<[KernelFn; 2]>,
    ) -> Result<Self> {
        let input = dnn.be.alloc(0, u64::from(rows) * 1176 * 2)?;
        let output = dnn.be.alloc(0, u64::from(rows) * 1280 * 2)?;
        let mut desc = Descriptors {
            dnn: dnn.clone(),
            handles: Vec::new(),
        };
        let n = i64::from(rows);
        let x = desc.tensor(1, 9, [n, 3, 2, 14, 14], [1176, 392, 196, 14, 1])?;
        let w = desc.tensor(2, 9, [1280, 3, 2, 14, 14], [1176, 392, 196, 14, 1])?;
        let y = desc.tensor(3, 9, [n, 1280, 1, 1, 1], [1280, 1, 1, 1, 1])?;
        let conv = desc.new_desc(1)?;
        desc.set(conv, 100, TYPE_DATA_TYPE, &[0i32])?;
        desc.set(conv, 101, 7, &[1i32])?;
        desc.set(conv, 106, TYPE_INT64, &[3i64])?;
        for (attr, values) in [
            (102, [1, 1, 1]),
            (103, [2, 14, 14]),
            (104, [0, 0, 0]),
            (105, [0, 0, 0]),
        ] {
            desc.set(conv, attr, TYPE_INT64, &values.map(i64::from))?;
        }
        desc.finish(conv)?;
        let op = desc.new_desc(10)?;
        for (attr, handle) in [(702, conv), (703, w), (704, x), (705, y)] {
            desc.set(op, attr, TYPE_DESCRIPTOR, &[handle])?;
        }
        desc.set(op, 700, 4, &[1f32])?;
        desc.set(op, 701, 4, &[0f32])?;
        desc.finish(op)?;
        let (plan, workspace) = desc.plan_for_mode(&[op], 2)?;
        let binding = desc.bind(
            &[1, 2, 3],
            &[input.base, filter, output.base],
            workspace.base,
        )?;
        let input_cast = crate::device::cuda::lt::Bf16Cast::new(lt, rows, 1176, casts)?;
        let output_cast = crate::device::cuda::lt::Bf16Cast::new(lt, rows, 1280, casts)?;
        Ok(Self {
            descriptors: desc,
            plan,
            binding,
            _workspace: workspace,
            narrow_input: input,
            narrow_output: output,
            input_cast,
            output_cast,
            source,
            destination,
        })
    }

    pub(crate) fn run(&self, stream: &CudaStream) -> Result<()> {
        self.input_cast
            .convert(self.source, self.narrow_input.base, false, stream)?;
        let dnn = &self.descriptors.dnn;
        // SAFETY: the immutable plan, binding and all three buffers live on this stream.
        unsafe {
            check(
                (dnn.api.execute)(
                    dnn.handle as Handle,
                    self.plan as Handle,
                    self.binding as Handle,
                ),
                "vision patch convolution",
            )?;
        }
        self.output_cast
            .convert(self.narrow_output.base, self.destination, true, stream)
    }
}
