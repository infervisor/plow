use super::{
    check, CudaBackend, CudaStream, Descriptors, DeviceMem, Dnn, Handle, KernelFn, TYPE_DATA_TYPE,
    TYPE_DESCRIPTOR, TYPE_INT64,
};
use crate::device::Backend;
use crate::Result;
use packet::dev::UpsampleConv2d;
use std::ffi::c_void;
use std::sync::Arc;

pub(crate) struct UpsampleConv {
    descs: Descriptors,
    plan: usize,
    binding: usize,
    _workspace: DeviceMem,
    buffers: [DeviceMem; 3],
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
    ) -> Result<Self> {
        let [_, _, input, filter, _, output] = shape.elements();
        let allocate = |n| dnn.be.alloc(0, 2 * u64::from(n));
        let buffers = [allocate(input)?, allocate(filter)?, allocate(output)?];
        let ptrs = buffers.each_ref().map(|mem| mem.base);
        let mut descs = Descriptors {
            dnn: dnn.clone(),
            handles: Vec::new(),
        };
        let channels = i64::from(shape.channels);
        let side = i64::from(shape.side);
        let activation_shape = [1, channels, side, side];
        let activation_strides = [side * side * channels, 1, side * channels, channels];
        let x = descs.tensor(1, 9, activation_shape, activation_strides)?;
        let w = descs.tensor(
            2,
            9,
            [channels, channels, 3, 3],
            [9 * channels, 1, 3 * channels, channels],
        )?;
        let y = descs.tensor(3, 9, activation_shape, activation_strides)?;
        let conv = descs.new_desc(1)?; // CUDNN_BACKEND_CONVOLUTION_DESCRIPTOR
        descs.set(conv, 100, TYPE_DATA_TYPE, &[0i32])?;
        descs.set(conv, 101, 7, &[1i32])?; // cross correlation
        descs.set(conv, 106, TYPE_INT64, &[2i64])?;
        for attr in 102..=105 {
            descs.set(conv, attr, TYPE_INT64, &[1i64, 1])?;
        }
        descs.finish(conv)?;
        let op = descs.new_desc(10)?; // CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR
        for (attr, descriptor) in [(702, conv), (703, w), (704, x), (705, y)] {
            descs.set(op, attr, TYPE_DESCRIPTOR, &[descriptor])?;
        }
        descs.set(op, 700, 4, &[1f32])?;
        descs.set(op, 701, 4, &[0f32])?;
        descs.finish(op)?;
        let (plan, workspace) = descs.plan(op)?;
        let binding = descs.bind(&[1, 2, 3], &ptrs, workspace.base)?;
        Ok(Self {
            descs,
            plan,
            binding,
            _workspace: workspace,
            buffers,
            kernels,
            addresses,
            shape,
        })
    }

    pub(crate) fn run(&self, be: &CudaBackend, stream: &CudaStream) -> Result<()> {
        fn arg<T>(x: &mut T) -> *mut c_void {
            std::ptr::from_mut(x).cast()
        }
        let [mut x, mut mid, mut expanded, mut w, mut bias, mut y] = self.addresses;
        let [mut input, mut weight, mut output] = self.buffers.each_ref().map(|mem| mem.base);
        let mut channels = self.shape.channels;
        let mut side = self.shape.side / 2;
        let mut width = side;
        let mut count = 9 * channels * channels;
        let mut plane = self.shape.side * self.shape.side;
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
                arg(&mut side),
                arg(&mut width),
                arg(&mut channels),
            ],
            Some(stream),
        )?;
        let dnn = &self.descs.dnn;
        // SAFETY: the finalized plan and variant pack reference live buffers on this stream.
        unsafe {
            check(
                (dnn.api.execute)(
                    dnn.handle as Handle,
                    self.plan as Handle,
                    self.binding as Handle,
                ),
                "upsample convolution",
            )?
        };
        be.launch_kernel_grid(
            self.kernels[2],
            [plane.div_ceil(32), channels.div_ceil(32), 1],
            256,
            0,
            &mut [
                arg(&mut output),
                arg(&mut bias),
                arg(&mut y),
                arg(&mut plane),
                arg(&mut channels),
            ],
            Some(stream),
        )
    }
}
