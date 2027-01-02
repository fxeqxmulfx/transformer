//! All addresses are float offsets in one allocation owned by the device.
//! Capture reads and writes on one stream so the same scratch can serve all pass counts.
use cudarc::cublas::{result, sys};
use cudarc::driver::{
    CudaContext, CudaGraph, CudaModule, CudaSlice, CudaStream, DevicePtr, LaunchConfig, PushKernelArg,
};
use std::sync::{Arc, OnceLock};

pub const GRADIENT: usize = 1_320_000_000;
const CAPACITY: usize = GRADIENT * 2;

fn assembly() -> String {
    let source = concat!(
        include_str!("kernels/rows.kernite"),
        include_str!("kernels/controls.kernite"),
        include_str!("kernels/directions.kernite"),
        include_str!("kernels/reads.kernite"),
        include_str!("kernels/gate.kernite"),
        include_str!("kernels/attention.kernite"),
        include_str!("kernels/division.kernite"),
        include_str!("kernels/objective.kernite"),
        include_str!("kernels/ordered.kernite"),
        include_str!("kernels/nvfp4.kernite"),
        include_str!("kernels/conditional.kernite"),
        include_str!("kernels/microscaling.kernite"),
        include_str!("kernels/integer_projection.kernite")
    );
    #[cfg(test)]
    let source = &format!("{}\n{}", source, include_str!("kernels/reference_operand.kernite"));
    static ASSEMBLY: OnceLock<String> = OnceLock::new();
    ASSEMBLY.get_or_init(|| kernite::ptx_str(source).unwrap()).clone()
}

#[test]
fn ordered_plans_use_no_atomic_reductions() {
    let code = assembly();
    let mut current = "";
    let mut atomic = std::collections::BTreeSet::new();
    for line in code.lines() {
        let instruction = line.split("//").next().unwrap().trim();
        if let Some(entry) = instruction.strip_prefix(".visible .entry ") {
            current = entry.split('(').next().unwrap();
        }
        if instruction.contains("red.global.") || instruction.contains("atom.global.") {
            atomic.insert(current);
        }
    }
    assert!(atomic.iter().any(|name| name.contains("embedding")));
    use crate::model::Variant;
    for variant in [Variant::UnnormalizedController, Variant::NormalizedProjections, Variant::BoundedControls] {
        for passes in 1..=crate::model::MAXIMUM_PASSES {
            for command in crate::model::ordered_training(variant, passes) {
                if let Command::Kernel { name, .. } = command {
                    assert!(!atomic.contains(name.as_str()), "unexpected atomics in {name}");
                }
            }
        }
    }
}

pub struct Device {
    stream: Arc<CudaStream>,
    module: Arc<CudaModule>,
    residuals: OnceLock<Arc<CudaModule>>,
    storage: CudaSlice<f32>,
    handle: sys::cublasHandle_t,
    precise: bool,
}

#[derive(Debug, PartialEq, Eq)]
pub enum Command {
    Clear(usize, usize),
    Kernel {
        name: String,
        blocks: usize,
        addresses: Vec<usize>,
        scalars: Vec<u32>,
    },
    Product {
        left: usize,
        right: usize,
        output: usize,
        dimensions: [usize; 4],
        transpose: [bool; 2],
        add: bool,
        decoded: bool,
    },
}

pub fn kernel(name: &str, parameters: &[usize], blocks: usize, addresses: &[usize], scalars: &[u32]) -> Command {
    let symbol = if parameters.is_empty() {
        name.to_string()
    } else {
        let suffix: String = parameters.iter().map(|number| format!("Lm{number}E")).collect();
        format!("_Z{}{name}I{suffix}E", name.len())
    };
    Command::Kernel { name: symbol, blocks, addresses: addresses.to_vec(), scalars: scalars.to_vec() }
}

impl Device {
    pub fn new(precise: bool) -> Self {
        Self::with_capacity(precise, CAPACITY)
    }

    pub fn with_capacity(precise: bool, capacity: usize) -> Self {
        let assembly = assembly();
        let context = CudaContext::new(0).unwrap();
        // All transfers, graph captures and replays are ordered on this one stream.
        unsafe {
            context.disable_event_tracking();
        }
        let stream = context.new_stream().unwrap();
        let module = context.load_module(cudarc::nvrtc::Ptx::from_src(assembly)).unwrap();
        let handle = result::create_handle().unwrap();
        // The handle is private to this stream and is destroyed before the stream.
        unsafe {
            result::set_stream(handle, stream.cu_stream().cast()).unwrap();
        }
        let storage = stream.alloc_zeros(capacity).unwrap();
        Self { stream, module, residuals: OnceLock::new(), handle, storage, precise }
    }

    // Larger unrolled expansions should not increase ordinary training or
    // inference startup. Cache only source text across device contexts.
    fn residual_module(&self) -> &Arc<CudaModule> {
        static ASSEMBLY: OnceLock<String> = OnceLock::new();
        self.residuals.get_or_init(|| {
            let source = concat!(
                include_str!("kernels/rows.kernite"),
                include_str!("kernels/nvfp4.kernite"),
                include_str!("kernels/residual.kernite")
            );
            let assembly = ASSEMBLY.get_or_init(|| kernite::ptx_str(source).unwrap());
            self.stream.context().load_module(cudarc::nvrtc::Ptx::from_src(assembly.clone())).unwrap()
        })
    }

    pub fn upload(&mut self, offset: usize, values: &[f32]) {
        let mut destination = self.storage.slice_mut(offset..offset + values.len());
        self.stream.memcpy_htod(values, &mut destination).unwrap();
    }

    pub fn download(&self, offset: usize, count: usize) -> Vec<f32> {
        self.stream.clone_dtoh(&self.storage.slice(offset..offset + count)).unwrap()
    }

    pub fn wait(&self) {
        self.stream.synchronize().unwrap();
    }

    pub fn capture(&self, commands: &[Command]) -> CudaGraph {
        use cudarc::driver::sys::{CUgraphInstantiate_flags, CUstreamCaptureMode};
        if commands.iter().any(|command| matches!(command, Command::Kernel { name, .. } if name.contains("residual_")))
        {
            self.residual_module();
        }
        self.stream.begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL).unwrap();
        self.execute(commands);
        self.stream.end_capture(CUgraphInstantiate_flags(0)).unwrap().unwrap()
    }

    pub fn execute(&self, commands: &[Command]) {
        use sys::{cublasComputeType_t::*, cublasGemmAlgo_t::*, cublasOperation_t::*, cudaDataType_t::*};
        let (base, _guard) = self.storage.device_ptr(&self.stream);
        let capacity = self.storage.len();
        let address = |offset: usize| {
            assert!(offset < capacity);
            base + 4 * offset as u64
        };
        for command in commands {
            match command {
                &Command::Clear(offset, count) => {
                    assert!(offset + count <= capacity);
                    // All offsets and extents refer to this allocation on its creating stream.
                    unsafe {
                        cudarc::driver::result::memset_d8_async(address(offset), 0, count * 4, self.stream.cu_stream())
                            .unwrap();
                    }
                }
                Command::Kernel { name, blocks, addresses, scalars } => {
                    let module = if name.contains("residual_") { self.residual_module() } else { &self.module };
                    let function = module.load_function(name).unwrap();
                    let pointers: Vec<_> = addresses.iter().copied().map(address).collect();
                    let mut launch = self.stream.launch_builder(&function);
                    for pointer in &pointers {
                        launch.arg(pointer);
                    }
                    for number in scalars {
                        launch.arg(number);
                    }
                    let configuration =
                        LaunchConfig { grid_dim: (*blocks as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
                    // The private planner supplies one address per tensor and the exact grids
                    // for the fixed token, head, sample and parameter extents in these kernels.
                    unsafe {
                        launch.launch(configuration).unwrap();
                    }
                }
                &Command::Product {
                    left,
                    right,
                    output,
                    dimensions: [batch, rows, inner, columns],
                    transpose: [first, second],
                    add,
                    decoded,
                } => {
                    let per_word = if decoded { 2 } else { 1 };
                    let operand_type = if decoded { CUDA_R_16BF } else { CUDA_R_32F };
                    assert!(
                        left + (batch * rows * inner).div_ceil(per_word) <= capacity
                            && right + (batch * inner * columns).div_ceil(per_word) <= capacity
                            && output + batch * rows * columns <= capacity
                    );
                    let alpha = 1.0_f32;
                    let beta = if add { 1.0_f32 } else { 0.0_f32 };
                    // Use full precision for the 97-class tied division classifier and both adjoints.
                    let compute = if decoded || self.precise || [rows, inner, columns].contains(&97) {
                        CUBLAS_COMPUTE_32F
                    } else {
                        CUBLAS_COMPUTE_32F_FAST_16BF
                    };
                    // Row major multiplication is the transposed column major product in reverse
                    // order. The planner gives distinct output storage for each product.
                    unsafe {
                        result::gemm_strided_batched_ex(
                            self.handle,
                            if second { CUBLAS_OP_T } else { CUBLAS_OP_N },
                            if first { CUBLAS_OP_T } else { CUBLAS_OP_N },
                            columns as i32,
                            rows as i32,
                            inner as i32,
                            (&alpha as *const f32).cast(),
                            address(right) as _,
                            operand_type,
                            if second { inner } else { columns } as i32,
                            (inner * columns) as i64,
                            address(left) as _,
                            operand_type,
                            if first { rows } else { inner } as i32,
                            (rows * inner) as i64,
                            (&beta as *const f32).cast(),
                            address(output) as _,
                            CUDA_R_32F,
                            columns as i32,
                            (rows * columns) as i64,
                            batch as i32,
                            compute,
                            CUBLAS_GEMM_DFALT,
                        )
                        .unwrap();
                    }
                }
            }
        }
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        // No captured graph may still be executing when its workspace is freed.
        let _ = self.stream.synchronize();
        unsafe {
            let _ = result::destroy_handle(self.handle);
        }
    }
}
