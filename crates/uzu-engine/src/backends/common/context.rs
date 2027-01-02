use std::{path::Path, sync::Arc};

use bytemuck::AnyBitPattern;

use crate::backends::common::{Backend, BufferRef, CommandBuffer, DeviceCapabilities};

pub trait Context: Sized + Send + Sync {
    type Backend: Backend<Context = Self>;

    fn new() -> impl Future<Output = Result<Arc<Self>, <Self::Backend as Backend>::Error>> + Send;

    /// Returns a cloned [`Arc`] handle to this context.
    fn clone_arc(&self) -> Arc<Self>;

    fn device_name(&self) -> Option<&str>;

    fn create_command_buffer(
        &self,
        name: Option<&str>,
        allocation_pool: Option<Arc<<Self::Backend as Backend>::AllocationPool>>,
    ) -> Result<<<Self::Backend as Backend>::CommandBuffer as CommandBuffer>::Encoding, <Self::Backend as Backend>::Error>;

    fn create_buffer_gpu(
        &self,
        size: usize,
    ) -> Result<<Self::Backend as Backend>::GlobalGpuBuffer, <Self::Backend as Backend>::Error>;

    fn create_buffer_cpu_gpu(
        &self,
        size: usize,
    ) -> Result<<Self::Backend as Backend>::GlobalBufferCpuGpu, <Self::Backend as Backend>::Error>;

    fn create_sparse_buffer(
        &self,
        capacity: usize,
    ) -> Result<<Self::Backend as Backend>::SparseBuffer, <Self::Backend as Backend>::Error>;

    fn copyout<T: AnyBitPattern>(
        &self,
        buffer: impl BufferRef<Backend = Self::Backend, Buffer = <Self::Backend as Backend>::GlobalGpuBuffer>,
    ) -> impl Future<Output = Result<Vec<T>, <Self::Backend as Backend>::Error>> + Send;

    fn create_allocation_pool(&self) -> Arc<<Self::Backend as Backend>::AllocationPool>;

    fn peak_memory_usage(&self) -> Option<usize>;

    /// Returns the backend's currently allocated memory in bytes, if available.
    ///
    /// Defaults to [`Self::peak_memory_usage`] for backends that do not expose
    /// live allocation size separately from peak usage.
    fn current_memory_usage(&self) -> Option<usize> {
        self.peak_memory_usage()
    }

    fn start_capture(
        &self,
        output_path: &Path,
    ) -> Result<<Self::Backend as Backend>::CaptureSpan, <Self::Backend as Backend>::Error>;

    fn device_capabilities(&self) -> DeviceCapabilities;

    /// Whether the backend GPU has a Matrix eXtension Unit (true on M5+, false on M1-M4).
    fn supports_mxu(&self) -> bool {
        false
    }

    /// Whether building an MoE layer repacks the routed/shared expert weights into a second
    /// buffer (transient, next to the originals). Used only for load-time memory accounting.
    /// Defaults to `false`; the Metal context returns `supports_mxu`.
    fn repacks_moe_experts(&self) -> bool {
        false
    }

    /// Pre-warms backend-common utility pipelines (e.g., blit copy/fill on Metal).
    /// Returns the number of newly warmed utility pipelines.
    fn warm_common_pipelines(&self) -> Result<usize, <Self::Backend as Backend>::Error> {
        Ok(0)
    }

    /// Total number of compiled compute pipelines currently cached (when tracked by the backend).
    fn pipeline_cache_len(&self) -> Option<usize> {
        None
    }

    /// Cumulative compute pipeline cache misses (compiles) since context creation (when tracked).
    fn pipeline_cache_misses(&self) -> Option<usize> {
        None
    }

    /// Cumulative compute pipeline cache hits since context creation (when tracked).
    fn pipeline_cache_hits(&self) -> Option<usize> {
        None
    }
}
