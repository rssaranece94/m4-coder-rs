use crate::backends::common::{Backend, CpuBuffer, GpuBuffer};

pub trait GlobalGpuBuffer: GpuBuffer<Backend: Backend<GlobalGpuBuffer = Self>> {
    /// Returns a CPU-accessible byte slice if the backend's global buffers are host-mapped.
    fn cpu_bytes(&self) -> Option<&[u8]> {
        None
    }

    /// Returns a mutable CPU-accessible byte slice if the backend's global buffers are host-mapped.
    fn cpu_bytes_mut(&mut self) -> Option<&mut [u8]> {
        None
    }
}

pub trait GlobalBufferCpuGpu: CpuBuffer<Backend: Backend<GlobalBufferCpuGpu = Self>> {
    fn handoff(self) -> Result<<Self::Backend as Backend>::GlobalGpuBuffer, <Self::Backend as Backend>::Error>;
}
