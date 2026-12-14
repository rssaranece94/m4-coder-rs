use std::{convert::Infallible, ops::Range};

use crate::backends::{
    common::{Buffer, GpuBuffer, SparseBuffer},
    webgpu::{WebGPU, error::WebGPUError},
};

#[derive(Debug)]
pub struct WebGPUSparseBuffer(Infallible);

impl Buffer for WebGPUSparseBuffer {
    type Backend = WebGPU;

    fn size(&self) -> usize {
        match self.0 {}
    }
}

impl GpuBuffer for WebGPUSparseBuffer {}

impl SparseBuffer for WebGPUSparseBuffer {
    fn map(
        &mut self,
        _until: usize,
    ) -> Result<(), WebGPUError> {
        match self.0 {}
    }

    fn map_range(
        &mut self,
        _byte_range: Range<usize>,
    ) -> Result<(), WebGPUError> {
        match self.0 {}
    }

    fn unmap_range(
        &mut self,
        _byte_range: Range<usize>,
    ) -> Result<(), WebGPUError> {
        match self.0 {}
    }

    fn mapped_page_count(&self) -> usize {
        match self.0 {}
    }
}
