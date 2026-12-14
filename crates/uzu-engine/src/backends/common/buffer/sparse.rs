use std::ops::Range;

use crate::backends::common::{Backend, GpuBuffer};

pub trait SparseBuffer: GpuBuffer<Backend: Backend<SparseBuffer = Self>> {
    fn map(
        &mut self,
        until: usize,
    ) -> Result<(), <Self::Backend as Backend>::Error>;

    /// Maps all sparse pages intersecting `byte_range` into physical heap memory.
    fn map_range(
        &mut self,
        byte_range: Range<usize>,
    ) -> Result<(), <Self::Backend as Backend>::Error>;

    /// Unmaps all whole sparse pages wholly contained within `byte_range` and releases their heap pages.
    fn unmap_range(
        &mut self,
        byte_range: Range<usize>,
    ) -> Result<(), <Self::Backend as Backend>::Error>;

    /// Returns the number of currently mapped physical sparse pages.
    fn mapped_page_count(&self) -> usize;

    /// Returns the sparse page size in bytes.
    fn page_size(&self) -> usize {
        256 * 1024
    }
}
