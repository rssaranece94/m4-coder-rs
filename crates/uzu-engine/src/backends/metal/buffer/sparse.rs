use std::{collections::BTreeMap, ops::Range, sync::Arc};

use metal::{
    MTL4CommandQueue, MTL4CommandQueueExt, MTL4UpdateSparseBufferMappingOperation, MTLBuffer, MTLDeviceExt,
    MTLEventExt, MTLResidencySetExt, MTLResourceOptions, MTLSharedEventExt, MTLSharedEventListener,
    MTLSharedEventNotificationBlock, MTLSparseTextureMappingMode,
};
use objc2::{rc::Retained, runtime::ProtocolObject};

use crate::backends::{
    common::{Buffer, GpuBuffer, SparseBuffer},
    metal::{
        Metal, context::MetalContext, error::MetalError, heaps::MetalHeapPage, metal_extensions::SparsePageSizeExt,
    },
};

pub struct MetalSparseBuffer {
    buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    pages: BTreeMap<usize, MetalHeapPage>,
    capacity: usize,
    context: Arc<MetalContext>,
}

impl MetalSparseBuffer {
    pub(in crate::backends::metal) fn new(
        context: Arc<MetalContext>,
        capacity: usize,
    ) -> Result<Self, MetalError> {
        let page_size = context.heaps.page_size();

        let buffer = context
            .device
            .new_buffer_with_placement_sparse_page_size(
                capacity.next_multiple_of(page_size.in_bytes()),
                MTLResourceOptions::STORAGE_MODE_PRIVATE,
                page_size,
            )
            .ok_or(MetalError::CannotCreateBuffer)?;

        context.residency_set.add_allocation(buffer.as_ref());
        context.residency_set.commit();
        context.residency_set.request_residency();

        Ok(Self {
            buffer,
            pages: BTreeMap::new(),
            capacity,
            context,
        })
    }

    pub(super) fn mtl_buffer(&self) -> &Retained<ProtocolObject<dyn MTLBuffer>> {
        &self.buffer
    }

    fn unmap_and_retain(
        &self,
        page_ranges: &[Range<usize>],
        freed_pages: Vec<MetalHeapPage>,
    ) {
        if page_ranges.is_empty() {
            return;
        }
        let ops: Vec<MTL4UpdateSparseBufferMappingOperation> = page_ranges
            .iter()
            .map(|range| {
                MTL4UpdateSparseBufferMappingOperation::new(MTLSparseTextureMappingMode::Unmap, range.clone(), 0)
            })
            .collect();
        let mut sparse_state = self.context.sparse_state.lock();
        self.context.sparse_queue.update_buffer_mappings(&self.buffer, None, &ops);
        sparse_state.did_ops = true;
        let event = self.context.sparse_queue.device().new_shared_event().unwrap();
        event.set_label(Some("sparse unmap event"));
        let retain = (self.buffer.clone(), freed_pages, event.clone());
        event.notify_listener(
            &MTLSharedEventListener::shared(),
            1,
            &MTLSharedEventNotificationBlock::new(move |_, _| {
                let _ = &retain;
            }),
        );
        self.context.sparse_queue.signal_event(event.as_ref(), 1);
    }
}

impl Buffer for MetalSparseBuffer {
    type Backend = Metal;

    fn size(&self) -> usize {
        self.capacity
    }
}

impl GpuBuffer for MetalSparseBuffer {}

impl SparseBuffer for MetalSparseBuffer {
    fn map(
        &mut self,
        until: usize,
    ) -> Result<(), MetalError> {
        self.map_range(0..until)
    }

    fn map_range(
        &mut self,
        byte_range: Range<usize>,
    ) -> Result<(), MetalError> {
        if byte_range.is_empty() {
            return Ok(());
        }
        let page_bytes = self.context.heaps.page_size().in_bytes();
        let max_bytes = self.capacity.next_multiple_of(page_bytes);
        assert!(
            byte_range.end <= max_bytes,
            "sparse map_range {:?} exceeds capacity {}",
            byte_range,
            max_bytes,
        );

        let first_page = byte_range.start / page_bytes;
        let end_page = byte_range.end.div_ceil(page_bytes);
        if self.pages.range(first_page..end_page).count() == end_page - first_page {
            return Ok(());
        }

        let mut missing_runs: Vec<Range<usize>> = Vec::new();
        for vp in first_page..end_page {
            if !self.pages.contains_key(&vp) {
                if let Some(last) = missing_runs.last_mut()
                    && last.end == vp
                {
                    last.end = vp + 1;
                } else {
                    missing_runs.push(vp..vp + 1);
                }
            }
        }

        let mut sparse_state = self.context.sparse_state.lock();
        for run in missing_runs {
            let batches = self.context.heaps.allocate(run.len())?;
            let mut current_vp = run.start;
            for batch in batches {
                let num_pages_in_batch = batch.range().iter().len();
                self.context.sparse_queue.update_buffer_mappings(
                    &self.buffer,
                    Some(batch.heap()),
                    &[MTL4UpdateSparseBufferMappingOperation::new(
                        MTLSparseTextureMappingMode::Map,
                        current_vp..current_vp + num_pages_in_batch,
                        batch.range().start,
                    )],
                );
                for (offset, page) in batch.split_pages().into_iter().enumerate() {
                    self.pages.insert(current_vp + offset, page);
                }
                current_vp += num_pages_in_batch;
            }
            sparse_state.did_ops = true;
        }

        Ok(())
    }

    fn unmap_range(
        &mut self,
        byte_range: Range<usize>,
    ) -> Result<(), MetalError> {
        if byte_range.is_empty() {
            return Ok(());
        }
        let page_bytes = self.context.heaps.page_size().in_bytes();
        let first_page = byte_range.start.div_ceil(page_bytes);
        let end_page = byte_range.end / page_bytes;
        if first_page >= end_page {
            return Ok(());
        }

        let vps: Vec<usize> = self.pages.range(first_page..end_page).map(|(&vp, _)| vp).collect();
        if vps.is_empty() {
            return Ok(());
        }

        let mut freed_pages = Vec::with_capacity(vps.len());
        let mut page_ranges: Vec<Range<usize>> = Vec::new();
        for vp in vps {
            if let Some(page) = self.pages.remove(&vp) {
                freed_pages.push(page);
                if let Some(last) = page_ranges.last_mut()
                    && last.end == vp
                {
                    last.end = vp + 1;
                } else {
                    page_ranges.push(vp..vp + 1);
                }
            }
        }
        self.unmap_and_retain(&page_ranges, freed_pages);

        Ok(())
    }

    fn mapped_page_count(&self) -> usize {
        self.pages.len()
    }

    fn page_size(&self) -> usize {
        self.context.heaps.page_size().in_bytes()
    }
}

impl Drop for MetalSparseBuffer {
    fn drop(&mut self) {
        if !self.pages.is_empty() {
            let mut page_ranges: Vec<Range<usize>> = Vec::new();
            let mut freed_pages = Vec::with_capacity(self.pages.len());
            for (vp, page) in std::mem::take(&mut self.pages) {
                freed_pages.push(page);
                if let Some(last) = page_ranges.last_mut()
                    && last.end == vp
                {
                    last.end = vp + 1;
                } else {
                    page_ranges.push(vp..vp + 1);
                }
            }
            self.unmap_and_retain(&page_ranges, freed_pages);
        }

        self.context.residency_set.remove_allocation(self.buffer.as_ref());
        self.context.residency_set.commit();
    }
}
