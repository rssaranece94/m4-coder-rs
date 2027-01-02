//! Shared physical 256 KiB KV page pool with CPU refcounting for zero-copy prefix sharing.
//!
//! Layout inside the single backing sparse buffer (`MetalSparseBuffer` on Apple Silicon):
//! ```text
//! pbase = (phys_block * num_kv_heads + kv_head) * SPARSE_PAGE_BYTES
//! ```
//! Each sequence owns a `logical_page_table: Vec<u32>` mapping its logical page index
//! (`token_idx / tokens_per_page`) to a physical block index in this pool. Multiple sequences
//! sharing a common prefix simply hold the same `phys_block` IDs in their leading page-table
//! entries, incrementing `refcounts[phys_block]` instead of duplicating KV bytes.

use thiserror::Error;

use crate::backends::common::{
    Backend, Context, DeviceCapabilities, SparseBuffer,
    kernel::kv_page_layout::{PageBlockedHeadMajorLayout, SPARSE_PAGE_BYTES},
};

#[derive(Debug, Error)]
pub enum KvPagePoolError<B: Backend> {
    #[error("KV page pool exhausted ({capacity} physical blocks)")]
    PoolExhausted {
        capacity: u32,
    },
    #[error("invalid physical block index {block} (capacity {capacity})")]
    InvalidBlock {
        block: u32,
        capacity: u32,
    },
    #[error("cannot mutate refcounted shared block {block} (refcount={refcount})")]
    SharedBlock {
        block: u32,
        refcount: u32,
    },
    #[error("backend error: {0}")]
    Backend(#[source] B::Error),
}

/// Manages a fixed virtual capacity of 256 KiB × `num_kv_heads` physical KV blocks backed by a
/// single sparse GPU buffer (falling back to a dense GPU buffer if sparse buffers are unavailable).
pub struct KvPagePool<B: Backend> {
    layout: PageBlockedHeadMajorLayout,
    max_physical_blocks: u32,
    sparse_buffer: Option<B::SparseBuffer>,
    dense_buffer: Option<B::GlobalGpuBuffer>,
    refcounts: Vec<u32>,
    free_list: Vec<u32>,
}

impl<B: Backend> KvPagePool<B> {
    /// Creates a new shared KV page pool reserving virtual address space for `max_physical_blocks`.
    /// On Metal with `SPARSE_BUFFERS`, physical RAM is committed lazily per allocated block.
    pub fn new(
        context: &B::Context,
        layout: PageBlockedHeadMajorLayout,
        max_physical_blocks: u32,
    ) -> Result<Self, KvPagePoolError<B>> {
        assert!(max_physical_blocks > 0, "KvPagePool requires at least 1 physical block");
        let block_bytes = layout.num_kv_heads as usize * SPARSE_PAGE_BYTES;
        let total_bytes = max_physical_blocks as usize * block_bytes;
        let (sparse_buffer, dense_buffer) = if context.device_capabilities().contains(DeviceCapabilities::SPARSE_BUFFERS) {
            let buf = context.create_sparse_buffer(total_bytes).map_err(KvPagePoolError::Backend)?;
            (Some(buf), None)
        } else {
            let buf = context.create_buffer_gpu(total_bytes).map_err(KvPagePoolError::Backend)?;
            (None, Some(buf))
        };
        let free_list = (0..max_physical_blocks).rev().collect();
        Ok(Self {
            layout,
            max_physical_blocks,
            sparse_buffer,
            dense_buffer,
            refcounts: vec![0; max_physical_blocks as usize],
            free_list,
        })
    }

    pub fn layout(&self) -> PageBlockedHeadMajorLayout {
        self.layout
    }

    pub fn max_physical_blocks(&self) -> u32 {
        self.max_physical_blocks
    }

    pub fn block_bytes(&self) -> usize {
        self.layout.num_kv_heads as usize * SPARSE_PAGE_BYTES
    }

    pub fn free_block_count(&self) -> usize {
        self.free_list.len()
    }

    pub fn allocated_block_count(&self) -> usize {
        self.max_physical_blocks as usize - self.free_list.len()
    }

    pub fn refcount(
        &self,
        block: u32,
    ) -> u32 {
        self.refcounts.get(block as usize).copied().unwrap_or(0)
    }

    /// Reference to the underlying GPU buffer (`SparseBuffer` when available).
    pub fn buffer(&self) -> &dyn crate::backends::common::GpuBuffer<Backend = B> {
        if let Some(sparse) = &self.sparse_buffer {
            sparse
        } else {
            self.dense_buffer.as_ref().expect("KvPagePool must hold a backing buffer")
        }
    }

    /// Mutable reference to the underlying GPU buffer.
    pub fn buffer_mut(&mut self) -> &mut dyn crate::backends::common::GpuBuffer<Backend = B> {
        if let Some(sparse) = &mut self.sparse_buffer {
            sparse
        } else {
            self.dense_buffer.as_mut().expect("KvPagePool must hold a backing buffer")
        }
    }

    /// Allocates one exclusive (`refcount = 1`) physical block and maps its sparse pages.
    pub fn alloc_block(&mut self) -> Result<u32, KvPagePoolError<B>> {
        let block = self.free_list.pop().ok_or(KvPagePoolError::PoolExhausted {
            capacity: self.max_physical_blocks,
        })?;
        let block_bytes = self.block_bytes();
        let start = block as usize * block_bytes;
        if let Some(sparse) = &mut self.sparse_buffer
            && let Err(err) = sparse.map_range(start..start + block_bytes)
        {
            self.free_list.push(block);
            return Err(KvPagePoolError::Backend(err));
        }
        self.refcounts[block as usize] = 1;
        Ok(block)
    }

    /// Ensures `page_table` has enough allocated physical blocks to hold `total_tokens` tokens.
    pub fn ensure_capacity_for_tokens(
        &mut self,
        page_table: &mut Vec<u32>,
        total_tokens: u32,
    ) -> Result<(), KvPagePoolError<B>> {
        let tpp = self.layout.unified_page_offsets().tokens_per_page;
        let needed_pages = if total_tokens == 0 {
            0
        } else {
            total_tokens.div_ceil(tpp) as usize
        };
        while page_table.len() < needed_pages {
            let block = self.alloc_block()?;
            page_table.push(block);
        }
        Ok(())
    }

    /// Increments the refcount on an already-allocated physical block (zero-copy prefix sharing).
    pub fn retain_block(
        &mut self,
        block: u32,
    ) -> Result<(), KvPagePoolError<B>> {
        let rc = self.refcounts.get_mut(block as usize).ok_or(KvPagePoolError::InvalidBlock {
            block,
            capacity: self.max_physical_blocks,
        })?;
        if *rc == 0 {
            return Err(KvPagePoolError::InvalidBlock {
                block,
                capacity: self.max_physical_blocks,
            });
        }
        *rc = rc.checked_add(1).expect("KvPagePool refcount overflow");
        Ok(())
    }

    /// Clones the leading `num_shared_pages` logical page entries zero-copy and increments refcounts.
    pub fn fork_prefix(
        &mut self,
        src_page_table: &[u32],
        num_shared_pages: usize,
    ) -> Result<Vec<u32>, KvPagePoolError<B>> {
        assert!(num_shared_pages <= src_page_table.len(), "fork_prefix exceeds source page table");
        let mut forked = Vec::with_capacity(num_shared_pages);
        for &block in &src_page_table[..num_shared_pages] {
            if let Err(err) = self.retain_block(block) {
                for b in forked {
                    let _ = self.release_block(b);
                }
                return Err(err);
            }
            forked.push(block);
        }
        Ok(forked)
    }

    /// Decrements a block's refcount, unmapping and returning it to the free list when it hits 0.
    pub fn release_block(
        &mut self,
        block: u32,
    ) -> Result<bool, KvPagePoolError<B>> {
        let rc = self.refcounts.get_mut(block as usize).ok_or(KvPagePoolError::InvalidBlock {
            block,
            capacity: self.max_physical_blocks,
        })?;
        if *rc == 0 {
            return Err(KvPagePoolError::InvalidBlock {
                block,
                capacity: self.max_physical_blocks,
            });
        }
        *rc -= 1;
        if *rc == 0 {
            let block_bytes = self.block_bytes();
            let start = block as usize * block_bytes;
            if let Some(sparse) = &mut self.sparse_buffer {
                let _ = sparse.unmap_range(start..start + block_bytes);
            }
            self.free_list.push(block);
            return Ok(true);
        }
        Ok(false)
    }

    /// Releases every physical block referenced by `page_table` and clears it.
    pub fn release_page_table(
        &mut self,
        page_table: &mut Vec<u32>,
    ) {
        for block in page_table.drain(..) {
            let _ = self.release_block(block);
        }
    }

    /// Packs multiple sequences' logical page tables into a single flat slice and returns
    /// `(flat_page_table, per_seq_offsets)`.
    pub fn pack_flat_page_table(page_tables: &[&[u32]]) -> (Vec<u32>, Vec<u32>) {
        let total_len: usize = page_tables.iter().map(|t| t.len()).sum();
        let mut flat = Vec::with_capacity(total_len);
        let mut offsets = Vec::with_capacity(page_tables.len());
        for table in page_tables {
            offsets.push(flat.len() as u32);
            flat.extend_from_slice(table);
        }
        (flat, offsets)
    }
}

impl<B: Backend> Drop for KvPagePool<B> {
    fn drop(&mut self) {
        let block_bytes = self.block_bytes();
        if let Some(sparse) = &mut self.sparse_buffer {
            for (block, &rc) in self.refcounts.iter().enumerate() {
                if rc > 0 {
                    let start = block * block_bytes;
                    let _ = sparse.unmap_range(start..start + block_bytes);
                }
            }
        }
    }
}
