use crate::backends::common::{Backend, BufferMut, BufferRef, CommandBuffer, Kernels};

pub const MAX_K: u32 = 512;

pub trait RadixTopKSmall: Sized + Send + Sync {
    type Backend: Backend<Kernels: Kernels<RadixTopKSmall = Self>>;

    fn new(context: &<Self::Backend as Backend>::Context) -> Result<Self, <Self::Backend as Backend>::Error>;

    fn encode(
        &self,
        input: impl BufferRef<Backend = Self::Backend>,
        output_ids: impl BufferMut<Backend = Self::Backend>,
        output_scores: impl BufferMut<Backend = Self::Backend>,
        rows: u32,
        columns: u32,
        k: u32,
        sorted: bool,
        command_buffer: &mut <<Self::Backend as Backend>::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(), <Self::Backend as Backend>::Error>;

    #[allow(clippy::too_many_arguments)]
    fn encode_dflash_candidate_select(
        &self,
        _candidate_ids: impl BufferRef<Backend = Self::Backend>,
        _unary_logits: impl BufferRef<Backend = Self::Backend>,
        _h_proj: impl BufferRef<Backend = Self::Backend>,
        _pre_codebook: impl BufferRef<Backend = Self::Backend>,
        _suc_codebook: impl BufferRef<Backend = Self::Backend>,
        _anchor_token: impl BufferRef<Backend = Self::Backend>,
        _out_sampled: impl BufferMut<Backend = Self::Backend>,
        _chain_length: u32,
        _top_k: u32,
        _rank: u32,
        _command_buffer: &mut <<Self::Backend as Backend>::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<bool, <Self::Backend as Backend>::Error> {
        Ok(false)
    }
}
