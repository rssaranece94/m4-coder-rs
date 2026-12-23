#[cfg(any(backend = "webgpu", backend = "cpu"))]
use crate::backends::common::kernel::Unsupported;
use crate::{
    backends::common::{Backend, BufferMut, BufferRef, CommandBuffer, Kernels},
    encodable_block::mixer::delta_net::tree_verify::{TreeVerifyEncodeArguments, TreeVerifyNewArguments},
};

pub const GDN_MAX_TREE_SIZE: u32 = 16;

/// Longest linear chain (`BatchTopology::is_flat`) the GDN verifier accepts. Chains above `GDN_MAX_TREE_SIZE` rows are
/// verified in chunks of `GDN_MAX_TREE_SIZE` rows, with the recurrent state advanced between chunks on a spare copy;
/// branching trees keep the `GDN_MAX_TREE_SIZE` limit.
pub const GDN_MAX_CHAIN_SIZE: u32 = 128;

pub trait DeltaNetTreeVerify: Sized + Send + Sync {
    type Backend: Backend<Kernels: Kernels<DeltaNetTreeVerify = Self>>;

    fn is_supported(context: &<Self::Backend as Backend>::Context) -> bool;

    /// Whether `encode` writes the quantized out projection input given through its arguments.
    fn writes_out_input() -> bool;

    fn new(
        context: &<Self::Backend as Backend>::Context,
        arguments: &TreeVerifyNewArguments,
    ) -> Result<Self, <Self::Backend as Backend>::Error>;

    /// The caller must supply a tree size in `1..=GDN_MAX_TREE_SIZE`.
    fn encode(
        &self,
        arguments: TreeVerifyEncodeArguments<'_, Self::Backend>,
        command_buffer: &mut <<Self::Backend as Backend>::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<<Self::Backend as Backend>::ScratchBuffer, <Self::Backend as Backend>::Error>;

    /// Same kernel as `encode`, but over caller-provided (typically sub-range) buffers and a caller-provided output
    /// `o`, so a long chain can be verified chunk by chunk. `tree_size` must be in `1..=GDN_MAX_TREE_SIZE`; every
    /// buffer holds exactly `tree_size` rows.
    fn encode_into(
        &self,
        in_proj: impl BufferRef<Backend = Self::Backend>,
        conv_weight: impl BufferRef<Backend = Self::Backend>,
        conv_bias: Option<impl BufferRef<Backend = Self::Backend>>,
        conv_state: impl BufferRef<Backend = Self::Backend>,
        a_log: impl BufferRef<Backend = Self::Backend>,
        dt_bias: impl BufferRef<Backend = Self::Backend>,
        trie: impl BufferRef<Backend = Self::Backend>,
        h0: impl BufferRef<Backend = Self::Backend>,
        norm_weight: impl BufferRef<Backend = Self::Backend>,
        output: impl BufferMut<Backend = Self::Backend>,
        k: impl BufferMut<Backend = Self::Backend>,
        v: impl BufferMut<Backend = Self::Backend>,
        beta: impl BufferMut<Backend = Self::Backend>,
        log_decay: impl BufferMut<Backend = Self::Backend>,
        output_codes: Option<impl BufferMut<Backend = Self::Backend>>,
        output_scales: Option<impl BufferMut<Backend = Self::Backend>>,
        output_signs: Option<impl BufferRef<Backend = Self::Backend>>,
        norm_epsilon: f32,
        activation_alpha: f32,
        tree_size: u32,
        command_buffer: &mut <<Self::Backend as Backend>::CommandBuffer as CommandBuffer>::Encoding,
    );
}

#[cfg(any(backend = "webgpu", backend = "cpu"))]
impl<B: Backend<Kernels: Kernels<DeltaNetTreeVerify = Unsupported<B>>>> DeltaNetTreeVerify for Unsupported<B> {
    type Backend = B;

    fn is_supported(_context: &B::Context) -> bool {
        false
    }

    fn writes_out_input() -> bool {
        false
    }

    fn new(
        _context: &B::Context,
        _arguments: &TreeVerifyNewArguments,
    ) -> Result<Self, B::Error> {
        unreachable!("unsupported DeltaNet tree verifier should not be constructed")
    }

    fn encode(
        &self,
        _arguments: TreeVerifyEncodeArguments<'_, B>,
        _command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<B::ScratchBuffer, B::Error> {
        unreachable!("unsupported DeltaNet tree verifier cannot encode")
    }

    fn encode_into(
        &self,
        _in_proj: impl BufferRef<Backend = B>,
        _conv_weight: impl BufferRef<Backend = B>,
        _conv_bias: Option<impl BufferRef<Backend = B>>,
        _conv_state: impl BufferRef<Backend = B>,
        _a_log: impl BufferRef<Backend = B>,
        _dt_bias: impl BufferRef<Backend = B>,
        _trie: impl BufferRef<Backend = B>,
        _h0: impl BufferRef<Backend = B>,
        _norm_weight: impl BufferRef<Backend = B>,
        _output: impl BufferMut<Backend = B>,
        _k: impl BufferMut<Backend = B>,
        _v: impl BufferMut<Backend = B>,
        _beta: impl BufferMut<Backend = B>,
        _log_decay: impl BufferMut<Backend = B>,
        _output_codes: Option<impl BufferMut<Backend = B>>,
        _output_scales: Option<impl BufferMut<Backend = B>>,
        _output_signs: Option<impl BufferRef<Backend = B>>,
        _norm_epsilon: f32,
        _activation_alpha: f32,
        _tree_size: u32,
        _command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) {
        unreachable!("unsupported DeltaNet tree verifier cannot encode")
    }
}
