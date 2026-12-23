//! Verification of linear chains longer than `GDN_MAX_TREE_SIZE` rows: the chain is split into chunks of
//! `GDN_MAX_TREE_SIZE` rows, each verified by the unchanged tree-verify kernel as a one-branch trie. Between chunks the
//! recurrent state is advanced on a spare state pair, so the committed state stays untouched until accept.

use crate::{
    backends::common::{
        Backend, BufferMut, BufferRef, CommandBuffer, CommandBufferEncoding, Kernels,
        gpu_types::trie::TrieNode,
        kernel::{
            StateAdvanceKernel,
            delta_net_tree_verify::{DeltaNetTreeVerify, GDN_MAX_CHAIN_SIZE, GDN_MAX_TREE_SIZE},
        },
    },
    data_type::DataType,
};

/// Rows per chunk of a chain verify.
pub(crate) const CHAIN_CHUNK_ROWS: u32 = GDN_MAX_TREE_SIZE;

/// First row of the last chunk of a `chain_size`-row chain.
pub(crate) fn last_chunk_start(chain_size: u32) -> u32 {
    assert!((1..=GDN_MAX_CHAIN_SIZE).contains(&chain_size), "chain size {chain_size} outside 1..={GDN_MAX_CHAIN_SIZE}");
    (chain_size - 1) / CHAIN_CHUNK_ROWS * CHAIN_CHUNK_ROWS
}

/// Per-row widths of the buffers a chain verify reads and writes.
#[derive(Clone, Copy)]
pub(crate) struct ChainGeometry {
    /// Element type of in_proj, k, v and the output.
    pub data_type: DataType,
    pub key_dim: u32,
    pub value_dim: u32,
    pub num_heads: u32,
    pub total_proj_dim: u32,
    pub conv_dim: u32,
}

/// The committed state and its spare twin. Chunk verification reads the spare; accept may swap the two.
pub(crate) struct ChainStates<'a, G> {
    pub committed_conv: &'a mut G,
    pub committed_ssm: &'a mut G,
    pub spare_conv: &'a mut G,
    pub spare_ssm: &'a mut G,
}

/// Trie of a one-branch chain of `len` rows (row `r` is the child of row `r - 1`).
pub(crate) fn linear_trie(len: u32) -> Vec<TrieNode> {
    (0..len)
        .map(|row| TrieNode {
            trie_start: row,
            trie_end: len - 1,
            height: row,
            parent: row as i32 - 1,
        })
        .collect()
}

/// Verifies a `chain_size`-row linear chain chunk by chunk. `k`, `v`, `beta`, `log_decay`, `output` (and the optional
/// codes/scales) are full-length. Leaves the committed state untouched; when more than one chunk is needed the spare
/// state ends at the start of the last chunk.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_chain_chunks<B, V>(
    verifier: &V,
    state_advance: &<B::Kernels as Kernels>::StateAdvanceKernel,
    geometry: ChainGeometry,
    chain_size: u32,
    in_proj: impl BufferRef<Backend = B>,
    conv_weight: impl BufferRef<Backend = B>,
    conv_bias: Option<impl BufferRef<Backend = B>>,
    a_log: impl BufferRef<Backend = B>,
    dt_bias: impl BufferRef<Backend = B>,
    norm_weight: impl BufferRef<Backend = B>,
    output_signs: Option<impl BufferRef<Backend = B>>,
    norm_epsilon: f32,
    activation_alpha: f32,
    states: ChainStates<'_, B::GlobalGpuBuffer>,
    mut k: impl BufferMut<Backend = B>,
    mut v: impl BufferMut<Backend = B>,
    mut log_decay: impl BufferMut<Backend = B>,
    mut beta: impl BufferMut<Backend = B>,
    mut output: impl BufferMut<Backend = B>,
    mut output_codes: Option<impl BufferMut<Backend = B>>,
    mut output_scales: Option<impl BufferMut<Backend = B>>,
    command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
) -> Result<(), B::Error>
where
    B: Backend,
    V: DeltaNetTreeVerify<Backend = B>,
{
    assert!((1..=GDN_MAX_CHAIN_SIZE).contains(&chain_size), "chain size {chain_size} outside 1..={GDN_MAX_CHAIN_SIZE}");
    let ChainStates {
        committed_conv,
        committed_ssm,
        spare_conv,
        spare_ssm,
    } = states;
    let width = geometry.data_type.size_in_bytes();
    let row_bytes = |elements: u32, element_size: usize| elements as usize * element_size;
    let (proj_row, key_row, value_row) = (
        row_bytes(geometry.total_proj_dim, width),
        row_bytes(geometry.key_dim, width),
        row_bytes(geometry.value_dim, width),
    );
    let head_row = row_bytes(geometry.num_heads, size_of::<f32>());
    let code_row = row_bytes(geometry.value_dim, size_of::<i8>());

    let mut start = 0;
    while start < chain_size {
        let end = (start + CHAIN_CHUNK_ROWS).min(chain_size);
        let (first, last) = (start as usize, end as usize);
        let rows = end - start;
        let trie = command_buffer.allocate_constant_from_slice(&linear_trie(rows))?;
        let (conv_base, h0) = if start == 0 {
            (&*committed_conv, &*committed_ssm)
        } else {
            (&*spare_conv, &*spare_ssm)
        };
        verifier.encode_into(
            in_proj.subrange(first * proj_row..last * proj_row),
            conv_weight,
            conv_bias,
            conv_base,
            a_log,
            dt_bias,
            &trie,
            h0,
            norm_weight,
            output.reborrow().subrange_mut(first * value_row..last * value_row),
            k.reborrow().subrange_mut(first * key_row..last * key_row),
            v.reborrow().subrange_mut(first * value_row..last * value_row),
            beta.reborrow().subrange_mut(first * head_row..last * head_row),
            log_decay.reborrow().subrange_mut(first * head_row..last * head_row),
            output_codes.as_mut().map(|codes| codes.reborrow().subrange_mut(first * code_row..last * code_row)),
            output_scales.as_mut().map(|scales| scales.reborrow().subrange_mut(first * head_row..last * head_row)),
            output_signs,
            norm_epsilon,
            activation_alpha,
            rows,
            command_buffer,
        );
        if end < chain_size {
            if start == 0 {
                command_buffer.encode_copy(&*committed_conv, &mut *spare_conv);
                command_buffer.encode_copy(&*committed_ssm, &mut *spare_ssm);
            }
            let indices: Vec<u32> = (start..end).collect();
            let indices = command_buffer.allocate_constant_from_slice(&indices)?;
            state_advance.encode(
                k.as_ref(),
                v.as_ref(),
                log_decay.as_ref(),
                beta.as_ref(),
                &indices,
                &mut *spare_ssm,
                in_proj,
                &mut *spare_conv,
                rows,
                geometry.total_proj_dim,
                geometry.conv_dim,
                command_buffer,
            );
        }
        start = end;
    }
    Ok(())
}

/// Commits the accepted prefix `0..=accepted_last` of a verified chain. When the prefix reaches into the last chunk
/// the spare state (at the start of that chunk) is advanced over the rest and swapped in as the committed state;
/// otherwise the committed state replays the whole prefix.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_chain_accept<B: Backend>(
    state_advance: &<B::Kernels as Kernels>::StateAdvanceKernel,
    geometry: ChainGeometry,
    in_proj: impl BufferRef<Backend = B>,
    k: impl BufferRef<Backend = B>,
    v: impl BufferRef<Backend = B>,
    log_decay: impl BufferRef<Backend = B>,
    beta: impl BufferRef<Backend = B>,
    accepted_indices: &[u32],
    last_chunk_start: u32,
    states: ChainStates<'_, B::GlobalGpuBuffer>,
    command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
) -> Result<(), B::Error> {
    // Release-mode check too: a non-prefix list would silently commit the wrong rows (at most 128 entries).
    assert!(
        accepted_indices.iter().enumerate().all(|(position, &index)| index as usize == position),
        "accepted indices of a chain must be a contiguous prefix"
    );
    let accepted_last = *accepted_indices.last().expect("chain accept needs at least one index");
    let ChainStates {
        committed_conv,
        committed_ssm,
        spare_conv,
        spare_ssm,
    } = states;
    let use_spare = accepted_last + 1 >= last_chunk_start && last_chunk_start > 0;
    let (indices, conv, ssm) = if use_spare {
        (&accepted_indices[last_chunk_start as usize..], &mut *spare_conv, &mut *spare_ssm)
    } else {
        (accepted_indices, &mut *committed_conv, &mut *committed_ssm)
    };
    if !indices.is_empty() {
        let indices_buffer = command_buffer.allocate_constant_from_slice(indices)?;
        state_advance.encode(
            k,
            v,
            log_decay,
            beta,
            &indices_buffer,
            ssm,
            in_proj,
            conv,
            indices.len() as u32,
            geometry.total_proj_dim,
            geometry.conv_dim,
            command_buffer,
        );
    }
    if use_spare {
        std::mem::swap(committed_conv, spare_conv);
        std::mem::swap(committed_ssm, spare_ssm);
    }
    Ok(())
}
