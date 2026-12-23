//! Load-time bit check of the chunked GDN chain verify (ADR-022 phase 2, `UZU_KERNEL_CHECK`).
//!
//! Deep prompt-lookup verify (`UZU_LOOKUP_DEEP_VERIFY` from 16) sends linear chains of 17..=128 rows to
//! [`super::chain_verify`], which runs the 16-row tree-verify kernel chunk by chunk and advances a spare state between
//! chunks. Its claim is that this is exactly what consecutive, independent 16-row verifies (each followed by a
//! StateAdvance of its rows, the old tree path) compute. The unit test checks the claim on a synthetic layer; this check
//! runs it at load on every DeltaNet layer of the real model, with the layer's real weights:
//!
//! - inputs: deterministic in_proj rows and two starting states (all zeros, as for a fresh sequence, and random);
//! - for each chain length ([`chain_check_lengths`]): the chunked chain and the separate verifies run in one command
//!   buffer, every output (o, k, v, beta, log decay, int8 out codes and scales) must match bit for bit, and the
//!   committed state must be untouched until accept;
//! - for each accept point ([`chain_accept_points`], covering the spare-swap and the replay path): the committed
//!   conv/ssm state after the chain accept must match bit for bit the state after separate verifies of the accepted rows.
//!
//! There is no race: nothing else verifies chains over 16 rows. A difference (or an encoding error) on any layer caps
//! deep verify at 15 drafted tokens for the model, so every verify pass stays on the 16-row tree path.

use half::{bf16, f16};

use crate::{
    backends::common::{
        Backend, BufferRef, CommandBuffer, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending,
        Context, CpuBuffer, GlobalBufferCpuGpu, Kernels,
        kernel::{
            StateAdvanceKernel,
            delta_net_tree_verify::{DeltaNetTreeVerify, GDN_MAX_CHAIN_SIZE, GDN_MAX_TREE_SIZE},
        },
    },
    data_type::DataType,
    encodable_block::{
        mixer::delta_net::chain_verify::{
            CHAIN_CHUNK_ROWS, ChainGeometry, ChainStates, encode_chain_accept, encode_chain_chunks, last_chunk_start,
            linear_trie,
        },
        screened_head_check::SplitMix,
    },
    engine::kernel_choice::{CheckTally, first_mismatch},
};

/// Chain lengths the check covers when deep verify drafts up to `max_draft` tokens: partial and full chunks, the
/// longest chain, and the configured longest chain itself. Lengths above `max_draft + 1` rows are never verified.
const CHECKED_LENGTHS: [u32; 5] = [17, 32, 40, 64, GDN_MAX_CHAIN_SIZE];

/// Element type of beta, log decay, out scales and the recurrent states.
const INNER: DataType = DataType::F32;

/// Chain lengths (rows, root included) to check for a deep-verify cap of `max_draft` drafted tokens. Empty when no
/// chain would exceed the 16-row tree path.
pub fn chain_check_lengths(max_draft: usize) -> Vec<u32> {
    let longest = (max_draft + 1).min(GDN_MAX_CHAIN_SIZE as usize) as u32;
    if longest <= GDN_MAX_TREE_SIZE {
        return Vec::new();
    }
    let mut lengths: Vec<u32> = CHECKED_LENGTHS.into_iter().filter(|&n| n <= longest).chain([longest]).collect();
    lengths.sort_unstable();
    lengths.dedup();
    lengths
}

/// Accepted-prefix ends (`0..=a` accepted) to check for an `n`-row chain: the first rows, both sides of the first chunk
/// boundary, a long replay (half the last chunk's first row), the switch from replaying the committed state (`a <=
/// boundary - 2`, the longest replay) to swapping in the spare (`a >= boundary - 1`, the spare already at `boundary`
/// with nothing left to advance), the last chunk's first row and the last rows.
pub fn chain_accept_points(n: u32) -> Vec<u32> {
    if n == 0 {
        return Vec::new();
    }
    let boundary = last_chunk_start(n);
    let mut points: Vec<u32> = [
        0,
        1,
        15,
        16,
        17,
        boundary / 2,
        boundary.saturating_sub(2),
        boundary.saturating_sub(1),
        boundary,
        n.saturating_sub(2),
        n - 1,
    ]
        .into_iter()
        .filter(|&a| a < n)
        .collect();
    points.sort_unstable();
    points.dedup();
    points
}

/// Converts check inputs to the layer's element type. `None` for a type the GDN kernels do not take.
pub fn encode_values(
    data_type: DataType,
    values: &[f32],
) -> Option<Vec<u8>> {
    match data_type {
        DataType::BF16 => {
            Some(bytemuck::cast_slice(&values.iter().map(|&v| bf16::from_f32(v)).collect::<Vec<_>>()).to_vec())
        },
        DataType::F16 => Some(bytemuck::cast_slice(&values.iter().map(|&v| f16::from_f32(v)).collect::<Vec<_>>()).to_vec()),
        DataType::F32 => Some(bytemuck::cast_slice(values).to_vec()),
        _ => None,
    }
}

/// Starting state of one probe.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StartState {
    /// All zeros: a fresh sequence.
    Zero,
    /// Random conv taps and a small random ssm state: a sequence part-way through.
    Random,
}

impl StartState {
    pub fn name(self) -> &'static str {
        match self {
            StartState::Zero => "zero",
            StartState::Random => "random",
        }
    }
}

/// One DeltaNet layer's weights and kernels, as the chain verify uses them.
pub(crate) struct ChainLayer<'a, B: Backend, V> {
    pub verifier: &'a V,
    pub state_advance: &'a <B::Kernels as Kernels>::StateAdvanceKernel,
    pub geometry: ChainGeometry,
    pub conv_weight: &'a B::GlobalGpuBuffer,
    pub conv_bias: Option<&'a B::GlobalGpuBuffer>,
    pub a_log: &'a B::GlobalGpuBuffer,
    pub dt_bias: &'a B::GlobalGpuBuffer,
    pub norm_weight: &'a B::GlobalGpuBuffer,
    pub output_signs: Option<&'a B::GlobalGpuBuffer>,
    pub norm_epsilon: f32,
    pub activation_alpha: f32,
    /// Bytes of the conv state (`conv_dim * CONV_STATE_TAPS` f32).
    pub conv_bytes: usize,
    /// Bytes of the ssm state (`num_heads * value_head_dim * head_dim` f32).
    pub ssm_bytes: usize,
}

/// Output buffers of one verify (chain or one separate chunk), in the order of [`OUTPUT_NAMES`].
struct Outputs<G>([G; 7]);

const OUTPUT_NAMES: [&str; 7] = ["o", "k", "v", "beta", "log_decay", "out_codes", "out_scales"];

/// Per-row bytes of each output, in the order of [`OUTPUT_NAMES`].
fn output_row_bytes(geometry: &ChainGeometry) -> [usize; 7] {
    let width = geometry.data_type.size_in_bytes();
    let head = geometry.num_heads as usize * INNER.size_in_bytes();
    [
        geometry.value_dim as usize * width,
        geometry.key_dim as usize * width,
        geometry.value_dim as usize * width,
        head,
        head,
        geometry.value_dim as usize * DataType::I8.size_in_bytes(),
        head,
    ]
}

/// Committed state at the end of one run.
struct States<G> {
    conv: G,
    ssm: G,
}

type Encoding<B> = <<B as Backend>::CommandBuffer as CommandBuffer>::Encoding;

fn error(what: &str) -> impl Fn(String) -> String + '_ {
    move |detail| format!("{what}: {detail}")
}

fn upload<B: Backend>(
    context: &B::Context,
    bytes: &[u8],
) -> Result<B::GlobalGpuBuffer, String> {
    let mut buffer = context.create_buffer_cpu_gpu(bytes.len().max(4)).map_err(|e| format!("buffer: {e}"))?;
    buffer.as_slice_mut::<u8>()[..bytes.len()].copy_from_slice(bytes);
    buffer.handoff().map_err(|e| format!("buffer: {e}"))
}

/// A zero-filled GPU buffer (outputs a kernel does not write then compare equal on both sides).
fn zeroed<B: Backend>(
    context: &B::Context,
    bytes: usize,
    command_buffer: &mut Encoding<B>,
) -> Result<B::GlobalGpuBuffer, String> {
    let mut buffer = context.create_buffer_gpu(bytes.max(4)).map_err(|e| format!("buffer: {e}"))?;
    command_buffer.encode_fill(&mut buffer, 0);
    Ok(buffer)
}

/// A GPU copy of `source`, so each run starts from the same state and mutates its own copy.
fn copy_of<B: Backend>(
    context: &B::Context,
    source: &B::GlobalGpuBuffer,
    command_buffer: &mut Encoding<B>,
) -> Result<B::GlobalGpuBuffer, String> {
    let mut buffer = context.create_buffer_gpu(BufferRef::size(&source)).map_err(|e| format!("buffer: {e}"))?;
    command_buffer.encode_copy(source, &mut buffer);
    Ok(buffer)
}

fn outputs<B: Backend>(
    context: &B::Context,
    geometry: &ChainGeometry,
    rows: u32,
    command_buffer: &mut Encoding<B>,
) -> Result<Outputs<B::GlobalGpuBuffer>, String> {
    let row_bytes = output_row_bytes(geometry);
    let mut buffers = Vec::with_capacity(row_bytes.len());
    for bytes in row_bytes {
        buffers.push(zeroed::<B>(context, bytes * rows as usize, command_buffer)?);
    }
    Ok(Outputs(buffers.try_into().map_err(|_| "output count".to_string())?))
}

/// Encodes the chunked chain verify of `n` rows and, with `accept`, the accept of rows `0..=accept`.
#[allow(clippy::too_many_arguments)]
fn encode_chain<B: Backend, V: DeltaNetTreeVerify<Backend = B>>(
    context: &B::Context,
    layer: &ChainLayer<'_, B, V>,
    in_proj: &B::GlobalGpuBuffer,
    start: &States<B::GlobalGpuBuffer>,
    n: u32,
    accept: Option<u32>,
    keep: &mut Vec<B::GlobalGpuBuffer>,
    command_buffer: &mut Encoding<B>,
) -> Result<(Outputs<B::GlobalGpuBuffer>, States<B::GlobalGpuBuffer>), String> {
    let geometry = layer.geometry;
    let proj_row = geometry.total_proj_dim as usize * geometry.data_type.size_in_bytes();
    let in_proj = in_proj.subrange(0..n as usize * proj_row);
    let mut conv = copy_of::<B>(context, &start.conv, command_buffer)?;
    let mut ssm = copy_of::<B>(context, &start.ssm, command_buffer)?;
    let mut spare_conv = zeroed::<B>(context, layer.conv_bytes, command_buffer)?;
    let mut spare_ssm = zeroed::<B>(context, layer.ssm_bytes, command_buffer)?;
    let Outputs([mut o, mut k, mut v, mut beta, mut log_decay, mut codes, mut scales]) =
        outputs::<B>(context, &geometry, n, command_buffer)?;
    let writes_out_input = layer.output_signs.is_some();
    encode_chain_chunks::<B, V>(
        layer.verifier,
        layer.state_advance,
        geometry,
        n,
        in_proj,
        layer.conv_weight,
        layer.conv_bias,
        layer.a_log,
        layer.dt_bias,
        layer.norm_weight,
        layer.output_signs,
        layer.norm_epsilon,
        layer.activation_alpha,
        ChainStates {
            committed_conv: &mut conv,
            committed_ssm: &mut ssm,
            spare_conv: &mut spare_conv,
            spare_ssm: &mut spare_ssm,
        },
        &mut k,
        &mut v,
        &mut log_decay,
        &mut beta,
        &mut o,
        writes_out_input.then_some(&mut codes),
        writes_out_input.then_some(&mut scales),
        command_buffer,
    )
    .map_err(|e| format!("chain verify: {e}"))?;
    if let Some(accept) = accept {
        let indices: Vec<u32> = (0..=accept).collect();
        encode_chain_accept::<B>(
            layer.state_advance,
            geometry,
            in_proj,
            &k,
            &v,
            &log_decay,
            &beta,
            &indices,
            last_chunk_start(n),
            ChainStates {
                committed_conv: &mut conv,
                committed_ssm: &mut ssm,
                spare_conv: &mut spare_conv,
                spare_ssm: &mut spare_ssm,
            },
            command_buffer,
        )
        .map_err(|e| format!("chain accept: {e}"))?;
    }
    // The command buffer does not keep its buffers alive: the spares must outlive the submit.
    keep.extend([spare_conv, spare_ssm]);
    Ok((Outputs([o, k, v, beta, log_decay, codes, scales]), States {
        conv,
        ssm,
    }))
}

/// Encodes consecutive independent verifies of up to 16 rows over the first `m` rows, each on its own buffers and
/// followed by a StateAdvance of all its rows (the old tree path). Returns each chunk's outputs and the final state.
#[allow(clippy::too_many_arguments)]
fn encode_separate<B: Backend, V: DeltaNetTreeVerify<Backend = B>>(
    context: &B::Context,
    layer: &ChainLayer<'_, B, V>,
    in_proj_bytes: &[u8],
    start: &States<B::GlobalGpuBuffer>,
    m: u32,
    keep: &mut Vec<B::GlobalGpuBuffer>,
    command_buffer: &mut Encoding<B>,
) -> Result<(Vec<Outputs<B::GlobalGpuBuffer>>, States<B::GlobalGpuBuffer>), String> {
    let geometry = layer.geometry;
    let proj_row = geometry.total_proj_dim as usize * geometry.data_type.size_in_bytes();
    let mut conv = copy_of::<B>(context, &start.conv, command_buffer)?;
    let mut ssm = copy_of::<B>(context, &start.ssm, command_buffer)?;
    let writes_out_input = layer.output_signs.is_some();
    let mut chunks = Vec::new();
    let mut first = 0;
    while first < m {
        let end = (first + CHAIN_CHUNK_ROWS).min(m);
        let rows = end - first;
        let in_proj = upload::<B>(context, &in_proj_bytes[first as usize * proj_row..end as usize * proj_row])?;
        let trie = command_buffer.allocate_constant_from_slice(&linear_trie(rows)).map_err(|e| format!("trie: {e}"))?;
        let indices: Vec<u32> = (0..rows).collect();
        let indices = command_buffer.allocate_constant_from_slice(&indices).map_err(|e| format!("indices: {e}"))?;
        let Outputs([mut o, mut k, mut v, mut beta, mut log_decay, mut codes, mut scales]) =
            outputs::<B>(context, &geometry, rows, command_buffer)?;
        layer.verifier.encode_into(
            &in_proj,
            layer.conv_weight,
            layer.conv_bias,
            &conv,
            layer.a_log,
            layer.dt_bias,
            &trie,
            &ssm,
            layer.norm_weight,
            &mut o,
            &mut k,
            &mut v,
            &mut beta,
            &mut log_decay,
            writes_out_input.then_some(&mut codes),
            writes_out_input.then_some(&mut scales),
            layer.output_signs,
            layer.norm_epsilon,
            layer.activation_alpha,
            rows,
            command_buffer,
        );
        layer.state_advance.encode(
            &k,
            &v,
            &log_decay,
            &beta,
            &indices,
            &mut ssm,
            &in_proj,
            &mut conv,
            rows,
            geometry.total_proj_dim,
            geometry.conv_dim,
            command_buffer,
        );
        chunks.push(Outputs([o, k, v, beta, log_decay, codes, scales]));
        keep.push(in_proj);
        first = end;
    }
    Ok((chunks, States {
        conv,
        ssm,
    }))
}

/// Deterministic check inputs for one layer: `rows` in_proj rows and the two starting states (f32 values).
pub fn check_inputs(
    layer_index: usize,
    rows: u32,
    total_proj_dim: u32,
    conv_elements: usize,
    ssm_elements: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut rng = SplitMix(0xC4A1_7E5E_ED00_0000 ^ layer_index as u64);
    let mut uniform = |scale: f64, count: usize| -> Vec<f32> {
        (0..count).map(|_| ((rng.uniform() * 2.0 - 1.0) * scale) as f32).collect()
    };
    let in_proj = uniform(1.0, rows as usize * total_proj_dim as usize);
    let conv = uniform(1.0, conv_elements);
    let ssm = uniform(0.05, ssm_elements);
    (in_proj, conv, ssm)
}

async fn read<B: Backend>(
    context: &B::Context,
    buffer: &B::GlobalGpuBuffer,
) -> Result<Vec<u8>, String> {
    context.copyout::<u8>(buffer).await.map_err(|e| format!("read: {e}"))
}

/// First byte where two runs differ, as a log detail, or `None` if they are equal.
fn describe_mismatch(
    what: &str,
    a: &[u8],
    b: &[u8],
) -> Option<String> {
    first_mismatch(a, b).map(|index| format!("{what} byte {index} of {}/{}", a.len(), b.len()))
}

/// Runs the check for one layer, one chain length and one starting state, and records the probes in `tally`.
#[allow(clippy::too_many_arguments)]
async fn check_length<B: Backend, V: DeltaNetTreeVerify<Backend = B>>(
    context: &B::Context,
    layer: &ChainLayer<'_, B, V>,
    label: &str,
    in_proj_bytes: &[u8],
    in_proj: &B::GlobalGpuBuffer,
    start: &States<B::GlobalGpuBuffer>,
    n: u32,
    tally: &mut CheckTally,
) -> Result<(), String> {
    let mut command_buffer =
        context.create_command_buffer(Some("gdn chain check"), None).map_err(|e| format!("command buffer: {e}"))?;
    // Every buffer the command buffer uses is held until it completes (`keep`, the outputs and the states below).
    let mut keep = Vec::new();
    let (chain, chain_end) =
        encode_chain(context, layer, in_proj, start, n, None, &mut keep, &mut command_buffer).map_err(error(label))?;
    let (separate, separate_end) =
        encode_separate(context, layer, in_proj_bytes, start, n, &mut keep, &mut command_buffer).map_err(error(label))?;
    let points = chain_accept_points(n);
    let mut accepts = Vec::with_capacity(points.len());
    for &accept in &points {
        let (accepted_outputs, accepted) =
            encode_chain(context, layer, in_proj, start, n, Some(accept), &mut keep, &mut command_buffer)
                .map_err(error(label))?;
        keep.extend(accepted_outputs.0);
        let reference = if accept + 1 == n {
            None
        } else {
            let (chunks, end) = encode_separate(context, layer, in_proj_bytes, start, accept + 1, &mut keep, &mut command_buffer)
                .map_err(error(label))?;
            keep.extend(chunks.into_iter().flat_map(|chunk| chunk.0));
            Some(end)
        };
        accepts.push((accept, accepted, reference));
    }
    command_buffer.end_encoding().submit().wait_until_completed().await.map_err(|e| format!("{label}: submit: {e}"))?;
    drop(keep);

    // Outputs: the chain against the separate chunks laid end to end.
    let mut detail = None;
    for (index, name) in OUTPUT_NAMES.iter().enumerate() {
        let chain_bytes = read::<B>(context, &chain.0[index]).await?;
        let mut separate_bytes = Vec::with_capacity(chain_bytes.len());
        for chunk in &separate {
            separate_bytes.extend(read::<B>(context, &chunk.0[index]).await?);
        }
        if detail.is_none() {
            detail = describe_mismatch(&format!("{label} {name}"), &chain_bytes, &separate_bytes);
        }
    }
    // The chunks only advance the spare: the committed state must still be the starting state.
    for (name, after, before) in [("conv", &chain_end.conv, &start.conv), ("ssm", &chain_end.ssm, &start.ssm)] {
        let (after, before) = (read::<B>(context, after).await?, read::<B>(context, before).await?);
        if detail.is_none() {
            detail = describe_mismatch(&format!("{label} committed {name} changed before accept"), &after, &before);
        }
    }
    match detail {
        Some(detail) => tally.record_differ(detail),
        None => tally.record_equal(),
    }

    // Accept states: the committed state after the chain accept against the separate verifies of the accepted rows.
    for (accept, accepted, reference) in &accepts {
        let reference = reference.as_ref().unwrap_or(&separate_end);
        let mut detail = None;
        for (name, a, b) in [("conv", &accepted.conv, &reference.conv), ("ssm", &accepted.ssm, &reference.ssm)] {
            let (a, b) = (read::<B>(context, a).await?, read::<B>(context, b).await?);
            if detail.is_none() {
                detail = describe_mismatch(&format!("{label} accept={accept} {name}"), &a, &b);
            }
        }
        match detail {
            Some(detail) => tally.record_differ(detail),
            None => tally.record_equal(),
        }
    }
    Ok(())
}

/// Checks one DeltaNet layer at every length in `lengths` and both starting states. Every compared run is one probe in
/// `tally`; an encoding or submit error is recorded as a difference.
pub(crate) async fn check_chain_layer<B: Backend, V: DeltaNetTreeVerify<Backend = B>>(
    context: &B::Context,
    layer: &ChainLayer<'_, B, V>,
    layer_index: usize,
    lengths: &[u32],
    tally: &mut CheckTally,
) {
    let Some(&longest) = lengths.iter().max() else {
        return;
    };
    if let Err(detail) = check_layer_lengths(context, layer, layer_index, lengths, longest, tally).await {
        tally.record_differ(detail);
    }
}

async fn check_layer_lengths<B: Backend, V: DeltaNetTreeVerify<Backend = B>>(
    context: &B::Context,
    layer: &ChainLayer<'_, B, V>,
    layer_index: usize,
    lengths: &[u32],
    longest: u32,
    tally: &mut CheckTally,
) -> Result<(), String> {
    let geometry = layer.geometry;
    let (in_proj, conv, ssm) = check_inputs(
        layer_index,
        longest,
        geometry.total_proj_dim,
        layer.conv_bytes / INNER.size_in_bytes(),
        layer.ssm_bytes / INNER.size_in_bytes(),
    );
    let in_proj_bytes = encode_values(geometry.data_type, &in_proj)
        .ok_or_else(|| format!("layer {layer_index}: unsupported data type {:?}", geometry.data_type))?;
    let in_proj = upload::<B>(context, &in_proj_bytes)?;
    for state in [StartState::Zero, StartState::Random] {
        let start = match state {
            StartState::Zero => States {
                conv: upload::<B>(context, &vec![0; layer.conv_bytes])?,
                ssm: upload::<B>(context, &vec![0; layer.ssm_bytes])?,
            },
            StartState::Random => States {
                conv: upload::<B>(context, bytemuck::cast_slice(&conv))?,
                ssm: upload::<B>(context, bytemuck::cast_slice(&ssm))?,
            },
        };
        for &n in lengths {
            let label = format!("layer {layer_index} n={n} state={}", state.name());
            check_length(context, layer, &label, &in_proj_bytes, &in_proj, &start, n, tally).await?;
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "../../../../unit/encodable_block/mixer/delta_net/chain_check_test.rs"]
mod tests;
