use half::bf16;
use num_traits::Float;
use uzu_engine_macros::uzu_test;

use crate::{
    backends::common::{
        Backend, BufferMut, Context, Kernels,
        gpu_types::{
            activation_type::ActivationType,
            gdn_conv::{CONV_KERNEL_SIZE, CONV_STATE_TAPS},
            trie::TrieNode,
        },
        kernel::{
            DeltaNetConvUpdateKernel, DeltaNetUpdateKernel, StateAdvanceKernel,
            delta_net_tree_verify::{DeltaNetTreeVerify, GDN_MAX_CHAIN_SIZE, GDN_MAX_TREE_SIZE},
        },
    },
    data_type::DataType,
    encodable_block::mixer::delta_net::{
        chain_verify::{ChainGeometry, ChainStates, encode_chain_accept, encode_chain_chunks, last_chunk_start},
        tree_verify::TreeVerifyNewArguments,
    },
    tests::{
        assert::{assert_eq_float, assert_parity},
        helpers::{
            buffer_to_vec, create_buffer, create_buffer_with_data, create_context, for_each_non_cpu_backend,
            submit_command_buffer,
        },
    },
};

const K_HEADS: usize = 2;
const V_HEADS: usize = 6;
const DIM: usize = 128;
const KEY_DIM: usize = K_HEADS * DIM;
const VALUE_DIM: usize = V_HEADS * DIM;
const CONV_DIM: usize = 2 * KEY_DIM + VALUE_DIM;
const HADAMARD_SIZE: u32 = 32;
const PROJ_DIM: usize = CONV_DIM + VALUE_DIM + 2 * V_HEADS;
const ACT: ActivationType = ActivationType::SILU;
const HAS_BIAS: bool = true;

fn wave<T: Float>(
    len: usize,
    step: f32,
    amplitude: f32,
    bias: f32,
) -> Vec<T> {
    (0..len).map(|i| T::from((i as f32 * step).sin() * amplitude + bias).unwrap()).collect()
}

fn to_f32(values: Vec<bf16>) -> Vec<f32> {
    values.into_iter().map(f32::from).collect()
}

struct Fixture<B: Backend> {
    context: std::sync::Arc<B::Context>,
    verifier: <B::Kernels as Kernels>::DeltaNetTreeVerify,
    state_advance: <B::Kernels as Kernels>::StateAdvanceKernel,
    in_proj: Vec<bf16>,
    conv_weight: B::GlobalGpuBuffer,
    bias: B::GlobalGpuBuffer,
    a_log: B::GlobalGpuBuffer,
    dt_bias: B::GlobalGpuBuffer,
    norm_weight: B::GlobalGpuBuffer,
    signs: B::GlobalGpuBuffer,
}

#[derive(Default)]
struct Outputs {
    o: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    beta: Vec<f32>,
    decay: Vec<f32>,
    codes: Vec<i8>,
    scales: Vec<f32>,
}

struct Result {
    outputs: Outputs,
    conv: Vec<f32>,
    ssm: Vec<f32>,
}

impl<B: Backend> Fixture<B> {
    fn new(max_rows: usize) -> Self {
        let context = create_context::<B>();
        let verifier = <<B::Kernels as Kernels>::DeltaNetTreeVerify as DeltaNetTreeVerify>::new(
            &context,
            &TreeVerifyNewArguments {
                data_type: DataType::BF16,
                num_k_heads: K_HEADS as u32,
                num_v_heads: V_HEADS as u32,
                head_v_dim: DIM as u32,
                has_conv_bias: HAS_BIAS,
                act_type: ACT,
                output_hadamard_size: HADAMARD_SIZE,
            },
        )
        .unwrap();
        let state_advance = <B::Kernels as Kernels>::StateAdvanceKernel::new(
            &context,
            DataType::BF16,
            DIM as u32,
            V_HEADS as u32,
            K_HEADS as u32,
        )
        .unwrap();
        let buffer = |values: Vec<f32>| create_buffer_with_data::<B, f32>(&context, &values);
        Self {
            conv_weight: buffer(wave(CONV_DIM * CONV_KERNEL_SIZE as usize, 0.37, 0.5, 0.05)),
            bias: buffer(wave(CONV_DIM, 0.11, 0.3, 0.02)),
            a_log: buffer(wave(V_HEADS, 0.9, 0.5, -0.2)),
            dt_bias: buffer(wave(V_HEADS, 1.3, 0.4, 0.1)),
            norm_weight: buffer(wave(DIM, 0.05, 0.2, 1.0)),
            signs: create_buffer_with_data::<B, i32>(
                &context,
                &(0..VALUE_DIM as i32).map(|i| 1 - 2 * (i % 3 % 2)).collect::<Vec<_>>(),
            ),
            in_proj: wave(max_rows * PROJ_DIM, 0.031, 1.5, -0.1),
            context,
            verifier,
            state_advance,
        }
    }

    fn initial_conv(&self) -> B::GlobalGpuBuffer {
        create_buffer_with_data::<B, f32>(&self.context, &wave(CONV_DIM * CONV_STATE_TAPS as usize, 0.29, 0.8, 0.1))
    }

    fn initial_ssm(&self) -> B::GlobalGpuBuffer {
        create_buffer_with_data::<B, f32>(&self.context, &wave(VALUE_DIM * DIM, 0.007, 0.05, -0.01))
    }

    fn geometry(&self) -> ChainGeometry {
        ChainGeometry {
            data_type: DataType::BF16,
            key_dim: KEY_DIM as u32,
            value_dim: VALUE_DIM as u32,
            num_heads: V_HEADS as u32,
            total_proj_dim: PROJ_DIM as u32,
            conv_dim: CONV_DIM as u32,
        }
    }

    fn rows_buffer(
        &self,
        n: usize,
    ) -> B::GlobalGpuBuffer {
        create_buffer_with_data::<B, bf16>(&self.context, &self.in_proj[..n * PROJ_DIM])
    }

    fn read_outputs(
        &self,
        o: &B::GlobalGpuBuffer,
        k: &B::GlobalGpuBuffer,
        v: &B::GlobalGpuBuffer,
        beta: &B::GlobalGpuBuffer,
        decay: &B::GlobalGpuBuffer,
        codes: &B::GlobalGpuBuffer,
        scales: &B::GlobalGpuBuffer,
    ) -> Outputs {
        let writes = <<B::Kernels as Kernels>::DeltaNetTreeVerify as DeltaNetTreeVerify>::writes_out_input();
        Outputs {
            o: to_f32(buffer_to_vec::<B, bf16>(&self.context, o)),
            k: to_f32(buffer_to_vec::<B, bf16>(&self.context, k)),
            v: to_f32(buffer_to_vec::<B, bf16>(&self.context, v)),
            beta: buffer_to_vec::<B, f32>(&self.context, beta),
            decay: buffer_to_vec::<B, f32>(&self.context, decay),
            codes: if writes {
                buffer_to_vec::<B, i8>(&self.context, codes)
            } else {
                Vec::new()
            },
            scales: if writes {
                buffer_to_vec::<B, f32>(&self.context, scales)
            } else {
                Vec::new()
            },
        }
    }

    /// Chunked chain verify of `n` rows, then (optionally) an accept of rows `0..=accept`.
    fn chain(
        &self,
        n: usize,
        accept: Option<usize>,
    ) -> Result {
        let in_proj = self.rows_buffer(n);
        let (mut conv, mut ssm) = (self.initial_conv(), self.initial_ssm());
        let (mut spare_conv, mut spare_ssm) = (
            create_buffer::<B, f32>(&self.context, CONV_DIM * CONV_STATE_TAPS as usize),
            create_buffer::<B, f32>(&self.context, VALUE_DIM * DIM),
        );
        let [mut o, mut k, mut v] =
            [VALUE_DIM, KEY_DIM, VALUE_DIM].map(|width| create_buffer::<B, bf16>(&self.context, n * width));
        let [mut beta, mut decay] = [(); 2].map(|()| create_buffer::<B, f32>(&self.context, n * V_HEADS));
        let mut codes = create_buffer::<B, i8>(&self.context, n * VALUE_DIM);
        let mut scales = create_buffer::<B, f32>(&self.context, n * V_HEADS);

        let mut cmd = self.context.create_command_buffer(None, None).unwrap();
        encode_chain_chunks::<B, _>(
            &self.verifier,
            &self.state_advance,
            self.geometry(),
            n as u32,
            &in_proj,
            &self.conv_weight,
            Some(&self.bias),
            &self.a_log,
            &self.dt_bias,
            &self.norm_weight,
            Some(&self.signs),
            1e-6,
            1.0,
            ChainStates {
                committed_conv: &mut conv,
                committed_ssm: &mut ssm,
                spare_conv: &mut spare_conv,
                spare_ssm: &mut spare_ssm,
            },
            &mut k,
            &mut v,
            &mut decay,
            &mut beta,
            &mut o,
            Some(&mut codes),
            Some(&mut scales),
            &mut cmd,
        )
        .unwrap();
        if let Some(accept) = accept {
            let indices: Vec<u32> = (0..=accept as u32).collect();
            encode_chain_accept::<B>(
                &self.state_advance,
                self.geometry(),
                &in_proj,
                &k,
                &v,
                &decay,
                &beta,
                &indices,
                last_chunk_start(n as u32),
                ChainStates {
                    committed_conv: &mut conv,
                    committed_ssm: &mut ssm,
                    spare_conv: &mut spare_conv,
                    spare_ssm: &mut spare_ssm,
                },
                &mut cmd,
            )
            .unwrap();
        }
        submit_command_buffer(cmd);
        Result {
            outputs: self.read_outputs(&o, &k, &v, &beta, &decay, &codes, &scales),
            conv: buffer_to_vec::<B, f32>(&self.context, &conv),
            ssm: buffer_to_vec::<B, f32>(&self.context, &ssm),
        }
    }

    /// Consecutive independent verifies of up to 16 rows, each followed by a full StateAdvance of its rows.
    fn separate(
        &self,
        n: usize,
    ) -> Result {
        let (mut conv, mut ssm) = (self.initial_conv(), self.initial_ssm());
        let mut all = Outputs::default();
        let mut start = 0;
        while start < n {
            let end = (start + GDN_MAX_TREE_SIZE as usize).min(n);
            let rows = end - start;
            let in_proj =
                create_buffer_with_data::<B, bf16>(&self.context, &self.in_proj[start * PROJ_DIM..end * PROJ_DIM]);
            let nodes: Vec<TrieNode> = (0..rows as u32)
                .map(|row| TrieNode {
                    trie_start: row,
                    trie_end: rows as u32 - 1,
                    height: row,
                    parent: row as i32 - 1,
                })
                .collect();
            let trie = create_buffer_with_data::<B, u32>(&self.context, bytemuck::cast_slice(&nodes));
            let [mut o, mut k, mut v] =
                [VALUE_DIM, KEY_DIM, VALUE_DIM].map(|width| create_buffer::<B, bf16>(&self.context, rows * width));
            let [mut beta, mut decay] = [(); 2].map(|()| create_buffer::<B, f32>(&self.context, rows * V_HEADS));
            let mut codes = create_buffer::<B, i8>(&self.context, rows * VALUE_DIM);
            let mut scales = create_buffer::<B, f32>(&self.context, rows * V_HEADS);
            let indices = create_buffer_with_data::<B, u32>(&self.context, &(0..rows as u32).collect::<Vec<_>>());
            let mut cmd = self.context.create_command_buffer(None, None).unwrap();
            self.verifier.encode_into(
                &in_proj,
                &self.conv_weight,
                Some(&self.bias),
                &conv,
                &self.a_log,
                &self.dt_bias,
                &trie,
                &ssm,
                &self.norm_weight,
                &mut o,
                &mut k,
                &mut v,
                &mut beta,
                &mut decay,
                Some(&mut codes),
                Some(&mut scales),
                Some(&self.signs),
                1e-6,
                1.0,
                rows as u32,
                &mut cmd,
            );
            self.state_advance.encode(
                &k,
                &v,
                &decay,
                &beta,
                &indices,
                &mut ssm,
                &in_proj,
                &mut conv,
                rows as u32,
                PROJ_DIM as u32,
                CONV_DIM as u32,
                &mut cmd,
            );
            submit_command_buffer(cmd);
            let chunk = self.read_outputs(&o, &k, &v, &beta, &decay, &codes, &scales);
            all.o.extend(chunk.o);
            all.k.extend(chunk.k);
            all.v.extend(chunk.v);
            all.beta.extend(chunk.beta);
            all.decay.extend(chunk.decay);
            all.codes.extend(chunk.codes);
            all.scales.extend(chunk.scales);
            start = end;
        }
        Result {
            outputs: all,
            conv: buffer_to_vec::<B, f32>(&self.context, &conv),
            ssm: buffer_to_vec::<B, f32>(&self.context, &ssm),
        }
    }

    /// Token-by-token decode of the first `tokens` rows.
    fn sequential(
        &self,
        tokens: usize,
    ) -> Result {
        let mut in_proj = self.rows_buffer(tokens);
        let (mut conv, mut ssm) = (self.initial_conv(), self.initial_ssm());
        let mut flat = create_buffer::<B, bf16>(&self.context, tokens * VALUE_DIM);
        let conv_update =
            <B::Kernels as Kernels>::DeltaNetConvUpdateKernel::new(&self.context, DataType::BF16, HAS_BIAS).unwrap();
        let update =
            <B::Kernels as Kernels>::DeltaNetUpdateKernel::new(&self.context, DataType::BF16, DIM as u32, ACT).unwrap();
        let [projection_bytes, value_bytes] = [PROJ_DIM, VALUE_DIM].map(|dim| dim * size_of::<bf16>());
        let mut cmd = self.context.create_command_buffer(None, None).unwrap();
        for token in 0..tokens {
            let mut row = (&mut in_proj).subrange_mut(token * projection_bytes..(token + 1) * projection_bytes);
            conv_update.encode(
                &self.conv_weight,
                Some(&self.bias),
                row.reborrow(),
                &mut conv,
                CONV_KERNEL_SIZE,
                CONV_DIM as u32,
                CONV_STATE_TAPS,
                &mut cmd,
            );
            update.encode(
                row.as_ref(),
                &self.a_log,
                &self.dt_bias,
                &self.norm_weight,
                &mut ssm,
                (&mut flat).subrange_mut(token * value_bytes..(token + 1) * value_bytes),
                V_HEADS as u32,
                K_HEADS as u32,
                DIM as u32,
                KEY_DIM as u32,
                VALUE_DIM as u32,
                1e-6,
                1.0,
                &mut cmd,
            );
        }
        submit_command_buffer(cmd);
        Result {
            outputs: Outputs {
                o: to_f32(buffer_to_vec::<B, bf16>(&self.context, &flat)),
                ..Outputs::default()
            },
            conv: buffer_to_vec::<B, f32>(&self.context, &conv),
            ssm: buffer_to_vec::<B, f32>(&self.context, &ssm),
        }
    }
}

fn accept_cases(n: usize) -> Vec<usize> {
    // `boundary - 1` and `boundary` straddle the spare/committed switch at the last chunk's first row.
    let boundary = (n - 1) / 16 * 16;
    let mut cases: Vec<usize> = [0, 1, 15, 16, 17, boundary.saturating_sub(1), boundary, n.saturating_sub(2), n - 1]
        .into_iter()
        .filter(|&a| a < n)
        .collect();
    cases.sort_unstable();
    cases.dedup();
    cases
}

fn check_chain<B: Backend>(n: usize) {
    let fixture = Fixture::<B>::new(n);
    let name = B::NAME;

    let chain = fixture.chain(n, None);
    let separate = fixture.separate(n);
    let (a, b) = (&chain.outputs, &separate.outputs);
    for (label, x, y) in [
        ("o", &a.o, &b.o),
        ("k", &a.k, &b.k),
        ("v", &a.v, &b.v),
        ("beta", &a.beta, &b.beta),
        ("decay", &a.decay, &b.decay),
        ("scales", &a.scales, &b.scales),
    ] {
        assert_eq_float(y, x, 1e-6, &format!("{name} chain n={n} {label} vs. separate 16-row verifies"));
    }
    assert_eq!(a.codes, b.codes, "{name} chain n={n} codes vs. separate 16-row verifies");

    let sequential = fixture.sequential(n);
    // The verifier and sequential update round at different points.
    assert_parity(&format!("{name} chain n={n} vs. sequential decode"), &sequential.outputs.o, &a.o, 1.5e-2, 1.6e-2);

    for accept in accept_cases(n) {
        let accepted = fixture.chain(n, Some(accept));
        let reference = fixture.sequential(accept + 1);
        let label = format!("{name} chain n={n} accept={accept}");
        assert_parity(&format!("{label} ssm"), &reference.ssm, &accepted.ssm, 1.5e-2, 1.6e-2);
        assert_eq_float(&reference.conv, &accepted.conv, 1e-6, &format!("{label} conv"));
        if accept == n - 1 {
            assert_eq_float(&separate.ssm, &accepted.ssm, 1e-6, &format!("{label} ssm vs. separate"));
            assert_eq_float(&separate.conv, &accepted.conv, 1e-6, &format!("{label} conv vs. separate"));
        }
    }
}

#[uzu_test]
fn test_chain_verify() {
    for n in [17usize, 40, 64, GDN_MAX_CHAIN_SIZE as usize] {
        for_each_non_cpu_backend!(|B| {
            check_chain::<B>(n);
        });
    }
}
