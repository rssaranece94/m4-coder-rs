use std::ops::Range;

use futures::executor::block_on;
use half::bf16;
use num_traits::Float;
use rand::{RngExt, SeedableRng, rngs::SmallRng};
use rstest::rstest;
use uzu_engine_macros::uzu_test;

use crate::{
    backends::{
        common::{
            Backend, CommandBufferEncoding, Context, Kernels,
            gpu_types::microfloat::MicrofloatFormat,
            kernel::matmul::{
                MatmulA, MatmulArguments, MatmulB, MatmulDOps, MatmulGather, MatmulKernel, MatmulOutput, MicrofloatB,
            },
        },
        cpu::Cpu,
    },
    config::weight_matrix::{
        AnyWeightMatrixSpec, Layout,
        microfloat_spec::{MicrofloatScaleMode, MicrofloatSpec},
    },
    data_type::{DataType, DataTypeRepr},
    encodable_block::{linear::Linear, weight_matrix::WeightMatrix},
    safetensors::ParameterLoader,
    tests::{
        assert::assert_parity,
        helpers::{
            buffer_readback, buffer_to_vec, create_buffer, create_buffer_with_data, create_context, for_each_backend,
            for_each_non_cpu_backend, submit_command_buffer,
        },
    },
};

fn fp4_decode(nibble: u8) -> f32 {
    const TABLE: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let mag = TABLE[usize::from(nibble & 7)];
    if nibble & 8 != 0 {
        -mag
    } else {
        mag
    }
}

fn e4m3_decode(bits: u8) -> f32 {
    let exp = (bits >> 3) & 0x0F;
    let man = bits & 0x07;
    let val = match (exp, man) {
        (0, m) => f32::from(m) / 512.0,
        (15, 7) => f32::NAN,
        (e, m) => f32::from(8 + m) * 2.0f32.powi(i32::from(e) - 10),
    };
    if bits & 0x80 != 0 {
        -val
    } else {
        val
    }
}

fn e8m0_decode(bits: u8) -> f32 {
    if bits == 0xFF {
        f32::NAN
    } else {
        f32::from_bits(u32::from(bits) << 23)
    }
}

fn group_size_for(format: MicrofloatFormat) -> u32 {
    match format {
        MicrofloatFormat::Nvfp4 => 16,
        MicrofloatFormat::Mxfp4 | MicrofloatFormat::Mxfp8 => 32,
    }
}

struct MicrofloatInput<AT: DataTypeRepr + Float, BT: DataTypeRepr + Float> {
    format: MicrofloatFormat,
    m: u32,
    n: u32,
    k: u32,
    group_size: u32,
    codes: Vec<u8>,
    scales: Vec<u8>,
    global_scale: Option<f32>,
    a: Vec<AT>,
    ab_scale: f32,
    output_bias: Option<Vec<BT>>,
    rht_factors: Option<Vec<i32>>,
    soft_cap: Option<f32>,
    gather: Option<(Vec<u32>, Range<u32>)>,
}

impl<AT: DataTypeRepr + Float, BT: DataTypeRepr + Float> MicrofloatInput<AT, BT> {
    fn new(
        format: MicrofloatFormat,
        m: u32,
        n: u32,
        k: u32,
        seed: u64,
    ) -> Self {
        Self::new_with_rows(format, m, n, k, n, None, seed)
    }

    fn new_with_rows(
        format: MicrofloatFormat,
        m: u32,
        n: u32,
        k: u32,
        weight_rows: u32,
        gather: Option<(Vec<u32>, Range<u32>)>,
        seed: u64,
    ) -> Self {
        let mut rng = SmallRng::seed_from_u64(seed);
        let group_size = group_size_for(format);
        assert_eq!(k % group_size, 0);
        let row_bytes = match format {
            MicrofloatFormat::Nvfp4 | MicrofloatFormat::Mxfp4 => k / 2,
            MicrofloatFormat::Mxfp8 => k,
        };
        let codes: Vec<u8> = match format {
            MicrofloatFormat::Nvfp4 | MicrofloatFormat::Mxfp4 => {
                (0..weight_rows * row_bytes).map(|_| rng.random()).collect()
            },
            MicrofloatFormat::Mxfp8 => (0..weight_rows * row_bytes)
                .map(|_| {
                    let sign = u8::from(rng.random::<bool>()) << 7;
                    let mag: u8 = rng.random_range(0..=95);
                    sign | mag
                })
                .collect(),
        };
        let scale_count = (weight_rows * (k / group_size)) as usize;
        let scales: Vec<u8> = match format {
            MicrofloatFormat::Nvfp4 => (0..scale_count)
                .map(|_| {
                    let sign = u8::from(rng.random::<bool>()) << 7;
                    let exp = rng.random_range(3u8..=9u8);
                    let man = rng.random_range(0u8..8u8);
                    sign | (exp << 3) | man
                })
                .collect(),
            MicrofloatFormat::Mxfp4 | MicrofloatFormat::Mxfp8 => {
                (0..scale_count).map(|_| rng.random_range(120u8..=127u8)).collect()
            },
        };
        let global_scale = (format == MicrofloatFormat::Nvfp4).then_some(0.05);
        let a: Vec<AT> = (0..m * k).map(|_| AT::from(rng.random_range(-1.0f32..1.0f32)).unwrap()).collect();
        Self {
            format,
            m,
            n,
            k,
            group_size,
            codes,
            scales,
            global_scale,
            a,
            ab_scale: 1.0,
            output_bias: None,
            rht_factors: None,
            soft_cap: None,
            gather,
        }
    }

    fn with_d_ops(
        mut self,
        ab_scale: f32,
        with_bias: bool,
        with_rht: bool,
        soft_cap: Option<f32>,
        seed: u64,
    ) -> Self {
        let mut rng = SmallRng::seed_from_u64(seed);
        self.ab_scale = ab_scale;
        if with_bias {
            self.output_bias =
                Some((0..self.n).map(|_| BT::from(rng.random_range(-0.5f32..0.5f32)).unwrap()).collect());
        }
        if with_rht {
            self.rht_factors = Some(
                (0..self.n)
                    .map(|_| {
                        if rng.random::<bool>() {
                            1
                        } else {
                            -1
                        }
                    })
                    .collect(),
            );
        }
        self.soft_cap = soft_cap;
        self
    }

    fn scalar_reference<DT: DataTypeRepr + Float>(&self) -> Vec<DT> {
        let m = self.m as usize;
        let n = self.n as usize;
        let k = self.k as usize;
        let gs = self.group_size as usize;
        let row_bytes = match self.format {
            MicrofloatFormat::Nvfp4 | MicrofloatFormat::Mxfp4 => k / 2,
            MicrofloatFormat::Mxfp8 => k,
        };
        let scale_cols = k / gs;
        let mut out = vec![DT::zeroed(); m * n];
        for row in 0..m {
            for col in 0..n {
                let b_row = if let Some((indices, range)) = &self.gather {
                    let g = indices[row * n + col];
                    if g < range.start || g >= range.end {
                        continue;
                    }
                    (g - range.start) as usize
                } else {
                    col
                };
                let mut acc = 0.0f32;
                for inner in 0..k {
                    let a_val = self.a[row * k + inner].to_f32().unwrap();
                    let s_byte = self.scales[b_row * scale_cols + inner / gs];
                    let w_val = match self.format {
                        MicrofloatFormat::Nvfp4 => {
                            let b = self.codes[b_row * row_bytes + inner / 2];
                            let nib = if inner % 2 == 0 {
                                b & 0x0F
                            } else {
                                b >> 4
                            };
                            fp4_decode(nib) * e4m3_decode(s_byte)
                        },
                        MicrofloatFormat::Mxfp4 => {
                            let b = self.codes[b_row * row_bytes + inner / 2];
                            let nib = if inner % 2 == 0 {
                                b & 0x0F
                            } else {
                                b >> 4
                            };
                            fp4_decode(nib) * e8m0_decode(s_byte)
                        },
                        MicrofloatFormat::Mxfp8 => {
                            let b = self.codes[b_row * row_bytes + inner];
                            e4m3_decode(b) * e8m0_decode(s_byte)
                        },
                    };
                    acc += a_val * w_val;
                }
                if let Some(g) = self.global_scale {
                    acc *= g;
                }
                acc *= self.ab_scale;
                if self.rht_factors.is_none()
                    && let Some(bias) = &self.output_bias
                {
                    acc += bias[col].to_f32().unwrap();
                }
                if let Some(cap) = self.soft_cap {
                    acc = cap * (acc / cap).tanh();
                }
                out[row * n + col] = DT::from(acc).unwrap();
            }
            if let Some(factors) = &self.rht_factors {
                let row_slice = &mut out[row * n..(row + 1) * n];
                let block = 32usize;
                let inv_sqrt = 1.0f32 / (block as f32).sqrt();
                for base in (0..n).step_by(block) {
                    let mut buf: Vec<f32> = row_slice[base..base + block].iter().map(|x| x.to_f32().unwrap()).collect();
                    let mut stride = 1;
                    while stride < block {
                        for i in (0..block).step_by(stride * 2) {
                            for j in 0..stride {
                                let u = buf[i + j];
                                let v = buf[i + j + stride];
                                buf[i + j] = u + v;
                                buf[i + j + stride] = u - v;
                            }
                        }
                        stride *= 2;
                    }
                    for i in 0..block {
                        let mut val = buf[i] * inv_sqrt * (factors[base + i] as f32);
                        if let Some(bias) = &self.output_bias {
                            val += bias[base + i].to_f32().unwrap();
                        }
                        row_slice[base + i] = DT::from(val).unwrap();
                    }
                }
            }
        }
        out
    }
}

fn run_microfloat_kernel<B: Backend, AT: DataTypeRepr + Float, BT: DataTypeRepr + Float, DT: DataTypeRepr + Float>(
    context: &B::Context,
    input: &MicrofloatInput<AT, BT>,
) -> Vec<DT> {
    let codes = create_buffer_with_data::<B, u8>(context, &input.codes);
    let scales = create_buffer_with_data::<B, u8>(context, &input.scales);
    let global_scale = input.global_scale.map(|g| create_buffer_with_data::<B, f32>(context, &[g]));
    let a = create_buffer_with_data::<B, AT>(context, &input.a);
    let bias = input.output_bias.as_ref().map(|b| create_buffer_with_data::<B, BT>(context, b));
    let rht_factors = input.rht_factors.as_ref().map(|r| create_buffer_with_data::<B, i32>(context, r));
    let gather_buf = input.gather.as_ref().map(|(idx, _)| create_buffer_with_data::<B, u32>(context, idx));
    let mut output = create_buffer::<B, DT>(context, (input.m * input.n) as usize);

    let mut kernel = <<B as Backend>::Kernels as Kernels>::MatmulKernel::new(
        context,
        BT::data_type(),
        AT::data_type(),
        DT::data_type(),
    )
    .expect("MatmulKernel::new");

    let mut cb = context.create_command_buffer(None, None).expect("command buffer");
    let gather = input.gather.as_ref().zip(gather_buf.as_ref()).map(|((_, range), buf)| MatmulGather {
        indices: buf,
        first_row: range.start,
        row_count: range.end - range.start,
        shared: false,
    });
    kernel
        .encode(
            MatmulArguments {
                a: MatmulA::full_precision(&a),
                b: MatmulB::Microfloat(MicrofloatB {
                    codes: &codes,
                    scales: &scales,
                    global_scale: global_scale.as_ref(),
                    format: input.format,
                    group_size: input.group_size,
                    weights_layout: Default::default(),
                }),
                b_leading_dimension: None,
                b_transpose: true,
                output: MatmulOutput::new(
                    &mut output,
                    MatmulDOps {
                        ab_scale: input.ab_scale,
                        bias: bias.as_ref(),
                        rht_factors: rht_factors.as_ref(),
                        soft_cap: input.soft_cap,
                    },
                ),
                gather,
                m: input.m,
                n: input.n,
                k: input.k,
            },
            &mut cb,
        )
        .expect("MatmulKernel::encode");
    submit_command_buffer(cb);
    let readback = buffer_readback::<B>(context, &output);
    buffer_to_vec::<B, DT>(context, &readback)
}

fn microfloat_tolerance(
    dt: DataType,
    k: u32,
) -> (f64, f64) {
    match dt {
        DataType::BF16 => (2e-2, 0.1 + f64::from(k) * 1e-4),
        DataType::F32 => (1e-4, 1e-4),
        _ => unreachable!(),
    }
}

#[rstest]
#[test_attr(uzu_test)]
fn microfloat_matmul_bf16(
    #[values(MicrofloatFormat::Nvfp4, MicrofloatFormat::Mxfp4, MicrofloatFormat::Mxfp8)] format: MicrofloatFormat,
    #[values(1, 2, 4, 8, 16, 40)] m: u32,
    #[values((256, 64), (1024, 128))] k_n: (u32, u32),
) {
    let (k, n) = k_n;
    let seed = ((format as u64 + 1) << 32) ^ (u64::from(m) << 16) ^ u64::from(k) ^ u64::from(n);
    let input = MicrofloatInput::<bf16, bf16>::new(format, m, n, k, seed);
    let cpu_ctx = create_context::<Cpu>();
    let cpu_actual = run_microfloat_kernel::<Cpu, bf16, bf16, bf16>(&cpu_ctx, &input);
    let scalar_ref = input.scalar_reference::<bf16>();
    assert_parity(&format!("cpu {format} m={m} k={k} n={n}"), &scalar_ref, &cpu_actual, 1e-3, 1e-3);

    for_each_non_cpu_backend!(|B| {
        let context = create_context::<B>();
        let actual = run_microfloat_kernel::<B, bf16, bf16, bf16>(&context, &input);
        let (rel_tol, abs_tol) = microfloat_tolerance(DataType::BF16, k);
        let label = format!("{} {format} m={m} k={k} n={n}", std::any::type_name::<B>());
        assert_parity(&label, &cpu_actual, &actual, rel_tol, abs_tol);
    });
}

#[rstest]
#[test_attr(uzu_test)]
fn microfloat_matmul_f32_and_mixed(
    #[values(MicrofloatFormat::Nvfp4, MicrofloatFormat::Mxfp4, MicrofloatFormat::Mxfp8)] format: MicrofloatFormat,
    #[values(1, 4, 16)] m: u32,
) {
    let (k, n) = (256, 64);
    let seed = 0xF320_0000 ^ (u64::from(m) << 8) ^ (format as u64);
    let mut input_f32 = MicrofloatInput::<f32, f32>::new(format, m, n, k, seed);
    if matches!(format, MicrofloatFormat::Mxfp4 | MicrofloatFormat::Mxfp8) {
        // Exercise E8M0 exponents smaller than binary16 range (2^-27) to ensure E8M0 stays in float.
        for (i, s) in input_f32.scales.iter_mut().enumerate() {
            if i % 5 == 0 {
                *s = 100;
            }
        }
    }
    let cpu_ctx = create_context::<Cpu>();
    let cpu_f32 = run_microfloat_kernel::<Cpu, f32, f32, f32>(&cpu_ctx, &input_f32);
    let scalar_f32 = input_f32.scalar_reference::<f32>();
    assert_parity(&format!("cpu f32 {format} m={m}"), &scalar_f32, &cpu_f32, 1e-5, 1e-5);

    let input_mixed = MicrofloatInput::<bf16, f32>::new(format, m, n, k, seed + 1);
    let cpu_mixed = run_microfloat_kernel::<Cpu, bf16, f32, f32>(&cpu_ctx, &input_mixed);

    for_each_non_cpu_backend!(|B| {
        let context = create_context::<B>();
        let actual_f32 = run_microfloat_kernel::<B, f32, f32, f32>(&context, &input_f32);
        let (rel_tol, abs_tol) = microfloat_tolerance(DataType::F32, k);
        assert_parity(
            &format!("{} f32 {format} m={m}", std::any::type_name::<B>()),
            &cpu_f32,
            &actual_f32,
            rel_tol,
            abs_tol,
        );

        let actual_mixed = run_microfloat_kernel::<B, bf16, f32, f32>(&context, &input_mixed);
        assert_parity(
            &format!("{} bf16->f32 {format} m={m}", std::any::type_name::<B>()),
            &cpu_mixed,
            &actual_mixed,
            rel_tol,
            abs_tol,
        );
    });
}

#[rstest]
#[test_attr(uzu_test)]
fn microfloat_matmul_d_ops_and_tails(
    #[values(MicrofloatFormat::Nvfp4, MicrofloatFormat::Mxfp4, MicrofloatFormat::Mxfp8)] format: MicrofloatFormat,
    #[values(4, 16)] m: u32,
) {
    let cpu_ctx = create_context::<Cpu>();

    // SCALE + BIAS + SOFT_CAP on unaligned N=37 and K=256.
    let dops_input = MicrofloatInput::<bf16, bf16>::new(format, m, 37, 256, 0xD095_0001).with_d_ops(
        0.35,
        true,
        false,
        Some(2.5),
        42,
    );
    let cpu_dops = run_microfloat_kernel::<Cpu, bf16, bf16, bf16>(&cpu_ctx, &dops_input);

    // SCALE + BIAS + RHT on N=64, K=256.
    let rht_input =
        MicrofloatInput::<bf16, bf16>::new(format, m, 64, 256, 0xD095_0002).with_d_ops(0.5, true, true, None, 43);
    let cpu_rht = run_microfloat_kernel::<Cpu, bf16, bf16, bf16>(&cpu_ctx, &rht_input);

    // Scalar tail fallback (K=48 for Nvfp4, K=32 with odd N=37 for all).
    let tail_k = if format == MicrofloatFormat::Nvfp4 {
        48
    } else {
        32
    };
    let tail_input = MicrofloatInput::<f32, f32>::new(format, m, 37, tail_k, 0xD095_0003);
    let cpu_tail = run_microfloat_kernel::<Cpu, f32, f32, f32>(&cpu_ctx, &tail_input);

    for_each_non_cpu_backend!(|B| {
        let context = create_context::<B>();
        let (rel_bf16, abs_bf16) = microfloat_tolerance(DataType::BF16, 256);

        let actual_dops = run_microfloat_kernel::<B, bf16, bf16, bf16>(&context, &dops_input);
        assert_parity(
            &format!("{} dops {format} m={m}", std::any::type_name::<B>()),
            &cpu_dops,
            &actual_dops,
            rel_bf16,
            abs_bf16,
        );

        let actual_rht = run_microfloat_kernel::<B, bf16, bf16, bf16>(&context, &rht_input);
        assert_parity(
            &format!("{} rht {format} m={m}", std::any::type_name::<B>()),
            &cpu_rht,
            &actual_rht,
            rel_bf16,
            abs_bf16,
        );

        let actual_tail = run_microfloat_kernel::<B, f32, f32, f32>(&context, &tail_input);
        assert_parity(
            &format!("{} tail {format} m={m}", std::any::type_name::<B>()),
            &cpu_tail,
            &actual_tail,
            1e-4,
            1e-4,
        );
    });
}

#[rstest]
#[test_attr(uzu_test)]
fn microfloat_matmul_gather(
    #[values(MicrofloatFormat::Nvfp4, MicrofloatFormat::Mxfp4, MicrofloatFormat::Mxfp8)] format: MicrofloatFormat
) {
    let (m, n, k) = (4u32, 37u32, 256u32);
    let first_row = 12u32;
    let row_count = 40u32;
    let mut rng = SmallRng::seed_from_u64(0x6A74_0000 ^ (format as u64));
    let indices: Vec<u32> = (0..m * n).map(|_| rng.random_range(first_row..first_row + row_count)).collect();
    let input = MicrofloatInput::<bf16, bf16>::new_with_rows(
        format,
        m,
        n,
        k,
        row_count,
        Some((indices, first_row..first_row + row_count)),
        0x6A74_1000 ^ (format as u64),
    );
    let cpu_ctx = create_context::<Cpu>();
    let cpu_actual = run_microfloat_kernel::<Cpu, bf16, bf16, bf16>(&cpu_ctx, &input);
    let scalar_ref = input.scalar_reference::<bf16>();
    assert_parity(&format!("cpu gather {format}"), &scalar_ref, &cpu_actual, 1e-3, 1e-3);

    for_each_non_cpu_backend!(|B| {
        let context = create_context::<B>();
        let actual = run_microfloat_kernel::<B, bf16, bf16, bf16>(&context, &input);
        let (rel_tol, abs_tol) = microfloat_tolerance(DataType::BF16, k);
        assert_parity(
            &format!("{} gather {format}", std::any::type_name::<B>()),
            &cpu_actual,
            &actual,
            rel_tol,
            abs_tol,
        );
    });
}

#[rstest]
#[test_attr(uzu_test)]
fn microfloat_weight_matrix_and_linear_load(
    #[values(MicrofloatFormat::Nvfp4, MicrofloatFormat::Mxfp4, MicrofloatFormat::Mxfp8)] format: MicrofloatFormat
) {
    let (m, n, k) = (4u32, 64u32, 256u32);
    let input = MicrofloatInput::<bf16, bf16>::new(format, m, n, k, 0x10AD_0000 ^ (format as u64))
        .with_d_ops(1.0, true, false, None, 0xB1A5);
    let expected = input.scalar_reference::<bf16>();

    let (scale_mode, bits, weight_dtype, scale_dtype) = match format {
        MicrofloatFormat::Nvfp4 => (MicrofloatScaleMode::Nvfp4, 4u32, DataType::U8, DataType::F8E4M3),
        MicrofloatFormat::Mxfp4 => (MicrofloatScaleMode::Mxfp4, 4u32, DataType::U8, DataType::U8),
        MicrofloatFormat::Mxfp8 => (MicrofloatScaleMode::Mxfp8, 8u32, DataType::F8E4M3, DataType::U8),
    };
    let spec = AnyWeightMatrixSpec::MicrofloatSpec(MicrofloatSpec {
        ty: Default::default(),
        bits,
        group_size: input.group_size,
        scale_mode,
        layout: Layout::OutputInput,
    });

    let mut data = Vec::new();
    let mut header = serde_json::json!({"__metadata__": {
        "weights.spec": serde_json::to_string(&spec).unwrap(),
    }});

    let w_start = data.len();
    data.extend_from_slice(&input.codes);
    let w_cols = match format {
        MicrofloatFormat::Nvfp4 | MicrofloatFormat::Mxfp4 => k / 2,
        MicrofloatFormat::Mxfp8 => k,
    };
    header["weights.weights"] = serde_json::json!({
        "dtype": weight_dtype,
        "shape": [n, w_cols],
        "data_offsets": [w_start, data.len()],
    });

    let s_start = data.len();
    data.extend_from_slice(&input.scales);
    header["weights.scales"] = serde_json::json!({
        "dtype": scale_dtype,
        "shape": [n, k / input.group_size],
        "data_offsets": [s_start, data.len()],
    });

    if let Some(gs) = input.global_scale {
        let gs_start = data.len();
        data.extend_from_slice(&gs.to_le_bytes());
        header["weights.global_scale"] = serde_json::json!({
            "dtype": DataType::F32,
            "shape": [1],
            "data_offsets": [gs_start, data.len()],
        });
    }

    let bias_start = data.len();
    data.extend_from_slice(bytemuck::cast_slice(input.output_bias.as_ref().unwrap()));
    header["biases"] = serde_json::json!({
        "dtype": DataType::BF16,
        "shape": [n],
        "data_offsets": [bias_start, data.len()],
    });

    let header_bytes = serde_json::to_vec(&header).unwrap();
    let file_bytes = [&(header_bytes.len() as u64).to_le_bytes()[..], &header_bytes, &data].concat();
    let path = std::env::temp_dir().join(format!("uzu-microfloat-{format}-{:016x}.safetensors", rand::random::<u64>()));
    std::fs::write(&path, file_bytes).unwrap();

    for_each_backend!(|B| {
        let context = create_context::<B>();
        let loader = block_on(ParameterLoader::<B>::new(&path, &context)).unwrap();
        let tree = loader.tree();

        // Direct WeightMatrix::load check.
        let wm = block_on(WeightMatrix::load(
            None,
            n,
            k,
            DataType::BF16,
            spec.clone(),
            Layout::OutputInput,
            &tree.subtree("weights"),
        ))
        .unwrap();
        assert_eq!(wm.matmul_b().microfloat_format(), Some(format));

        // Full dyn Linear::<B>::new + encode check (reuses the same safetensors tensors cleanly).
        let linear = block_on(<dyn Linear<B>>::new(k, n, DataType::BF16, true, &tree, &context)).unwrap();
        loader.assert_all_tensors_read().unwrap();

        let x_buf = create_buffer_with_data::<B, bf16>(&context, &input.a);
        let mut cb = context.create_command_buffer(None, None).unwrap();
        let x_scratch = cb.allocate_scratch_for_shape(&[m, k], DataType::BF16).unwrap();
        let out_scratch = linear
            .encode(
                {
                    // Copy input into scratch buffer for Linear::encode.
                    let mut tmp = x_scratch;
                    cb.encode_copy(&x_buf, &mut tmp);
                    tmp
                },
                m,
                &mut cb,
            )
            .unwrap();
        let out_gpu = create_buffer::<B, bf16>(&context, (m * n) as usize);
        let mut out_gpu_mut = out_gpu;
        cb.encode_copy(&out_scratch, &mut out_gpu_mut);
        submit_command_buffer(cb);

        let actual = buffer_to_vec::<B, bf16>(&context, &out_gpu_mut);
        let (rel_tol, abs_tol) = microfloat_tolerance(DataType::BF16, k);
        assert_parity(&format!("linear {} {format}", std::any::type_name::<B>()), &expected, &actual, rel_tol, abs_tol);
    });

    std::fs::remove_file(&path).unwrap();
}

/// Runs the kernel with an explicit gather list (or none) into an output pre-filled with `fill`.
fn run_microfloat_prefilled<B: Backend, DT: DataTypeRepr + Float>(
    context: &B::Context,
    input: &MicrofloatInput<bf16, bf16>,
    indices: Option<&[u32]>,
    shared: bool,
    fill: DT,
) -> Vec<DT> {
    let codes = create_buffer_with_data::<B, u8>(context, &input.codes);
    let scales = create_buffer_with_data::<B, u8>(context, &input.scales);
    let global_scale = input.global_scale.map(|g| create_buffer_with_data::<B, f32>(context, &[g]));
    let a = create_buffer_with_data::<B, bf16>(context, &input.a);
    let gather_buf = indices.map(|idx| create_buffer_with_data::<B, u32>(context, idx));
    let mut output = create_buffer_with_data::<B, DT>(context, &vec![fill; (input.m * input.n) as usize]);
    let mut kernel = <<B as Backend>::Kernels as Kernels>::MatmulKernel::new(
        context,
        DataType::BF16,
        DataType::BF16,
        DT::data_type(),
    )
    .expect("MatmulKernel::new");
    let mut cb = context.create_command_buffer(None, None).expect("command buffer");
    let gather = gather_buf.as_ref().map(|buf| MatmulGather {
        indices: buf,
        first_row: 0,
        row_count: input.n,
        shared,
    });
    kernel
        .encode(
            MatmulArguments {
                a: MatmulA::full_precision(&a),
                b: MatmulB::Microfloat(MicrofloatB {
                    codes: &codes,
                    scales: &scales,
                    global_scale: global_scale.as_ref(),
                    format: input.format,
                    group_size: input.group_size,
                    weights_layout: Default::default(),
                }),
                b_leading_dimension: None,
                b_transpose: true,
                output: MatmulOutput::new(&mut output, MatmulDOps::none()),
                gather,
                m: input.m,
                n: input.n,
                k: input.k,
            },
            &mut cb,
        )
        .expect("MatmulKernel::encode");
    submit_command_buffer(cb);
    let readback = buffer_readback::<B>(context, &output);
    buffer_to_vec::<B, DT>(context, &readback)
}

fn gathered_mixed_sentinels<B: Backend, DT: DataTypeRepr + Float>(
    context: &B::Context,
    format: MicrofloatFormat,
    fill: DT,
) {
    // n spans several threadgroups; whole 64-row blocks are gathered out so entire simdgroups skip their work.
    let (m, n, k) = (3u32, 300u32, 256u32);
    let input = MicrofloatInput::<bf16, bf16>::new(format, m, n, k, 0x5C12_0000 ^ (format as u64));
    // Reference: each batch row on its own (the gathered kernel always processes one input row per tile, so this is
    // the same accumulation order, including the half-dot path of bf16 NVFP4).
    let mut full = Vec::new();
    for b in 0..m as usize {
        let single = MicrofloatInput::<bf16, bf16> {
            format: input.format,
            m: 1,
            n: input.n,
            k: input.k,
            group_size: input.group_size,
            codes: input.codes.clone(),
            scales: input.scales.clone(),
            global_scale: input.global_scale,
            a: input.a[b * k as usize..(b + 1) * k as usize].to_vec(),
            ab_scale: 1.0,
            output_bias: None,
            rht_factors: None,
            soft_cap: None,
            gather: None,
        };
        full.extend(run_microfloat_prefilled::<B, DT>(context, &single, None, false, fill));
    }
    let mut rng = SmallRng::seed_from_u64(0x5C12_1000 ^ (format as u64));
    let mut indices = vec![0u32; (m * n) as usize];
    for b in 0..m {
        for r in 0..n {
            let pruned_block = (r / 64 + b) % 2 == 0;
            let pruned = pruned_block || rng.random_range(0..10) < 4;
            indices[(b * n + r) as usize] = if pruned {
                u32::MAX
            } else {
                r
            };
        }
    }
    let gathered = run_microfloat_prefilled::<B, DT>(context, &input, Some(&indices), false, fill);
    let (mut valid, mut untouched) = (0, 0);
    for (i, &idx) in indices.iter().enumerate() {
        if idx == u32::MAX {
            assert_eq!(
                gathered[i].to_f32().unwrap().to_bits(),
                fill.to_f32().unwrap().to_bits(),
                "sentinel {i} written"
            );
            untouched += 1;
        } else {
            assert_eq!(
                gathered[i].to_f32().unwrap().to_bits(),
                full[i].to_f32().unwrap().to_bits(),
                "valid position {i} differs from the non-gathered result"
            );
            valid += 1;
        }
    }
    assert!(valid > 100 && untouched > 100, "test needs both kinds of positions ({valid} valid, {untouched} pruned)");
}

#[rstest]
#[test_attr(uzu_test)]
fn microfloat_gather_mixed_sentinels_match_non_gathered_bitwise(
    #[values(MicrofloatFormat::Nvfp4, MicrofloatFormat::Mxfp4, MicrofloatFormat::Mxfp8)] format: MicrofloatFormat
) {
    for_each_non_cpu_backend!(|B| {
        let context = create_context::<B>();
        gathered_mixed_sentinels::<B, bf16>(&context, format, bf16::from_f32(-12345.0));
        gathered_mixed_sentinels::<B, f32>(&context, format, -12345.0f32);
    });
}

/// One positional list shared by all input rows must reproduce the NON-gathered GEMV at the same `m` bit for bit
/// (same input-row tile, same accumulation), and leave sentinel columns untouched for every input row.
fn shared_list_matches_non_gathered<B: Backend, DT: DataTypeRepr + Float>(
    context: &B::Context,
    format: MicrofloatFormat,
    m: u32,
    n: u32,
    k: u32,
    fill: DT,
) {
    let input = MicrofloatInput::<bf16, bf16>::new(
        format,
        m,
        n,
        k,
        0x5C13_0000 ^ (format as u64) ^ (u64::from(m) << 8) ^ (u64::from(n) << 20) ^ (u64::from(k) << 40),
    );
    let full = run_microfloat_prefilled::<B, DT>(context, &input, None, false, fill);
    let mut rng = SmallRng::seed_from_u64(0x5C13_1000 ^ (format as u64) ^ u64::from(m));
    let indices: Vec<u32> = (0..n)
        .map(|r| {
            // Whole 64-row blocks are pruned so entire simdgroups skip their work; the rest is a random mix.
            if (r / 64) % 2 == 0 || rng.random_range(0..10) < 4 {
                u32::MAX
            } else {
                r
            }
        })
        .collect();
    let shared = run_microfloat_prefilled::<B, DT>(context, &input, Some(&indices), true, fill);
    let (mut valid, mut untouched) = (0, 0);
    for b in 0..m as usize {
        for (r, &idx) in indices.iter().enumerate() {
            let i = b * n as usize + r;
            if idx == u32::MAX {
                assert_eq!(
                    shared[i].to_f32().unwrap().to_bits(),
                    fill.to_f32().unwrap().to_bits(),
                    "m={m} sentinel row {b} col {r} written"
                );
                untouched += 1;
            } else {
                assert_eq!(
                    shared[i].to_f32().unwrap().to_bits(),
                    full[i].to_f32().unwrap().to_bits(),
                    "m={m} row {b} col {r} differs from the non-gathered result"
                );
                valid += 1;
            }
        }
    }
    assert!(valid > 50 && untouched > 100, "m={m}: need both kinds of positions ({valid} valid, {untouched} pruned)");
}

#[rstest]
#[test_attr(uzu_test)]
fn microfloat_shared_gather_matches_non_gathered_bitwise(
    #[values(MicrofloatFormat::Nvfp4, MicrofloatFormat::Mxfp4, MicrofloatFormat::Mxfp8)] format: MicrofloatFormat,
    #[values(1, 2, 3, 4, 5, 6, 7, 8)] m: u32,
) {
    for_each_non_cpu_backend!(|B| {
        let context = create_context::<B>();
        shared_list_matches_non_gathered::<B, bf16>(&context, format, m, 300, 256, bf16::from_f32(-12345.0));
        shared_list_matches_non_gathered::<B, f32>(&context, format, m, 300, 256, -12345.0f32);
    });
}

/// Real heads have more than 8192 rows, which selects `rows_per_sg = 4` for bf16 I/O in the non-gathered GEMV (a
/// 300-row test selects 1). The shared-list kernel must mirror that choice.
#[rstest]
#[test_attr(uzu_test)]
fn microfloat_shared_gather_large_vocabulary_matches_non_gathered_bitwise(
    #[values(MicrofloatFormat::Nvfp4, MicrofloatFormat::Mxfp4, MicrofloatFormat::Mxfp8)] format: MicrofloatFormat,
    #[values(1, 2, 3, 4, 5, 6, 7, 8)] m: u32,
) {
    for_each_non_cpu_backend!(|B| {
        let context = create_context::<B>();
        shared_list_matches_non_gathered::<B, bf16>(&context, format, m, 12288, 256, bf16::from_f32(-12345.0));
        shared_list_matches_non_gathered::<B, f32>(&context, format, m, 12288, 256, -12345.0f32);
    });
}

/// NVFP4 with `k % 32 != 0` (k = 48) leaves the aligned fast path and runs the scalar per-element loop. (MXFP4 and
/// MXFP8 require `k % 32 == 0` and `VEC_ELEMS` is 32 / 16, so they always take the aligned path.)
#[rstest]
#[test_attr(uzu_test)]
fn microfloat_shared_gather_unaligned_k_scalar_path_matches_non_gathered_bitwise(
    #[values(1, 2, 3, 4, 5, 6, 7, 8)] m: u32
) {
    for_each_non_cpu_backend!(|B| {
        let context = create_context::<B>();
        shared_list_matches_non_gathered::<B, bf16>(&context, MicrofloatFormat::Nvfp4, m, 300, 48, bf16::from_f32(-12345.0));
        shared_list_matches_non_gathered::<B, f32>(&context, MicrofloatFormat::Nvfp4, m, 300, 48, -12345.0f32);
    });
}
