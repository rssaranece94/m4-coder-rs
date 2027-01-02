#![allow(dead_code)]

use half::{bf16, f16};
use num_traits::AsPrimitive;

use crate::{
    backends::{
        common::{
            Backend, BufferMut, BufferRef, CommandBufferEncoding,
            gpu_types::{
                kv_layout,
                qkv_norm::{QKVL2Op, QKVNormParams},
                rope::RoPEKind,
            },
            kernel::kv_page_layout::{KVQuantFormat, PagedAttentionConfig, QSA_BLOCK_TOKENS},
        },
        cpu::{
            Cpu,
            buffer::CpuBufferExt,
            command_buffer::CpuCommandBufferEncoding,
            context::CpuContext,
            error::CpuError,
            kernel::{activation_transform::hadamard_transform, attention::rope::apply_rope},
        },
    },
    utils::{
        dispatch_dtype::dispatch_dtype,
        pointers::{SendPtr, SendPtrMut},
    },
};

const SPARSE_V_EPS: f32 = 1e-4;
const Q8_MAX: f32 = 127.0;

fn buffer_ptr(view: impl BufferRef<Backend = Cpu>) -> SendPtr<u8> {
    let (buffer, range) = view.parts();
    SendPtr(buffer.cpu_address().as_ptr().cast::<u8>().cast_const().wrapping_add(range.start))
}

fn buffer_ptr_mut(view: impl BufferMut<Backend = Cpu>) -> SendPtrMut<u8> {
    let (buffer, range) = view.parts();
    SendPtrMut(buffer.cpu_address().as_ptr().cast::<u8>().wrapping_add(range.start))
}

#[inline]
fn rotation_sign(channel: usize) -> f32 {
    if (kv_layout::ROTATION_SIGN_BITS[channel / 32 % 8] >> (channel % 32)) & 1 != 0 {
        -1.0
    } else {
        1.0
    }
}

/// Encodes a positive float scale into OCP F8E4M3 (matching `float_to_e4m3_scale` in `paged_kv.metal`).
pub fn float_to_e4m3_scale(mut v: f32) -> u8 {
    if !(v > 0.0) {
        return 0;
    }
    v = v.min(448.0);
    if v < (1.0 / 64.0) {
        let m = (v * 512.0).round_ties_even() as u32;
        return m.clamp(1, 8) as u8;
    }
    let bits = v.to_bits();
    let mut exp = ((bits >> 23) & 0xFF) as i32 - 127 + 7;
    let man_bits = bits & 0x007F_FFFF;
    let round_bit = 1u32 << 19;
    let lsb = (man_bits >> 20) & 1;
    let mut man = (man_bits + round_bit - 1 + lsb) >> 20;
    if man >= 8 {
        man = 0;
        exp += 1;
    }
    if exp >= 15 {
        exp = 15;
        man = man.min(6);
    }
    ((exp << 3) | man as i32) as u8
}

/// Decodes OCP F8E4M3 to `f32` via binary16 semantics (matching `uzu::e4m3_to_half` in `microfloat.h`).
pub fn e4m3_to_f32(bits: u8) -> f32 {
    let magnitude = (bits & 0x7F) as u16;
    let sign = ((bits & 0x80) as u16) << 8;
    let half_bits = if magnitude == 127 {
        0x7E00u16
    } else if magnitude < 8 {
        let subnormal = f16::from_f32((magnitude as f32) * (1.0 / 512.0));
        subnormal.to_bits()
    } else {
        (magnitude << 7) + 0x2000u16
    };
    f16::from_bits(half_bits | sign).to_f32()
}

/// Encodes a normalized scalar into a 4-bit E2M1 nibble (matching `float_to_e2m1` in `paged_kv.metal`).
pub fn float_to_e2m1(v: f32) -> u8 {
    let sign = if v < 0.0 {
        8u8
    } else {
        0u8
    };
    let a = v.abs();
    let mag = if a < 0.25 {
        0u8
    } else if a < 0.75 {
        1u8
    } else if a < 1.25 {
        2u8
    } else if a < 1.75 {
        3u8
    } else if a < 2.5 {
        4u8
    } else if a < 3.5 {
        5u8
    } else if a < 5.0 {
        6u8
    } else {
        7u8
    };
    sign | mag
}

/// Decodes a 4-bit E2M1 nibble into `f32` (matching `uzu::fp4_to_half` in `microfloat.h`).
pub fn e2m1_to_f32(code: u8) -> f32 {
    let mag = (code & 7) as u16;
    let bits = if mag < 2 {
        mag * 0x3800u16
    } else {
        (mag << 9) + 0x3800u16
    };
    let sign = ((code & 8) as u16) << 12;
    f16::from_bits(bits | sign).to_f32()
}

/// CPU reference implementation of `PagedKVPrepare`.
pub struct PagedKVPrepareCpu {
    config: PagedAttentionConfig,
    rope_kind: RoPEKind,
    append_kv: bool,
    has_queries: bool,
    has_query_norm_scales: bool,
    has_key_norm_scales: bool,
    has_value_norm_scales: bool,
}

impl PagedKVPrepareCpu {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        _context: &CpuContext,
        config: PagedAttentionConfig,
        rope_kind: RoPEKind,
        append_kv: bool,
        has_queries: bool,
        has_query_norm_scales: bool,
        has_key_norm_scales: bool,
        has_value_norm_scales: bool,
    ) -> Result<Self, CpuError> {
        Ok(Self {
            config,
            rope_kind,
            append_kv,
            has_queries,
            has_query_norm_scales,
            has_key_norm_scales,
            has_value_norm_scales,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &self,
        qkvg: impl BufferRef<Backend = Cpu>,
        q_out: Option<impl BufferMut<Backend = Cpu>>,
        k_pages: Option<impl BufferMut<Backend = Cpu>>,
        v_pages: Option<impl BufferMut<Backend = Cpu>>,
        rope_inverse_frequencies: Option<impl BufferRef<Backend = Cpu>>,
        query_norm_scales: Option<impl BufferRef<Backend = Cpu>>,
        key_norm_scales: Option<impl BufferRef<Backend = Cpu>>,
        value_norm_scales: Option<impl BufferRef<Backend = Cpu>>,
        norm_params: QKVNormParams,
        rope_dim: Option<u32>,
        rope_scale: Option<f32>,
        rope_position_offset: Option<u32>,
        kv_token_offset: u32,
        input_row_stride: u32,
        suffix_length: u32,
        command_buffer: &mut CpuCommandBufferEncoding,
    ) {
        let config = self.config;
        let rope_kind = self.rope_kind;
        let append_kv = self.append_kv;
        let has_queries = self.has_queries;
        let has_query_norm_scales = self.has_query_norm_scales;
        let has_key_norm_scales = self.has_key_norm_scales;
        let has_value_norm_scales = self.has_value_norm_scales;

        let qkvg_ptr = buffer_ptr(qkvg);
        let q_out_ptr = q_out.map(buffer_ptr_mut);
        let k_pages_ptr = k_pages.map(buffer_ptr_mut);
        let v_pages_ptr = v_pages.map(buffer_ptr_mut);
        let rope_freqs_ptr = rope_inverse_frequencies.map(buffer_ptr);
        let q_norm_ptr = query_norm_scales.map(buffer_ptr);
        let k_norm_ptr = key_norm_scales.map(buffer_ptr);
        let v_norm_ptr = value_norm_scales.map(buffer_ptr);

        command_buffer.push_command(move || {
            let layout = config.layout;
            let head_dim = layout.head_dim as usize;
            let num_q_heads = config.num_q_heads;
            let num_kv_heads = layout.num_kv_heads;
            let head_count = num_q_heads + 2 * num_kv_heads;
            let has_rope = rope_kind != RoPEKind::None;
            let rope_dim_val = rope_dim.unwrap_or(0) as usize;
            let rope_scale_val = rope_scale.unwrap_or(1.0);
            let rope_pos_off = rope_position_offset.unwrap_or(0);

            dispatch_dtype!(|(T: config.data_type)| {
                let mut normalized = vec![0.0f32; head_dim];
                let mut values = vec![0.0f32; head_dim];
                for head_idx in 0..head_count {
                    let is_query = head_idx < num_q_heads;
                    if (is_query && !has_queries) || (!is_query && !append_kv) {
                        continue;
                    }
                    let is_key = !is_query && head_idx < num_q_heads + num_kv_heads;
                    let kv_head = if is_query {
                        0
                    } else if is_key {
                        head_idx - num_q_heads
                    } else {
                        head_idx - num_q_heads - num_kv_heads
                    };
                    let norm_idx = if is_query {
                        0
                    } else if is_key {
                        1
                    } else {
                        2
                    };
                    let norm_op = norm_params.op[norm_idx];
                    let norm_enabled = norm_op != QKVL2Op::None as u32;
                    let norm_full_layer = norm_params.full_layer[norm_idx] != 0;
                    let norm_scale_offset = norm_params.scale_offset[norm_idx];
                    let has_scales = if is_query {
                        has_query_norm_scales
                    } else if is_key {
                        has_key_norm_scales
                    } else {
                        has_value_norm_scales
                    };
                    let norm_scales = if has_scales {
                        Some(if is_query {
                            q_norm_ptr.unwrap().as_ptr().cast::<f32>()
                        } else if is_key {
                            k_norm_ptr.unwrap().as_ptr().cast::<f32>()
                        } else {
                            v_norm_ptr.unwrap().as_ptr().cast::<f32>()
                        })
                    } else {
                        None
                    };

                    for tok in 0..suffix_length {
                        let head_ptr = unsafe {
                            qkvg_ptr
                                .as_ptr()
                                .cast::<T>()
                                .add((tok * input_row_stride + head_idx * layout.head_dim) as usize)
                        };
                        let mut row_scale = 1.0f32;
                        if norm_enabled {
                            let sum_sq: f32 = (0..head_dim)
                                .map(|c| {
                                    let v: f32 = unsafe { *head_ptr.add(c) }.as_();
                                    v * v
                                })
                                .sum();
                            let eps = norm_params.epsilon[norm_idx];
                            row_scale = if norm_op == QKVL2Op::Clip as u32 {
                                (norm_params.clip_threshold[norm_idx] / (sum_sq.sqrt() + eps)).min(1.0)
                            } else {
                                (sum_sq / head_dim as f32 + eps).sqrt().recip()
                            };
                        }
                        for c in 0..head_dim {
                            let raw: f32 = unsafe { *head_ptr.add(c) }.as_();
                            normalized[c] = if !norm_enabled {
                                raw
                            } else {
                                let n = raw * row_scale;
                                if let Some(scales) = norm_scales {
                                    let s = unsafe { *scales.add(c) } + norm_scale_offset;
                                    if norm_full_layer {
                                        n * s
                                    } else {
                                        let nt: T = n.as_();
                                        let st: T = s.as_();
                                        let n_f: f32 = nt.as_();
                                        let s_f: f32 = st.as_();
                                        let prod: T = (n_f * s_f).as_();
                                        prod.as_()
                                    }
                                } else {
                                    let nt: T = n.as_();
                                    nt.as_()
                                }
                            };
                        }
                        let normed_t: Vec<T> = normalized.iter().map(|&v| v.as_()).collect();
                        let rope_pos = rope_pos_off + tok;
                        for c in 0..head_dim {
                            let mut val: f32 = if has_rope && (is_query || is_key) && c < rope_dim_val {
                                let r: T = apply_rope::<T, T>(
                                    normed_t.as_ptr(),
                                    rope_freqs_ptr.unwrap().as_ptr().cast::<f32>(),
                                    rope_scale_val,
                                    rope_pos,
                                    c,
                                    rope_dim_val,
                                );
                                r.as_()
                            } else {
                                normed_t[c].as_()
                            };
                            if layout.format.uses_wht() {
                                val *= rotation_sign(c);
                            }
                            values[c] = val;
                        }
                        if layout.format.uses_wht() {
                            hadamard_transform(&mut values);
                        }

                        if is_query {
                            let q_row = (head_idx * suffix_length + tok) as usize;
                            let dst = unsafe { q_out_ptr.unwrap().as_ptr().cast::<bf16>().add(q_row * head_dim) };
                            for (c, &val) in values.iter().enumerate() {
                                unsafe { *dst.add(c) = bf16::from_f32(val) };
                            }
                            continue;
                        }

                        let abs_tok = kv_token_offset + tok;
                        match layout.format {
                            KVQuantFormat::Nvfp4 => {
                                let (code_off, scale_off, base_ptr) = if is_key {
                                    (
                                        layout.k_page_offset(kv_head, abs_tok),
                                        layout.k_scale_offset(kv_head, abs_tok),
                                        k_pages_ptr.unwrap().as_ptr(),
                                    )
                                } else {
                                    (
                                        layout.v_page_offset(kv_head, abs_tok),
                                        layout.v_scale_offset(kv_head, abs_tok),
                                        v_pages_ptr.unwrap().as_ptr(),
                                    )
                                };
                                for (g, chunk) in values.chunks_exact(16).enumerate() {
                                    let g_max = chunk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                                    if g_max < 1e-12 {
                                        unsafe { *base_ptr.add(scale_off + g) = 0 };
                                        for b in 0..8 {
                                            unsafe { *base_ptr.add(code_off + g * 8 + b) = 0 };
                                        }
                                        continue;
                                    }
                                    let s6_e4m3 = float_to_e4m3_scale(g_max / 6.0);
                                    let s4_e4m3 = float_to_e4m3_scale(g_max / 4.0);
                                    let s6 = e4m3_to_f32(s6_e4m3);
                                    let s4 = e4m3_to_f32(s4_e4m3);
                                    let inv6 = if s6 > 0.0 { 1.0 / s6 } else { 0.0 };
                                    let inv4 = if s4 > 0.0 { 1.0 / s4 } else { 0.0 };
                                    let mut mse6 = 0.0f32;
                                    let mut mse4 = 0.0f32;
                                    let mut c6 = [0u8; 16];
                                    let mut c4 = [0u8; 16];
                                    for i in 0..16 {
                                        c6[i] = float_to_e2m1(chunk[i] * inv6);
                                        let d6 = chunk[i] - e2m1_to_f32(c6[i]) * s6;
                                        mse6 += d6 * d6;
                                        c4[i] = float_to_e2m1(chunk[i] * inv4);
                                        let d4 = chunk[i] - e2m1_to_f32(c4[i]) * s4;
                                        mse4 += d4 * d4;
                                    }
                                    let pick4 = mse4 < mse6;
                                    let chosen = if pick4 { &c4 } else { &c6 };
                                    unsafe { *base_ptr.add(scale_off + g) = if pick4 { s4_e4m3 } else { s6_e4m3 } };
                                    for b in 0..8 {
                                        unsafe {
                                            *base_ptr.add(code_off + g * 8 + b) = chosen[2 * b] | (chosen[2 * b + 1] << 4)
                                        };
                                    }
                                }
                            },
                            KVQuantFormat::Int8Wht => {
                                let (code_off, scale_off, base_ptr) = if is_key {
                                    (
                                        layout.k_page_offset(kv_head, abs_tok),
                                        layout.k_scale_offset(kv_head, abs_tok),
                                        k_pages_ptr.unwrap().as_ptr(),
                                    )
                                } else {
                                    (
                                        layout.v_page_offset(kv_head, abs_tok),
                                        layout.v_scale_offset(kv_head, abs_tok),
                                        v_pages_ptr.unwrap().as_ptr(),
                                    )
                                };
                                let abs_max = values.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                                let scale = bf16::from_f32(if abs_max > 0.0 {
                                    abs_max / Q8_MAX
                                } else {
                                    1.0
                                });
                                let scale_f = scale.to_f32();
                                unsafe { *base_ptr.add(scale_off).cast::<bf16>() = scale };
                                for (c, &v) in values.iter().enumerate() {
                                    let q = (v / scale_f).round_ties_even().clamp(-Q8_MAX, Q8_MAX) as i8;
                                    unsafe { *base_ptr.add(code_off + c).cast::<i8>() = q };
                                }
                            },
                            KVQuantFormat::Bf16 => {
                                let (code_off, base_ptr) = if is_key {
                                    (layout.k_page_offset(kv_head, abs_tok), k_pages_ptr.unwrap().as_ptr())
                                } else {
                                    (layout.v_page_offset(kv_head, abs_tok), v_pages_ptr.unwrap().as_ptr())
                                };
                                for (c, &v) in values.iter().enumerate() {
                                    unsafe { *base_ptr.add(code_off + c * 2).cast::<bf16>() = bf16::from_f32(v) };
                                }
                            },
                            KVQuantFormat::Nvfp4Wht => {
                                unimplemented!("Nvfp4Wht CPU reference is implemented alongside the unified v2 kernels");
                            },
                            KVQuantFormat::AsymmetricWht {
                                v_bits,
                                ..
                            } => {
                                if is_key {
                                    let code_off = layout.k_page_offset(kv_head, abs_tok);
                                    let scale_off = layout.k_scale_offset(kv_head, abs_tok);
                                    let base_ptr = k_pages_ptr.unwrap().as_ptr();
                                    let abs_max = values.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                                    let scale = bf16::from_f32(if abs_max > 0.0 {
                                        abs_max / Q8_MAX
                                    } else {
                                        1.0
                                    });
                                    let scale_f = scale.to_f32();
                                    unsafe { *base_ptr.add(scale_off).cast::<bf16>() = scale };
                                    for (c, &v) in values.iter().enumerate() {
                                        let q = (v / scale_f).round_ties_even().clamp(-Q8_MAX, Q8_MAX) as i8;
                                        unsafe { *base_ptr.add(code_off + c).cast::<i8>() = q };
                                    }
                                } else {
                                    let code_off = layout.v_page_offset(kv_head, abs_tok);
                                    let scale_off = layout.v_scale_offset(kv_head, abs_tok);
                                    let base_ptr = v_pages_ptr.unwrap().as_ptr();
                                    let v_min = values.iter().copied().fold(f32::INFINITY, f32::min);
                                    let v_max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                                    let q_max = ((1u32 << v_bits) - 1) as f32;
                                    let range = v_max - v_min;
                                    let scale = bf16::from_f32(if range > 0.0 {
                                        range / q_max
                                    } else {
                                        1.0
                                    });
                                    let zero = bf16::from_f32(v_min);
                                    let scale_f = scale.to_f32();
                                    let zero_f = zero.to_f32();
                                    unsafe {
                                        let sp = base_ptr.add(scale_off).cast::<bf16>();
                                        *sp = scale;
                                        *sp.add(1) = zero;
                                    }
                                    let quantize_u = |v: f32| -> u32 {
                                        ((v - zero_f) / scale_f).round_ties_even().clamp(0.0, q_max) as u32
                                    };
                                    match v_bits {
                                        8 => {
                                            for (c, &v) in values.iter().enumerate() {
                                                unsafe { *base_ptr.add(code_off + c) = quantize_u(v) as u8 };
                                            }
                                        },
                                        4 => {
                                            for b in 0..(head_dim / 2) {
                                                let q0 = quantize_u(values[2 * b]) as u8;
                                                let q1 = quantize_u(values[2 * b + 1]) as u8;
                                                unsafe { *base_ptr.add(code_off + b) = q0 | (q1 << 4) };
                                            }
                                        },
                                        3 => {
                                            for (g, chunk) in values.chunks_exact(8).enumerate() {
                                                let mut packed = 0u32;
                                                for (k, &v) in chunk.iter().enumerate() {
                                                    packed |= quantize_u(v) << (3 * k);
                                                }
                                                unsafe {
                                                    *base_ptr.add(code_off + g * 3) = (packed & 0xFF) as u8;
                                                    *base_ptr.add(code_off + g * 3 + 1) = ((packed >> 8) & 0xFF) as u8;
                                                    *base_ptr.add(code_off + g * 3 + 2) =
                                                        ((packed >> 16) & 0xFF) as u8;
                                                }
                                            }
                                        },
                                        _ => unreachable!(),
                                    }
                                }
                            },
                        }
                    }
                }
            });
        });
    }
}

/// CPU reference implementation of Split-K `PagedSplitKAttention` + `PagedSplitKCombine`.
pub struct PagedAttentionCpu {
    config: PagedAttentionConfig,
}

impl PagedAttentionCpu {
    pub fn new(
        _context: &CpuContext,
        config: PagedAttentionConfig,
    ) -> Result<Self, CpuError> {
        Ok(Self {
            config,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &self,
        q_prepared: impl BufferRef<Backend = Cpu>,
        k_pages: impl BufferRef<Backend = Cpu>,
        v_pages: impl BufferRef<Backend = Cpu>,
        selected_blocks: Option<(impl BufferRef<Backend = Cpu>, u32)>,
        sinks: Option<impl BufferRef<Backend = Cpu>>,
        prefix_length: u32,
        suffix_length: u32,
        num_splits: Option<u32>,
        command_buffer: &mut CpuCommandBufferEncoding,
    ) -> Result<<Cpu as Backend>::ScratchBuffer, CpuError> {
        let config = self.config;
        let layout = config.layout;
        let head_dim = layout.head_dim;
        let num_q_heads = config.num_q_heads;
        let mut output =
            command_buffer.allocate_scratch_for_shape(&[suffix_length, num_q_heads, head_dim], config.data_type)?;
        let out_ptr = buffer_ptr_mut(&mut output);
        let q_ptr = buffer_ptr(q_prepared);
        let k_ptr = buffer_ptr(k_pages);
        let v_ptr = buffer_ptr(v_pages);
        let (blocks_ptr, blocks_per_query) = match selected_blocks {
            Some((buf, bpq)) => (Some(buffer_ptr(buf)), bpq),
            None => (None, 0),
        };
        let sinks_ptr = sinks.map(buffer_ptr);
        let splits = num_splits.unwrap_or(16).max(1);

        command_buffer.push_command(move || {
            let dim = head_dim as usize;
            let gqa_factor = num_q_heads / layout.num_kv_heads;
            let attn_scale = config.scale.unwrap_or(1.0 / (dim as f32).sqrt());
            let total_kv_len = prefix_length + suffix_length;

            let dequant_k = |kv_head: u32, tok: u32, out: &mut [f32]| unsafe {
                let code_off = layout.k_page_offset(kv_head, tok);
                let scale_off = layout.k_scale_offset(kv_head, tok);
                let base = k_ptr.as_ptr();
                match layout.format {
                    KVQuantFormat::Nvfp4 => {
                        for g in 0..(dim / 16) {
                            let s = e4m3_to_f32(*base.add(scale_off + g));
                            for b in 0..8 {
                                let byte = *base.add(code_off + g * 8 + b);
                                out[g * 16 + 2 * b] = e2m1_to_f32(byte & 0xF) * s;
                                out[g * 16 + 2 * b + 1] = e2m1_to_f32(byte >> 4) * s;
                            }
                        }
                    },
                    KVQuantFormat::Bf16 => {
                        for c in 0..dim {
                            out[c] = (*base.add(code_off + c * 2).cast::<bf16>()).to_f32();
                        }
                    },
                    KVQuantFormat::Nvfp4Wht => {
                        unimplemented!("Nvfp4Wht CPU reference is implemented alongside the unified v2 kernels");
                    },
                    KVQuantFormat::Int8Wht
                    | KVQuantFormat::AsymmetricWht {
                        ..
                    } => {
                        let s = (*base.add(scale_off).cast::<bf16>()).to_f32();
                        for c in 0..dim {
                            out[c] = (*base.add(code_off + c).cast::<i8>()) as f32 * s;
                        }
                    },
                }
            };

            let accum_v = |kv_head: u32, tok: u32, prob: f32, acc: &mut [f32]| unsafe {
                let code_off = layout.v_page_offset(kv_head, tok);
                let scale_off = layout.v_scale_offset(kv_head, tok);
                let base = v_ptr.as_ptr();
                match layout.format {
                    KVQuantFormat::Nvfp4 => {
                        for g in 0..(dim / 16) {
                            let s = e4m3_to_f32(*base.add(scale_off + g));
                            for b in 0..8 {
                                let byte = *base.add(code_off + g * 8 + b);
                                acc[g * 16 + 2 * b] += prob * e2m1_to_f32(byte & 0xF) * s;
                                acc[g * 16 + 2 * b + 1] += prob * e2m1_to_f32(byte >> 4) * s;
                            }
                        }
                    },
                    KVQuantFormat::Bf16 => {
                        for c in 0..dim {
                            acc[c] += prob * (*base.add(code_off + c * 2).cast::<bf16>()).to_f32();
                        }
                    },
                    KVQuantFormat::Nvfp4Wht => {
                        unimplemented!("Nvfp4Wht CPU reference is implemented alongside the unified v2 kernels");
                    },
                    KVQuantFormat::Int8Wht => {
                        let s = (*base.add(scale_off).cast::<bf16>()).to_f32();
                        for c in 0..dim {
                            acc[c] += prob * ((*base.add(code_off + c).cast::<i8>()) as f32 * s);
                        }
                    },
                    KVQuantFormat::AsymmetricWht {
                        v_bits,
                        ..
                    } => {
                        let sp = base.add(scale_off).cast::<bf16>();
                        let s = (*sp).to_f32();
                        let z = (*sp.add(1)).to_f32();
                        match v_bits {
                            8 => {
                                for c in 0..dim {
                                    acc[c] += prob * (z + s * (*base.add(code_off + c)) as f32);
                                }
                            },
                            4 => {
                                for b in 0..(dim / 2) {
                                    let byte = *base.add(code_off + b);
                                    acc[2 * b] += prob * (z + s * (byte & 0xF) as f32);
                                    acc[2 * b + 1] += prob * (z + s * (byte >> 4) as f32);
                                }
                            },
                            3 => {
                                for g in 0..(dim / 8) {
                                    let b0 = *base.add(code_off + g * 3) as u32;
                                    let b1 = *base.add(code_off + g * 3 + 1) as u32;
                                    let b2 = *base.add(code_off + g * 3 + 2) as u32;
                                    let p = b0 | (b1 << 8) | (b2 << 16);
                                    for k in 0..8 {
                                        let q = (p >> (3 * k)) & 7;
                                        acc[g * 8 + k] += prob * (z + s * q as f32);
                                    }
                                }
                            },
                            _ => unreachable!(),
                        }
                    },
                }
            };

            let mut k_buf = vec![0.0f32; dim];
            let mut q_buf = vec![0.0f32; dim];

            dispatch_dtype!(|(T: config.data_type)| {
                for q_head in 0..num_q_heads {
                    let kv_head = q_head / gqa_factor;
                    for q_tok in 0..suffix_length {
                        let q_row = (q_head * suffix_length + q_tok) as usize;
                        unsafe {
                            let src = q_ptr.as_ptr().cast::<bf16>().add(q_row * dim);
                            for c in 0..dim {
                                q_buf[c] = (*src.add(c)).to_f32();
                            }
                        }
                        let q_pos = prefix_length + q_tok;

                        let mut partial_out = vec![vec![0.0f32; dim]; splits as usize];
                        let mut partial_maxs = vec![f32::NEG_INFINITY; splits as usize];
                        let mut partial_sums = vec![0.0f32; splits as usize];

                        for s in 0..splits {
                            let mut running_max = f32::NEG_INFINITY;
                            let mut denom = 0.0f32;
                            let acc = &mut partial_out[s as usize];

                            let mut attend_quad = |toks: [u32; 4], valid: [bool; 4]| {
                                let mut scores = [f32::NEG_INFINITY; 4];
                                for j in 0..4 {
                                    if valid[j] {
                                        dequant_k(kv_head, toks[j], &mut k_buf);
                                        let dot: f32 = q_buf.iter().zip(&k_buf).map(|(&a, &b)| a * b).sum();
                                        scores[j] = dot * attn_scale * std::f32::consts::LOG2_E;
                                    }
                                }
                                let tile_max = scores.into_iter().fold(f32::NEG_INFINITY, f32::max);
                                let next_max = running_max.max(tile_max);
                                let correction = if denom > 0.0 && next_max.is_finite() {
                                    (running_max - next_max).exp2()
                                } else {
                                    0.0
                                };
                                if denom > 0.0 {
                                    for v in acc.iter_mut() {
                                        *v *= correction;
                                    }
                                    denom *= correction;
                                }
                                let mut probs = [0.0f32; 4];
                                if next_max.is_finite() {
                                    for j in 0..4 {
                                        probs[j] = (scores[j] - next_max).exp2();
                                    }
                                }
                                denom += probs.iter().sum::<f32>();
                                running_max = next_max;
                                for j in 0..4 {
                                    if valid[j] && probs[j] >= SPARSE_V_EPS {
                                        accum_v(kv_head, toks[j], probs[j], acc);
                                    }
                                }
                            };

                            if let Some(b_ptr) = blocks_ptr {
                                let q_visible_limit = if config.is_causal {
                                    (q_pos + 1).min(total_kv_len)
                                } else {
                                    total_kv_len
                                };
                                let tail_count = if config.is_causal {
                                    q_visible_limit % QSA_BLOCK_TOKENS
                                } else {
                                    0
                                };
                                let tail_start = q_visible_limit - tail_count;
                                let b_start = (s * blocks_per_query) / splits;
                                let b_end = ((s + 1) * blocks_per_query) / splits;
                                for b in b_start..b_end {
                                    let block_id = unsafe {
                                        *b_ptr.as_ptr().cast::<i32>().add((q_tok * blocks_per_query + b) as usize)
                                    };
                                    if block_id < 0 {
                                        continue;
                                    }
                                    let base_tok = (block_id as u32) * QSA_BLOCK_TOKENS;
                                    if base_tok >= q_visible_limit {
                                        continue;
                                    }
                                    let toks = [base_tok, base_tok + 1, base_tok + 2, base_tok + 3];
                                    let valid = toks.map(|t| t < q_visible_limit);
                                    attend_quad(toks, valid);
                                }
                                if s + 1 == splits && tail_count > 0 {
                                    let toks = [tail_start, tail_start + 1, tail_start + 2, tail_start + 3];
                                    let valid = [0 < tail_count, 1 < tail_count, 2 < tail_count, 3 < tail_count];
                                    attend_quad(toks, valid);
                                }
                            } else {
                                let visible_end = if config.is_causal {
                                    (q_pos + 1).min(total_kv_len)
                                } else {
                                    total_kv_len
                                };
                                let visible_start = match config.sliding_window_size {
                                    Some(w) if w > 0 => (q_pos + 1).saturating_sub(w),
                                    Some(_) => visible_end,
                                    None => 0,
                                };
                                let num_visible = visible_end.saturating_sub(visible_start);
                                let k_start = visible_start + (s * num_visible) / splits;
                                let k_end = visible_start + ((s + 1) * num_visible) / splits;
                                let mut k = k_start;
                                while k < k_end {
                                    let toks = [k, k + 1, k + 2, k + 3];
                                    let valid = toks.map(|t| t < k_end);
                                    attend_quad(toks, valid);
                                    k += 4;
                                }
                            }

                            partial_maxs[s as usize] = running_max;
                            partial_sums[s as usize] = denom;
                        }

                        // Combine splits.
                        let sink_score = sinks_ptr
                            .map(|p| {
                                let s: f32 = unsafe { *p.as_ptr().cast::<T>().add(q_head as usize) }.as_();
                                s * std::f32::consts::LOG2_E
                            })
                            .unwrap_or(f32::NEG_INFINITY);
                        let mut global_max = sink_score;
                        for s in 0..splits as usize {
                            if partial_sums[s] > 0.0 {
                                global_max = global_max.max(partial_maxs[s]);
                            }
                        }
                        let mut combined = vec![0.0f32; dim];
                        let mut denom = if sinks_ptr.is_some() && global_max.is_finite() {
                            (sink_score - global_max).exp2()
                        } else {
                            0.0
                        };
                        for s in 0..splits as usize {
                            if partial_sums[s] > 0.0 {
                                let w = (partial_maxs[s] - global_max).exp2();
                                denom += w * partial_sums[s];
                                for (c, acc_c) in combined.iter_mut().enumerate() {
                                    *acc_c += w * partial_out[s][c];
                                }
                            }
                        }
                        if denom > 0.0 {
                            let inv = 1.0 / denom;
                            for v in combined.iter_mut() {
                                *v *= inv;
                            }
                        }
                        if layout.format.uses_wht() {
                            hadamard_transform(&mut combined);
                            for (c, v) in combined.iter_mut().enumerate() {
                                *v *= rotation_sign(c);
                            }
                        }
                        let out_base = ((q_tok * num_q_heads + q_head) as usize) * dim;
                        for (c, &v) in combined.iter().enumerate() {
                            unsafe { *out_ptr.as_ptr().cast::<T>().add(out_base + c) = v.as_() };
                        }
                    }
                }
            });
        });

        Ok(output)
    }
}
