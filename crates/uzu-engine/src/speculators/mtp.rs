#![allow(dead_code)]

use crate::config::speculator::mtp::MtpSpeculatorConfig;

/// Result of greedy MTP verification over a `[root, draft_0, ..., draft_{K-1}]` batch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MtpVerifyResult {
    pub accepted_tokens: Vec<u32>,
    pub accepted_indices: Vec<u32>,
    pub accepted_count: u32,
    pub next_root_token: u32,
}

/// CPU reference implementation matching `MtpVerifyGreedyAccept` in `mtp_verify.metal` bit-for-bit.
///
/// Row `r` of `verify_logits` (`[draft_tokens.len() + 1, vocab_size]`) predicts token `r`.
/// Ties break toward the lowest token ID (`Logit::operator>`).
pub fn mtp_verify_greedy_cpu(
    verify_logits: &[f32],
    draft_tokens: &[u32],
    vocab_size: usize,
) -> MtpVerifyResult {
    let draft_count = draft_tokens.len();
    assert!(vocab_size > 0, "vocab_size must be non-zero");
    assert_eq!(
        verify_logits.len(),
        (draft_count + 1) * vocab_size,
        "verify_logits length mismatch"
    );

    let mut accepted_tokens = Vec::with_capacity(draft_count + 1);
    let mut accepted_indices = Vec::with_capacity(draft_count + 1);
    let mut next_root_token = 0u32;

    for r in 0..=draft_count {
        let row = &verify_logits[r * vocab_size..(r + 1) * vocab_size];
        let mut best_val = f32::NEG_INFINITY;
        let mut best_idx = u32::MAX;
        for (idx, &val) in row.iter().enumerate() {
            let uid = idx as u32;
            if val > best_val || (val == best_val && uid < best_idx) {
                best_val = val;
                best_idx = uid;
            }
        }
        accepted_tokens.push(best_idx);
        accepted_indices.push(r as u32);
        if r == draft_count || best_idx != draft_tokens[r] {
            next_root_token = best_idx;
            break;
        }
    }

    let accepted_count = accepted_tokens.len() as u32;
    MtpVerifyResult {
        accepted_tokens,
        accepted_indices,
        accepted_count,
        next_root_token,
    }
}

/// CPU forward step for a Qwen4-style `blk.40` MTP layer (`RMSNorm(prev_hidden) + RMSNorm(embed) -> eh_proj -> SwiGLU -> lm_head`).
#[derive(Debug, Clone)]
pub struct CpuMtpHead {
    pub hidden_dim: usize,
    pub intermediate_dim: usize,
    pub vocab_size: usize,
    pub num_draft_tokens: usize,
    pub rms_eps: f32,
    pub hidden_norm_w: Vec<f32>,
    pub embed_norm_w: Vec<f32>,
    /// `[hidden_dim, 2 * hidden_dim]` row-major
    pub eh_proj_w: Vec<f32>,
    /// `[intermediate_dim, hidden_dim]`
    pub gate_w: Vec<f32>,
    /// `[intermediate_dim, hidden_dim]`
    pub up_w: Vec<f32>,
    /// `[hidden_dim, intermediate_dim]`
    pub down_w: Vec<f32>,
    pub out_norm_w: Vec<f32>,
    /// `[vocab_size, hidden_dim]`
    pub embed_table: Vec<f32>,
    /// `[vocab_size, hidden_dim]` (often tied with `embed_table`)
    pub lm_head_w: Vec<f32>,
}

impl CpuMtpHead {
    pub fn from_config_zeros(config: &MtpSpeculatorConfig) -> Self {
        let h = config.hidden_dim as usize;
        let i = config.intermediate_dim as usize;
        let v = config.vocab_size as usize;
        Self {
            hidden_dim: h,
            intermediate_dim: i,
            vocab_size: v,
            num_draft_tokens: config.num_draft_tokens as usize,
            rms_eps: config.output_norm_config.epsilon,
            hidden_norm_w: vec![1.0; h],
            embed_norm_w: vec![1.0; h],
            eh_proj_w: vec![0.0; h * 2 * h],
            gate_w: vec![0.0; i * h],
            up_w: vec![0.0; i * h],
            down_w: vec![0.0; h * i],
            out_norm_w: vec![1.0; h],
            embed_table: vec![0.0; v * h],
            lm_head_w: vec![0.0; v * h],
        }
    }

    fn rms_norm(
        x: &[f32],
        w: &[f32],
        eps: f32,
    ) -> Vec<f32> {
        let mean_sq = x.iter().map(|&v| v * v).sum::<f32>() / x.len() as f32;
        let inv_rms = 1.0f32 / (mean_sq + eps).sqrt();
        x.iter().zip(w).map(|(&xi, &wi)| xi * inv_rms * wi).collect()
    }

    /// Runs a single MTP draft step `(prev_hidden, token_id) -> (next_hidden, next_token_id)`.
    pub fn draft_step(
        &self,
        prev_hidden: &[f32],
        token_id: u32,
    ) -> (Vec<f32>, u32) {
        let h = self.hidden_dim;
        let tok = (token_id as usize) % self.vocab_size;
        let tok_emb = &self.embed_table[tok * h..(tok + 1) * h];

        let hn = Self::rms_norm(prev_hidden, &self.hidden_norm_w, self.rms_eps);
        let en = Self::rms_norm(tok_emb, &self.embed_norm_w, self.rms_eps);

        let mut combined = Vec::with_capacity(2 * h);
        combined.extend_from_slice(&hn);
        combined.extend_from_slice(&en);

        let mut hidden = vec![0.0f32; h];
        for r in 0..h {
            let row = &self.eh_proj_w[r * 2 * h..(r + 1) * 2 * h];
            hidden[r] = combined.iter().zip(row).map(|(&a, &b)| a * b).sum();
        }

        let mut swiglu_hidden = vec![0.0f32; self.intermediate_dim];
        for r in 0..self.intermediate_dim {
            let gw = &self.gate_w[r * h..(r + 1) * h];
            let uw = &self.up_w[r * h..(r + 1) * h];
            let g: f32 = hidden.iter().zip(gw).map(|(&a, &b)| a * b).sum();
            let u: f32 = hidden.iter().zip(uw).map(|(&a, &b)| a * b).sum();
            let silu = g / (1.0f32 + (-g).exp());
            swiglu_hidden[r] = silu * u;
        }
        for r in 0..h {
            let dw = &self.down_w[r * self.intermediate_dim..(r + 1) * self.intermediate_dim];
            let delta: f32 = swiglu_hidden.iter().zip(dw).map(|(&a, &b)| a * b).sum();
            hidden[r] += delta;
        }

        let normed = Self::rms_norm(&hidden, &self.out_norm_w, self.rms_eps);
        let mut best_val = f32::NEG_INFINITY;
        let mut best_id = u32::MAX;
        for v_idx in 0..self.vocab_size {
            let row = &self.lm_head_w[v_idx * h..(v_idx + 1) * h];
            let logit: f32 = normed.iter().zip(row).map(|(&a, &b)| a * b).sum();
            let uid = v_idx as u32;
            if logit > best_val || (logit == best_val && uid < best_id) {
                best_val = logit;
                best_id = uid;
            }
        }
        (hidden, best_id)
    }

    /// Generates `K = num_draft_tokens` draft tokens starting from `(root_hidden, root_token)`.
    pub fn draft_k_tokens(
        &self,
        root_hidden: &[f32],
        root_token: u32,
    ) -> Vec<u32> {
        let mut drafts = Vec::with_capacity(self.num_draft_tokens);
        let mut h = root_hidden.to_vec();
        let mut tok = root_token;
        for _ in 0..self.num_draft_tokens {
            let (next_h, next_tok) = self.draft_step(&h, tok);
            drafts.push(next_tok);
            h = next_h;
            tok = next_tok;
        }
        drafts
    }
}

#[cfg(backend = "metal")]
pub mod metal_mtp {
    use crate::{
        backends::{
            common::{Backend, BufferRef, CommandBuffer},
            metal::{
                Metal,
                kernel::{
                    MtpArgmaxTokenMetalKernel, MtpVerifyGreedyAcceptMetalKernel,
                    StateAdvanceIndirectMetalKernel,
                },
            },
        },
        data_type::DataType,
    };

    /// Single-command-stream Metal 4 MTP verifier & indirect DeltaNet state committer
    /// operating with zero CPU roundtrips per verify/rollback step.
    pub struct MetalMtpZeroRoundtripVerifier {
        argmax_token: MtpArgmaxTokenMetalKernel,
        verify_accept: MtpVerifyGreedyAcceptMetalKernel,
        state_advance_indirect: StateAdvanceIndirectMetalKernel,
    }

    impl MetalMtpZeroRoundtripVerifier {
        pub fn new(
            context: &<Metal as Backend>::Context,
            data_type: DataType,
            state_data_type: DataType,
            num_v_heads: u32,
            num_k_heads: u32,
        ) -> Result<Self, <Metal as Backend>::Error> {
            let argmax_token = MtpArgmaxTokenMetalKernel::new(context, data_type)?;
            let verify_accept = MtpVerifyGreedyAcceptMetalKernel::new(context, data_type)?;
            let state_advance_indirect =
                StateAdvanceIndirectMetalKernel::new(context, state_data_type, 128, num_v_heads, num_k_heads)?;
            Ok(Self {
                argmax_token,
                verify_accept,
                state_advance_indirect,
            })
        }

        /// Encodes GPU draft-token argmax into `draft_tokens[slot_index]`.
        pub fn encode_draft_argmax(
            &self,
            draft_logits: impl BufferRef<Backend = Metal>,
            draft_tokens: &mut <Metal as Backend>::GlobalGpuBuffer,
            vocab_size: u32,
            slot_index: u32,
            cb: &mut <<Metal as Backend>::CommandBuffer as CommandBuffer>::Encoding,
        ) {
            self.argmax_token.encode(draft_logits, draft_tokens, vocab_size, slot_index, cb);
        }

        /// Encodes `[verify_greedy_accept] -> [state_advance_indirect]` into ONE Metal command buffer
        /// with zero CPU intervention: commits accepted DeltaNet steps (`0..accepted_count`) and discards
        /// any rejected draft states on-GPU.
        pub fn encode_verify_and_commit_deltanet(
            &self,
            verify_logits: impl BufferRef<Backend = Metal>,
            draft_tokens: impl BufferRef<Backend = Metal>,
            out_accepted_tokens: &mut <Metal as Backend>::GlobalGpuBuffer,
            out_accepted_indices: &mut <Metal as Backend>::GlobalGpuBuffer,
            out_accepted_count: &mut <Metal as Backend>::GlobalGpuBuffer,
            out_next_root_token: &mut <Metal as Backend>::GlobalGpuBuffer,
            vocab_size: u32,
            draft_count: u32,
            k_norm: impl BufferRef<Backend = Metal>,
            v: impl BufferRef<Backend = Metal>,
            log_decay: impl BufferRef<Backend = Metal>,
            beta: impl BufferRef<Backend = Metal>,
            ssm_state: &mut <Metal as Backend>::GlobalGpuBuffer,
            in_proj: impl BufferRef<Backend = Metal>,
            conv_state: &mut <Metal as Backend>::GlobalGpuBuffer,
            total_proj_dim: u32,
            conv_dim: u32,
            cb: &mut <<Metal as Backend>::CommandBuffer as CommandBuffer>::Encoding,
        ) {
            self.verify_accept.encode(
                verify_logits,
                draft_tokens,
                &mut *out_accepted_tokens,
                &mut *out_accepted_indices,
                &mut *out_accepted_count,
                &mut *out_next_root_token,
                vocab_size,
                draft_count,
                cb,
            );
            self.state_advance_indirect.encode(
                k_norm,
                v,
                log_decay,
                beta,
                &*out_accepted_indices,
                &*out_accepted_count,
                ssm_state,
                in_proj,
                conv_state,
                total_proj_dim,
                conv_dim,
                cb,
            );
        }
    }
}

#[cfg(test)]
#[path = "../../unit/speculators/mtp_test.rs"]
mod tests;
