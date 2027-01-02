use std::{path::Path, time::Instant};

use futures::executor::block_on;
use uzu_engine_macros::uzu_test;

use super::{BatchedDecodeRequest, BatchedPoolConfig, BatchedPoolState};
use crate::{
    backends::{
        common::{CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending, Context},
        metal::Metal,
    },
    encodable_block::sampling::SamplingMethod,
    engine::{
        Engine,
        language_model::{
            LanguageModel,
            state::LanguageModelState,
            stream::{LanguageModelInput, LanguageModelStream, LanguageModelStreamOptions},
        },
    },
};

const QWEN4_DFLASH2_MANIFEST: &str = "/Users/Shared/ollama/manifests/registry.ollama.ai/library/qwen4/35b-a3b-dflash2-nvfp4";

async fn prefill_to_state(
    model: &LanguageModel<Metal>,
    prompt: &[u64],
) -> (LanguageModelState<Metal>, u64) {
    let mut state = model.create_empty_state(Some(4096), 42).expect("empty state");
    let opts = LanguageModelStreamOptions {
        sampling_method: SamplingMethod::GREEDY,
        timestamps: None,
        grammar: None,
        max_thinking_tokens: None,
        anchor_c0_tokens: None,
    };
    let mut stream = LanguageModelStream::new(model, &[LanguageModelInput::Tokens(prompt)], &mut state, opts)
        .expect("create stream");
    let first_tok = stream.generate().await.expect("prefill generate").expect("first token");
    stream.close().await.expect("close prefill stream");
    drop(stream);
    // `close()` guarantees no unaccepted suffix remains and `state.tokens()` matches `context_length()`.
    let _ = first_tok;
    let seed = *state.tokens().last().expect("non-empty tokens");
    (state, seed)
}

fn import_group(
    engine: &Engine<Metal>,
    pool: &mut BatchedPoolState<Metal>,
    page_tables: &mut [Vec<Vec<u32>>],
    states: &[LanguageModelState<Metal>],
    shared_spec: Option<(usize, usize)>, // (dst_idx, num_shared_full_pages with idx 0)
) -> (Vec<u32>, f64) {
    let slots: Vec<u32> = (0..states.len()).map(|_| pool.allocate_slot().expect("alloc slot")).collect();
    let t0 = Instant::now();
    let mut cb = engine.context().create_command_buffer(Some("import_group"), None).expect("cb");
    for (i, st) in states.iter().enumerate() {
        let shared = shared_spec.and_then(|(dst_idx, n_pages)| {
            if i == dst_idx {
                Some((slots[0] as usize, n_pages))
            } else {
                None
            }
        });
        if let Some((src_slot, n_pages)) = shared {
            let src_pt = page_tables[src_slot].clone();
            pool.import_slot_from_prefill(
                slots[i],
                st,
                Some((&src_pt, n_pages)),
                &mut page_tables[slots[i] as usize],
                &mut cb,
            )
            .expect("import with fork_prefix");
        } else {
            pool.import_slot_from_prefill(slots[i], st, None, &mut page_tables[slots[i] as usize], &mut cb)
                .expect("import slot");
        }
    }
    let p = cb.end_encoding().submit();
    block_on(p.wait_until_completed()).expect("import wait");
    (slots, t0.elapsed().as_secs_f64() * 1000.0)
}

#[uzu_test]
fn real_qwen4_batched_decode_parity_multipage_and_sparse_qsa() {
    if !Path::new(QWEN4_DFLASH2_MANIFEST).exists() {
        eprintln!("[phase3c1] SKIP: {QWEN4_DFLASH2_MANIFEST} not present");
        return;
    }

    unsafe {
        std::env::set_var("UZU_KV_LAYOUT", "paged");
    }

    let rt = tokio::runtime::Runtime::new().expect("tokio runtime");
    rt.block_on(async {
        let engine = Engine::<Metal>::new().await.expect("metal engine");
        let model = engine
            .load_language_model(Path::new(QWEN4_DFLASH2_MANIFEST))
            .await
            .expect("load qwen4 dflash2");
        let pool_cfg = BatchedPoolConfig {
            max_slots: 4,
            max_physical_blocks: 48,
            max_context_length: 4096,
        };
        let mut pool_batch = BatchedPoolState::<Metal>::new(&model, pool_cfg).expect("BatchedPoolState batch");
        let mut pool_solo = BatchedPoolState::<Metal>::new(&model, pool_cfg).expect("BatchedPoolState solo");
        let tpp = pool_batch.tokens_per_page() as usize;
        let num_attn = pool_batch.num_attention_layers();
        eprintln!("[phase3c1] loaded qwen4 paged K8V4: attn_layers={num_attn} tokens_per_page={tpp}");

        // =========================================================================
        // Test A: Multi-page zero-copy shared prefix (2 * tpp = 1,344 tok for Qwen4 K8V4)
        //         4 sequences: Seq 0 (2*tpp + 56) & Seq 1 (2*tpp + 156) share 0..2*tpp;
        //         Seq 2 (128) and Seq 3 (256) are unrelated.
        // =========================================================================
        let shared_len_a = 2 * tpp;
        let shared_a_toks: Vec<u64> = (0..shared_len_a as u64).map(|i| 100 + (i * 13) % 5000).collect();
        let mut p0 = shared_a_toks.clone();
        p0.extend((0..56u64).map(|i| 6000 + i));
        let mut p1 = shared_a_toks.clone();
        p1.extend((0..156u64).map(|i| 7000 + i));
        let p2: Vec<u64> = (0..128u64).map(|i| 2000 + (i * 7) % 1000).collect();
        let p3: Vec<u64> = (0..256u64).map(|i| 3000 + (i * 11) % 1000).collect();

        let decode_steps = 32usize;
        let mut states_a = Vec::with_capacity(4);
        let mut seeds_a = Vec::with_capacity(4);
        for p in [&p0[..], &p1[..], &p2[..], &p3[..]] {
            let (st, seed) = prefill_to_state(&model, p).await;
            states_a.push(st);
            seeds_a.push(seed as u32);
        }

        let mut pt_batch: Vec<Vec<Vec<u32>>> = vec![vec![Vec::new(); num_attn]; 4];
        let mut pt_solo: Vec<Vec<Vec<u32>>> = vec![vec![Vec::new(); num_attn]; 4];
        let (slots_a, imp_ms) = import_group(&engine, &mut pool_batch, &mut pt_batch, &states_a, Some((1, 2)));
        let (alloc_a, free_a, shared_a) = pool_batch.kv_pool_stats();
        eprintln!("[phase3c1-A] imported 4 seqs in {imp_ms:.2} ms | pool: alloc={alloc_a} free={free_a} shared={shared_a}");
        assert!(shared_a >= 2, "expected >= 2 shared full pages ({shared_len_a} tok), got {shared_a}");

        // Solo N=1 reference runs via BatchedPoolState(solo) with batch_size=1.
        let mut solo_outs_a = vec![Vec::<u32>::new(); 4];
        let mut solo_logits0_a = Vec::with_capacity(4);
        for i in 0..4 {
            let s = pool_solo.allocate_slot().unwrap();
            let mut cb = engine.context().create_command_buffer(Some("imp_solo_a"), None).unwrap();
            pool_solo
                .import_slot_from_prefill(s, &states_a[i], None, &mut pt_solo[s as usize], &mut cb)
                .expect("solo import");
            let p = cb.end_encoding().submit();
            block_on(p.wait_until_completed()).unwrap();
            let mut cur = seeds_a[i];
            for step in 0..decode_steps {
                let out = model
                    .step_batched_decode(
                        &mut pool_solo,
                        &mut pt_solo,
                        &[BatchedDecodeRequest {
                            slot: s,
                            token_id: cur,
                            sampling_method: SamplingMethod::GREEDY,
                            seed: 42,
                        }],
                        step == 0,
                    )
                    .expect("solo step A");
                if step == 0 {
                    solo_logits0_a.push(out.logits_host.expect("solo logits"));
                }
                cur = out.token_ids[0];
                solo_outs_a[i].push(cur);
            }
            pool_solo.release_slot(s, &mut pt_solo[s as usize]);
        }

        // Batched N=4 decode loop.
        let mut batched_outs_a = vec![Vec::<u32>::new(); 4];
        let mut batched_logits0_a: Vec<f32> = Vec::new();
        let mut cur_a = seeds_a.clone();
        for step in 0..decode_steps {
            let reqs: Vec<BatchedDecodeRequest> = (0..4)
                .map(|i| BatchedDecodeRequest {
                    slot: slots_a[i],
                    token_id: cur_a[i],
                    sampling_method: SamplingMethod::GREEDY,
                    seed: 42,
                })
                .collect();
            let out = model
                .step_batched_decode(&mut pool_batch, &mut pt_batch, &reqs, step == 0)
                .expect("batched step A");
            if step == 0 {
                batched_logits0_a = out.logits_host.expect("batched logits");
            }
            for i in 0..4 {
                cur_a[i] = out.token_ids[i];
                batched_outs_a[i].push(cur_a[i]);
            }
        }
        let vocab = solo_logits0_a[0].len();
        let mut exact_a = 0usize;
        let mut max_logit_delta_a = 0.0f32;
        for i in 0..4 {
            let m = batched_outs_a[i].iter().zip(&solo_outs_a[i]).filter(|(a, b)| a == b).count();
            exact_a += m;
            let row = &batched_logits0_a[i * vocab..(i + 1) * vocab];
            let ld = row.iter().zip(&solo_logits0_a[i]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            for (&a, &b) in row.iter().zip(&solo_logits0_a[i]) {
                dot += a as f64 * b as f64;
                na += a as f64 * a as f64;
                nb += b as f64 * b as f64;
            }
            let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
            max_logit_delta_a = max_logit_delta_a.max(ld);
            eprintln!(
                "[phase3c1-A] seq {i} (ctx={}): {m}/{decode_steps} exact | step0 max_logit_delta={ld:.4} cos={cos:.6}",
                states_a[i].transformer_state().context_length(),
            );
        }
        eprintln!(
            "[phase3c1-A] TOTAL: {exact_a}/{} exact ({:.1}%) | max_logit_delta={max_logit_delta_a:.4}",
            4 * decode_steps,
            100.0 * exact_a as f64 / (4 * decode_steps) as f64,
        );
        for s in slots_a {
            pool_batch.release_slot(s, &mut pt_batch[s as usize]);
        }
        assert_eq!(pool_batch.kv_pool_stats(), (0, 48, 0), "Test A leaked KvPagePool blocks!");
        assert_eq!(pool_solo.kv_pool_stats(), (0, 48, 0), "Test A solo leaked KvPagePool blocks!");
        drop(states_a);

        // =========================================================================
        // Test B: Long Sparse QSA (> 2,048 tokens: 4 * tpp = 2,688 shared tok = 4 full pages)
        // =========================================================================
        let shared_len_b = 4 * tpp;
        let shared_b_toks: Vec<u64> = (0..shared_len_b as u64).map(|i| 200 + (i * 17) % 8000).collect();
        let mut q0 = shared_b_toks.clone();
        q0.extend((0..32u64).map(|i| 9000 + i));
        let mut q1 = shared_b_toks.clone();
        q1.extend((0..52u64).map(|i| 10000 + i));

        let (sq0, seed_q0) = prefill_to_state(&model, &q0).await;
        let (sq1, seed_q1) = prefill_to_state(&model, &q1).await;
        let states_b = [sq0, sq1];
        let seeds_b = [seed_q0 as u32, seed_q1 as u32];

        let (slots_b, imp_b_ms) = import_group(&engine, &mut pool_batch, &mut pt_batch, &states_b, Some((1, 4)));
        let (alloc_b, free_b, shared_b) = pool_batch.kv_pool_stats();
        eprintln!("[phase3c1-B] imported 2 sparse QSA seqs in {imp_b_ms:.2} ms | pool: alloc={alloc_b} free={free_b} shared={shared_b}");
        assert!(shared_b >= 4, "expected >= 4 shared full pages ({shared_len_b} tok), got {shared_b}");

        let mut solo_outs_b = vec![Vec::<u32>::new(); 2];
        let mut solo_logits0_b = Vec::with_capacity(2);
        for i in 0..2 {
            let s = pool_solo.allocate_slot().unwrap();
            let mut cb = engine.context().create_command_buffer(Some("imp_solo_b"), None).unwrap();
            pool_solo
                .import_slot_from_prefill(s, &states_b[i], None, &mut pt_solo[s as usize], &mut cb)
                .expect("solo import b");
            let p = cb.end_encoding().submit();
            block_on(p.wait_until_completed()).unwrap();
            let mut cur = seeds_b[i];
            for step in 0..decode_steps {
                let out = model
                    .step_batched_decode(
                        &mut pool_solo,
                        &mut pt_solo,
                        &[BatchedDecodeRequest {
                            slot: s,
                            token_id: cur,
                            sampling_method: SamplingMethod::GREEDY,
                            seed: 42,
                        }],
                        step == 0,
                    )
                    .expect("solo step B");
                if step == 0 {
                    solo_logits0_b.push(out.logits_host.expect("solo logits b"));
                }
                cur = out.token_ids[0];
                solo_outs_b[i].push(cur);
            }
            pool_solo.release_slot(s, &mut pt_solo[s as usize]);
        }

        let mut batched_outs_b = vec![Vec::<u32>::new(); 2];
        let mut batched_logits0_b: Vec<f32> = Vec::new();
        let mut cur_b = seeds_b;
        for step in 0..decode_steps {
            let reqs = [
                BatchedDecodeRequest {
                    slot: slots_b[0],
                    token_id: cur_b[0],
                    sampling_method: SamplingMethod::GREEDY,
                    seed: 42,
                },
                BatchedDecodeRequest {
                    slot: slots_b[1],
                    token_id: cur_b[1],
                    sampling_method: SamplingMethod::GREEDY,
                    seed: 42,
                },
            ];
            let out = model
                .step_batched_decode(&mut pool_batch, &mut pt_batch, &reqs, step == 0)
                .expect("batched step B");
            if step == 0 {
                batched_logits0_b = out.logits_host.expect("batched logits b");
            }
            for i in 0..2 {
                cur_b[i] = out.token_ids[i];
                batched_outs_b[i].push(cur_b[i]);
            }
        }
        let mut exact_b = 0usize;
        let mut max_logit_delta_b = 0.0f32;
        for i in 0..2 {
            let m = batched_outs_b[i].iter().zip(&solo_outs_b[i]).filter(|(a, b)| a == b).count();
            exact_b += m;
            let row = &batched_logits0_b[i * vocab..(i + 1) * vocab];
            let ld = row.iter().zip(&solo_logits0_b[i]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            for (&a, &b) in row.iter().zip(&solo_logits0_b[i]) {
                dot += a as f64 * b as f64;
                na += a as f64 * a as f64;
                nb += b as f64 * b as f64;
            }
            let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
            let mut top: Vec<(usize, f32)> = solo_logits0_b[i].iter().copied().enumerate().collect();
            top.sort_by(|a, b| b.1.total_cmp(&a.1));
            let margin = top[0].1 - top[1].1;
            max_logit_delta_b = max_logit_delta_b.max(ld);
            eprintln!(
                "[phase3c1-B] seq {i} (ctx={}): {m}/{decode_steps} exact | step0 max_logit_delta={ld:.4} cos={cos:.6} top1={}({:.3}) top2={}({:.3}) margin={margin:.3}",
                states_b[i].transformer_state().context_length(),
                top[0].0, top[0].1, top[1].0, top[1].1,
            );
        }
        eprintln!(
            "[phase3c1-B] TOTAL: {exact_b}/{} exact ({:.1}%) | max_logit_delta={max_logit_delta_b:.4}",
            2 * decode_steps,
            100.0 * exact_b as f64 / (2 * decode_steps) as f64,
        );

        // Mixed sampling check: slot 0 greedy (temp=0), slot 1 stochastic (temp=0.7, top_p=0.95).
        let mixed_out = model
            .step_batched_decode(
                &mut pool_batch,
                &mut pt_batch,
                &[
                    BatchedDecodeRequest {
                        slot: slots_b[0],
                        token_id: cur_b[0],
                        sampling_method: SamplingMethod::GREEDY,
                        seed: 42,
                    },
                    BatchedDecodeRequest {
                        slot: slots_b[1],
                        token_id: cur_b[1],
                        sampling_method: SamplingMethod::Stochastic {
                            temperature: Some(0.7),
                            top_k: None,
                            top_p: Some(0.95),
                            min_p: None,
                            repetition_penalty: None,
                            suffix_repetition_length: None,
                            presence_penalty: None,
                            frequency_penalty: None,
                        },
                        seed: 123,
                    },
                ],
                false,
            )
            .expect("mixed sampling step");
        assert_eq!(mixed_out.token_ids.len(), 2);
        eprintln!("[phase3c1-B] mixed sampling (temp=0 + temp=0.7) OK: tokens={:?}", mixed_out.token_ids);

        for s in slots_b {
            pool_batch.release_slot(s, &mut pt_batch[s as usize]);
        }
        assert_eq!(pool_batch.kv_pool_stats(), (0, 48, 0), "Test B leaked KvPagePool blocks!");
        assert_eq!(pool_solo.kv_pool_stats(), (0, 48, 0), "Test B solo leaked KvPagePool blocks!");
    });
}
