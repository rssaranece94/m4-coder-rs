use std::{mem::size_of, time::Instant};

use futures::executor::block_on;
use uzu_engine_macros::uzu_test;

use super::{LookupGate, PromptLookup, build_chain};
use crate::{
    backends::common::{
        Backend, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending, Context, Kernels,
        gpu_types::trie::TrieNode, kernel::LinearizeChainKernel,
    },
    engine::prompt_lookup_config::PromptLookupConfig,
    tests::helpers::{buffer_to_vec, create_buffer, create_buffer_with_data, create_context, for_each_backend},
};

fn config(
    min_ngram: usize,
    max_ngram: usize,
    min_draft_tokens: usize,
) -> PromptLookupConfig {
    PromptLookupConfig {
        enabled: true,
        min_ngram,
        max_ngram,
        min_draft_tokens,
        min_match: 5,
    }
}

fn lookup() -> PromptLookup {
    PromptLookup::new(config(3, 8, 3))
}

#[uzu_test]
fn exact_repeat_proposes_the_continuation() {
    // 10 11 12 13 14 15 16 | 10 11 12   -> after "10 11 12" comes 13 14 15 16
    let tokens = [10, 11, 12, 13, 14, 15, 16, 10, 11, 12];
    assert_eq!(lookup().propose(&tokens, 4), vec![13, 14, 15, 16]);
    assert_eq!(lookup().propose(&tokens, 3), vec![13, 14, 15]);
}

#[uzu_test]
fn longest_match_beats_a_more_recent_shorter_match() {
    // Suffix is "1 2 3 4 5". Earlier: "9 2 3 4 5 -> 70.." (4-long match) is MORE recent than
    // "1 2 3 4 5 -> 60.." (5-long match). The 5-long match must win.
    let tokens = [1, 2, 3, 4, 5, 60, 61, 62, 63, 0, 9, 2, 3, 4, 5, 70, 71, 72, 73, 0, 1, 2, 3, 4, 5];
    assert_eq!(lookup().propose(&tokens, 3), vec![60, 61, 62]);
}

#[uzu_test]
fn equal_length_matches_prefer_the_most_recent() {
    let tokens = [1, 2, 3, 50, 51, 52, 0, 1, 2, 3, 60, 61, 62, 0, 1, 2, 3];
    assert_eq!(lookup().propose(&tokens, 3), vec![60, 61, 62]);
}

#[uzu_test]
fn match_length_is_capped_at_max_ngram() {
    // max_ngram = 3: both candidates match 3 tokens (the cap), so the most recent one wins even though the
    // older one matches 5.
    let mut lookup = PromptLookup::new(config(3, 3, 1));
    let tokens = [1, 2, 3, 4, 5, 60, 0, 0, 3, 4, 5, 70, 0, 1, 2, 3, 4, 5];
    assert_eq!(lookup.propose(&tokens, 1), vec![70]);
}

#[uzu_test]
fn min_draft_threshold_rejects_short_drafts() {
    let tokens = [1, 2, 3, 4, 9, 9, 1, 2, 3];
    // continuation after the match is "4 9 9 1 2 3": plenty.
    assert_eq!(PromptLookup::new(config(3, 8, 3)).propose(&tokens, 8).len(), 6);
    let near_end = [5, 5, 1, 2, 3, 4, 1, 2, 3];
    // earlier match ends at index 4; continuation "4 1 2 3" is 4 tokens; with min_draft 5 it is rejected.
    assert_eq!(PromptLookup::new(config(3, 8, 5)).propose(&near_end, 8), Vec::<u64>::new());
    assert_eq!(PromptLookup::new(config(3, 8, 4)).propose(&near_end, 8), vec![4, 1, 2, 3]);
    // max_draft below min_draft_tokens can never satisfy the threshold.
    assert!(PromptLookup::new(config(3, 8, 3)).propose(&tokens, 2).is_empty());
}

#[uzu_test]
fn no_match_gives_no_draft() {
    assert!(lookup().propose(&[1, 2, 3, 4, 5, 6, 7, 8], 4).is_empty());
    assert!(lookup().propose(&[], 4).is_empty());
    assert!(lookup().propose(&[1, 2], 4).is_empty());
    // The suffix itself is not a match for itself.
    assert!(lookup().propose(&[7, 8, 9], 4).is_empty());
    assert!(lookup().propose(&[1, 2, 3, 4, 1, 2, 3, 4], 0).is_empty());
}

#[uzu_test]
fn draft_is_clipped_to_the_available_context_and_to_max_draft() {
    // Overlapping repeat: "1 2 3" at 0..3 and at 3..6; the earlier match is followed by only 3 known tokens.
    let tokens = [1, 2, 3, 1, 2, 3];
    assert_eq!(PromptLookup::new(config(3, 8, 1)).propose(&tokens, 10), vec![1, 2, 3]);
    assert_eq!(PromptLookup::new(config(3, 8, 1)).propose(&tokens, 2), vec![1, 2]);
}

#[uzu_test]
fn index_is_incremental_across_calls() {
    let mut lookup = lookup();
    let mut tokens = vec![10, 11, 12, 13, 14, 15, 16];
    assert!(lookup.propose(&tokens, 4).is_empty());
    tokens.extend([10, 11, 12]);
    assert_eq!(lookup.propose(&tokens, 4), vec![13, 14, 15, 16]);
    // Keep generating along the copied span: each step proposes the rest of the span.
    tokens.push(13);
    assert_eq!(lookup.propose(&tokens, 4), vec![14, 15, 16, 10]);
}

#[uzu_test]
fn truncated_history_is_forgotten() {
    let mut lookup = lookup();
    let mut tokens = vec![10, 11, 12, 13, 14, 15, 16, 10, 11, 12];
    assert_eq!(lookup.propose(&tokens, 4), vec![13, 14, 15, 16]);
    // Rewind below the earlier occurrence, so its continuation no longer exists, then re-append a suffix.
    tokens.truncate(3);
    tokens.extend([77, 78, 79, 10, 11, 12]);
    // 10 11 12 occurs at 0..3 now followed by 77 78 79 10 11 12; the old continuation (13 14 ..) is gone.
    assert_eq!(lookup.propose(&tokens, 4), vec![77, 78, 79, 10]);
}

#[uzu_test]
fn divergent_rewrite_below_the_indexed_length_rebuilds() {
    let mut lookup = lookup();
    let original = [1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3];
    assert_eq!(lookup.propose(&original, 3), vec![4, 5, 6]);
    // Same length, different content in the middle: stale index entries must not produce a wrong draft.
    let rewritten = [1, 2, 3, 40, 50, 60, 70, 80, 1, 2, 3];
    assert_eq!(lookup.propose(&rewritten, 3), vec![40, 50, 60]);
    // Shrinks to a completely different, shorter history.
    let other = [9, 9, 9, 8, 8, 8, 9, 9, 9];
    assert_eq!(lookup.propose(&other, 3), vec![8, 8, 8]);
    // And a fresh lookup agrees with the incrementally maintained one.
    assert_eq!(PromptLookup::new(config(3, 8, 3)).propose(&other, 3), vec![8, 8, 8]);
}

#[uzu_test]
fn hash_collisions_never_yield_a_wrong_draft() {
    // Drafts are verified against the real tokens, so a stale/colliding entry can only cost a missed match.
    let mut lookup = lookup();
    let tokens: Vec<u64> = (0..50).map(|i| (i * 7919) % 31).collect();
    for end in 3..=tokens.len() {
        let draft = lookup.propose(&tokens[..end], 4);
        if !draft.is_empty() {
            // The draft must be the continuation of some real earlier occurrence of the last 3 tokens.
            let suffix = &tokens[end - 3..end];
            let found = (0..end - 3)
                .any(|s| &tokens[s..s + 3] == suffix && tokens[s + 3..end].iter().take(draft.len()).eq(draft.iter()));
            assert!(found, "draft {draft:?} at {end} is not a real continuation");
        }
    }
}

#[uzu_test]
fn large_history_propose_is_fast() {
    // 200k tokens of pseudo-random text with one planted repeat near the end.
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let mut tokens: Vec<u64> = (0..200_000)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % 50_000
        })
        .collect();
    let planted: Vec<u64> = tokens[1_000..1_020].to_vec();
    tokens.extend(&planted[..8]);
    let mut lookup = lookup();

    let start = Instant::now();
    let draft = lookup.propose(&tokens, 8);
    let first = start.elapsed();
    assert_eq!(draft, planted[8..16].to_vec());

    // Incremental steady state: one new token per call must be sub-millisecond-ish regardless of history size.
    let start = Instant::now();
    for step in 0..200 {
        tokens.push(planted[8 + step % 12]);
        let _ = lookup.propose(&tokens, 8);
    }
    let per_call = start.elapsed() / 200;
    eprintln!("prompt-lookup 200k tokens: first build {first:?}, steady-state {per_call:?}/call");
    assert!(per_call.as_micros() < 2_000, "steady-state propose too slow: {per_call:?}");
}

#[uzu_test]
fn build_chain_lays_out_a_padded_chain() {
    let (nodes, tokens, seeds) = build_chain(7, &[8, 9, 10], 6, 0xabc, 100, false);
    assert!(seeds.is_none());
    assert_eq!(tokens, vec![7, 8, 9, 10, 0, 0]);
    let words: Vec<[u32; 4]> = bytemuck::cast_slice::<TrieNode, [u32; 4]>(&nodes).to_vec();
    assert_eq!(
        words,
        vec![
            [0, 3, 0, u32::MAX],
            [1, 3, 1, 0],
            [2, 3, 2, 1],
            [3, 3, 3, 2],
            [u32::MAX, 0, 0, u32::MAX],
            [u32::MAX, 0, 0, u32::MAX],
        ]
    );
}

#[uzu_test]
fn build_chain_truncates_to_the_batch_size() {
    let (nodes, tokens, _) = build_chain(1, &[2, 3, 4, 5, 6], 3, 0, 0, false);
    assert_eq!(tokens, vec![1, 2, 3]);
    assert!(nodes.iter().all(|node| node.trie_start != u32::MAX && node.trie_end == 2));
}

fn run_linearize_chain<B: Backend>(
    root: u32,
    sampled: &[u32],
    budget: u32,
    prng_seed: u64,
    root_position: u32,
    with_seeds: bool,
) -> (Vec<TrieNode>, Vec<u32>, Vec<u64>) {
    let context = create_context::<B>();
    let kernel = <<B as Backend>::Kernels as Kernels>::LinearizeChainKernel::new(&context, with_seeds).expect("kernel");
    // Keep the sampled buffer non-empty even for an empty chain.
    let sampled_buffer = create_buffer_with_data::<B, u32>(
        &context,
        if sampled.is_empty() {
            &[0]
        } else {
            sampled
        },
    );
    let target = create_buffer_with_data::<B, u32>(&context, &[root]);
    let mut nodes = create_buffer::<B, u32>(&context, budget as usize * size_of::<TrieNode>() / size_of::<u32>());
    let mut token_ids = create_buffer::<B, u32>(&context, budget as usize);
    let mut seeds = with_seeds.then(|| create_buffer::<B, u64>(&context, budget as usize));
    let mut command_buffer = context.create_command_buffer(None, None).expect("command buffer");
    kernel.encode(
        &sampled_buffer,
        &target,
        &mut nodes,
        &mut token_ids,
        seeds.as_mut(),
        sampled.len() as u32,
        budget,
        prng_seed,
        root_position,
        &mut command_buffer,
    );
    block_on(command_buffer.end_encoding().submit().wait_until_completed()).unwrap();
    let nodes = bytemuck::cast_slice::<u32, TrieNode>(&buffer_to_vec::<B, u32>(&*context, &nodes)).to_vec();
    let token_ids = buffer_to_vec::<B, u32>(&*context, &token_ids);
    let seeds = seeds.map(|seeds| buffer_to_vec::<B, u64>(&*context, &seeds)).unwrap_or_default();
    (nodes, token_ids, seeds)
}

/// `build_chain` must be node-for-node identical to the `linearize_chain` kernel that DFlash's argmax path
/// uses, including padding rows and seeds.
#[uzu_test]
fn build_chain_matches_the_linearize_chain_kernel() {
    const PRNG_SEED: u64 = 0x1234_5678_9abc_def0;
    const ROOT_POSITION: u32 = 4242;
    for (draft_len, budget) in [(0usize, 4usize), (1, 4), (3, 4), (3, 8), (7, 8), (15, 16), (4, 16)] {
        for stochastic in [false, true] {
            let draft: Vec<u64> = (0..draft_len as u64).map(|i| 100 + i * 3).collect();
            let sampled: Vec<u32> = draft.iter().map(|&t| t as u32).collect();
            let (nodes, tokens, seeds) = build_chain(55, &draft, budget, PRNG_SEED, ROOT_POSITION, stochastic);
            assert_eq!(seeds.is_some(), stochastic);
            for_each_backend!(|B| {
                let (k_nodes, k_tokens, k_seeds) =
                    run_linearize_chain::<B>(55, &sampled, budget as u32, PRNG_SEED, ROOT_POSITION, stochastic);
                let label = format!("draft_len={draft_len} budget={budget} stochastic={stochastic}");
                assert_eq!(
                    bytemuck::cast_slice::<TrieNode, [u32; 4]>(&nodes),
                    bytemuck::cast_slice::<TrieNode, [u32; 4]>(&k_nodes),
                    "nodes {label}"
                );
                assert_eq!(tokens, k_tokens, "tokens {label}");
                assert_eq!(seeds.clone().unwrap_or_default(), k_seeds, "seeds {label}");
            });
        }
    }
}

#[uzu_test]
fn propose_match_reports_the_match_length() {
    // Suffix "1 2 3 4 5" matches 5 tokens earlier; max_ngram 8 does not cap it.
    let tokens = [1, 2, 3, 4, 5, 60, 61, 62, 0, 1, 2, 3, 4, 5];
    let (draft, match_len) = lookup().propose_match(&tokens, 3).unwrap();
    assert_eq!((draft, match_len), (vec![60, 61, 62], 5));
    // Capped at max_ngram.
    let mut capped = PromptLookup::new(config(3, 4, 1));
    assert_eq!(capped.propose_match(&tokens, 2).unwrap().1, 4);
    assert!(lookup().propose_match(&[1, 2, 3, 4], 3).is_none());
}

#[uzu_test]
fn index_persists_across_requests_and_stays_correct_after_a_rewind() {
    let mut lookup = lookup();
    let request1: Vec<u64> = vec![10, 11, 12, 13, 14, 15, 16, 10, 11, 12];
    assert_eq!(lookup.propose(&request1, 4), vec![13, 14, 15, 16]);
    assert_eq!(lookup.indexed_len(), request1.len());

    // Request 2 on the same session: the prompt extends request 1 (prefix cache). Only the tail is indexed.
    let mut request2 = request1.clone();
    request2.extend([13, 14, 15, 16, 99, 98, 10, 11, 12]);
    assert_eq!(lookup.propose(&request2, 3), vec![13, 14, 15]);
    assert_eq!(lookup.indexed_len(), request2.len());

    // Request 3 rewinds into request 1's history and diverges; stale entries are unwound.
    let mut request3 = request1[..5].to_vec();
    request3.extend([70, 71, 72, 10, 11, 12]);
    assert_eq!(lookup.propose(&request3, 3), vec![13, 14, 70]);
    assert_eq!(lookup.indexed_len(), request3.len());
    assert_eq!(PromptLookup::new(config(3, 8, 3)).propose(&request3, 3), vec![13, 14, 70]);

    // Truncation between requests (shorter history, same prefix).
    let request4 = request3[..8].to_vec();
    assert!(lookup.propose(&request4, 3).is_empty());
    assert_eq!(lookup.indexed_len(), 8);
}

fn gate() -> LookupGate {
    LookupGate::new(&PromptLookupConfig {
        min_match: 5,
        ..config(3, 8, 3)
    })
}

#[uzu_test]
fn gate_rejects_short_matches_unless_they_reach_max_ngram() {
    let mut gate = gate();
    assert!(!gate.should_use(3, 8));
    assert!(!gate.should_use(4, 8));
    assert!(gate.should_use(5, 8));
    assert!(gate.should_use(8, 8));
    // A min_match above max_ngram is satisfied by reaching max_ngram.
    let mut gate = LookupGate::new(&PromptLookupConfig {
        min_match: 20,
        ..config(3, 8, 3)
    });
    assert!(!gate.should_use(7, 8));
    assert!(gate.should_use(8, 8));
}

#[uzu_test]
fn gate_uses_lookup_during_warmup_and_when_it_is_not_worse_than_dflash() {
    let mut gate = gate();
    for _ in 0..4 {
        assert!(gate.should_use(5, 4));
        gate.observe_lookup(1); // terrible lookup results, but still warming up
        gate.observe_dflash(5);
    }
    // Warmup over: lookup EWMA 1 < DFlash EWMA 5 and the draft is short -> fall back.
    assert!(!gate.should_use(5, 4));
    // A long draft (>= 2x the DFlash EWMA) is still worth trying.
    assert!(gate.should_use(5, 10));
}

#[uzu_test]
fn gate_recovers_when_lookup_overtakes_dflash_and_reprobes_periodically() {
    let mut gate = gate();
    for _ in 0..4 {
        gate.observe_lookup(1);
        gate.observe_dflash(4);
    }
    // Declined 31 times, the 32nd is a probe.
    let decisions: Vec<bool> = (0..32).map(|_| gate.should_use(5, 4)).collect();
    assert_eq!(decisions.iter().filter(|&&d| d).count(), 1);
    assert!(decisions[31]);
    // The probe pass turns out great; the EWMA recovers and lookup is used again without more probing.
    for _ in 0..20 {
        gate.observe_lookup(8);
    }
    assert!(gate.should_use(5, 4));
    assert!(gate.should_use(5, 4));
}

#[uzu_test]
fn gate_without_dflash_samples_does_not_block_lookup() {
    let mut gate = gate();
    for _ in 0..6 {
        gate.observe_lookup(1);
    }
    assert!(gate.should_use(5, 4));
}
