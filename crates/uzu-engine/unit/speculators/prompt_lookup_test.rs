use std::{mem::size_of, time::Instant};

use futures::executor::block_on;
use uzu_engine_macros::uzu_test;

use super::{DeepRamp, LookupGate, LookupStats, PromptLookup, build_chain, deep_ask_max, plan_lookup_draft};
use crate::{
    backends::common::{
        Backend, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending, Context, Kernels,
        gpu_types::trie::TrieNode, kernel::LinearizeChainKernel,
    },
    engine::prompt_lookup_config::{DeepVerifyConfig, PromptLookupConfig},
    tests::helpers::{buffer_to_vec, create_buffer, create_buffer_with_data, create_context, for_each_backend},
    trie,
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

// ---- deep verify (UZU_LOOKUP_DEEP_VERIFY) ------------------------------------------------------------------------

const DEEP: DeepVerifyConfig = DeepVerifyConfig {
    max_draft: 7,
    min_match: 8,
};

#[uzu_test]
fn flag_off_plan_is_the_plain_truncation() {
    // draft asked with the normal limit only: untouched, never deep
    let mut draft = vec![1, 2, 3];
    assert_eq!(plan_lookup_draft(&mut draft, 8, 3, 3, None), Some(false));
    assert_eq!(draft, [1, 2, 3]);
    // fewer than `min_draft_tokens`, or a normal limit below it: no draft (as `propose_match` says)
    let mut short = vec![1, 2];
    assert_eq!(plan_lookup_draft(&mut short, 8, 3, 3, None), None);
    let mut tiny_budget = vec![1, 2, 3];
    assert_eq!(plan_lookup_draft(&mut tiny_budget, 8, 2, 3, None), None);
    assert_eq!(deep_ask_max(3, None, Some(1000)), 3);
}

#[uzu_test]
fn deep_plan_keeps_long_drafts_only_for_long_matches() {
    let long: Vec<u64> = (1..=7).collect();
    // long match: the whole chain, flagged deep
    let mut draft = long.clone();
    assert_eq!(plan_lookup_draft(&mut draft, 8, 3, 3, Some(&DEEP)), Some(true));
    assert_eq!(draft, long);
    // match one short of the threshold: cut back to the normal limit, exactly like flag off
    let mut draft = long.clone();
    assert_eq!(plan_lookup_draft(&mut draft, 7, 3, 3, Some(&DEEP)), Some(false));
    assert_eq!(draft, [1, 2, 3]);
    // long match but the draft is not longer than the normal limit: not a deep pass
    let mut draft = vec![1, 2, 3];
    assert_eq!(plan_lookup_draft(&mut draft, 8, 3, 3, Some(&DEEP)), Some(false));
}

#[uzu_test]
fn deep_ask_limit_respects_the_context_left() {
    assert_eq!(deep_ask_max(3, Some(&DEEP), None), 7);
    assert_eq!(deep_ask_max(3, Some(&DEEP), Some(100)), 7);
    // the chain (root + draft) must fit in what is left
    assert_eq!(deep_ask_max(3, Some(&DEEP), Some(6)), 5);
    assert_eq!(deep_ask_max(3, Some(&DEEP), Some(2)), 3);
    assert_eq!(deep_ask_max(3, Some(&DEEP), Some(0)), 3);
    // a larger normal limit is never lowered
    assert_eq!(
        deep_ask_max(
            6,
            Some(&DeepVerifyConfig {
                max_draft: 4,
                min_match: 8
            }),
            Some(100)
        ),
        6
    );
}

#[uzu_test]
fn shallow_deep_asks_return_the_flag_off_draft() {
    // For every history prefix of a mixed sequence, asking for the deep limit and then planning with a short match
    // must equal asking for the normal limit directly.
    let mut tokens: Vec<u64> = Vec::new();
    let pattern: Vec<u64> = (100..140).collect();
    for round in 0..3u64 {
        tokens.extend(&pattern);
        tokens.extend([900 + round, 901 + round]);
    }
    let high = DeepVerifyConfig {
        max_draft: 7,
        min_match: 1000,
    };
    for end in 4..=tokens.len() {
        let history = &tokens[..end];
        let plain = PromptLookup::new(config(3, 8, 3)).propose_match(history, 3);
        let mut deep = PromptLookup::new(config(3, 8, 3));
        let planned = deep.propose_match(history, deep_ask_max(3, Some(&high), None)).and_then(|(mut draft, len)| {
            plan_lookup_draft(&mut draft, len, 3, 3, Some(&high)).map(|is_deep| {
                assert!(!is_deep);
                (draft, len)
            })
        });
        assert_eq!(planned, plain, "prefix of {end} tokens");
    }
}

/// Greedy decode of a periodic text where the "target" always continues the period: every draft token that equals
/// the true continuation is accepted (the real `trie::accept` walk over a `build_chain` chain). The emitted text is
/// the true continuation either way; deep verify only changes how many passes it takes.
fn simulate_lookup_decode(
    deep: Option<&DeepVerifyConfig>,
    budget: usize,
) -> (Vec<u64>, LookupStats) {
    let period = 24u64;
    let truth = |position: usize| 1000 + (position as u64 % period);
    let mut tokens: Vec<u64> = (0..3 * period as usize).map(truth).collect();
    let target_len = tokens.len() + 96;
    let mut stats = LookupStats::default();
    let mut lookup = PromptLookup::new(config(3, 8, 3));
    while tokens.len() < target_len {
        let root = *tokens.last().unwrap();
        let normal_max = budget - 1;
        let proposal =
            lookup.propose_match(&tokens, deep_ask_max(normal_max, deep, None)).and_then(|(mut draft, len)| {
                plan_lookup_draft(&mut draft, len, normal_max, 3, deep).map(|is_deep| (draft, is_deep))
            });
        let (draft, is_deep) = proposal.expect("a periodic text always has a match");
        let rows = budget.max(draft.len() + 1);
        let (nodes, token_ids, _) = build_chain(root, &draft, rows, 0, tokens.len() as u32, false);
        // The target's sample at row r is the true token after the r-th chain token.
        let outputs: Vec<u64> = (0..rows).map(|row| truth(tokens.len() + row)).collect();
        let real = nodes.iter().position(|node| node.trie_start == u32::MAX).unwrap_or(rows);
        let (indices, _, emitted) = trie::accept(&nodes[..real], &outputs[..real], &token_ids[..real], None).unwrap();
        assert_eq!(indices.len(), emitted.len());
        stats.record(draft.len(), emitted.len() - 1, is_deep);
        tokens.extend(emitted.iter());
    }
    (tokens, stats)
}

#[uzu_test]
fn deep_verify_on_a_repetitive_text_gives_identical_output_and_longer_runs() {
    let budget = 4;
    let (off_tokens, off) = simulate_lookup_decode(None, budget);
    let (on_tokens, on) = simulate_lookup_decode(Some(&DEEP), budget);

    let common = off_tokens.len().min(on_tokens.len());
    assert_eq!(off_tokens[..common], on_tokens[..common], "deep verify must not change the emitted text");

    assert_eq!(off.deep_passes, 0);
    assert!(on.deep_passes > 0, "the repetitive text has long matches, so deep passes must trigger");
    assert!(on.mean_accepted_run() > off.mean_accepted_run(), "{on:?} vs {off:?}");
    assert!(on.passes < off.passes, "longer runs mean fewer passes: {on:?} vs {off:?}");
    // Without the flag no pass can accept more than `budget - 1` tokens.
    assert!(off.accepted_run_histogram[budget..].iter().all(|&count| count == 0));
    assert!(on.accepted_run_histogram[budget..].iter().any(|&count| count > 0));
}

#[uzu_test]
fn deep_chains_fit_the_gdn_verifier_and_keep_the_chain_layout() {
    // 8 rows is the deepest chain; GDN_MAX_TREE_SIZE is 16.
    assert!(DEEP.max_draft + 1 <= crate::backends::common::kernel::delta_net_tree_verify::GDN_MAX_TREE_SIZE as usize);
    let draft: Vec<u64> = (1..=7).collect();
    let (nodes, tokens, seeds) = build_chain(9, &draft, 8, 7, 100, true);
    assert_eq!((nodes.len(), tokens.len(), seeds.as_ref().unwrap().len()), (8, 8, 8));
    assert!(nodes.iter().enumerate().all(|(row, node)| {
        node.trie_start == row as u32
            && node.trie_end == 7
            && node.height == row as u32
            && node.parent == row as i32 - 1
    }));
    assert_eq!(tokens, [9, 1, 2, 3, 4, 5, 6, 7]);
}

#[uzu_test]
fn lookup_stats_record_and_summarise() {
    let mut stats = LookupStats::default();
    assert_eq!(stats.summary(), None);
    stats.record(3, 3, false);
    stats.record(7, 7, true);
    stats.record(7, 20, true); // clamped into the last bucket
    assert_eq!((stats.passes, stats.deep_passes, stats.proposed, stats.accepted), (3, 2, 17, 30));
    assert_eq!((stats.deep_proposed, stats.deep_accepted), (14, 27));
    assert_eq!(stats.accepted_run_histogram, [0, 0, 0, 1, 0, 0, 0, 1, 1]);
    assert!((stats.mean_accepted_run() - 10.0).abs() < 1e-9);
    let summary = stats.summary().unwrap();
    assert!(summary.contains("passes=3") && summary.contains("deep_passes=2"), "{summary}");
    assert!(summary.contains("run_histogram[0..=8+]=[0,0,0,1,0,0,0,1,1]"), "{summary}");
}

fn ramp_caps(
    max_draft: usize,
    steps: usize,
) -> Vec<usize> {
    let mut ramp = DeepRamp::new(max_draft);
    let mut caps = vec![ramp.cap()];
    for _ in 0..steps {
        ramp.observe(ramp.cap(), ramp.cap());
        caps.push(ramp.cap());
    }
    caps
}

#[uzu_test]
fn deep_ramp_grows_to_max_and_stays() {
    assert_eq!(ramp_caps(127, 6), vec![7, 15, 31, 63, 127, 127, 127]);
}

#[uzu_test]
fn deep_ramp_clamps_to_max() {
    assert_eq!(ramp_caps(40, 4), vec![7, 15, 31, 40, 40]);
}

#[uzu_test]
fn deep_ramp_max_below_start() {
    assert_eq!(ramp_caps(5, 2), vec![5, 5, 5]);
    let mut ramp = DeepRamp::new(5);
    ramp.observe(ramp.cap(), 0);
    assert_eq!(ramp.cap(), 5);
}

#[uzu_test]
fn deep_ramp_resets_after_miss_from_any_level() {
    for grows in 0..6 {
        let mut ramp = DeepRamp::new(127);
        for _ in 0..grows {
            ramp.observe(ramp.cap(), ramp.cap());
        }
        ramp.observe(ramp.cap(), 0);
        assert_eq!(ramp.cap(), 7, "after {grows} growth steps");
    }
}

#[uzu_test]
fn deep_ramp_resets_on_partial_short_or_non_lookup_pass() {
    // (draft_len, accepted) observed at cap 15: partial accept, full accept of a draft shorter than the cap (the copy
    // span ran out), and a pass without lookup (DFlash): each resets to the start.
    for (draft_len, accepted) in [(15, 14), (9, 9), (0, 0)] {
        let mut ramp = DeepRamp::new(127);
        ramp.observe(7, 7);
        assert_eq!(ramp.cap(), 15);
        ramp.observe(draft_len, accepted);
        assert_eq!(ramp.cap(), 7, "after ({draft_len}, {accepted})");
    }
}

#[uzu_test]
fn deep_ramp_grows_when_normal_limit_covers_the_cap() {
    // With a large DFlash budget (normal draft limit >= 7) a pass at cap 7 is not deep; it must still grow the cap,
    // or deep verify could never engage. A draft longer than the cap (the normal limit) counts too.
    let mut ramp = DeepRamp::new(127);
    ramp.observe(9, 9);
    assert_eq!(ramp.cap(), 15);
    ramp.observe(15, 15);
    assert_eq!(ramp.cap(), 31);
}

#[uzu_test]
fn deep_ramp_config_keeps_min_match() {
    let base = DeepVerifyConfig {
        max_draft: 63,
        min_match: 6,
    };
    let mut ramp = DeepRamp::new(base.max_draft);
    assert_eq!(
        ramp.config(&base),
        DeepVerifyConfig {
            max_draft: 7,
            min_match: 6
        }
    );
    ramp.observe(ramp.cap(), ramp.cap());
    assert_eq!(
        ramp.config(&base),
        DeepVerifyConfig {
            max_draft: 15,
            min_match: 6
        }
    );
}
