//! Greedy tie rule: plain decode and speculative verify must pick the same token for the same logits, including
//! exact ties and values that only tie after bf16 rounding.
//!
//! Rule (all backends): the lowest vocabulary index wins among equal maxima.
//!   - CPU:   `backends/cpu/kernel/sampling/unified_sampling.rs` (`max_by(... .then(b.0.cmp(&a.0)))`)
//!   - Metal: `backends/metal/kernel/common/logit.h` (`Logit::operator>`) used by `unified_sampling.metal`
//!            and by `reduce_row_argmax` in `mtp_verify.metal`.
//! Decode and verify both go through `Sampling::encode` -> `UnifiedSampling`, so the only difference between them is
//! the number of rows per dispatch; these tests pin that this makes no difference.

use std::fmt::Debug;

use futures::executor::block_on;
use half::bf16;
use num_traits::Float;
use uzu_engine_macros::uzu_test;

use crate::{
    backends::common::{
        Backend, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending, Context,
        gpu_types::trie::TrieNode,
    },
    data_type::DataTypeRepr,
    encodable_block::{
        batch_topology::BatchTopology,
        sampling::{Sampling, SamplingMethod},
    },
    tests::helpers::{buffer_to_vec, create_buffer_with_data, for_each_backend},
    trie::accept,
};

const VOCAB_SIZE: usize = 37;

/// Each case lists `(index, value)` overrides on top of a `-8.0` floor. The expected winner is computed per data
/// type from the stored values, because values such as 2.001 and 2.0 tie in bf16 but not in f32.
fn cases() -> Vec<Vec<(usize, f32)>> {
    vec![
        // exact ties in the middle and at the end (winner: 5)
        vec![(5, 3.0), (9, 3.0), (30, 3.0)],
        // tie between the first and the last index (winner: 0)
        vec![(0, 1.5), (VOCAB_SIZE - 1, 1.5)],
        // everything equal (winner: 0)
        (0..VOCAB_SIZE).map(|index| (index, 0.25)).collect(),
        // negative maxima (winner: 4)
        vec![(11, -2.0), (4, -2.0), (20, -3.0)],
        // distinct in f32 but equal after bf16 rounding: 2.0 / 2.001 / 1.999 all round to 2.0 in bf16
        // (bf16 winner: 3, f32 winner: 20)
        vec![(20, 2.001), (3, 2.0), (7, 1.999)],
        // same, with the lower index holding the slightly larger f32 value (winner: 2 in both)
        vec![(2, 2.001), (31, 2.0)],
        // a clear winner must still win over earlier ties (winner: 33)
        vec![(1, 4.0), (2, 4.0), (33, 4.5)],
    ]
}

/// Reference rule on the stored values: the highest value, the lowest index among equals.
fn lowest_index_argmax<T: Float>(row: &[T]) -> u32 {
    let mut best = 0;
    for (index, value) in row.iter().enumerate() {
        if *value > row[best] {
            best = index;
        }
    }
    best as u32
}

fn rows<T: DataTypeRepr + Float>() -> (Vec<T>, Vec<u32>) {
    let mut logits = Vec::new();
    let mut expected = Vec::new();
    for overrides in cases() {
        let mut row = vec![-8.0f32; VOCAB_SIZE];
        for (index, value) in overrides {
            row[index] = value;
        }
        let row: Vec<T> = row.into_iter().map(|value| T::from(value).unwrap()).collect();
        expected.push(lowest_index_argmax(&row));
        logits.extend(row);
    }
    (logits, expected)
}

fn sample<B: Backend, T: DataTypeRepr + Float + Debug>(
    context: &B::Context,
    logits: &[T],
    first_row: u32,
    row_count: u32,
    method: &SamplingMethod,
) -> Vec<u32> {
    let sampling = Sampling::<B>::new(VOCAB_SIZE as u32, T::data_type());
    let total_rows = (logits.len() / VOCAB_SIZE) as u32;
    let topology = BatchTopology::<B>::flat(total_rows);
    let logits = create_buffer_with_data::<B, T>(context, logits);
    let mut command_buffer = context.create_command_buffer(None, None).unwrap();
    let output = sampling
        .encode(
            &logits,
            None::<&B::GlobalGpuBuffer>,
            None::<&B::GlobalGpuBuffer>,
            None::<&B::GlobalGpuBuffer>,
            None::<&B::GlobalGpuBuffer>,
            &topology,
            (first_row..first_row + row_count).into(),
            method,
            &mut command_buffer,
        )
        .unwrap();
    block_on(command_buffer.end_encoding().submit().wait_until_completed()).unwrap();
    buffer_to_vec::<B, u32>(context, &output)
}

fn top_k_one() -> SamplingMethod {
    SamplingMethod::Greedy {
        temperature: None,
        top_k: Some(1),
        top_p: None,
        min_p: None,
        repetition_penalty: None,
        suffix_repetition_length: None,
        presence_penalty: None,
        frequency_penalty: None,
    }
}

fn check_decode_equals_verify<B: Backend, T: DataTypeRepr + Float + Debug>() {
    let context = block_on(B::Context::new()).unwrap();
    let (logits, expected) = rows::<T>();
    let rows = expected.len();
    for method in [SamplingMethod::GREEDY, top_k_one()] {
        // verify: every row in one dispatch
        let verify = sample::<B, T>(&context, &logits, 0, rows as u32, &method);
        assert_eq!(verify, expected, "verify batch, method={method:?}");

        // decode: one row at a time, each through its own single-row dispatch
        let decode: Vec<u32> = (0..rows)
            .map(|row| sample::<B, T>(&context, &logits[row * VOCAB_SIZE..(row + 1) * VOCAB_SIZE], 0, 1, &method)[0])
            .collect();
        assert_eq!(decode, verify, "decode vs verify, method={method:?}");

        // verify of only the rows after the root of a draft chain (a shorter batch of the same logits)
        let tail = sample::<B, T>(&context, &logits[2 * VOCAB_SIZE..], 0, rows as u32 - 2, &method);
        assert_eq!(tail, expected[2..], "verify tail rows, method={method:?}");
    }
}

#[uzu_test]
fn greedy_ties_decode_equals_verify_f32() {
    assert_eq!(rows::<f32>().1, [5, 0, 0, 4, 20, 2, 33]);
    for_each_backend!(|B| check_decode_equals_verify::<B, f32>());
}

#[uzu_test]
fn greedy_ties_decode_equals_verify_bf16() {
    assert_eq!(rows::<bf16>().1, [5, 0, 0, 4, 3, 2, 33], "bf16 rounding creates the extra ties");
    for_each_backend!(|B| check_decode_equals_verify::<B, bf16>());
}

/// Feeding the verify argmax of a tied-logit chain through `trie::accept` accepts exactly the drafts a plain decode
/// would have produced: the draft is built from per-row decode picks, so the whole chain must be accepted.
fn check_accept_chain<B: Backend, T: DataTypeRepr + Float + Debug>() {
    let context = block_on(B::Context::new()).unwrap();
    let (logits, _) = rows::<T>();
    let rows = logits.len() / VOCAB_SIZE;
    let decode: Vec<u64> = (0..rows)
        .map(|row| {
            sample::<B, T>(&context, &logits[row * VOCAB_SIZE..(row + 1) * VOCAB_SIZE], 0, 1, &SamplingMethod::GREEDY)
                [0] as u64
        })
        .collect();
    let verify: Vec<u64> =
        sample::<B, T>(&context, &logits, 0, rows as u32, &SamplingMethod::GREEDY).into_iter().map(u64::from).collect();
    assert_eq!(decode, verify);

    let nodes: Vec<TrieNode> = (0..rows)
        .map(|index| TrieNode {
            trie_start: index as u32,
            trie_end: rows as u32 - 1,
            height: index as u32,
            parent: index as i32 - 1,
        })
        .collect();
    // input row 0 is the root token; input row i+1 is the draft for decode pick i
    let input_tokens: Vec<u32> =
        std::iter::once(0).chain(decode.iter().map(|&token| token as u32)).take(rows).collect();
    let (indices, _, outputs) = accept(&nodes, &verify, &input_tokens, None).unwrap();
    assert_eq!(indices.len(), rows, "every draft equal to the decode pick must be accepted");
    assert_eq!(outputs.to_vec(), decode);

    // a draft that differs from the decode pick only on the tie-losing index is rejected at that row
    let mut wrong = input_tokens.clone();
    wrong[3] = (decode[2] as u32 + 1) % VOCAB_SIZE as u32;
    let (indices, _, _) = accept(&nodes, &verify, &wrong, None).unwrap();
    assert_eq!(indices.len(), 3);
}

#[uzu_test]
fn greedy_ties_accept_chain() {
    for_each_backend!(|B| {
        check_accept_chain::<B, f32>();
        check_accept_chain::<B, bf16>();
    });
}
