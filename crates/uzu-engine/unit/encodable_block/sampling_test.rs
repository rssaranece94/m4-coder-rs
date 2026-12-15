use std::{iter::repeat_with, mem::MaybeUninit};

use futures::executor::block_on;
use num_traits::{Float, NumCast};
use proptest::prelude::*;
use rand::{RngExt, SeedableRng, rngs::SmallRng};
use rand_distr::Normal;
use uzu_engine_macros::uzu_test;

use crate::{
    backends::common::{Backend, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending, Context},
    data_type::{DataType, DataTypeRepr},
    encodable_block::{
        batch_topology::BatchTopology,
        sampling::{Sampling, SamplingMethod},
    },
    tests::proptest::{ComparableTestResults, TestContextes, for_each_context, kernel_data_type},
    utils::dispatch_dtype::dispatch_dtype,
};

struct SamplingTestResults(Vec<u32>);

impl ComparableTestResults for SamplingTestResults {
    fn compare(
        backend: &str,
        actual: &SamplingTestResults,
        reference: &SamplingTestResults,
    ) -> Result<(), TestCaseError> {
        prop_assert_eq!(&actual.0, &reference.0, "{} doesn't match cpu", backend);

        Ok(())
    }
}

fn do_sampling_backend<B: Backend, T: DataTypeRepr + Float>(
    context: &B::Context,
    logits: &[T],
    seeds: Option<&[u64]>,
    bitmask: Option<&[u32]>,
    vocab_size: usize,
    method: &SamplingMethod,
    batch_size: u32,
) -> Result<SamplingTestResults, TestCaseError> {
    let sampling = Sampling::<B>::new(vocab_size as u32, T::data_type());

    let mut command_buffer = context.create_command_buffer(None, None).unwrap();
    let logits_buffer = command_buffer.allocate_constant_from_slice(logits).unwrap();
    let seeds_buffer = seeds.map(|seeds| command_buffer.allocate_constant_from_slice(seeds).unwrap());
    let bitmask_buffer = bitmask.map(|bitmask| command_buffer.allocate_constant_from_slice(bitmask).unwrap());

    let batch_topology = BatchTopology::flat(batch_size);

    let sampled_buffer = sampling
        .encode(
            &logits_buffer,
            seeds_buffer.as_ref(),
            bitmask_buffer.as_ref(),
            None::<&B::GlobalGpuBuffer>, // TODO
            None::<&B::ConstantBuffer>,  // TODO
            &batch_topology,
            (0..batch_size).into(),
            method,
            &mut command_buffer,
        )
        .unwrap();
    drop(logits_buffer);
    drop(seeds_buffer);
    drop(bitmask_buffer);
    block_on(command_buffer.end_encoding().submit().wait_until_completed()).unwrap();

    let sampled = block_on(context.copyout::<u32>(&sampled_buffer)).unwrap();

    Ok(SamplingTestResults(sampled))
}

fn get_data<T: DataTypeRepr + Float>(
    seed: u64,
    batch_size: usize,
    vocab_size: usize,
    bitmask: bool,
    stochastic: bool,
) -> (Box<[T]>, Option<Box<[u64]>>, Option<Box<[u32]>>) {
    let mut rng = SmallRng::seed_from_u64(seed);
    let mean = rng.random_range(-100.0..100.0);
    let std_dev = rng.random_range(24.0..64.0);

    let distribution: Normal<f32> = Normal::new(mean, std_dev).unwrap();
    let mut logits: Box<[MaybeUninit<T>]> = Box::new_uninit_slice(batch_size * vocab_size);
    for logit in logits.iter_mut() {
        logit.write(<T as NumCast>::from(rng.sample(distribution)).unwrap());
    }

    let seeds = stochastic.then(|| repeat_with(|| rng.random::<u64>()).take(batch_size).collect());
    let bitmask = bitmask.then(|| {
        let bitmask_size = vocab_size.div_ceil(u32::BITS as usize);
        let mut bitmask: Box<[MaybeUninit<u32>]> = Box::new_uninit_slice(batch_size * bitmask_size);
        for entry in bitmask.iter_mut() {
            entry.write(rng.random::<u32>());
        }
        unsafe { bitmask.assume_init() }
    });

    (unsafe { logits.assume_init() }, seeds, bitmask)
}

#[derive(Debug, Clone)]
struct SamplingCase {
    data_type: DataType,
    seed: u64,
    batch_size: usize,
    vocab_size: usize,
    bitmask: bool,
    method: SamplingMethod,
}

fn sampling_case() -> impl Strategy<Value = SamplingCase> {
    (kernel_data_type(), any::<u64>().no_shrink(), 1usize..=7, 1usize..=123456, any::<bool>()).prop_flat_map(
        |(data_type, seed, batch_size, vocab_size, bitmask)| {
            let temperature = prop_oneof![Just(None), (0.05f32..=4.0).prop_map(Some),];

            let top_k = prop_oneof![Just(None), (1u32..=vocab_size as u32).prop_map(Some),];

            let top_p = prop_oneof![Just(None), (0.01f32..=1.0).prop_map(Some),];

            let min_p = prop_oneof![Just(None), (0.0f32..=1.0).prop_map(Some),];

            prop_oneof![
                Just(SamplingMethod::Greedy {
                    temperature: None,
                    top_k: None,
                    top_p: None,
                    min_p: None,
                    repetition_penalty: None,
                    suffix_repetition_length: None,
                    presence_penalty: None,
                    frequency_penalty: None,
                }),
                (temperature, top_k, top_p, min_p).prop_map(|(temperature, top_k, top_p, min_p)| {
                    SamplingMethod::Stochastic {
                        temperature,
                        top_k,
                        top_p,
                        min_p,
                        repetition_penalty: None,       // TODO
                        suffix_repetition_length: None, // TODO
                        presence_penalty: None,
                        frequency_penalty: None,
                    }
                },),
            ]
            .prop_map(move |method| SamplingCase {
                data_type,
                seed,
                batch_size,
                vocab_size,
                bitmask,
                method,
            })
        },
    )
}

#[uzu_test]
fn test_sampling_prop() {
    let contextes = TestContextes::new();

    proptest!(|(sampling_case in sampling_case())| {
        dispatch_dtype!(|(T: sampling_case.data_type)| {
            let (logits, seeds, bitmask) = get_data(sampling_case.seed, sampling_case.batch_size, sampling_case.vocab_size, sampling_case.bitmask, matches!(sampling_case.method, SamplingMethod::Stochastic { .. }));

            for_each_context!(contextes, |context: C| do_sampling_backend::<<C as Context>::Backend, T>(
                context,
                logits.as_ref(),
                seeds.as_ref().map(Box::as_ref),
                bitmask.as_ref().map(Box::as_ref),
                sampling_case.vocab_size,
                &sampling_case.method,
                sampling_case.batch_size as u32,
            ))
            .compare_results()?
        });
    });
}

#[uzu_test]
fn default_stochastic_sampling_selects_a_clear_peak_logit() {
    check_default_stochastic_sampling_selects_a_clear_peak_logit().expect("sampler should select the peak token");
}

#[uzu_test]
fn presence_and_frequency_penalties_apply_to_greedy_and_stochastic_sampling() {
    check_presence_and_frequency_penalties().expect("penalties should apply on greedy and stochastic paths");
}

fn check_presence_and_frequency_penalties() -> Result<(), TestCaseError> {
    let contextes = TestContextes::new();
    let logits = [10.0f32, 9.0, 8.0];
    let ring = [0u32, 2, 0, 0];
    let token_ids = [0u32];
    let seeds = [42u64];

    for method in [
        SamplingMethod::Greedy {
            temperature: None,
            top_k: None,
            top_p: None,
            min_p: None,
            repetition_penalty: None,
            suffix_repetition_length: Some(2),
            presence_penalty: Some(1.5),
            frequency_penalty: Some(0.5),
        },
        SamplingMethod::Stochastic {
            temperature: Some(0.1),
            top_k: Some(1),
            top_p: None,
            min_p: None,
            repetition_penalty: None,
            suffix_repetition_length: Some(2),
            presence_penalty: Some(1.5),
            frequency_penalty: Some(0.5),
        },
    ] {
        for_each_context!(contextes, |context: C| {
            let sampling = Sampling::<<C as Context>::Backend>::new(3, DataType::F32);
            let mut command_buffer = context.create_command_buffer(None, None).unwrap();
            let logits = command_buffer.allocate_constant_from_slice(&logits).unwrap();
            let ring = command_buffer.allocate_constant_from_slice(&ring).unwrap();
            let token_ids = command_buffer.allocate_constant_from_slice(&token_ids).unwrap();
            let seeds_buffer = matches!(method, SamplingMethod::Stochastic { .. })
                .then(|| command_buffer.allocate_constant_from_slice(&seeds).unwrap());
            let output = sampling
                .encode(
                    &logits,
                    seeds_buffer.as_ref(),
                    None::<&<<C as Context>::Backend as Backend>::GlobalGpuBuffer>,
                    Some(&ring),
                    Some(&token_ids),
                    &BatchTopology::flat(1),
                    (0..1).into(),
                    &method,
                    &mut command_buffer,
                )
                .unwrap();
            drop(logits);
            drop(ring);
            drop(token_ids);
            drop(seeds_buffer);
            block_on(command_buffer.end_encoding().submit().wait_until_completed()).unwrap();
            let sampled = block_on(context.copyout::<u32>(&output)).unwrap();
            assert_eq!(sampled, [1], "presence/frequency penalties should lower token 0");
            Ok::<_, TestCaseError>(SamplingTestResults(sampled))
        })
        .compare_results()
        .unwrap();
    }
    Ok(())
}

#[uzu_test]
fn penalties_with_empty_context_do_not_panic() {
    check_empty_context_penalties().expect("empty penalty context should be safe");
}

fn check_empty_context_penalties() -> Result<(), TestCaseError> {
    let contextes = TestContextes::new();
    let logits = [4.0f32, 3.0, 2.0];
    let method = SamplingMethod::Greedy {
        temperature: None,
        top_k: None,
        top_p: None,
        min_p: None,
        repetition_penalty: None,
        suffix_repetition_length: None,
        presence_penalty: Some(1.5),
        frequency_penalty: Some(0.5),
    };
    for_each_context!(contextes, |context: C| {
        let result = do_sampling_backend::<<C as Context>::Backend, f32>(
            context,
            &logits,
            None,
            None,
            logits.len(),
            &method,
            1,
        )
        .unwrap();
        assert_eq!(result.0, [0]);
        Ok::<_, TestCaseError>(result)
    })
    .compare_results()
    .unwrap();
    Ok(())
}

fn check_default_stochastic_sampling_selects_a_clear_peak_logit() -> Result<(), TestCaseError> {
    let contextes = TestContextes::new();
    let logits = [-1000.0f32, 1000.0, -1000.0];
    let seeds = [42u64];
    let method = SamplingMethod::Stochastic {
        temperature: Some(0.7),
        top_k: None,
        top_p: Some(0.95),
        min_p: None,
        repetition_penalty: None,
        suffix_repetition_length: None,
        presence_penalty: None,
        frequency_penalty: None,
    };

    for_each_context!(contextes, |context: C| {
        let result = do_sampling_backend::<<C as Context>::Backend, f32>(
            context, &logits, Some(&seeds), None, logits.len(), &method, 1,
        )
        .unwrap_or_else(|error| panic!("sampling failed: {error}"));
        assert_eq!(result.0, [1], "expected clear peak token 1");
        Ok::<_, TestCaseError>(result)
    })
    .compare_results()?;
    Ok(())
}
