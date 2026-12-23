use half::bf16;
use num_traits::Float;
use uzu_engine_macros::kernel;

use crate::data_type::DataTypeRepr;

#[kernel(ScreenedHeadRowBound)]
#[variants(T, f32, bf16)]
pub fn screened_head_row_bound<T: DataTypeRepr + Float>(
    x: *const T,
    screen: *const f32,
    bound: *const f32,
    x_norm: *mut f32,
    lower_bound: *mut f32,
    vocab_size: u32,
    hidden_size: u32,
    batch_size: u32,
) {
    let (vocab, hidden) = (vocab_size as usize, hidden_size as usize);
    for batch in 0..batch_size as usize {
        let (x, screen, bound) = unsafe {
            (
                std::slice::from_raw_parts(x.add(batch * hidden), hidden),
                std::slice::from_raw_parts(screen.add(batch * vocab), vocab),
                std::slice::from_raw_parts(bound, vocab),
            )
        };
        let (nx, lower) = crate::encodable_block::screened_head::row_bound_reference(
            x.iter().map(|v| v.to_f32().unwrap()),
            screen,
            bound,
        );
        unsafe {
            *x_norm.add(batch) = nx;
            *lower_bound.add(batch) = lower;
        }
    }
}

#[kernel(ScreenedHeadMark)]
pub fn screened_head_mark(
    screen: *const f32,
    bound: *const f32,
    x_norm: *const f32,
    lower_bound: *const f32,
    survivors: *mut u32,
    vocab_size: u32,
    index_base: u32,
    length: u32,
) {
    for position in 0..length as usize {
        let batch = position / vocab_size as usize;
        let row = position - batch * vocab_size as usize;
        let (screen, bound, nx, lower) =
            unsafe { (*screen.add(position), *bound.add(row), *x_norm.add(batch), *lower_bound.add(batch)) };
        let survive = crate::encodable_block::screened_head::survives(screen, bound, nx, lower);
        unsafe {
            *survivors.add(position) = if survive {
                row as u32 + index_base
            } else {
                u32::MAX
            };
        }
    }
}

#[kernel(ScreenedHeadFill)]
#[variants(T, f32, bf16)]
pub fn screened_head_fill<T: DataTypeRepr + Float>(
    logits: *mut T,
    survivors: *const u32,
    length: u32,
) {
    for position in 0..length as usize {
        unsafe {
            if *survivors.add(position) == u32::MAX {
                *logits.add(position) = T::neg_infinity();
            }
        }
    }
}
