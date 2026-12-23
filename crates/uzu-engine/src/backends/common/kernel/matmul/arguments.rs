use super::{MatmulOutput, matmul_a::MatmulA, matmul_b::MatmulB};
use crate::backends::common::{Backend, BufferMut, BufferRef};

pub struct MatmulArguments<
    'd,
    B: Backend,
    TA: BufferRef<Backend = B>,
    TB: BufferRef<Backend = B>,
    TD: BufferMut<Backend = B>,
    TI: BufferRef<Backend = B>,
> {
    pub a: MatmulA<TA>,
    pub b: MatmulB<TB>,
    pub b_leading_dimension: Option<u32>,
    pub b_transpose: bool,
    pub output: MatmulOutput<'d, B, TD>,
    pub gather: Option<MatmulGather<TI>>,
    pub m: u32,
    pub n: u32,
    pub k: u32,
}

#[derive(Clone, Copy)]
pub struct MatmulGather<TI> {
    pub indices: TI,
    pub first_row: u32,
    pub row_count: u32,
    /// `false`: `indices` holds one list per input row (`[m, n]`, entry `row * n + col`). `true`: one list `[n]` is
    /// shared by all input rows (entry `col`); only backends that reproduce the non-gathered tiling for the same `m`
    /// support it (microfloat GEMV for `m <= 8`; any GEMV for `m == 1`, where both layouts coincide).
    pub shared: bool,
}
