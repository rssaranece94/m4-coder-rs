//! Minimal safe wrappers over Apple's Accelerate framework for the ANE prefill's CPU attention.
//!
//! Accelerate ships with macOS and is linked as a system framework (no crate). `cblas_sgemm` runs on the CPU's
//! AMX matrix unit; `vvexpf` and the `vDSP_*` row helpers are vectorised. Every wrapper checks slice bounds for the
//! dimensions and strides it is given before calling into C, so a shape bug is an error, never an out-of-bounds read.

use super::AneError;

const CBLAS_ROW_MAJOR: i32 = 101;
const CBLAS_NO_TRANS: i32 = 111;
const CBLAS_TRANS: i32 = 112;

#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    fn cblas_sgemm(
        order: i32,
        trans_a: i32,
        trans_b: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );
    fn vvexpf(
        y: *mut f32,
        x: *const f32,
        n: *const i32,
    );
    fn vDSP_maxv(
        a: *const f32,
        ia: isize,
        c: *mut f32,
        n: usize,
    );
    fn vDSP_sve(
        a: *const f32,
        ia: isize,
        c: *mut f32,
        n: usize,
    );
    fn vDSP_vsadd(
        a: *const f32,
        ia: isize,
        b: *const f32,
        c: *mut f32,
        ic: isize,
        n: usize,
    );
    fn vDSP_vsmul(
        a: *const f32,
        ia: isize,
        b: *const f32,
        c: *mut f32,
        ic: isize,
        n: usize,
    );
}

fn to_i32(
    value: usize,
    what: &str,
) -> Result<i32, AneError> {
    i32::try_from(value).map_err(|_| AneError::ShapeMismatch(format!("sgemm {what}={value} exceeds i32")))
}

/// Elements a row-major `rows x cols` matrix with leading dimension `ld` spans (0 when empty).
fn span(
    rows: usize,
    cols: usize,
    ld: usize,
) -> Option<usize> {
    if rows == 0 || cols == 0 {
        return Some(0);
    }
    (rows - 1).checked_mul(ld)?.checked_add(cols)
}

/// Row-major `C[m x n] = alpha * A[m x k] * op(B) + beta * C`, where `op(B)` is `B[k x n]` or, with `trans_b`,
/// the transpose of `B[n x k]`. Leading dimensions are in elements.
#[allow(clippy::too_many_arguments)]
pub(crate) fn sgemm(
    trans_b: bool,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &[f32],
    lda: usize,
    b: &[f32],
    ldb: usize,
    beta: f32,
    c: &mut [f32],
    ldc: usize,
) -> Result<(), AneError> {
    let (b_rows, b_cols) = if trans_b {
        (n, k)
    } else {
        (k, n)
    };
    let fits = |len: usize, rows: usize, cols: usize, ld: usize| {
        ld >= cols.max(1) && span(rows, cols, ld).is_some_and(|s| s <= len)
    };
    if !fits(a.len(), m, k, lda) || !fits(b.len(), b_rows, b_cols, ldb) || !fits(c.len(), m, n, ldc) {
        return Err(AneError::ShapeMismatch(format!(
            "sgemm m={m} n={n} k={k} trans_b={trans_b}: a={} (lda {lda}), b={} (ldb {ldb}), c={} (ldc {ldc}) too small",
            a.len(),
            b.len(),
            c.len()
        )));
    }
    if m == 0 || n == 0 {
        return Ok(());
    }
    let (m32, n32, k32) = (to_i32(m, "m")?, to_i32(n, "n")?, to_i32(k, "k")?);
    let (lda32, ldb32, ldc32) = (to_i32(lda, "lda")?, to_i32(ldb, "ldb")?, to_i32(ldc, "ldc")?);
    let trans = if trans_b {
        CBLAS_TRANS
    } else {
        CBLAS_NO_TRANS
    };
    // SAFETY: the bounds check above guarantees every element the row-major GEMM touches is inside its slice;
    // `c` is a unique borrow, so it does not alias `a` or `b`.
    unsafe {
        cblas_sgemm(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,
            trans,
            m32,
            n32,
            k32,
            alpha,
            a.as_ptr(),
            lda32,
            b.as_ptr(),
            ldb32,
            beta,
            c.as_mut_ptr(),
            ldc32,
        );
    }
    Ok(())
}

/// Numerically stable in-place softmax numerator: `x[i] = exp(x[i] - max(x))`; returns `sum(x)`. Empty input
/// returns 0.
pub(crate) fn exp_shifted_in_place(x: &mut [f32]) -> Result<f32, AneError> {
    if x.is_empty() {
        return Ok(0.0);
    }
    let n = to_i32(x.len(), "n")?;
    let (mut max, mut sum) = (0.0f32, 0.0f32);
    // SAFETY: every call reads/writes exactly `x.len()` contiguous elements of `x` (stride 1); `vvexpf` and
    // `vDSP_vsadd` are documented to allow in-place operation.
    let (p, len) = (x.as_mut_ptr(), x.len());
    unsafe {
        vDSP_maxv(p, 1, &mut max, len);
        let shift = -max;
        vDSP_vsadd(p, 1, &shift, p, 1, len);
        vvexpf(p, p, &n);
        vDSP_sve(p, 1, &mut sum, len);
    }
    Ok(sum)
}

/// `x[i] *= factor` in place.
pub(crate) fn scale_in_place(
    x: &mut [f32],
    factor: f32,
) {
    if x.is_empty() {
        return;
    }
    // SAFETY: reads/writes exactly `x.len()` contiguous elements; `vDSP_vsmul` allows in-place operation.
    unsafe { vDSP_vsmul(x.as_ptr(), 1, &factor, x.as_mut_ptr(), 1, x.len()) }
}
