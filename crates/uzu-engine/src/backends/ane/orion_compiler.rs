//! Orion MIL template compiler & cache (`S in {64, 256, 512}`) with BLOBFILE delta reload support.
//!
//! Compiles each static MIL graph template ONCE per bucketed sequence length `S`, avoiding
//! AppleNeuralEngine's ~119-compilations-per-process limit even across 1,000+ evaluations.

use std::{
    collections::{HashMap, HashSet},
    sync::{Arc, Condvar, Mutex},
};

use half::f16;

use super::{ANE_SEQ_BUCKETS, AneError, iosurface_bridge::AneIoSurface, runtime::AneCompiledModel};

/// Output-row alignment of every ANE 1x1 linear. The ANE computed a short output tail wrongly: 2048->3088 at
/// S=256 (LFM3's qkvg width, whose last 16 rows are the per-head gates) got rows 3072..3088 wrong, and 3080
/// failed the same way, while widths that are multiples of 64 were exact (measured on M3 Pro, macOS 26.7).
/// Templates are compiled at the padded width; weight rows past `out_c` are zero and output rows past `out_c`
/// are never read.
pub const ANE_LINEAR_ROW_ALIGN: usize = 64;

/// Rows the ANE runs for a linear with `out_c` outputs: `out_c` rounded up to [`ANE_LINEAR_ROW_ALIGN`].
pub fn ane_linear_rows(out_c: usize) -> usize {
    out_c.next_multiple_of(ANE_LINEAR_ROW_ALIGN)
}

/// Allocates a channel-first FP16 surface for a linear weight `[rows, cols]` or output `[rows, seq]`, with room
/// for [`ane_linear_rows`]`(rows)` rows. Rows past `rows` are zeroed, so padded weight rows contribute nothing.
pub fn new_linear_surface(
    rows: usize,
    cols: usize,
) -> Result<AneIoSurface, AneError> {
    let surf = AneIoSurface::new_fp16_channel_first(ane_linear_rows(rows), cols)?;
    surf.write_f16(|dst| dst[rows * cols..].fill(f16::ZERO))?;
    Ok(surf)
}

/// Errors unless `surf` holds at least `rows x cols` FP16 values.
fn require_fp16_capacity(
    surf: &AneIoSurface,
    rows: usize,
    cols: usize,
    what: &str,
) -> Result<(), AneError> {
    let bytes = rows
        .checked_mul(cols)
        .and_then(|e| e.checked_mul(std::mem::size_of::<f16>()))
        .ok_or_else(|| AneError::ShapeMismatch(format!("{what} shape {rows}x{cols} overflows usize")))?;
    if surf.byte_len() < bytes {
        return Err(AneError::ShapeMismatch(format!(
            "{what} surface holds {} bytes, needs {bytes} ({rows}x{cols} fp16, rows padded to {ANE_LINEAR_ROW_ALIGN}); \
             allocate it with new_linear_surface",
            surf.byte_len()
        )));
    }
    Ok(())
}

/// Rounds `seq_len` up to the smallest Orion bucket in `{64, 256, 512}` (clamped to 512).
pub fn choose_seq_bucket(seq_len: u32) -> u32 {
    for &bucket in &ANE_SEQ_BUCKETS {
        if seq_len <= bucket {
            return bucket;
        }
    }
    512
}

/// Builds a 128-byte MIL `BLOBFILE` payload wrapping FP16 weights for ANE 1x1 conv templates.
#[cfg(test)]
pub fn build_fp16_blobfile(weights: &[f16]) -> Vec<u8> {
    let data_bytes = std::mem::size_of_val(weights);
    let mut buf = vec![0u8; 128 + data_bytes];
    buf[0] = 0x01;
    buf[4] = 0x02;
    buf[64] = 0xEF;
    buf[65] = 0xBE;
    buf[66] = 0xAD;
    buf[67] = 0xDE;
    buf[68] = 0x01;
    buf[72..76].copy_from_slice(&(data_bytes as u32).to_le_bytes());
    buf[80..84].copy_from_slice(&128u32.to_le_bytes());
    for (i, &w) in weights.iter().enumerate() {
        let off = 128 + i * 2;
        buf[off..off + 2].copy_from_slice(&w.to_le_bytes());
    }
    buf
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OrionTemplateKey {
    /// Dynamic 1x1 projection: `y [1, out_c, 1, S] = W [1, 1, out_c, in_c] @ x [1, in_c, 1, S]`.
    Linear1x1 {
        in_c: u32,
        out_c: u32,
        seq_bucket: u32,
    },
    /// Fused LFM3 SwiGLU MLP block inside M4 ANE 32 MB SRAM:
    /// `up = W_up @ x`, `gate = W_gate @ x`, `y = W_down @ (up * silu(gate))`.
    #[cfg(test)]
    SwiGluMlp {
        model_dim: u32,
        hidden_dim: u32,
        seq_bucket: u32,
    },
    /// Static BLOBFILE 1x1 conv template for Orion disk-patch delta reload.
    #[cfg(test)]
    Conv1x1Static {
        in_c: u32,
        out_c: u32,
        seq_bucket: u32,
    },
}

/// Generates MIL 1.3 text for dynamic `[1, in_c, 1, S]` channel-first linear projection.
/// Alphabetical input naming (`a_x` < `b_w`) locks exact symbol order `(0: a_x, 1: b_w)`.
fn mil_linear_1x1(
    in_c: u32,
    out_c: u32,
    s: u32,
) -> String {
    format!(
        "program(1.3)\n\
         [buildInfo = dict<string, string>({{{{\"coremlc-component-MIL\", \"3510.2.1\"}}, {{\"coremlc-version\", \"3505.4.1\"}}, {{\"coremltools-component-milinternal\", \"\"}}, {{\"coremltools-version\", \"9.0\"}}}})]\n\
         {{\n\
             func main<ios18>(tensor<fp16, [1, {in_c}, 1, {s}]> a_x, tensor<fp16, [1, 1, {out_c}, {in_c}]> b_w) {{\n\
                 tensor<int32, [4]> sh_x = const()[name=string(\"sh_x\"), val=tensor<int32, [4]>([1, 1, {in_c}, {s}])];\n\
                 tensor<fp16, [1, 1, {in_c}, {s}]> xr = reshape(shape=sh_x, x=a_x)[name=string(\"rx\")];\n\
                 bool tx = const()[name=string(\"tx\"), val=bool(false)];\n\
                 bool ty = const()[name=string(\"ty\"), val=bool(false)];\n\
                 tensor<fp16, [1, 1, {out_c}, {s}]> yr = matmul(transpose_x=tx, transpose_y=ty, x=b_w, y=xr)[name=string(\"mm\")];\n\
                 tensor<int32, [4]> sh_y = const()[name=string(\"sh_y\"), val=tensor<int32, [4]>([1, {out_c}, 1, {s}])];\n\
                 tensor<fp16, [1, {out_c}, 1, {s}]> y = reshape(shape=sh_y, x=yr)[name=string(\"ry\")];\n\
             }} -> (y);\n\
         }}\n"
    )
}

/// Generates MIL 1.3 text for fused SwiGLU MLP block (`a_x`, `b_w_up`, `c_w_gate`, `d_w_down`).
/// Alphabetical input naming locks indices `0: a_x, 1: b_w_up, 2: c_w_gate, 3: d_w_down`.
#[cfg(test)]
fn mil_swiglu_mlp(
    model_dim: u32,
    hidden_dim: u32,
    s: u32,
) -> String {
    format!(
        "program(1.3)\n\
         [buildInfo = dict<string, string>({{{{\"coremlc-component-MIL\", \"3510.2.1\"}}, {{\"coremlc-version\", \"3505.4.1\"}}, {{\"coremltools-component-milinternal\", \"\"}}, {{\"coremltools-version\", \"9.0\"}}}})]\n\
         {{\n\
             func main<ios18>(\n\
                 tensor<fp16, [1, {model_dim}, 1, {s}]> a_x,\n\
                 tensor<fp16, [1, 1, {hidden_dim}, {model_dim}]> b_w_up,\n\
                 tensor<fp16, [1, 1, {hidden_dim}, {model_dim}]> c_w_gate,\n\
                 tensor<fp16, [1, 1, {model_dim}, {hidden_dim}]> d_w_down\n\
             ) {{\n\
                 tensor<int32, [4]> sh_x = const()[name=string(\"sh_x\"), val=tensor<int32, [4]>([1, 1, {model_dim}, {s}])];\n\
                 tensor<fp16, [1, 1, {model_dim}, {s}]> xr = reshape(shape=sh_x, x=a_x)[name=string(\"rx\")];\n\
                 bool tx = const()[name=string(\"tx\"), val=bool(false)];\n\
                 bool ty = const()[name=string(\"ty\"), val=bool(false)];\n\
                 tensor<fp16, [1, 1, {hidden_dim}, {s}]> up = matmul(transpose_x=tx, transpose_y=ty, x=b_w_up, y=xr)[name=string(\"mm_up\")];\n\
                 tensor<fp16, [1, 1, {hidden_dim}, {s}]> gt = matmul(transpose_x=tx, transpose_y=ty, x=c_w_gate, y=xr)[name=string(\"mm_gt\")];\n\
                 tensor<int32, [4]> sh_h = const()[name=string(\"sh_h\"), val=tensor<int32, [4]>([1, {hidden_dim}, 1, {s}])];\n\
                 tensor<fp16, [1, {hidden_dim}, 1, {s}]> up_c = reshape(shape=sh_h, x=up)[name=string(\"ru\")];\n\
                 tensor<fp16, [1, {hidden_dim}, 1, {s}]> gt_c = reshape(shape=sh_h, x=gt)[name=string(\"rg\")];\n\
                 tensor<fp16, [1, {hidden_dim}, 1, {s}]> sig = sigmoid(x=gt_c)[name=string(\"sig\")];\n\
                 tensor<fp16, [1, {hidden_dim}, 1, {s}]> act = mul(x=gt_c, y=sig)[name=string(\"silu\")];\n\
                 tensor<fp16, [1, {hidden_dim}, 1, {s}]> prod_c = mul(x=up_c, y=act)[name=string(\"mul\")];\n\
                 tensor<int32, [4]> sh_p = const()[name=string(\"sh_p\"), val=tensor<int32, [4]>([1, 1, {hidden_dim}, {s}])];\n\
                 tensor<fp16, [1, 1, {hidden_dim}, {s}]> prod = reshape(shape=sh_p, x=prod_c)[name=string(\"rp\")];\n\
                 tensor<fp16, [1, 1, {model_dim}, {s}]> yr = matmul(transpose_x=tx, transpose_y=ty, x=d_w_down, y=prod)[name=string(\"mm_dn\")];\n\
                 tensor<int32, [4]> sh_y = const()[name=string(\"sh_y\"), val=tensor<int32, [4]>([1, {model_dim}, 1, {s}])];\n\
                 tensor<fp16, [1, {model_dim}, 1, {s}]> y = reshape(shape=sh_y, x=yr)[name=string(\"ry\")];\n\
             }} -> (y);\n\
         }}\n"
    )
}

#[cfg(test)]
fn mil_conv1x1_static(
    in_c: u32,
    out_c: u32,
    s: u32,
) -> String {
    format!(
        "program(1.3)\n\
         [buildInfo = dict<string, string>({{{{\"coremlc-component-MIL\", \"3510.2.1\"}}, {{\"coremlc-version\", \"3505.4.1\"}}, {{\"coremltools-component-milinternal\", \"\"}}, {{\"coremltools-version\", \"9.0\"}}}})]\n\
         {{\n\
             func main<ios18>(tensor<fp16, [1, {in_c}, 1, {s}]> x) {{\n\
                 string pt = const()[name=string(\"pt\"), val=string(\"valid\")];\n\
                 tensor<int32, [2]> st = const()[name=string(\"st\"), val=tensor<int32, [2]>([1,1])];\n\
                 tensor<int32, [4]> pd = const()[name=string(\"pd\"), val=tensor<int32, [4]>([0,0,0,0])];\n\
                 tensor<int32, [2]> dl = const()[name=string(\"dl\"), val=tensor<int32, [2]>([1,1])];\n\
                 int32 gr = const()[name=string(\"gr\"), val=int32(1)];\n\
                 tensor<fp16, [{out_c}, {in_c}, 1, 1]> W = const()[name=string(\"W\"), val=tensor<fp16, [{out_c}, {in_c}, 1, 1]>(BLOBFILE(path=string(\"@model_path/weights/w.bin\"), offset=uint64(64)))];\n\
                 tensor<fp16, [1, {out_c}, 1, {s}]> y = conv(dilations=dl, groups=gr, pad=pd, pad_type=pt, strides=st, weight=W, x=x)[name=string(\"c\")];\n\
             }} -> (y);\n\
         }}\n"
    )
}

/// Single-flight keyed cache: at most one thread builds a value per key; concurrent callers wait
/// and reuse the winner's value (a failed build is retried by the next waiter).
struct SingleFlight<K, V> {
    values: Mutex<HashMap<K, V>>,
    inflight: Mutex<HashSet<K>>,
    done: Condvar,
}

impl<K, V> Default for SingleFlight<K, V> {
    fn default() -> Self {
        Self {
            values: Mutex::new(HashMap::new()),
            inflight: Mutex::new(HashSet::new()),
            done: Condvar::new(),
        }
    }
}

/// Removes the key from the in-flight set and wakes waiters, even if the build panics.
struct InflightGuard<'a, K: Copy + Eq + std::hash::Hash, V> {
    flight: &'a SingleFlight<K, V>,
    key: K,
}

impl<K: Copy + Eq + std::hash::Hash, V> Drop for InflightGuard<'_, K, V> {
    fn drop(&mut self) {
        self.flight.inflight.lock().unwrap_or_else(|e| e.into_inner()).remove(&self.key);
        self.flight.done.notify_all();
    }
}

impl<K: Copy + Eq + std::hash::Hash, V: Clone> SingleFlight<K, V> {
    fn get_or_build<E>(
        &self,
        key: K,
        build: impl FnOnce() -> Result<V, E>,
    ) -> Result<V, E> {
        loop {
            if let Some(v) = self.values.lock().unwrap_or_else(|e| e.into_inner()).get(&key) {
                return Ok(v.clone());
            }
            let mut inflight = self.inflight.lock().unwrap_or_else(|e| e.into_inner());
            if inflight.contains(&key) {
                drop(self.done.wait_while(inflight, |set| set.contains(&key)).unwrap_or_else(|e| e.into_inner()));
                continue;
            }
            inflight.insert(key);
            drop(inflight);
            let _guard = InflightGuard {
                flight: self,
                key,
            };
            // Re-check: the previous owner may have inserted between our miss and our claim.
            if let Some(v) = self.values.lock().unwrap_or_else(|e| e.into_inner()).get(&key) {
                return Ok(v.clone());
            }
            let built = build()?;
            return Ok(self.values.lock().unwrap_or_else(|e| e.into_inner()).entry(key).or_insert(built).clone());
        }
    }
}

/// Thread-safe Orion compiled template cache with bounded total compilation count.
#[derive(Default)]
pub struct OrionTemplateCache {
    models: SingleFlight<OrionTemplateKey, Arc<Mutex<AneCompiledModel>>>,
    compile_count: Mutex<usize>,
}

impl OrionTemplateCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn compile_count(&self) -> usize {
        *self.compile_count.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn get_or_compile_with(
        &self,
        key: OrionTemplateKey,
        compile: impl FnOnce() -> Result<AneCompiledModel, AneError>,
    ) -> Result<Arc<Mutex<AneCompiledModel>>, AneError> {
        self.models.get_or_build(key, || {
            let compiled = Arc::new(Mutex::new(compile()?));
            *self.compile_count.lock().unwrap_or_else(|e| e.into_inner()) += 1;
            Ok(compiled)
        })
    }

    pub fn get_or_compile_linear_1x1(
        &self,
        in_c: u32,
        out_c: u32,
        seq_bucket: u32,
    ) -> Result<Arc<Mutex<AneCompiledModel>>, AneError> {
        // Compile at the padded width (see `ANE_LINEAR_ROW_ALIGN`); widths that pad alike share one template.
        let out_c = u32::try_from(ane_linear_rows(out_c as usize))
            .map_err(|_| AneError::ShapeMismatch(format!("linear width {out_c} overflows when padded")))?;
        let key = OrionTemplateKey::Linear1x1 {
            in_c,
            out_c,
            seq_bucket,
        };
        self.get_or_compile_with(key, || {
            let mil = mil_linear_1x1(in_c, out_c, seq_bucket);
            AneCompiledModel::compile_and_load(&mil, &[])
        })
    }

    #[cfg(test)]
    pub fn get_or_compile_swiglu_mlp(
        &self,
        model_dim: u32,
        hidden_dim: u32,
        seq_bucket: u32,
    ) -> Result<Arc<Mutex<AneCompiledModel>>, AneError> {
        let key = OrionTemplateKey::SwiGluMlp {
            model_dim,
            hidden_dim,
            seq_bucket,
        };
        self.get_or_compile_with(key, || {
            let mil = mil_swiglu_mlp(model_dim, hidden_dim, seq_bucket);
            AneCompiledModel::compile_and_load(&mil, &[])
        })
    }

    #[cfg(test)]
    pub fn compile_static_conv1x1(
        &self,
        in_c: u32,
        out_c: u32,
        seq_bucket: u32,
        initial_weights: &[f16],
    ) -> Result<AneCompiledModel, AneError> {
        let expected = (in_c as usize) * (out_c as usize);
        if initial_weights.len() != expected {
            return Err(AneError::ShapeMismatch(format!(
                "static conv1x1 expected {expected} weights, got {}",
                initial_weights.len()
            )));
        }
        let mil = mil_conv1x1_static(in_c, out_c, seq_bucket);
        let blob = build_fp16_blobfile(initial_weights);
        *self.compile_count.lock().unwrap_or_else(|e| e.into_inner()) += 1;
        AneCompiledModel::compile_and_load(&mil, &[("@model_path/weights/w.bin", &blob)])
    }

    pub fn eval_linear_1x1(
        &self,
        in_c: u32,
        out_c: u32,
        seq_bucket: u32,
        x: &AneIoSurface,
        w: &AneIoSurface,
        y: &AneIoSurface,
    ) -> Result<(), AneError> {
        // The padded template reads and writes `ane_linear_rows(out_c)` rows: refuse surfaces without that room
        // instead of letting the ANE run past them.
        let rows = ane_linear_rows(out_c as usize);
        require_fp16_capacity(x, in_c as usize, seq_bucket as usize, "linear input")?;
        require_fp16_capacity(w, rows, in_c as usize, "linear weight")?;
        require_fp16_capacity(y, rows, seq_bucket as usize, "linear output")?;
        let model = self.get_or_compile_linear_1x1(in_c, out_c, seq_bucket)?;
        let guard = model.lock().unwrap_or_else(|e| e.into_inner());
        guard.evaluate(&[x, w], &[y])
    }

    #[cfg(test)]
    pub fn eval_swiglu_mlp(
        &self,
        model_dim: u32,
        hidden_dim: u32,
        seq_bucket: u32,
        x: &AneIoSurface,
        w_up: &AneIoSurface,
        w_gate: &AneIoSurface,
        w_down: &AneIoSurface,
        y: &AneIoSurface,
    ) -> Result<(), AneError> {
        let model = self.get_or_compile_swiglu_mlp(model_dim, hidden_dim, seq_bucket)?;
        let guard = model.lock().unwrap_or_else(|e| e.into_inner());
        guard.evaluate(&[x, w_up, w_gate, w_down], &[y])
    }
}

#[cfg(test)]
mod single_flight_tests {
    use std::{
        sync::atomic::{AtomicUsize, Ordering},
        time::Duration,
    };

    use super::*;

    #[uzu_engine_macros::uzu_test]
    fn concurrent_misses_build_once_and_share_value() {
        let flight: SingleFlight<u32, Arc<usize>> = SingleFlight::default();
        let builds = AtomicUsize::new(0);
        let results: Vec<Arc<usize>> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..8)
                .map(|_| {
                    scope.spawn(|| {
                        flight
                            .get_or_build(7, || {
                                std::thread::sleep(Duration::from_millis(50));
                                Ok::<_, ()>(Arc::new(builds.fetch_add(1, Ordering::SeqCst)))
                            })
                            .unwrap()
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        assert_eq!(builds.load(Ordering::SeqCst), 1, "key must be built exactly once");
        assert!(results.iter().all(|r| Arc::ptr_eq(r, &results[0])));
    }

    #[uzu_engine_macros::uzu_test]
    fn failed_build_is_retried_by_next_caller() {
        let flight: SingleFlight<u32, Arc<usize>> = SingleFlight::default();
        assert!(flight.get_or_build(1, || Err::<Arc<usize>, _>("boom")).is_err());
        assert_eq!(*flight.get_or_build(1, || Ok::<_, &str>(Arc::new(5))).unwrap(), 5);
    }
}
