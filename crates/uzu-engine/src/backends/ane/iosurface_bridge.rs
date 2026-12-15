//! Zero-copy `IOSurface` <-> Metal shared buffer bridge in `[1, C, 1, S]` FP16 channel-first layout.

#![allow(unsafe_code)]

use std::{
    ffi::c_void,
    ptr,
    sync::{
        RwLock,
        atomic::{AtomicI32, Ordering},
    },
};

#[cfg(feature = "metal")]
use std::sync::Arc;

use half::{bf16, f16};

use super::AneError;

#[allow(non_camel_case_types)]
#[repr(C)]
pub struct __IOSurface {
    _private: [u8; 0],
}

#[cfg(feature = "ane")]
unsafe impl objc2::encode::Encode for __IOSurface {
    const ENCODING: objc2::encode::Encoding = objc2::encode::Encoding::Struct("__IOSurface", &[]);
}

#[cfg(feature = "ane")]
unsafe impl objc2::encode::RefEncode for __IOSurface {
    const ENCODING_REF: objc2::encode::Encoding =
        objc2::encode::Encoding::Pointer(&<Self as objc2::encode::Encode>::ENCODING);
}

pub type IOSurfaceRef = *mut __IOSurface;
pub type CFDictionaryRef = *const c_void;
pub type CFStringRef = *const c_void;
pub type CFTypeRef = *const c_void;

#[link(name = "IOSurface", kind = "framework")]
unsafe extern "C" {
    static kIOSurfaceWidth: CFStringRef;
    static kIOSurfaceHeight: CFStringRef;
    static kIOSurfaceBytesPerElement: CFStringRef;
    static kIOSurfaceBytesPerRow: CFStringRef;
    static kIOSurfaceAllocSize: CFStringRef;
    static kIOSurfacePixelFormat: CFStringRef;

    fn IOSurfaceCreate(properties: CFDictionaryRef) -> IOSurfaceRef;
    fn IOSurfaceLock(
        buffer: IOSurfaceRef,
        options: u32,
        seed: *mut u32,
    ) -> i32;
    fn IOSurfaceUnlock(
        buffer: IOSurfaceRef,
        options: u32,
        seed: *mut u32,
    ) -> i32;
    fn IOSurfaceGetBaseAddress(buffer: IOSurfaceRef) -> *mut c_void;
    fn IOSurfaceGetAllocSize(buffer: IOSurfaceRef) -> usize;
}

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    static kCFTypeDictionaryKeyCallBacks: c_void;
    static kCFTypeDictionaryValueCallBacks: c_void;

    fn CFDictionaryCreate(
        allocator: *const c_void,
        keys: *const *const c_void,
        values: *const *const c_void,
        num_values: isize,
        key_callbacks: *const c_void,
        value_callbacks: *const c_void,
    ) -> CFDictionaryRef;
    fn CFNumberCreate(
        allocator: *const c_void,
        the_type: isize,
        value_ptr: *const c_void,
    ) -> CFTypeRef;
    fn CFRelease(cf: CFTypeRef);
}

const K_CF_NUMBER_SINT64_TYPE: isize = 4;
const K_IOSURFACE_LOCK_READ_ONLY: u32 = 0x0000_0001;

/// Owned `IOSurface` shared between ANE hardware and Metal/CPU unified memory.
///
/// CPU access through [`Self::write_f16`] / [`Self::read_f16`] is serialized by an internal `RwLock`
/// (one writer or many readers), so the `&mut [f16]` handed to a writer is never aliased by another CPU
/// access made through this type. ANE/GPU access is the caller's responsibility (the prefill path only
/// touches a surface from the CPU between synchronous evaluations).
pub struct AneIoSurface {
    surf: IOSurfaceRef,
    byte_len: usize,
    access: RwLock<()>,
    lock_depth: AtomicI32,
}

// SAFETY: `surf` is a CF object whose retain/release/lock APIs are thread-safe; all CPU slice access to
// its memory goes through `access`.
unsafe impl Send for AneIoSurface {}
unsafe impl Sync for AneIoSurface {}

/// RAII `IOSurfaceLock`: unlocks on drop, including during unwinding.
struct SurfaceLock<'a> {
    surface: &'a AneIoSurface,
    options: u32,
}

impl Drop for SurfaceLock<'_> {
    fn drop(&mut self) {
        // SAFETY: constructed only after a successful `IOSurfaceLock` with the same options.
        unsafe {
            IOSurfaceUnlock(self.surface.surf, self.options, ptr::null_mut());
        }
        self.surface.lock_depth.fetch_sub(1, Ordering::SeqCst);
    }
}

impl AneIoSurface {
    /// Creates an `IOSurface` with `byte_len` bytes (`width = bytes, height = 1`).
    pub fn new(byte_len: usize) -> Result<Self, AneError> {
        const ANE_IOSURFACE_MIN_BYTES: usize = 49_152;

        let alloc_bytes = byte_len.max(ANE_IOSURFACE_MIN_BYTES);
        unsafe {
            let width_v = alloc_bytes as i64;
            let height_v: i64 = 1;
            let bpe_v: i64 = 1;
            let bpr_v = alloc_bytes as i64;
            let size_v = alloc_bytes as i64;
            let fmt_v: i64 = 0;

            let n_width = CFNumberCreate(ptr::null(), K_CF_NUMBER_SINT64_TYPE, (&width_v as *const i64).cast());
            let n_height = CFNumberCreate(ptr::null(), K_CF_NUMBER_SINT64_TYPE, (&height_v as *const i64).cast());
            let n_bpe = CFNumberCreate(ptr::null(), K_CF_NUMBER_SINT64_TYPE, (&bpe_v as *const i64).cast());
            let n_bpr = CFNumberCreate(ptr::null(), K_CF_NUMBER_SINT64_TYPE, (&bpr_v as *const i64).cast());
            let n_size = CFNumberCreate(ptr::null(), K_CF_NUMBER_SINT64_TYPE, (&size_v as *const i64).cast());
            let n_fmt = CFNumberCreate(ptr::null(), K_CF_NUMBER_SINT64_TYPE, (&fmt_v as *const i64).cast());

            let keys = [
                kIOSurfaceWidth,
                kIOSurfaceHeight,
                kIOSurfaceBytesPerElement,
                kIOSurfaceBytesPerRow,
                kIOSurfaceAllocSize,
                kIOSurfacePixelFormat,
            ];
            let vals = [n_width, n_height, n_bpe, n_bpr, n_size, n_fmt];
            let dict = CFDictionaryCreate(
                ptr::null(),
                keys.as_ptr(),
                vals.as_ptr(),
                keys.len() as isize,
                &kCFTypeDictionaryKeyCallBacks as *const _ as *const c_void,
                &kCFTypeDictionaryValueCallBacks as *const _ as *const c_void,
            );
            for v in vals {
                if !v.is_null() {
                    CFRelease(v);
                }
            }
            if dict.is_null() {
                return Err(AneError::IoSurfaceAllocationFailed {
                    bytes: alloc_bytes,
                });
            }
            let surf = IOSurfaceCreate(dict);
            CFRelease(dict);
            if surf.is_null() {
                return Err(AneError::IoSurfaceAllocationFailed {
                    bytes: alloc_bytes,
                });
            }
            Ok(Self {
                surf,
                byte_len: alloc_bytes,
                access: RwLock::new(()),
                lock_depth: AtomicI32::new(0),
            })
        }
    }

    /// Allocates a `[1, channels, 1, seq_len]` FP16 channel-first `IOSurface`.
    pub fn new_fp16_channel_first(
        channels: usize,
        seq_len: usize,
    ) -> Result<Self, AneError> {
        Self::new(channels * seq_len * std::mem::size_of::<f16>())
    }

    pub fn as_raw(&self) -> IOSurfaceRef {
        self.surf
    }

    pub fn byte_len(&self) -> usize {
        self.byte_len
    }

    pub fn alloc_size(&self) -> usize {
        unsafe { IOSurfaceGetAllocSize(self.surf) }
    }

    /// Number of outstanding `IOSurfaceLock`s held through this wrapper (0 when idle). Diagnostic only.
    pub fn lock_depth(&self) -> i32 {
        self.lock_depth.load(Ordering::SeqCst)
    }

    /// Locks the surface, checking the return code and base address. Returns the RAII guard and base pointer.
    fn lock(
        &self,
        options: u32,
    ) -> Result<(SurfaceLock<'_>, *mut c_void), AneError> {
        // SAFETY: `self.surf` is a live IOSurface for the lifetime of `self`.
        let rc = unsafe { IOSurfaceLock(self.surf, options, ptr::null_mut()) };
        if rc != 0 {
            return Err(AneError::IoSurfaceLockFailed(format!("IOSurfaceLock returned {rc:#x}")));
        }
        self.lock_depth.fetch_add(1, Ordering::SeqCst);
        let guard = SurfaceLock {
            surface: self,
            options,
        };
        // SAFETY: surface is locked.
        let base = unsafe { IOSurfaceGetBaseAddress(self.surf) };
        if base.is_null() {
            return Err(AneError::IoSurfaceLockFailed("IOSurface base address is null".into()));
        }
        Ok((guard, base))
    }

    fn f16_len(&self) -> usize {
        // SAFETY: plain getter on a live surface.
        self.byte_len.min(unsafe { IOSurfaceGetAllocSize(self.surf) }) / std::mem::size_of::<f16>()
    }

    /// Locks the `IOSurface` and executes `f` with mutable raw `f16` slice access.
    /// The surface is unlocked even if `f` panics. Errors if the lock fails or the base address is null.
    pub fn write_f16<R>(
        &self,
        f: impl FnOnce(&mut [f16]) -> R,
    ) -> Result<R, AneError> {
        let _access = self.access.write().unwrap_or_else(|e| e.into_inner());
        let (_lock, base) = self.lock(0)?;
        // SAFETY: locked, non-null, page-aligned base with `f16_len()` valid elements; exclusive via `access`.
        let slice = unsafe { std::slice::from_raw_parts_mut(base.cast::<f16>(), self.f16_len()) };
        Ok(f(slice))
    }

    /// Locks the `IOSurface` read-only and executes `f` with immutable `f16` slice access.
    pub fn read_f16<R>(
        &self,
        f: impl FnOnce(&[f16]) -> R,
    ) -> Result<R, AneError> {
        let _access = self.access.read().unwrap_or_else(|e| e.into_inner());
        let (_lock, base) = self.lock(K_IOSURFACE_LOCK_READ_ONLY)?;
        // SAFETY: locked, non-null, page-aligned base with `f16_len()` valid elements; no writer via `access`.
        let slice = unsafe { std::slice::from_raw_parts(base.cast::<f16>(), self.f16_len()) };
        Ok(f(slice))
    }

    /// Packs row-major `[active_seq, channels]` (`bf16`) into ANE channel-first `[1, channels, 1, bucket_seq]` (`f16`),
    /// zero-padding positions `active_seq..bucket_seq`. Errors if any packed value is not finite in FP16.
    pub fn write_from_row_major_bf16(
        &self,
        src: &[bf16],
        channels: usize,
        active_seq: usize,
        bucket_seq: usize,
    ) -> Result<(), AneError> {
        let mut finite = true;
        self.write_f16(|dst| {
            let dst = &mut dst[..channels * bucket_seq];
            dst.fill(f16::ZERO);
            for t in 0..active_seq {
                let row = &src[t * channels..(t + 1) * channels];
                for (c, &val) in row.iter().enumerate() {
                    let h = f16::from_f32(val.to_f32());
                    finite &= h.is_finite();
                    dst[c * bucket_seq + t] = h;
                }
            }
        })?;
        finite.then_some(()).ok_or(AneError::NonFinite {
            stage: "fp16 pack (bf16)",
        })
    }

    /// Packs row-major `[active_seq, channels]` (`f32`) with per-token scale factors `token_scales[t]`
    /// into ANE channel-first `[1, channels, 1, bucket_seq]` (`f16`) using 8x8 L1-tiled transpose.
    /// Errors if any packed value is NaN or saturates to infinity in FP16.
    pub fn write_from_row_major_f32_token_scaled(
        &self,
        src: &[f32],
        channels: usize,
        active_seq: usize,
        bucket_seq: usize,
        token_scales: &[f32],
    ) -> Result<(), AneError> {
        assert!(active_seq <= bucket_seq, "active sequence length {active_seq} exceeds bucket {bucket_seq}");
        let mut finite = true;
        self.write_f16(|dst| {
            let dst = &mut dst[..channels * bucket_seq];
            // Zero only the trailing padding columns per channel instead of the whole surface twice.
            if active_seq < bucket_seq {
                for c in 0..channels {
                    dst[c * bucket_seq + active_seq..(c + 1) * bucket_seq].fill(f16::ZERO);
                }
            }
            let c_full = (channels / 8) * 8;
            let t_full = (active_seq / 8) * 8;
            for c0 in (0..c_full).step_by(8) {
                for t0 in (0..t_full).step_by(8) {
                    let mut tile = [[f16::ZERO; 8]; 8];
                    for dt in 0..8 {
                        let s = token_scales[t0 + dt];
                        let src_row = &src[(t0 + dt) * channels + c0..(t0 + dt) * channels + c0 + 8];
                        for dc in 0..8 {
                            let h = f16::from_f32(src_row[dc] * s);
                            finite &= h.is_finite();
                            tile[dc][dt] = h;
                        }
                    }
                    for dc in 0..8 {
                        let dst_off = (c0 + dc) * bucket_seq + t0;
                        dst[dst_off..dst_off + 8].copy_from_slice(&tile[dc]);
                    }
                }
                for dt in t_full..active_seq {
                    let s = token_scales[dt];
                    let src_row = &src[dt * channels + c0..dt * channels + c0 + 8];
                    for dc in 0..8 {
                        let h = f16::from_f32(src_row[dc] * s);
                        finite &= h.is_finite();
                        dst[(c0 + dc) * bucket_seq + dt] = h;
                    }
                }
            }
            for c in c_full..channels {
                for t in 0..active_seq {
                    let h = f16::from_f32(src[t * channels + c] * token_scales[t]);
                    finite &= h.is_finite();
                    dst[c * bucket_seq + t] = h;
                }
            }
        })?;
        finite.then_some(()).ok_or(AneError::NonFinite {
            stage: "fp16 pack (token scaled)",
        })
    }

    /// Reads channel-first `[1, channels, 1, bucket_seq]` (`f16`) into row-major `[active_seq, channels]` (`f32`),
    /// dividing token `t` by `token_scales[t]` using 8x8 L1-tiled transpose. Errors on non-finite results.
    pub fn read_to_row_major_f32_token_scaled(
        &self,
        dst: &mut [f32],
        channels: usize,
        active_seq: usize,
        bucket_seq: usize,
        token_scales: &[f32],
    ) -> Result<(), AneError> {
        let mut finite = true;
        self.read_f16(|src| {
            let c_full = (channels / 8) * 8;
            let t_full = (active_seq / 8) * 8;
            for t0 in (0..t_full).step_by(8) {
                let mut inv = [0.0f32; 8];
                for dt in 0..8 {
                    inv[dt] = 1.0f32 / token_scales[t0 + dt];
                }
                for c0 in (0..c_full).step_by(8) {
                    let mut tile = [[0.0f32; 8]; 8];
                    for dc in 0..8 {
                        let src_off = (c0 + dc) * bucket_seq + t0;
                        let s_slice = &src[src_off..src_off + 8];
                        for dt in 0..8 {
                            let v = s_slice[dt].to_f32() * inv[dt];
                            finite &= v.is_finite();
                            tile[dt][dc] = v;
                        }
                    }
                    for dt in 0..8 {
                        let dst_off = (t0 + dt) * channels + c0;
                        dst[dst_off..dst_off + 8].copy_from_slice(&tile[dt]);
                    }
                }
                for dt in 0..8 {
                    let inv_s = inv[dt];
                    for c in c_full..channels {
                        let v = src[c * bucket_seq + t0 + dt].to_f32() * inv_s;
                        finite &= v.is_finite();
                        dst[(t0 + dt) * channels + c] = v;
                    }
                }
            }
            for t in t_full..active_seq {
                let inv_s = 1.0f32 / token_scales[t];
                let row = &mut dst[t * channels..(t + 1) * channels];
                for (c, out) in row.iter_mut().enumerate() {
                    let v = src[c * bucket_seq + t].to_f32() * inv_s;
                    finite &= v.is_finite();
                    *out = v;
                }
            }
        })?;
        finite.then_some(()).ok_or(AneError::NonFinite {
            stage: "ane output read (token scaled)",
        })
    }

    /// Packs row-major `[active_seq, channels]` (`f32`) into ANE channel-first `[1, channels, 1, bucket_seq]` (`f16`).
    /// Errors if any packed value is NaN or saturates to infinity in FP16.
    pub fn write_from_row_major_f32(
        &self,
        src: &[f32],
        channels: usize,
        active_seq: usize,
        bucket_seq: usize,
    ) -> Result<(), AneError> {
        let mut finite = true;
        self.write_f16(|dst| {
            let dst = &mut dst[..channels * bucket_seq];
            dst.fill(f16::ZERO);
            for t in 0..active_seq {
                let row = &src[t * channels..(t + 1) * channels];
                for (c, &val) in row.iter().enumerate() {
                    let h = f16::from_f32(val);
                    finite &= h.is_finite();
                    dst[c * bucket_seq + t] = h;
                }
            }
        })?;
        finite.then_some(()).ok_or(AneError::NonFinite {
            stage: "fp16 pack",
        })
    }

    /// Reads channel-first `[1, channels, 1, bucket_seq]` (`f16`) into row-major `[active_seq, channels]` (`f32`).
    /// Errors if any value read is NaN or infinite.
    pub fn read_to_row_major_f32(
        &self,
        dst: &mut [f32],
        channels: usize,
        active_seq: usize,
        bucket_seq: usize,
    ) -> Result<(), AneError> {
        let mut finite = true;
        self.read_f16(|src| {
            for t in 0..active_seq {
                let row = &mut dst[t * channels..(t + 1) * channels];
                for (c, out) in row.iter_mut().enumerate() {
                    let v = src[c * bucket_seq + t].to_f32();
                    finite &= v.is_finite();
                    *out = v;
                }
            }
        })?;
        finite.then_some(()).ok_or(AneError::NonFinite {
            stage: "ane output read",
        })
    }

    /// Reads channel-first `[1, channels, 1, bucket_seq]` (`f16`) into row-major `[active_seq, channels]` (`bf16`).
    /// Errors if any value read is NaN or infinite.
    pub fn read_to_row_major_bf16(
        &self,
        dst: &mut [bf16],
        channels: usize,
        active_seq: usize,
        bucket_seq: usize,
    ) -> Result<(), AneError> {
        let mut finite = true;
        self.read_f16(|src| {
            for t in 0..active_seq {
                let row = &mut dst[t * channels..(t + 1) * channels];
                for (c, out) in row.iter_mut().enumerate() {
                    let v = src[c * bucket_seq + t].to_f32();
                    finite &= v.is_finite();
                    *out = bf16::from_f32(v);
                }
            }
        })?;
        finite.then_some(()).ok_or(AneError::NonFinite {
            stage: "ane output read (bf16)",
        })
    }

    /// Creates a zero-copy `MTLBuffer` view over this `IOSurface`'s unified memory backing.
    ///
    /// The returned [`AneMetalBuffer`] holds an `Arc` to the surface, so the backing memory outlives the
    /// buffer (the Metal buffer is created with no deallocator and does not own the memory).
    #[cfg(feature = "metal")]
    pub fn as_metal_buffer(
        self: &Arc<Self>,
        device: &objc2::runtime::ProtocolObject<dyn metal::MTLDevice>,
    ) -> Result<AneMetalBuffer, AneError> {
        use metal::{MTLBuffer, MTLResourceOptions};
        use objc2::{msg_send, rc::Retained, runtime::ProtocolObject};

        objc2::rc::autoreleasepool(|_| unsafe {
            let base = IOSurfaceGetBaseAddress(self.surf);
            let len = IOSurfaceGetAllocSize(self.surf).max(self.byte_len);
            if base.is_null() {
                return Err(AneError::IoSurfaceAllocationFailed {
                    bytes: len,
                });
            }
            let buf: Option<Retained<ProtocolObject<dyn MTLBuffer>>> = msg_send![
                device,
                newBufferWithBytesNoCopy: base,
                length: len,
                options: MTLResourceOptions::STORAGE_MODE_SHARED,
                deallocator: ptr::null::<c_void>()
            ];
            let buffer = buf.ok_or(AneError::IoSurfaceAllocationFailed {
                bytes: len,
            })?;
            Ok(AneMetalBuffer {
                buffer,
                _surface: Arc::clone(self),
            })
        })
    }
}

/// Metal buffer aliasing an [`AneIoSurface`]; keeps the surface alive for as long as the buffer exists.
#[cfg(feature = "metal")]
pub struct AneMetalBuffer {
    // Field order matters: the buffer is dropped before the surface that backs it.
    buffer: objc2::rc::Retained<objc2::runtime::ProtocolObject<dyn metal::MTLBuffer>>,
    _surface: Arc<AneIoSurface>,
}

#[cfg(feature = "metal")]
impl std::ops::Deref for AneMetalBuffer {
    type Target = objc2::runtime::ProtocolObject<dyn metal::MTLBuffer>;

    fn deref(&self) -> &Self::Target {
        &self.buffer
    }
}

impl Drop for AneIoSurface {
    fn drop(&mut self) {
        if !self.surf.is_null() {
            unsafe {
                CFRelease(self.surf.cast());
            }
            self.surf = ptr::null_mut();
        }
    }
}
