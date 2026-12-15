//! Zero-copy `IOSurface` <-> Metal shared buffer bridge in `[1, C, 1, S]` FP16 channel-first layout.

#![allow(unsafe_code)]

use std::{ffi::c_void, ptr};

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
pub struct AneIoSurface {
    surf: IOSurfaceRef,
    byte_len: usize,
}

unsafe impl Send for AneIoSurface {}
unsafe impl Sync for AneIoSurface {}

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

    /// Locks the `IOSurface` and executes `f` with mutable raw `f16` slice access.
    pub fn write_f16<R>(
        &self,
        f: impl FnOnce(&mut [f16]) -> R,
    ) -> R {
        unsafe {
            IOSurfaceLock(self.surf, 0, ptr::null_mut());
            let ptr = IOSurfaceGetBaseAddress(self.surf).cast::<f16>();
            let len = self.byte_len / std::mem::size_of::<f16>();
            let slice = std::slice::from_raw_parts_mut(ptr, len);
            let ret = f(slice);
            IOSurfaceUnlock(self.surf, 0, ptr::null_mut());
            ret
        }
    }

    /// Locks the `IOSurface` read-only and executes `f` with immutable `f16` slice access.
    pub fn read_f16<R>(
        &self,
        f: impl FnOnce(&[f16]) -> R,
    ) -> R {
        unsafe {
            IOSurfaceLock(self.surf, K_IOSURFACE_LOCK_READ_ONLY, ptr::null_mut());
            let ptr = IOSurfaceGetBaseAddress(self.surf).cast::<f16>();
            let len = self.byte_len / std::mem::size_of::<f16>();
            let slice = std::slice::from_raw_parts(ptr, len);
            let ret = f(slice);
            IOSurfaceUnlock(self.surf, K_IOSURFACE_LOCK_READ_ONLY, ptr::null_mut());
            ret
        }
    }

    /// Packs row-major `[active_seq, channels]` (`bf16`) into ANE channel-first `[1, channels, 1, bucket_seq]` (`f16`),
    /// zero-padding positions `active_seq..bucket_seq`.
    pub fn write_from_row_major_bf16(
        &self,
        src: &[bf16],
        channels: usize,
        active_seq: usize,
        bucket_seq: usize,
    ) {
        self.write_f16(|dst| {
            let dst = &mut dst[..channels * bucket_seq];
            dst.fill(f16::ZERO);
            for t in 0..active_seq {
                let row = &src[t * channels..(t + 1) * channels];
                for (c, &val) in row.iter().enumerate() {
                    dst[c * bucket_seq + t] = f16::from_f32(val.to_f32());
                }
            }
        });
    }

    /// Packs row-major `[active_seq, channels]` (`f32`) with per-token scale factors `token_scales[t]`
    /// into ANE channel-first `[1, channels, 1, bucket_seq]` (`f16`) using 8x8 L1-tiled transpose.
    pub fn write_from_row_major_f32_token_scaled(
        &self,
        src: &[f32],
        channels: usize,
        active_seq: usize,
        bucket_seq: usize,
        token_scales: &[f32],
    ) {
        assert!(active_seq <= bucket_seq, "active sequence length {active_seq} exceeds bucket {bucket_seq}");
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
                            tile[dc][dt] = f16::from_f32(src_row[dc] * s);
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
                        dst[(c0 + dc) * bucket_seq + dt] = f16::from_f32(src_row[dc] * s);
                    }
                }
            }
            for c in c_full..channels {
                for t in 0..active_seq {
                    dst[c * bucket_seq + t] = f16::from_f32(src[t * channels + c] * token_scales[t]);
                }
            }
        });
    }

    /// Reads channel-first `[1, channels, 1, bucket_seq]` (`f16`) into row-major `[active_seq, channels]` (`f32`),
    /// dividing token `t` by `token_scales[t]` using 8x8 L1-tiled transpose.
    pub fn read_to_row_major_f32_token_scaled(
        &self,
        dst: &mut [f32],
        channels: usize,
        active_seq: usize,
        bucket_seq: usize,
        token_scales: &[f32],
    ) {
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
                            tile[dt][dc] = s_slice[dt].to_f32() * inv[dt];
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
                        dst[(t0 + dt) * channels + c] = src[c * bucket_seq + t0 + dt].to_f32() * inv_s;
                    }
                }
            }
            for t in t_full..active_seq {
                let inv_s = 1.0f32 / token_scales[t];
                let row = &mut dst[t * channels..(t + 1) * channels];
                for (c, out) in row.iter_mut().enumerate() {
                    *out = src[c * bucket_seq + t].to_f32() * inv_s;
                }
            }
        });
    }

    /// Packs row-major `[active_seq, channels]` (`f32`) into ANE channel-first `[1, channels, 1, bucket_seq]` (`f16`).
    pub fn write_from_row_major_f32(
        &self,
        src: &[f32],
        channels: usize,
        active_seq: usize,
        bucket_seq: usize,
    ) {
        self.write_f16(|dst| {
            let dst = &mut dst[..channels * bucket_seq];
            dst.fill(f16::ZERO);
            for t in 0..active_seq {
                let row = &src[t * channels..(t + 1) * channels];
                for (c, &val) in row.iter().enumerate() {
                    dst[c * bucket_seq + t] = f16::from_f32(val);
                }
            }
        });
    }

    /// Reads channel-first `[1, channels, 1, bucket_seq]` (`f16`) into row-major `[active_seq, channels]` (`f32`).
    pub fn read_to_row_major_f32(
        &self,
        dst: &mut [f32],
        channels: usize,
        active_seq: usize,
        bucket_seq: usize,
    ) {
        self.read_f16(|src| {
            for t in 0..active_seq {
                let row = &mut dst[t * channels..(t + 1) * channels];
                for (c, out) in row.iter_mut().enumerate() {
                    *out = src[c * bucket_seq + t].to_f32();
                }
            }
        });
    }

    /// Reads channel-first `[1, channels, 1, bucket_seq]` (`f16`) into row-major `[active_seq, channels]` (`bf16`).
    pub fn read_to_row_major_bf16(
        &self,
        dst: &mut [bf16],
        channels: usize,
        active_seq: usize,
        bucket_seq: usize,
    ) {
        self.read_f16(|src| {
            for t in 0..active_seq {
                let row = &mut dst[t * channels..(t + 1) * channels];
                for (c, out) in row.iter_mut().enumerate() {
                    *out = bf16::from_f32(src[c * bucket_seq + t].to_f32());
                }
            }
        });
    }

    /// Creates a zero-copy `MTLBuffer` view over this `IOSurface`'s unified memory backing.
    #[cfg(feature = "metal")]
    pub fn as_metal_buffer(
        &self,
        device: &objc2::runtime::ProtocolObject<dyn metal::MTLDevice>,
    ) -> Result<objc2::rc::Retained<objc2::runtime::ProtocolObject<dyn metal::MTLBuffer>>, AneError> {
        use metal::{MTLBuffer, MTLResourceOptions};
        use objc2::{msg_send, rc::Retained, runtime::ProtocolObject};

        unsafe {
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
            buf.ok_or(AneError::IoSurfaceAllocationFailed {
                bytes: len,
            })
        }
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
