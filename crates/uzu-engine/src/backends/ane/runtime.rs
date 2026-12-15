//! Dynamic `dlopen` + `objc2` runtime bindings to `AppleNeuralEngine.framework`
//! (zero link-time dependency on private frameworks).

#![allow(unsafe_code)]

use std::{
    ffi::{CStr, c_char, c_void},
    path::{Path, PathBuf},
    ptr,
    sync::{
        OnceLock,
        atomic::{AtomicUsize, Ordering},
    },
};

use objc2::{
    msg_send,
    rc::Retained,
    runtime::{AnyClass, AnyObject, Bool},
};

use super::{AneError, iosurface_bridge::AneIoSurface, validate_compile_budget};

const ANE_FRAMEWORK_PATH: &CStr = c"/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine";
const DEFAULT_ANE_QOS: u32 = 21;
static ANE_COMPILE_COUNT: AtomicUsize = AtomicUsize::new(0);

fn reserve_compile_slot() -> Result<(), AneError> {
    validate_compile_budget(ANE_COMPILE_COUNT.fetch_add(1, Ordering::Relaxed))
}

#[link(name = "Foundation", kind = "framework")]
unsafe extern "C" {
    fn NSTemporaryDirectory() -> *mut AnyObject;
}

#[derive(Debug, Clone)]
pub struct AneDeviceInfo {
    pub has_ane: bool,
    pub num_cores: u32,
    pub architecture: String,
}

struct AneClasses {
    _dl_handle: *mut c_void,
    in_memory_descriptor: &'static AnyClass,
    in_memory_model: &'static AnyClass,
    request: &'static AnyClass,
    io_surface_object: &'static AnyClass,
    #[allow(dead_code)]
    client: &'static AnyClass,
    device_info: Option<&'static AnyClass>,
}

// `AnyClass` pointers and loaded framework handle are process-global immutable singletons.
unsafe impl Send for AneClasses {}
unsafe impl Sync for AneClasses {}

static ANE_CLASSES: OnceLock<Result<AneClasses, String>> = OnceLock::new();

fn resolve_classes() -> Result<&'static AneClasses, AneError> {
    let res = ANE_CLASSES.get_or_init(|| unsafe {
        let handle = libc::dlopen(ANE_FRAMEWORK_PATH.as_ptr(), libc::RTLD_LAZY);
        if handle.is_null() {
            return Err("dlopen(AppleNeuralEngine.framework) returned null".to_string());
        }
        let Some(in_memory_descriptor) = AnyClass::get(c"_ANEInMemoryModelDescriptor") else {
            return Err("missing _ANEInMemoryModelDescriptor".to_string());
        };
        let Some(in_memory_model) = AnyClass::get(c"_ANEInMemoryModel") else {
            return Err("missing _ANEInMemoryModel".to_string());
        };
        let Some(request) = AnyClass::get(c"_ANERequest") else {
            return Err("missing _ANERequest".to_string());
        };
        let Some(io_surface_object) = AnyClass::get(c"_ANEIOSurfaceObject") else {
            return Err("missing _ANEIOSurfaceObject".to_string());
        };
        let Some(client) = AnyClass::get(c"_ANEClient") else {
            return Err("missing _ANEClient".to_string());
        };
        let device_info = AnyClass::get(c"_ANEDeviceInfo");
        Ok(AneClasses {
            _dl_handle: handle,
            in_memory_descriptor,
            in_memory_model,
            request,
            io_surface_object,
            client,
            device_info,
        })
    });
    match res {
        Ok(classes) => Ok(classes),
        Err(reason) => Err(AneError::Unavailable(Box::leak(reason.clone().into_boxed_str()))),
    }
}

unsafe fn nsstring(s: &str) -> Result<Retained<AnyObject>, AneError> {
    let cls = AnyClass::get(c"NSString").ok_or(AneError::Unavailable("NSString class missing"))?;
    let cstr = std::ffi::CString::new(s).map_err(|_| AneError::Unavailable("interior NUL in NSString"))?;
    unsafe {
        let obj: Option<Retained<AnyObject>> = msg_send![cls, stringWithUTF8String: cstr.as_ptr()];
        obj.ok_or(AneError::Unavailable("failed to allocate NSString"))
    }
}

unsafe fn nsdata(bytes: &[u8]) -> Result<Retained<AnyObject>, AneError> {
    let cls = AnyClass::get(c"NSData").ok_or(AneError::Unavailable("NSData class missing"))?;
    let obj: Option<Retained<AnyObject>> = msg_send![
        cls,
        dataWithBytes: bytes.as_ptr() as *const c_void,
        length: bytes.len()
    ];
    obj.ok_or(AneError::Unavailable("failed to allocate NSData"))
}

unsafe fn empty_nsdictionary() -> Result<Retained<AnyObject>, AneError> {
    let cls = AnyClass::get(c"NSDictionary").ok_or(AneError::Unavailable("NSDictionary class missing"))?;
    let obj: Option<Retained<AnyObject>> = msg_send![cls, dictionary];
    obj.ok_or(AneError::Unavailable("failed to allocate NSDictionary"))
}

unsafe fn nsdictionary_from_pairs(pairs: &[(&AnyObject, &AnyObject)]) -> Result<Retained<AnyObject>, AneError> {
    let cls = AnyClass::get(c"NSMutableDictionary").ok_or(AneError::Unavailable("NSMutableDictionary missing"))?;
    let dict: Option<Retained<AnyObject>> = msg_send![cls, dictionaryWithCapacity: pairs.len()];
    let dict = dict.ok_or(AneError::Unavailable("failed to allocate NSMutableDictionary"))?;
    for &(k, v) in pairs {
        let _: () = msg_send![&*dict, setObject: v, forKey: k];
    }
    Ok(dict)
}

unsafe fn nsnumber_usize(val: usize) -> Result<Retained<AnyObject>, AneError> {
    let cls = AnyClass::get(c"NSNumber").ok_or(AneError::Unavailable("NSNumber missing"))?;
    let obj: Option<Retained<AnyObject>> = msg_send![cls, numberWithUnsignedLongLong: val as u64];
    obj.ok_or(AneError::Unavailable("failed to allocate NSNumber"))
}

unsafe fn nsnumber_u32(val: u32) -> Result<Retained<AnyObject>, AneError> {
    let cls = AnyClass::get(c"NSNumber").ok_or(AneError::Unavailable("NSNumber missing"))?;
    let obj: Option<Retained<AnyObject>> = msg_send![cls, numberWithUnsignedInt: val];
    obj.ok_or(AneError::Unavailable("failed to allocate NSNumber"))
}

unsafe fn nsarray(objs: &[*const AnyObject]) -> Result<Retained<AnyObject>, AneError> {
    let cls = AnyClass::get(c"NSArray").ok_or(AneError::Unavailable("NSArray missing"))?;
    let obj: Option<Retained<AnyObject>> = msg_send![
        cls,
        arrayWithObjects: objs.as_ptr(),
        count: objs.len()
    ];
    obj.ok_or(AneError::Unavailable("failed to allocate NSArray"))
}

unsafe fn nsstring_to_rust(obj: *mut AnyObject) -> String {
    if obj.is_null() {
        return String::new();
    }
    unsafe {
        let ptr: *const c_char = msg_send![obj, UTF8String];
        if ptr.is_null() {
            return String::new();
        }
        CStr::from_ptr(ptr).to_string_lossy().into_owned()
    }
}

unsafe fn nserror_description(err: *mut AnyObject) -> String {
    if err.is_null() {
        return "unknown ANE error (null NSError)".to_string();
    }
    unsafe {
        let desc: *mut AnyObject = msg_send![err, localizedDescription];
        nsstring_to_rust(desc)
    }
}

/// Returns whether this Apple Silicon host exposes a usable ANE runtime dynamically.
pub fn is_available() -> bool {
    device_info().is_some_and(|info| info.has_ane)
}

/// Queries dynamic `_ANEDeviceInfo` hardware properties (`None` if ANE framework is missing).
pub fn device_info() -> Option<AneDeviceInfo> {
    let classes = resolve_classes().ok()?;
    let dev_cls = classes.device_info?;
    unsafe {
        let has_ane: Bool = msg_send![dev_cls, hasANE];
        let num_cores: u32 = msg_send![dev_cls, numANECores];
        let arch_obj: *mut AnyObject = msg_send![dev_cls, aneArchitectureType];
        Some(AneDeviceInfo {
            has_ane: has_ane.as_bool(),
            num_cores,
            architecture: nsstring_to_rust(arch_obj),
        })
    }
}

/// Compiled and loaded ANE MIL program backed by `_ANEInMemoryModel`.
///
/// Tracks `input_symbols` (sorted order matching `_ANERequest` input indices) and automatically
/// unloads and deletes its temporary compilation bundle directory on `Drop`.
pub struct AneCompiledModel {
    imm: Retained<AnyObject>,
    tmp_dir: PathBuf,
    input_symbols: Vec<String>,
    loaded: bool,
}

unsafe impl Send for AneCompiledModel {}
unsafe impl Sync for AneCompiledModel {}

impl AneCompiledModel {
    /// Compiles and loads a MIL program with optional BLOBFILE weights dictionary.
    pub fn compile_and_load(
        mil_text: &str,
        blob_weights: &[(&str, &[u8])],
    ) -> Result<Self, AneError> {
        let classes = resolve_classes()?;
        if !device_info().is_some_and(|d| d.has_ane) {
            return Err(AneError::Unavailable("host _ANEDeviceInfo.hasANE == false"));
        }
        reserve_compile_slot()?;

        unsafe {
            let mil_data = nsdata(mil_text.as_bytes())?;
            let weights_dict = if blob_weights.is_empty() {
                empty_nsdictionary()?
            } else {
                let mut entry_pairs = Vec::with_capacity(blob_weights.len());
                let mut owned_keys = Vec::with_capacity(blob_weights.len());
                let mut owned_vals = Vec::with_capacity(blob_weights.len());
                let k_offset = nsstring("offset")?;
                let k_data = nsstring("data")?;
                let zero = nsnumber_usize(0)?;
                for (path_key, bytes) in blob_weights {
                    let key_ns = nsstring(path_key)?;
                    let data_ns = nsdata(bytes)?;
                    let sub_dict = nsdictionary_from_pairs(&[(&*k_offset, &*zero), (&*k_data, &*data_ns)])?;
                    owned_keys.push(key_ns);
                    owned_vals.push(sub_dict);
                }
                for (k, v) in owned_keys.iter().zip(owned_vals.iter()) {
                    entry_pairs.push((&**k, &**v));
                }
                nsdictionary_from_pairs(&entry_pairs)?
            };

            let desc: Option<Retained<AnyObject>> = msg_send![
                classes.in_memory_descriptor,
                modelWithMILText: &*mil_data,
                weights: &*weights_dict,
                optionsPlist: ptr::null::<AnyObject>()
            ];
            let desc = desc.ok_or_else(|| AneError::CompileFailed("descriptor creation returned nil".into()))?;

            let imm: Option<Retained<AnyObject>> = msg_send![
                classes.in_memory_model,
                inMemoryModelWithDescriptor: &*desc
            ];
            let imm = imm.ok_or_else(|| AneError::CompileFailed("inMemoryModel creation returned nil".into()))?;

            let hex_id_obj: *mut AnyObject = msg_send![&*imm, hexStringIdentifier];
            let hex_id = nsstring_to_rust(hex_id_obj);
            let tmp_root = nsstring_to_rust(NSTemporaryDirectory());
            let tmp_dir = PathBuf::from(tmp_root).join(&hex_id);
            let weights_dir = tmp_dir.join("weights");
            std::fs::create_dir_all(&weights_dir)?;
            std::fs::write(tmp_dir.join("model.mil"), mil_text.as_bytes())?;
            for (rel_path, bytes) in blob_weights {
                let clean_rel = rel_path.strip_prefix("@model_path/").unwrap_or(rel_path);
                let full_path = tmp_dir.join(clean_rel);
                if let Some(parent) = full_path.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                std::fs::write(full_path, bytes)?;
            }

            let opts = empty_nsdictionary()?;
            let mut err: *mut AnyObject = ptr::null_mut();
            let compiled: Bool = msg_send![
                &*imm,
                compileWithQoS: DEFAULT_ANE_QOS,
                options: &*opts,
                error: &mut err as *mut *mut AnyObject
            ];
            if !compiled.as_bool() {
                let msg = nserror_description(err);
                let _ = std::fs::remove_dir_all(&tmp_dir);
                return Err(AneError::CompileFailed(msg));
            }

            let mut compiled_model = Self {
                imm,
                tmp_dir,
                input_symbols: Vec::new(),
                loaded: false,
            };
            compiled_model.load()?;
            compiled_model.input_symbols = compiled_model.read_input_symbols();
            Ok(compiled_model)
        }
    }

    pub fn load(&mut self) -> Result<(), AneError> {
        if self.loaded {
            return Ok(());
        }
        unsafe {
            let opts = empty_nsdictionary()?;
            let mut err: *mut AnyObject = ptr::null_mut();
            let ok: Bool = msg_send![
                &*self.imm,
                loadWithQoS: DEFAULT_ANE_QOS,
                options: &*opts,
                error: &mut err as *mut *mut AnyObject
            ];
            if !ok.as_bool() {
                return Err(AneError::LoadFailed(nserror_description(err)));
            }
            self.loaded = true;
            Ok(())
        }
    }

    pub fn unload(&mut self) -> Result<(), AneError> {
        if !self.loaded {
            return Ok(());
        }
        unsafe {
            let mut err: *mut AnyObject = ptr::null_mut();
            let ok: Bool = msg_send![
                &*self.imm,
                unloadWithQoS: DEFAULT_ANE_QOS,
                error: &mut err as *mut *mut AnyObject
            ];
            self.loaded = false;
            if !ok.as_bool() {
                return Err(AneError::LoadFailed(nserror_description(err)));
            }
            Ok(())
        }
    }

    /// Orion delta reload: patches an on-disk BLOBFILE inside the compiled temp bundle and
    /// unloads/reloads without invoking the ANE compiler.
    pub fn patch_blobfile_and_reload(
        &mut self,
        rel_path: &str,
        blob_bytes: &[u8],
    ) -> Result<(), AneError> {
        self.unload()?;
        let clean_rel = rel_path.strip_prefix("@model_path/").unwrap_or(rel_path);
        std::fs::write(self.tmp_dir.join(clean_rel), blob_bytes)?;
        self.load()
    }

    pub fn bundle_dir(&self) -> &Path {
        &self.tmp_dir
    }

    pub fn input_symbols(&self) -> &[String] {
        &self.input_symbols
    }

    /// Binds inputs (ordered matching sorted MIL input names) and outputs to `IOSurface`s
    /// and executes synchronous evaluation on the ANE hardware queue.
    pub fn evaluate(
        &self,
        inputs: &[&AneIoSurface],
        outputs: &[&AneIoSurface],
    ) -> Result<(), AneError> {
        let classes = resolve_classes()?;
        if !self.loaded {
            return Err(AneError::EvalFailed("ANE model not loaded".into()));
        }
        unsafe {
            let mut in_objs = Vec::with_capacity(inputs.len());
            let mut in_ptrs = Vec::with_capacity(inputs.len());
            let mut in_indices = Vec::with_capacity(inputs.len());
            let mut in_idx_ptrs = Vec::with_capacity(inputs.len());
            for (idx, surf) in inputs.iter().enumerate() {
                let obj: Option<Retained<AnyObject>> = msg_send![
                    classes.io_surface_object,
                    objectWithIOSurface: surf.as_raw()
                ];
                let obj = obj.ok_or_else(|| AneError::EvalFailed("objectWithIOSurface(input) returned nil".into()))?;
                in_ptrs.push(&*obj as *const AnyObject);
                in_objs.push(obj);
                let num = nsnumber_u32(idx as u32)?;
                in_idx_ptrs.push(&*num as *const AnyObject);
                in_indices.push(num);
            }

            let mut out_objs = Vec::with_capacity(outputs.len());
            let mut out_ptrs = Vec::with_capacity(outputs.len());
            let mut out_indices = Vec::with_capacity(outputs.len());
            let mut out_idx_ptrs = Vec::with_capacity(outputs.len());
            for (idx, surf) in outputs.iter().enumerate() {
                let obj: Option<Retained<AnyObject>> = msg_send![
                    classes.io_surface_object,
                    objectWithIOSurface: surf.as_raw()
                ];
                let obj = obj.ok_or_else(|| AneError::EvalFailed("objectWithIOSurface(output) returned nil".into()))?;
                out_ptrs.push(&*obj as *const AnyObject);
                out_objs.push(obj);
                let num = nsnumber_u32(idx as u32)?;
                out_idx_ptrs.push(&*num as *const AnyObject);
                out_indices.push(num);
            }

            let in_arr = nsarray(&in_ptrs)?;
            let in_idx_arr = nsarray(&in_idx_ptrs)?;
            let out_arr = nsarray(&out_ptrs)?;
            let out_idx_arr = nsarray(&out_idx_ptrs)?;
            let proc_idx = nsnumber_u32(0)?;

            let req: Option<Retained<AnyObject>> = msg_send![
                classes.request,
                requestWithInputs: &*in_arr,
                inputIndices: &*in_idx_arr,
                outputs: &*out_arr,
                outputIndices: &*out_idx_arr,
                procedureIndex: &*proc_idx
            ];
            let req = req.ok_or_else(|| AneError::EvalFailed("_ANERequest creation returned nil".into()))?;

            let opts = empty_nsdictionary()?;
            let mut err: *mut AnyObject = ptr::null_mut();
            let ok: Bool = msg_send![
                &*self.imm,
                evaluateWithQoS: DEFAULT_ANE_QOS,
                options: &*opts,
                request: &*req,
                error: &mut err as *mut *mut AnyObject
            ];
            if !ok.as_bool() {
                return Err(AneError::EvalFailed(nserror_description(err)));
            }
            Ok(())
        }
    }

    unsafe fn read_input_symbols(&self) -> Vec<String> {
        unsafe {
            let model: *mut AnyObject = msg_send![&*self.imm, model];
            if model.is_null() {
                return Vec::new();
            }
            let attrs: *mut AnyObject = msg_send![model, modelAttributes];
            if attrs.is_null() {
                return Vec::new();
            }
            let Ok(k_desc) = nsstring("ANEFModelDescription") else {
                return Vec::new();
            };
            let Ok(k_syms) = nsstring("kANEFModelInputSymbolsArrayKey") else {
                return Vec::new();
            };
            let desc: *mut AnyObject = msg_send![attrs, objectForKey: &*k_desc];
            if desc.is_null() {
                return Vec::new();
            }
            let syms: *mut AnyObject = msg_send![desc, objectForKey: &*k_syms];
            if syms.is_null() {
                return Vec::new();
            }
            let count: usize = msg_send![syms, count];
            let mut out = Vec::with_capacity(count);
            for i in 0..count {
                let item: *mut AnyObject = msg_send![syms, objectAtIndex: i];
                out.push(nsstring_to_rust(item));
            }
            out
        }
    }
}

impl Drop for AneCompiledModel {
    fn drop(&mut self) {
        let _ = self.unload();
        let _ = std::fs::remove_dir_all(&self.tmp_dir);
    }
}

/// Ensures an unused warning does not occur for the optional `_ANEClient` handle lookup.
pub(crate) fn _verify_client_class() -> bool {
    resolve_classes().is_ok_and(|c| !c.client.name().is_empty())
}
