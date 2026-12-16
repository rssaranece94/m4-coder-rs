//! Dynamic `dlopen` + `objc2` runtime bindings to `AppleNeuralEngine.framework`
//! (zero link-time dependency on private frameworks).

#![allow(unsafe_code)]

use std::{
    collections::HashMap,
    ffi::{CStr, c_char, c_void},
    path::{Path, PathBuf},
    ptr,
    sync::{
        Mutex, Once, OnceLock,
        atomic::{AtomicUsize, Ordering},
    },
};

use objc2::{
    msg_send,
    rc::{Retained, autoreleasepool},
    runtime::{AnyClass, AnyObject, Bool, Sel},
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

/// Marker file written into every bundle dir this process creates; holds the owner's PID.
const OWNER_MARKER: &str = ".m4coder-ane-owner";

/// Hex runs, optionally joined by `_` (the ANE framework on macOS 26 returns `<hash>_<hash>_<hash>`).
/// No `/`, `.` or other character can appear, so the id is always a single plain path component.
fn is_valid_hex_id(id: &str) -> bool {
    id.chars().any(|c| c.is_ascii_hexdigit()) && id.chars().all(|c| c.is_ascii_hexdigit() || c == '_')
}

/// Pure: validates the ANE-provided temp root and hex id and returns the bundle dir
/// (`<tmp_root>/<hex_id>`). Rejects empty/relative/root temp paths and ids that are not hex runs joined by `_`, so a nil
/// Objective-C string can never turn into a delete of the temp root or a relative path.
fn validate_bundle_location(
    tmp_root: &str,
    hex_id: &str,
) -> Result<PathBuf, AneError> {
    if !is_valid_hex_id(hex_id) {
        return Err(AneError::CompileFailed(format!("invalid ANE hexStringIdentifier {hex_id:?}")));
    }
    let root = Path::new(tmp_root);
    if tmp_root.is_empty() || !root.is_absolute() || root.parent().is_none() {
        return Err(AneError::CompileFailed(format!("unsafe ANE temp root {tmp_root:?}")));
    }
    Ok(root.join(hex_id))
}

fn read_marker_pid(dir: &Path) -> Option<u32> {
    std::fs::read_to_string(dir.join(OWNER_MARKER)).ok()?.trim().parse().ok()
}

/// Pure-ish (reads fs): `dir` is a direct child of `root`, has a hex name, is a real directory
/// (not a symlink), and carries our owner marker. Returns the marker PID when all hold.
fn owned_bundle_pid(
    root: &Path,
    dir: &Path,
) -> Option<u32> {
    if !root.is_absolute() || dir.parent() != Some(root) {
        return None;
    }
    if !dir.file_name()?.to_str().is_some_and(is_valid_hex_id) {
        return None;
    }
    if !std::fs::symlink_metadata(dir).ok()?.file_type().is_dir() {
        return None;
    }
    read_marker_pid(dir)
}

/// Deletion rule for our own bundle: owned (see [`owned_bundle_pid`]) and marker PID is this process.
fn should_delete_own_bundle(
    root: &Path,
    dir: &Path,
    own_pid: u32,
) -> bool {
    owned_bundle_pid(root, dir) == Some(own_pid)
}

/// Deletion rule for the startup sweep: owned bundle whose marker PID is not alive.
fn should_sweep_bundle(
    root: &Path,
    dir: &Path,
    pid_alive: &dyn Fn(u32) -> bool,
) -> bool {
    owned_bundle_pid(root, dir).is_some_and(|pid| !pid_alive(pid))
}

fn process_is_alive(pid: u32) -> bool {
    if pid == std::process::id() {
        return true;
    }
    if pid == 0 || pid > i32::MAX as u32 {
        return true; // never treat nonsense PIDs as dead (kill(0)/kill(-1) target groups)
    }
    // SAFETY: signal 0 only performs existence/permission checks.
    let rc = unsafe { libc::kill(pid as libc::pid_t, 0) };
    rc == 0 || std::io::Error::last_os_error().raw_os_error() != Some(libc::ESRCH)
}

/// Removes stale bundle dirs under `root` left by dead processes. Returns the number removed.
fn sweep_stale_bundles(
    root: &Path,
    pid_alive: &dyn Fn(u32) -> bool,
) -> usize {
    let Ok(entries) = std::fs::read_dir(root) else {
        return 0;
    };
    entries
        .flatten()
        .map(|entry| entry.path())
        .filter(|dir| should_sweep_bundle(root, dir, pid_alive))
        .filter(|dir| std::fs::remove_dir_all(dir).is_ok())
        .count()
}

fn sweep_once(root: &Path) {
    static SWEEP: Once = Once::new();
    SWEEP.call_once(|| {
        let removed = sweep_stale_bundles(root, &process_is_alive);
        if removed > 0 {
            eprintln!("[ane] startup sweep removed {removed} stale bundle dir(s) from {}", root.display());
        }
    });
}

/// State of an existing owner marker, as seen by [`marker_ownership`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MarkerState {
    Absent,
    /// Present but not a parsable PID (e.g. mid-write by another thread/process).
    Unreadable,
    Pid(u32),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Ownership {
    /// No marker yet: create it exclusively and own the dir.
    Create,
    /// Dead or our own PID: atomically replace the marker and own the dir.
    Take,
    /// Live foreign PID or unreadable marker: use the bundle but never delete it.
    NonOwner,
}

/// Pure ownership decision for a bundle dir this process is about to use.
fn marker_ownership(
    state: MarkerState,
    own_pid: u32,
    pid_alive: &dyn Fn(u32) -> bool,
) -> Ownership {
    match state {
        MarkerState::Absent => Ownership::Create,
        MarkerState::Unreadable => Ownership::NonOwner,
        MarkerState::Pid(pid) if pid == own_pid || !pid_alive(pid) => Ownership::Take,
        MarkerState::Pid(_) => Ownership::NonOwner,
    }
}

/// Creates the dir and claims the owner marker. Returns whether this process owns the dir.
fn claim_marker(
    dir: &Path,
    own_pid: u32,
    pid_alive: &dyn Fn(u32) -> bool,
) -> std::io::Result<bool> {
    use std::io::Write;
    std::fs::create_dir_all(dir.join("weights"))?;
    let marker = dir.join(OWNER_MARKER);
    match std::fs::OpenOptions::new().write(true).create_new(true).open(&marker) {
        Ok(mut file) => {
            file.write_all(own_pid.to_string().as_bytes())?;
            Ok(true)
        },
        Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
            let state = match std::fs::read_to_string(&marker) {
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => MarkerState::Absent,
                Err(_) => MarkerState::Unreadable,
                Ok(text) => text.trim().parse().map_or(MarkerState::Unreadable, MarkerState::Pid),
            };
            match marker_ownership(state, own_pid, pid_alive) {
                Ownership::Create | Ownership::Take => {
                    let tmp = dir.join(format!("{OWNER_MARKER}.tmp.{own_pid}"));
                    std::fs::write(&tmp, own_pid.to_string())?;
                    std::fs::rename(&tmp, &marker)?;
                    Ok(true)
                },
                Ownership::NonOwner => Ok(false),
            }
        },
        Err(err) => Err(err),
    }
}

/// Per-hex-id in-process refcount (plus "some holder owns the dir"). Acquire and the final
/// release-with-removal both run under one lock, so a concurrent acquire of the same id waits
/// until the removal finishes and then re-creates the dir. The lock is never held across ANE calls.
#[derive(Default)]
struct BundleRefs(Mutex<HashMap<String, (usize, bool)>>);

impl BundleRefs {
    /// Runs `claim` under the lock; on success bumps the count (owner flag is OR-ed in).
    fn acquire_with(
        &self,
        id: &str,
        claim: impl FnOnce() -> std::io::Result<bool>,
    ) -> std::io::Result<()> {
        let mut map = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let owner = claim()?;
        let entry = map.entry(id.to_owned()).or_insert((0, false));
        entry.0 += 1;
        entry.1 |= owner;
        Ok(())
    }

    /// Decrements; if last, runs `on_last(owned)` while still holding the lock.
    fn release_with(
        &self,
        id: &str,
        on_last: impl FnOnce(bool),
    ) {
        let mut map = self.0.lock().unwrap_or_else(|e| e.into_inner());
        match map.get_mut(id) {
            Some(entry) if entry.0 > 1 => entry.0 -= 1,
            Some(_) => {
                let owned = map.remove(id).is_some_and(|e| e.1);
                on_last(owned);
            },
            None => {},
        }
    }
}

/// RAII holder of one bundle refcount; releases (and, if last and owner, deletes the dir) on drop,
/// so every error path and panic releases the count.
struct BundleRefGuard {
    id: String,
    dir: PathBuf,
}

impl BundleRefGuard {
    fn acquire(
        id: &str,
        dir: &Path,
    ) -> std::io::Result<Self> {
        let own = std::process::id();
        bundle_refs().acquire_with(id, || claim_marker(dir, own, &process_is_alive))?;
        Ok(Self {
            id: id.to_owned(),
            dir: dir.to_owned(),
        })
    }
}

impl Drop for BundleRefGuard {
    fn drop(&mut self) {
        bundle_refs().release_with(&self.id, |owned| {
            if owned {
                remove_own_bundle(&self.dir);
            }
        });
    }
}

static BUNDLE_REFS: OnceLock<BundleRefs> = OnceLock::new();

fn bundle_refs() -> &'static BundleRefs {
    BUNDLE_REFS.get_or_init(BundleRefs::default)
}

/// Deletes `dir` only if it passes [`should_delete_own_bundle`].
fn remove_own_bundle(dir: &Path) {
    if let Some(root) = dir.parent()
        && should_delete_own_bundle(root, dir, std::process::id())
    {
        let _ = std::fs::remove_dir_all(dir);
    }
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

/// The failure reason is leaked exactly once (inside the `OnceLock` initializer), never per call.
static ANE_CLASSES: OnceLock<Result<AneClasses, &'static str>> = OnceLock::new();

/// Maps a stored resolution result to a caller-facing result without allocating or leaking.
fn map_class_resolution<'a, T>(res: &'a Result<T, &'static str>) -> Result<&'a T, AneError> {
    res.as_ref().map_err(|reason| AneError::Unavailable(reason))
}

/// Returns the first selector in `names` that `cls` does not implement (class-side or instance-side).
fn first_missing_selector<'a>(
    cls: &AnyClass,
    class_side: bool,
    names: &[&'a CStr],
) -> Option<&'a CStr> {
    names.iter().copied().find(|name| {
        let sel = Sel::register(name);
        if class_side {
            cls.class_method(sel).is_none()
        } else {
            cls.instance_method(sel).is_none()
        }
    })
}

/// Verifies every private selector this module sends. A mismatch (OS update, different ANE stack) must
/// surface as `Unavailable` so the engine falls back to Metal instead of aborting on an unrecognized selector.
fn verify_selectors(
    classes: &[(&'static str, &AnyClass, bool, &[&CStr])]
) -> Result<(), String> {
    for &(label, cls, class_side, names) in classes {
        if let Some(missing) = first_missing_selector(cls, class_side, names) {
            return Err(format!(
                "{label} does not implement {} selector {}",
                if class_side {
                    "class"
                } else {
                    "instance"
                },
                missing.to_string_lossy()
            ));
        }
    }
    Ok(())
}

fn resolve_classes() -> Result<&'static AneClasses, AneError> {
    let res = ANE_CLASSES.get_or_init(|| {
        load_classes().map_err(|reason| -> &'static str { Box::leak(reason.into_boxed_str()) })
    });
    map_class_resolution(res)
}

fn load_classes() -> Result<AneClasses, String> {
    unsafe {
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

        let mut checks: Vec<(&'static str, &AnyClass, bool, &[&CStr])> = vec![
            (
                "_ANEInMemoryModelDescriptor",
                in_memory_descriptor,
                true,
                &[c"modelWithMILText:weights:optionsPlist:"],
            ),
            ("_ANEInMemoryModel", in_memory_model, true, &[c"inMemoryModelWithDescriptor:"]),
            (
                "_ANEInMemoryModel",
                in_memory_model,
                false,
                &[
                    c"hexStringIdentifier",
                    c"model",
                    c"compileWithQoS:options:error:",
                    c"loadWithQoS:options:error:",
                    c"unloadWithQoS:error:",
                    c"evaluateWithQoS:options:request:error:",
                ],
            ),
            (
                "_ANERequest",
                request,
                true,
                &[c"requestWithInputs:inputIndices:outputs:outputIndices:procedureIndex:"],
            ),
            ("_ANEIOSurfaceObject", io_surface_object, true, &[c"objectWithIOSurface:"]),
        ];
        if let Some(dev) = device_info {
            checks.push(("_ANEDeviceInfo", dev, true, &[c"hasANE", c"numANECores"]));
        }
        verify_selectors(&checks)?;

        Ok(AneClasses {
            _dl_handle: handle,
            in_memory_descriptor,
            in_memory_model,
            request,
            io_surface_object,
            client,
            device_info,
        })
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
    // The architecture string is autoreleased; copy it into a `String` before the pool drains.
    autoreleasepool(|_| unsafe {
        let has_ane: Bool = msg_send![dev_cls, hasANE];
        let num_cores: u32 = msg_send![dev_cls, numANECores];
        // Diagnostic only: optional, so a missing selector reports "unknown" instead of disabling ANE.
        let arch_sel = objc2::sel!(aneArchitectureType);
        let architecture = if dev_cls.class_method(arch_sel).is_some() {
            let arch_obj: *mut AnyObject = msg_send![dev_cls, aneArchitectureType];
            nsstring_to_rust(arch_obj)
        } else {
            "unknown".to_string()
        };
        Some(AneDeviceInfo {
            has_ane: has_ane.as_bool(),
            num_cores,
            architecture,
        })
    })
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
    /// Last field: dropped after `Drop::drop` has unloaded the program, then removes the dir if last owner.
    _bundle_ref: BundleRefGuard,
}

// SAFETY: the `_ANEInMemoryModel` is only ever used by one thread at a time (callers share it behind a
// `Mutex`, see `OrionTemplateCache`), so moving it between threads is sound. It is deliberately NOT `Sync`:
// `evaluate`/`load`/`unload` on the private ANE object are not known to be safe to call concurrently.
unsafe impl Send for AneCompiledModel {}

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

        // Every autoreleased Objective-C temporary created below is released when the pool drains; only the
        // owned (`Retained`) `imm` escapes inside the returned model.
        autoreleasepool(|_| unsafe {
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
            let tmp_dir = validate_bundle_location(&tmp_root, &hex_id)?;
            sweep_once(Path::new(&tmp_root));
            // RAII: every `?`/panic below releases the count (and removes the dir if last owner).
            let bundle_ref = BundleRefGuard::acquire(&hex_id, &tmp_dir)?;
            write_bundle(&tmp_dir, mil_text, blob_weights)?;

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
                return Err(AneError::CompileFailed(msg));
            }

            let mut compiled_model = Self {
                imm,
                tmp_dir,
                input_symbols: Vec::new(),
                loaded: false,
                _bundle_ref: bundle_ref,
            };
            // On load failure `?` drops `compiled_model`, whose Drop releases the refcount.
            compiled_model.load()?;
            compiled_model.input_symbols = compiled_model.read_input_symbols();
            Ok(compiled_model)
        })
    }

    pub fn load(&mut self) -> Result<(), AneError> {
        if self.loaded {
            return Ok(());
        }
        autoreleasepool(|_| unsafe {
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
        })
    }

    pub fn unload(&mut self) -> Result<(), AneError> {
        if !self.loaded {
            return Ok(());
        }
        autoreleasepool(|_| unsafe {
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
        })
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
        autoreleasepool(|_| unsafe {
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
        })
    }

    unsafe fn read_input_symbols(&self) -> Vec<String> {
        unsafe {
            let model: *mut AnyObject = msg_send![&*self.imm, model];
            if model.is_null() {
                return Vec::new();
            }
            // `model` is a private `_ANEModel`; its class is only known at runtime, so check before sending.
            let responds: Bool = msg_send![model, respondsToSelector: objc2::sel!(modelAttributes)];
            if !responds.as_bool() {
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

/// Writes `model.mil` and the weight blobs.
fn write_bundle(
    tmp_dir: &Path,
    mil_text: &str,
    blob_weights: &[(&str, &[u8])],
) -> Result<(), AneError> {
    std::fs::create_dir_all(tmp_dir.join("weights"))?;
    std::fs::write(tmp_dir.join("model.mil"), mil_text.as_bytes())?;
    for (rel_path, bytes) in blob_weights {
        let clean_rel = rel_path.strip_prefix("@model_path/").unwrap_or(rel_path);
        let full_path = tmp_dir.join(clean_rel);
        if let Some(parent) = full_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(full_path, bytes)?;
    }
    Ok(())
}

impl Drop for AneCompiledModel {
    fn drop(&mut self) {
        // Always unload our own program; the refcount guard (dropped after this) gates dir removal only.
        let _ = self.unload();
    }
}

/// Ensures an unused warning does not occur for the optional `_ANEClient` handle lookup.
pub(crate) fn _verify_client_class() -> bool {
    resolve_classes().is_ok_and(|c| !c.client.name().is_empty())
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicU32;

    use super::*;

    static SEQ: AtomicU32 = AtomicU32::new(0);

    fn scratch_root() -> PathBuf {
        let root = std::env::temp_dir().join(format!(
            "m4ane-test-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&root).unwrap();
        root
    }

    fn make_bundle(
        root: &Path,
        name: &str,
        marker: Option<&str>,
    ) -> PathBuf {
        let dir = root.join(name);
        std::fs::create_dir_all(dir.join("weights")).unwrap();
        if let Some(pid) = marker {
            std::fs::write(dir.join(OWNER_MARKER), pid).unwrap();
        }
        dir
    }

    #[uzu_engine_macros::uzu_test]
    fn validate_rejects_bad_hex_ids_and_roots() {
        assert!(validate_bundle_location("/var/tmp/", "").is_err());
        assert!(validate_bundle_location("/var/tmp/", "../etc").is_err());
        assert!(validate_bundle_location("/var/tmp/", "abcg").is_err());
        assert!(validate_bundle_location("", "abcdef").is_err());
        assert!(validate_bundle_location("relative/tmp", "abcdef").is_err());
        assert!(validate_bundle_location("/", "abcdef").is_err());
        assert_eq!(validate_bundle_location("/var/tmp/", "0aF9").unwrap(), PathBuf::from("/var/tmp/0aF9"));
    }

    /// The ANE framework on M4 (macOS 26) returns three SHA-256 hashes joined by `_`
    /// (network, weights, options): the id must be accepted, or every ANE compile falls back to Metal.
    #[uzu_engine_macros::uzu_test]
    fn validate_accepts_underscore_joined_framework_ids() {
        let id = "F7FFB88D241077CA098FD4D82A3EB34359A0A3917BDDA2C51EDDD78D01C076DE_\
                  DF3F619804A92FDB4057192DC43DD748EA778ADC52BC498CE80524C014B81119_\
                  E3B0C44298FC1C149AFBF4C8996FB92427AE41E4649B934CA495991B7852B855";
        assert_eq!(validate_bundle_location("/var/tmp/", id).unwrap(), PathBuf::from("/var/tmp/").join(id));
        assert!(validate_bundle_location("/var/tmp/", "_").is_err());
        assert!(validate_bundle_location("/var/tmp/", "ab_../cd").is_err());
        assert!(validate_bundle_location("/var/tmp/", "ab_cd/ef").is_err());
        assert!(validate_bundle_location("/var/tmp/", "ab cd").is_err());
    }

    #[uzu_engine_macros::uzu_test]
    fn delete_rule_requires_child_hex_and_own_marker() {
        let root = scratch_root();
        let own = std::process::id();
        let ours = make_bundle(&root, "abc123", Some(&own.to_string()));
        let foreign = make_bundle(&root, "abc124", Some("1"));
        let unmarked = make_bundle(&root, "abc125", None);
        let non_hex = make_bundle(&root, "not-hex", Some(&own.to_string()));
        assert!(should_delete_own_bundle(&root, &ours, own));
        assert!(!should_delete_own_bundle(&root, &foreign, own));
        assert!(!should_delete_own_bundle(&root, &unmarked, own));
        assert!(!should_delete_own_bundle(&root, &non_hex, own));
        assert!(!should_delete_own_bundle(&root, &root, own));
        assert!(!should_delete_own_bundle(&root, &ours.join("weights"), own));
        assert!(!should_delete_own_bundle(Path::new("relative"), Path::new("relative/abc"), own));
        remove_own_bundle(&unmarked);
        assert!(unmarked.exists(), "unmarked dir must never be deleted");
        remove_own_bundle(&ours);
        assert!(!ours.exists());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[uzu_engine_macros::uzu_test]
    fn sweep_removes_only_dead_pid_marked_hex_children() {
        let root = scratch_root();
        let dead = make_bundle(&root, "dead01", Some("424242"));
        let live = make_bundle(&root, "live01", Some("777"));
        let unmarked = make_bundle(&root, "nomark", None);
        let unmarked_hex = make_bundle(&root, "beef01", None);
        let non_hex = make_bundle(&root, "zz-dead", Some("424242"));
        let garbage = make_bundle(&root, "beef02", Some("not-a-pid"));
        let outer = make_bundle(&root, "cafe01", None);
        let nested = make_bundle(&outer, "dead02", Some("424242"));
        let alive = |pid: u32| pid != 424242;

        assert_eq!(sweep_stale_bundles(&root, &alive), 1);
        assert!(!dead.exists());
        for kept in [&live, &unmarked, &unmarked_hex, &non_hex, &garbage, &outer, &nested] {
            assert!(kept.exists(), "{} must be kept", kept.display());
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[uzu_engine_macros::uzu_test]
    fn process_is_alive_detects_self_and_dead() {
        assert!(process_is_alive(std::process::id()));
        assert!(process_is_alive(0));
        // A just-reaped child is a reliably dead PID.
        let mut child = std::process::Command::new("true").spawn().unwrap();
        let pid = child.id();
        child.wait().unwrap();
        assert!(!process_is_alive(pid));
    }

    #[uzu_engine_macros::uzu_test]
    fn bundle_refs_only_last_release_removes_and_only_if_owner() {
        let refs = BundleRefs::default();
        refs.acquire_with("ab", || Ok(true)).unwrap();
        refs.acquire_with("ab", || Ok(false)).unwrap();
        let mut removed = Vec::new();
        refs.release_with("ab", |o| removed.push(o));
        assert!(removed.is_empty(), "winner still alive: loser must not remove");
        refs.release_with("ab", |o| removed.push(o));
        assert_eq!(removed, [true], "owner flag is OR-ed across holders");
        refs.acquire_with("cd", || Ok(false)).unwrap();
        refs.release_with("cd", |o| removed.push(o));
        assert_eq!(removed, [true, false], "non-owner never removes");
        assert!(refs.acquire_with("ef", || Err(std::io::Error::other("x"))).is_err());
        refs.release_with("ef", |o| removed.push(o));
        assert_eq!(removed.len(), 2, "failed claim must not leak a count");
    }

    #[uzu_engine_macros::uzu_test]
    fn acquire_waits_for_in_progress_final_removal() {
        use std::sync::atomic::AtomicBool;
        let refs = BundleRefs::default();
        refs.acquire_with("ab", || Ok(true)).unwrap();
        let removal_done = AtomicBool::new(false);
        let acquired_before_done = AtomicBool::new(false);
        let (refs, removal_done) = (&refs, &removal_done);
        std::thread::scope(|scope| {
            let (started_tx, started_rx) = std::sync::mpsc::channel();
            scope.spawn(move || {
                refs.release_with("ab", |_| {
                    started_tx.send(()).unwrap();
                    std::thread::sleep(std::time::Duration::from_millis(100));
                    removal_done.store(true, Ordering::SeqCst);
                });
            });
            started_rx.recv().unwrap();
            refs.acquire_with("ab", || {
                acquired_before_done.store(!removal_done.load(Ordering::SeqCst), Ordering::SeqCst);
                Ok(true)
            })
            .unwrap();
        });
        assert!(!acquired_before_done.load(Ordering::SeqCst), "acquire must wait for removal to finish");
    }

    #[uzu_engine_macros::uzu_test]
    fn marker_ownership_decisions() {
        let alive = |pid: u32| pid == 10;
        assert_eq!(marker_ownership(MarkerState::Absent, 1, &alive), Ownership::Create);
        assert_eq!(marker_ownership(MarkerState::Pid(1), 1, &alive), Ownership::Take);
        assert_eq!(marker_ownership(MarkerState::Pid(99), 1, &alive), Ownership::Take, "dead pid");
        assert_eq!(marker_ownership(MarkerState::Pid(10), 1, &alive), Ownership::NonOwner, "live foreign");
        assert_eq!(marker_ownership(MarkerState::Unreadable, 1, &alive), Ownership::NonOwner);
    }

    #[uzu_engine_macros::uzu_test]
    fn claim_marker_never_takes_live_foreign_marker() {
        let root = scratch_root();
        let own = std::process::id();
        let fresh = root.join("ab01");
        assert!(claim_marker(&fresh, own, &|_| true).unwrap());
        assert_eq!(read_marker_pid(&fresh), Some(own));
        let foreign = make_bundle(&root, "ab02", Some("4242"));
        assert!(!claim_marker(&foreign, own, &|pid| pid == 4242).unwrap());
        assert_eq!(read_marker_pid(&foreign), Some(4242), "live foreign marker untouched");
        assert!(claim_marker(&foreign, own, &|_| false).unwrap(), "dead owner: take over");
        assert_eq!(read_marker_pid(&foreign), Some(own));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[uzu_engine_macros::uzu_test]
    fn repeated_resolution_errors_reuse_one_static_message() {
        let stored: Result<u8, &'static str> = Err("missing _ANEClient");
        let first = match map_class_resolution(&stored) {
            Err(AneError::Unavailable(msg)) => msg,
            _ => panic!("expected Unavailable"),
        };
        for _ in 0..1000 {
            match map_class_resolution(&stored) {
                Err(AneError::Unavailable(msg)) => assert!(std::ptr::eq(first, msg), "must not allocate/leak per call"),
                _ => panic!("expected Unavailable"),
            }
        }
        assert!(matches!(map_class_resolution::<u8>(&Ok(7)), Ok(7)));
    }

    #[uzu_engine_macros::uzu_test]
    fn selector_check_reports_missing_class_and_instance_selectors() {
        let ns_string = AnyClass::get(c"NSString").unwrap();
        assert_eq!(first_missing_selector(ns_string, true, &[c"stringWithUTF8String:"]), None);
        assert_eq!(first_missing_selector(ns_string, false, &[c"UTF8String", c"length"]), None);
        assert_eq!(
            first_missing_selector(ns_string, true, &[c"stringWithUTF8String:", c"m4coderNoSuchSelector:"]),
            Some(c"m4coderNoSuchSelector:")
        );
        // A class-side selector is not an instance-side selector (and vice versa).
        assert_eq!(first_missing_selector(ns_string, false, &[c"stringWithUTF8String:"]), Some(c"stringWithUTF8String:"));
        let err = verify_selectors(&[("NSString", ns_string, false, &[c"UTF8String", c"bogus"])]).unwrap_err();
        assert!(err.contains("NSString") && err.contains("instance") && err.contains("bogus"), "{err}");
        assert!(verify_selectors(&[("NSString", ns_string, true, &[c"stringWithUTF8String:"])]).is_ok());
    }

    #[uzu_engine_macros::uzu_test]
    fn device_info_and_is_available_do_not_accumulate_autoreleased_objects() {
        // Smoke: repeated calls succeed (or consistently report None) and never abort.
        let first = device_info().map(|d| (d.has_ane, d.num_cores, d.architecture));
        for _ in 0..200 {
            assert_eq!(device_info().map(|d| (d.has_ane, d.num_cores, d.architecture)), first);
        }
    }
}
