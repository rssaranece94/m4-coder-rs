use derive_more::Display;

/// Microfloat weight storage and scaling format.
#[repr(C)]
#[derive(Debug, Display, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MicrofloatFormat {
    Nvfp4 = 0,
    Mxfp4 = 1,
    Mxfp8 = 2,
}
