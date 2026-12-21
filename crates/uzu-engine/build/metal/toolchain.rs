use std::{
    env::{self},
    ffi::OsString,
    fs,
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

use anyhow::{Context, bail};
use serde::Deserialize;
use tempfile::NamedTempFile;

use super::ast::{MetalAstKind, MetalAstNode, MetalKernelInfo};

#[derive(Debug)]
enum MetalSdk {
    MacOSX,
    MacCatalyst,
    IPhoneOS,
    IPhoneSimulator,
}

impl MetalSdk {
    fn from_env() -> anyhow::Result<Self> {
        let target = env::var("TARGET").context("missing TARGET")?;
        let target_os = env::var("CARGO_CFG_TARGET_OS").context("missing CARGO_CFG_TARGET_OS")?;
        let target_env = env::var("CARGO_CFG_TARGET_ENV").context("missing CARGO_CFG_TARGET_ENV")?;

        if target_os == "ios" {
            if target.contains("macabi") || target_env == "macabi" {
                Ok(Self::MacCatalyst)
            } else if target.contains("ios") && (target.contains("86_64") || target_env == "sim") {
                Ok(Self::IPhoneSimulator)
            } else {
                Ok(Self::IPhoneOS)
            }
        } else if target_os == "macos" {
            Ok(Self::MacOSX)
        } else {
            bail!("cannot find matching metal sdk for ({target:?}, {target_os:?}, {target_env:?})");
        }
    }

    fn to_str(&self) -> &'static str {
        match self {
            Self::MacOSX | Self::MacCatalyst => "macosx",
            Self::IPhoneOS => "iphoneos",
            Self::IPhoneSimulator => "iphonesimulator",
        }
    }

    fn os(&self) -> &'static str {
        match self {
            Self::MacOSX | Self::MacCatalyst => "macosx",
            Self::IPhoneOS | Self::IPhoneSimulator => "ios",
        }
    }
}

const METAL_STD: &str = "metal4.1";
const METAL_MIN_OS: &str = "27.0";
/// Build-time overrides of [`METAL_STD`] / [`METAL_MIN_OS`], for running on an older macOS (e.g. `metal4.0` / `26.0`
/// on macOS 26). Unset means the defaults; kernels that need the newer language then fail to compile, loudly.
const METAL_STD_ENV: &str = "UZU_METAL_STD";
const METAL_MIN_OS_ENV: &str = "UZU_METAL_MIN_OS";

/// `name`'s value when set and non-blank, else `default`; cargo re-runs the build script when it changes.
fn env_or(
    name: &str,
    default: &str,
) -> String {
    println!("cargo::rerun-if-env-changed={name}");
    env::var(name)
        .ok()
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty())
        .unwrap_or(default.to_owned())
}

#[derive(Debug)]
pub struct MetalToolchain {
    sdk: MetalSdk,
    metal_std: String,
    use_metal_toolchain: bool,
    opt_flags: Box<[OsString]>,
    extra_options: Box<[OsString]>,
    modules_cache_path: PathBuf,
    include_dir: PathBuf,
    cache_key: [u8; blake3::OUT_LEN],
}

impl MetalToolchain {
    pub fn new(
        modules_cache_path: PathBuf,
        include_dir: PathBuf,
    ) -> anyhow::Result<Self> {
        let sdk = MetalSdk::from_env().context("cannot get sdk")?;

        let opt_level_flags = match env::var("OPT_LEVEL").context("missing OPT_LEVEL")?.as_str() {
            "0" => vec![OsString::from("-O1")], // matmul kernels compiled with -O0 are broken and require a reboot to unfreeze the os
            _ => vec![OsString::from("-O2")],   // treat levels everything else (1,2,3,s,z) as O2 for metal
        };

        let debug_flags = match env::var("DEBUG").context("missing DEBUG")?.as_str() {
            "false" => vec![],
            "true" => vec![
                OsString::from("-gline-tables-only"), // debug with line tables only
                OsString::from("-frecord-sources"),   // include source code
            ],
            debug => bail!("Unknown DEBUG value {debug}"),
        };

        let opt_flags = [opt_level_flags, debug_flags].concat().into_boxed_slice();

        // Prefer the SDK-selected compiler when present, then fall back to Apple's separately
        // downloaded MetalToolchain. Some Xcode installs have only the former; others expose a
        // stub there and require the latter.
        let default_probe = Self::xcrun_probe(&sdk, false, &["metal", "--version"]);
        let use_metal_toolchain = !default_probe.as_ref().is_ok_and(|output| output.status.success());
        if use_metal_toolchain {
            let explicit_probe = Self::xcrun_probe(&sdk, true, &["metal", "--version"])
                .context("default xcrun Metal compiler failed and MetalToolchain fallback could not run")?;
            if !explicit_probe.status.success() {
                bail!(
                    "neither SDK-selected metal nor MetalToolchain works: {}",
                    String::from_utf8_lossy(&explicit_probe.stderr)
                );
            }
        }

        let metal_std = env_or(METAL_STD_ENV, METAL_STD);
        let metal_min_os = env_or(METAL_MIN_OS_ENV, METAL_MIN_OS);
        if metal_std != METAL_STD || metal_min_os != METAL_MIN_OS {
            println!(
                "cargo::warning=Metal kernels built with -std={metal_std}, min OS {metal_min_os} ({METAL_STD_ENV}/{METAL_MIN_OS_ENV} override)"
            );
        }
        let extra_options: Box<[OsString]> =
            Box::new([OsString::from(format!("-m{}-version-min={metal_min_os}", sdk.os()))]);

        let cache_key = {
            let mut hasher = blake3::Hasher::new();

            hasher.update(sdk.to_str().as_bytes());
            hasher.update(b"\0");
            hasher.update(metal_std.as_bytes());
            hasher.update(b"\0");
            for flag in opt_flags.iter().chain(extra_options.iter()) {
                hasher.update(flag.as_encoded_bytes());
                hasher.update(b"\0");
            }

            for args in [&["metal", "--version"][..], &["--show-sdk-version"][..], &["--show-sdk-build-version"][..]] {
                let output = Self::xcrun_probe(&sdk, use_metal_toolchain, args)
                    .with_context(|| format!("cannot execute xcrun {}", args.join(" ")))?;
                if !output.status.success() {
                    bail!("xcrun {} failed: {}", args.join(" "), String::from_utf8_lossy(&output.stderr));
                }
                hasher.update(&output.stdout);
                hasher.update(b"\0");
                hasher.update(&output.stderr);
                hasher.update(b"\0");
            }

            hasher.finalize().into()
        };

        Ok(Self {
            sdk,
            metal_std,
            use_metal_toolchain,
            opt_flags,
            extra_options,
            modules_cache_path,
            include_dir,
            cache_key,
        })
    }

    fn xcrun_probe(
        sdk: &MetalSdk,
        use_metal_toolchain: bool,
        args: &[&str],
    ) -> std::io::Result<std::process::Output> {
        let mut cmd = Command::new("xcrun");
        if use_metal_toolchain {
            cmd.args(["--toolchain", "MetalToolchain"]);
        }
        cmd.args(["-sdk", sdk.to_str()]).args(args).output()
    }

    fn xcrun(&self) -> Command {
        let mut cmd = Command::new("xcrun");
        if self.use_metal_toolchain {
            cmd.args(["--toolchain", "MetalToolchain"]);
        }
        cmd.args(["-sdk", self.sdk.to_str()]);
        cmd
    }

    pub fn cache_key(&self) -> &[u8; blake3::OUT_LEN] {
        &self.cache_key
    }

    fn add_common_args(
        &self,
        cmd: &mut Command,
    ) {
        let mut modules_cache_path_arg = OsString::from("-fmodules-cache-path=");
        modules_cache_path_arg.push(&self.modules_cache_path);
        cmd.arg(modules_cache_path_arg);
        cmd.arg("-I").arg(&self.include_dir);
    }

    pub fn analyze(
        &self,
        path: impl AsRef<Path>,
    ) -> anyhow::Result<(Vec<MetalKernelInfo>, Vec<Box<str>>)> {
        let path = path.as_ref();

        let depfile_path = NamedTempFile::new().context("cannot create temporary file")?;

        let mut cmd = self.xcrun();
        cmd.arg("metal")
            .args(["-x", "metal"])
            .arg(format!("-std={}", self.metal_std))
            .args(self.extra_options.as_ref());

        self.add_common_args(&mut cmd);

        cmd.arg("-DDSL_ANALYZE")
            .arg(path)
            .arg("-fsyntax-only")
            .args(["-MMD", "-MF"])
            .arg(depfile_path.path())
            .args(["-Xclang", "-ast-dump=json"])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        let analyze_output = cmd.output().context("cannot execute metal analyzer")?;

        if !analyze_output.status.success() {
            bail!("metal analyzer failed: {}", String::from_utf8_lossy(&analyze_output.stderr));
        }

        let source_contents = fs::read_to_string(path).context("cannot read source file")?;

        let mut deserializer = serde_json::Deserializer::from_slice(&analyze_output.stdout);
        deserializer.disable_recursion_limit();
        let ast_root = MetalAstNode::deserialize(&mut deserializer).context("cannot deserialize ast dump")?;

        if !matches!(&ast_root.kind, MetalAstKind::TranslationUnitDecl) {
            bail!(
                "unexpected kind of ast root: MetalAstKind::TranslationUnitDecl expected, but {:?} found",
                ast_root.kind
            );
        }

        let kernel_infos = ast_root
            .inner
            .into_iter()
            .filter_map(|node| MetalKernelInfo::from_ast_node_and_source(node, &source_contents).transpose())
            .collect::<anyhow::Result<Vec<_>>>()
            .context("cannot parse kernel infos from AST")?;

        let depfile_contents = fs::read_to_string(depfile_path.path()).context("cannot read depfile")?;

        let dependencies = depfile::parse(&depfile_contents)
            .map_err(|e| anyhow::anyhow!("cannot parse depfile: {e}"))?
            .iter()
            .flat_map(|(_, d)| d)
            .map(|f| f.as_ref().into())
            .collect::<Vec<_>>();

        Ok((kernel_infos, dependencies))
    }

    pub fn emit_probe_ir(
        &self,
        include_dir: &Path,
        probe: &str,
    ) -> anyhow::Result<String> {
        let source = NamedTempFile::new().context("cannot create intrinsic probe")?;
        fs::write(source.path(), probe).context("cannot write intrinsic probe")?;
        let mut cmd = self.xcrun();
        cmd.arg("metal")
            .args(["-x", "metal"])
            .arg(format!("-std={}", self.metal_std))
            .args(self.extra_options.as_ref());
        self.add_common_args(&mut cmd);
        let result = cmd
            .arg("-I")
            .arg(include_dir)
            .args(["-O2", "-S", "-emit-llvm", "-o", "-"])
            .arg(source.path())
            .output()
            .context("cannot compile Metal intrinsic probe")?;
        if !result.status.success() {
            bail!("Metal intrinsic probe failed: {}", String::from_utf8_lossy(&result.stderr));
        }
        String::from_utf8(result.stdout).context("invalid UTF-8 in intrinsic probe IR")
    }

    pub fn archive_ir(
        &self,
        sources: &[PathBuf],
        output: &Path,
    ) -> anyhow::Result<()> {
        let result = self
            .xcrun()
            .arg("metal")
            .args(self.extra_options.as_ref())
            .args(["-O2", "--emit-static-lib", "-x", "ir"])
            .args(sources)
            .arg("-o")
            .arg(output)
            .output()
            .context("cannot execute Metal static linker")?;
        if !result.status.success() {
            bail!("cannot build Metal intrinsics archive: {}", String::from_utf8_lossy(&result.stderr));
        }
        Ok(())
    }

    pub fn compile(
        &self,
        source: impl AsRef<Path>,
        footer_path: impl AsRef<Path>,
        intrinsics: &Path,
        output: impl AsRef<Path>,
    ) -> anyhow::Result<Option<Box<str>>> {
        let mut cmd = self.xcrun();
        cmd.arg("metal")
            .args(["-x", "metal"])
            .arg(format!("-std={}", self.metal_std))
            .args(self.extra_options.as_ref())
            .args(self.opt_flags.as_ref());

        self.add_common_args(&mut cmd);

        cmd.arg("-include")
            .arg(source.as_ref())
            .arg(footer_path.as_ref())
            .args(["-x", "none"])
            .arg(intrinsics)
            .arg("-o")
            .arg(output.as_ref())
            .stderr(Stdio::piped());

        let compile_output = cmd.output().context("cannot execute metal compiler")?;

        let stderr = String::from_utf8_lossy(&compile_output.stderr).into_owned().into_boxed_str();

        if !compile_output.status.success() {
            bail!("metal compiler failed: {stderr}");
        }

        let warnings = if !stderr.is_empty() {
            Some(stderr)
        } else {
            None
        };

        Ok(warnings)
    }
}
