//! Runtime Probe for Native NVIDIA Streamline (DLSS / Frame Gen / Reflex) & AMD FidelityFX FSR 3.1 DLLs

use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UpscalerBackendChoice {
    AutoBest,
    WgslEasuRcas,
    NvidiaDlss,
    AmdFsr3,
}

impl UpscalerBackendChoice {
    pub fn label(self) -> &'static str {
        match self {
            Self::AutoBest => "Auto (Best GPU)",
            Self::WgslEasuRcas => "WGSL EASU+RCAS",
            Self::NvidiaDlss => "NVIDIA DLSS",
            Self::AmdFsr3 => "AMD FSR 3.1",
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct NativeUpscalerProbe {
    pub dlss_sr_dll: bool,
    pub dlss_fg_dll: bool,
    pub reflex_supported: bool,
    pub fsr3_dll: bool,
    pub search_hint: String,
}

impl NativeUpscalerProbe {
    pub fn detect() -> Self {
        let mut dirs: Vec<PathBuf> = vec![PathBuf::from("."), PathBuf::from("./bin")];
        if let Ok(exe) = std::env::current_exe() {
            if let Some(p) = exe.parent() {
                dirs.push(p.to_path_buf());
                dirs.push(p.join("bin"));
            }
        }
        let has_any = |name: &str| -> bool {
            dirs.iter().any(|d| Path::new(d).join(name).exists())
        };
        let dlss_sr_dll = has_any("sl.interposer.dll") && has_any("nvngx_dlss.dll");
        let dlss_fg_dll = dlss_sr_dll && has_any("nvngx_dlssg.dll");
        let reflex_supported = has_any("sl.reflex.dll") || dlss_sr_dll;
        let fsr3_dll = has_any("amd_fidelityfx_dx12.dll") || has_any("ffx_fsr3_x64.dll");
        Self {
            dlss_sr_dll,
            dlss_fg_dll,
            reflex_supported,
            fsr3_dll,
            search_hint: "./bin/".to_string(),
        }
    }
}
