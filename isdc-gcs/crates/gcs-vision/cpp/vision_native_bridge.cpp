// C++20 Zero-Copy D3D12 + GStreamer + NVIDIA Streamline (DLSS/Reflex) + AMD FSR 3.1 Bridge
// Compiled when `--features native-vision-sdk` is enabled with MSVC + GStreamer + Vendor SDKs.

#include <cstdint>

extern "C" {
struct NativeVisionCaps {
    bool has_gstreamer_d3d12;
    bool has_streamline_dlss;
    bool has_streamline_reflex;
    bool has_fidelityfx_fsr3;
};

NativeVisionCaps gcs_probe_native_vision_caps() {
    NativeVisionCaps caps{};
#ifdef GCS_HAS_GSTREAMER_D3D12
    caps.has_gstreamer_d3d12 = true;
#endif
#ifdef GCS_HAS_STREAMLINE
    caps.has_streamline_dlss = true;
    caps.has_streamline_reflex = true;
#endif
#ifdef GCS_HAS_FIDELITYFX
    caps.has_fidelityfx_fsr3 = true;
#endif
    return caps;
}
}
