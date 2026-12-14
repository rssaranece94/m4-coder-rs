// Auto-generated from gpu_types/microfloat - do not edit manually
#pragma once

#include <metal_stdlib>
using namespace metal;

namespace uzu::microfloat {
// Microfloat weight storage and scaling format.
enum class MicrofloatFormat : uint32_t {
  Nvfp4 = 0,
  Mxfp4 = 1,
  Mxfp8 = 2,
};
} // namespace uzu::microfloat
