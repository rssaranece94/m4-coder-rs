#pragma once

#include <metal_stdlib>
#include "defines.h"

using namespace metal;

namespace uzu {

// Pure ALU bit-shift dequantizers for E2M1 (FP4), F8E4M3 (OCP FP8), and E8M0 (OCP MX scale).

// Rebase E2M1 nibbles into binary16. Subnormals are 0.0 and 0.5; normal exponents bias from 1 to 15.
METAL_FUNC half4 fp4_to_half4(ushort4 codes) {
  ushort4 magnitude = codes & 7u;
  ushort4 bits = select(magnitude * ushort(0x3800u), (magnitude << 9) + ushort(0x3800u), magnitude >= 2u);
  return as_type<half4>(bits | ((codes & 8u) << 12));
}

METAL_FUNC half fp4_to_half(uchar code) {
  ushort magnitude = code & 7u;
  ushort bits = magnitude < 2u ? magnitude * ushort(0x3800u) : (magnitude << 9) + ushort(0x3800u);
  return as_type<half>(ushort(bits | (ushort(code & 8u) << 12)));
}

// Rebase OCP F8E4M3 (no infinities; exp=15, man=7 is NaN) into binary16.
METAL_FUNC half e4m3_to_half(uchar bits) {
  ushort magnitude = bits & 0x7Fu;
  ushort sign = ushort(bits & 0x80u) << 8;
  ushort normal_bits = (magnitude << 7) + ushort(0x2000u);
  ushort subnormal_bits = as_type<ushort>(half(magnitude) * (1.0h / 512.0h));
  ushort half_bits = select(normal_bits, subnormal_bits, magnitude < 8u);
  half_bits = select(half_bits, ushort(0x7E00u), magnitude == 127u);
  return as_type<half>(ushort(half_bits | sign));
}

// Vectorized 4-byte F8E4M3 -> half4 decoder.
METAL_FUNC half4 e4m3x4_to_half4(uint packed4) {
  ushort4 bytes = ushort4(as_type<uchar4>(packed4));
  ushort4 magnitude = bytes & 0x7Fu;
  ushort4 sign = (bytes & 0x80u) << 8;
  ushort4 normal_bits = (magnitude << 7) + ushort(0x2000u);
  ushort4 subnormal_bits = as_type<ushort4>(half4(magnitude) * (1.0h / 512.0h));
  ushort4 bits = select(normal_bits, subnormal_bits, magnitude < 8u);
  bits = select(bits, ushort4(0x7E00u), magnitude == 127u);
  return as_type<half4>(bits | sign);
}

// Decode OCP MX E8M0 unsigned exponent byte to float (0xFF -> quiet NaN).
METAL_FUNC float e8m0_to_float(uchar bits) {
  return bits == 0xFFu ? as_type<float>(0x7FC00000u) : as_type<float>(uint(bits) << 23);
}

// Vectorized 4-byte E8M0 -> float4 decoder.
METAL_FUNC float4 e8m0x4_to_float4(uint packed4) {
  uint4 bytes = uint4(as_type<uchar4>(packed4));
  uint4 bits = select(bytes << 23, uint4(0x7FC00000u), bytes == 0xFFu);
  return as_type<float4>(bits);
}

// Unpack 8 FP4 nibbles from one uint32_t word into two half4 vectors (even nibble in low element).
METAL_FUNC void unpack_fp4_x8(uint word, thread half4& out0, thread half4& out1) {
  uint p01 = (word & 0x0000000Fu) | ((word & 0x000000F0u) << 12);
  uint p23 = ((word >> 8) & 0x0000000Fu) | ((word & 0x0000F000u) << 4);
  uint p45 = ((word >> 16) & 0x0000000Fu) | ((word >> 4) & 0x000F0000u);
  uint p67 = ((word >> 24) & 0x0000000Fu) | ((word >> 12) & 0x000F0000u);
  out0 = fp4_to_half4(as_type<ushort4>(uint2(p01, p23)));
  out1 = fp4_to_half4(as_type<ushort4>(uint2(p45, p67)));
}

// Coalesced 128-bit (uint4) unpacker for 32 FP4 elements -> 8 half4 vectors.
METAL_FUNC void unpack_fp4_x32(uint4 words, thread half4 (&out)[8]) {
  unpack_fp4_x8(words.x, out[0], out[1]);
  unpack_fp4_x8(words.y, out[2], out[3]);
  unpack_fp4_x8(words.z, out[4], out[5]);
  unpack_fp4_x8(words.w, out[6], out[7]);
}

// Coalesced 128-bit (uint4) unpacker for 16 FP8 (E4M3) elements -> 4 half4 vectors.
METAL_FUNC void unpack_fp8_x16(uint4 words, thread half4 (&out)[4]) {
  out[0] = e4m3x4_to_half4(words.x);
  out[1] = e4m3x4_to_half4(words.y);
  out[2] = e4m3x4_to_half4(words.z);
  out[3] = e4m3x4_to_half4(words.w);
}

} // namespace uzu
