#pragma once

// Pure-C++ port of viewer/sh_rest_codes.h (no CUDA headers).
// Layout matches instantgs/common/quantization.cuh ShRestReader exactly:
// - Blocks of 32 Gaussians, each block has 47 rows of 32 int8 values.
// - Coefficient j (0..14) occupies rows [3*j, 3*j+1, 3*j+2]:
//   - Rows 3*j and 3*j+1 hold 32 interleaved (R, G) int8 pairs (64 bytes).
//   - Row 3*j+2 holds 32 B int8 values (32 bytes).
// - Rows 45..46 hold one uint32 exponent word per coefficient (4 bytes each):
//   byte 0 = R exp, byte 1 = G exp, byte 2 = B exp, byte 3 = 0.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace igs_metal {

constexpr int kExponentBlockGaussians = 32;
constexpr int kShChannels = 3;
constexpr int kShRestCoefficients = 15;
constexpr int kShRestValues = kShRestCoefficients * kShChannels;  // 45
constexpr int kShExponentWordBytes = 4;
constexpr int kShExponentWordsPerRow = kExponentBlockGaussians / kShExponentWordBytes;  // 8
constexpr int kShRestExponentRows = (kShRestCoefficients + kShExponentWordsPerRow - 1) / kShExponentWordsPerRow;  // 2
constexpr int kShRestRows = kShRestValues + kShRestExponentRows;  // 47
constexpr int kShBlueOffset = 2 * kExponentBlockGaussians;  // 64

inline size_t whole_exponent_blocks(size_t P) {
    return ((P + kExponentBlockGaussians - 1) / kExponentBlockGaussians) * kExponentBlockGaussians;
}

template <typename T>
inline T* sh_record_row(T* records, int row, size_t gaussian) {
    const size_t block_first = (gaussian / kExponentBlockGaussians) * kExponentBlockGaussians;
    return records + block_first * kShRestRows + static_cast<size_t>(row) * kExponentBlockGaussians;
}

inline std::vector<int8_t> quantize_sh_rest(const float* f_rest, size_t P) {
    const size_t N = whole_exponent_blocks(P);
    std::vector<int8_t> codes(static_cast<size_t>(kShRestRows) * N, 0);
    for (size_t row0 = 0; row0 < N; row0 += kExponentBlockGaussians) {
        for (int j = 0; j < kShRestCoefficients; ++j) {
            for (int k = 0; k < 3; ++k) {
                const size_t end = std::min(P, row0 + kExponentBlockGaussians);
                const float* source = f_rest + k * kShRestCoefficients + j;  // row p at p * 45
                float amax = 0.0f;
                for (size_t p = row0; p < end; ++p)
                    amax = std::max(amax, std::fabs(source[p * kShRestValues]));
                uint32_t bits;
                std::memcpy(&bits, &amax, sizeof(bits));
                const int s = std::max(-126,
                    static_cast<int>(bits >> 23) - ((bits & 0x7FFFFFu) <= 0x7E0000u ? 133 : 132));
                const bool paired = k < 2;
                int8_t* channel = sh_record_row(codes.data(), j * kShChannels, row0)
                                + (paired ? k : kShBlueOffset);
                for (size_t p = row0; p < end; ++p) {
                    const float q = static_cast<float>(std::nearbyint(std::ldexp(source[p * kShRestValues], -s)));
                    channel[(paired ? 2 : 1) * (p - row0)] = static_cast<int8_t>(std::clamp(q, -127.0f, 127.0f));
                }
                sh_record_row(codes.data(), kShRestValues, row0)[kShExponentWordBytes * j + k]
                    = static_cast<int8_t>(s);
            }
        }
    }
    return codes;
}

inline void decode_sh_rest_coeff(const int8_t* sh_rest, size_t idx, int c, float out_rgb[3]) {
    const int8_t* exp_ptr = sh_record_row(sh_rest, kShRestValues, idx) + c * kShExponentWordBytes;
    const int8_t* coeff = sh_record_row(sh_rest, c * kShChannels, idx);
    const size_t lane = idx & (kExponentBlockGaussians - 1);
    const int8_t r_code = coeff[2 * lane];
    const int8_t g_code = coeff[2 * lane + 1];
    const int8_t b_code = coeff[kShBlueOffset + lane];
    out_rgb[0] = std::ldexp(static_cast<float>(r_code), static_cast<int>(exp_ptr[0]));
    out_rgb[1] = std::ldexp(static_cast<float>(g_code), static_cast<int>(exp_ptr[1]));
    out_rgb[2] = std::ldexp(static_cast<float>(b_code), static_cast<int>(exp_ptr[2]));
}

}  // namespace igs_metal
