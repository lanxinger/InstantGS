#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>
#include <dispatch/dispatch.h>
#include <zlib.h>

#if IGS_HAVE_LIBWEBP
#include <webp/decode.h>
#include <webp/encode.h>
#endif

#include "metal/common/exporters.h"
#include "metal/rasterizer/metal_rasterizer.h"
#include "metal/runtime/metal_context.h"
#include "metal/shaders/shader_types.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace igs_metal {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr float kSqrt2 = 1.41421356237309504880f;
constexpr uint32_t kMaxWebpDim = 16383u;
constexpr uint32_t kMaxShPalette = 262144u;  // 64 * 4096 rows (WebGL2 limit)
constexpr uint32_t kCodebookSize = 256u;
constexpr float kScaleImportance = 0.25f;

inline float sigmoidf_safe(float x) {
    if (x >= 0.0f) {
        const float z = std::exp(-x);
        return 1.0f / (1.0f + z);
    }
    const float z = std::exp(x);
    return z / (1.0f + z);
}

inline float inv_sigmoidf_safe(float p) {
    const float c = std::clamp(p, 1.0e-6f, 1.0f - 1.0e-6f);
    return std::log(c / (1.0f - c));
}

inline double log_transform(double v) {
    return std::copysign(std::log1p(std::fabs(v)), v);
}

inline double inv_log_transform(double v) {
    return std::copysign(std::expm1(std::fabs(v)), v);
}

inline uint8_t to_u8(double v) {
    return static_cast<uint8_t>(std::clamp(std::llround(v), 0LL, 255LL));
}

inline std::string lower_str(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

inline std::string lower_ext(const std::string& path) {
    return lower_str(std::filesystem::path(path).extension().string());
}

inline int sh_coeffs_for_bands(uint32_t bands) {
    switch (bands) {
        case 1: return 3;
        case 2: return 8;
        case 3: return 15;
        case 4: return 24;
        default: return 0;
    }
}

void ensure_parent_dir(const std::string& path) {
    const auto parent = std::filesystem::path(path).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent);
}

bool is_safe_rel_path(const std::string& rel) {
    if (rel.empty() || rel[0] == '/' || rel[0] == '\\') return false;
    if (rel.find('\0') != std::string::npos) return false;
    std::filesystem::path p(rel);
    if (p.is_absolute()) return false;
    for (const auto& part : p) {
        if (part == "..") return false;
    }
    return true;
}

// --- Image encoding / decoding (lossless WebP via libwebp, PNG via ImageIO) ---

struct RgbaImage {
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<uint8_t> rgba;  // W * H * 4, unpremultiplied
};

#if IGS_HAVE_LIBWEBP
int webp_memory_writer(const uint8_t* data, size_t data_size, const WebPPicture* pic) {
    auto* out = static_cast<std::vector<uint8_t>*>(pic->custom_ptr);
    out->insert(out->end(), data, data + data_size);
    return 1;
}

std::vector<uint8_t> encode_webp_lossless(const uint8_t* rgba, uint32_t w, uint32_t h, int level) {
    WebPConfig cfg;
    if (!WebPConfigInit(&cfg) || !WebPConfigLosslessPreset(&cfg, std::clamp(level, 0, 9))) {
        throw std::runtime_error("WebPConfigLosslessPreset failed");
    }
    cfg.lossless = 1;
    cfg.exact = 1;  // Preserve RGB even when A == 0 (SOG v3 §1).
    if (!WebPValidateConfig(&cfg)) {
        throw std::runtime_error("Invalid libwebp lossless configuration");
    }

    WebPPicture pic;
    if (!WebPPictureInit(&pic)) {
        throw std::runtime_error("WebPPictureInit failed");
    }
    pic.use_argb = 1;
    pic.width = static_cast<int>(w);
    pic.height = static_cast<int>(h);

    std::vector<uint8_t> out;
    out.reserve(size_t(w) * size_t(h));
    pic.writer = webp_memory_writer;
    pic.custom_ptr = &out;

    if (!WebPPictureImportRGBA(&pic, rgba, static_cast<int>(w * 4u))) {
        WebPPictureFree(&pic);
        throw std::runtime_error("WebPPictureImportRGBA failed");
    }
    const int ok = WebPEncode(&cfg, &pic);
    const WebPEncodingError err = pic.error_code;
    WebPPictureFree(&pic);
    if (!ok) {
        throw std::runtime_error("WebPEncode failed with error code " + std::to_string(int(err)));
    }
    return out;
}

RgbaImage decode_webp_rgba(const uint8_t* bytes, size_t size) {
    int w = 0, h = 0;
    uint8_t* decoded = WebPDecodeRGBA(bytes, size, &w, &h);
    if (!decoded || w <= 0 || h <= 0) {
        if (decoded) WebPFree(decoded);
        throw std::runtime_error("WebPDecodeRGBA failed");
    }
    RgbaImage img{};
    img.width = static_cast<uint32_t>(w);
    img.height = static_cast<uint32_t>(h);
    img.rgba.assign(decoded, decoded + size_t(w) * size_t(h) * 4u);
    WebPFree(decoded);
    return img;
}
#endif

#if !IGS_HAVE_LIBWEBP
std::vector<uint8_t> encode_png_lossless(const uint8_t* rgba, uint32_t w, uint32_t h) {
    @autoreleasepool {
        CFDataRef raw_data = CFDataCreate(kCFAllocatorDefault, rgba, CFIndex(size_t(w) * h * 4u));
        CGDataProviderRef provider = CGDataProviderCreateWithCFData(raw_data);
        CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
        CGImageRef cg_img = CGImageCreate(
            w, h, 8, 32, size_t(w) * 4u, cs,
            static_cast<CGBitmapInfo>(kCGBitmapByteOrderDefault) | static_cast<CGBitmapInfo>(kCGImageAlphaLast),  // unpremultiplied RGBA8
            provider, nullptr, false, kCGRenderingIntentDefault);
        CFMutableDataRef dst = CFDataCreateMutable(kCFAllocatorDefault, 0);
        CGImageDestinationRef dest = CGImageDestinationCreateWithData(
            dst, (__bridge CFStringRef)UTTypePNG.identifier, 1, nullptr);
        if (!cg_img || !dest) {
            if (dest) CFRelease(dest);
            if (dst) CFRelease(dst);
            if (cg_img) CGImageRelease(cg_img);
            CGColorSpaceRelease(cs);
            CGDataProviderRelease(provider);
            CFRelease(raw_data);
            throw std::runtime_error("ImageIO PNG encoder setup failed");
        }
        CGImageDestinationAddImage(dest, cg_img, nullptr);
        const bool ok = CGImageDestinationFinalize(dest);
        std::vector<uint8_t> out;
        if (ok) {
            const uint8_t* p = CFDataGetBytePtr(dst);
            out.assign(p, p + CFDataGetLength(dst));
        }
        CFRelease(dest);
        CFRelease(dst);
        CGImageRelease(cg_img);
        CGColorSpaceRelease(cs);
        CGDataProviderRelease(provider);
        CFRelease(raw_data);
        if (!ok) throw std::runtime_error("ImageIO PNG finalization failed");
        return out;
    }
}
#endif

RgbaImage decode_imageio_rgba(const uint8_t* bytes, size_t size) {
    @autoreleasepool {
        CFDataRef data = CFDataCreate(kCFAllocatorDefault, bytes, CFIndex(size));
        CGImageSourceRef src = CGImageSourceCreateWithData(data, nullptr);
        if (!src) {
            CFRelease(data);
            throw std::runtime_error("ImageIO failed to open image data");
        }
        CGImageRef cg_img = CGImageSourceCreateImageAtIndex(src, 0, nullptr);
        CFRelease(src);
        CFRelease(data);
        if (!cg_img) throw std::runtime_error("ImageIO failed to decode image");

        const size_t w = CGImageGetWidth(cg_img);
        const size_t h = CGImageGetHeight(cg_img);
        const size_t bpc = CGImageGetBitsPerComponent(cg_img);
        const size_t bpp = CGImageGetBitsPerPixel(cg_img);
        const size_t bpr = CGImageGetBytesPerRow(cg_img);
        const CGImageAlphaInfo alpha = CGImageGetAlphaInfo(cg_img);
        const uint32_t byte_order = CGImageGetBitmapInfo(cg_img) & kCGBitmapByteOrderMask;

        RgbaImage out{};
        out.width = static_cast<uint32_t>(w);
        out.height = static_cast<uint32_t>(h);
        out.rgba.assign(w * h * 4u, 255u);

        // Read raw provider bytes directly (avoids CGBitmapContext alpha premultiplication).
        CGDataProviderRef prov = CGImageGetDataProvider(cg_img);
        CFDataRef raw = prov ? CGDataProviderCopyData(prov) : nullptr;
        const bool direct_ok = raw && bpc == 8 && (bpp == 32 || bpp == 24) &&
                               (byte_order == kCGBitmapByteOrderDefault || byte_order == kCGBitmapByteOrder32Big);
        if (direct_ok) {
            const uint8_t* src_p = CFDataGetBytePtr(raw);
            const size_t src_len = static_cast<size_t>(CFDataGetLength(raw));
            const size_t stride = bpp / 8;
            const bool alpha_first = (alpha == kCGImageAlphaFirst || alpha == kCGImageAlphaNoneSkipFirst ||
                                      alpha == kCGImageAlphaPremultipliedFirst);
            const bool has_alpha = (bpp == 32 && alpha != kCGImageAlphaNone &&
                                    alpha != kCGImageAlphaNoneSkipLast && alpha != kCGImageAlphaNoneSkipFirst);
            for (size_t y = 0; y < h; ++y) {
                if (y * bpr + w * stride > src_len) break;
                const uint8_t* row = src_p + y * bpr;
                uint8_t* dst = out.rgba.data() + y * w * 4u;
                for (size_t x = 0; x < w; ++x) {
                    const uint8_t* px = row + x * stride;
                    if (alpha_first) {
                        dst[4 * x + 0] = px[1];
                        dst[4 * x + 1] = px[2];
                        dst[4 * x + 2] = px[3];
                        dst[4 * x + 3] = has_alpha ? px[0] : 255u;
                    } else {
                        dst[4 * x + 0] = px[0];
                        dst[4 * x + 1] = px[1];
                        dst[4 * x + 2] = px[2];
                        dst[4 * x + 3] = (bpp == 32 && has_alpha) ? px[3] : 255u;
                    }
                }
            }
            CFRelease(raw);
            CGImageRelease(cg_img);
            return out;
        }
        if (raw) CFRelease(raw);

        // Fallback via CGContext for unusual bit depths/formats.
        CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
        CGContextRef ctx = CGBitmapContextCreate(
            out.rgba.data(), w, h, 8, w * 4u, cs,
            static_cast<CGBitmapInfo>(kCGImageAlphaPremultipliedLast) | static_cast<CGBitmapInfo>(kCGBitmapByteOrder32Big));
        if (ctx) {
            CGContextDrawImage(ctx, CGRectMake(0, 0, w, h), cg_img);
            CGContextRelease(ctx);
        }
        CGColorSpaceRelease(cs);
        CGImageRelease(cg_img);
        return out;
    }
}

std::vector<uint8_t> encode_sog_image(const uint8_t* rgba, uint32_t w, uint32_t h, int webp_level) {
#if IGS_HAVE_LIBWEBP
    return encode_webp_lossless(rgba, w, h, webp_level);
#else
    (void)webp_level;
    return encode_png_lossless(rgba, w, h);
#endif
}

std::string sog_image_ext() {
#if IGS_HAVE_LIBWEBP
    return ".webp";
#else
    return ".png";
#endif
}

RgbaImage decode_sog_image(const std::string& filename, const std::vector<uint8_t>& bytes) {
    const std::string ext = lower_ext(filename);
    const bool is_webp_magic = bytes.size() >= 12 &&
                               std::memcmp(bytes.data(), "RIFF", 4) == 0 &&
                               std::memcmp(bytes.data() + 8, "WEBP", 4) == 0;
    if (ext == ".webp" || is_webp_magic) {
#if IGS_HAVE_LIBWEBP
        return decode_webp_rgba(bytes.data(), bytes.size());
#else
        throw std::runtime_error("Cannot decode WebP texture '" + filename +
                                 "' (built without libwebp; install webp and rebuild)");
#endif
    }
    return decode_imageio_rgba(bytes.data(), bytes.size());
}

// --- Minimal ZIP writer (method 0 Store) & reader (method 0 Store + method 8 Deflate) ---

inline void append_u16(std::vector<uint8_t>& b, uint16_t v) {
    b.push_back(uint8_t(v & 0xFFu));
    b.push_back(uint8_t((v >> 8) & 0xFFu));
}

inline void append_u32(std::vector<uint8_t>& b, uint32_t v) {
    b.push_back(uint8_t(v & 0xFFu));
    b.push_back(uint8_t((v >> 8) & 0xFFu));
    b.push_back(uint8_t((v >> 16) & 0xFFu));
    b.push_back(uint8_t((v >> 24) & 0xFFu));
}

inline uint16_t read_u16(const uint8_t* p) {
    return uint16_t(p[0]) | (uint16_t(p[1]) << 8);
}

inline uint32_t read_u32(const uint8_t* p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

struct ZipEntryData {
    std::string name;
    std::vector<uint8_t> data;
};

void write_zip_store(const std::string& path, const std::vector<ZipEntryData>& entries) {
    ensure_parent_dir(path);
    std::vector<uint8_t> archive;
    struct CdRec {
        std::string name;
        uint32_t crc = 0;
        uint32_t size = 0;
        uint32_t offset = 0;
    };
    std::vector<CdRec> cds;
    cds.reserve(entries.size());

    for (const auto& e : entries) {
        if (e.data.size() > std::numeric_limits<uint32_t>::max() ||
            archive.size() > std::numeric_limits<uint32_t>::max()) {
            throw std::runtime_error("SOG archive exceeds 4 GiB standard ZIP limit");
        }
        const uint32_t sz = static_cast<uint32_t>(e.data.size());
        const uint32_t crc = static_cast<uint32_t>(crc32(0L, e.data.empty() ? Z_NULL : e.data.data(), sz));
        const uint32_t off = static_cast<uint32_t>(archive.size());

        // Local File Header (30 bytes + name)
        append_u32(archive, 0x04034B50u);
        append_u16(archive, 20u);  // version needed
        append_u16(archive, 0u);   // flags
        append_u16(archive, 0u);   // method = Store
        append_u16(archive, 0u);   // mod time
        append_u16(archive, 0u);   // mod date
        append_u32(archive, crc);
        append_u32(archive, sz);
        append_u32(archive, sz);
        append_u16(archive, static_cast<uint16_t>(e.name.size()));
        append_u16(archive, 0u);   // extra length
        archive.insert(archive.end(), e.name.begin(), e.name.end());
        archive.insert(archive.end(), e.data.begin(), e.data.end());
        cds.push_back({e.name, crc, sz, off});
    }

    const uint32_t cd_off = static_cast<uint32_t>(archive.size());
    for (const auto& c : cds) {
        // Central Directory Header (46 bytes + name)
        append_u32(archive, 0x02014B50u);
        append_u16(archive, 20u);  // version made by
        append_u16(archive, 20u);  // version needed
        append_u16(archive, 0u);   // flags
        append_u16(archive, 0u);   // method = Store
        append_u16(archive, 0u);   // mod time
        append_u16(archive, 0u);   // mod date
        append_u32(archive, c.crc);
        append_u32(archive, c.size);
        append_u32(archive, c.size);
        append_u16(archive, static_cast<uint16_t>(c.name.size()));
        append_u16(archive, 0u);   // extra len
        append_u16(archive, 0u);   // comment len
        append_u16(archive, 0u);   // disk start
        append_u16(archive, 0u);   // internal attr
        append_u32(archive, 0u);   // external attr
        append_u32(archive, c.offset);
        archive.insert(archive.end(), c.name.begin(), c.name.end());
    }
    const uint32_t cd_size = static_cast<uint32_t>(archive.size()) - cd_off;

    // End of Central Directory (22 bytes)
    append_u32(archive, 0x06054B50u);
    append_u16(archive, 0u);
    append_u16(archive, 0u);
    append_u16(archive, static_cast<uint16_t>(cds.size()));
    append_u16(archive, static_cast<uint16_t>(cds.size()));
    append_u32(archive, cd_size);
    append_u32(archive, cd_off);
    append_u16(archive, 0u);

    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Failed to open .sog for writing: " + path);
    f.write(reinterpret_cast<const char*>(archive.data()), static_cast<std::streamsize>(archive.size()));
    if (!f) throw std::runtime_error("Failed while writing .sog: " + path);
}

std::unordered_map<std::string, std::vector<uint8_t>> read_zip_archive(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Failed to open .sog archive: " + path);
    const std::streamsize sz = f.tellg();
    if (sz < 22) throw std::runtime_error("Invalid .sog ZIP archive (too small): " + path);
    f.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (!f.read(reinterpret_cast<char*>(buf.data()), sz)) {
        throw std::runtime_error("Failed reading .sog archive: " + path);
    }

    // Locate EOCD scanning backward from EOF (up to 64 KiB + 22 bytes).
    const size_t min_off = (buf.size() > 65557u) ? (buf.size() - 65557u) : 0u;
    size_t eocd = std::string::npos;
    for (size_t i = buf.size() - 22u;; --i) {
        if (read_u32(buf.data() + i) == 0x06054B50u) {
            eocd = i;
            break;
        }
        if (i == min_off) break;
    }
    if (eocd == std::string::npos) throw std::runtime_error("Invalid .sog ZIP (missing EOCD): " + path);

    const uint16_t num_entries = read_u16(buf.data() + eocd + 10u);
    const uint32_t cd_size = read_u32(buf.data() + eocd + 12u);
    const uint32_t cd_off = read_u32(buf.data() + eocd + 16u);
    if (size_t(cd_off) + size_t(cd_size) > buf.size()) {
        throw std::runtime_error("Corrupt .sog ZIP central directory");
    }

    std::unordered_map<std::string, std::vector<uint8_t>> out;
    size_t pos = cd_off;
    for (uint16_t i = 0; i < num_entries; ++i) {
        if (pos + 46u > buf.size() || read_u32(buf.data() + pos) != 0x02014B50u) {
            throw std::runtime_error("Corrupt .sog ZIP central directory entry");
        }
        const uint16_t method = read_u16(buf.data() + pos + 10u);
        const uint32_t expected_crc = read_u32(buf.data() + pos + 16u);
        const uint32_t comp_sz = read_u32(buf.data() + pos + 20u);
        const uint32_t uncomp_sz = read_u32(buf.data() + pos + 24u);
        const uint16_t name_len = read_u16(buf.data() + pos + 28u);
        const uint16_t extra_len = read_u16(buf.data() + pos + 30u);
        const uint16_t comment_len = read_u16(buf.data() + pos + 32u);
        const uint32_t lfh_off = read_u32(buf.data() + pos + 42u);
        if (pos + 46u + name_len + extra_len + comment_len > buf.size()) {
            throw std::runtime_error("Truncated .sog ZIP CD entry");
        }
        std::string name(reinterpret_cast<const char*>(buf.data() + pos + 46u), name_len);
        pos += 46u + name_len + extra_len + comment_len;
        if (!name.empty() && name.back() == '/') continue;  // skip directory entry
        if (!is_safe_rel_path(name)) {
            throw std::runtime_error("Unsafe path in .sog ZIP archive: " + name);
        }

        if (size_t(lfh_off) + 30u > buf.size() || read_u32(buf.data() + lfh_off) != 0x04034B50u) {
            throw std::runtime_error("Corrupt .sog ZIP local file header");
        }
        const uint16_t l_name_len = read_u16(buf.data() + lfh_off + 26u);
        const uint16_t l_extra_len = read_u16(buf.data() + lfh_off + 28u);
        const size_t data_off = size_t(lfh_off) + 30u + l_name_len + l_extra_len;
        if (data_off + comp_sz > buf.size()) {
            throw std::runtime_error("Truncated .sog ZIP entry payload: " + name);
        }

        std::vector<uint8_t> entry_bytes;
        if (method == 0u) {
            if (comp_sz != uncomp_sz) {
                throw std::runtime_error("Mismatched stored size in .sog ZIP entry: " + name);
            }
            entry_bytes.assign(buf.data() + data_off, buf.data() + data_off + comp_sz);
        } else if (method == 8u) {
            entry_bytes.resize(uncomp_sz);
            z_stream zs{};
            if (inflateInit2(&zs, -MAX_WBITS) != Z_OK) {
                throw std::runtime_error("zlib inflateInit2 failed for .sog entry: " + name);
            }
            zs.next_in = const_cast<Bytef*>(buf.data() + data_off);
            zs.avail_in = comp_sz;
            zs.next_out = entry_bytes.data();
            zs.avail_out = uncomp_sz;
            const int rc = inflate(&zs, Z_FINISH);
            const size_t total_out = zs.total_out;
            inflateEnd(&zs);
            if (rc != Z_STREAM_END || total_out != uncomp_sz) {
                throw std::runtime_error("Deflate decompression failed for .sog entry: " + name);
            }
        } else {
            throw std::runtime_error("Unsupported ZIP compression method " + std::to_string(method) +
                                     " in .sog entry: " + name);
        }

        const uint32_t got_crc = static_cast<uint32_t>(
            crc32(0L, entry_bytes.empty() ? Z_NULL : entry_bytes.data(), static_cast<uInt>(entry_bytes.size())));
        if (got_crc != expected_crc) {
            throw std::runtime_error("CRC-32 mismatch in .sog ZIP entry: " + name);
        }
        out.emplace(std::move(name), std::move(entry_bytes));
    }
    return out;
}

// --- 63-bit 3D Morton ordering ---

inline uint64_t expand_bits_21(uint64_t v) {
    v &= 0x1FFFFFull;
    v = (v | (v << 32)) & 0x001F00000000FFFFull;
    v = (v | (v << 16)) & 0x001F0000FF0000FFull;
    v = (v | (v << 8))  & 0x100F00F00F00F00Full;
    v = (v | (v << 4))  & 0x10C30C30C30C30C3ull;
    v = (v | (v << 2))  & 0x1249249249249249ull;
    return v;
}

std::vector<uint32_t> morton_order(const float* xyz, uint32_t P) {
    std::vector<uint32_t> order(P);
    std::iota(order.begin(), order.end(), 0u);
    if (P <= 1u) return order;

    float mn[3] = {xyz[0], xyz[1], xyz[2]};
    float mx[3] = {xyz[0], xyz[1], xyz[2]};
    for (uint32_t i = 1; i < P; ++i) {
        for (int c = 0; c < 3; ++c) {
            const float v = xyz[3u * i + c];
            mn[c] = std::min(mn[c], v);
            mx[c] = std::max(mx[c], v);
        }
    }
    const double inv_span[3] = {
        (mx[0] > mn[0]) ? (double((1u << 21) - 1u) / (double(mx[0]) - double(mn[0]))) : 0.0,
        (mx[1] > mn[1]) ? (double((1u << 21) - 1u) / (double(mx[1]) - double(mn[1]))) : 0.0,
        (mx[2] > mn[2]) ? (double((1u << 21) - 1u) / (double(mx[2]) - double(mn[2]))) : 0.0,
    };

    std::vector<uint64_t> codes(P);
    for (uint32_t i = 0; i < P; ++i) {
        const uint64_t qx = static_cast<uint64_t>(std::clamp((double(xyz[3u * i + 0u]) - mn[0]) * inv_span[0], 0.0, 2097151.0));
        const uint64_t qy = static_cast<uint64_t>(std::clamp((double(xyz[3u * i + 1u]) - mn[1]) * inv_span[1], 0.0, 2097151.0));
        const uint64_t qz = static_cast<uint64_t>(std::clamp((double(xyz[3u * i + 2u]) - mn[2]) * inv_span[2], 0.0, 2097151.0));
        codes[i] = expand_bits_21(qx) | (expand_bits_21(qy) << 1) | (expand_bits_21(qz) << 2);
    }
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        return codes[a] < codes[b];
    });
    return order;
}

// --- Exact sorted 1D weighted Lloyd k-means (256-entry codebook) ---

struct Codebook1D {
    std::vector<float> codebook;  // 256 sorted floats
    std::vector<uint8_t> labels;  // N indices into codebook
};

Codebook1D quantize_1d_lloyd(const std::vector<float>& values,
                             const std::vector<float>* weights = nullptr,
                             int iters = 15) {
    Codebook1D res{};
    const size_t N = values.size();
    res.codebook.assign(kCodebookSize, 0.0f);
    res.labels.assign(N, 0u);
    if (N == 0u) return res;

    // Sort indices by value for O(K log N) exact Lloyd updates via prefix sums.
    std::vector<uint32_t> ord(N);
    std::iota(ord.begin(), ord.end(), 0u);
    std::sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t b) {
        return values[a] < values[b];
    });

    std::vector<double> pref_w(N + 1, 0.0);
    std::vector<double> pref_wv(N + 1, 0.0);
    std::vector<float> sorted_v(N);
    for (size_t i = 0; i < N; ++i) {
        const uint32_t idx = ord[i];
        const float v = std::isfinite(values[idx]) ? values[idx] : 0.0f;
        const double w = weights ? std::max(double((*weights)[idx]), 1.0e-8) : 1.0;
        sorted_v[i] = v;
        pref_w[i + 1] = pref_w[i] + w;
        pref_wv[i + 1] = pref_wv[i] + w * double(v);
    }

    const float v_min = sorted_v.front();
    const float v_max = sorted_v.back();
    if (v_max <= v_min) {
        std::fill(res.codebook.begin(), res.codebook.end(), v_min);
        return res;
    }

    // Initialize centroids at equal-weight quantiles.
    const double total_w = pref_w[N];
    std::vector<double> c(kCodebookSize, 0.0);
    for (uint32_t k = 0; k < kCodebookSize; ++k) {
        const double target_w = total_w * (double(k) + 0.5) / double(kCodebookSize);
        auto it = std::lower_bound(pref_w.begin(), pref_w.end(), target_w);
        size_t pos = static_cast<size_t>(it - pref_w.begin());
        pos = std::min(std::max<size_t>(pos, 1u) - 1u, N - 1u);
        c[k] = sorted_v[pos];
    }

    // Exact Lloyd iterations over sorted values.
    std::vector<size_t> bounds(kCodebookSize + 1, 0);
    bounds[0] = 0;
    bounds[kCodebookSize] = N;
    for (int it = 0; it < iters; ++it) {
        for (uint32_t k = 0; k + 1u < kCodebookSize; ++k) {
            const float mid = static_cast<float>(0.5 * (c[k] + c[k + 1u]));
            const size_t lo = bounds[k];
            auto sit = std::lower_bound(sorted_v.begin() + lo, sorted_v.end(), mid);
            bounds[k + 1u] = static_cast<size_t>(sit - sorted_v.begin());
        }
        bool changed = false;
        for (uint32_t k = 0; k < kCodebookSize; ++k) {
            const size_t lo = bounds[k];
            const size_t hi = bounds[k + 1u];
            if (hi > lo) {
                const double wsum = pref_w[hi] - pref_w[lo];
                if (wsum > 0.0) {
                    const double nc = (pref_wv[hi] - pref_wv[lo]) / wsum;
                    if (std::fabs(nc - c[k]) > 1.0e-7 * (1.0 + std::fabs(c[k]))) changed = true;
                    c[k] = nc;
                }
            } else {
                // Keep empty centroid monotonic by clamping to its neighbor.
                c[k] = (k > 0) ? c[k - 1] : double(v_min);
            }
        }
        if (!changed) break;
    }

    // Ensure sorted order & compute final labels via sorted boundaries.
    std::sort(c.begin(), c.end());
    for (uint32_t k = 0; k < kCodebookSize; ++k) {
        res.codebook[k] = static_cast<float>(std::isfinite(c[k]) ? c[k] : 0.0);
    }
    bounds[0] = 0;
    bounds[kCodebookSize] = N;
    for (uint32_t k = 0; k + 1u < kCodebookSize; ++k) {
        const float mid = 0.5f * (res.codebook[k] + res.codebook[k + 1u]);
        auto sit = std::lower_bound(sorted_v.begin() + bounds[k], sorted_v.end(), mid);
        bounds[k + 1u] = static_cast<size_t>(sit - sorted_v.begin());
    }
    for (uint32_t k = 0; k < kCodebookSize; ++k) {
        for (size_t i = bounds[k]; i < bounds[k + 1u]; ++i) {
            res.labels[ord[i]] = static_cast<uint8_t>(k);
        }
    }
    return res;
}

// --- Hierarchical multi-threaded weighted Lloyd k-means for SH palette ---

void kmeans_subset(const float* data,
                   const float* weights,
                   int dim,
                   const std::vector<uint32_t>& members,
                   uint32_t K,
                   int iters,
                   uint32_t seed,
                   std::vector<float>& out_centroids,
                   std::vector<uint32_t>& out_local_labels) {
    const size_t M = members.size();
    K = std::max(1u, std::min<uint32_t>(K, static_cast<uint32_t>(M)));
    out_centroids.assign(size_t(K) * size_t(dim), 0.0f);
    out_local_labels.assign(M, 0u);
    if (M == 0u) return;

    if (K == M) {
        for (size_t m = 0; m < M; ++m) {
            std::memcpy(out_centroids.data() + m * dim,
                        data + size_t(members[m]) * dim, size_t(dim) * sizeof(float));
            out_local_labels[m] = static_cast<uint32_t>(m);
        }
        return;
    }

    // Pack subset into contiguous [M x dim] so Accelerate cblas_sgemm runs on Apple Silicon AMX.
    std::vector<float> X_sub(M * size_t(dim));
    std::vector<double> w_sub(M);
    for (size_t m = 0; m < M; ++m) {
        const uint32_t gi = members[m];
        std::memcpy(X_sub.data() + m * size_t(dim), data + size_t(gi) * size_t(dim), size_t(dim) * sizeof(float));
        w_sub[m] = weights ? std::max(double(weights[gi]), 1.0e-8) : 1.0;
    }

    // Deterministic weighted reservoir/spaced initialization.
    std::mt19937 rng(seed);
    std::uniform_int_distribution<size_t> ud(0, M - 1);
    for (uint32_t k = 0; k < K; ++k) {
        const size_t pick = (k == 0) ? 0 : ((k * M) / K + ud(rng) % std::max<size_t>(1, M / K)) % M;
        std::memcpy(out_centroids.data() + size_t(k) * dim,
                    X_sub.data() + pick * size_t(dim), size_t(dim) * sizeof(float));
    }

    constexpr size_t kMaxDistElems = 4u << 20;  // 16 MB cap on GEMM distance tile
    const size_t batch_rows = std::max<size_t>(1u, std::min<size_t>(M, kMaxDistElems / std::max<size_t>(K, 1u)));
    std::vector<float> dists(batch_rows * size_t(K));
    std::vector<float> c_norm2(K);
    std::vector<double> acc(size_t(K) * size_t(dim), 0.0);
    std::vector<double> wsum(K, 0.0);
    for (int it = 0; it < iters; ++it) {
        for (uint32_t k = 0; k < K; ++k) {
            const float* ck = out_centroids.data() + size_t(k) * dim;
            float n2 = 0.0f;
            for (int d = 0; d < dim; ++d) n2 += ck[d] * ck[d];
            c_norm2[k] = n2;
        }
        std::fill(acc.begin(), acc.end(), 0.0);
        std::fill(wsum.begin(), wsum.end(), 0.0);

        for (size_t m0 = 0; m0 < M; m0 += batch_rows) {
            const size_t bm = std::min(batch_rows, M - m0);
            // dists[r, k] = -2 * dot(X_sub[m0+r], C[k])  (x_norm2 cancels in argmin over k).
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                        static_cast<int>(bm), static_cast<int>(K), dim,
                        -2.0f, X_sub.data() + m0 * size_t(dim), dim,
                        out_centroids.data(), dim,
                        0.0f, dists.data(), static_cast<int>(K));

            for (size_t r = 0; r < bm; ++r) {
                const size_t m = m0 + r;
                const float* row = dists.data() + r * size_t(K);
                float best_d = std::numeric_limits<float>::infinity();
                uint32_t best_k = 0u;
                for (uint32_t k = 0; k < K; ++k) {
                    const float d2 = row[k] + c_norm2[k];
                    if (d2 < best_d) {
                        best_d = d2;
                        best_k = k;
                    }
                }
                out_local_labels[m] = best_k;
                const double w = w_sub[m];
                wsum[best_k] += w;
                const float* x = X_sub.data() + m * size_t(dim);
                double* ak = acc.data() + size_t(best_k) * dim;
                for (int d = 0; d < dim; ++d) ak[d] += w * double(x[d]);
            }
        }

        for (uint32_t k = 0; k < K; ++k) {
            if (wsum[k] > 0.0) {
                const double inv = 1.0 / wsum[k];
                float* ck = out_centroids.data() + size_t(k) * dim;
                const double* ak = acc.data() + size_t(k) * dim;
                for (int d = 0; d < dim; ++d) ck[d] = static_cast<float>(ak[d] * inv);
            } else {
                const size_t pick = ud(rng);
                std::memcpy(out_centroids.data() + size_t(k) * dim,
                            X_sub.data() + pick * size_t(dim), size_t(dim) * sizeof(float));
            }
        }
    }
}

void cluster_sh_palette(const float* sh_interleaved,
                        const float* weights,
                        uint32_t P,
                        int dim,
                        uint32_t K,
                        std::vector<float>& out_centroids,
                        std::vector<uint32_t>& out_labels) {
    K = std::max(1u, std::min(K, P));
    out_labels.assign(P, 0u);
    if (K == P) {
        out_centroids.assign(sh_interleaved, sh_interleaved + size_t(P) * size_t(dim));
        std::iota(out_labels.begin(), out_labels.end(), 0u);
        return;
    }

    if (K <= 256u) {
        std::vector<uint32_t> all(P);
        std::iota(all.begin(), all.end(), 0u);
        kmeans_subset(sh_interleaved, weights, dim, all, K, 12, 0x506C4Eu, out_centroids, out_labels);
        return;
    }

    // 2-level hierarchical clustering: B coarse buckets in parallel -> proportional sub-clusters.
    const uint32_t B = std::min<uint32_t>(64u, std::max<uint32_t>(1u, K / 32u));
    std::vector<uint32_t> all(P);
    std::iota(all.begin(), all.end(), 0u);
    std::vector<float> coarse_c;
    std::vector<uint32_t> coarse_l;
    kmeans_subset(sh_interleaved, weights, dim, all, B, 8, 0xC0A25Eu, coarse_c, coarse_l);

    std::vector<std::vector<uint32_t>> buckets(B);
    for (uint32_t i = 0; i < P; ++i) buckets[coarse_l[i]].push_back(i);

    // Allocate sub-cluster counts k_b proportional to bucket size (each non-empty gets >= 1).
    std::vector<uint32_t> k_alloc(B, 0u);
    uint32_t non_empty = 0u;
    uint32_t total_assigned = 0u;
    for (uint32_t b = 0; b < B; ++b) {
        if (!buckets[b].empty()) {
            k_alloc[b] = 1u;
            ++non_empty;
        }
    }
    total_assigned = non_empty;
    const uint32_t remaining = (K > total_assigned) ? (K - total_assigned) : 0u;
    if (remaining > 0u) {
        std::vector<std::pair<double, uint32_t>> fracs;
        for (uint32_t b = 0; b < B; ++b) {
            if (buckets[b].empty()) continue;
            const double exact = double(remaining) * (double(buckets[b].size()) / double(P));
            const uint32_t add = std::min<uint32_t>(
                static_cast<uint32_t>(std::floor(exact)),
                static_cast<uint32_t>(buckets[b].size()) - k_alloc[b]);
            k_alloc[b] += add;
            total_assigned += add;
            fracs.push_back({exact - std::floor(exact), b});
        }
        std::sort(fracs.begin(), fracs.end(), [](auto& a, auto& b) { return a.first > b.first; });
        while (total_assigned < K) {
            bool progress = false;
            for (const auto& [_, b] : fracs) {
                if (total_assigned >= K) break;
                if (k_alloc[b] < buckets[b].size()) {
                    ++k_alloc[b];
                    ++total_assigned;
                    progress = true;
                }
            }
            if (!progress) break;
        }
    }

    std::vector<std::vector<float>> b_centroids(B);
    std::vector<std::vector<uint32_t>> b_labels(B);
    std::vector<float>* b_centroids_p = b_centroids.data();
    std::vector<uint32_t>* b_labels_p = b_labels.data();
    const std::vector<uint32_t>* buckets_p = buckets.data();
    const uint32_t* k_alloc_p = k_alloc.data();
    dispatch_apply(B, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t b_idx) {
        const uint32_t b = static_cast<uint32_t>(b_idx);
        if (buckets_p[b].empty() || k_alloc_p[b] == 0u) return;
        kmeans_subset(sh_interleaved, weights, dim, buckets_p[b], k_alloc_p[b], 12,
                      0x51A000u + b * 997u, b_centroids_p[b], b_labels_p[b]);
    });

    std::vector<uint32_t> base_off(B, 0u);
    uint32_t final_K = 0u;
    for (uint32_t b = 0; b < B; ++b) {
        base_off[b] = final_K;
        final_K += static_cast<uint32_t>(b_centroids[b].size() / size_t(dim));
    }
    out_centroids.resize(size_t(final_K) * size_t(dim));
    for (uint32_t b = 0; b < B; ++b) {
        if (b_centroids[b].empty()) continue;
        std::memcpy(out_centroids.data() + size_t(base_off[b]) * size_t(dim),
                    b_centroids[b].data(), b_centroids[b].size() * sizeof(float));
        for (size_t m = 0; m < buckets[b].size(); ++m) {
            out_labels[buckets[b][m]] = base_off[b] + b_labels[b][m];
        }
    }
}

std::vector<uint32_t> morton_order_gpu(MetalContext& ctx, const float* xyz, uint32_t P,
                                       const MetalBuffer* pre_means = nullptr) {
    std::vector<uint32_t> order(P);
    if (P <= 1u) {
        if (P == 1u) order[0] = 0u;
        return order;
    }
    float mn[3] = {xyz[0], xyz[1], xyz[2]};
    float mx[3] = {mn[0], mn[1], mn[2]};
    for (uint32_t i = 1; i < P; ++i) {
        for (int c = 0; c < 3; ++c) {
            mn[c] = std::min(mn[c], xyz[3u * i + c]);
            mx[c] = std::max(mx[c], xyz[3u * i + c]);
        }
    }
    MetalBuffer local_means;
    if (!pre_means) {
        local_means = ctx.make_buffer(size_t(P) * 3u * sizeof(float));
        std::memcpy(local_means.data(), xyz, size_t(P) * 3u * sizeof(float));
    }
    const MetalBuffer& means_ref = pre_means ? *pre_means : local_means;
    MetalBuffer codes = ctx.make_buffer(size_t(P) * sizeof(uint64_t));
    MetalBuffer indices = ctx.make_buffer(size_t(P) * sizeof(uint32_t));
    MortonUniforms mu{mn[0], mn[1], mn[2], P, mx[0], mx[1], mx[2], 0u};
    void* cb = ctx.begin_command_buffer();
    ctx.dispatch_compute(cb, "sog_compute_morton_63",
                         {means_ref.binding(), codes.binding(), indices.binding()},
                         {{&mu, sizeof(mu)}},
                         P, 1, 1, 256, 1, 1);
    MetalContext::commit_and_wait(cb);

    MetalRasterizer sorter(ctx);
    MetalBuffer* sorted_keys = nullptr;
    MetalBuffer* sorted_vals = nullptr;
    sorter.radix_sort_pairs(codes, indices, P, 63u, &sorted_keys, &sorted_vals);
    std::memcpy(order.data(), sorted_vals->data(), size_t(P) * sizeof(uint32_t));
    return order;
}

void cluster_sh_palette_gpu(MetalContext& ctx,
                            const float* sh_interleaved,
                            const float* weights,
                            uint32_t P,
                            int dim,
                            uint32_t K,
                            std::vector<float>& out_centroids,
                            std::vector<uint32_t>& out_labels) {
    K = std::max(1u, std::min(K, P));
    out_labels.assign(P, 0u);
    if (K == P || dim > 45 || P < 4096u) {
        cluster_sh_palette(sh_interleaved, weights, P, dim, K, out_centroids, out_labels);
        return;
    }

    // Level 1: Coarse B-bucket k-means on GPU (single tiled dispatch per Lloyd iteration).
    const uint32_t B = std::min<uint32_t>(64u, std::max<uint32_t>(1u, K / 32u));
    MetalBuffer x_buf = ctx.make_buffer(size_t(P) * size_t(dim) * sizeof(float));
    std::memcpy(x_buf.data(), sh_interleaved, size_t(P) * size_t(dim) * sizeof(float));

    MetalBuffer c1_buf = ctx.make_buffer(size_t(B) * size_t(dim) * sizeof(float));
    MetalBuffer l1_buf = ctx.make_buffer(size_t(P) * sizeof(uint32_t));
    MetalBuffer dummy_meta = ctx.make_buffer(16u);
    std::memset(dummy_meta.data(), 0, 16u);

    std::mt19937 rng(0xC0A25Eu);
    std::uniform_int_distribution<uint32_t> ud(0, P - 1u);
    float* c1p = c1_buf.data_as<float>();
    for (uint32_t b = 0; b < B; ++b) {
        const uint32_t pick = (b == 0u) ? 0u : static_cast<uint32_t>(((uint64_t(b) * P) / B + ud(rng) % std::max<uint32_t>(1u, P / B)) % P);
        std::memcpy(c1p + size_t(b) * size_t(dim), sh_interleaved + size_t(pick) * size_t(dim), size_t(dim) * sizeof(float));
    }

    SogKmeansUniforms u1{};
    u1.num_points = P;
    u1.dim = static_cast<uint32_t>(dim);
    u1.k_total = B;
    u1.num_buckets = B;
    u1.is_batched = 0u;
    const uint32_t num_tgs_1 = (P + 63u) / 64u;

    const uint32_t num_slices = std::min<uint32_t>(16u, std::max<uint32_t>(1u, P / 4096u));
    const size_t bd = size_t(B) * size_t(dim);
    std::vector<double> slice_acc(size_t(num_slices) * bd);
    std::vector<double> slice_wsum(size_t(num_slices) * size_t(B));
    std::vector<double> acc1(bd), wsum1(B);
    double* s_acc_p = slice_acc.data();
    double* s_ws_p = slice_wsum.data();
    for (int it = 0; it < 6; ++it) {
        void* cb = ctx.begin_command_buffer();
        ctx.dispatch_compute(cb, "sog_kmeans_assign_tiled",
                             {x_buf.binding(), c1_buf.binding(), dummy_meta.binding(),
                              dummy_meta.binding(), l1_buf.binding()},
                             {{&u1, sizeof(u1)}},
                             num_tgs_1 * 64u, 1, 1, 64, 1, 1);
        MetalContext::commit_and_wait(cb);

        const uint32_t* lp = l1_buf.data_as<uint32_t>();
        dispatch_apply(num_slices, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t s_idx) {
            const uint32_t s = static_cast<uint32_t>(s_idx);
            const uint32_t i0 = static_cast<uint32_t>((uint64_t(s) * P) / num_slices);
            const uint32_t i1 = static_cast<uint32_t>((uint64_t(s + 1u) * P) / num_slices);
            double* la = s_acc_p + size_t(s) * bd;
            double* lw = s_ws_p + size_t(s) * size_t(B);
            std::fill(la, la + bd, 0.0);
            std::fill(lw, lw + B, 0.0);
            for (uint32_t i = i0; i < i1; ++i) {
                const uint32_t b = std::min(lp[i], B - 1u);
                const double w = weights ? std::max(double(weights[i]), 1.0e-8) : 1.0;
                lw[b] += w;
                const float* xp = sh_interleaved + size_t(i) * size_t(dim);
                double* ab = la + size_t(b) * size_t(dim);
                for (int d = 0; d < dim; ++d) ab[d] += w * double(xp[d]);
            }
        });
        std::fill(acc1.begin(), acc1.end(), 0.0);
        std::fill(wsum1.begin(), wsum1.end(), 0.0);
        for (uint32_t s = 0; s < num_slices; ++s) {
            const double* la = s_acc_p + size_t(s) * bd;
            const double* lw = s_ws_p + size_t(s) * size_t(B);
            for (size_t j = 0; j < bd; ++j) acc1[j] += la[j];
            for (uint32_t b = 0; b < B; ++b) wsum1[b] += lw[b];
        }
        for (uint32_t b = 0; b < B; ++b) {
            if (wsum1[b] > 0.0) {
                const double inv = 1.0 / wsum1[b];
                for (int d = 0; d < dim; ++d) c1p[size_t(b) * size_t(dim) + d] = static_cast<float>(acc1[size_t(b) * size_t(dim) + d] * inv);
            } else {
                std::memcpy(c1p + size_t(b) * size_t(dim), sh_interleaved + size_t(ud(rng)) * size_t(dim), size_t(dim) * sizeof(float));
            }
        }
    }

    // Group points by coarse bucket into contiguous X_sorted so each 64-pt GPU TG shares one bucket!
    std::vector<uint32_t> bucket_count(B, 0u);
    const uint32_t* l1p = l1_buf.data_as<uint32_t>();
    for (uint32_t i = 0; i < P; ++i) ++bucket_count[std::min(l1p[i], B - 1u)];

    std::vector<uint32_t> bucket_start(B, 0u);
    uint32_t run = 0u;
    for (uint32_t b = 0; b < B; ++b) { bucket_start[b] = run; run += bucket_count[b]; }

    // Allocate sub-cluster counts k_alloc[b] proportional to bucket size.
    std::vector<uint32_t> k_alloc(B, 0u);
    uint32_t total_assigned = 0u;
    for (uint32_t b = 0; b < B; ++b) {
        if (bucket_count[b] > 0u) { k_alloc[b] = 1u; ++total_assigned; }
    }
    const uint32_t remaining = (K > total_assigned) ? (K - total_assigned) : 0u;
    if (remaining > 0u) {
        std::vector<std::pair<double, uint32_t>> fracs;
        for (uint32_t b = 0; b < B; ++b) {
            if (bucket_count[b] == 0u) continue;
            const double exact = double(remaining) * (double(bucket_count[b]) / double(P));
            const uint32_t add = std::min<uint32_t>(
                static_cast<uint32_t>(std::floor(exact)),
                bucket_count[b] - k_alloc[b]);
            k_alloc[b] += add;
            total_assigned += add;
            fracs.push_back({exact - std::floor(exact), b});
        }
        std::sort(fracs.begin(), fracs.end(), [](auto& a, auto& b) { return a.first > b.first; });
        while (total_assigned < K) {
            bool progress = false;
            for (const auto& [_, b] : fracs) {
                if (total_assigned >= K) break;
                if (k_alloc[b] < bucket_count[b]) { ++k_alloc[b]; ++total_assigned; progress = true; }
            }
            if (!progress) break;
        }
    }

    std::vector<uint32_t> k_start(B, 0u);
    uint32_t final_K = 0u;
    for (uint32_t b = 0; b < B; ++b) { k_start[b] = final_K; final_K += k_alloc[b]; }

    // Pack X_sorted, orig_idx, w_sorted, chunk_meta, bucket_meta.
    MetalBuffer x_sorted = ctx.make_buffer(size_t(P) * size_t(dim) * sizeof(float));
    std::vector<uint32_t> orig_idx(P);
    std::vector<double> w_sorted(P);
    std::vector<uint32_t> cursor = bucket_start;
    float* xsp = x_sorted.data_as<float>();
    for (uint32_t i = 0; i < P; ++i) {
        const uint32_t b = std::min(l1p[i], B - 1u);
        const uint32_t pos = cursor[b]++;
        orig_idx[pos] = i;
        w_sorted[pos] = weights ? std::max(double(weights[i]), 1.0e-8) : 1.0;
        std::memcpy(xsp + size_t(pos) * size_t(dim), sh_interleaved + size_t(i) * size_t(dim), size_t(dim) * sizeof(float));
    }

    std::vector<uint32_t> chunk_meta;
    for (uint32_t b = 0; b < B; ++b) {
        const uint32_t n = bucket_count[b];
        if (n == 0u || k_alloc[b] == 0u) continue;
        for (uint32_t off = 0u; off < n; off += 64u) {
            chunk_meta.push_back(bucket_start[b] + off);
            chunk_meta.push_back(std::min<uint32_t>(64u, n - off));
            chunk_meta.push_back(b);
        }
    }
    const uint32_t num_chunks = static_cast<uint32_t>(chunk_meta.size() / 3u);
    MetalBuffer chunk_buf = ctx.make_buffer(chunk_meta.size() * sizeof(uint32_t));
    std::memcpy(chunk_buf.data(), chunk_meta.data(), chunk_meta.size() * sizeof(uint32_t));

    MetalBuffer bmeta_buf = ctx.make_buffer(size_t(B) * 2u * sizeof(uint32_t));
    uint32_t* bmp = bmeta_buf.data_as<uint32_t>();
    for (uint32_t b = 0; b < B; ++b) {
        bmp[b * 2u + 0u] = k_start[b];
        bmp[b * 2u + 1u] = k_alloc[b];
    }

    MetalBuffer c2_buf = ctx.make_buffer(size_t(final_K) * size_t(dim) * sizeof(float));
    MetalBuffer l2_buf = ctx.make_buffer(size_t(P) * sizeof(uint32_t));
    float* c2p = c2_buf.data_as<float>();
    for (uint32_t b = 0; b < B; ++b) {
        const uint32_t n = bucket_count[b];
        const uint32_t kb = k_alloc[b];
        if (n == 0u || kb == 0u) continue;
        const uint32_t s0 = bucket_start[b];
        for (uint32_t k = 0; k < kb; ++k) {
            const uint32_t pick = s0 + static_cast<uint32_t>((uint64_t(k) * n) / kb);
            std::memcpy(c2p + size_t(k_start[b] + k) * size_t(dim),
                        xsp + size_t(pick) * size_t(dim), size_t(dim) * sizeof(float));
        }
    }

    SogKmeansUniforms u2{};
    u2.num_points = P;
    u2.dim = static_cast<uint32_t>(dim);
    u2.k_total = final_K;
    u2.num_buckets = B;
    u2.is_batched = 1u;

    const uint32_t* bstart_p = bucket_start.data();
    const uint32_t* bcount_p = bucket_count.data();
    const uint32_t* kstart_p = k_start.data();
    const uint32_t* kalloc_p = k_alloc.data();
    const double* ws_p = w_sorted.data();

    for (int it = 0; it < 10; ++it) {
        void* cb = ctx.begin_command_buffer();
        ctx.dispatch_compute(cb, "sog_kmeans_assign_tiled",
                             {x_sorted.binding(), c2_buf.binding(), chunk_buf.binding(),
                              bmeta_buf.binding(), l2_buf.binding()},
                             {{&u2, sizeof(u2)}},
                             num_chunks * 64u, 1, 1, 64, 1, 1);
        MetalContext::commit_and_wait(cb);
        if (it == 9) break;  // Keep final labels consistent with final centroids.

        const uint32_t* l2p = l2_buf.data_as<uint32_t>();
        dispatch_apply(B, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t b_idx) {
            const uint32_t b = static_cast<uint32_t>(b_idx);
            const uint32_t n = bcount_p[b];
            const uint32_t kb = kalloc_p[b];
            if (n == 0u || kb == 0u) return;
            const uint32_t s0 = bstart_p[b];
            const uint32_t k0 = kstart_p[b];
            std::vector<double> acc(size_t(kb) * size_t(dim), 0.0);
            std::vector<double> wsum(kb, 0.0);
            for (uint32_t r = 0; r < n; ++r) {
                const uint32_t pos = s0 + r;
                const uint32_t lk = std::min(l2p[pos], kb - 1u);
                const double w = ws_p[pos];
                wsum[lk] += w;
                const float* xp = xsp + size_t(pos) * size_t(dim);
                double* ak = acc.data() + size_t(lk) * size_t(dim);
                for (int d = 0; d < dim; ++d) ak[d] += w * double(xp[d]);
            }
            for (uint32_t k = 0; k < kb; ++k) {
                float* dst = c2p + size_t(k0 + k) * size_t(dim);
                if (wsum[k] > 0.0) {
                    const double inv = 1.0 / wsum[k];
                    const double* ak = acc.data() + size_t(k) * size_t(dim);
                    for (int d = 0; d < dim; ++d) dst[d] = static_cast<float>(ak[d] * inv);
                } else {
                    const uint32_t pick = s0 + ((k * 2654435761u) % n);
                    std::memcpy(dst, xsp + size_t(pick) * size_t(dim), size_t(dim) * sizeof(float));
                }
            }
        });
    }

    out_centroids.assign(c2p, c2p + size_t(final_K) * size_t(dim));
    const uint32_t* l2p = l2_buf.data_as<uint32_t>();
    for (uint32_t b = 0; b < B; ++b) {
        const uint32_t s0 = bucket_start[b];
        const uint32_t n = bucket_count[b];
        const uint32_t k0 = k_start[b];
        for (uint32_t r = 0; r < n; ++r) {
            const uint32_t pos = s0 + r;
            out_labels[orig_idx[pos]] = k0 + std::min(l2p[pos], k_alloc[b] - 1u);
        }
    }
}

// --- SOG v3 quaternion 24-bit exp-map & v2 smallest-three ---

inline void encode_quat_expmap(float w, float x, float y, float z, uint8_t out_rgb[3]) {
    const float n = std::sqrt(w * w + x * x + y * y + z * z);
    if (n > 0.0f) {
        const float s = (w < 0.0f ? -1.0f : 1.0f) / n;
        w *= s; x *= s; y *= s; z *= s;
    } else {
        w = 1.0f; x = y = z = 0.0f;
    }
    const double v = std::hypot(double(x), std::hypot(double(y), double(z)));
    const double k = (v > 1.0e-12) ? (std::atan2(v, double(w)) / v / (0.5 * kPi)) : (2.0 / kPi);
    out_rgb[0] = to_u8(double(x) * k * 127.0 + 128.0);
    out_rgb[1] = to_u8(double(y) * k * 127.0 + 128.0);
    out_rgb[2] = to_u8(double(z) * k * 127.0 + 128.0);
}

inline void decode_quat_expmap(uint8_t r, uint8_t g, uint8_t b, float out_q[4]) {
    const double px = (double(r) - 128.0) / 127.0;
    const double py = (double(g) - 128.0) / 127.0;
    const double pz = (double(b) - 128.0) / 127.0;
    const double rad = std::sqrt(px * px + py * py + pz * pz);
    const double theta = 0.5 * kPi * rad;
    const double k = (rad > 0.0) ? (std::sin(theta) / rad) : 0.0;
    out_q[0] = static_cast<float>(std::cos(theta));
    out_q[1] = static_cast<float>(px * k);
    out_q[2] = static_cast<float>(py * k);
    out_q[3] = static_cast<float>(pz * k);
}

inline void decode_quat_v2_smallest3(uint8_t px, uint8_t py, uint8_t pz, uint8_t tag, float out_q[4]) {
    static constexpr int kQuatIdx[4][3] = {{1, 2, 3}, {0, 2, 3}, {0, 1, 3}, {0, 1, 2}};
    const int max_comp = std::clamp(int(tag) - 252, 0, 3);
    const float a = ((float(px) / 255.0f) * 2.0f - 1.0f) / kSqrt2;
    const float b = ((float(py) / 255.0f) * 2.0f - 1.0f) / kSqrt2;
    const float c = ((float(pz) / 255.0f) * 2.0f - 1.0f) / kSqrt2;
    out_q[0] = out_q[1] = out_q[2] = out_q[3] = 0.0f;
    out_q[kQuatIdx[max_comp][0]] = a;
    out_q[kQuatIdx[max_comp][1]] = b;
    out_q[kQuatIdx[max_comp][2]] = c;
    const float t = 1.0f - (a * a + b * b + c * c);
    out_q[max_comp] = std::sqrt(std::max(0.0f, t));
}

NSArray* floats_to_nsarray(const std::vector<float>& v) {
    NSMutableArray* a = [NSMutableArray arrayWithCapacity:v.size()];
    for (float x : v) [a addObject:@(x)];
    return a;
}

std::vector<float> nsarray_to_floats(id obj, const char* name) {
    if (![obj isKindOfClass:[NSArray class]]) {
        throw std::runtime_error(std::string("SOG meta.json missing array field: ") + name);
    }
    NSArray* arr = (NSArray*)obj;
    std::vector<float> out;
    out.reserve([arr count]);
    for (id v in arr) {
        if (![v isKindOfClass:[NSNumber class]]) {
            throw std::runtime_error(std::string("SOG meta.json non-numeric element in: ") + name);
        }
        out.push_back([(NSNumber*)v floatValue]);
    }
    return out;
}

std::string nsstring_from_obj(id obj, const char* name) {
    if (![obj isKindOfClass:[NSString class]]) {
        throw std::runtime_error(std::string("SOG meta.json missing string field: ") + name);
    }
    return std::string([(NSString*)obj UTF8String]);
}

}  // namespace

void export_sog(const std::string& path, const ExportGaussianData& data, const SogExportOptions& opts) {
    const uint32_t P = data.count;
    const uint32_t W = (P == 0u) ? 4u : static_cast<uint32_t>(((static_cast<uint64_t>(std::ceil(std::sqrt(double(P)))) + 3u) / 4u) * 4u);
    const uint32_t rows = (P == 0u) ? 1u : ((P + W - 1u) / W);
    const uint32_t H = std::max(4u, ((rows + 3u) / 4u) * 4u);
    if (W > kMaxWebpDim || H > kMaxWebpDim) {
        throw std::runtime_error("SOG texture dimensions exceed 16383x16383 WebP limit");
    }
    const size_t texels = size_t(W) * size_t(H);
    const std::string img_ext = sog_image_ext();

    const std::string fn_means_l = "means_l" + img_ext;
    const std::string fn_means_u = "means_u" + img_ext;
    const std::string fn_scales = "scales" + img_ext;
    const std::string fn_quats = "quats" + img_ext;
    const std::string fn_sh0 = "sh0" + img_ext;
    const std::string fn_shn_c = "shN_centroids" + img_ext;
    const std::string fn_shn_l = "shN_labels" + img_ext;

    // 1. Morton order.
    const std::vector<uint32_t> order = (P > 0u)
        ? ((opts.gpu_ctx != nullptr && P >= 4096u)
            ? morton_order_gpu(*opts.gpu_ctx, data.means3D, P)
            : morton_order(data.means3D, P))
        : std::vector<uint32_t>{};

    // 2. Positions (means_l, means_u).
    double lmins[3] = {0.0, 0.0, 0.0};
    double lmaxs[3] = {0.0, 0.0, 0.0};
    std::vector<uint8_t> means_l(texels * 4u, 0u), means_u(texels * 4u, 0u);
    for (size_t i = 0; i < texels; ++i) {
        means_l[4 * i + 3] = 255u;
        means_u[4 * i + 3] = 255u;
    }
    if (P > 0u) {
        for (int c = 0; c < 3; ++c) {
            const double lv0 = log_transform(double(data.means3D[c]));
            lmins[c] = lmaxs[c] = lv0;
        }
        for (uint32_t i = 1; i < P; ++i) {
            for (int c = 0; c < 3; ++c) {
                const double lv = log_transform(double(data.means3D[3u * i + c]));
                lmins[c] = std::min(lmins[c], lv);
                lmaxs[c] = std::max(lmaxs[c], lv);
            }
        }
        const double inv_span[3] = {
            (lmaxs[0] > lmins[0]) ? (65535.0 / (lmaxs[0] - lmins[0])) : 0.0,
            (lmaxs[1] > lmins[1]) ? (65535.0 / (lmaxs[1] - lmins[1])) : 0.0,
            (lmaxs[2] > lmins[2]) ? (65535.0 / (lmaxs[2] - lmins[2])) : 0.0,
        };
        for (uint32_t i = 0; i < P; ++i) {
            const uint32_t g = order[i];
            for (int c = 0; c < 3; ++c) {
                const double lv = log_transform(double(data.means3D[3u * g + c]));
                const uint32_t q = static_cast<uint32_t>(
                    std::clamp(std::llround((lv - lmins[c]) * inv_span[c]), 0LL, 65535LL));
                means_l[4u * i + c] = static_cast<uint8_t>(q & 0xFFu);
                means_u[4u * i + c] = static_cast<uint8_t>((q >> 8) & 0xFFu);
            }
        }
    }

    // 3. Orientations (SOG v3 24-bit exp-map in RGB, A = 255).
    std::vector<uint8_t> quats(texels * 4u, 0u);
    for (size_t i = 0; i < texels; ++i) {
        quats[4 * i + 0] = quats[4 * i + 1] = quats[4 * i + 2] = 128u;
        quats[4 * i + 3] = 255u;
    }
    for (uint32_t i = 0; i < P; ++i) {
        const uint32_t g = order[i];
        encode_quat_expmap(data.rotations[4u * g + 0u], data.rotations[4u * g + 1u],
                           data.rotations[4u * g + 2u], data.rotations[4u * g + 3u],
                           quats.data() + 4u * i);
    }

    // 4. Scales codebook (1D weighted Lloyd with SCALE_IMPORTANCE = 0.25).
    std::vector<float> scale_vals(size_t(P) * 3u);
    std::vector<float> scale_weights(size_t(P) * 3u, 1.0f);
    for (size_t k = 0; k < size_t(P) * 3u; ++k) scale_vals[k] = data.scales_raw[k];
    if (P > 0u) {
        std::vector<float> tmp = scale_vals;
        std::nth_element(tmp.begin(), tmp.begin() + tmp.size() / 2, tmp.end());
        const float med = tmp[tmp.size() / 2];
        for (size_t k = 0; k < scale_vals.size(); ++k) {
            scale_weights[k] = std::exp(kScaleImportance * std::clamp(scale_vals[k] - med, -12.0f, 12.0f));
        }
    }
    const Codebook1D sc_cb = quantize_1d_lloyd(scale_vals, P > 0u ? &scale_weights : nullptr);
    std::vector<uint8_t> scales_rgba(texels * 4u, 0u);
    for (size_t i = 0; i < texels; ++i) scales_rgba[4 * i + 3] = 255u;
    for (uint32_t i = 0; i < P; ++i) {
        const uint32_t g = order[i];
        scales_rgba[4u * i + 0u] = sc_cb.labels[3u * g + 0u];
        scales_rgba[4u * i + 1u] = sc_cb.labels[3u * g + 1u];
        scales_rgba[4u * i + 2u] = sc_cb.labels[3u * g + 2u];
    }

    // 5. SH0 codebook + v3 sqrt opacity byte.
    std::vector<float> dc_vals(size_t(P) * 3u);
    for (size_t k = 0; k < size_t(P) * 3u; ++k) dc_vals[k] = data.sh_dc[k];
    const Codebook1D dc_cb = quantize_1d_lloyd(dc_vals, nullptr);
    std::vector<uint8_t> sh0_rgba(texels * 4u, 0u);
    for (size_t i = 0; i < texels; ++i) sh0_rgba[4 * i + 3] = 255u;
    uint8_t max_op_byte = 0u;
    for (uint32_t i = 0; i < P; ++i) {
        const uint32_t g = order[i];
        sh0_rgba[4u * i + 0u] = dc_cb.labels[3u * g + 0u];
        sh0_rgba[4u * i + 1u] = dc_cb.labels[3u * g + 1u];
        sh0_rgba[4u * i + 2u] = dc_cb.labels[3u * g + 2u];
        const float alpha = data.opacity_linear ? data.opacity_linear[g] : sigmoidf_safe(data.opacities[g]);
        const uint8_t b = to_u8(204.0 * std::sqrt(std::max(0.0, double(alpha))));
        sh0_rgba[4u * i + 3u] = b;
        if (b > max_op_byte) max_op_byte = b;
    }
    const double opacity_max = std::pow(double(max_op_byte) / 204.0, 2.0);

    // 6. Optional higher-order SH palette.
    const uint32_t bands = (P > 0u && data.sh_degree > 0u && data.sh_rest_f != nullptr)
        ? std::min(data.sh_degree, 3u)
        : 0u;
    uint32_t sh_k = 0u;
    std::vector<float> shn_codebook;
    std::vector<uint8_t> shn_cent_rgba, shn_lbl_rgba;
    uint32_t cent_w = 0u, cent_h = 0u;

    if (bands > 0u) {
        const int sh_coeffs = sh_coeffs_for_bands(bands);
        const int dim = 3 * sh_coeffs;
        // Build interleaved [P, 3 * sh_coeffs] matching SOG order (R coeffs, G coeffs, B coeffs).
        std::vector<float> sh_inter(size_t(P) * size_t(dim), 0.0f);
        for (uint32_t i = 0; i < P; ++i) {
            const float* src = data.sh_rest_f + size_t(i) * IGS_SH_REST_VALUES;
            float* dst = sh_inter.data() + size_t(i) * size_t(dim);
            for (int c = 0; c < sh_coeffs; ++c) {
                dst[0 * sh_coeffs + c] = src[0 * IGS_SH_REST_COEFFS + c];
                dst[1 * sh_coeffs + c] = src[1 * IGS_SH_REST_COEFFS + c];
                dst[2 * sh_coeffs + c] = src[2 * IGS_SH_REST_COEFFS + c];
            }
        }

        // PlayCanvas shPaletteWeights: min(alpha, 1) * exp(0.25 * (logArea - median)).
        std::vector<float> log_area(P, 0.0f);
        for (uint32_t i = 0; i < P; ++i) {
            const float s0 = data.scales_raw[3u * i + 0u];
            const float s1 = data.scales_raw[3u * i + 1u];
            const float s2 = data.scales_raw[3u * i + 2u];
            log_area[i] = std::max(s0, s1) + std::max(std::min(s0, s1), s2);
        }
        std::vector<float> la_copy = log_area;
        std::nth_element(la_copy.begin(), la_copy.begin() + P / 2, la_copy.end());
        const float med_area = la_copy[P / 2];
        std::vector<float> w_sh(P, 0.0f);
        double w_sum = 0.0;
        for (uint32_t i = 0; i < P; ++i) {
            const float a = std::clamp(sigmoidf_safe(data.opacities[i]), 0.0f, 1.0f);
            float w = a * std::exp(0.25f * std::clamp(log_area[i] - med_area, -12.0f, 12.0f));
            if (!std::isfinite(w)) w = 0.0f;
            w_sh[i] = w;
            w_sum += w;
        }
        if (w_sum > 0.0) {
            const float norm = static_cast<float>(double(P) / w_sum);
            for (float& w : w_sh) w *= norm;
        } else {
            std::fill(w_sh.begin(), w_sh.end(), 1.0f);
        }

        uint32_t target_k = 0u;
        if (opts.sh_palette_size > 0u) {
            target_k = std::min(P, std::clamp(opts.sh_palette_size, 1u, kMaxShPalette));
        } else if (P <= 1024u) {
            target_k = P;  // exact palette for small scenes
        } else {
            const double p2 = std::floor(std::log2(std::max(1.0, double(P) / 16.0)));
            const uint32_t auto_k = static_cast<uint32_t>(std::pow(2.0, std::max(10.0, std::min(14.0, p2))));
            target_k = std::min(P, std::min(16384u, auto_k));
        }

        std::vector<float> centroids;
        std::vector<uint32_t> labels;
        if (opts.gpu_ctx != nullptr && P >= 4096u) {
            cluster_sh_palette_gpu(*opts.gpu_ctx, sh_inter.data(), w_sh.data(), P, dim, target_k, centroids, labels);
        } else {
            cluster_sh_palette(sh_inter.data(), w_sh.data(), P, dim, target_k, centroids, labels);
        }
        sh_k = static_cast<uint32_t>(centroids.size() / size_t(dim));

        const Codebook1D shn_cb = quantize_1d_lloyd(centroids, nullptr);
        shn_codebook = shn_cb.codebook;

        cent_w = 64u * static_cast<uint32_t>(sh_coeffs);
        cent_h = (sh_k + 63u) / 64u;
        shn_cent_rgba.assign(size_t(cent_w) * size_t(cent_h) * 4u, 0u);
        for (size_t i = 0; i < size_t(cent_w) * size_t(cent_h); ++i) shn_cent_rgba[4 * i + 3] = 255u;
        for (uint32_t n = 0; n < sh_k; ++n) {
            const uint32_t u0 = (n % 64u) * static_cast<uint32_t>(sh_coeffs);
            const uint32_t v0 = n / 64u;
            const size_t base = size_t(n) * size_t(dim);
            for (int c = 0; c < sh_coeffs; ++c) {
                const size_t pix = (size_t(v0) * cent_w + u0 + static_cast<uint32_t>(c)) * 4u;
                shn_cent_rgba[pix + 0] = shn_cb.labels[base + 0 * sh_coeffs + c];
                shn_cent_rgba[pix + 1] = shn_cb.labels[base + 1 * sh_coeffs + c];
                shn_cent_rgba[pix + 2] = shn_cb.labels[base + 2 * sh_coeffs + c];
                shn_cent_rgba[pix + 3] = 255u;
            }
        }

        shn_lbl_rgba.assign(texels * 4u, 0u);
        for (size_t i = 0; i < texels; ++i) shn_lbl_rgba[4 * i + 3] = 255u;
        for (uint32_t i = 0; i < P; ++i) {
            const uint32_t lbl = labels[order[i]];
            shn_lbl_rgba[4u * i + 0u] = static_cast<uint8_t>(lbl & 0xFFu);
            shn_lbl_rgba[4u * i + 1u] = static_cast<uint8_t>((lbl >> 8) & 0xFFu);
            shn_lbl_rgba[4u * i + 2u] = static_cast<uint8_t>((lbl >> 16) & 0xFFu);
            shn_lbl_rgba[4u * i + 3u] = 255u;
        }
    }

    // 7. Encode images in parallel.
    const int n_imgs = (bands > 0u) ? 7 : 5;
    std::vector<std::vector<uint8_t>> enc_imgs(n_imgs);
    std::vector<std::string> enc_names = {fn_means_l, fn_means_u, fn_scales, fn_quats, fn_sh0};
    if (bands > 0u) {
        enc_names.push_back(fn_shn_c);
        enc_names.push_back(fn_shn_l);
    }
    __block std::string encode_err;
    std::vector<uint8_t>* enc_imgs_p = enc_imgs.data();
    const uint8_t* p_ml = means_l.data();
    const uint8_t* p_mu = means_u.data();
    const uint8_t* p_sc = scales_rgba.data();
    const uint8_t* p_qt = quats.data();
    const uint8_t* p_s0 = sh0_rgba.data();
    const uint8_t* p_cn = shn_cent_rgba.data();
    const uint8_t* p_lb = shn_lbl_rgba.data();
    const int webp_level = opts.webp_level;
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(n_imgs, q, ^(size_t idx) {
        try {
            if (idx == 0) enc_imgs_p[0] = encode_sog_image(p_ml, W, H, webp_level);
            else if (idx == 1) enc_imgs_p[1] = encode_sog_image(p_mu, W, H, webp_level);
            else if (idx == 2) enc_imgs_p[2] = encode_sog_image(p_sc, W, H, webp_level);
            else if (idx == 3) enc_imgs_p[3] = encode_sog_image(p_qt, W, H, webp_level);
            else if (idx == 4) enc_imgs_p[4] = encode_sog_image(p_s0, W, H, webp_level);
            else if (idx == 5) enc_imgs_p[5] = encode_sog_image(p_cn, cent_w, cent_h, webp_level);
            else if (idx == 6) enc_imgs_p[6] = encode_sog_image(p_lb, W, H, webp_level);
        } catch (const std::exception& e) {
            @synchronized(@"sog_err") {
                if (encode_err.empty()) encode_err = e.what();
            }
        }
    });
    if (!encode_err.empty()) throw std::runtime_error(encode_err);

    // 8. Build meta.json (SOG v3).
    std::vector<uint8_t> meta_bytes;
    @autoreleasepool {
        NSMutableDictionary* meta = [NSMutableDictionary dictionary];
        meta[@"version"] = @3;
        meta[@"asset"] = @{@"generator": @"instantgs-metal v0.7.0"};
        meta[@"count"] = @(P);
        if (!data.model.empty()) {
            meta[@"model"] = [NSString stringWithUTF8String:data.model.c_str()];
        }
        meta[@"means"] = @{
            @"mins": @[@(lmins[0]), @(lmins[1]), @(lmins[2])],
            @"maxs": @[@(lmaxs[0]), @(lmaxs[1]), @(lmaxs[2])],
            @"files": @[[NSString stringWithUTF8String:fn_means_l.c_str()],
                        [NSString stringWithUTF8String:fn_means_u.c_str()]]
        };
        meta[@"scales"] = @{
            @"codebook": floats_to_nsarray(sc_cb.codebook),
            @"files": @[[NSString stringWithUTF8String:fn_scales.c_str()]]
        };
        meta[@"quats"] = @{
            @"files": @[[NSString stringWithUTF8String:fn_quats.c_str()]]
        };
        meta[@"sh0"] = @{
            @"codebook": floats_to_nsarray(dc_cb.codebook),
            @"files": @[[NSString stringWithUTF8String:fn_sh0.c_str()]]
        };
        if (opacity_max > 1.0) {
            meta[@"opacity"] = @{@"max": @(opacity_max)};
        }
        if (bands > 0u) {
            meta[@"shN"] = @{
                @"count": @(sh_k),
                @"bands": @(bands),
                @"codebook": floats_to_nsarray(shn_codebook),
                @"files": @[[NSString stringWithUTF8String:fn_shn_c.c_str()],
                            [NSString stringWithUTF8String:fn_shn_l.c_str()]]
            };
        }
        NSError* jerr = nil;
        NSData* jdata = [NSJSONSerialization dataWithJSONObject:meta options:0 error:&jerr];
        if (!jdata) {
            throw std::runtime_error(std::string("Failed serializing SOG meta.json: ") +
                                     (jerr ? [[jerr localizedDescription] UTF8String] : "unknown"));
        }
        const uint8_t* jp = static_cast<const uint8_t*>([jdata bytes]);
        meta_bytes.assign(jp, jp + [jdata length]);
    }

    // 9. Write bundled .sog ZIP or unbundled directory.
    if (lower_ext(path) == ".sog") {
        std::vector<ZipEntryData> entries;
        entries.reserve(n_imgs + 1);
        for (int i = 0; i < n_imgs; ++i) {
            entries.push_back({enc_names[i], std::move(enc_imgs[i])});
        }
        entries.push_back({"meta.json", std::move(meta_bytes)});
        write_zip_store(path, entries);
    } else {
        std::filesystem::path out_dir(path);
        if (lower_str(out_dir.filename().string()) == "meta.json") {
            out_dir = out_dir.parent_path();
            if (out_dir.empty()) out_dir = ".";
        }
        std::filesystem::create_directories(out_dir);
        for (int i = 0; i < n_imgs; ++i) {
            std::ofstream f(out_dir / enc_names[i], std::ios::binary);
            if (!f) throw std::runtime_error("Failed writing SOG texture: " + enc_names[i]);
            f.write(reinterpret_cast<const char*>(enc_imgs[i].data()), static_cast<std::streamsize>(enc_imgs[i].size()));
        }
        std::ofstream mf(out_dir / "meta.json", std::ios::binary);
        if (!mf) throw std::runtime_error("Failed writing SOG meta.json");
        mf.write(reinterpret_cast<const char*>(meta_bytes.data()), static_cast<std::streamsize>(meta_bytes.size()));
    }
}

void load_sog(const std::string& path, OwnedGaussianData& out) {
    out = OwnedGaussianData{};
    std::unordered_map<std::string, std::vector<uint8_t>> zip_files;
    bool is_zip = false;
    std::filesystem::path base_dir;
    std::string zip_prefix;
    std::vector<uint8_t> meta_bytes;

    if (std::filesystem::is_directory(path)) {
        base_dir = path;
        const auto mp = base_dir / "meta.json";
        std::ifstream f(mp, std::ios::binary | std::ios::ate);
        if (!f) throw std::runtime_error("SOG directory missing meta.json: " + path);
        const auto sz = f.tellg();
        f.seekg(0, std::ios::beg);
        meta_bytes.resize(static_cast<size_t>(sz));
        f.read(reinterpret_cast<char*>(meta_bytes.data()), sz);
    } else if (lower_ext(path) == ".sog") {
        is_zip = true;
        zip_files = read_zip_archive(path);
        auto it = zip_files.find("meta.json");
        if (it == zip_files.end()) {
            // Allow single top-level directory containing meta.json.
            for (const auto& [k, _] : zip_files) {
                if (lower_str(std::filesystem::path(k).filename().string()) == "meta.json") {
                    zip_prefix = std::filesystem::path(k).parent_path().string();
                    if (!zip_prefix.empty()) zip_prefix += "/";
                    it = zip_files.find(k);
                    break;
                }
            }
        }
        if (it == zip_files.end()) throw std::runtime_error("SOG archive missing meta.json: " + path);
        meta_bytes = it->second;
    } else {
        base_dir = std::filesystem::path(path).parent_path();
        if (base_dir.empty()) base_dir = ".";
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) throw std::runtime_error("Failed to open SOG meta.json: " + path);
        const auto sz = f.tellg();
        f.seekg(0, std::ios::beg);
        meta_bytes.resize(static_cast<size_t>(sz));
        f.read(reinterpret_cast<char*>(meta_bytes.data()), sz);
    }

    auto read_asset = [&](const std::string& rel) -> std::vector<uint8_t> {
        if (!is_safe_rel_path(rel)) {
            throw std::runtime_error("Unsafe texture path in SOG meta.json: " + rel);
        }
        if (is_zip) {
            auto it = zip_files.find(zip_prefix + rel);
            if (it == zip_files.end()) {
                it = zip_files.find(rel);
            }
            if (it == zip_files.end()) {
                throw std::runtime_error("SOG archive missing referenced file: " + rel);
            }
            return it->second;
        }
        std::ifstream f(base_dir / rel, std::ios::binary | std::ios::ate);
        if (!f) throw std::runtime_error("Failed reading SOG file: " + (base_dir / rel).string());
        const auto sz = f.tellg();
        f.seekg(0, std::ios::beg);
        std::vector<uint8_t> bytes(static_cast<size_t>(sz));
        if (sz > 0) f.read(reinterpret_cast<char*>(bytes.data()), sz);
        return bytes;
    };

    @autoreleasepool {
        NSData* jdata = [NSData dataWithBytes:meta_bytes.data() length:meta_bytes.size()];
        NSError* jerr = nil;
        id root = [NSJSONSerialization JSONObjectWithData:jdata options:0 error:&jerr];
        if (![root isKindOfClass:[NSDictionary class]]) {
            throw std::runtime_error(std::string("Invalid SOG meta.json: ") +
                                     (jerr ? [[jerr localizedDescription] UTF8String] : "not an object"));
        }
        NSDictionary* meta = (NSDictionary*)root;
        id ver_obj = meta[@"version"];
        if (![ver_obj isKindOfClass:[NSNumber class]]) {
            throw std::runtime_error("Unsupported SOG meta.json (missing integer version; expected 2 or 3)");
        }
        const int version = [(NSNumber*)ver_obj intValue];
        if (version != 2 && version != 3) {
            throw std::runtime_error("Unsupported SOG version " + std::to_string(version) + " (expected 2 or 3)");
        }
        const bool v3 = (version == 3);

        id count_obj = meta[@"count"];
        if (![count_obj isKindOfClass:[NSNumber class]]) {
            throw std::runtime_error("SOG meta.json missing count");
        }
        const long long count_ll = [(NSNumber*)count_obj longLongValue];
        if (count_ll < 0 || count_ll > static_cast<long long>(std::numeric_limits<uint32_t>::max())) {
            throw std::runtime_error("SOG meta.json count out of range");
        }
        const uint32_t P = static_cast<uint32_t>(count_ll);
        out.count = P;

        id model_obj = meta[@"model"];
        if ([model_obj isKindOfClass:[NSString class]]) {
            const std::string m = [(NSString*)model_obj UTF8String];
            if (m == "2dgs" || m == "antialiased") out.model = m;
        }

        NSDictionary* means_d = meta[@"means"];
        NSDictionary* scales_d = meta[@"scales"];
        NSDictionary* quats_d = meta[@"quats"];
        NSDictionary* sh0_d = meta[@"sh0"];
        if (![means_d isKindOfClass:[NSDictionary class]] ||
            ![scales_d isKindOfClass:[NSDictionary class]] ||
            ![quats_d isKindOfClass:[NSDictionary class]] ||
            ![sh0_d isKindOfClass:[NSDictionary class]]) {
            throw std::runtime_error("SOG meta.json missing required property objects");
        }

        const auto mins = nsarray_to_floats(means_d[@"mins"], "means.mins");
        const auto maxs = nsarray_to_floats(means_d[@"maxs"], "means.maxs");
        if (mins.size() != 3u || maxs.size() != 3u) {
            throw std::runtime_error("SOG means.mins/maxs must have length 3");
        }
        const auto sc_cb = nsarray_to_floats(scales_d[@"codebook"], "scales.codebook");
        const auto dc_cb = nsarray_to_floats(sh0_d[@"codebook"], "sh0.codebook");
        if (sc_cb.size() != kCodebookSize || dc_cb.size() != kCodebookSize) {
            throw std::runtime_error("SOG scales/sh0 codebooks must have 256 entries");
        }

        NSArray* means_files = means_d[@"files"];
        NSArray* scales_files = scales_d[@"files"];
        NSArray* quats_files = quats_d[@"files"];
        NSArray* sh0_files = sh0_d[@"files"];
        if (![means_files isKindOfClass:[NSArray class]] || [means_files count] < 2 ||
            ![scales_files isKindOfClass:[NSArray class]] || [scales_files count] < 1 ||
            ![quats_files isKindOfClass:[NSArray class]] || [quats_files count] < 1 ||
            ![sh0_files isKindOfClass:[NSArray class]] || [sh0_files count] < 1) {
            throw std::runtime_error("SOG meta.json missing texture file entries");
        }

        const std::string fn_ml = nsstring_from_obj(means_files[0], "means.files[0]");
        const std::string fn_mu = nsstring_from_obj(means_files[1], "means.files[1]");
        const std::string fn_sc = nsstring_from_obj(scales_files[0], "scales.files[0]");
        const std::string fn_qt = nsstring_from_obj(quats_files[0], "quats.files[0]");
        const std::string fn_s0 = nsstring_from_obj(sh0_files[0], "sh0.files[0]");

        const RgbaImage img_ml = decode_sog_image(fn_ml, read_asset(fn_ml));
        const RgbaImage img_mu = decode_sog_image(fn_mu, read_asset(fn_mu));
        const RgbaImage img_sc = decode_sog_image(fn_sc, read_asset(fn_sc));
        const RgbaImage img_qt = decode_sog_image(fn_qt, read_asset(fn_qt));
        const RgbaImage img_s0 = decode_sog_image(fn_s0, read_asset(fn_s0));

        if (size_t(img_ml.width) * img_ml.height < P ||
            size_t(img_mu.width) * img_mu.height < P ||
            size_t(img_sc.width) * img_sc.height < P ||
            size_t(img_qt.width) * img_qt.height < P ||
            size_t(img_s0.width) * img_s0.height < P) {
            throw std::runtime_error("SOG texture smaller than meta.count");
        }

        out.means3D.resize(size_t(P) * 3u);
        out.scales_raw.resize(size_t(P) * 3u);
        out.rotations.resize(size_t(P) * 4u);
        out.opacities.resize(P);
        out.opacity_linear.clear();
        out.sh_dc.resize(size_t(P) * 3u);
        out.sh_degree = 0u;
        bool any_over_unity = false;
        std::vector<float> tmp_op_lin(P, 0.0f);

        for (uint32_t i = 0; i < P; ++i) {
            const size_t p4 = size_t(i) * 4u;
            for (int c = 0; c < 3; ++c) {
                const uint32_t q = uint32_t(img_ml.rgba[p4 + c]) | (uint32_t(img_mu.rgba[p4 + c]) << 8);
                const double t = double(q) / 65535.0;
                const double lv = double(mins[c]) + (double(maxs[c]) - double(mins[c])) * t;
                out.means3D[3u * i + c] = static_cast<float>(inv_log_transform(lv));
                out.scales_raw[3u * i + c] = sc_cb[img_sc.rgba[p4 + c]];
                out.sh_dc[3u * i + c] = dc_cb[img_s0.rgba[p4 + c]];
            }
            const float raw_a = v3
                ? static_cast<float>(std::pow(double(img_s0.rgba[p4 + 3u]) / 204.0, 2.0))
                : (static_cast<float>(img_s0.rgba[p4 + 3u]) / 255.0f);
            tmp_op_lin[i] = raw_a;
            if (v3 && raw_a > 1.0f) any_over_unity = true;
            out.opacities[i] = inv_sigmoidf_safe(std::min(1.0f, raw_a));

            float q4[4];
            if (v3) {
                decode_quat_expmap(img_qt.rgba[p4 + 0], img_qt.rgba[p4 + 1], img_qt.rgba[p4 + 2], q4);
            } else {
                decode_quat_v2_smallest3(img_qt.rgba[p4 + 0], img_qt.rgba[p4 + 1],
                                         img_qt.rgba[p4 + 2], img_qt.rgba[p4 + 3], q4);
            }
            std::memcpy(out.rotations.data() + p4, q4, sizeof(q4));
        }

        // Optional shN (bands 1..4; InstantGS stores up to 3 bands / 15 coeffs per channel).
        id shn_obj = meta[@"shN"];
        if ([shn_obj isKindOfClass:[NSDictionary class]]) {
            NSDictionary* shn_d = (NSDictionary*)shn_obj;
            id sh_count_obj = shn_d[@"count"];
            id bands_obj = shn_d[@"bands"];
            if (![sh_count_obj isKindOfClass:[NSNumber class]] || ![bands_obj isKindOfClass:[NSNumber class]]) {
                throw std::runtime_error("SOG shN missing numeric count/bands");
            }
            const long long sh_count_ll = [(NSNumber*)sh_count_obj longLongValue];
            const long long bands_ll = [(NSNumber*)bands_obj longLongValue];
            const long long max_sh_count = v3 ? (1LL << 24) : 65536LL;
            if (bands_ll < 1 || bands_ll > 4 || sh_count_ll < 1 || sh_count_ll > max_sh_count) {
                throw std::runtime_error("SOG shN invalid count/bands");
            }
            const uint32_t sh_count = static_cast<uint32_t>(sh_count_ll);
            const uint32_t bands = static_cast<uint32_t>(bands_ll);
            const auto shn_cb = nsarray_to_floats(shn_d[@"codebook"], "shN.codebook");
            if (shn_cb.size() != kCodebookSize) {
                throw std::runtime_error("SOG shN.codebook must have 256 entries");
            }
            NSArray* shn_files = shn_d[@"files"];
            if (![shn_files isKindOfClass:[NSArray class]] || [shn_files count] < 2) {
                throw std::runtime_error("SOG shN.files must contain centroids and labels");
            }
            const std::string fn_c = nsstring_from_obj(shn_files[0], "shN.files[0]");
            const std::string fn_l = nsstring_from_obj(shn_files[1], "shN.files[1]");
            const RgbaImage img_c = decode_sog_image(fn_c, read_asset(fn_c));
            const RgbaImage img_l = decode_sog_image(fn_l, read_asset(fn_l));

            const uint32_t file_coeffs = static_cast<uint32_t>(sh_coeffs_for_bands(bands));
            const uint32_t load_coeffs = std::min<uint32_t>(file_coeffs, IGS_SH_REST_COEFFS);
            const uint64_t req_rows = (uint64_t(sh_count) + 63ull) / 64ull;
            const uint64_t req_w = 64ull * uint64_t(file_coeffs);
            if (uint64_t(img_l.width) * uint64_t(img_l.height) < uint64_t(P) ||
                uint64_t(img_c.width) < req_w || uint64_t(img_c.height) < req_rows) {
                throw std::runtime_error("SOG shN centroids/labels texture smaller than declared count/bands");
            }

            out.sh_degree = std::min<uint32_t>(bands, 3u);
            out.sh_rest_f.assign(size_t(P) * IGS_SH_REST_VALUES, 0.0f);
            for (uint32_t i = 0; i < P; ++i) {
                const size_t p4 = size_t(i) * 4u;
                const uint32_t lbl = uint32_t(img_l.rgba[p4 + 0])
                                   | (uint32_t(img_l.rgba[p4 + 1]) << 8)
                                   | (v3 ? (uint32_t(img_l.rgba[p4 + 2]) << 16) : 0u);
                if (lbl >= sh_count) {
                    throw std::runtime_error("SOG shN label out of range");
                }
                const uint32_t u0 = (lbl % 64u) * file_coeffs;
                const uint32_t v0 = lbl / 64u;
                float* dst = out.sh_rest_f.data() + size_t(i) * IGS_SH_REST_VALUES;
                for (uint32_t c = 0; c < load_coeffs; ++c) {
                    const size_t cpix = (size_t(v0) * img_c.width + u0 + c) * 4u;
                    dst[0 * IGS_SH_REST_COEFFS + c] = shn_cb[img_c.rgba[cpix + 0]];
                    dst[1 * IGS_SH_REST_COEFFS + c] = shn_cb[img_c.rgba[cpix + 1]];
                    dst[2 * IGS_SH_REST_COEFFS + c] = shn_cb[img_c.rgba[cpix + 2]];
                }
            }
        }
        if (any_over_unity) {
            out.opacity_linear = std::move(tmp_op_lin);
        }
    }
}

namespace {

void jacobi_eigen_3x3(const double A_in[3][3], double evals[3], double evecs[3][3]) {
    double A[3][3];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            A[i][j] = 0.5 * (A_in[i][j] + A_in[j][i]);
            evecs[i][j] = (i == j) ? 1.0 : 0.0;
        }
    for (int it = 0; it < 24; ++it) {
        int p = 0, q = 1;
        double mx = std::fabs(A[0][1]);
        if (std::fabs(A[0][2]) > mx) { mx = std::fabs(A[0][2]); p = 0; q = 2; }
        if (std::fabs(A[1][2]) > mx) { mx = std::fabs(A[1][2]); p = 1; q = 2; }
        if (mx < 1.0e-15) break;
        const double app = A[p][p], aqq = A[q][q], apq = A[p][q];
        const double tau = (aqq - app) / (2.0 * apq);
        const double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                      : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
        const double c = 1.0 / std::sqrt(1.0 + t * t);
        const double s = t * c;
        A[p][p] = app - t * apq;
        A[q][q] = aqq + t * apq;
        A[p][q] = A[q][p] = 0.0;
        for (int k = 0; k < 3; ++k) {
            if (k == p || k == q) continue;
            const double akp = A[k][p], akq = A[k][q];
            A[k][p] = A[p][k] = c * akp - s * akq;
            A[k][q] = A[q][k] = s * akp + c * akq;
        }
        for (int k = 0; k < 3; ++k) {
            const double vkp = evecs[k][p], vkq = evecs[k][q];
            evecs[k][p] = c * vkp - s * vkq;
            evecs[k][q] = s * vkp + c * vkq;
        }
    }
    for (int i = 0; i < 3; ++i) evals[i] = std::max(A[i][i], 1.0e-12);
    // Sort eigenvalues descending so index 2 is always the smallest (flattened axis for 2DGS).
    for (int i = 0; i < 2; ++i) {
        int best = i;
        for (int j = i + 1; j < 3; ++j) {
            if (evals[j] > evals[best]) best = j;
        }
        if (best != i) {
            std::swap(evals[i], evals[best]);
            for (int k = 0; k < 3; ++k) std::swap(evecs[k][i], evecs[k][best]);
        }
    }
    // Ensure right-handed basis (det == +1).
    const double det = evecs[0][0] * (evecs[1][1] * evecs[2][2] - evecs[1][2] * evecs[2][1])
                     - evecs[0][1] * (evecs[1][0] * evecs[2][2] - evecs[1][2] * evecs[2][0])
                     + evecs[0][2] * (evecs[1][0] * evecs[2][1] - evecs[1][1] * evecs[2][0]);
    if (det < 0.0) {
        for (int k = 0; k < 3; ++k) evecs[k][2] = -evecs[k][2];
    }
}

void rot3_to_quat_wxyz(const double R[3][3], float q[4]) {
    // R is the rotation matrix whose rows match preprocess.metal's covariance convention
    // (cov = R^T * S^2 * R -> pass evecs transposed if needed).
    const double tr = R[0][0] + R[1][1] + R[2][2];
    double qw, qx, qy, qz;
    if (tr > 0.0) {
        const double S = std::sqrt(tr + 1.0) * 2.0;
        qw = 0.25 * S;
        qx = (R[2][1] - R[1][2]) / S;
        qy = (R[0][2] - R[2][0]) / S;
        qz = (R[1][0] - R[0][1]) / S;
    } else if (R[0][0] > R[1][1] && R[0][0] > R[2][2]) {
        const double S = std::sqrt(1.0 + R[0][0] - R[1][1] - R[2][2]) * 2.0;
        qw = (R[2][1] - R[1][2]) / S;
        qx = 0.25 * S;
        qy = (R[0][1] + R[1][0]) / S;
        qz = (R[0][2] + R[2][0]) / S;
    } else if (R[1][1] > R[2][2]) {
        const double S = std::sqrt(1.0 + R[1][1] - R[0][0] - R[2][2]) * 2.0;
        qw = (R[0][2] - R[2][0]) / S;
        qx = (R[0][1] + R[1][0]) / S;
        qy = 0.25 * S;
        qz = (R[1][2] + R[2][1]) / S;
    } else {
        const double S = std::sqrt(1.0 + R[2][2] - R[0][0] - R[1][1]) * 2.0;
        qw = (R[1][0] - R[0][1]) / S;
        qx = (R[0][2] + R[2][0]) / S;
        qy = (R[1][2] + R[2][1]) / S;
        qz = 0.25 * S;
    }
    const double n = std::sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
    const double inv = (n > 0.0) ? ((qw < 0.0 ? -1.0 : 1.0) / n) : 1.0;
    q[0] = static_cast<float>(qw * inv);
    q[1] = static_cast<float>(qx * inv);
    q[2] = static_cast<float>(qy * inv);
    q[3] = static_cast<float>(qz * inv);
}

}  // namespace

void decimate_gaussians(const ExportGaussianData& in, uint32_t target_count, OwnedGaussianData& out,
                        MetalContext* gpu_ctx) {
    out = OwnedGaussianData{};
    const uint32_t P = in.count;
    if (P == 0u || target_count == 0u) return;

    const uint32_t T = std::min(P, target_count);
    const bool has_rest = (in.sh_degree > 0u && in.sh_rest_f != nullptr);
    const bool is_2dgs = (in.model == "2dgs");
    out.count = T;
    out.sh_degree = has_rest ? std::min(in.sh_degree, 3u) : 0u;
    out.model = in.model;
    out.means3D.resize(size_t(T) * 3u);
    out.scales_raw.resize(size_t(T) * 3u);
    out.rotations.resize(size_t(T) * 4u);
    out.opacities.resize(T);
    out.sh_dc.resize(size_t(T) * 3u);
    if (has_rest) out.sh_rest_f.assign(size_t(T) * IGS_SH_REST_VALUES, 0.0f);

    if (T == P) {
        std::memcpy(out.means3D.data(), in.means3D, size_t(P) * 3u * sizeof(float));
        std::memcpy(out.scales_raw.data(), in.scales_raw, size_t(P) * 3u * sizeof(float));
        std::memcpy(out.rotations.data(), in.rotations, size_t(P) * 4u * sizeof(float));
        std::memcpy(out.opacities.data(), in.opacities, size_t(P) * sizeof(float));
        std::memcpy(out.sh_dc.data(), in.sh_dc, size_t(P) * 3u * sizeof(float));
        if (has_rest) std::memcpy(out.sh_rest_f.data(), in.sh_rest_f, size_t(P) * IGS_SH_REST_VALUES * sizeof(float));
        if (in.opacity_linear) out.opacity_linear.assign(in.opacity_linear, in.opacity_linear + P);
        return;
    }

    if (gpu_ctx != nullptr && P >= 4096u) {
        MetalContext& ctx = *gpu_ctx;
        void* dev = ctx.mtl_device();
        MetalBuffer in_means = ctx.make_buffer(size_t(P) * 3u * sizeof(float));
        MetalBuffer in_sc = ctx.make_buffer(size_t(P) * 3u * sizeof(float));
        MetalBuffer in_rot = ctx.make_buffer(size_t(P) * 4u * sizeof(float));
        MetalBuffer in_op = ctx.make_buffer(size_t(P) * sizeof(float));
        MetalBuffer in_opl = ctx.make_buffer(in.opacity_linear ? size_t(P) * sizeof(float) : 16u);
        MetalBuffer in_dc = ctx.make_buffer(size_t(P) * 3u * sizeof(float));
        MetalBuffer in_rst = ctx.make_buffer(has_rest ? size_t(P) * IGS_SH_REST_VALUES * sizeof(float) : 16u);

        std::memcpy(in_means.data(), in.means3D, size_t(P) * 3u * sizeof(float));
        std::memcpy(in_sc.data(), in.scales_raw, size_t(P) * 3u * sizeof(float));
        std::memcpy(in_rot.data(), in.rotations, size_t(P) * 4u * sizeof(float));
        std::memcpy(in_op.data(), in.opacities, size_t(P) * sizeof(float));
        if (in.opacity_linear) std::memcpy(in_opl.data(), in.opacity_linear, size_t(P) * sizeof(float));
        std::memcpy(in_dc.data(), in.sh_dc, size_t(P) * 3u * sizeof(float));
        if (has_rest) std::memcpy(in_rst.data(), in.sh_rest_f, size_t(P) * IGS_SH_REST_VALUES * sizeof(float));

        const std::vector<uint32_t> order = morton_order_gpu(ctx, in.means3D, P, &in_means);
        MetalBuffer order_buf = ctx.make_buffer(size_t(P) * sizeof(uint32_t));
        std::memcpy(order_buf.data(), order.data(), size_t(P) * sizeof(uint32_t));

        MetalBuffer o_means = ctx.make_buffer(size_t(T) * 3u * sizeof(float));
        MetalBuffer o_sc = ctx.make_buffer(size_t(T) * 3u * sizeof(float));
        MetalBuffer o_rot = ctx.make_buffer(size_t(T) * 4u * sizeof(float));
        MetalBuffer o_op = ctx.make_buffer(size_t(T) * sizeof(float));
        MetalBuffer o_opl = ctx.make_buffer(size_t(T) * sizeof(float));
        MetalBuffer o_dc = ctx.make_buffer(size_t(T) * 3u * sizeof(float));
        MetalBuffer o_rst = ctx.make_buffer(has_rest ? size_t(T) * IGS_SH_REST_VALUES * sizeof(float) : 16u);
        MetalBuffer any_ov = ctx.make_buffer(sizeof(uint32_t));
        any_ov.data_as<uint32_t>()[0] = 0u;
        (void)dev;

        SogDecimateUniforms du{};
        du.num_in = P;
        du.num_out = T;
        du.has_rest = has_rest ? 1u : 0u;
        du.is_2dgs = is_2dgs ? 1u : 0u;
        du.has_op_lin = in.opacity_linear ? 1u : 0u;

        void* cb2 = ctx.begin_command_buffer();
        ctx.dispatch_compute(cb2, "sog_decimate_merge",
                             {order_buf.binding(), in_means.binding(), in_sc.binding(), in_rot.binding(),
                              in_op.binding(), in_opl.binding(), in_dc.binding(), in_rst.binding(),
                              o_means.binding(), o_sc.binding(), o_rot.binding(),
                              o_op.binding(), o_opl.binding(), o_dc.binding(), o_rst.binding(),
                              any_ov.binding()},
                             {{&du, sizeof(du)}},
                             T, 1, 1, 128, 1, 1);
        MetalContext::commit_and_wait(cb2);

        std::memcpy(out.means3D.data(), o_means.data(), size_t(T) * 3u * sizeof(float));
        std::memcpy(out.scales_raw.data(), o_sc.data(), size_t(T) * 3u * sizeof(float));
        std::memcpy(out.rotations.data(), o_rot.data(), size_t(T) * 4u * sizeof(float));
        std::memcpy(out.opacities.data(), o_op.data(), size_t(T) * sizeof(float));
        std::memcpy(out.sh_dc.data(), o_dc.data(), size_t(T) * 3u * sizeof(float));
        if (has_rest) std::memcpy(out.sh_rest_f.data(), o_rst.data(), size_t(T) * IGS_SH_REST_VALUES * sizeof(float));
        if (any_ov.data_as<uint32_t>()[0] != 0u) {
            out.opacity_linear.assign(o_opl.data_as<float>(), o_opl.data_as<float>() + T);
        }
        return;
    }

    const std::vector<uint32_t> order = morton_order(in.means3D, P);
    std::vector<float> tmp_op_lin(T, 0.0f);
    bool any_over_unity = false;

    for (uint32_t t = 0; t < T; ++t) {
        const size_t lo = (size_t(t) * P) / T;
        const size_t hi = (size_t(t + 1u) * P) / T;
        double w_sum = 0.0;
        double mass_sum = 0.0;
        double mu[3] = {0.0, 0.0, 0.0};
        double dc[3] = {0.0, 0.0, 0.0};

        for (size_t idx = lo; idx < hi; ++idx) {
            const uint32_t g = order[idx];
            const double a = std::max(0.0, double(in.opacity_linear ? in.opacity_linear[g] : sigmoidf_safe(in.opacities[g])));
            const float s0 = in.scales_raw[3u * g + 0u];
            const float s1 = in.scales_raw[3u * g + 1u];
            const float s2 = in.scales_raw[3u * g + 2u];
            const double log_area = double(std::max(s0, s1) + std::max(std::min(s0, s1), s2));
            const double area = std::exp(std::clamp(log_area, -40.0, 20.0));
            const double w = std::max(1.0e-8, a * std::sqrt(area));
            w_sum += w;
            mass_sum += a * area;
            for (int c = 0; c < 3; ++c) {
                mu[c] += w * double(in.means3D[3u * g + c]);
                dc[c] += w * double(in.sh_dc[3u * g + c]);
            }
        }
        const double inv_w = (w_sum > 0.0) ? (1.0 / w_sum) : 1.0;
        for (int c = 0; c < 3; ++c) {
            mu[c] *= inv_w;
            dc[c] *= inv_w;
            out.means3D[3u * t + c] = static_cast<float>(mu[c]);
            out.sh_dc[3u * t + c] = static_cast<float>(dc[c]);
        }

        // Accumulate merged 3x3 world covariance matching preprocess.metal's row convention.
        double cov[3][3] = {};
        for (size_t idx = lo; idx < hi; ++idx) {
            const uint32_t g = order[idx];
            const double a = std::max(0.0, double(in.opacity_linear ? in.opacity_linear[g] : sigmoidf_safe(in.opacities[g])));
            const float s0 = in.scales_raw[3u * g + 0u];
            const float s1 = in.scales_raw[3u * g + 1u];
            const float s2 = in.scales_raw[3u * g + 2u];
            const double log_area = double(std::max(s0, s1) + std::max(std::min(s0, s1), s2));
            const double area = std::exp(std::clamp(log_area, -40.0, 20.0));
            const double w = std::max(1.0e-8, a * std::sqrt(area));

            double qr = in.rotations[4u * g + 0u], qx = in.rotations[4u * g + 1u],
                   qy = in.rotations[4u * g + 2u], qz = in.rotations[4u * g + 3u];
            const double qn = std::sqrt(qr*qr + qx*qx + qy*qy + qz*qz);
            if (qn > 0.0) { qr /= qn; qx /= qn; qy /= qn; qz /= qn; }
            else { qr = 1.0; qx = qy = qz = 0.0; }
            const double rows[3][3] = {
                {1.0 - 2.0*(qy*qy + qz*qz), 2.0*(qx*qy + qr*qz), 2.0*(qx*qz - qr*qy)},
                {2.0*(qx*qy - qr*qz), 1.0 - 2.0*(qx*qx + qz*qz), 2.0*(qy*qz + qr*qx)},
                {2.0*(qx*qz + qr*qy), 2.0*(qy*qz - qr*qx), 1.0 - 2.0*(qx*qx + qy*qy)},
            };
            const double s2_axis[3] = {
                std::exp(std::clamp(2.0 * double(s0), -40.0, 20.0)),
                std::exp(std::clamp(2.0 * double(s1), -40.0, 20.0)),
                is_2dgs ? 0.0 : std::exp(std::clamp(2.0 * double(s2), -40.0, 20.0)),
            };
            const double dm[3] = {
                double(in.means3D[3u * g + 0u]) - mu[0],
                double(in.means3D[3u * g + 1u]) - mu[1],
                double(in.means3D[3u * g + 2u]) - mu[2],
            };
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    double cv = dm[r] * dm[c];
                    for (int k = 0; k < 3; ++k) cv += s2_axis[k] * rows[k][r] * rows[k][c];
                    cov[r][c] += w * cv;
                }
            }

            if (has_rest) {
                const float* src = in.sh_rest_f + size_t(g) * IGS_SH_REST_VALUES;
                float* dst = out.sh_rest_f.data() + size_t(t) * IGS_SH_REST_VALUES;
                for (int k = 0; k < IGS_SH_REST_VALUES; ++k) dst[k] += static_cast<float>(w * inv_w * double(src[k]));
            }
        }
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                cov[r][c] *= inv_w;

        double evals[3], evecs[3][3];
        jacobi_eigen_3x3(cov, evals, evecs);
        // quat_to_rot_cols in preprocess.metal stores R_std = evecs (columns R0,R1,R2 = rows of R),
        // so R_std^T * diag(evals) * R_std? No: cov = sum s_k^2 row_k(R)^T row_k(R) = evecs * diag(evals) * evecs^T,
        // and row_k(R) = col_k(R_std) = col_k(evecs). Thus rot3_to_quat_wxyz takes R_std = evecs.
        rot3_to_quat_wxyz(evecs, out.rotations.data() + 4u * t);
        const float ls0 = static_cast<float>(0.5 * std::log(evals[0]));
        const float ls1 = static_cast<float>(0.5 * std::log(evals[1]));
        const float ls2 = is_2dgs ? std::min(-12.0f, std::min(ls0, ls1) - 6.0f)
                                  : static_cast<float>(0.5 * std::log(evals[2]));
        out.scales_raw[3u * t + 0u] = ls0;
        out.scales_raw[3u * t + 1u] = ls1;
        out.scales_raw[3u * t + 2u] = ls2;

        const double area_merged = std::exp(std::clamp(double(std::max(ls0, ls1) + std::max(std::min(ls0, ls1), ls2)), -40.0, 20.0));
        const float a_merged = std::clamp(static_cast<float>(mass_sum / std::max(area_merged, 1.0e-12)), 1.0e-4f, 1.5625f);
        tmp_op_lin[t] = a_merged;
        if (a_merged > 1.0f) any_over_unity = true;
        out.opacities[t] = inv_sigmoidf_safe(std::min(1.0f, a_merged));
    }

    if (any_over_unity) out.opacity_linear = std::move(tmp_op_lin);
}

}  // namespace igs_metal
