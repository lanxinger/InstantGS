#import "IGSStudioEngine.h"

#import <AVFoundation/AVFoundation.h>
#import <CoreGraphics/CoreGraphics.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <ImageIO/ImageIO.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>
#include <mach/mach.h>
#include <unistd.h>
#include <cstdlib>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "metal/cli/colmap_loader.h"
#include "metal/cli/heic_capture.h"
#include "metal/cli/plinth_align.h"
#include "metal/cli/sfm_refine.h"
#include "metal/common/exporters.h"
#include "metal/common/mesh_export.h"
#include "metal/rasterizer/metal_rasterizer.h"
#include "metal/runtime/metal_context.h"
#include "metal/shaders/shader_types.h"
#include "metal/training/live_train_session.h"
#include "metal/training/metal_trainer.h"
#include "metal/training/training_schedule.h"
#include "viewer/camera.h"
#include "viewer/model.h"

namespace fs = std::filesystem;

@implementation IGSProbeResult
- (instancetype)init {
    if ((self = [super init])) {
        _path = @"";
        _kind = @"Unknown";
        _previewImagePaths = @[];
        _recommendedOutputDir = @"";
        _detailSummary = @"";
    }
    return self;
}
@end

@implementation IGSTrainConfig
- (instancetype)init {
    if ((self = [super init])) {
        _sourcePath = @"";
        _outputDir = @"";
        _iterations = 3000;
        _resolution = 2;
        _evalSplit = YES;
        _progressive = YES;
        _whiteBackground = NO;
        _lowVramMB = 0;
        _useMipSplatting = YES;
        _use2DGS = NO;
        _lambdaNormal = 0.0f;
        _lambdaDistort = 0.0f;
        _useBilaGrid = YES;
        _qualityPreset = 0;
        _useSSIM11x11 = YES;
        _annealCompactBox = YES;
        _bgNoise = -1.0f;
        _useAppearance = NO;
        _useMCMC = NO;
        _mcmcCap = 150000;
        _mcmcGradWeight = 1.0f;
        _depthsDir = @"";
        _depthMode = 3;  // pearson_disp
        _lambdaDepth = 0.0f;
        _masksDir = @"";
        _undistort = YES;
        _alphaMasks = NO;
        _invertMasks = NO;
        _maxSHDegree = 3;
        _optPoses = NO;
        _optPP = NO;
        _emaFinal = NO;
        _colorMatch = NO;
        _poseLR = 1.0e-4f;
        _poseFromIter = 100;
        _poseReg = 1.0e-4f;
        _gravityReg = 0.0f;
        _depthScale = 0.0f;
        _lambdaOpacityReg = 0.0f;
        _batchSize = 0;
    }
    return self;
}
@end

@implementation IGSTrainingSnapshot
- (instancetype)init {
    if ((self = [super init])) {
        _sceneName = @"";
    }
    return self;
}
@end

@implementation IGSEvalResult
@end

@implementation IGSSceneBounds
@end

@implementation IGSMeshExportConfig
- (instancetype)init {
    if ((self = [super init])) {
        _resolution = 192;
        _maxViews = 48;
        _targetFaces = 40000;
        _bakeTexture = YES;
        _photoProject = YES;
        _photoViews = 32;
        _atlasRes = 2048;
    }
    return self;
}
@end

@implementation IGSPhotoDiagnostic
- (instancetype)init {
    if ((self = [super init])) {
        _imagePath = @"";
        _fileName = @"";
        _reason = @"";
        _exposureGain = 1.0f;
        _cameraIndex = -1;
    }
    return self;
}
@end

@implementation IGSExportResult
- (instancetype)init {
    if ((self = [super init])) {
        _outputPath = @"";
        _summary = @"";
    }
    return self;
}
@end

namespace {

NSString* const kStudioErrorDomain = @"it.plinth.splat";

void set_error(NSError* _Nullable * _Nullable err, NSInteger code, const std::string& msg) {
    if (!err) return;
    NSString* ns = [NSString stringWithUTF8String:msg.c_str()];
    if (!ns) ns = @"Unknown error";
    *err = [NSError errorWithDomain:kStudioErrorDomain
                               code:code
                           userInfo:@{NSLocalizedDescriptionKey: ns}];
}

std::string to_lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return s;
}

double process_rss_mb() {
    mach_task_basic_info_data_t info{};
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO,
                  reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS) {
        return static_cast<double>(info.resident_size) / (1024.0 * 1024.0);
    }
    return 0.0;
}

igs_metal::CameraParams to_metal_camera(const IgsCamera& cam) {
    igs_metal::CameraParams out{};
    std::memcpy(out.viewmatrix, cam.view, sizeof(cam.view));
    std::memcpy(out.campos, cam.campos, sizeof(cam.campos));
    out.tan_fovx = cam.tan_fovx;
    out.tan_fovy = cam.tan_fovy;
    return out;
}

std::array<float, 3> rotate_vec_by_mat3(const std::array<double, 9>& R, float x, float y, float z) {
    return {
        static_cast<float>(R[0] * x + R[1] * y + R[2] * z),
        static_cast<float>(R[3] * x + R[4] * y + R[5] * z),
        static_cast<float>(R[6] * x + R[7] * y + R[8] * z),
    };
}

std::array<double, 9> mat3_mul(const std::array<double, 9>& A, const std::array<double, 9>& B) {
    std::array<double, 9> C{};
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            C[r * 3 + c] = A[r * 3 + 0] * B[0 * 3 + c] +
                           A[r * 3 + 1] * B[1 * 3 + c] +
                           A[r * 3 + 2] * B[2 * 3 + c];
    return C;
}

std::array<double, 4> quat_mul(const std::array<double, 4>& a, const std::array<double, 4>& b) {
    return {
        a[0]*b[0] - a[1]*b[1] - a[2]*b[2] - a[3]*b[3],
        a[0]*b[1] + a[1]*b[0] + a[2]*b[3] - a[3]*b[2],
        a[0]*b[2] - a[1]*b[3] + a[2]*b[0] + a[3]*b[1],
        a[0]*b[3] + a[1]*b[2] - a[2]*b[1] + a[3]*b[0],
    };
}

std::array<double, 4> quat_from_mat3(const std::array<double, 9>& R) {
    const double tr = R[0] + R[4] + R[8];
    double w, x, y, z;
    if (tr > 0.0) {
        const double s = std::sqrt(tr + 1.0) * 2.0;
        w = 0.25 * s;
        x = (R[7] - R[5]) / s;
        y = (R[2] - R[6]) / s;
        z = (R[3] - R[1]) / s;
    } else if (R[0] > R[4] && R[0] > R[8]) {
        const double s = std::sqrt(1.0 + R[0] - R[4] - R[8]) * 2.0;
        w = (R[7] - R[5]) / s;
        x = 0.25 * s;
        y = (R[1] + R[3]) / s;
        z = (R[2] + R[6]) / s;
    } else if (R[4] > R[8]) {
        const double s = std::sqrt(1.0 + R[4] - R[0] - R[8]) * 2.0;
        w = (R[2] - R[6]) / s;
        x = (R[1] + R[3]) / s;
        y = 0.25 * s;
        z = (R[5] + R[7]) / s;
    } else {
        const double s = std::sqrt(1.0 + R[8] - R[0] - R[4]) * 2.0;
        w = (R[3] - R[1]) / s;
        x = (R[2] + R[6]) / s;
        y = (R[5] + R[7]) / s;
        z = 0.25 * s;
    }
    const double n = std::sqrt(w*w + x*x + y*y + z*z);
    if (n > 1e-12) { w /= n; x /= n; y /= n; z /= n; }
    return {w, x, y, z};
}

std::array<double, 9> mat3_from_axis_angle(NSInteger axis, double rad) {
    const double c = std::cos(rad), s = std::sin(rad);
    if (axis == 0) return {1, 0, 0,  0, c, -s,  0, s, c};
    if (axis == 1) return {c, 0, s,  0, 1, 0,  -s, 0, c};
    return {c, -s, 0,  s, c, 0,  0, 0, 1};
}

igs::CameraEntry transform_camera_entry(
    const igs::CameraEntry& e,
    const std::array<double, 9>& R,
    const std::array<double, 3>& t,
    double s) {
    igs::CameraEntry etx = e;
    const double px = e.position[0] * s;
    const double py = e.position[1] * s;
    const double pz = e.position[2] * s;
    etx.position[0] = R[0] * px + R[1] * py + R[2] * pz + t[0];
    etx.position[1] = R[3] * px + R[4] * py + R[5] * pz + t[1];
    etx.position[2] = R[6] * px + R[7] * py + R[8] * pz + t[2];
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            etx.rotation[r * 3 + c] =
                R[r * 3 + 0] * e.rotation[0 * 3 + c] +
                R[r * 3 + 1] * e.rotation[1 * 3 + c] +
                R[r * 3 + 2] * e.rotation[2 * 3 + c];
        }
    }
    return etx;
}

// Evaluates exact real SH basis functions matching metal/shaders/preprocess.metal.
void eval_sh_band_basis(int band, double x, double y, double z, double* out) {
    if (band == 1) {
        constexpr double c1 = 0.4886025119029199;
        out[0] = -c1 * y;
        out[1] =  c1 * z;
        out[2] = -c1 * x;
    } else if (band == 2) {
        const double xx = x * x, yy = y * y, zz = z * z;
        out[0] =  1.0925484305920792 * x * y;
        out[1] = -1.0925484305920792 * y * z;
        out[2] =  0.31539156525252005 * (2.0 * zz - xx - yy);
        out[3] = -1.0925484305920792 * x * z;
        out[4] =  0.5462742152960396 * (xx - yy);
    } else {
        const double xx = x * x, yy = y * y, zz = z * z;
        out[0] = -0.5900435899266435 * y * (3.0 * xx - yy);
        out[1] =  2.890611442640554 * x * y * z;
        out[2] = -0.4570457994644658 * y * (4.0 * zz - xx - yy);
        out[3] =  0.3731763325901154 * z * (2.0 * zz - 3.0 * xx - 3.0 * yy);
        out[4] = -0.4570457994644658 * x * (4.0 * zz - xx - yy);
        out[5] =  1.445305721320277 * z * (xx - yy);
        out[6] = -0.5900435899266435 * x * (xx - 3.0 * yy);
    }
}

// Computes exact orthogonal band rotation matrices M[band] such that c' = M * c
// satisfies sum c'_m Y_m(R d) == sum c_m Y_m(d) identically for all unit directions d.
void build_sh_rotation_band(int band, const std::array<double, 9>& R, double M[49]) {
    const int dim = 2 * band + 1;
    constexpr int N = 32;
    constexpr double kGolden = 2.39996322972865332;
    double A[7 * 7] = {};
    double B[7 * 7] = {};

    for (int k = 0; k < N; ++k) {
        const double z = 1.0 - 2.0 * (double(k) + 0.5) / double(N);
        const double r = std::sqrt(std::max(0.0, 1.0 - z * z));
        const double theta = kGolden * double(k);
        const double x = r * std::cos(theta);
        const double y = r * std::sin(theta);
        const double rx = R[0] * x + R[1] * y + R[2] * z;
        const double ry = R[3] * x + R[4] * y + R[5] * z;
        const double rz = R[6] * x + R[7] * y + R[8] * z;
        double y0[7] = {}, y1[7] = {};
        eval_sh_band_basis(band, x, y, z, y0);
        eval_sh_band_basis(band, rx, ry, rz, y1);
        for (int i = 0; i < dim; ++i) {
            for (int j = 0; j < dim; ++j) {
                A[i * dim + j] += y0[i] * y0[j];
                B[i * dim + j] += y0[i] * y1[j];
            }
        }
    }

    // Solve A * X = B via Gaussian elimination with partial pivoting (X = M^T).
    double aug[7][14] = {};
    for (int i = 0; i < dim; ++i) {
        for (int j = 0; j < dim; ++j) {
            aug[i][j] = A[i * dim + j];
            aug[i][dim + j] = B[i * dim + j];
        }
    }
    for (int col = 0; col < dim; ++col) {
        int piv = col;
        double best = std::fabs(aug[col][col]);
        for (int row = col + 1; row < dim; ++row) {
            if (std::fabs(aug[row][col]) > best) {
                best = std::fabs(aug[row][col]);
                piv = row;
            }
        }
        if (piv != col) {
            for (int j = 0; j < 2 * dim; ++j) std::swap(aug[col][j], aug[piv][j]);
        }
        const double d = aug[col][col];
        if (std::fabs(d) < 1e-12) continue;
        for (int j = col; j < 2 * dim; ++j) aug[col][j] /= d;
        for (int row = 0; row < dim; ++row) {
            if (row == col) continue;
            const double f = aug[row][col];
            for (int j = col; j < 2 * dim; ++j) aug[row][j] -= f * aug[col][j];
        }
    }
    // M = X^T -> M[m * dim + n] = X[n][m] = aug[n][dim + m].
    for (int m = 0; m < dim; ++m) {
        for (int n = 0; n < dim; ++n) {
            M[m * dim + n] = aug[n][dim + m];
        }
    }
}

bool is_identity_rot(const std::array<double, 9>& R) {
    return std::fabs(R[0] - 1.0) < 1e-7 && std::fabs(R[4] - 1.0) < 1e-7 && std::fabs(R[8] - 1.0) < 1e-7 &&
           std::fabs(R[1]) < 1e-7 && std::fabs(R[2]) < 1e-7 && std::fabs(R[3]) < 1e-7 &&
           std::fabs(R[5]) < 1e-7 && std::fabs(R[6]) < 1e-7 && std::fabs(R[7]) < 1e-7;
}

std::array<double, 9> compute_auto_level_rot(
    const std::vector<float>& xyz,
    const std::vector<uint8_t>& alive,
    const std::vector<igs::CameraEntry>& cams) {
    double mean[3] = {0, 0, 0};
    size_t cnt = 0;
    const size_t P = alive.size();
    const size_t step = std::max<size_t>(1, P / 25000);
    for (size_t i = 0; i < P; i += step) {
        if (!alive[i]) continue;
        mean[0] += xyz[3 * i + 0];
        mean[1] += xyz[3 * i + 1];
        mean[2] += xyz[3 * i + 2];
        ++cnt;
    }
    if (cnt < 3) return {1, 0, 0,  0, 1, 0,  0, 0, 1};
    mean[0] /= cnt; mean[1] /= cnt; mean[2] /= cnt;

    double A[3][3] = {};
    for (size_t i = 0; i < P; i += step) {
        if (!alive[i]) continue;
        const double x = xyz[3 * i + 0] - mean[0];
        const double y = xyz[3 * i + 1] - mean[1];
        const double z = xyz[3 * i + 2] - mean[2];
        A[0][0] += x*x; A[0][1] += x*y; A[0][2] += x*z;
        A[1][1] += y*y; A[1][2] += y*z; A[2][2] += z*z;
    }
    A[1][0] = A[0][1]; A[2][0] = A[0][2]; A[2][1] = A[1][2];
    double V[3][3] = {{1,0,0}, {0,1,0}, {0,0,1}};
    for (int it = 0; it < 24; ++it) {
        int p = 0, q = 1;
        double mx = std::fabs(A[0][1]);
        if (std::fabs(A[0][2]) > mx) { mx = std::fabs(A[0][2]); p = 0; q = 2; }
        if (std::fabs(A[1][2]) > mx) { mx = std::fabs(A[1][2]); p = 1; q = 2; }
        if (mx < 1e-12) break;
        const double tau = (A[q][q] - A[p][p]) / (2.0 * A[p][q]);
        const double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                      : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
        const double c = 1.0 / std::sqrt(1.0 + t * t), s = t * c;
        const double app = A[p][p], aqq = A[q][q], apq = A[p][q];
        A[p][p] = app - t * apq; A[q][q] = aqq + t * apq; A[p][q] = A[q][p] = 0.0;
        for (int k = 0; k < 3; ++k) if (k != p && k != q) {
            const double akp = A[k][p], akq = A[k][q];
            A[k][p] = A[p][k] = c * akp - s * akq;
            A[k][q] = A[q][k] = s * akp + c * akq;
        }
        for (int k = 0; k < 3; ++k) {
            const double vkp = V[k][p], vkq = V[k][q];
            V[k][p] = c * vkp - s * vkq;
            V[k][q] = s * vkp + c * vkq;
        }
    }
    int min_i = 0;
    if (A[1][1] < A[min_i][min_i]) min_i = 1;
    if (A[2][2] < A[min_i][min_i]) min_i = 2;
    std::array<double, 3> n = {V[0][min_i], V[1][min_i], V[2][min_i]};
    const double nlen = std::sqrt(n[0]*n[0] + n[1]*n[1] + n[2]*n[2]);
    if (nlen < 1e-12) return {1, 0, 0,  0, 1, 0,  0, 0, 1};
    n[0] /= nlen; n[1] /= nlen; n[2] /= nlen;

    // Align sign with camera centroid side (or mean camera up).
    if (!cams.empty()) {
        double cmean[3] = {0, 0, 0};
        for (const auto& cm : cams) {
            cmean[0] += cm.position[0];
            cmean[1] += cm.position[1];
            cmean[2] += cm.position[2];
        }
        cmean[0] /= cams.size(); cmean[1] /= cams.size(); cmean[2] /= cams.size();
        const double side = (cmean[0] - mean[0]) * n[0] +
                            (cmean[1] - mean[1]) * n[1] +
                            (cmean[2] - mean[2]) * n[2];
        if (side > 0.0) { n[0] = -n[0]; n[1] = -n[1]; n[2] = -n[2]; }  // COLMAP +Y is down
    } else if (n[1] < 0.0) {
        n[0] = -n[0]; n[1] = -n[1]; n[2] = -n[2];
    }

    // Minimal rotation mapping n -> (0, 1, 0)
    const double target[3] = {0.0, 1.0, 0.0};
    const double vx = n[1] * target[2] - n[2] * target[1];
    const double vy = n[2] * target[0] - n[0] * target[2];
    const double vz = n[0] * target[1] - n[1] * target[0];
    const double c = n[0] * target[0] + n[1] * target[1] + n[2] * target[2];
    if (c > 0.999999) return {1, 0, 0,  0, 1, 0,  0, 0, 1};
    if (c < -0.999999) return {1, 0, 0,  0, -1, 0,  0, 0, -1};
    const double k = 1.0 / (1.0 + c);
    return {
        1.0 + k * (-vz*vz - vy*vy),  k * vx*vy - vz,              k * vx*vz + vy,
        k * vx*vy + vz,              1.0 + k * (-vz*vz - vx*vx),  k * vy*vz - vx,
        k * vx*vz - vy,              k * vy*vz + vx,              1.0 + k * (-vy*vy - vx*vx),
    };
}

void write_png_bgra(const std::string& path, const std::vector<uint8_t>& bgra, uint32_t w, uint32_t h) {
    const auto parent = fs::path(path).parent_path();
    if (!parent.empty()) fs::create_directories(parent);
    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    CGContextRef ctx = CGBitmapContextCreate(
        const_cast<uint8_t*>(bgra.data()), w, h, 8, size_t(w) * 4u, cs,
        static_cast<uint32_t>(kCGImageAlphaPremultipliedFirst) | static_cast<uint32_t>(kCGBitmapByteOrder32Little));
    CGColorSpaceRelease(cs);
    if (!ctx) throw std::runtime_error("Failed to create CGContext for PNG");
    CGImageRef img = CGBitmapContextCreateImage(ctx);
    CGContextRelease(ctx);
    if (!img) throw std::runtime_error("Failed to create CGImage for PNG");
    CFURLRef url = (__bridge CFURLRef)[NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
    CGImageDestinationRef dst = CGImageDestinationCreateWithURL(
        url, (__bridge CFStringRef)UTTypePNG.identifier, 1, nullptr);
    if (!dst) {
        CGImageRelease(img);
        throw std::runtime_error("Failed to open PNG destination: " + path);
    }
    CGImageDestinationAddImage(dst, img, nullptr);
    const bool ok = CGImageDestinationFinalize(dst);
    CFRelease(dst);
    CGImageRelease(img);
    if (!ok) throw std::runtime_error("Failed to write PNG: " + path);
}

void write_ply_file(const std::string& path, const igs_metal::ExportGaussianData& d) {
    const uint32_t P = d.count;
    const auto parent = fs::path(path).parent_path();
    if (!parent.empty()) fs::create_directories(parent);
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Failed to open PLY for writing: " + path);

    f << "ply\n"
      << "format binary_little_endian 1.0\n"
      << "element vertex " << P << "\n"
      << "property float x\nproperty float y\nproperty float z\n"
      << "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n";
    for (int i = 0; i < IGS_SH_REST_VALUES; ++i) f << "property float f_rest_" << i << "\n";
    f << "property float opacity\n"
      << "property float scale_0\nproperty float scale_1\nproperty float scale_2\n"
      << "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
      << "end_header\n";

    const float zeros[IGS_SH_REST_VALUES] = {};
    for (uint32_t i = 0; i < P; ++i) {
        f.write(reinterpret_cast<const char*>(d.means3D + 3u * i), 3u * sizeof(float));
        f.write(reinterpret_cast<const char*>(d.sh_dc + 3u * i), 3u * sizeof(float));
        f.write(reinterpret_cast<const char*>(d.sh_rest_f ? (d.sh_rest_f + size_t(IGS_SH_REST_VALUES) * i) : zeros),
                IGS_SH_REST_VALUES * sizeof(float));
        f.write(reinterpret_cast<const char*>(d.opacities + i), sizeof(float));
        f.write(reinterpret_cast<const char*>(d.scales_raw + 3u * i), 3u * sizeof(float));
        f.write(reinterpret_cast<const char*>(d.rotations + 4u * i), 4u * sizeof(float));
    }
    if (!f) throw std::runtime_error("Failed while writing PLY: " + path);
}

bool is_image_ext(const std::string& ext) {
    return ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".webp" ||
           ext == ".tif" || ext == ".tiff" || ext == ".heic" || ext == ".heif";
}

bool tool_available(const char* name) {
    const std::string s(name);
    const std::string cands[] = {
        "/opt/homebrew/bin/" + s,
        "/usr/local/bin/" + s,
        "/usr/bin/" + s,
    };
    for (const auto& c : cands) {
        if (access(c.c_str(), X_OK) == 0) return true;
    }
    const char* path_env = std::getenv("PATH");
    if (!path_env) return false;
    std::stringstream ss(path_env);
    std::string dir;
    while (std::getline(ss, dir, ':')) {
        if (dir.empty()) continue;
        std::string full = dir + "/" + s;
        if (access(full.c_str(), X_OK) == 0) return true;
    }
    return false;
}

void collect_preview_images(const fs::path& dir, std::vector<std::string>& out, size_t max_count = 512) {
    if (!fs::is_directory(dir) || out.size() >= max_count) return;
    std::vector<fs::path> imgs;
    for (const auto& e : fs::directory_iterator(dir)) {
        if (!e.is_regular_file()) continue;
        const std::string fname = e.path().filename().string();
        if (!fname.empty() && fname[0] == '.') continue;
        if (igs_metal::is_plinth_sidecar_depth_file(fname)) continue;
        const std::string ext = to_lower(e.path().extension().string());
        if (is_image_ext(ext)) {
            imgs.push_back(e.path());
        }
    }
    std::sort(imgs.begin(), imgs.end());
    if (imgs.empty()) return;
    const size_t want = std::min(imgs.size(), max_count - out.size());
    for (size_t i = 0; i < want; ++i) {
        const size_t idx = (want == 1) ? 0 : (i * (imgs.size() - 1)) / (want - 1);
        out.push_back(imgs[idx].string());
    }
}

size_t count_images_in(const fs::path& dir) {
    if (!fs::is_directory(dir)) return 0;
    size_t n = 0;
    for (const auto& e : fs::directory_iterator(dir)) {
        if (!e.is_regular_file()) continue;
        const std::string fname = e.path().filename().string();
        if (!fname.empty() && fname[0] == '.') continue;
        if (igs_metal::is_plinth_sidecar_depth_file(fname)) continue;
        const std::string ext = to_lower(e.path().extension().string());
        if (is_image_ext(ext)) {
            ++n;
        }
    }
    return n;
}

bool is_video_ext(const std::string& ext) {
    return ext == ".mov" || ext == ".mp4" || ext == ".m4v" || ext == ".mkv" || ext == ".avi";
}

struct EditSnapshot {
    std::vector<uint8_t> alive;
    std::array<double, 9> rot{1, 0, 0,  0, 1, 0,  0, 0, 1};
    std::array<double, 3> trans{0, 0, 0};
    float scale = 1.0f;
};

struct StudioEditState {
    bool has_base = false;
    uint32_t base_count = 0;
    uint32_t sh_degree = 0;
    float compact_box_mult = 0.25f;
    bool is_2dgs = false;
    std::string model_tag;
    std::string source_path;
    std::vector<float> base_xyz;
    std::vector<float> base_scale;
    std::vector<float> base_rot;
    std::vector<float> base_op;
    std::vector<float> base_op_lin;
    std::vector<float> base_dc;
    std::vector<float> base_rest_f;

    EditSnapshot cur;
    std::vector<EditSnapshot> undo_stack;
    std::vector<EditSnapshot> redo_stack;
    std::vector<float> cur_xyz;
    std::array<float, 3> bmin{-1, -1, -1};
    std::array<float, 3> bmax{1, 1, 1};

    void clear() { *this = StudioEditState{}; }

    void push_undo() {
        if (!has_base) return;
        undo_stack.push_back(cur);
        if (undo_stack.size() > 10) undo_stack.erase(undo_stack.begin());
        redo_stack.clear();
    }

    size_t alive_count() const {
        size_t n = 0;
        for (uint8_t a : cur.alive) n += a;
        return n;
    }

    void recompute_bounds() {
        cur_xyz.resize(size_t(base_count) * 3u);
        float mn[3] = {1e30f, 1e30f, 1e30f};
        float mx[3] = {-1e30f, -1e30f, -1e30f};
        size_t n = 0;
        for (uint32_t i = 0; i < base_count; ++i) {
            const float sx = base_xyz[3 * i + 0] * cur.scale;
            const float sy = base_xyz[3 * i + 1] * cur.scale;
            const float sz = base_xyz[3 * i + 2] * cur.scale;
            const auto r = rotate_vec_by_mat3(cur.rot, sx, sy, sz);
            const float tx = r[0] + static_cast<float>(cur.trans[0]);
            const float ty = r[1] + static_cast<float>(cur.trans[1]);
            const float tz = r[2] + static_cast<float>(cur.trans[2]);
            cur_xyz[3 * i + 0] = tx;
            cur_xyz[3 * i + 1] = ty;
            cur_xyz[3 * i + 2] = tz;
            if (cur.alive[i]) {
                mn[0] = std::min(mn[0], tx); mx[0] = std::max(mx[0], tx);
                mn[1] = std::min(mn[1], ty); mx[1] = std::max(mx[1], ty);
                mn[2] = std::min(mn[2], tz); mx[2] = std::max(mx[2], tz);
                ++n;
            }
        }
        if (n == 0) {
            bmin = {-1, -1, -1};
            bmax = {1, 1, 1};
        } else {
            bmin = {mn[0], mn[1], mn[2]};
            bmax = {mx[0], mx[1], mx[2]};
        }
    }

    void build_transformed(igs_metal::OwnedGaussianData& out) const {
        out = igs_metal::OwnedGaussianData{};
        out.sh_degree = sh_degree;
        out.model = model_tag;
        const size_t alive_n = alive_count();
        out.count = static_cast<uint32_t>(alive_n);
        if (alive_n == 0) return;

        out.means3D.reserve(alive_n * 3u);
        out.scales_raw.reserve(alive_n * 3u);
        out.rotations.reserve(alive_n * 4u);
        out.opacities.reserve(alive_n);
        out.sh_dc.reserve(alive_n * 3u);
        const bool has_rest = !base_rest_f.empty() && sh_degree > 0;
        if (has_rest) out.sh_rest_f.reserve(alive_n * IGS_SH_REST_VALUES);
        const bool has_opl = !base_op_lin.empty();
        if (has_opl) out.opacity_linear.reserve(alive_n);

        const float log_s = std::log(std::max(cur.scale, 1e-6f));
        const auto qr = quat_from_mat3(cur.rot);
        const bool rot_sh = has_rest && !is_identity_rot(cur.rot);
        double shM1[49] = {}, shM2[49] = {}, shM3[49] = {};
        if (rot_sh) {
            build_sh_rotation_band(1, cur.rot, shM1);
            if (sh_degree >= 2) build_sh_rotation_band(2, cur.rot, shM2);
            if (sh_degree >= 3) build_sh_rotation_band(3, cur.rot, shM3);
        }

        for (uint32_t i = 0; i < base_count; ++i) {
            if (!cur.alive[i]) continue;
            const float sx = base_xyz[3 * i + 0] * cur.scale;
            const float sy = base_xyz[3 * i + 1] * cur.scale;
            const float sz = base_xyz[3 * i + 2] * cur.scale;
            const auto p = rotate_vec_by_mat3(cur.rot, sx, sy, sz);
            out.means3D.push_back(p[0] + static_cast<float>(cur.trans[0]));
            out.means3D.push_back(p[1] + static_cast<float>(cur.trans[1]));
            out.means3D.push_back(p[2] + static_cast<float>(cur.trans[2]));

            out.scales_raw.push_back(base_scale[3 * i + 0] + log_s);
            out.scales_raw.push_back(base_scale[3 * i + 1] + log_s);
            out.scales_raw.push_back(is_2dgs ? base_scale[3 * i + 2] : (base_scale[3 * i + 2] + log_s));

            const std::array<double, 4> qb = {
                base_rot[4 * i + 0], base_rot[4 * i + 1], base_rot[4 * i + 2], base_rot[4 * i + 3]
            };
            const auto qo = quat_mul(qr, qb);
            out.rotations.push_back(static_cast<float>(qo[0]));
            out.rotations.push_back(static_cast<float>(qo[1]));
            out.rotations.push_back(static_cast<float>(qo[2]));
            out.rotations.push_back(static_cast<float>(qo[3]));

            out.opacities.push_back(base_op[i]);
            if (has_opl) out.opacity_linear.push_back(base_op_lin[i]);
            out.sh_dc.push_back(base_dc[3 * i + 0]);
            out.sh_dc.push_back(base_dc[3 * i + 1]);
            out.sh_dc.push_back(base_dc[3 * i + 2]);
            if (has_rest) {
                const float* rp = base_rest_f.data() + size_t(i) * IGS_SH_REST_VALUES;
                if (!rot_sh) {
                    out.sh_rest_f.insert(out.sh_rest_f.end(), rp, rp + IGS_SH_REST_VALUES);
                } else {
                    float rot_buf[IGS_SH_REST_VALUES] = {};
                    for (int ch = 0; ch < 3; ++ch) {
                        const float* src = rp + ch * IGS_SH_REST_COEFFS;
                        float* dst = rot_buf + ch * IGS_SH_REST_COEFFS;
                        // L=1 (indices 0..2)
                        for (int m = 0; m < 3; ++m) {
                            double acc = 0.0;
                            for (int n = 0; n < 3; ++n) acc += shM1[m * 3 + n] * double(src[n]);
                            dst[m] = static_cast<float>(acc);
                        }
                        // L=2 (indices 3..7)
                        if (sh_degree >= 2) {
                            for (int m = 0; m < 5; ++m) {
                                double acc = 0.0;
                                for (int n = 0; n < 5; ++n) acc += shM2[m * 5 + n] * double(src[3 + n]);
                                dst[3 + m] = static_cast<float>(acc);
                            }
                        }
                        // L=3 (indices 8..14)
                        if (sh_degree >= 3) {
                            for (int m = 0; m < 7; ++m) {
                                double acc = 0.0;
                                for (int n = 0; n < 7; ++n) acc += shM3[m * 7 + n] * double(src[8 + n]);
                                dst[8 + m] = static_cast<float>(acc);
                            }
                        }
                    }
                    out.sh_rest_f.insert(out.sh_rest_f.end(), rot_buf, rot_buf + IGS_SH_REST_VALUES);
                }
            }
        }
    }

    void init_from_owned(const igs_metal::OwnedGaussianData& d, float cbm, const std::string& src) {
        clear();
        has_base = true;
        base_count = d.count;
        sh_degree = d.sh_degree;
        compact_box_mult = cbm;
        is_2dgs = (d.model == "2dgs");
        model_tag = d.model;
        source_path = src;
        base_xyz = d.means3D;
        base_scale = d.scales_raw;
        base_rot = d.rotations;
        base_op = d.opacities;
        base_op_lin = d.opacity_linear;
        base_dc = d.sh_dc;
        base_rest_f = d.sh_rest_f;
        cur.alive.assign(d.count, 1u);
        cur.rot = {1, 0, 0,  0, 1, 0,  0, 0, 1};
        cur.trans = {0, 0, 0};
        cur.scale = 1.0f;
        recompute_bounds();
    }
};

std::string find_metallib_path(NSString* explicitPath) {
    if (explicitPath && explicitPath.length > 0) {
        std::string p = [explicitPath UTF8String];
        if (fs::is_regular_file(p)) return p;
    }
    NSString* execDir = [[NSBundle mainBundle].executablePath stringByDeletingLastPathComponent];
    if (execDir) {
        fs::path cand = fs::path([execDir UTF8String]) / "instantgs_metal.metallib";
        if (fs::is_regular_file(cand)) return cand.string();
    }
    NSString* resDir = [NSBundle mainBundle].resourcePath;
    if (resDir) {
        fs::path cand = fs::path([resDir UTF8String]) / "instantgs_metal.metallib";
        if (fs::is_regular_file(cand)) return cand.string();
    }
    return "";
}

struct CompactRestoreGuard {
    igs_metal::MetalRasterizer& rast;
    bool restore = false;
    explicit CompactRestoreGuard(igs_metal::MetalRasterizer& r) : rast(r), restore(r.is_compact_fp16()) {
        if (restore) rast.disable_compact_fp16();
    }
    ~CompactRestoreGuard() {
        if (restore && !rast.is_compact_fp16()) rast.enable_compact_fp16();
    }
};

igs_metal::OwnedGaussianData read_rasterizer_owned(igs_metal::MetalRasterizer& rast, bool is_2dgs) {
    igs_metal::OwnedGaussianData out;
    const uint32_t P = rast.gaussian_count();
    out.count = P;
    out.sh_degree = rast.sh_degree();
    out.model = is_2dgs ? "2dgs" : (rast.filter_2d_var() > 0.0f ? "antialiased" : "");
    if (P == 0) return out;

    const float* m = rast.means3D_buf().data_as<float>();
    const float* sc = rast.scales_raw_buf().data_as<float>();
    const float* r = rast.rotations_buf().data_as<float>();
    const float* op = rast.opacities_buf().data_as<float>();
    const float* dc = rast.sh_dc_buf().data_as<float>();
    out.means3D.assign(m, m + size_t(P) * 3u);
    out.rotations.assign(r, r + size_t(P) * 4u);
    out.sh_dc.assign(dc, dc + size_t(P) * 3u);
    out.scales_raw.resize(size_t(P) * 3u);
    out.opacities.resize(size_t(P));

    const bool has_f3d = rast.has_filter_3d() && rast.filter_3d_var_buf().valid();
    const float* f3d = has_f3d ? rast.filter_3d_var_buf().data_as<float>() : nullptr;
    for (uint32_t i = 0; i < P; ++i) {
        const float s3d_sq = has_f3d ? std::max(f3d[i], 0.0f) : 0.0f;
        float c3d = 1.0f;
        const uint32_t n_axes = is_2dgs ? 2u : 3u;
        for (uint32_t k = 0; k < n_axes; ++k) {
            const float sr = std::exp(sc[3u * i + k]);
            if (has_f3d && s3d_sq > 0.0f) {
                const float se = std::sqrt(sr * sr + s3d_sq);
                out.scales_raw[3u * i + k] = std::log(std::max(se, 1.0e-12f));
                c3d *= (sr / se);
            } else {
                out.scales_raw[3u * i + k] = sc[3u * i + k];
            }
        }
        if (is_2dgs) {
            out.scales_raw[3u * i + 2u] = std::min(
                -12.0f, std::min(out.scales_raw[3u * i + 0u], out.scales_raw[3u * i + 1u]) - 6.0f);
        }
        if (has_f3d) {
            const float sig = 1.0f / (1.0f + std::exp(-op[i]));
            const float sig_b = std::clamp(sig * c3d, 1.0e-6f, 1.0f - 1.0e-6f);
            out.opacities[i] = std::log(sig_b / (1.0f - sig_b));
        } else {
            out.opacities[i] = op[i];
        }
    }
    if (out.sh_degree > 0 && rast.sh_rest_is_float() && rast.sh_rest_f_buf().valid()) {
        const float* rf = rast.sh_rest_f_buf().data_as<float>();
        out.sh_rest_f.assign(rf, rf + size_t(P) * IGS_SH_REST_VALUES);
    }
    return out;
}

igs_metal::ExportGaussianData make_export_view(const igs_metal::OwnedGaussianData& d) {
    igs_metal::ExportGaussianData ex{};
    ex.count = d.count;
    ex.sh_degree = d.sh_degree;
    ex.means3D = d.means3D.data();
    ex.scales_raw = d.scales_raw.data();
    ex.rotations = d.rotations.data();
    ex.opacities = d.opacities.data();
    ex.sh_dc = d.sh_dc.data();
    ex.sh_rest_f = d.sh_rest_f.empty() ? nullptr : d.sh_rest_f.data();
    ex.opacity_linear = d.opacity_linear.empty() ? nullptr : d.opacity_linear.data();
    ex.model = d.model;
    return ex;
}

void populate_arquickscan_probe(
    const fs::path& manifest_path,
    const fs::path& base_dir,
    IGSProbeResult* res,
    std::vector<std::string>& previews) {
    res.kind = @"PlinthQuickScan";
    res.hasSensorDepth = YES;
    res.hasMetricDepth = YES;
    res.hasGravity = YES;
    res.hasMasks = fs::is_directory(base_dir / "masks");
    res.hasSparsePoints = NO;
    NSData* data = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:manifest_path.c_str()]];
    if (data) {
        id obj = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
        if ([obj isKindOfClass:[NSDictionary class]]) {
            id frames = ((NSDictionary*)obj)[@"frames"];
            if ([frames isKindOfClass:[NSArray class]]) {
                NSArray* arr = (NSArray*)frames;
                res.viewCount = static_cast<NSInteger>(arr.count);
                const size_t want = std::min<size_t>(arr.count, 512);
                for (size_t i = 0; i < want; ++i) {
                    const size_t idx = (want == 1) ? 0 : (i * (arr.count - 1)) / (want - 1);
                    id f = arr[idx];
                    if (![f isKindOfClass:[NSDictionary class]]) continue;
                    id fn = ((NSDictionary*)f)[@"imageFilename"];
                    if (![fn isKindOfClass:[NSString class]]) continue;
                    fs::path ip = base_dir / [(NSString*)fn UTF8String];
                    if (fs::is_regular_file(ip)) previews.push_back(ip.string());
                }
            }
        }
    }
    res.detailSummary = [NSString stringWithFormat:@"Plinth AR Quick Scan · %ld views + LiDAR depth + gravity", (long)res.viewCount];
}

void enrich_probe_with_heic_meta(
    const fs::path& root_dir,
    const std::vector<std::string>& previews,
    IGSProbeResult* res) {
    if (fs::is_regular_file(root_dir / "gravity.json")) {
        res.hasGravity = YES;
    }
    bool saw_heic = false;
    bool saw_depth = false;
    bool saw_metric = false;
    bool saw_gravity = res.hasGravity;
    const size_t n_check = std::min<size_t>(previews.size(), 4);
    for (size_t i = 0; i < n_check; ++i) {
        const std::string ext = to_lower(fs::path(previews[i]).extension().string());
        if (ext == ".heic" || ext == ".heif") saw_heic = true;
        const auto m = igs_metal::probe_heic_capture(previews[i]);
        if (m.has_depth) {
            saw_depth = true;
            if (m.depth_is_metric) saw_metric = true;
        }
        if (m.has_gravity) saw_gravity = true;
    }
    if (saw_depth) {
        res.hasSensorDepth = YES;
        if (saw_metric) res.hasMetricDepth = YES;
    }
    if (saw_gravity) res.hasGravity = YES;
    if (saw_heic && (saw_depth || saw_gravity)) {
        NSMutableArray<NSString*>* tags = [NSMutableArray array];
        if (saw_depth) [tags addObject:(saw_metric ? @"LiDAR depth" : @"depth")];
        if (saw_gravity) [tags addObject:@"gravity"];
        res.detailSummary = [NSString stringWithFormat:@"Plinth HEIC capture · %ld photos + %@",
                             (long)res.viewCount,
                             [tags componentsJoinedByString:@" + "]];
    } else if (res.hasGravity && !res.detailSummary.length) {
        res.detailSummary = [NSString stringWithFormat:@"%@ · %ld views + gravity", res.kind, (long)res.viewCount];
    } else if (res.hasGravity && ![res.detailSummary containsString:@"gravity"]) {
        res.detailSummary = [res.detailSummary stringByAppendingString:@" + gravity"];
    }
}

void populate_transforms_probe(
    const fs::path& tf_path,
    const fs::path& base_dir,
    IGSProbeResult* res,
    std::vector<std::string>& previews) {
    res.kind = @"Nerfstudio";
    res.hasMasks = fs::is_directory(base_dir / "masks");
    res.hasSensorDepth = fs::is_directory(base_dir / "depths") || fs::is_directory(base_dir / "depth");
    res.hasSparsePoints = fs::is_regular_file(base_dir / "points3D.ply");
    NSData* data = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:tf_path.c_str()]];
    if (data) {
        id obj = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
        if ([obj isKindOfClass:[NSDictionary class]]) {
            id frames = ((NSDictionary*)obj)[@"frames"];
            if ([frames isKindOfClass:[NSArray class]]) {
                NSArray* arr = (NSArray*)frames;
                res.viewCount = static_cast<NSInteger>(arr.count);
                if (!res.hasMasks) {
                    for (id item in arr) {
                        if (![item isKindOfClass:[NSDictionary class]]) continue;
                        id mp = ((NSDictionary*)item)[@"mask_path"];
                        if ([mp isKindOfClass:[NSString class]] && [(NSString*)mp length] > 0) {
                            res.hasMasks = YES;
                            break;
                        }
                    }
                }
                const size_t want = std::min<size_t>(arr.count, 512);
                for (size_t i = 0; i < want; ++i) {
                    const size_t idx = (want == 1) ? 0 : (i * (arr.count - 1)) / (want - 1);
                    id f = arr[idx];
                    if (![f isKindOfClass:[NSDictionary class]]) continue;
                    id fp = ((NSDictionary*)f)[@"file_path"];
                    if (![fp isKindOfClass:[NSString class]]) continue;
                    fs::path ip = base_dir / [(NSString*)fp UTF8String];
                    if (!fs::is_regular_file(ip)) {
                        for (const char* ext : {".jpg", ".jpeg", ".png"}) {
                            fs::path cand = ip;
                            cand.replace_extension(ext);
                            if (fs::is_regular_file(cand)) { ip = cand; break; }
                        }
                    }
                    if (fs::is_regular_file(ip)) previews.push_back(ip.string());
                    if (!res.hasSensorDepth && ((NSDictionary*)f)[@"depth_file_path"] != nil) {
                        res.hasSensorDepth = YES;
                    }
                }
            }
        }
    }
    res.detailSummary = [NSString stringWithFormat:@"transforms.json dataset · %ld views", (long)res.viewCount];
}

// ---- Wave 24: COLMAP sparse diagnostics & lightweight 3D preview helpers ----

static void build_studio_frustum(OverlayVertex* out, const igs::CameraEntry& camera) {
    OverlayVertex corners[5]{};
    const double fx = std::max(1.0, camera.fx);
    const double fy = std::max(1.0, camera.fy);
    for (int i = 0; i < 5; ++i) {
        const double x = (i == 1 || i == 2 ? 1.0 : -1.0) * camera.width / (2.0 * fx);
        const double y = (i >= 2 ? 1.0 : -1.0) * camera.height / (2.0 * fy);
        corners[i].x = static_cast<float>(camera.position[0]);
        corners[i].y = static_cast<float>(camera.position[1]);
        corners[i].z = static_cast<float>(camera.position[2]);
        if (i != 4) {
            const double* r0 = camera.rotation.data();
            const double* r1 = camera.rotation.data() + 3;
            const double* r2 = camera.rotation.data() + 6;
            corners[i].r = static_cast<float>(r0[0] * x + r0[1] * y + r0[2]);
            corners[i].g = static_cast<float>(r1[0] * x + r1[1] * y + r1[2]);
            corners[i].b = static_cast<float>(r2[0] * x + r2[1] * y + r2[2]);
        }
    }
    for (int i = 0; i < 4; ++i) {
        *out++ = corners[4];
        *out++ = corners[i];
        *out++ = corners[i];
        *out++ = corners[(i + 1) % 4];
    }
}

static bool find_sparse_dir_studio(const fs::path& root, fs::path& out_dir, bool& out_binary) {
    for (const fs::path& cand : {root / "sparse" / "0", root / "sparse", root}) {
        if (fs::is_regular_file(cand / "images.bin") && fs::is_regular_file(cand / "cameras.bin")) {
            out_dir = cand; out_binary = true; return true;
        }
        if (fs::is_regular_file(cand / "images.txt") && fs::is_regular_file(cand / "cameras.txt")) {
            out_dir = cand; out_binary = false; return true;
        }
    }
    return false;
}

static std::array<double, 9> qvec_to_rotmat_studio(const double q[4]) {
    const double w = q[0], x = q[1], y = q[2], z = q[3];
    return {
        1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z),       2.0 * (x * z + w * y),
        2.0 * (x * y + w * z),       1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x),
        2.0 * (x * z - w * y),       2.0 * (y * z + w * x),       1.0 - 2.0 * (x * x + y * y),
    };
}

struct SparseCamSpec {
    uint32_t width = 1280;
    uint32_t height = 720;
    double fx = 1000.0;
    double fy = 1000.0;
};

static bool read_colmap_cameras_studio(const fs::path& sparse_dir, bool is_bin,
                                       std::unordered_map<uint32_t, SparseCamSpec>& out) {
    out.clear();
    if (is_bin) {
        std::ifstream f(sparse_dir / "cameras.bin", std::ios::binary);
        if (!f) return false;
        uint64_t n = 0;
        f.read(reinterpret_cast<char*>(&n), 8);
        if (!f) return false;
        static constexpr int kModelParams[] = {3, 4, 4, 5, 8, 12, 5, 5, 4, 5, 12};
        for (uint64_t i = 0; i < n; ++i) {
            uint32_t cid = 0; int32_t mid = 0; uint64_t w = 0, h = 0;
            f.read(reinterpret_cast<char*>(&cid), 4);
            f.read(reinterpret_cast<char*>(&mid), 4);
            f.read(reinterpret_cast<char*>(&w), 8);
            f.read(reinterpret_cast<char*>(&h), 8);
            const int np = (mid >= 0 && mid < 11) ? kModelParams[mid] : 4;
            std::vector<double> params(np, 0.0);
            f.read(reinterpret_cast<char*>(params.data()), np * sizeof(double));
            if (!f) return false;
            SparseCamSpec s{};
            s.width = static_cast<uint32_t>(std::max<uint64_t>(1, w));
            s.height = static_cast<uint32_t>(std::max<uint64_t>(1, h));
            s.fx = (np >= 1 && params[0] > 0.0) ? params[0] : double(s.width);
            s.fy = (mid == 1 || mid == 4 || mid == 5 || mid == 6 || mid == 7 || mid == 10)
                ? ((np >= 2 && params[1] > 0.0) ? params[1] : s.fx)
                : s.fx;
            out[cid] = s;
        }
        return !out.empty();
    } else {
        std::ifstream f(sparse_dir / "cameras.txt");
        if (!f) return false;
        std::string line;
        while (std::getline(f, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream iss(line);
            uint32_t cid = 0; std::string model; uint64_t w = 0, h = 0;
            if (!(iss >> cid >> model >> w >> h)) continue;
            std::vector<double> params; double v = 0.0;
            while (iss >> v) params.push_back(v);
            SparseCamSpec s{};
            s.width = static_cast<uint32_t>(std::max<uint64_t>(1, w));
            s.height = static_cast<uint32_t>(std::max<uint64_t>(1, h));
            s.fx = (!params.empty() && params[0] > 0.0) ? params[0] : double(s.width);
            const bool two_f = (model == "PINHOLE" || model == "OPENCV" || model == "OPENCV_FISHEYE" ||
                                model == "FULL_OPENCV" || model == "FOV");
            s.fy = (two_f && params.size() >= 2 && params[1] > 0.0) ? params[1] : s.fx;
            out[cid] = s;
        }
        return !out.empty();
    }
}

struct RegisteredImageMeta {
    uint32_t image_id = 0;
    uint32_t camera_id = 0;
    std::string name;
    double qvec[4] = {1, 0, 0, 0};
    double tvec[3] = {0, 0, 0};
    NSInteger support_points = 0;
};

static bool read_colmap_images_studio(const fs::path& sparse_dir, bool is_bin,
                                      std::vector<RegisteredImageMeta>& out) {
    out.clear();
    if (is_bin) {
        std::ifstream f(sparse_dir / "images.bin", std::ios::binary);
        if (!f) return false;
        uint64_t n = 0;
        f.read(reinterpret_cast<char*>(&n), 8);
        if (!f) return false;
        for (uint64_t i = 0; i < n; ++i) {
            RegisteredImageMeta m{};
            f.read(reinterpret_cast<char*>(&m.image_id), 4);
            f.read(reinterpret_cast<char*>(m.qvec), 4 * sizeof(double));
            f.read(reinterpret_cast<char*>(m.tvec), 3 * sizeof(double));
            f.read(reinterpret_cast<char*>(&m.camera_id), 4);
            char c = 0;
            while (f.get(c) && c != '\0') m.name.push_back(c);
            uint64_t npts = 0;
            f.read(reinterpret_cast<char*>(&npts), 8);
            if (!f) return false;
            NSInteger sup = 0;
            for (uint64_t j = 0; j < npts; ++j) {
                double xy[2]; int64_t pid = -1;
                f.read(reinterpret_cast<char*>(xy), 16);
                f.read(reinterpret_cast<char*>(&pid), 8);
                if (pid >= 0) ++sup;
            }
            m.support_points = sup;
            out.push_back(std::move(m));
        }
    } else {
        std::ifstream f(sparse_dir / "images.txt");
        if (!f) return false;
        std::string line;
        while (std::getline(f, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream iss(line);
            RegisteredImageMeta m{};
            if (!(iss >> m.image_id
                  >> m.qvec[0] >> m.qvec[1] >> m.qvec[2] >> m.qvec[3]
                  >> m.tvec[0] >> m.tvec[1] >> m.tvec[2]
                  >> m.camera_id >> m.name)) continue;
            std::string pts_line;
            if (std::getline(f, pts_line)) {
                std::istringstream piss(pts_line);
                double x = 0.0, y = 0.0; int64_t pid = -1;
                NSInteger sup = 0;
                while (piss >> x >> y >> pid) {
                    if (pid >= 0) ++sup;
                }
                m.support_points = sup;
            }
            out.push_back(std::move(m));
        }
    }
    std::sort(out.begin(), out.end(), [](const RegisteredImageMeta& a, const RegisteredImageMeta& b) {
        return a.name < b.name;
    });
    return true;
}

static void read_colmap_points3d_studio(const fs::path& sparse_dir, bool is_bin,
                                        std::vector<OverlayVertex>& out,
                                        size_t max_pts = 150000) {
    out.clear();
    std::vector<OverlayVertex> all;
    if (is_bin && fs::is_regular_file(sparse_dir / "points3D.bin")) {
        std::ifstream f(sparse_dir / "points3D.bin", std::ios::binary);
        if (f) {
            uint64_t n = 0;
            f.read(reinterpret_cast<char*>(&n), 8);
            all.reserve(static_cast<size_t>(std::min<uint64_t>(n, 500000)));
            for (uint64_t i = 0; i < n && f; ++i) {
                uint64_t pid = 0; double xyz[3]; uint8_t rgb[3]; double err = 0.0; uint64_t tlen = 0;
                f.read(reinterpret_cast<char*>(&pid), 8);
                f.read(reinterpret_cast<char*>(xyz), 24);
                f.read(reinterpret_cast<char*>(rgb), 3);
                f.read(reinterpret_cast<char*>(&err), 8);
                f.read(reinterpret_cast<char*>(&tlen), 8);
                f.seekg(static_cast<std::streamoff>(tlen * 8u), std::ios::cur);
                if (f) {
                    all.push_back({static_cast<float>(xyz[0]), static_cast<float>(xyz[1]), static_cast<float>(xyz[2]),
                                   rgb[0] / 255.0f, rgb[1] / 255.0f, rgb[2] / 255.0f});
                }
            }
        }
    } else if (fs::is_regular_file(sparse_dir / "points3D.txt")) {
        std::ifstream f(sparse_dir / "points3D.txt");
        std::string line;
        while (std::getline(f, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream iss(line);
            uint64_t pid = 0; double x = 0, y = 0, z = 0; int r = 180, g = 180, b = 180;
            if (iss >> pid >> x >> y >> z >> r >> g >> b) {
                all.push_back({static_cast<float>(x), static_cast<float>(y), static_cast<float>(z),
                               r / 255.0f, g / 255.0f, b / 255.0f});
            }
        }
    }
    if (all.size() <= max_pts) {
        out = std::move(all);
    } else {
        out.reserve(max_pts);
        const double step = double(all.size()) / double(max_pts);
        for (size_t i = 0; i < max_pts; ++i) {
            out.push_back(all[static_cast<size_t>(i * step)]);
        }
    }
}

static std::unordered_map<std::string, std::string> load_cs_name_map_studio(const fs::path& dataset_dir) {
    // Returns mapping: original_name -> registered_000001_name
    std::unordered_map<std::string, std::string> out;
    const fs::path map_path = dataset_dir / "_cs_name_map.json";
    if (!fs::is_regular_file(map_path)) return out;
    @autoreleasepool {
        NSData* data = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:map_path.c_str()]];
        if (!data) return out;
        NSDictionary* root = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
        if (![root isKindOfClass:[NSDictionary class]]) return out;
        for (NSString* k in root) {
            id v = root[k];
            if ([v isKindOfClass:[NSDictionary class]]) {
                NSString* orig = v[@"orig_name"] ?: v[@"original_name"];
                if ([orig isKindOfClass:[NSString class]] && orig.length > 0) {
                    out[[orig UTF8String]] = [k UTF8String];
                }
            } else if ([v isKindOfClass:[NSString class]]) {
                out[[(NSString*)v UTF8String]] = [k UTF8String];
            }
        }
    }
    return out;
}

static void load_plinth_exposure_map_studio(const fs::path& dataset_dir,
                                            std::unordered_map<std::string, double>& by_name,
                                            std::unordered_map<std::string, double>& by_stem) {
    const fs::path cand = dataset_dir / "plinth_meta.json";
    if (!fs::is_regular_file(cand)) return;
    @autoreleasepool {
        NSData* data = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:cand.c_str()]];
        if (!data) return;
        NSDictionary* pm = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
        if (![pm isKindOfClass:[NSDictionary class]]) return;
        NSDictionary* bn = [pm[@"by_name"] isKindOfClass:[NSDictionary class]] ? pm[@"by_name"] : nil;
        for (NSString* k in bn) {
            NSDictionary* e = bn[k];
            if ([e isKindOfClass:[NSDictionary class]] && [e[@"has_exposure"] boolValue]) {
                by_name[[k UTF8String]] = [e[@"ev100"] doubleValue];
            }
        }
        NSDictionary* bs = [pm[@"by_stem"] isKindOfClass:[NSDictionary class]] ? pm[@"by_stem"] : nil;
        for (NSString* k in bs) {
            NSDictionary* e = bs[k];
            if ([e isKindOfClass:[NSDictionary class]] && [e[@"has_exposure"] boolValue]) {
                by_stem[[k UTF8String]] = [e[@"ev100"] doubleValue];
            }
        }
    }
}

}  // namespace

@implementation IGSStudioEngine {
    std::recursive_mutex _mu;
    std::unique_ptr<igs_metal::MetalContext> _ctx;
    std::unique_ptr<igs_metal::MetalRasterizer> _rast;
    std::unique_ptr<igs_metal::LiveTrainSession> _live;
    StudioEditState _edit;
    igs::ModelFolder _model;
    igs::FreeCamera _cam;
    std::array<double, 3> _orbitTarget;
    NSInteger _camIndex;
    std::vector<std::array<float, 2>> _trainPPs;
    std::vector<std::string> _trainImagePaths;
    bool _useActiveTrainPP;
    bool _hasScene;
    bool _hasSparsePreview;
    bool _preferFP16;
    std::string _sceneName;
    std::string _outputDir;
    std::string _lastExportPLY;
    id<MTLTexture> _cachedGTTex;
    NSInteger _cachedGTCamIndex;
    uint32_t _cachedGTW;
    uint32_t _cachedGTH;
    // Wave 24: Overlay rendering pipelines, sparse point preview & cached diagnostics
    std::vector<OverlayVertex> _sparsePoints;
    bool _sparseDirty;
    bool _frustumsDirty;
    id<MTLRenderPipelineState> _cameraPSO;
    id<MTLRenderPipelineState> _cameraSelectedPSO;
    id<MTLRenderPipelineState> _pointPSO;
    id<MTLDepthStencilState> _overlayDepthState;
    id<MTLTexture> _overlayDepthTex;
    id<MTLBuffer> _frustumBuf;
    NSInteger _frustumCamCount;
    id<MTLBuffer> _sparsePointBuf;
    NSInteger _sparsePointCount;
    std::unordered_map<std::string, NSInteger> _cachedSupportByName;
    std::atomic<bool> _hasSceneAtomic;
    std::atomic<bool> _isLiveAtomic;
    std::atomic<bool> _isEditingAtomic;
    std::atomic<bool> _isSparsePreviewAtomic;
    std::atomic<bool> _compactFP16Atomic;
    // P2: Reuse extracted/decimated/UV-baked mesh across multi-format exports (USDZ/GLB/OBJ).
    bool _cachedMeshValid;
    std::string _cachedMeshKey;
    igs_metal::TriangleMesh _cachedMesh;
}

- (nullable instancetype)initWithMetallibPath:(nullable NSString *)metallibPath
                                        error:(NSError * _Nullable * _Nullable)error {
    if ((self = [super init])) {
        try {
            const std::string mpath = find_metallib_path(metallibPath);
            _ctx = std::make_unique<igs_metal::MetalContext>(mpath);
            _rast = std::make_unique<igs_metal::MetalRasterizer>(*_ctx);
            _orbitTarget = {0.0, 0.0, 0.0};
            _camIndex = 0;
            _hasScene = false;
            _hasSparsePreview = false;
            _sparseDirty = false;
            _frustumsDirty = false;
            _frustumCamCount = 0;
            _sparsePointCount = 0;
            _preferFP16 = true;
            _cachedGTCamIndex = -1;
            _cachedGTW = 0;
            _cachedGTH = 0;
            _hasSceneAtomic.store(false);
            _isLiveAtomic.store(false);
            _isEditingAtomic.store(false);
            _isSparsePreviewAtomic.store(false);
            _compactFP16Atomic.store(false);
            _cachedMeshValid = false;
        } catch (const std::exception& e) {
            set_error(error, 1, e.what());
            return nil;
        }
    }
    return self;
}

- (id<MTLDevice>)device {
    return (__bridge id<MTLDevice>)_ctx->mtl_device();
}

- (id<MTLCommandQueue>)commandQueue {
    return (__bridge id<MTLCommandQueue>)_ctx->mtl_queue();
}

- (NSString *)deviceName {
    const std::string name = _ctx ? _ctx->device_name() : "Metal";
    return [NSString stringWithUTF8String:name.c_str()];
}

- (void)_syncAtomics {
    _hasSceneAtomic.store(_hasScene, std::memory_order_relaxed);
    _isLiveAtomic.store(_live != nullptr, std::memory_order_relaxed);
    _isEditingAtomic.store(_live == nullptr && _edit.has_base, std::memory_order_relaxed);
    _isSparsePreviewAtomic.store(_live == nullptr && !_edit.has_base && _hasSparsePreview, std::memory_order_relaxed);
    _compactFP16Atomic.store(_rast && _rast->is_compact_fp16(), std::memory_order_relaxed);
}

- (BOOL)hasScene {
    return _hasSceneAtomic.load(std::memory_order_relaxed);
}

- (BOOL)isLiveTraining {
    return _isLiveAtomic.load(std::memory_order_relaxed);
}

- (BOOL)isEditing {
    return _isEditingAtomic.load(std::memory_order_relaxed);
}

- (BOOL)isSparsePreviewOnly {
    return _isSparsePreviewAtomic.load(std::memory_order_relaxed);
}

- (NSInteger)sparsePointCount {
    std::lock_guard<std::recursive_mutex> lk(_mu);
    return static_cast<NSInteger>(_sparsePoints.size());
}

- (BOOL)compactFP16 {
    return _compactFP16Atomic.load(std::memory_order_relaxed);
}

bool bundled_tool_available(const char* name) {
    NSString* execPath = [[NSBundle mainBundle] executablePath];
    if (execPath) {
        const fs::path cand = fs::path([execPath UTF8String]).parent_path() / name;
        if (access(cand.c_str(), X_OK) == 0) return true;
    }
    const fs::path build_cand = fs::current_path() / "build" / name;
    if (access(build_cand.c_str(), X_OK) == 0) return true;
    return tool_available(name);
}

bool colmap_metal_cli_available() {
    std::vector<std::string> cands;
    if (const char* env_bin = std::getenv("COLMAP_BIN"); env_bin && *env_bin) {
        cands.emplace_back(env_bin);
    }
    cands.emplace_back("/Users/markus/GIT/colmap-metal/build-mac/mvs-ON/src/colmap/exe/colmap");
    cands.emplace_back("/Users/markus/GIT/colmap-metal/build-mac/mvs-OFF/src/colmap/exe/colmap");
    cands.emplace_back("/Users/markus/GIT/colmap-metal/build-metal/src/colmap/exe/colmap");
    cands.emplace_back("/Users/markus/GIT/colmap-metal/install/bin/colmap");
    for (const auto& c : cands) {
        if (access(c.c_str(), X_OK) == 0) return true;
    }
    return tool_available("colmap-metal");
}

static bool coreml_model_available(const char* env_key, const std::vector<std::string>& filenames) {
    if (const char* env = std::getenv(env_key)) {
        if (env[0] != '\0' && fs::exists(env)) return true;
    }
    std::vector<fs::path> roots;
    if (NSString* resPath = [[NSBundle mainBundle] resourcePath]) {
        roots.emplace_back(fs::path([resPath UTF8String]) / "Models");
    }
    NSString* home = NSHomeDirectory();
    if (home) {
        roots.emplace_back(fs::path([home UTF8String]) / "Library" / "Application Support" / "PlinthSplat" / "Models");
    }
    for (const auto& r : roots) {
        for (const auto& fn : filenames) {
            if (fs::exists(r / fn)) return true;
        }
    }
    return false;
}

+ (NSDictionary<NSString *, NSNumber *> *)detectLocalTools {
    return @{
        @"native_pipeline": @(YES),
        @"vision_mask": @(YES),
        @"heic_extract": @(bundled_tool_available("instantgs-heic-extract")),
        @"colmap_sparse": @(bundled_tool_available("instantgs-sfm-metal")),
        @"colmap_metal": @(colmap_metal_cli_available()),
        @"coreml_birefnet": @(coreml_model_available("PLINTH_BIREFNET_COREML", {"BiRefNet.mlpackage", "BiRefNet.mlmodelc", "birefnet.mlpackage", "birefnet.mlmodelc"})),
        @"coreml_da3": @(coreml_model_available("PLINTH_DA3_COREML", {"DA3MONO.mlpackage", "DA3MONO.mlmodelc", "DA3.mlpackage", "DA3.mlmodelc", "da3.mlpackage", "da3.mlmodelc"})),
        @"glomap": @(tool_available("glomap")),
        @"colmap": @(tool_available("colmap")),
        @"ffmpeg": @(tool_available("ffmpeg")),
        @"sips": @(tool_available("sips")),
    };
}

+ (nullable NSDictionary<NSString *, id> *)alignColmapAtPath:(NSString *)workDir
                                             plinthMetaPath:(NSString *)metaPath
                                                      error:(NSError * _Nullable * _Nullable)error {
    try {
        const auto res = igs_metal::align_colmap_with_plinth_meta(
            workDir ? std::string([workDir UTF8String]) : "",
            metaPath ? std::string([metaPath UTF8String]) : "");
        if (!res.ok) {
            set_error(error, 30, res.message.empty() ? "Plinth COLMAP alignment failed." : res.message);
            return nil;
        }
        return @{
            @"has_depths": @(res.has_depths),
            @"depth_mode": [NSString stringWithUTF8String:res.depth_mode.c_str()],
            @"has_gravity": @(res.has_gravity),
            @"metric_aligned": @(res.metric_aligned),
            @"scale": @(res.scale),
            @"aligned_views": @(res.aligned_views),
        };
    } catch (const std::exception& e) {
        set_error(error, 31, e.what());
        return nil;
    }
}

+ (nullable NSDictionary<NSString *, id> *)refineColmapSparseAtPath:(NSString *)workDir
                                               refinePrincipalPoint:(BOOL)refinePP
                                                          poseRetry:(BOOL)poseRetry
                                                              error:(NSError * _Nullable * _Nullable)error {
    return [self refineColmapSparseAtPath:workDir
                     refinePrincipalPoint:refinePP
                                poseRetry:poseRetry
                             shouldCancel:nil
                                    error:error];
}

+ (nullable NSDictionary<NSString *, id> *)refineColmapSparseAtPath:(NSString *)workDir
                                               refinePrincipalPoint:(BOOL)refinePP
                                                          poseRetry:(BOOL)poseRetry
                                                       shouldCancel:(BOOL (^ _Nullable)(void))shouldCancel
                                                              error:(NSError * _Nullable * _Nullable)error {
    try {
        if (!workDir || workDir.length == 0) {
            set_error(error, 32, "Empty work directory for SfM refinement.");
            return nil;
        }
        const fs::path root([workDir UTF8String]);
        fs::path sparseDir;
        bool isBin = true;
        if (!find_sparse_dir_studio(root, sparseDir, isBin)) {
            if (fs::is_regular_file(root / "cameras.bin") || fs::is_regular_file(root / "cameras.txt")) {
                sparseDir = root;
            } else {
                set_error(error, 33, "No COLMAP sparse model found for refinement.");
                return nil;
            }
        }
        igs_metal::SfmRefineOptions ropts;
        ropts.refine_principal_point = (refinePP == YES);
        ropts.pose_retry = (poseRetry == YES);
        if (shouldCancel) {
            BOOL (^cancelBlock)(void) = [shouldCancel copy];
            ropts.should_cancel = [cancelBlock]() { return cancelBlock() == YES; };
        }
        const auto rr = igs_metal::refine_colmap_sparse_model(sparseDir.string(), ropts);
        if (!rr.ok) {
            set_error(error, 34, rr.message.empty() ? "COLMAP sparse refinement failed." : rr.message);
            return nil;
        }
        return @{
            @"modified": @(rr.modified),
            @"retried_cameras": @(rr.retried_cameras),
            @"recovered_cameras": @(rr.recovered_cameras),
            @"pruned_observations": @(rr.pruned_observations),
            @"retriangulated_points": @(rr.retriangulated_points),
            @"mean_reproj_before": @(rr.mean_reproj_before),
            @"mean_reproj_after": @(rr.mean_reproj_after),
            @"max_pp_shift_px": @(rr.max_pp_shift_px),
        };
    } catch (const std::exception& e) {
        set_error(error, 35, e.what());
        return nil;
    }
}

+ (BOOL)writeNpyFloat32:(NSData *)floatData
                  width:(uint32_t)width
                 height:(uint32_t)height
                 toPath:(NSString *)path
                  error:(NSError * _Nullable * _Nullable)error {
    if (!floatData || !path || width == 0u || height == 0u) {
        set_error(error, 32, "Invalid float32 .npy arguments.");
        return NO;
    }
    const size_t expected = size_t(width) * size_t(height) * sizeof(float);
    if (floatData.length != expected) {
        set_error(error, 33, "float32 .npy buffer size mismatch.");
        return NO;
    }
    if (!igs_metal::write_npy_f32([path UTF8String], static_cast<const float*>(floatData.bytes), width, height)) {
        set_error(error, 34, std::string("Failed writing .npy file: ") + [path UTF8String]);
        return NO;
    }
    return YES;
}

+ (IGSProbeResult *)probeInputAtPath:(NSString *)path {
    IGSProbeResult* res = [[IGSProbeResult alloc] init];
    if (!path || path.length == 0) return res;
    const fs::path p([path UTF8String]);
    res.path = path;
    if (!fs::exists(p)) {
        res.detailSummary = @"Path does not exist";
        return res;
    }

    const std::string stem = p.stem().string();
    const fs::path parent = p.parent_path();
    const fs::path recOut = parent / (stem + "_instantgs");
    res.recommendedOutputDir = [NSString stringWithUTF8String:recOut.string().c_str()];

    std::vector<std::string> previews;
    if (fs::is_regular_file(p)) {
        const std::string ext = to_lower(p.extension().string());
        const std::string fname = to_lower(p.filename().string());
        if (is_video_ext(ext)) {
            res.kind = @"Video";
            res.isVideo = YES;
            res.detailSummary = @"Video file (frame extraction + COLMAP / DA3 ready)";
        } else if (ext == ".sog" || fname == "meta.json") {
            res.kind = @"SOG";
            res.isTrainedScene = YES;
            res.detailSummary = @"PlayCanvas SOG v3/v2 compressed splat scene";
        } else if (ext == ".spz") {
            res.kind = @"SPZ";
            res.isTrainedScene = YES;
            res.detailSummary = @"Scaniverse SPZ v2 Gaussian splat scene";
        } else if (ext == ".splat") {
            res.kind = @"Splat";
            res.isTrainedScene = YES;
            res.detailSummary = @"32 B/Gaussian web-viewer splat file";
        } else if (ext == ".ply") {
            res.kind = @"PLY";
            res.isTrainedScene = YES;
            res.detailSummary = @"Gaussian Splatting PLY point cloud";
        } else if (fname == "arquickscan.json") {
            populate_arquickscan_probe(p, p.parent_path(), res, previews);
            NSMutableArray<NSString*>* nsPrev = [NSMutableArray arrayWithCapacity:previews.size()];
            for (const auto& s : previews) [nsPrev addObject:[NSString stringWithUTF8String:s.c_str()]];
            res.previewImagePaths = nsPrev;
        } else if (fname == "transforms.json" || fname == "transforms_train.json" || ext == ".json") {
            NSData* data = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:p.c_str()]];
            id obj = data ? [NSJSONSerialization JSONObjectWithData:data options:0 error:nil] : nil;
            if ([obj isKindOfClass:[NSDictionary class]] && [((NSDictionary*)obj)[@"frames"] isKindOfClass:[NSArray class]]) {
                populate_transforms_probe(p, p.parent_path(), res, previews);
                enrich_probe_with_heic_meta(p.parent_path(), previews, res);
                NSMutableArray<NSString*>* nsPrev = [NSMutableArray arrayWithCapacity:previews.size()];
                for (const auto& s : previews) [nsPrev addObject:[NSString stringWithUTF8String:s.c_str()]];
                res.previewImagePaths = nsPrev;
            } else {
                res.detailSummary = @"Unsupported JSON file (expected transforms.json or ARQuickScan.json)";
            }
        } else {
            res.detailSummary = @"Unsupported file format";
        }
        return res;
    }

    // Directory probes
    if (fs::is_regular_file(p / "meta.json") && !fs::is_regular_file(p / "transforms.json")) {
        res.kind = @"SOG";
        res.isTrainedScene = YES;
        res.detailSummary = @"Unbundled PlayCanvas SOG directory";
        return res;
    }
    if (fs::is_regular_file(p / "config.json") && fs::is_directory(p / "point_cloud")) {
        res.kind = @"ModelFolder";
        res.isTrainedScene = YES;
        res.detailSummary = @"Trained InstantGS model folder";
        return res;
    }
    std::string colmapSparseDir;
    bool colmapIsBinary = false;
    if (fs::is_regular_file(p / "ARQuickScan.json")) {
        populate_arquickscan_probe(p / "ARQuickScan.json", p, res, previews);
    } else if (igs_metal::resolve_colmap_sparse_dir(p.string(), colmapSparseDir, colmapIsBinary)) {
        res.kind = @"COLMAP";
        const fs::path sparsePath(colmapSparseDir);
        const fs::path imgDir = fs::is_directory(p / "images") ? (p / "images") : (p / "images_2");
        res.viewCount = static_cast<NSInteger>(count_images_in(imgDir));
        collect_preview_images(imgDir, previews);
        res.hasSparsePoints = fs::is_regular_file(sparsePath / "points3D.bin") ||
                              fs::is_regular_file(sparsePath / "points3D.txt") ||
                              fs::is_regular_file(sparsePath / "points3D.ply") ||
                              fs::is_regular_file(p / "points3D.ply");
        res.hasMasks = fs::is_directory(p / "masks");
        res.hasSensorDepth = fs::is_directory(p / "depths") || fs::is_directory(p / "depth");
        res.detailSummary = [NSString stringWithFormat:@"COLMAP dataset · %ld images", (long)res.viewCount];
        enrich_probe_with_heic_meta(p, previews, res);
    } else if ((fs::is_directory(p / "keyframes" / "corrected_images") && fs::is_directory(p / "keyframes" / "corrected_cameras")) ||
               (fs::is_directory(p / "keyframes" / "images") && fs::is_directory(p / "keyframes" / "cameras"))) {
        const bool corrected = fs::is_directory(p / "keyframes" / "corrected_images") &&
                               fs::is_directory(p / "keyframes" / "corrected_cameras");
        const fs::path imgDir = corrected ? (p / "keyframes" / "corrected_images") : (p / "keyframes" / "images");
        res.kind = @"Polycam";
        res.viewCount = static_cast<NSInteger>(count_images_in(imgDir));
        collect_preview_images(imgDir, previews);
        res.hasSensorDepth = fs::is_directory(p / "keyframes" / "depth");
        res.hasMetricDepth = res.hasSensorDepth;
        res.hasSparsePoints = fs::is_regular_file(p / "points3D.ply");
        res.detailSummary = [NSString stringWithFormat:@"Polycam %@keyframes · %ld views%@",
                             corrected ? @"corrected " : @"",
                             (long)res.viewCount,
                             res.hasSensorDepth ? @" + LiDAR depth" : @""];
    } else if (fs::is_regular_file(p / "metadata") && fs::is_directory(p / "rgbd")) {
        res.kind = @"Record3D";
        res.viewCount = static_cast<NSInteger>(count_images_in(p / "rgbd"));
        collect_preview_images(p / "rgbd", previews);
        bool hasLzfse = false;
        for (const auto& e : fs::directory_iterator(p / "rgbd")) {
            if (e.is_regular_file() && to_lower(e.path().extension().string()) == ".depth") {
                hasLzfse = true;
                break;
            }
        }
        res.hasSensorDepth = hasLzfse;
        res.hasMetricDepth = hasLzfse;
        res.detailSummary = [NSString stringWithFormat:@"Record3D RGB-D capture · %ld views%@",
                             (long)res.viewCount,
                             hasLzfse ? @" + LZFSE LiDAR depth" : @""];
    } else if (fs::is_regular_file(p / "transforms.json") || fs::is_regular_file(p / "transforms_train.json")) {
        const fs::path tf = fs::is_regular_file(p / "transforms.json") ? (p / "transforms.json") : (p / "transforms_train.json");
        populate_transforms_probe(tf, p, res, previews);
        enrich_probe_with_heic_meta(p, previews, res);
    } else if (fs::is_directory(p / "images")) {
        const size_t n = count_images_in(p / "images");
        res.viewCount = static_cast<NSInteger>(n);
        collect_preview_images(p / "images", previews);
        if (n >= 2) {
            res.kind = @"UnposedImages";
            res.isUnposedImages = YES;
            res.detailSummary = [NSString stringWithFormat:@"Unposed photo folder · %ld images (auto SfM / neural pose ready)", (long)res.viewCount];
            enrich_probe_with_heic_meta(p, previews, res);
        } else {
            res.detailSummary = [NSString stringWithFormat:@"Image folder (%ld image — need at least 2 images for pose estimation)", (long)res.viewCount];
        }
    } else {
        const size_t direct = count_images_in(p);
        if (direct >= 2) {
            res.kind = @"UnposedImages";
            res.isUnposedImages = YES;
            res.viewCount = static_cast<NSInteger>(direct);
            collect_preview_images(p, previews);
            res.detailSummary = [NSString stringWithFormat:@"Unposed photo folder · %ld images (auto SfM / neural pose ready)", (long)res.viewCount];
            enrich_probe_with_heic_meta(p, previews, res);
        } else if (direct == 1) {
            res.viewCount = 1;
            collect_preview_images(p, previews);
            res.detailSummary = @"Image folder (1 image — need at least 2 images for pose estimation)";
        } else {
            res.detailSummary = @"Unrecognized folder layout";
        }
    }

    NSMutableArray<NSString*>* nsPrev = [NSMutableArray arrayWithCapacity:previews.size()];
    for (const auto& s : previews) {
        [nsPrev addObject:[NSString stringWithUTF8String:s.c_str()]];
    }
    res.previewImagePaths = nsPrev;
    return res;
}

- (void)_resetOrbitTargetFromEditBounds {
    _orbitTarget = {
        0.5 * (_edit.bmin[0] + _edit.bmax[0]),
        0.5 * (_edit.bmin[1] + _edit.bmax[1]),
        0.5 * (_edit.bmin[2] + _edit.bmax[2]),
    };
}

- (void)_resetOrbitTargetFromExtent {
    if (!_model.train_cameras.empty()) {
        // Focus along forward axis of current camera at ~0.6 * extent, or scene centroid
        double cx = 0, cy = 0, cz = 0;
        for (const auto& e : _model.train_cameras) {
            cx += e.position[0]; cy += e.position[1]; cz += e.position[2];
        }
        const double inv = 1.0 / double(_model.train_cameras.size());
        _orbitTarget = {cx * inv, cy * inv, cz * inv};
        if (_edit.has_base) {
            _orbitTarget = {
                0.5 * (_edit.bmin[0] + _edit.bmax[0]),
                0.5 * (_edit.bmin[1] + _edit.bmax[1]),
                0.5 * (_edit.bmin[2] + _edit.bmax[2]),
            };
        }
    } else if (_edit.has_base) {
        [self _resetOrbitTargetFromEditBounds];
    } else {
        _orbitTarget = {0.0, 0.0, 0.0};
    }
}

- (void)_uploadEditToRasterizer {
    if (!_edit.has_base) return;
    igs_metal::OwnedGaussianData tx;
    _edit.build_transformed(tx);
    igs_metal::GaussianScene gs{};
    gs.count = tx.count;
    gs.sh_degree = tx.sh_degree;
    gs.compact_box_mult = _edit.compact_box_mult;
    gs.means3D = tx.means3D.data();
    gs.scales_raw = tx.scales_raw.data();
    gs.rotations = tx.rotations.data();
    gs.opacities = tx.opacities.data();
    gs.sh_dc = tx.sh_dc.data();
    gs.sh_rest_f = tx.sh_rest_f.empty() ? nullptr : tx.sh_rest_f.data();
    gs.opacity_linear = tx.opacity_linear.empty() ? nullptr : tx.opacity_linear.data();
    gs.compact_fp16 = _preferFP16;
    _rast->set_2dgs(_edit.is_2dgs);
    _rast->upload_gaussians(gs);
    _cachedMeshValid = false;
    _cachedMeshKey.clear();
    _cachedMesh = igs_metal::TriangleMesh{};
}

- (BOOL)loadTrainedSceneAtPath:(NSString *)path error:(NSError * _Nullable * _Nullable)error {
    std::lock_guard<std::recursive_mutex> lk(_mu);
    try {
        const std::string sp([path UTF8String]);
        const fs::path p(sp);
        if (!fs::exists(p)) throw std::runtime_error("Scene path not found: " + sp);
        const std::string ext = to_lower(p.extension().string());
        const std::string fname = to_lower(p.filename().string());

        // Validate and parse replacement scene completely BEFORE disturbing active live/edit state.
        igs_metal::OwnedGaussianData owned;
        float cbm = 0.25f;
        igs::ModelFolder mf;

        if (fs::is_directory(p) && fs::is_regular_file(p / "config.json") && fs::is_directory(p / "point_cloud")) {
            mf = igs::load_model_folder(sp, -1);
            const igs::PlyGaussians ply = igs::load_ply(mf.ply_path);
            cbm = static_cast<float>(mf.compact_box_mult > 0 ? mf.compact_box_mult : 0.25);
            owned.count = static_cast<uint32_t>(ply.count);
            owned.sh_degree = static_cast<uint32_t>(ply.sh_degree);
            owned.means3D = ply.xyz;
            owned.scales_raw = ply.scale;
            owned.rotations = ply.rotation;
            owned.opacities = ply.opacity;
            owned.sh_dc = ply.f_dc;
            owned.sh_rest_f = ply.f_rest;
        } else if (ext == ".sog" || fname == "meta.json" || (fs::is_directory(p) && fs::is_regular_file(p / "meta.json"))) {
            igs_metal::load_sog(sp, owned);
            mf.model_path = sp;
        } else if (ext == ".spz") {
            igs_metal::load_spz(sp, owned);
            mf.model_path = sp;
        } else if (ext == ".splat") {
            igs_metal::load_splat(sp, owned);
            mf.model_path = sp;
        } else if (ext == ".ply") {
            const igs::PlyGaussians ply = igs::load_ply(sp);
            owned.count = static_cast<uint32_t>(ply.count);
            owned.sh_degree = static_cast<uint32_t>(ply.sh_degree);
            owned.means3D = ply.xyz;
            owned.scales_raw = ply.scale;
            owned.rotations = ply.rotation;
            owned.opacities = ply.opacity;
            owned.sh_dc = ply.f_dc;
            owned.sh_rest_f = ply.f_rest;
            mf.model_path = sp;
        } else {
            throw std::runtime_error("Unsupported scene file: " + sp);
        }

        if (_live) {
            _live->trainer().flush_async();
            _live.reset();
        }
        _cachedGTTex = nil;
        _cachedGTCamIndex = -1;
        _cachedGTW = 0;
        _cachedGTH = 0;

        _edit.init_from_owned(owned, cbm, sp);
        [self _uploadEditToRasterizer];

        const float dx = _edit.bmax[0] - _edit.bmin[0];
        const float dy = _edit.bmax[1] - _edit.bmin[1];
        const float dz = _edit.bmax[2] - _edit.bmin[2];
        const double diag = std::max(0.5, double(std::sqrt(dx*dx + dy*dy + dz*dz)));
        if (mf.cameras_extent <= 0.0) mf.cameras_extent = diag * 0.6;
        _model = std::move(mf);
        _trainPPs.clear();
        _trainImagePaths.clear();
        _useActiveTrainPP = !_model.train_cameras.empty();
        _sceneName = p.filename().string();
        _outputDir = p.parent_path().string();
        _hasScene = true;
        _hasSparsePreview = false;
        _frustumsDirty = true;
        _camIndex = 0;

        if (!_model.train_cameras.empty()) {
            _cam.reset(_model.train_cameras[0], _model.cameras_extent);
            _cam.level_up(_model.train_cameras);
            [self _resetOrbitTargetFromExtent];
        } else {
            igs::CameraEntry synth{};
            const std::array<double, 3> c = {
                0.5 * (_edit.bmin[0] + _edit.bmax[0]),
                0.5 * (_edit.bmin[1] + _edit.bmax[1]),
                0.5 * (_edit.bmin[2] + _edit.bmax[2]),
            };
            synth.width = 1280; synth.height = 720;
            synth.fx = 1000.0; synth.fy = 1000.0;
            synth.rotation = {1, 0, 0,  0, 1, 0,  0, 0, 1};
            synth.position = {c[0], c[1], c[2] - _model.cameras_extent * 1.4};
            _cam.reset(synth, _model.cameras_extent);
            _orbitTarget = c;
        }
        [self _syncAtomics];
        return YES;
    } catch (const std::exception& e) {
        set_error(error, 2, e.what());
        return NO;
    }
}

- (BOOL)startTrainingWithConfig:(IGSTrainConfig *)config error:(NSError * _Nullable * _Nullable)error {
    std::lock_guard<std::recursive_mutex> lk(_mu);
    try {
        igs_metal::SceneLoadOptions lo{};
        lo.resolution = config.resolution;
        lo.eval_split = config.evalSplit;
        lo.undistort = config.undistort;
        lo.alpha_masks = config.alphaMasks;
        lo.invert_masks = config.invertMasks;
        lo.image_cache_mb = static_cast<size_t>(config.lowVramMB);
        lo.depth_scale = std::max(0.0f, config.depthScale);
        lo.native_principal_point = config.nativePrincipalPoint;
        if (config.depthsDir && config.depthsDir.length > 0) lo.depths_dir = [config.depthsDir UTF8String];
        if (config.masksDir && config.masksDir.length > 0) lo.masks_dir = [config.masksDir UTF8String];

        const std::string srcPath([config.sourcePath UTF8String]);
        // Load replacement dataset completely BEFORE destroying any active live/edit state.
        igs_metal::ColmapScene scene = igs_metal::load_scene(*_ctx, srcPath, lo);

        if (_live) {
            _live->trainer().flush_async();
            _live.reset();
        }
        _edit.clear();
        _cachedGTTex = nil;
        _cachedGTCamIndex = -1;
        _cachedGTW = 0;
        _cachedGTH = 0;

        igs_metal::TrainConfig tc{};
        tc.iterations = std::max(1u, config.iterations);
        tc.max_sh_degree = std::min(3u, config.maxSHDegree);
        tc.white_background = config.whiteBackground;
        tc.use_mip_splatting = config.useMipSplatting;
        tc.use_2dgs = config.use2DGS;
        tc.lambda_normal = config.lambdaNormal;
        tc.lambda_distort = config.lambdaDistort;
        tc.use_bilagrid = config.useBilaGrid;
        tc.use_appearance = config.useAppearance;
        tc.use_mcmc = config.useMCMC;
        tc.mcmc_cap = std::max(1000u, config.mcmcCap);
        tc.mcmc_grad_weight = config.mcmcGradWeight;
        tc.depth_mode = std::min(3u, config.depthMode);
        tc.lambda_depth = config.lambdaDepth;
        tc.opt_poses = config.optPoses;
        tc.opt_pp = config.optPP;
        tc.ema_final = config.emaFinal;
        tc.color_match = config.colorMatch;
        tc.exif_exposure = config.exifExposure;
        tc.visual_hull_cull = config.visualHullCull;
        tc.pose_lr_init = config.poseLR > 0.0f ? config.poseLR : 1.0e-4f;
        tc.pose_lr_final = tc.pose_lr_init * 0.01f;
        tc.pose_from_iter = config.poseFromIter;
        tc.pose_reg = std::max(0.0f, config.poseReg);
        tc.gravity_reg = std::max(0.0f, config.gravityReg);
        tc.lambda_opacity_reg = std::max(0.0f, config.lambdaOpacityReg);
        tc.quality_preset = static_cast<igs_metal::QualityPreset>(std::min<uint32_t>(2u, config.qualityPreset));
        tc.use_ssim_11x11 = config.useSSIM11x11;
        igs_metal::ScheduleOverrides ov{};
        ov.mip_explicit = true;
        ov.no_anneal_cbm = !config.annealCompactBox;
        ov.opacity_reg_explicit = (config.lambdaOpacityReg > 0.0f);
        if (config.bgNoise >= 0.0f) {
            tc.bg_noise = std::clamp(config.bgNoise, 0.0f, 0.5f);
            ov.bg_noise_explicit = true;
        }
        igs_metal::apply_training_schedule(tc, ov);
        const bool batch_explicit = (config.batchSize > 0u);
        if (batch_explicit) tc.batch_size = config.batchSize;
        tc.async_pipeline = true;

        _rast->set_2dgs(tc.use_2dgs);
        if (_rast->is_compact_fp16()) _rast->disable_compact_fp16();

        const std::string resumePath = (config.resumePath && config.resumePath.length > 0)
            ? std::string([config.resumePath UTF8String])
            : std::string();
        _live = std::make_unique<igs_metal::LiveTrainSession>(
            *_ctx, *_rast, std::move(scene), tc,
            config.progressive, true, config.evalSplit, batch_explicit, lo.image_cache_mb,
            resumePath, config.saveResume, config.evalEvery);

        // Populate ModelFolder cameras for unified viewport navigation & mesh export
        igs::ModelFolder mf;
        mf.model_path = (config.outputDir && config.outputDir.length > 0)
            ? std::string([config.outputDir UTF8String])
            : (fs::path(srcPath).parent_path() / (fs::path(srcPath).stem().string() + "_instantgs")).string();
        mf.compact_box_mult = tc.compact_box_mult;
        mf.cameras_extent = _live->scene().cameras_extent;
        mf.background = _live->background();
        mf.eval = config.evalSplit;
        for (const auto& v : _live->scene().train_views) {
            igs::CameraEntry e{};
            e.id = v.id; e.name = v.stem;
            e.width = static_cast<int>(v.width); e.height = static_cast<int>(v.height);
            e.position = v.position; e.rotation = v.rotation;
            e.fx = v.fx; e.fy = v.fy;
            mf.train_cameras.push_back(std::move(e));
        }
        for (const auto& v : _live->scene().test_views) {
            igs::CameraEntry e{};
            e.id = v.id; e.name = v.stem;
            e.width = static_cast<int>(v.width); e.height = static_cast<int>(v.height);
            e.position = v.position; e.rotation = v.rotation;
            e.fx = v.fx; e.fy = v.fy;
            mf.test_cameras.push_back(std::move(e));
        }
        _model = std::move(mf);
        _trainPPs.clear();
        _trainImagePaths.clear();
        _trainPPs.reserve(_live->scene().train_views.size());
        _trainImagePaths.reserve(_live->scene().train_views.size());
        for (const auto& v : _live->scene().train_views) {
            _trainPPs.push_back({v.camera.cx_offset_frac, v.camera.cy_offset_frac});
            _trainImagePaths.push_back(v.image_path);
        }
        _useActiveTrainPP = !_model.train_cameras.empty();
        _outputDir = _model.model_path;
        _sceneName = fs::path(srcPath).filename().string();
        _hasScene = true;
        _hasSparsePreview = false;
        _frustumsDirty = true;
        _camIndex = 0;

        if (!_model.train_cameras.empty()) {
            _cam.reset(_model.train_cameras[0], _model.cameras_extent);
            _cam.level_up(_model.train_cameras);
            [self _resetOrbitTargetFromExtent];
        }
        [self _syncAtomics];
        return YES;
    } catch (const std::exception& e) {
        set_error(error, 3, e.what());
        return NO;
    }
}

- (IGSTrainingSnapshot *)currentSnapshot {
    std::lock_guard<std::recursive_mutex> lk(_mu);
    IGSTrainingSnapshot* s = [[IGSTrainingSnapshot alloc] init];
    s.sceneName = [NSString stringWithUTF8String:_sceneName.c_str()];
    s.memoryMB = process_rss_mb();
    s.compactFP16 = _rast && _rast->is_compact_fp16();
    s.is2DGS = _rast && _rast->is_2dgs();
    s.cameraCount = static_cast<NSInteger>(_model.train_cameras.size());
    s.currentCameraIndex = _camIndex;
    if (_live) {
        s.isLiveTraining = YES;
        s.isEditing = NO;
        s.iteration = _live->iteration();
        s.maxIterations = _live->max_iterations();
        s.gaussianCount = _live->gaussian_count();
        s.aliveCount = s.gaussianCount;
        s.shDegree = _live->sh_degree();
        s.mipLevel = _live->last_level();
        s.batchSize = _live->last_batch_size();
        s.loss = _live->last_loss();
        s.psnr = _live->last_psnr();
        s.elapsedSec = _live->train_elapsed_s();
        s.itersPerSec = (s.elapsedSec > 1e-4) ? (double(s.iteration) / s.elapsedSec) : 0.0;
        s.isFinished = _live->is_finished();
        s.splitGTAvailable = !_live->scene().train_views.empty();
        s.resumed = _live->resumed();
        const auto& eh = _live->eval_history();
        if (!eh.empty()) {
            s.lastEvalIter = eh.back().iteration;
            s.lastEvalPSNR = eh.back().test_psnr;
            s.lastEvalSSIM = eh.back().test_ssim;
        }
    } else if (_edit.has_base) {
        s.isLiveTraining = NO;
        s.isEditing = YES;
        s.gaussianCount = _rast ? _rast->gaussian_count() : 0;
        s.aliveCount = static_cast<uint32_t>(_edit.alive_count());
        s.shDegree = _edit.sh_degree;
        s.canUndo = !_edit.undo_stack.empty();
        s.canRedo = !_edit.redo_stack.empty();
        s.isFinished = YES;
    }
    return s;
}

- (IGSTrainingSnapshot *)stepTraining:(uint32_t)steps {
    NSError* ignored = nil;
    IGSTrainingSnapshot* snap = [self stepTraining:steps error:&ignored];
    return snap ? snap : [self currentSnapshot];
}

- (nullable IGSTrainingSnapshot *)stepTraining:(uint32_t)steps error:(NSError * _Nullable * _Nullable)error {
    std::lock_guard<std::recursive_mutex> lk(_mu);
    if (_live && !_live->is_finished()) {
        try {
            _live->step(std::max(1u, steps));
            if (_live->iteration() % 20 == 0 || _live->is_finished()) _frustumsDirty = true;
        } catch (const std::exception& e) {
            set_error(error, 19, e.what());
            return nil;
        }
    }
    return [self currentSnapshot];
}

- (nullable IGSEvalResult *)evaluateSession:(NSError * _Nullable * _Nullable)error {
    std::lock_guard<std::recursive_mutex> lk(_mu);
    if (!_live) {
        set_error(error, 4, "Evaluation requires an active training session.");
        return nil;
    }
    try {
        const auto t0 = std::chrono::steady_clock::now();
        _live->trainer().flush_async();
        _rast->flush_pending_texture();
        auto eval_list = [&](const std::vector<igs_metal::ColmapView>& views,
                             float& outP, float& outS, NSInteger& outN) {
            double sp = 0.0, ss = 0.0;
            size_t cnt = 0;
            for (const auto& v : views) {
                @autoreleasepool {
                    auto h = _live->image_cache().acquire_full_res(*_ctx, v);
                    if (!h.img || !h.img->valid()) continue;
                    const igs_metal::MetalBuffer* mask_p = (h.mask && h.mask->valid()) ? h.mask : nullptr;
                    if (mask_p && h.valid_pixels == 0u) continue;
                    _rast->forward_training(v.camera, v.width, v.height, _live->background(), 1.0f,
                                            _live->trainer().pred_buf());
                    float p = 0.0f, s = 0.0f;
                    _live->trainer().eval_psnr_ssim(_live->trainer().pred_buf(), *h.img,
                                                    v.width, v.height, p, s, mask_p, h.valid_pixels);
                    sp += p; ss += s; ++cnt;
                }
            }
            outN = static_cast<NSInteger>(cnt);
            outP = (cnt > 0) ? static_cast<float>(sp / double(cnt)) : 0.0f;
            outS = (cnt > 0) ? static_cast<float>(ss / double(cnt)) : 0.0f;
        };
        IGSEvalResult* r = [[IGSEvalResult alloc] init];
        float tp = 0, ts = 0, ep = 0, es = 0;
        NSInteger tn = 0, en = 0;
        eval_list(_live->scene().train_views, tp, ts, tn);
        eval_list(_live->scene().test_views, ep, es, en);
        r.trainPSNR = tp; r.trainSSIM = ts; r.trainViews = tn;
        r.testPSNR = ep; r.testSSIM = es; r.testViews = en;
        r.elapsedSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return r;
    } catch (const std::exception& e) {
        set_error(error, 5, e.what());
        return nil;
    }
}

- (BOOL)handoffLiveToEdit:(NSError * _Nullable * _Nullable)error {
    std::lock_guard<std::recursive_mutex> lk(_mu);
    if (!_live) {
        if (_edit.has_base) return YES;
        set_error(error, 6, "No live training session to hand off.");
        return NO;
    }
    try {
        _live->trainer().flush_async();
        _rast->flush_pending_texture();
        const bool is_2d = _rast->is_2dgs();
        const float cbm = _rast->compact_box_mult();
        _model.compact_box_mult = cbm;
        // Propagate any refined camera poses & principal points from --opt_poses / --opt_pp.
        const auto& tv = _live->scene().train_views;
        if (tv.size() == _model.train_cameras.size()) {
            _trainPPs.resize(tv.size());
            for (size_t i = 0; i < tv.size(); ++i) {
                _model.train_cameras[i].position = tv[i].position;
                _model.train_cameras[i].rotation = tv[i].rotation;
                _trainPPs[i] = {tv[i].camera.cx_offset_frac, tv[i].camera.cy_offset_frac};
            }
        }
        igs_metal::OwnedGaussianData owned = read_rasterizer_owned(*_rast, is_2d);
        _live.reset();
        _cachedGTTex = nil;
        _cachedGTCamIndex = -1;
        _cachedGTW = 0;
        _cachedGTH = 0;

        _edit.init_from_owned(owned, cbm, _model.model_path);
        [self _uploadEditToRasterizer];
        _frustumsDirty = true;
        [self _syncAtomics];
        return YES;
    } catch (const std::exception& e) {
        set_error(error, 7, e.what());
        return NO;
    }
}

- (void)setCompactFP16:(BOOL)enabled {
    std::lock_guard<std::recursive_mutex> lk(_mu);
    _preferFP16 = enabled;
    if (_live || !_rast) return;
    if (enabled && !_rast->is_compact_fp16()) _rast->enable_compact_fp16();
    else if (!enabled && _rast->is_compact_fp16()) _rast->disable_compact_fp16();
    [self _syncAtomics];
}

- (void)closeScene {
    std::lock_guard<std::recursive_mutex> lk(_mu);
    if (_live) {
        _live->trainer().flush_async();
        _live.reset();
    }
    _edit.clear();
    if (_rast) _rast->clear();
    _cachedMeshValid = false;
    _cachedMeshKey.clear();
    _cachedMesh = igs_metal::TriangleMesh{};
    _model = igs::ModelFolder{};
    _trainPPs.clear();
    _trainImagePaths.clear();
    _useActiveTrainPP = false;
    _cachedGTTex = nil;
    _cachedGTCamIndex = -1;
    _cachedGTW = 0;
    _cachedGTH = 0;
    _hasScene = false;
    _hasSparsePreview = false;
    _sparsePoints.clear();
    _sparseDirty = true;
    _frustumsDirty = true;
    _frustumBuf = nil;
    _frustumCamCount = 0;
    _sparsePointBuf = nil;
    _sparsePointCount = 0;
    _cachedSupportByName.clear();
    _sceneName.clear();
    _camIndex = 0;
    [self _syncAtomics];
}

- (NSArray<NSString *> *)trainViewImagePaths {
    std::lock_guard<std::recursive_mutex> lk(_mu);
    if (_live) {
        const auto& tv = _live->scene().train_views;
        NSMutableArray<NSString*>* out = [NSMutableArray arrayWithCapacity:tv.size()];
        for (const auto& v : tv) {
            [out addObject:[NSString stringWithUTF8String:v.image_path.c_str()]];
        }
        return out;
    }
    NSMutableArray<NSString*>* out = [NSMutableArray arrayWithCapacity:_trainImagePaths.size()];
    for (const auto& p : _trainImagePaths) {
        [out addObject:[NSString stringWithUTF8String:p.c_str()]];
    }
    return out;
}

- (BOOL)renderToTexture:(id<MTLTexture>)texture
                  width:(uint32_t)width
                 height:(uint32_t)height
             renderMode:(NSInteger)renderMode
             splatScale:(float)splatScale
                frameMs:(double * _Nullable)outMs
                  error:(NSError * _Nullable * _Nullable)error {
    std::unique_lock<std::recursive_mutex> lk(_mu, std::try_to_lock);
    if (!lk.owns_lock()) {
        // Avoid stalling the UI thread while a background export or evaluation holds the engine lock.
        return NO;
    }
    if (!_hasScene || !_rast || width == 0 || height == 0 || !texture) {
        return NO;
    }
    try {
        if (_live) _live->trainer().flush_async();
        const IgsCamera ic = igs::camera_of(_cam.pose, static_cast<int>(width), static_cast<int>(height));
        igs_metal::CameraParams mcam = to_metal_camera(ic);
        if (_useActiveTrainPP && _camIndex >= 0) {
            const size_t ci = static_cast<size_t>(_camIndex);
            if (_live && ci < _live->scene().train_views.size()) {
                mcam.cx_offset_frac = _live->scene().train_views[ci].camera.cx_offset_frac;
                mcam.cy_offset_frac = _live->scene().train_views[ci].camera.cy_offset_frac;
            } else if (ci < _trainPPs.size()) {
                mcam.cx_offset_frac = _trainPPs[ci][0];
                mcam.cy_offset_frac = _trainPPs[ci][1];
            }
        }
        igs_metal::RenderTimings t{};
        if (renderMode == 1 && _rast->gaussian_count() > 0) {
            const float d_near = std::max(0.2f, float(0.25 * _model.cameras_extent));
            const float d_far = std::max(d_near + 1.0f, float(2.0 * _model.cameras_extent));
            t = _rast->render_depth_to_texture(mcam, width, height, d_near, d_far, splatScale,
                                               (__bridge void*)texture, nullptr);
        } else {
            // Handles gaussian_count() == 0 natively by clearing texture to background color.
            t = _rast->render_to_texture(mcam, width, height, _model.background, splatScale,
                                         (__bridge void*)texture, nullptr);
        }
        if (outMs) *outMs = t.total_ms;
        return YES;
    } catch (const std::exception& e) {
        set_error(error, 8, e.what());
        return NO;
    }
}

- (nullable id<MTLTexture>)gtTextureForCurrentCamera {
    return [self gtTextureForCurrentCameraWithWidth:0 height:0];
}

- (nullable id<MTLTexture>)gtTextureForCurrentCameraWithWidth:(uint32_t)reqW height:(uint32_t)reqH {
    std::unique_lock<std::recursive_mutex> lk(_mu, std::try_to_lock);
    if (!lk.owns_lock()) return nil;
    if (!_live || _live->scene().train_views.empty()) return nil;
    const NSInteger nv = static_cast<NSInteger>(_live->scene().train_views.size());
    const NSInteger idx = std::clamp<NSInteger>(_camIndex, 0, nv - 1);
    const auto& tv = _live->scene().train_views[static_cast<size_t>(idx)];
    const uint32_t dstW = (reqW > 0) ? reqW : tv.width;
    const uint32_t dstH = (reqH > 0) ? reqH : tv.height;
    if (_cachedGTTex && _cachedGTCamIndex == idx && _cachedGTW == dstW && _cachedGTH == dstH) {
        return _cachedGTTex;
    }
    try {
        auto h = _live->image_cache().acquire_full_res(*_ctx, tv);
        if (!h.img || !h.img->valid()) return nil;
        const uint32_t w = tv.width, hh = tv.height;
        const size_t plane = size_t(w) * size_t(hh);
        const uint8_t* src = h.img->data_as<uint8_t>();
        std::vector<uint8_t> srcBGRA(plane * 4u);
        for (size_t i = 0; i < plane; ++i) {
            srcBGRA[4 * i + 0] = src[2 * plane + i];
            srcBGRA[4 * i + 1] = src[plane + i];
            srcBGRA[4 * i + 2] = src[i];
            srcBGRA[4 * i + 3] = 255;
        }
        const uint8_t* uploadPtr = srcBGRA.data();
        std::vector<uint8_t> resampledBGRA;
        if (dstW != w || dstH != hh) {
            CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
            const CGBitmapInfo bmpInfo = static_cast<uint32_t>(kCGImageAlphaPremultipliedFirst) |
                                         static_cast<uint32_t>(kCGBitmapByteOrder32Little);
            CGContextRef srcCtx = CGBitmapContextCreate(
                srcBGRA.data(), w, hh, 8, size_t(w) * 4u, cs, bmpInfo);
            CGImageRef srcImg = srcCtx ? CGBitmapContextCreateImage(srcCtx) : nullptr;
            if (srcCtx) CGContextRelease(srcCtx);
            resampledBGRA.assign(size_t(dstW) * size_t(dstH) * 4u, 0);
            CGContextRef dstCtx = CGBitmapContextCreate(
                resampledBGRA.data(), dstW, dstH, 8, size_t(dstW) * 4u, cs, bmpInfo);
            CGColorSpaceRelease(cs);
            if (srcImg && dstCtx) {
                CGContextSetInterpolationQuality(dstCtx, kCGInterpolationHigh);
                CGContextDrawImage(dstCtx, CGRectMake(0, 0, dstW, dstH), srcImg);
                uploadPtr = resampledBGRA.data();
            }
            if (dstCtx) CGContextRelease(dstCtx);
            if (srcImg) CGImageRelease(srcImg);
        }
        id<MTLDevice> dev = (__bridge id<MTLDevice>)_ctx->mtl_device();
        MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                      width:dstW
                                                                                     height:dstH
                                                                                  mipmapped:NO];
        td.usage = MTLTextureUsageShaderRead;
        id<MTLTexture> tex = [dev newTextureWithDescriptor:td];
        if (!tex) return nil;
        [tex replaceRegion:MTLRegionMake2D(0, 0, dstW, dstH)
               mipmapLevel:0
                 withBytes:uploadPtr
               bytesPerRow:dstW * 4u];
        _cachedGTTex = tex;
        _cachedGTCamIndex = idx;
        _cachedGTW = dstW;
        _cachedGTH = dstH;
        return tex;
    } catch (...) {
        return nil;
    }
}

- (void)orbitDeltaX:(float)dx dy:(float)dy {
    std::lock_guard<std::recursive_mutex> lk(_mu);
    _useActiveTrainPP = false;
    const double sens = 0.0055;
    // Rotate camera position & orientation around _orbitTarget
    const auto& R = _cam.pose.rotation;
    const auto& p = _cam.pose.position;
    double rel[3] = {p[0] - _orbitTarget[0], p[1] - _orbitTarget[1], p[2] - _orbitTarget[2]};
    const double dist = std::max(0.05, std::sqrt(rel[0]*rel[0] + rel[1]*rel[1] + rel[2]*rel[2]));

    // Yaw around world up (_cam.up), pitch around camera right
    const auto yawR = mat3_from_axis_angle(1, -double(dx) * sens);
    const double r_yaw[3] = {
        yawR[0]*rel[0] + yawR[1]*rel[1] + yawR[2]*rel[2],
        yawR[3]*rel[0] + yawR[4]*rel[1] + yawR[5]*rel[2],
        yawR[6]*rel[0] + yawR[7]*rel[1] + yawR[8]*rel[2],
    };
    const std::array<double, 9> newR_yaw = mat3_mul(yawR, R);
    // Camera right vector = column 0 of newR_yaw
    const double ax = newR_yaw[0], ay = newR_yaw[3], az = newR_yaw[6];
    const double th = double(dy) * sens;
    const double c = std::cos(th), s = std::sin(th), omc = 1.0 - c;
    const std::array<double, 9> pitchR = {
        c + ax*ax*omc,      ax*ay*omc - az*s,   ax*az*omc + ay*s,
        ay*ax*omc + az*s,   c + ay*ay*omc,      ay*az*omc - ax*s,
        az*ax*omc - ay*s,   az*ay*omc + ax*s,   c + az*az*omc,
    };
    const double r_new[3] = {
        pitchR[0]*r_yaw[0] + pitchR[1]*r_yaw[1] + pitchR[2]*r_yaw[2],
        pitchR[3]*r_yaw[0] + pitchR[4]*r_yaw[1] + pitchR[5]*r_yaw[2],
        pitchR[6]*r_yaw[0] + pitchR[7]*r_yaw[1] + pitchR[8]*r_yaw[2],
    };
    const double nlen = std::sqrt(r_new[0]*r_new[0] + r_new[1]*r_new[1] + r_new[2]*r_new[2]);
    const double sc = (nlen > 1e-6) ? (dist / nlen) : 1.0;
    _cam.pose.position = {
        _orbitTarget[0] + r_new[0] * sc,
        _orbitTarget[1] + r_new[1] * sc,
        _orbitTarget[2] + r_new[2] * sc,
    };
    _cam.pose.rotation = mat3_mul(pitchR, newR_yaw);
}

- (void)panDeltaX:(float)dx dy:(float)dy {
    std::lock_guard<std::recursive_mutex> lk(_mu);
    _useActiveTrainPP = false;
    const auto& R = _cam.pose.rotation;
    const double scale = std::max(0.001, _model.cameras_extent * 0.0018);
    // Columns 0 (right) and 1 (down) of c2w
    const double mx = (-double(dx) * R[0] - double(dy) * R[1]) * scale;
    const double my = (-double(dx) * R[3] - double(dy) * R[4]) * scale;
    const double mz = (-double(dx) * R[6] - double(dy) * R[7]) * scale;
    _cam.pose.position[0] += mx; _cam.pose.position[1] += my; _cam.pose.position[2] += mz;
    _orbitTarget[0] += mx; _orbitTarget[1] += my; _orbitTarget[2] += mz;
}

- (void)zoomDelta:(float)delta {
    std::lock_guard<std::recursive_mutex> lk(_mu);
    _useActiveTrainPP = false;
    const double rel[3] = {
        _cam.pose.position[0] - _orbitTarget[0],
        _cam.pose.position[1] - _orbitTarget[1],
        _cam.pose.position[2] - _orbitTarget[2],
    };
    const double factor = std::clamp(std::exp(-double(delta) * 0.12), 0.7, 1.45);
    const double curD = std::sqrt(rel[0]*rel[0] + rel[1]*rel[1] + rel[2]*rel[2]);
    if (curD < 0.02 && factor < 1.0) return;
    _cam.pose.position = {
        _orbitTarget[0] + rel[0] * factor,
        _orbitTarget[1] + rel[1] * factor,
        _orbitTarget[2] + rel[2] * factor,
    };
}

- (void)flyForward:(float)forward right:(float)right up:(float)up dt:(float)dt fast:(BOOL)fast {
    std::lock_guard<std::recursive_mutex> lk(_mu);
    const auto prev = _cam.pose.position;
    _cam.move(forward, right, up, dt, fast);
    _orbitTarget[0] += (_cam.pose.position[0] - prev[0]);
    _orbitTarget[1] += (_cam.pose.position[1] - prev[1]);
    _orbitTarget[2] += (_cam.pose.position[2] - prev[2]);
}

- (void)turntableStepDt:(float)dt {
    [self orbitDeltaX:dt * 28.0f dy:0.0f];
}

- (igs::CameraEntry)_activeCameraEntryAtIndex:(size_t)idx {
    igs::CameraEntry e = _model.train_cameras[idx];
    if (_live && idx < _live->scene().train_views.size()) {
        const auto& v = _live->scene().train_views[idx];
        e.position = v.position;
        e.rotation = v.rotation;
        return e;
    }
    if (!_live && _edit.has_base) {
        return transform_camera_entry(e, _edit.cur.rot, _edit.cur.trans, double(_edit.cur.scale));
    }
    return e;
}

- (void)jumpToCameraIndex:(NSInteger)index {
    std::lock_guard<std::recursive_mutex> lk(_mu);
    if (_model.train_cameras.empty()) return;
    const NSInteger n = static_cast<NSInteger>(_model.train_cameras.size());
    _camIndex = ((index % n) + n) % n;
    const igs::CameraEntry e = [self _activeCameraEntryAtIndex:static_cast<size_t>(_camIndex)];
    _cam.set_pose(igs::pose_of_entry(e));
    _useActiveTrainPP = true;
    [self _resetOrbitTargetFromExtent];
    _cachedGTTex = nil;
    _cachedGTCamIndex = -1;
    _cachedGTW = 0;
    _cachedGTH = 0;
}

- (void)stepCameraDelta:(NSInteger)delta {
    [self jumpToCameraIndex:_camIndex + delta];
}

- (void)resetCamera {
    std::lock_guard<std::recursive_mutex> lk(_mu);
    if (!_model.train_cameras.empty()) {
        _camIndex = 0;
        const igs::CameraEntry e = [self _activeCameraEntryAtIndex:0];
        const double scaledExtent = (!_live && _edit.has_base)
            ? (_model.cameras_extent * double(_edit.cur.scale))
            : _model.cameras_extent;
        _cam.reset(e, scaledExtent);
        _useActiveTrainPP = true;
        [self _resetOrbitTargetFromExtent];
        _cachedGTTex = nil;
        _cachedGTCamIndex = -1;
        _cachedGTW = 0;
        _cachedGTH = 0;
    } else if (_edit.has_base) {
        const std::array<double, 3> c = {
            0.5 * (_edit.bmin[0] + _edit.bmax[0]),
            0.5 * (_edit.bmin[1] + _edit.bmax[1]),
            0.5 * (_edit.bmin[2] + _edit.bmax[2]),
        };
        igs::CameraEntry synth{};
        synth.width = 1280; synth.height = 720; synth.fx = 1000.0; synth.fy = 1000.0;
        synth.rotation = {1, 0, 0,  0, 1, 0,  0, 0, 1};
        synth.position = {c[0], c[1], c[2] - _model.cameras_extent * 1.4};
        _cam.reset(synth, _model.cameras_extent);
        _orbitTarget = c;
    }
}

- (void)setCameraFovY:(float)degrees {
    std::lock_guard<std::recursive_mutex> lk(_mu);
    const double rad = std::clamp<double>(degrees, 15.0, 120.0) * M_PI / 180.0;
    _cam.pose.tan_fovy = std::tan(rad * 0.5);
    _cam.pose.tan_fovx = 0.0;
}

- (BOOL)saveViewportPNGToPath:(NSString *)path
                        width:(uint32_t)width
                       height:(uint32_t)height
                   renderMode:(NSInteger)renderMode
                   splatScale:(float)splatScale
                        error:(NSError * _Nullable * _Nullable)error {
    std::lock_guard<std::recursive_mutex> lk(_mu);
    try {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)_ctx->mtl_device();
        MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                      width:width
                                                                                     height:height
                                                                                  mipmapped:NO];
        td.usage = MTLTextureUsageShaderWrite | MTLTextureUsageShaderRead;
        id<MTLTexture> tex = [dev newTextureWithDescriptor:td];
        if (![self renderToTexture:tex width:width height:height renderMode:renderMode
                        splatScale:splatScale frameMs:nullptr error:error]) {
            return NO;
        }
        std::vector<uint8_t> bgra(size_t(width) * size_t(height) * 4u);
        [tex getBytes:bgra.data()
          bytesPerRow:width * 4u
           fromRegion:MTLRegionMake2D(0, 0, width, height)
          mipmapLevel:0];
        write_png_bgra([path UTF8String], bgra, width, height);
        return YES;
    } catch (const std::exception& e) {
        set_error(error, 9, e.what());
        return NO;
    }
}

- (IGSSceneBounds *)sceneBounds {
    std::lock_guard<std::recursive_mutex> lk(_mu);
    IGSSceneBounds* b = [[IGSSceneBounds alloc] init];
    if (_edit.has_base) {
        b.minX = _edit.bmin[0]; b.minY = _edit.bmin[1]; b.minZ = _edit.bmin[2];
        b.maxX = _edit.bmax[0]; b.maxY = _edit.bmax[1]; b.maxZ = _edit.bmax[2];
        b.aliveCount = static_cast<NSInteger>(_edit.alive_count());
        b.totalCount = static_cast<NSInteger>(_edit.base_count);
    } else {
        const float e = static_cast<float>(_model.cameras_extent > 0 ? _model.cameras_extent : 1.0);
        b.minX = -e; b.minY = -e; b.minZ = -e;
        b.maxX = e; b.maxY = e; b.maxZ = e;
        b.aliveCount = _rast ? static_cast<NSInteger>(_rast->gaussian_count()) : 0;
        b.totalCount = b.aliveCount;
    }
    const float dx = b.maxX - b.minX, dy = b.maxY - b.minY, dz = b.maxZ - b.minZ;
    b.extent = std::max(0.1f, std::sqrt(dx*dx + dy*dy + dz*dz));
    return b;
}

- (void)cropBoxMinX:(float)minX minY:(float)minY minZ:(float)minZ
               maxX:(float)maxX maxY:(float)maxY maxZ:(float)maxZ
         keepInside:(BOOL)keepInside {
    std::lock_guard<std::recursive_mutex> lk(_mu);
    if (!_edit.has_base || _live) return;
    _edit.push_undo();
    for (uint32_t i = 0; i < _edit.base_count; ++i) {
        if (!_edit.cur.alive[i]) continue;
        const float x = _edit.cur_xyz[3 * i + 0];
        const float y = _edit.cur_xyz[3 * i + 1];
        const float z = _edit.cur_xyz[3 * i + 2];
        const bool in = (x >= minX && x <= maxX && y >= minY && y <= maxY && z >= minZ && z <= maxZ);
        if (keepInside ? !in : in) _edit.cur.alive[i] = 0u;
    }
    _edit.recompute_bounds();
    [self _uploadEditToRasterizer];
}

- (void)cropSphereCenterX:(float)cx cy:(float)cy cz:(float)cz
                   radius:(float)radius
               keepInside:(BOOL)keepInside {
    std::lock_guard<std::recursive_mutex> lk(_mu);
    if (!_edit.has_base || _live) return;
    _edit.push_undo();
    const float r2 = radius * radius;
    for (uint32_t i = 0; i < _edit.base_count; ++i) {
        if (!_edit.cur.alive[i]) continue;
        const float dx = _edit.cur_xyz[3 * i + 0] - cx;
        const float dy = _edit.cur_xyz[3 * i + 1] - cy;
        const float dz = _edit.cur_xyz[3 * i + 2] - cz;
        const bool in = (dx*dx + dy*dy + dz*dz) <= r2;
        if (keepInside ? !in : in) _edit.cur.alive[i] = 0u;
    }
    _edit.recompute_bounds();
    [self _uploadEditToRasterizer];
}

- (void)autoLevelPCA {
    std::lock_guard<std::recursive_mutex> lk(_mu);
    if (!_edit.has_base || _live) return;
    _edit.push_undo();
    const auto Rlvl = compute_auto_level_rot(_edit.cur_xyz, _edit.cur.alive, _model.train_cameras);
    _edit.cur.rot = mat3_mul(Rlvl, _edit.cur.rot);
    const auto nt = rotate_vec_by_mat3(Rlvl, _edit.cur.trans[0], _edit.cur.trans[1], _edit.cur.trans[2]);
    _edit.cur.trans = {nt[0], nt[1], nt[2]};
    _edit.recompute_bounds();
    _frustumsDirty = true;
    [self _resetOrbitTargetFromEditBounds];
    [self _uploadEditToRasterizer];
}

- (void)recenterScene {
    std::lock_guard<std::recursive_mutex> lk(_mu);
    if (!_edit.has_base || _live) return;
    _edit.push_undo();
    double mx = 0, my = 0, mz = 0;
    size_t n = 0;
    for (uint32_t i = 0; i < _edit.base_count; ++i) {
        if (!_edit.cur.alive[i]) continue;
        mx += _edit.cur_xyz[3 * i + 0];
        my += _edit.cur_xyz[3 * i + 1];
        mz += _edit.cur_xyz[3 * i + 2];
        ++n;
    }
    if (n > 0) {
        _edit.cur.trans[0] -= mx / double(n);
        _edit.cur.trans[1] -= my / double(n);
        _edit.cur.trans[2] -= mz / double(n);
    }
    _edit.recompute_bounds();
    _frustumsDirty = true;
    [self _resetOrbitTargetFromEditBounds];
    [self _uploadEditToRasterizer];
}

- (void)scaleSceneBy:(float)factor {
    std::lock_guard<std::recursive_mutex> lk(_mu);
    if (!_edit.has_base || _live || factor <= 0.0f) return;
    _edit.push_undo();
    _edit.cur.scale *= factor;
    _edit.cur.trans[0] *= factor;
    _edit.cur.trans[1] *= factor;
    _edit.cur.trans[2] *= factor;
    _edit.recompute_bounds();
    _frustumsDirty = true;
    [self _resetOrbitTargetFromEditBounds];
    [self _uploadEditToRasterizer];
}

- (void)rotateSceneAxis:(NSInteger)axis degrees:(float)degrees {
    std::lock_guard<std::recursive_mutex> lk(_mu);
    if (!_edit.has_base || _live) return;
    _edit.push_undo();
    const auto dR = mat3_from_axis_angle(axis, double(degrees) * M_PI / 180.0);
    _edit.cur.rot = mat3_mul(dR, _edit.cur.rot);
    const auto nt = rotate_vec_by_mat3(dR, _edit.cur.trans[0], _edit.cur.trans[1], _edit.cur.trans[2]);
    _edit.cur.trans = {nt[0], nt[1], nt[2]};
    _edit.recompute_bounds();
    _frustumsDirty = true;
    [self _resetOrbitTargetFromEditBounds];
    [self _uploadEditToRasterizer];
}

- (BOOL)decimateToCount:(uint32_t)targetCount error:(NSError * _Nullable * _Nullable)error {
    std::lock_guard<std::recursive_mutex> lk(_mu);
    if (!_edit.has_base || _live) {
        set_error(error, 10, "Decimation is available in Edit mode.");
        return NO;
    }
    try {
        igs_metal::OwnedGaussianData curData;
        _edit.build_transformed(curData);
        if (targetCount == 0 || targetCount >= curData.count) return YES;
        igs_metal::OwnedGaussianData dec;
        igs_metal::decimate_gaussians(make_export_view(curData), targetCount, dec, _ctx.get());
        // Bake the accumulated edit similarity transform into stored cameras before resetting _edit.cur to identity.
        const auto bakedR = _edit.cur.rot;
        const auto bakedT = _edit.cur.trans;
        const double bakedS = double(_edit.cur.scale);
        for (auto& ce : _model.train_cameras) ce = transform_camera_entry(ce, bakedR, bakedT, bakedS);
        for (auto& ce : _model.test_cameras)  ce = transform_camera_entry(ce, bakedR, bakedT, bakedS);
        _model.cameras_extent *= bakedS;
        _edit.init_from_owned(dec, _edit.compact_box_mult, _edit.source_path);
        [self _uploadEditToRasterizer];
        [self _syncAtomics];
        return YES;
    } catch (const std::exception& e) {
        set_error(error, 11, e.what());
        return NO;
    }
}

- (void)undoEdit {
    std::lock_guard<std::recursive_mutex> lk(_mu);
    if (!_edit.has_base || _edit.undo_stack.empty() || _live) return;
    _edit.redo_stack.push_back(_edit.cur);
    _edit.cur = std::move(_edit.undo_stack.back());
    _edit.undo_stack.pop_back();
    _edit.recompute_bounds();
    _frustumsDirty = true;
    [self _uploadEditToRasterizer];
}

- (void)redoEdit {
    std::lock_guard<std::recursive_mutex> lk(_mu);
    if (!_edit.has_base || _edit.redo_stack.empty() || _live) return;
    _edit.undo_stack.push_back(_edit.cur);
    _edit.cur = std::move(_edit.redo_stack.back());
    _edit.redo_stack.pop_back();
    _edit.recompute_bounds();
    _frustumsDirty = true;
    [self _uploadEditToRasterizer];
}

- (igs_metal::OwnedGaussianData)_gatherForExportWithDecimate:(uint32_t)dec {
    igs_metal::OwnedGaussianData src;
    if (_live) {
        _live->trainer().flush_async();
        _rast->flush_pending_texture();
        src = read_rasterizer_owned(*_rast, _rast->is_2dgs());
    } else if (_edit.has_base) {
        _edit.build_transformed(src);
    } else {
        throw std::runtime_error("No scene loaded for export.");
    }
    if (dec > 0 && dec < src.count) {
        igs_metal::OwnedGaussianData d;
        igs_metal::decimate_gaussians(make_export_view(src), dec, d, _ctx.get());
        return d;
    }
    return src;
}

- (IGSExportResult *)_makeExportResultPath:(const std::string&)path
                                   startT:(std::chrono::steady_clock::time_point)t0
                                    count:(NSInteger)count
                                  summary:(const std::string&)summary {
    IGSExportResult* r = [[IGSExportResult alloc] init];
    r.outputPath = [NSString stringWithUTF8String:path.c_str()];
    r.elapsedSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    r.gaussianCount = count;
    std::error_code ec;
    const auto sz = fs::file_size(path, ec);
    r.fileSizeBytes = ec ? 0 : static_cast<uint64_t>(sz);
    r.summary = [NSString stringWithUTF8String:summary.c_str()];
    return r;
}

- (nullable IGSExportResult *)exportSOGToPath:(NSString *)path
                                  paletteSize:(uint32_t)paletteSize
                                decimateCount:(uint32_t)decimateCount
                                        error:(NSError * _Nullable * _Nullable)error {
    std::lock_guard<std::recursive_mutex> lk(_mu);
    try {
        const auto t0 = std::chrono::steady_clock::now();
        const std::string outP([path UTF8String]);
        const auto parent = fs::path(outP).parent_path();
        if (!parent.empty()) fs::create_directories(parent);
        const igs_metal::OwnedGaussianData data = [self _gatherForExportWithDecimate:decimateCount];
        igs_metal::SogExportOptions opts{};
        opts.sh_palette_size = paletteSize;
        opts.gpu_ctx = _ctx.get();
        igs_metal::export_sog(outP, make_export_view(data), opts);
        return [self _makeExportResultPath:outP startT:t0 count:data.count
                                   summary:"PlayCanvas SOG v3 (GPU k-means)"];
    } catch (const std::exception& e) {
        set_error(error, 12, e.what());
        return nil;
    }
}

- (nullable IGSExportResult *)exportSPZToPath:(NSString *)path
                               fractionalBits:(uint8_t)fractionalBits
                                decimateCount:(uint32_t)decimateCount
                                        error:(NSError * _Nullable * _Nullable)error {
    std::lock_guard<std::recursive_mutex> lk(_mu);
    try {
        const auto t0 = std::chrono::steady_clock::now();
        const std::string outP([path UTF8String]);
        const auto parent = fs::path(outP).parent_path();
        if (!parent.empty()) fs::create_directories(parent);
        const igs_metal::OwnedGaussianData data = [self _gatherForExportWithDecimate:decimateCount];
        igs_metal::export_spz(outP, make_export_view(data), fractionalBits == 0 ? 12 : fractionalBits);
        return [self _makeExportResultPath:outP startT:t0 count:data.count
                                   summary:"Scaniverse SPZ v2"];
    } catch (const std::exception& e) {
        set_error(error, 13, e.what());
        return nil;
    }
}

- (nullable IGSExportResult *)exportSplatToPath:(NSString *)path
                                  decimateCount:(uint32_t)decimateCount
                                          error:(NSError * _Nullable * _Nullable)error {
    std::lock_guard<std::recursive_mutex> lk(_mu);
    try {
        const auto t0 = std::chrono::steady_clock::now();
        const std::string outP([path UTF8String]);
        const auto parent = fs::path(outP).parent_path();
        if (!parent.empty()) fs::create_directories(parent);
        const igs_metal::OwnedGaussianData data = [self _gatherForExportWithDecimate:decimateCount];
        igs_metal::export_splat(outP, make_export_view(data));
        return [self _makeExportResultPath:outP startT:t0 count:data.count
                                   summary:"Web-viewer .splat (32 B/G)"];
    } catch (const std::exception& e) {
        set_error(error, 14, e.what());
        return nil;
    }
}

- (nullable IGSExportResult *)exportPLYCheckpointToDir:(NSString *)pathOrDir
                                                 error:(NSError * _Nullable * _Nullable)error {
    std::lock_guard<std::recursive_mutex> lk(_mu);
    try {
        const auto t0 = std::chrono::steady_clock::now();
        const std::string target([pathOrDir UTF8String]);
        if (_live) {
            _live->save_checkpoint(target);
            const std::string plyPath = target + "/point_cloud/iteration_" +
                                        std::to_string(_live->iteration()) + "/point_cloud.ply";
            return [self _makeExportResultPath:plyPath startT:t0 count:_live->gaussian_count()
                                       summary:"Full InstantGS checkpoint (PLY + cameras + config)"];
        }
        const igs_metal::OwnedGaussianData data = [self _gatherForExportWithDecimate:0];
        fs::path tp(target);
        const std::string outPly = (to_lower(tp.extension().string()) == ".ply")
            ? target
            : (tp / "scene_edited.ply").string();
        write_ply_file(outPly, make_export_view(data));
        return [self _makeExportResultPath:outPly startT:t0 count:data.count
                                   summary:"Standalone 3DGS PLY"];
    } catch (const std::exception& e) {
        set_error(error, 15, e.what());
        return nil;
    }
}

- (nullable IGSExportResult *)exportMeshToPath:(NSString *)path
                                        config:(IGSMeshExportConfig *)config
                                         error:(NSError * _Nullable * _Nullable)error {
    std::lock_guard<std::recursive_mutex> lk(_mu);
    if (!_hasScene || _rast->gaussian_count() == 0) {
        set_error(error, 16, "No scene loaded for mesh export.");
        return nil;
    }
    if (_model.train_cameras.empty()) {
        set_error(error, 17, "Mesh export requires camera poses (train a scene or open an InstantGS model folder).");
        return nil;
    }
    try {
        const auto t0 = std::chrono::steady_clock::now();
        if (_live) _live->trainer().flush_async();
        _rast->flush_pending_texture();

        std::vector<igs_metal::CameraParams> mcams;
        std::vector<uint32_t> mw, mh;
        mcams.reserve(_model.train_cameras.size());
        mw.reserve(_model.train_cameras.size());
        mh.reserve(_model.train_cameras.size());

        for (size_t i = 0; i < _model.train_cameras.size(); ++i) {
            const igs::CameraEntry etx = [self _activeCameraEntryAtIndex:i];
            const int ew = std::max(1, etx.width);
            const int eh = std::max(1, etx.height);
            const float sc = (std::max(ew, eh) > 640) ? (640.0f / float(std::max(ew, eh))) : 1.0f;
            const uint32_t rwm = std::max(16u, static_cast<uint32_t>(std::lround(float(ew) * sc)));
            const uint32_t rhm = std::max(16u, static_cast<uint32_t>(std::lround(float(eh) * sc)));
            int iwm = static_cast<int>(rwm), ihm = static_cast<int>(rhm);
            const IgsCamera ic = igs::camera_from_entry(etx, iwm, ihm);
            igs_metal::CameraParams mcam = to_metal_camera(ic);
            if (_live && i < _live->scene().train_views.size()) {
                mcam.cx_offset_frac = _live->scene().train_views[i].camera.cx_offset_frac;
                mcam.cy_offset_frac = _live->scene().train_views[i].camera.cy_offset_frac;
            } else if (i < _trainPPs.size()) {
                mcam.cx_offset_frac = _trainPPs[i][0];
                mcam.cy_offset_frac = _trainPPs[i][1];
            }
            mcams.push_back(mcam);
            mw.push_back(rwm);
            mh.push_back(rhm);
        }

        igs_metal::TSDFExtractConfig mcfg{};
        mcfg.resolution = config.resolution > 0 ? config.resolution : 192;
        mcfg.max_views = config.maxViews > 0 ? config.maxViews : 48;
        mcfg.target_faces = config.targetFaces;
        mcfg.bake_texture = config.bakeTexture;
        mcfg.photo_project = config.photoProject;
        mcfg.photo_views = config.photoViews > 0 ? config.photoViews : 32;
        mcfg.atlas_res = config.atlasRes > 0 ? config.atlasRes : 2048;
        mcfg.bg = _model.background;

        std::ostringstream key_ss;
        key_ss << _sceneName << "|" << _rast->gaussian_count() << "|"
               << (_live ? _live->iteration() : 0u) << "|"
               << _edit.alive_count() << "|" << _edit.base_count << "|"
               << _edit.cur.scale << "|"
               << _edit.cur.trans[0] << "," << _edit.cur.trans[1] << "," << _edit.cur.trans[2] << "|"
               << _edit.cur.rot[0] << "," << _edit.cur.rot[4] << "," << _edit.cur.rot[8] << "|"
               << mcfg.resolution << "|" << mcfg.max_views << "|" << mcfg.target_faces << "|"
               << mcfg.bake_texture << "|" << mcfg.photo_project << "|" << mcfg.photo_views << "|"
               << mcfg.atlas_res << "|" << mcams.size();
        for (size_t i = 0; i < mcams.size(); ++i) {
            key_ss << "|" << mcams[i].campos[0] << "," << mcams[i].campos[1] << "," << mcams[i].campos[2]
                   << "," << mcams[i].cx_offset_frac << "," << mcams[i].cy_offset_frac;
        }
        const std::string cacheKey = key_ss.str();

        if (!_cachedMeshValid || _cachedMeshKey != cacheKey) {
            CompactRestoreGuard guard(*_rast);
            std::vector<igs_metal::ViewImageCache::Handle> pv_handles;
            std::vector<igs_metal::PhotoBakeView> pviews;
            if (_live && !_live->scene().train_views.empty() && mcfg.bake_texture && mcfg.photo_project) {
                const auto& tviews = _live->scene().train_views;
                const uint32_t nv = static_cast<uint32_t>(tviews.size());
                const uint32_t ns = std::min(nv, std::max(1u, mcfg.photo_views));
                pv_handles.reserve(ns);
                pviews.reserve(ns);
                for (uint32_t s = 0; s < ns; ++s) {
                    const uint32_t vi = (ns == 1u) ? 0u : static_cast<uint32_t>((uint64_t(s) * (nv - 1u)) / (ns - 1u));
                    const auto& tv = tviews[vi];
                    auto h = _live->image_cache().acquire_full_res(*_ctx, tv);
                    if (!h.img || !h.img->valid()) continue;
                    igs_metal::PhotoBakeView pv{};
                    pv.cam = tv.camera;
                    pv.width = tv.width;
                    pv.height = tv.height;
                    pv.rgb_chw_u8 = h.img->data_as<uint8_t>();
                    pv.mask_u8 = (h.mask && h.mask->valid()) ? h.mask->data_as<uint8_t>() : nullptr;
                    pv_handles.push_back(std::move(h));
                    pviews.push_back(pv);
                }
            }

            _cachedMesh = igs_metal::extract_tsdf_mesh(
                *_ctx, *_rast, mcams, mw, mh, mcfg, pviews.empty() ? nullptr : &pviews);
            pv_handles.clear();
            if (_cachedMesh.faces.empty()) {
                _cachedMeshValid = false;
                throw std::runtime_error("TSDF mesh extraction produced 0 faces.");
            }
            _cachedMeshKey = cacheKey;
            _cachedMeshValid = true;
        }
        const auto& mesh = _cachedMesh;
        const std::string outP([path UTF8String]);
        const auto parent = fs::path(outP).parent_path();
        if (!parent.empty()) fs::create_directories(parent);
        igs_metal::export_mesh_auto(outP, mesh);

        std::ostringstream oss;
        oss << mesh.faces.size() << " tris · " << mesh.positions.size() << " verts";
        if (mcfg.bake_texture && !mesh.texture_encoded.empty()) {
            oss << " · " << mcfg.atlas_res << "² " << (mcfg.photo_project ? "photo" : "TSDF") << " atlas";
        }
        IGSExportResult* r = [self _makeExportResultPath:outP startT:t0
                                                   count:static_cast<NSInteger>(_rast->gaussian_count())
                                                 summary:oss.str()];
        r.faceCount = static_cast<NSInteger>(mesh.faces.size());
        r.vertexCount = static_cast<NSInteger>(mesh.positions.size());
        return r;
    } catch (const std::exception& e) {
        set_error(error, 18, e.what());
        return nil;
    }
}

- (nullable IGSExportResult *)exportTurntableMP4ToPath:(NSString *)path
                                                 width:(uint32_t)width
                                                height:(uint32_t)height
                                                frames:(uint32_t)numFrames
                                                   fps:(uint32_t)fps
                                                 error:(NSError * _Nullable * _Nullable)error {
    std::lock_guard<std::recursive_mutex> lk(_mu);
    if (![self hasScene] || !_rast) {
        set_error(error, 40, "No scene loaded to export turntable MP4.");
        return nil;
    }
    const uint32_t W = std::max(64u, (width + 1u) & ~1u);
    const uint32_t H = std::max(64u, (height + 1u) & ~1u);
    const uint32_t N = std::max(2u, numFrames);
    const uint32_t FPS = std::max(1u, fps);
    const auto t0 = std::chrono::steady_clock::now();

    const std::string outP([path UTF8String]);
    const fs::path dst(outP);
    if (!dst.parent_path().empty()) {
        std::error_code ec;
        fs::create_directories(dst.parent_path(), ec);
    }
    std::error_code rm_ec;
    fs::remove(dst, rm_ec);

    if (_live) {
        _live->trainer().flush_async();
    }

    NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:outP.c_str()]];
    NSError* wErr = nil;
    AVAssetWriter* writer = [AVAssetWriter assetWriterWithURL:url fileType:AVFileTypeMPEG4 error:&wErr];
    if (!writer || wErr) {
        set_error(error, 41, wErr ? [wErr.localizedDescription UTF8String] : "Failed creating AVAssetWriter.");
        return nil;
    }
    NSDictionary* settings = @{
        AVVideoCodecKey: AVVideoCodecTypeH264,
        AVVideoWidthKey: @(W),
        AVVideoHeightKey: @(H),
    };
    AVAssetWriterInput* input = [AVAssetWriterInput assetWriterInputWithMediaType:AVMediaTypeVideo outputSettings:settings];
    input.expectsMediaDataInRealTime = NO;
    NSDictionary* pbAttrs = @{
        (__bridge NSString*)kCVPixelBufferPixelFormatTypeKey: @(kCVPixelFormatType_32BGRA),
        (__bridge NSString*)kCVPixelBufferWidthKey: @(W),
        (__bridge NSString*)kCVPixelBufferHeightKey: @(H),
    };
    AVAssetWriterInputPixelBufferAdaptor* adaptor =
        [AVAssetWriterInputPixelBufferAdaptor assetWriterInputPixelBufferAdaptorWithAssetWriterInput:input
                                                                        sourcePixelBufferAttributes:pbAttrs];
    if (![writer canAddInput:input]) {
        set_error(error, 42, "AVAssetWriter cannot add H.264 video input.");
        return nil;
    }
    [writer addInput:input];
    if (![writer startWriting]) {
        set_error(error, 43, writer.error ? [writer.error.localizedDescription UTF8String] : "AVAssetWriter startWriting failed.");
        return nil;
    }
    [writer startSessionAtSourceTime:kCMTimeZero];

    const auto origPose = _cam.pose;
    const BOOL origUsePP = _useActiveTrainPP;
    _useActiveTrainPP = NO;
    const double rel0[3] = {
        origPose.position[0] - _orbitTarget[0],
        origPose.position[1] - _orbitTarget[1],
        origPose.position[2] - _orbitTarget[2],
    };
    id<MTLDevice> dev = (__bridge id<MTLDevice>)_ctx->mtl_device();
    MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                  width:W
                                                                                 height:H
                                                                              mipmapped:NO];
    td.usage = MTLTextureUsageShaderWrite | MTLTextureUsageShaderRead;
    id<MTLTexture> tex = [dev newTextureWithDescriptor:td];
    try {
        for (uint32_t i = 0; i < N; ++i) {
            @autoreleasepool {
                const double angle = (2.0 * M_PI * double(i)) / double(N);
                const auto yawR = mat3_from_axis_angle(1, angle);
                const double r_new[3] = {
                    yawR[0]*rel0[0] + yawR[1]*rel0[1] + yawR[2]*rel0[2],
                    yawR[3]*rel0[0] + yawR[4]*rel0[1] + yawR[5]*rel0[2],
                    yawR[6]*rel0[0] + yawR[7]*rel0[1] + yawR[8]*rel0[2],
                };
                _cam.pose.position = {
                    _orbitTarget[0] + r_new[0],
                    _orbitTarget[1] + r_new[1],
                    _orbitTarget[2] + r_new[2],
                };
                _cam.pose.rotation = mat3_mul(yawR, origPose.rotation);
                NSError* rErr = nil;
                if (![self renderToTexture:tex width:W height:H renderMode:0 splatScale:1.0f frameMs:nullptr error:&rErr]) {
                    throw std::runtime_error(rErr ? [rErr.localizedDescription UTF8String] : "renderToTexture failed");
                }

                while (!input.readyForMoreMediaData && writer.status == AVAssetWriterStatusWriting) {
                    usleep(1000);
                }
                if (writer.status != AVAssetWriterStatusWriting) {
                    throw std::runtime_error(writer.error ? [writer.error.localizedDescription UTF8String] : "AVAssetWriter aborted");
                }
                CVPixelBufferRef pb = nullptr;
                CVReturn cvr = CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, adaptor.pixelBufferPool, &pb);
                if (cvr != kCVReturnSuccess || !pb) {
                    cvr = CVPixelBufferCreate(kCFAllocatorDefault, W, H, kCVPixelFormatType_32BGRA, (__bridge CFDictionaryRef)pbAttrs, &pb);
                }
                if (cvr != kCVReturnSuccess || !pb) {
                    throw std::runtime_error("Failed allocating CVPixelBuffer for MP4 frame");
                }
                CVPixelBufferLockBaseAddress(pb, 0);
                [tex getBytes:CVPixelBufferGetBaseAddress(pb)
                  bytesPerRow:CVPixelBufferGetBytesPerRow(pb)
                   fromRegion:MTLRegionMake2D(0, 0, W, H)
                  mipmapLevel:0];
                CVPixelBufferUnlockBaseAddress(pb, 0);
                const CMTime pts = CMTimeMake(i, FPS);
                const BOOL appended = [adaptor appendPixelBuffer:pb withPresentationTime:pts];
                CVPixelBufferRelease(pb);
                if (!appended) {
                    throw std::runtime_error(writer.error ? [writer.error.localizedDescription UTF8String] : "appendPixelBuffer failed");
                }
            }
        }
        _cam.pose = origPose;
        _useActiveTrainPP = origUsePP;
    } catch (const std::exception& e) {
        _cam.pose = origPose;
        _useActiveTrainPP = origUsePP;
        [writer cancelWriting];
        set_error(error, 44, e.what());
        return nil;
    }

    [input markAsFinished];
    dispatch_semaphore_t sem = dispatch_semaphore_create(0);
    [writer finishWritingWithCompletionHandler:^{ dispatch_semaphore_signal(sem); }];
    dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
    if (writer.status != AVAssetWriterStatusCompleted) {
        set_error(error, 45, writer.error ? [writer.error.localizedDescription UTF8String] : "AVAssetWriter finishWriting failed.");
        return nil;
    }
    std::ostringstream oss;
    oss << W << "x" << H << " · " << N << "f @ " << FPS << "fps";
    return [self _makeExportResultPath:outP startT:t0
                                 count:static_cast<NSInteger>(_rast->gaussian_count())
                               summary:oss.str()];
}

// MARK: - Wave 24: Per-Photo Diagnostics, Sparse Preview, 3D Frustums & Picking

+ (NSArray<IGSPhotoDiagnostic *> *)inspectColmapDiagnosticsAtPath:(NSString *)datasetDir
                                                  inputImagePaths:(nullable NSArray<NSString *> *)inputPaths
                                                  sharpnessByName:(nullable NSDictionary<NSString *, NSNumber *> *)sharpnessByName
                                            minFeatureDistByName:(nullable NSDictionary<NSString *, NSNumber *> *)minDistByName {
    NSMutableArray<IGSPhotoDiagnostic*>* results = [NSMutableArray array];
    if (!datasetDir || datasetDir.length == 0) return results;
    const fs::path root([datasetDir UTF8String]);
    fs::path sparseDir;
    bool isBin = true;
    const bool hasSparse = find_sparse_dir_studio(root, sparseDir, isBin);

    std::vector<RegisteredImageMeta> regList;
    if (hasSparse) {
        read_colmap_images_studio(sparseDir, isBin, regList);
    }

    // Build lookup tables for registered images by filename & stem.
    std::unordered_map<std::string, size_t> regByName;
    std::unordered_map<std::string, size_t> regByStem;
    for (size_t i = 0; i < regList.size(); ++i) {
        const fs::path rp(regList[i].name);
        regByName[rp.filename().string()] = i;
        regByStem[rp.stem().string()] = i;
    }

    // Optional ColmapSparse original_name -> 000001.jpg mapping.
    const auto csMap = load_cs_name_map_studio(root);

    // Optional Plinth EXIF EV100 exposure map.
    std::unordered_map<std::string, double> evByName;
    std::unordered_map<std::string, double> evByStem;
    load_plinth_exposure_map_studio(root, evByName, evByStem);

    // Build candidate image list from inputPaths or datasetDir/images.
    std::vector<std::string> allPaths;
    if (inputPaths && inputPaths.count > 0) {
        for (NSString* s in inputPaths) {
            if (s.length > 0) allPaths.push_back([s UTF8String]);
        }
    } else {
        fs::path imgDir = fs::is_directory(root / "images") ? (root / "images")
                        : (fs::is_directory(root / "images_2") ? (root / "images_2") : root);
        if (fs::is_directory(imgDir)) {
            for (const auto& entry : fs::directory_iterator(imgDir)) {
                if (!entry.is_regular_file()) continue;
                const std::string ext = to_lower(entry.path().extension().string());
                const std::string fn = entry.path().filename().string();
                if (is_image_ext(ext) && !igs_metal::is_plinth_sidecar_depth_file(fn)) {
                    allPaths.push_back(entry.path().string());
                }
            }
            std::sort(allPaths.begin(), allPaths.end());
        }
    }
    if (allPaths.empty() && !regList.empty()) {
        for (const auto& m : regList) {
            allPaths.push_back((root / "images" / m.name).string());
        }
    }

    // Compute per-photo EV100 values (prefer plinth_meta.json, else probe EXIF directly on local file).
    std::vector<double> evs(allPaths.size(), 0.0);
    std::vector<uint8_t> hasEv(allPaths.size(), 0u);
    std::vector<double> validEvs;
    for (size_t i = 0; i < allPaths.size(); ++i) {
        const fs::path p(allPaths[i]);
        const std::string fn = p.filename().string();
        const std::string st = p.stem().string();
        double ev = 0.0;
        bool ok = false;
        if (auto it = evByName.find(fn); it != evByName.end()) { ev = it->second; ok = true; }
        else if (auto it = evByStem.find(st); it != evByStem.end()) { ev = it->second; ok = true; }
        else if (fs::is_regular_file(p)) {
            const auto m = igs_metal::probe_heic_capture(p.string());
            if (m.has_exposure && std::isfinite(m.ev100)) { ev = m.ev100; ok = true; }
        }
        if (ok) {
            evs[i] = ev;
            hasEv[i] = 1u;
            validEvs.push_back(ev);
        }
    }
    double evRef = 0.0;
    bool hasEvSpread = false;
    if (validEvs.size() >= 2) {
        std::sort(validEvs.begin(), validEvs.end());
        evRef = validEvs[validEvs.size() / 2u];
        hasEvSpread = (validEvs.back() - validEvs.front()) >= 0.05;
    }

    // Optional 10th-percentile sharpness threshold when >= 8 scores are supplied.
    double sharpThr = 15.0;
    if (sharpnessByName && sharpnessByName.count >= 8) {
        std::vector<double> sc;
        sc.reserve(sharpnessByName.count);
        for (NSString* k in sharpnessByName) sc.push_back([sharpnessByName[k] doubleValue]);
        std::sort(sc.begin(), sc.end());
        sharpThr = std::max(15.0, sc[sc.size() / 10u]);
    }

    for (size_t i = 0; i < allPaths.size(); ++i) {
        const fs::path p(allPaths[i]);
        const std::string fn = p.filename().string();
        const std::string st = p.stem().string();
        IGSPhotoDiagnostic* d = [[IGSPhotoDiagnostic alloc] init];
        d.imagePath = [NSString stringWithUTF8String:allPaths[i].c_str()];
        d.fileName = [NSString stringWithUTF8String:fn.c_str()];

        float gain = 1.0f;
        if (hasEv[i] && hasEvSpread) {
            gain = std::clamp(static_cast<float>(std::exp2(evs[i] - evRef)), 0.35f, 2.85f);
        }
        d.exposureGain = gain;

        // Resolve registration index (directly, by stem, or via ColmapSparse name map).
        size_t regIdx = SIZE_MAX;
        if (auto it = regByName.find(fn); it != regByName.end()) {
            regIdx = it->second;
        } else if (auto it = csMap.find(fn); it != csMap.end()) {
            const fs::path mp(it->second);
            if (auto it2 = regByName.find(mp.filename().string()); it2 != regByName.end()) regIdx = it2->second;
        } else if (auto it = regByStem.find(st); it != regByStem.end()) {
            regIdx = it->second;
        }

        if (regIdx != SIZE_MAX) {
            const auto& m = regList[regIdx];
            d.supportPoints = m.support_points;
            d.cameraIndex = static_cast<NSInteger>(regIdx);
            if (m.support_points < 40) {
                d.status = 2; // doubtful
                d.reason = @"few_points";
            } else if (gain > 2.0f || gain < 0.5f) {
                d.status = 2; // doubtful
                d.reason = @"exposure";
            } else {
                d.status = 1; // used
                d.reason = @"";
            }
        } else {
            d.status = hasSparse ? 3 : 0; // leftOut if sparse exists, else waiting
            d.cameraIndex = -1;
            if (hasSparse) {
                NSNumber* sh = sharpnessByName ? sharpnessByName[d.fileName] : nil;
                NSNumber* md = minDistByName ? minDistByName[d.fileName] : nil;
                if (sh && [sh doubleValue] < sharpThr) {
                    d.reason = @"no_detail";
                } else if (md && [md doubleValue] > 0.85) {
                    d.reason = @"no_overlap";
                } else {
                    d.reason = @"unregistered";
                }
            }
        }
        [results addObject:d];
    }
    return results;
}

- (NSArray<IGSPhotoDiagnostic *> *)currentViewDiagnostics {
    std::lock_guard<std::recursive_mutex> lk(_mu);
    NSMutableArray<IGSPhotoDiagnostic*>* out = [NSMutableArray array];
    if (!_live) return out;
    const auto& tv = _live->scene().train_views;
    for (size_t i = 0; i < tv.size(); ++i) {
        const auto& v = tv[i];
        IGSPhotoDiagnostic* d = [[IGSPhotoDiagnostic alloc] init];
        d.imagePath = [NSString stringWithUTF8String:v.image_path.c_str()];
        const std::string fn = fs::path(v.image_path).filename().string();
        d.fileName = [NSString stringWithUTF8String:fn.c_str()];
        d.exposureGain = v.exif_exposure_gain;
        d.cameraIndex = static_cast<NSInteger>(i);
        NSInteger sup = 0;
        if (auto it = _cachedSupportByName.find(fn); it != _cachedSupportByName.end()) sup = it->second;
        d.supportPoints = sup;
        if (sup > 0 && sup < 40) {
            d.status = 2; d.reason = @"few_points";
        } else if (d.exposureGain > 2.0f || d.exposureGain < 0.5f) {
            d.status = 2; d.reason = @"exposure";
        } else {
            d.status = 1; d.reason = @"";
        }
        [out addObject:d];
    }
    return out;
}

- (BOOL)_loadSparsePreviewFromSparseDir:(const fs::path &)sparseDir
                                  isBin:(bool)isBin
                              imagesDir:(const fs::path &)imagesDir
                              sceneRoot:(const fs::path &)sceneRoot
                            resetCamera:(BOOL)resetCamera
                                  error:(NSError * _Nullable * _Nullable)error {
    std::lock_guard<std::recursive_mutex> lk(_mu);
    try {
        std::unordered_map<uint32_t, SparseCamSpec> cams;
        if (!read_colmap_cameras_studio(sparseDir, isBin, cams)) {
            set_error(error, 51, "Failed reading COLMAP cameras file.");
            return NO;
        }
        std::vector<RegisteredImageMeta> imgs;
        if (!read_colmap_images_studio(sparseDir, isBin, imgs) || imgs.empty()) {
            set_error(error, 52, "No registered images in COLMAP reconstruction.");
            return NO;
        }
        std::vector<OverlayVertex> pts;
        read_colmap_points3d_studio(sparseDir, isBin, pts, 150000);

        igs::ModelFolder mf;
        mf.model_path = sceneRoot.string();
        double meanPos[3] = {0, 0, 0};
        std::unordered_map<std::string, NSInteger> newSupport;
        std::vector<std::string> newImgPaths;
        std::vector<std::array<float, 2>> newPPs;
        newImgPaths.reserve(imgs.size());
        newPPs.reserve(imgs.size());
        for (size_t i = 0; i < imgs.size(); ++i) {
            const auto& m = imgs[i];
            const auto cit = cams.find(m.camera_id);
            const SparseCamSpec spec = (cit != cams.end()) ? cit->second : SparseCamSpec{};
            const auto R_w2c = qvec_to_rotmat_studio(m.qvec);
            // c2w rotation = R_w2c^T, camera center = -R_w2c^T * t
            std::array<double, 9> R_c2w = {
                R_w2c[0], R_w2c[3], R_w2c[6],
                R_w2c[1], R_w2c[4], R_w2c[7],
                R_w2c[2], R_w2c[5], R_w2c[8],
            };
            std::array<double, 3> pos = {
                -(R_c2w[0]*m.tvec[0] + R_c2w[1]*m.tvec[1] + R_c2w[2]*m.tvec[2]),
                -(R_c2w[3]*m.tvec[0] + R_c2w[4]*m.tvec[1] + R_c2w[5]*m.tvec[2]),
                -(R_c2w[6]*m.tvec[0] + R_c2w[7]*m.tvec[1] + R_c2w[8]*m.tvec[2]),
            };
            meanPos[0] += pos[0]; meanPos[1] += pos[1]; meanPos[2] += pos[2];

            igs::CameraEntry e{};
            e.id = static_cast<int>(m.image_id);
            e.name = m.name;
            e.width = static_cast<int>(spec.width);
            e.height = static_cast<int>(spec.height);
            e.fx = spec.fx;
            e.fy = spec.fy;
            e.position = pos;
            e.rotation = R_c2w;
            mf.train_cameras.push_back(std::move(e));

            const fs::path fnPath = fs::path(m.name);
            newSupport[fnPath.filename().string()] = m.support_points;
            newImgPaths.push_back((imagesDir / m.name).string());
            newPPs.push_back({0.0f, 0.0f});
        }
        meanPos[0] /= double(imgs.size());
        meanPos[1] /= double(imgs.size());
        meanPos[2] /= double(imgs.size());
        double maxDist = 0.5;
        for (const auto& c : mf.train_cameras) {
            const double dx = c.position[0] - meanPos[0];
            const double dy = c.position[1] - meanPos[1];
            const double dz = c.position[2] - meanPos[2];
            maxDist = std::max(maxDist, std::sqrt(dx*dx + dy*dy + dz*dz));
        }
        mf.cameras_extent = maxDist * 1.1;

        const bool preserveCamera = (!resetCamera && _hasSparsePreview && !_live);
        if (_live) { _live->trainer().flush_async(); _live.reset(); }
        _edit.clear();
        if (_rast) _rast->clear();
        _cachedMeshValid = false;
        _cachedMeshKey.clear();
        _cachedMesh = igs_metal::TriangleMesh{};
        _cachedGTTex = nil;
        _cachedGTCamIndex = -1;
        _cachedGTW = 0;
        _cachedGTH = 0;

        _cachedSupportByName = std::move(newSupport);
        _trainImagePaths = std::move(newImgPaths);
        _trainPPs = std::move(newPPs);
        _model = std::move(mf);
        _sparsePoints = std::move(pts);
        _sparseDirty = true;
        _frustumsDirty = true;
        _useActiveTrainPP = false;
        _hasScene = true;
        _hasSparsePreview = true;
        _sceneName = sceneRoot.filename().string();
        if (preserveCamera) {
            _camIndex = std::clamp<NSInteger>(_camIndex, 0, static_cast<NSInteger>(_model.train_cameras.size()) - 1);
        } else {
            _camIndex = 0;
            _cam.reset(_model.train_cameras[0], _model.cameras_extent);
            _cam.level_up(_model.train_cameras);
            _orbitTarget = {meanPos[0], meanPos[1], meanPos[2]};
            // Pull camera back along its view axis (-forward) from the centroid so all frustums & sparse points are framed.
            const double fwd[3] = {_cam.pose.rotation[2], _cam.pose.rotation[5], _cam.pose.rotation[8]};
            const double flen = std::sqrt(fwd[0]*fwd[0] + fwd[1]*fwd[1] + fwd[2]*fwd[2]);
            const double back = std::max(1.0, _model.cameras_extent * 2.2);
            if (flen > 1e-4) {
                _cam.pose.position = {
                    _orbitTarget[0] - (fwd[0] / flen) * back,
                    _orbitTarget[1] - (fwd[1] / flen) * back,
                    _orbitTarget[2] - (fwd[2] / flen) * back,
                };
            }
        }
        [self _syncAtomics];
        return YES;
    } catch (const std::exception& e) {
        set_error(error, 53, e.what());
        return NO;
    }
}

- (BOOL)loadSparsePreviewAtColmapDir:(NSString *)dir error:(NSError * _Nullable * _Nullable)error {
    std::lock_guard<std::recursive_mutex> lk(_mu);
    if (!dir || dir.length == 0) {
        set_error(error, 50, "Empty COLMAP directory.");
        return NO;
    }
    const fs::path root([dir UTF8String]);
    fs::path sparseDir;
    bool isBin = true;
    if (!find_sparse_dir_studio(root, sparseDir, isBin)) {
        set_error(error, 50, "No COLMAP sparse reconstruction found at path.");
        return NO;
    }
    return [self _loadSparsePreviewFromSparseDir:sparseDir isBin:isBin
                                       imagesDir:(root / "images")
                                       sceneRoot:root
                                     resetCamera:YES
                                           error:error];
}

- (BOOL)updateSparsePreviewAtSparseDir:(NSString *)sparseDir
                             imagesDir:(nullable NSString *)imagesDir
                           resetCamera:(BOOL)resetCamera
                                 error:(NSError * _Nullable * _Nullable)error {
    std::lock_guard<std::recursive_mutex> lk(_mu);
    if (!sparseDir || sparseDir.length == 0) {
        set_error(error, 50, "Empty sparse directory.");
        return NO;
    }
    const fs::path sd([sparseDir UTF8String]);
    bool isBin = false;
    if (fs::is_regular_file(sd / "cameras.bin") && fs::is_regular_file(sd / "images.bin")) {
        isBin = true;
    } else if (fs::is_regular_file(sd / "cameras.txt") && fs::is_regular_file(sd / "images.txt")) {
        isBin = false;
    } else {
        set_error(error, 50, "Sparse snapshot directory is incomplete.");
        return NO;
    }
    const fs::path imgDir = (imagesDir && imagesDir.length > 0)
        ? fs::path([imagesDir UTF8String])
        : (sd.parent_path().parent_path() / "images");
    const fs::path root = (sd.filename() == "0" && sd.parent_path().filename() == "sparse")
        ? sd.parent_path().parent_path()
        : sd.parent_path();
    return [self _loadSparsePreviewFromSparseDir:sd isBin:isBin
                                       imagesDir:imgDir
                                       sceneRoot:root
                                     resetCamera:resetCamera
                                           error:error];
}

- (BOOL)_ensureOverlayPipelines {
    if (_cameraPSO && _cameraSelectedPSO && _pointPSO && _overlayDepthState) return YES;
    id<MTLDevice> dev = (__bridge id<MTLDevice>)_ctx->mtl_device();
    id<MTLLibrary> lib = (__bridge id<MTLLibrary>)_ctx->mtl_library();
    if (!dev || !lib) return NO;

    auto makePSO = [&](NSString* vsName, NSString* fsName) -> id<MTLRenderPipelineState> {
        id<MTLFunction> vs = [lib newFunctionWithName:vsName];
        id<MTLFunction> fs = [lib newFunctionWithName:fsName];
        if (!vs || !fs) return nil;
        MTLRenderPipelineDescriptor* desc = [[MTLRenderPipelineDescriptor alloc] init];
        desc.vertexFunction = vs;
        desc.fragmentFunction = fs;
        desc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
        desc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        NSError* err = nil;
        return [dev newRenderPipelineStateWithDescriptor:desc error:&err];
    };
    if (!_cameraPSO) _cameraPSO = makePSO(@"camera_vert", @"color_frag");
    if (!_cameraSelectedPSO) _cameraSelectedPSO = makePSO(@"camera_selected_vert", @"color_frag");
    if (!_pointPSO) _pointPSO = makePSO(@"point_vert", @"color_frag");
    if (!_overlayDepthState) {
        MTLDepthStencilDescriptor* ds = [[MTLDepthStencilDescriptor alloc] init];
        ds.depthCompareFunction = MTLCompareFunctionLessEqual;
        ds.depthWriteEnabled = YES;
        _overlayDepthState = [dev newDepthStencilStateWithDescriptor:ds];
    }
    return (_cameraPSO && _cameraSelectedPSO && _pointPSO && _overlayDepthState);
}

- (BOOL)renderOverlaysToCommandBuffer:(id<MTLCommandBuffer>)cb
                              texture:(id<MTLTexture>)texture
                                width:(uint32_t)width
                               height:(uint32_t)height
                      clearBackground:(BOOL)clearBG
                          showCameras:(BOOL)showCameras
                     showSparsePoints:(BOOL)showSparsePoints
                       selectedCamera:(NSInteger)selectedCamera {
    std::unique_lock<std::recursive_mutex> lk(_mu, std::try_to_lock);
    if (!lk.owns_lock() || !cb || !texture || width == 0 || height == 0) return NO;
    if (![self _ensureOverlayPipelines]) return NO;

    id<MTLDevice> dev = (__bridge id<MTLDevice>)_ctx->mtl_device();
    if (!_overlayDepthTex || _overlayDepthTex.width != width || _overlayDepthTex.height != height) {
        MTLTextureDescriptor* td = [MTLTextureDescriptor
            texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                         width:width height:height mipmapped:NO];
        td.usage = MTLTextureUsageRenderTarget;
        td.storageMode = MTLStorageModePrivate;
        _overlayDepthTex = [dev newTextureWithDescriptor:td];
        if (!_overlayDepthTex) return NO;
    }

    if (showSparsePoints && _sparseDirty) {
        _sparsePointCount = static_cast<NSInteger>(_sparsePoints.size());
        if (_sparsePointCount > 0) {
            _sparsePointBuf = [dev newBufferWithBytes:_sparsePoints.data()
                                               length:static_cast<size_t>(_sparsePointCount) * sizeof(OverlayVertex)
                                              options:MTLResourceStorageModeShared];
        } else {
            _sparsePointBuf = nil;
        }
        _sparseDirty = false;
    }

    const NSInteger numCams = static_cast<NSInteger>(_model.train_cameras.size());
    if (showCameras && (_frustumsDirty || _frustumCamCount != numCams || !_frustumBuf)) {
        _frustumCamCount = numCams;
        if (numCams > 0) {
            std::vector<OverlayVertex> verts(static_cast<size_t>(numCams) * 16u);
            for (NSInteger i = 0; i < numCams; ++i) {
                const igs::CameraEntry e = [self _activeCameraEntryAtIndex:static_cast<size_t>(i)];
                build_studio_frustum(verts.data() + static_cast<size_t>(i) * 16u, e);
            }
            _frustumBuf = [dev newBufferWithBytes:verts.data()
                                           length:verts.size() * sizeof(OverlayVertex)
                                          options:MTLResourceStorageModeShared];
        } else {
            _frustumBuf = nil;
        }
        _frustumsDirty = false;
    }

    const bool drawPts = showSparsePoints && _sparsePointBuf && _sparsePointCount > 0;
    const bool drawCams = showCameras && _frustumBuf && _frustumCamCount > 0;
    if (!drawPts && !drawCams && !clearBG) return NO;

    MTLRenderPassDescriptor* rpd = [MTLRenderPassDescriptor renderPassDescriptor];
    rpd.colorAttachments[0].texture = texture;
    rpd.colorAttachments[0].loadAction = clearBG ? MTLLoadActionClear : MTLLoadActionLoad;
    rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
    rpd.colorAttachments[0].clearColor = MTLClearColorMake(14.0 / 255.0, 19.0 / 255.0, 20.0 / 255.0, 1.0);
    rpd.depthAttachment.texture = _overlayDepthTex;
    rpd.depthAttachment.loadAction = MTLLoadActionClear;
    rpd.depthAttachment.storeAction = MTLStoreActionDontCare;
    rpd.depthAttachment.clearDepth = 1.0;

    id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rpd];
    if (!enc) return NO;

    const IgsCamera ic = igs::camera_of(_cam.pose, static_cast<int>(width), static_cast<int>(height));
    const double extent = std::max(0.25, _model.cameras_extent * ((!_live && _edit.has_base) ? double(_edit.cur.scale) : 1.0));
    const float znear = static_cast<float>(std::max(0.005, 0.01 * extent));
    const float zfar = static_cast<float>(std::max(znear + 10.0, 100.0 * extent));
    ViewerOverlayUniforms u{};
    std::memcpy(u.view, ic.view, sizeof(u.view));
    u.proj_x = 1.0f / std::max(1e-4f, ic.tan_fovx);
    u.proj_y = 1.0f / std::max(1e-4f, ic.tan_fovy);
    u.proj_z = zfar / (zfar - znear);
    u.proj_w = (-znear * zfar) / (zfar - znear);
    u.pixel_x = 2.0f / float(width);
    u.pixel_y = 2.0f / float(height);
    u.point_size = 3.0f;
    u.ellipsoid_scale = 1.0f;
    u.camera_scale = std::max(0.02f, static_cast<float>(0.03 * extent));
    if (_useActiveTrainPP && _camIndex >= 0) {
        const size_t ci = static_cast<size_t>(_camIndex);
        if (_live && ci < _live->scene().train_views.size()) {
            u.cx_shift = 2.0f * _live->scene().train_views[ci].camera.cx_offset_frac;
            u.cy_shift = 2.0f * _live->scene().train_views[ci].camera.cy_offset_frac;
        } else if (ci < _trainPPs.size()) {
            u.cx_shift = 2.0f * _trainPPs[ci][0];
            u.cy_shift = 2.0f * _trainPPs[ci][1];
        }
    }

    [enc setDepthStencilState:_overlayDepthState];
    if (drawPts) {
        [enc setRenderPipelineState:_pointPSO];
        [enc setVertexBuffer:_sparsePointBuf offset:0 atIndex:0];
        [enc setVertexBytes:&u length:sizeof(u) atIndex:1];
        [enc drawPrimitives:MTLPrimitiveTypeTriangleStrip
                vertexStart:0 vertexCount:4
              instanceCount:static_cast<NSUInteger>(_sparsePointCount)];
    }
    if (drawCams) {
        [enc setRenderPipelineState:_cameraPSO];
        [enc setVertexBuffer:_frustumBuf offset:0 atIndex:0];
        [enc setVertexBytes:&u length:sizeof(u) atIndex:1];
        [enc drawPrimitives:MTLPrimitiveTypeLine
                vertexStart:0 vertexCount:static_cast<NSUInteger>(_frustumCamCount * 16)];
        if (selectedCamera >= 0 && selectedCamera < _frustumCamCount) {
            ViewerOverlayUniforms su = u;
            su.camera_scale = u.camera_scale * 1.28f;
            [enc setRenderPipelineState:_cameraSelectedPSO];
            [enc setVertexBuffer:_frustumBuf offset:0 atIndex:0];
            [enc setVertexBytes:&su length:sizeof(su) atIndex:1];
            [enc drawPrimitives:MTLPrimitiveTypeLine
                    vertexStart:static_cast<NSUInteger>(selectedCamera * 16)
                    vertexCount:16];
        }
    }
    [enc endEncoding];
    return YES;
}

- (NSInteger)pickCameraAtScreenX:(float)px
                               y:(float)py
                           width:(uint32_t)width
                          height:(uint32_t)height
                        radiusPx:(float)radiusPx {
    std::lock_guard<std::recursive_mutex> lk(_mu);
    if (_model.train_cameras.empty() || width == 0 || height == 0) return -1;
    const IgsCamera ic = igs::camera_of(_cam.pose, static_cast<int>(width), static_cast<int>(height));
    const float fx = 1.0f / std::max(1e-4f, ic.tan_fovx);
    const float fy = 1.0f / std::max(1e-4f, ic.tan_fovy);
    const float hw = 0.5f * float(width);
    const float hh = 0.5f * float(height);
    float cx_shift = 0.0f, cy_shift = 0.0f;
    if (_useActiveTrainPP && _camIndex >= 0) {
        const size_t ci = static_cast<size_t>(_camIndex);
        if (_live && ci < _live->scene().train_views.size()) {
            cx_shift = 2.0f * _live->scene().train_views[ci].camera.cx_offset_frac;
            cy_shift = 2.0f * _live->scene().train_views[ci].camera.cy_offset_frac;
        } else if (ci < _trainPPs.size()) {
            cx_shift = 2.0f * _trainPPs[ci][0];
            cy_shift = 2.0f * _trainPPs[ci][1];
        }
    }

    NSInteger bestIdx = -1;
    float bestDist = radiusPx;
    float bestZ = 1e30f;
    for (size_t i = 0; i < _model.train_cameras.size(); ++i) {
        const igs::CameraEntry e = [self _activeCameraEntryAtIndex:i];
        const float wx = static_cast<float>(e.position[0]);
        const float wy = static_cast<float>(e.position[1]);
        const float wz = static_cast<float>(e.position[2]);
        const float vx = ic.view[0]*wx + ic.view[4]*wy + ic.view[8]*wz  + ic.view[12];
        const float vy = ic.view[1]*wx + ic.view[5]*wy + ic.view[9]*wz  + ic.view[13];
        const float vz = ic.view[2]*wx + ic.view[6]*wy + ic.view[10]*wz + ic.view[14];
        if (vz <= 0.05f) continue;
        const float sx = (fx * (vx / vz) + cx_shift + 1.0f) * hw;
        const float sy = (fy * (vy / vz) + cy_shift + 1.0f) * hh;
        const float d = std::hypot(sx - px, sy - py);
        if (d <= bestDist && (d < bestDist - 0.5f || vz < bestZ)) {
            bestDist = d;
            bestZ = vz;
            bestIdx = static_cast<NSInteger>(i);
        }
    }
    return bestIdx;
}

@end
