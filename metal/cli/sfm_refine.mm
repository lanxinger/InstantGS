#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>

#include "metal/cli/sfm_refine.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace fs = std::filesystem;

namespace igs_metal {
namespace {

using Vec3 = std::array<double, 3>;
using Mat3 = std::array<double, 9>;  // row-major 3x3

constexpr uint64_t kInvalidPoint3D = std::numeric_limits<uint64_t>::max();

struct CameraRec {
    int32_t camera_id = 0;
    int32_t model_id = 0;
    uint64_t width = 0;
    uint64_t height = 0;
    std::vector<double> params;
};

struct Point2DRec {
    double x = 0.0;
    double y = 0.0;
    uint64_t point3d_id = kInvalidPoint3D;
};

struct ImageRec {
    int32_t image_id = 0;
    double qw = 1.0, qx = 0.0, qy = 0.0, qz = 0.0;
    double tx = 0.0, ty = 0.0, tz = 0.0;
    int32_t camera_id = 0;
    std::string name;
    std::vector<Point2DRec> pts2d;
};

struct TrackElem {
    uint32_t image_id = 0;
    uint32_t point2d_idx = 0;
};

struct Point3DRec {
    uint64_t point_id = 0;
    double x = 0.0, y = 0.0, z = 0.0;
    uint8_t r = 0, g = 0, b = 0;
    double error = 0.0;
    std::vector<TrackElem> track;
};

// --- Small vector / matrix / SO(3) helpers ---

inline Vec3 v_add(const Vec3& a, const Vec3& b) { return {a[0]+b[0], a[1]+b[1], a[2]+b[2]}; }
inline Vec3 v_sub(const Vec3& a, const Vec3& b) { return {a[0]-b[0], a[1]-b[1], a[2]-b[2]}; }
inline Vec3 v_scale(const Vec3& a, double s) { return {a[0]*s, a[1]*s, a[2]*s}; }
inline double v_dot(const Vec3& a, const Vec3& b) { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; }
inline Vec3 v_cross(const Vec3& a, const Vec3& b) {
    return {a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]};
}
inline double v_norm(const Vec3& a) { return std::sqrt(v_dot(a, a)); }
inline Vec3 v_normalize(const Vec3& a) {
    const double n = v_norm(a);
    return (n > 1e-15) ? Vec3{a[0]/n, a[1]/n, a[2]/n} : Vec3{0.0, 0.0, 1.0};
}

inline Vec3 mat3_vec(const Mat3& m, const Vec3& v) {
    return {
        m[0]*v[0] + m[1]*v[1] + m[2]*v[2],
        m[3]*v[0] + m[4]*v[1] + m[5]*v[2],
        m[6]*v[0] + m[7]*v[1] + m[8]*v[2],
    };
}

inline Vec3 mat3t_vec(const Mat3& m, const Vec3& v) {
    return {
        m[0]*v[0] + m[3]*v[1] + m[6]*v[2],
        m[1]*v[0] + m[4]*v[1] + m[7]*v[2],
        m[2]*v[0] + m[5]*v[1] + m[8]*v[2],
    };
}

inline Mat3 mat3_mul(const Mat3& a, const Mat3& b) {
    Mat3 r{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            r[3*i+j] = a[3*i+0]*b[0+j] + a[3*i+1]*b[3+j] + a[3*i+2]*b[6+j];
    return r;
}

Mat3 quat_to_mat3(double qw, double qx, double qy, double qz) {
    const double n = std::sqrt(qw*qw + qx*qx + qy*qy + qz*qz);
    if (n > 1e-15) { qw /= n; qx /= n; qy /= n; qz /= n; }
    else { qw = 1.0; qx = qy = qz = 0.0; }
    return {
        1.0 - 2.0*(qy*qy + qz*qz), 2.0*(qx*qy - qw*qz),       2.0*(qx*qz + qw*qy),
        2.0*(qx*qy + qw*qz),       1.0 - 2.0*(qx*qx + qz*qz), 2.0*(qy*qz - qw*qx),
        2.0*(qx*qz - qw*qy),       2.0*(qy*qz + qw*qx),       1.0 - 2.0*(qx*qx + qy*qy),
    };
}

void mat3_to_quat(const Mat3& R, double& qw, double& qx, double& qy, double& qz) {
    const double tr = R[0] + R[4] + R[8];
    if (tr > 0.0) {
        const double s = std::sqrt(tr + 1.0) * 2.0;
        qw = 0.25 * s;
        qx = (R[7] - R[5]) / s;
        qy = (R[2] - R[6]) / s;
        qz = (R[3] - R[1]) / s;
    } else if (R[0] > R[4] && R[0] > R[8]) {
        const double s = std::sqrt(1.0 + R[0] - R[4] - R[8]) * 2.0;
        qw = (R[7] - R[5]) / s;
        qx = 0.25 * s;
        qy = (R[1] + R[3]) / s;
        qz = (R[2] + R[6]) / s;
    } else if (R[4] > R[8]) {
        const double s = std::sqrt(1.0 + R[4] - R[0] - R[8]) * 2.0;
        qw = (R[2] - R[6]) / s;
        qx = (R[1] + R[3]) / s;
        qy = 0.25 * s;
        qz = (R[5] + R[7]) / s;
    } else {
        const double s = std::sqrt(1.0 + R[8] - R[0] - R[4]) * 2.0;
        qw = (R[3] - R[1]) / s;
        qx = (R[2] + R[6]) / s;
        qy = (R[5] + R[7]) / s;
        qz = 0.25 * s;
    }
    const double n = std::sqrt(qw*qw + qx*qx + qy*qy + qz*qz);
    if (n > 1e-15) { qw /= n; qx /= n; qy /= n; qz /= n; }
    else { qw = 1.0; qx = qy = qz = 0.0; }
}

Mat3 so3_exp(const Vec3& w) {
    const double theta = v_norm(w);
    if (theta < 1e-10) {
        return {
            1.0,  -w[2],  w[1],
            w[2],  1.0,  -w[0],
           -w[1],  w[0],  1.0,
        };
    }
    const Vec3 k = v_scale(w, 1.0 / theta);
    const double s = std::sin(theta);
    const double c = 1.0 - std::cos(theta);
    const double x = k[0], y = k[1], z = k[2];
    return {
        1.0 - c*(y*y + z*z), c*x*y - s*z,         c*x*z + s*y,
        c*x*y + s*z,         1.0 - c*(x*x + z*z), c*y*z - s*x,
        c*x*z - s*y,         c*y*z + s*x,         1.0 - c*(x*x + y*y),
    };
}

Vec3 camera_center(const ImageRec& im) {
    const Mat3 R = quat_to_mat3(im.qw, im.qx, im.qy, im.qz);
    const Vec3 rt = mat3t_vec(R, {im.tx, im.ty, im.tz});
    return {-rt[0], -rt[1], -rt[2]};
}

inline double huber_cost(double err, double delta) {
    if (err <= delta) return 0.5 * err * err;
    return delta * (err - 0.5 * delta);
}

inline double huber_weight(double err, double delta) {
    return (err <= delta) ? 1.0 : (delta / err);
}

// --- COLMAP camera model helpers ---

int model_id_from_name(const std::string& name) {
    if (name == "SIMPLE_PINHOLE") return 0;
    if (name == "PINHOLE") return 1;
    if (name == "SIMPLE_RADIAL") return 2;
    if (name == "RADIAL") return 3;
    if (name == "OPENCV") return 4;
    if (name == "OPENCV_FISHEYE") return 5;
    if (name == "FULL_OPENCV") return 6;
    if (name == "SIMPLE_RADIAL_FISHEYE") return 8;
    if (name == "RADIAL_FISHEYE") return 9;
    return -1;
}

const char* model_name_from_id(int32_t id) {
    switch (id) {
        case 0: return "SIMPLE_PINHOLE";
        case 1: return "PINHOLE";
        case 2: return "SIMPLE_RADIAL";
        case 3: return "RADIAL";
        case 4: return "OPENCV";
        case 5: return "OPENCV_FISHEYE";
        case 6: return "FULL_OPENCV";
        case 8: return "SIMPLE_RADIAL_FISHEYE";
        case 9: return "RADIAL_FISHEYE";
        default: return "SIMPLE_RADIAL";
    }
}

size_t model_param_count(int32_t model_id) {
    switch (model_id) {
        case 0: return 3;
        case 1: return 4;
        case 2: return 4;
        case 3: return 5;
        case 4: return 8;
        case 5: return 8;
        case 6: return 12;
        case 8: return 4;
        case 9: return 5;
        default: return 0;
    }
}

void get_focal_pp_indices(int32_t model_id, int& ifx, int& ify, int& icx, int& icy) {
    if (model_id == 1 || model_id == 4 || model_id == 5 || model_id == 6) {
        ifx = 0; ify = 1; icx = 2; icy = 3;
    } else {
        ifx = 0; ify = 0; icx = 1; icy = 2;
    }
}

void distort_normalized_cam(const CameraRec& cam, double x, double y, double& xd, double& yd) {
    const auto& p = cam.params;
    const int m = cam.model_id;
    if (m == 0 || m == 1) {
        xd = x; yd = y;
    } else if (m == 2) {
        const double k1 = p[3];
        const double r2 = x*x + y*y;
        const double rad = 1.0 + k1 * r2;
        xd = x * rad; yd = y * rad;
    } else if (m == 3) {
        const double k1 = p[3], k2 = p[4];
        const double r2 = x*x + y*y;
        const double rad = 1.0 + k1 * r2 + k2 * r2 * r2;
        xd = x * rad; yd = y * rad;
    } else if (m == 4) {
        const double k1 = p[4], k2 = p[5], p1 = p[6], p2 = p[7];
        const double r2 = x*x + y*y;
        const double rad = 1.0 + k1 * r2 + k2 * r2 * r2;
        xd = x * rad + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x);
        yd = y * rad + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y;
    } else if (m == 6) {
        const double k1 = p[4], k2 = p[5], p1 = p[6], p2 = p[7];
        const double k3 = p[8], k4 = p[9], k5 = p[10], k6 = p[11];
        const double r2 = x*x + y*y;
        const double r4 = r2 * r2;
        const double r6 = r4 * r2;
        const double denom = 1.0 + k4 * r2 + k5 * r4 + k6 * r6;
        const double rad = (std::fabs(denom) > 1e-6) ? ((1.0 + k1 * r2 + k2 * r4 + k3 * r6) / denom) : 1.0;
        xd = x * rad + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x);
        yd = y * rad + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y;
    } else if (m == 5 || m == 8 || m == 9) {
        const double r = std::sqrt(x*x + y*y);
        if (r < 1e-10) {
            xd = x; yd = y;
        } else {
            const double th = std::atan(r);
            const double th2 = th * th;
            const double th4 = th2 * th2;
            double poly = 1.0;
            if (m == 8) poly += p[3] * th2;
            else if (m == 9) poly += p[3] * th2 + p[4] * th4;
            else poly += p[4] * th2 + p[5] * th4 + p[6] * th4 * th2 + p[7] * th4 * th4;
            const double s = (th * poly) / r;
            xd = x * s; yd = y * s;
        }
    } else {
        xd = x; yd = y;
    }
}

bool project_cam_point(const CameraRec& cam, const Vec3& pc, double& u, double& v) {
    if (!(pc[2] > 1e-6) || !std::isfinite(pc[2])) return false;
    const double x = pc[0] / pc[2];
    const double y = pc[1] / pc[2];
    double xd = x, yd = y;
    distort_normalized_cam(cam, x, y, xd, yd);
    int ifx = 0, ify = 0, icx = 1, icy = 2;
    get_focal_pp_indices(cam.model_id, ifx, ify, icx, icy);
    u = cam.params[ifx] * xd + cam.params[icx];
    v = cam.params[ify] * yd + cam.params[icy];
    return std::isfinite(u) && std::isfinite(v);
}

void undistort_pixel_to_normalized(const CameraRec& cam, double u, double v, double& x, double& y) {
    int ifx = 0, ify = 0, icx = 1, icy = 2;
    get_focal_pp_indices(cam.model_id, ifx, ify, icx, icy);
    const double xd_t = (u - cam.params[icx]) / std::max(1e-6, cam.params[ifx]);
    const double yd_t = (v - cam.params[icy]) / std::max(1e-6, cam.params[ify]);
    x = xd_t;
    y = yd_t;
    if (cam.model_id == 0 || cam.model_id == 1) return;

    const double eps = 1e-6;
    for (int it = 0; it < 6; ++it) {
        double fx0 = 0, fy0 = 0;
        distort_normalized_cam(cam, x, y, fx0, fy0);
        const double ex = fx0 - xd_t;
        const double ey = fy0 - yd_t;
        if (ex*ex + ey*ey < 1e-18) break;
        double fxx = 0, fxy = 0, fyx = 0, fyy = 0;
        distort_normalized_cam(cam, x + eps, y, fxx, fxy);
        distort_normalized_cam(cam, x, y + eps, fyx, fyy);
        const double j00 = (fxx - fx0) / eps;
        const double j10 = (fxy - fy0) / eps;
        const double j01 = (fyx - fx0) / eps;
        const double j11 = (fyy - fy0) / eps;
        const double det = j00 * j11 - j01 * j10;
        if (std::fabs(det) < 1e-12) break;
        const double dx = -(j11 * ex - j01 * ey) / det;
        const double dy = -(-j10 * ex + j00 * ey) / det;
        x += std::clamp(dx, -0.5, 0.5);
        y += std::clamp(dy, -0.5, 0.5);
    }
}

// --- COLMAP binary & text I/O ---

template <typename T>
bool read_bin(std::ifstream& f, T& v) {
    return bool(f.read(reinterpret_cast<char*>(&v), sizeof(T)));
}

template <typename T>
bool write_bin(std::ofstream& f, const T& v) {
    return bool(f.write(reinterpret_cast<const char*>(&v), sizeof(T)));
}

bool read_model_bin(
    const fs::path& dir,
    std::vector<CameraRec>& cams,
    std::vector<ImageRec>& imgs,
    std::vector<Point3DRec>& pts) {
    cams.clear(); imgs.clear(); pts.clear();
    {
        std::ifstream f(dir / "cameras.bin", std::ios::binary);
        if (!f) return false;
        uint64_t n = 0;
        if (!read_bin(f, n)) return false;
        cams.reserve(n);
        for (uint64_t i = 0; i < n; ++i) {
            CameraRec c;
            if (!read_bin(f, c.camera_id) || !read_bin(f, c.model_id) ||
                !read_bin(f, c.width) || !read_bin(f, c.height)) return false;
            const size_t np = model_param_count(c.model_id);
            if (np == 0) return false;
            c.params.resize(np);
            if (!f.read(reinterpret_cast<char*>(c.params.data()), static_cast<std::streamsize>(np * sizeof(double)))) {
                return false;
            }
            cams.push_back(std::move(c));
        }
    }
    {
        std::ifstream f(dir / "images.bin", std::ios::binary);
        if (!f) return false;
        uint64_t n = 0;
        if (!read_bin(f, n)) return false;
        imgs.reserve(n);
        for (uint64_t i = 0; i < n; ++i) {
            ImageRec im;
            if (!read_bin(f, im.image_id) ||
                !read_bin(f, im.qw) || !read_bin(f, im.qx) || !read_bin(f, im.qy) || !read_bin(f, im.qz) ||
                !read_bin(f, im.tx) || !read_bin(f, im.ty) || !read_bin(f, im.tz) ||
                !read_bin(f, im.camera_id)) return false;
            char ch = 0;
            while (f.get(ch) && ch != '\0') im.name.push_back(ch);
            if (!f) return false;
            uint64_t np2 = 0;
            if (!read_bin(f, np2)) return false;
            im.pts2d.resize(np2);
            for (uint64_t k = 0; k < np2; ++k) {
                double x = 0, y = 0;
                uint64_t pid = kInvalidPoint3D;
                if (!read_bin(f, x) || !read_bin(f, y) || !read_bin(f, pid)) return false;
                im.pts2d[k] = {x, y, pid};
            }
            imgs.push_back(std::move(im));
        }
    }
    {
        std::ifstream f(dir / "points3D.bin", std::ios::binary);
        if (!f) return false;
        uint64_t n = 0;
        if (!read_bin(f, n)) return false;
        pts.reserve(n);
        for (uint64_t i = 0; i < n; ++i) {
            Point3DRec p;
            if (!read_bin(f, p.point_id) ||
                !read_bin(f, p.x) || !read_bin(f, p.y) || !read_bin(f, p.z) ||
                !read_bin(f, p.r) || !read_bin(f, p.g) || !read_bin(f, p.b) ||
                !read_bin(f, p.error)) return false;
            uint64_t tl = 0;
            if (!read_bin(f, tl)) return false;
            p.track.resize(tl);
            for (uint64_t k = 0; k < tl; ++k) {
                uint32_t iid = 0, idx = 0;
                if (!read_bin(f, iid) || !read_bin(f, idx)) return false;
                p.track[k] = {iid, idx};
            }
            pts.push_back(std::move(p));
        }
    }
    return true;
}

bool read_model_txt(
    const fs::path& dir,
    std::vector<CameraRec>& cams,
    std::vector<ImageRec>& imgs,
    std::vector<Point3DRec>& pts) {
    cams.clear(); imgs.clear(); pts.clear();
    {
        std::ifstream f(dir / "cameras.txt");
        if (!f) return false;
        std::string line;
        while (std::getline(f, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream iss(line);
            CameraRec c;
            std::string mname;
            if (!(iss >> c.camera_id >> mname >> c.width >> c.height)) continue;
            c.model_id = model_id_from_name(mname);
            if (c.model_id < 0) return false;
            double v = 0.0;
            while (iss >> v) c.params.push_back(v);
            if (c.params.size() < model_param_count(c.model_id)) return false;
            cams.push_back(std::move(c));
        }
    }
    {
        std::ifstream f(dir / "images.txt");
        if (!f) return false;
        std::string line;
        while (std::getline(f, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream iss(line);
            ImageRec im;
            if (!(iss >> im.image_id >> im.qw >> im.qx >> im.qy >> im.qz
                      >> im.tx >> im.ty >> im.tz >> im.camera_id)) continue;
            std::getline(iss >> std::ws, im.name);
            while (!im.name.empty() && (im.name.back() == '\r' || im.name.back() == ' ')) im.name.pop_back();
            std::string pline;
            if (std::getline(f, pline)) {
                std::istringstream piss(pline);
                double x = 0, y = 0;
                int64_t pid = -1;
                while (piss >> x >> y >> pid) {
                    im.pts2d.push_back({x, y, pid >= 0 ? static_cast<uint64_t>(pid) : kInvalidPoint3D});
                }
            }
            imgs.push_back(std::move(im));
        }
    }
    {
        std::ifstream f(dir / "points3D.txt");
        if (!f) return false;
        std::string line;
        while (std::getline(f, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream iss(line);
            Point3DRec p;
            int r = 0, g = 0, b = 0;
            if (!(iss >> p.point_id >> p.x >> p.y >> p.z >> r >> g >> b >> p.error)) continue;
            p.r = static_cast<uint8_t>(std::clamp(r, 0, 255));
            p.g = static_cast<uint8_t>(std::clamp(g, 0, 255));
            p.b = static_cast<uint8_t>(std::clamp(b, 0, 255));
            uint32_t iid = 0, idx = 0;
            while (iss >> iid >> idx) p.track.push_back({iid, idx});
            pts.push_back(std::move(p));
        }
    }
    return true;
}

bool atomic_rename(const fs::path& tmp, const fs::path& dst) {
    std::error_code ec;
    fs::rename(tmp, dst, ec);
    return !ec;
}

bool write_model_bin(
    const fs::path& dir,
    const std::vector<CameraRec>& cams,
    const std::vector<ImageRec>& imgs,
    const std::vector<Point3DRec>& pts) {
    const fs::path tc = dir / ".cameras.bin.tmp";
    const fs::path ti = dir / ".images.bin.tmp";
    const fs::path tp = dir / ".points3D.bin.tmp";
    {
        std::ofstream f(tc, std::ios::binary | std::ios::trunc);
        if (!f) return false;
        const uint64_t n = cams.size();
        if (!write_bin(f, n)) return false;
        for (const auto& c : cams) {
            if (!write_bin(f, c.camera_id) || !write_bin(f, c.model_id) ||
                !write_bin(f, c.width) || !write_bin(f, c.height)) return false;
            if (!f.write(reinterpret_cast<const char*>(c.params.data()),
                         static_cast<std::streamsize>(c.params.size() * sizeof(double)))) return false;
        }
    }
    {
        std::ofstream f(ti, std::ios::binary | std::ios::trunc);
        if (!f) return false;
        const uint64_t n = imgs.size();
        if (!write_bin(f, n)) return false;
        for (const auto& im : imgs) {
            if (!write_bin(f, im.image_id) ||
                !write_bin(f, im.qw) || !write_bin(f, im.qx) || !write_bin(f, im.qy) || !write_bin(f, im.qz) ||
                !write_bin(f, im.tx) || !write_bin(f, im.ty) || !write_bin(f, im.tz) ||
                !write_bin(f, im.camera_id)) return false;
            if (!f.write(im.name.c_str(), static_cast<std::streamsize>(im.name.size() + 1))) return false;
            const uint64_t np2 = im.pts2d.size();
            if (!write_bin(f, np2)) return false;
            for (const auto& p2 : im.pts2d) {
                if (!write_bin(f, p2.x) || !write_bin(f, p2.y) || !write_bin(f, p2.point3d_id)) return false;
            }
        }
    }
    {
        std::ofstream f(tp, std::ios::binary | std::ios::trunc);
        if (!f) return false;
        const uint64_t n = pts.size();
        if (!write_bin(f, n)) return false;
        for (const auto& p : pts) {
            if (!write_bin(f, p.point_id) ||
                !write_bin(f, p.x) || !write_bin(f, p.y) || !write_bin(f, p.z) ||
                !write_bin(f, p.r) || !write_bin(f, p.g) || !write_bin(f, p.b) ||
                !write_bin(f, p.error)) return false;
            const uint64_t tl = p.track.size();
            if (!write_bin(f, tl)) return false;
            for (const auto& te : p.track) {
                if (!write_bin(f, te.image_id) || !write_bin(f, te.point2d_idx)) return false;
            }
        }
    }
    return atomic_rename(tc, dir / "cameras.bin") &&
           atomic_rename(ti, dir / "images.bin") &&
           atomic_rename(tp, dir / "points3D.bin");
}

bool write_model_txt(
    const fs::path& dir,
    const std::vector<CameraRec>& cams,
    const std::vector<ImageRec>& imgs,
    const std::vector<Point3DRec>& pts) {
    const fs::path tc = dir / ".cameras.txt.tmp";
    const fs::path ti = dir / ".images.txt.tmp";
    const fs::path tp = dir / ".points3D.txt.tmp";
    {
        std::ofstream f(tc, std::ios::trunc);
        if (!f) return false;
        f << std::setprecision(12);
        f << "# Camera list with one line of data per camera:\n";
        for (const auto& c : cams) {
            f << c.camera_id << " " << model_name_from_id(c.model_id) << " " << c.width << " " << c.height;
            for (double v : c.params) f << " " << v;
            f << "\n";
        }
    }
    {
        std::ofstream f(ti, std::ios::trunc);
        if (!f) return false;
        f << std::setprecision(12);
        f << "# Image list with two lines of data per image:\n";
        for (const auto& im : imgs) {
            f << im.image_id << " " << im.qw << " " << im.qx << " " << im.qy << " " << im.qz
              << " " << im.tx << " " << im.ty << " " << im.tz << " " << im.camera_id << " " << im.name << "\n";
            for (size_t k = 0; k < im.pts2d.size(); ++k) {
                if (k > 0) f << " ";
                const int64_t pid = (im.pts2d[k].point3d_id == kInvalidPoint3D)
                    ? -1 : static_cast<int64_t>(im.pts2d[k].point3d_id);
                f << im.pts2d[k].x << " " << im.pts2d[k].y << " " << pid;
            }
            f << "\n";
        }
    }
    {
        std::ofstream f(tp, std::ios::trunc);
        if (!f) return false;
        f << std::setprecision(12);
        f << "# 3D point list with one line of data per point:\n";
        for (const auto& p : pts) {
            f << p.point_id << " " << p.x << " " << p.y << " " << p.z << " "
              << int(p.r) << " " << int(p.g) << " " << int(p.b) << " " << p.error;
            for (const auto& te : p.track) f << " " << te.image_id << " " << te.point2d_idx;
            f << "\n";
        }
    }
    return atomic_rename(tc, dir / "cameras.txt") &&
           atomic_rename(ti, dir / "images.txt") &&
           atomic_rename(tp, dir / "points3D.txt");
}

// --- Symmetric 3x3 cofactor inverse ---

bool sym3_inv(const double A[6], double invA[6]) {
    // Upper packed: a00=A[0], a01=A[1], a02=A[2], a11=A[3], a12=A[4], a22=A[5].
    const double a = A[0], b = A[1], c = A[2], d = A[3], e = A[4], f = A[5];
    const double c00 = d*f - e*e;
    const double c01 = c*e - b*f;
    const double c02 = b*e - c*d;
    const double c11 = a*f - c*c;
    const double c12 = b*c - a*e;
    const double c22 = a*d - b*b;
    const double det = a*c00 + b*c01 + c*c02;
    if (!(std::fabs(det) > 1e-18) || !std::isfinite(det)) return false;
    const double id = 1.0 / det;
    invA[0] = c00 * id;
    invA[1] = c01 * id;
    invA[2] = c02 * id;
    invA[3] = c11 * id;
    invA[4] = c12 * id;
    invA[5] = c22 * id;
    return true;
}

Vec3 sym3_mul_vec(const double A[6], const Vec3& v) {
    return {
        A[0]*v[0] + A[1]*v[1] + A[2]*v[2],
        A[1]*v[0] + A[3]*v[1] + A[4]*v[2],
        A[2]*v[0] + A[4]*v[1] + A[5]*v[2],
    };
}

// --- Lambda-Twist P3P (Persson & Nordberg, ECCV 2018) ---

int solve_cubic_real(double c3, double c2, double c1, double c0, double roots[3]) {
    if (std::fabs(c3) < 1e-15) {
        if (std::fabs(c2) < 1e-15) {
            if (std::fabs(c1) < 1e-15) return 0;
            roots[0] = -c0 / c1;
            return 1;
        }
        const double disc = c1*c1 - 4.0*c2*c0;
        if (disc < 0.0) return 0;
        const double sq = std::sqrt(std::max(0.0, disc));
        roots[0] = (-c1 + sq) / (2.0 * c2);
        roots[1] = (-c1 - sq) / (2.0 * c2);
        return (disc > 0.0) ? 2 : 1;
    }
    const double a = c2 / c3;
    const double b = c1 / c3;
    const double c = c0 / c3;
    const double p = b - a*a / 3.0;
    const double q = 2.0*a*a*a / 27.0 - a*b / 3.0 + c;
    const double disc = 0.25*q*q + p*p*p / 27.0;
    int n = 0;
    if (disc > 1e-18) {
        const double sq = std::sqrt(disc);
        const double u = std::cbrt(-0.5*q + sq);
        const double v = std::cbrt(-0.5*q - sq);
        roots[0] = u + v - a / 3.0;
        n = 1;
    } else {
        const double r = std::sqrt(std::max(0.0, -p / 3.0));
        if (r < 1e-15) {
            roots[0] = -a / 3.0;
            n = 1;
        } else {
            const double cos_arg = std::clamp(-0.5*q / (r*r*r), -1.0, 1.0);
            const double phi = std::acos(cos_arg);
            for (int k = 0; k < 3; ++k) {
                roots[k] = 2.0 * r * std::cos((phi + 2.0 * M_PI * k) / 3.0) - a / 3.0;
            }
            n = 3;
        }
    }
    // Polish each root with 3 Newton steps.
    for (int i = 0; i < n; ++i) {
        double x = roots[i];
        for (int it = 0; it < 4; ++it) {
            const double f = ((x + a)*x + b)*x + c;
            const double df = (3.0*x + 2.0*a)*x + b;
            if (std::fabs(df) < 1e-15) break;
            x -= f / df;
        }
        roots[i] = x;
    }
    return n;
}

void refine_p3p_lambdas(
    double b12, double b13, double b23,
    double a12, double a13, double a23,
    double& l1, double& l2, double& l3) {
    for (int it = 0; it < 6; ++it) {
        const double g1 = l1*l1 + l2*l2 - 2.0*b12*l1*l2 - a12;
        const double g2 = l1*l1 + l3*l3 - 2.0*b13*l1*l3 - a13;
        const double g3 = l2*l2 + l3*l3 - 2.0*b23*l2*l3 - a23;
        if (g1*g1 + g2*g2 + g3*g3 < 1e-22) break;
        const double J[9] = {
            2.0*(l1 - b12*l2), 2.0*(l2 - b12*l1), 0.0,
            2.0*(l1 - b13*l3), 0.0,               2.0*(l3 - b13*l1),
            0.0,               2.0*(l2 - b23*l3), 2.0*(l3 - b23*l2),
        };
        const double det = J[0]*(J[4]*J[8]-J[5]*J[7]) - J[1]*(J[3]*J[8]-J[5]*J[6]) + J[2]*(J[3]*J[7]-J[4]*J[6]);
        if (std::fabs(det) < 1e-15) break;
        const double id = 1.0 / det;
        const double d1 = ((J[4]*J[8]-J[5]*J[7])*g1 + (J[2]*J[7]-J[1]*J[8])*g2 + (J[1]*J[5]-J[2]*J[4])*g3) * id;
        const double d2 = ((J[5]*J[6]-J[3]*J[8])*g1 + (J[0]*J[8]-J[2]*J[6])*g2 + (J[2]*J[3]-J[0]*J[5])*g3) * id;
        const double d3 = ((J[3]*J[7]-J[4]*J[6])*g1 + (J[1]*J[6]-J[0]*J[7])*g2 + (J[0]*J[4]-J[1]*J[3])*g3) * id;
        l1 -= d1; l2 -= d2; l3 -= d3;
    }
}

bool pose_from_3_points(
    const Vec3& p1c, const Vec3& p2c, const Vec3& p3c,
    const Vec3& x1, const Vec3& x2, const Vec3& x3,
    Mat3& R_out, Vec3& t_out) {
    Vec3 wx = v_sub(x2, x1);
    const double wxn = v_norm(wx);
    if (wxn < 1e-9) return false;
    wx = v_scale(wx, 1.0 / wxn);
    Vec3 wz = v_cross(wx, v_sub(x3, x1));
    const double wzn = v_norm(wz);
    if (wzn < 1e-9) return false;
    wz = v_scale(wz, 1.0 / wzn);
    const Vec3 wy = v_cross(wz, wx);

    Vec3 cx = v_sub(p2c, p1c);
    const double cxn = v_norm(cx);
    if (cxn < 1e-9) return false;
    cx = v_scale(cx, 1.0 / cxn);
    Vec3 cz = v_cross(cx, v_sub(p3c, p1c));
    const double czn = v_norm(cz);
    if (czn < 1e-9) return false;
    cz = v_scale(cz, 1.0 / czn);
    const Vec3 cy = v_cross(cz, cx);

    // R = [cx cy cz] * [wx wy wz]^T
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            R_out[3*r + c] = cx[r]*wx[c] + cy[r]*wy[c] + cz[r]*wz[c];
        }
    }
    const Vec3 rx1 = mat3_vec(R_out, x1);
    t_out = v_sub(p1c, rx1);
    return std::isfinite(t_out[0]) && std::isfinite(t_out[1]) && std::isfinite(t_out[2]);
}

int lambda_twist_p3p(
    const Vec3& y1, const Vec3& y2, const Vec3& y3,
    const Vec3& x1, const Vec3& x2, const Vec3& x3,
    std::array<std::pair<Mat3, Vec3>, 4>& out_poses) {
    const double b12 = v_dot(y1, y2);
    const double b13 = v_dot(y1, y3);
    const double b23 = v_dot(y2, y3);
    const double a12 = v_dot(v_sub(x1, x2), v_sub(x1, x2));
    const double a13 = v_dot(v_sub(x1, x3), v_sub(x1, x3));
    const double a23 = v_dot(v_sub(x2, x3), v_sub(x2, x3));
    if (!(a12 > 1e-10 && a13 > 1e-10 && a23 > 1e-10)) return 0;

    // D1 = a23*M12 - a12*M23, D2 = a13*M23 - a23*M13 (where Mij is the distance quadratic matrix).
    // M12: l1^2 - 2*b12*l1*l2 + l2^2
    // M13: l1^2 - 2*b13*l1*l3 + l3^2
    // M23: l2^2 - 2*b23*l2*l3 + l3^2
    auto make_D = [&](double ca, double cb, double cc, double D[9]) {
        // ca*M12 + cb*M13 + cc*M23
        D[0] = ca + cb;     D[1] = -ca * b12;   D[2] = -cb * b13;
        D[3] = -ca * b12;   D[4] = ca + cc;     D[5] = -cc * b23;
        D[6] = -cb * b13;   D[7] = -cc * b23;   D[8] = cb + cc;
    };
    double D1[9], D2[9];
    make_D(a23, 0.0, -a12, D1);
    make_D(0.0, -a23, a13, D2);

    // Cubic coefficients of det(D1 + gamma * D2) = 0.
    // D(g) = D1 + g * D2 is 3x3 symmetric.
    auto det_at = [&](double g) -> double {
        double M[9];
        for (int i = 0; i < 9; ++i) M[i] = D1[i] + g * D2[i];
        return M[0]*(M[4]*M[8]-M[5]*M[7]) - M[1]*(M[3]*M[8]-M[5]*M[6]) + M[2]*(M[3]*M[7]-M[4]*M[6]);
    };
    // Exact Lagrange interpolation at g = -1, 0, 1, 2 for cubic coeffs c0 + c1*g + c2*g^2 + c3*g^3.
    const double fm1 = det_at(-1.0);
    const double f0  = det_at(0.0);
    const double f1  = det_at(1.0);
    const double f2  = det_at(2.0);
    const double c0 = f0;
    const double c1 = (-2.0*fm1 - 3.0*f0 + 6.0*f1 - f2) / 6.0;
    const double c2 = (0.5*fm1 - f0 + 0.5*f1);
    const double c3 = (-fm1 + 3.0*f0 - 3.0*f1 + f2) / 6.0;

    double roots[3] = {};
    const int nroots = solve_cubic_real(c3, c2, c1, c0, roots);
    if (nroots == 0) return 0;

    // Pick a real root gamma such that D = D1 + gamma*D2 is indefinite (one pos, one neg, one ~zero).
    double D0[9] = {};
    double evals[3] = {};
    double evecs[9] = {};  // column-major from dsyev_
    bool found = false;
    for (int ri = 0; ri < nroots; ++ri) {
        double M[9];
        for (int i = 0; i < 9; ++i) M[i] = D1[i] + roots[ri] * D2[i];
        double A[9];
        std::memcpy(A, M, sizeof(A));
        double w[3] = {};
        double work[32] = {};
        __LAPACK_int n = 3, lda = 3, lwork = 32, info = 0;
        dsyev_("V", "U", &n, A, &lda, w, work, &lwork, &info);
        if (info != 0) continue;
        // Sort by absolute eigenvalue; middle = smallest |eval|? D is symmetric, rank <= 2.
        // We need the two nonzero eigenvalues to have opposite signs so a real linear combo exists.
        double nonzero[2] = {0.0, 0.0};
        int imin = 0;
        if (std::fabs(w[1]) < std::fabs(w[imin])) imin = 1;
        if (std::fabs(w[2]) < std::fabs(w[imin])) imin = 2;
        int k = 0;
        for (int j = 0; j < 3; ++j) if (j != imin) nonzero[k++] = w[j];
        if (nonzero[0] * nonzero[1] <= 0.0) {
            std::memcpy(D0, M, sizeof(D0));
            std::memcpy(evals, w, sizeof(evals));
            std::memcpy(evecs, A, sizeof(evecs));
            found = true;
            break;
        }
    }
    if (!found) return 0;

    // Extract the 2 nonzero eigenpairs (column-major in evecs).
    int imin = 0;
    if (std::fabs(evals[1]) < std::fabs(evals[imin])) imin = 1;
    if (std::fabs(evals[2]) < std::fabs(evals[imin])) imin = 2;
    int ia = -1, ib = -1;
    for (int j = 0; j < 3; ++j) {
        if (j == imin) continue;
        if (ia < 0) ia = j; else ib = j;
    }
    if (evals[ia] < evals[ib]) std::swap(ia, ib);
    // evals[ia] >= 0 >= evals[ib]
    const double sa = std::sqrt(std::max(0.0, evals[ia]));
    const double sb = std::sqrt(std::max(0.0, -evals[ib]));
    const Vec3 va = {evecs[3*ia+0]*sa, evecs[3*ia+1]*sa, evecs[3*ia+2]*sa};
    const Vec3 vb = {evecs[3*ib+0]*sb, evecs[3*ib+1]*sb, evecs[3*ib+2]*sb};

    // Two homogeneous linear constraints on lambda: (va ± vb) . lambda = 0.
    // For each constraint, parameterize the 2D nullspace of n . lambda = 0 and solve M12 = (a12/a13)*M13?
    // Even cleaner: use two independent ratios from the quadratic equations:
    // n0*l1 + n1*l2 + n2*l3 = 0 -> solve pairwise using (a13*M12 - a12*M13) = 0.
    auto make_Q = [&](double ca, double cb, double cc, Mat3& Q) {
        Q[0] = ca + cb; Q[1] = -ca*b12; Q[2] = -cb*b13;
        Q[3] = -ca*b12; Q[4] = ca + cc; Q[5] = -cc*b23;
        Q[6] = -cb*b13; Q[7] = -cc*b23; Q[8] = cb + cc;
    };
    Mat3 Q{};
    make_Q(a13, -a12, 0.0, Q);  // a13*M12 - a12*M13 = 0

    int nposes = 0;
    for (int sgn = -1; sgn <= 1; sgn += 2) {
        const Vec3 n = v_add(va, v_scale(vb, double(sgn)));
        // Pick two basis vectors u, v orthogonal to n.
        const Vec3 ref = (std::fabs(n[0]) < 0.7) ? Vec3{1, 0, 0} : Vec3{0, 1, 0};
        const Vec3 nn = v_normalize(n);
        const Vec3 u = v_normalize(v_cross(nn, ref));
        const Vec3 v = v_cross(nn, u);
        // lambda = alpha * u + v (and handle alpha -> inf with lambda = u).
        auto try_dir = [&](const Vec3& dir) {
            if (nposes >= 4) return;
            Vec3 d = dir;
            if (d[0] + d[1] + d[2] < 0.0) d = v_scale(d, -1.0);
            if (!(d[0] > 1e-6 && d[1] > 1e-6 && d[2] > 1e-6)) return;
            const double m12 = d[0]*d[0] + d[1]*d[1] - 2.0*b12*d[0]*d[1];
            if (!(m12 > 1e-10)) return;
            const double scale = std::sqrt(a12 / m12);
            double l1 = d[0] * scale, l2 = d[1] * scale, l3 = d[2] * scale;
            refine_p3p_lambdas(b12, b13, b23, a12, a13, a23, l1, l2, l3);
            if (!(l1 > 1e-5 && l2 > 1e-5 && l3 > 1e-5)) return;
            const double e1 = std::fabs(l1*l1 + l2*l2 - 2.0*b12*l1*l2 - a12) / a12;
            const double e2 = std::fabs(l1*l1 + l3*l3 - 2.0*b13*l1*l3 - a13) / a13;
            const double e3 = std::fabs(l2*l2 + l3*l3 - 2.0*b23*l2*l3 - a23) / a23;
            if (e1 > 1e-4 || e2 > 1e-4 || e3 > 1e-4) return;
            Mat3 R;
            Vec3 t;
            if (!pose_from_3_points(v_scale(y1, l1), v_scale(y2, l2), v_scale(y3, l3), x1, x2, x3, R, t)) {
                return;
            }
            // Deduplicate identical solutions.
            for (int k = 0; k < nposes; ++k) {
                const Vec3 dt = v_sub(t, out_poses[k].second);
                if (v_norm(dt) < 1e-4 * std::sqrt(a12)) return;
            }
            out_poses[nposes++] = {R, t};
        };

        auto qform = [&](const Vec3& a, const Vec3& b) {
            const Vec3 qb = mat3_vec(Q, b);
            return v_dot(a, qb);
        };
        const double A = qform(u, u);
        const double B = 2.0 * qform(u, v);
        const double C = qform(v, v);
        if (std::fabs(A) < 1e-12) {
            if (std::fabs(B) > 1e-12) {
                const double alpha = -C / B;
                try_dir(v_add(v_scale(u, alpha), v));
            }
            try_dir(u);
        } else {
            const double disc = B*B - 4.0*A*C;
            if (disc >= 0.0) {
                const double sq = std::sqrt(disc);
                const double a1 = (-B + sq) / (2.0 * A);
                const double a2 = (-B - sq) / (2.0 * A);
                try_dir(v_add(v_scale(u, a1), v));
                try_dir(v_add(v_scale(u, a2), v));
            }
        }
    }
    return nposes;
}

// Compute 2x3 Jacobian d(proj)/d(p_cam) via central finite differences.
bool proj_jacobian_cam(const CameraRec& cam, const Vec3& pc, double J[2][3]) {
    if (!(pc[2] > 1e-6)) return false;
    const double eps = std::max(1e-6, 1e-5 * pc[2]);
    for (int k = 0; k < 3; ++k) {
        Vec3 pp = pc, pm = pc;
        pp[k] += eps;
        pm[k] -= eps;
        double up = 0, vp = 0, um = 0, vm = 0;
        if (!project_cam_point(cam, pp, up, vp) || !project_cam_point(cam, pm, um, vm)) return false;
        J[0][k] = (up - um) / (2.0 * eps);
        J[1][k] = (vp - vm) / (2.0 * eps);
    }
    return true;
}

// Pose-only Huber-LM refinement (6 DOF: left-perturbation w, t).
void refine_pose_only(
    const CameraRec& cam,
    const std::vector<std::pair<Vec3, std::pair<double, double>>>& obs,
    Mat3& R, Vec3& t,
    double inlier_thresh,
    double huber_delta,
    int max_iters = 12) {
    double lambda = 1e-3;
    auto eval_cost = [&](const Mat3& Rc, const Vec3& tc, size_t& inliers) {
        double cost = 0.0;
        inliers = 0;
        for (const auto& o : obs) {
            const Vec3 pc = v_add(mat3_vec(Rc, o.first), tc);
            double u = 0, v = 0;
            if (!project_cam_point(cam, pc, u, v)) continue;
            const double e = std::hypot(u - o.second.first, v - o.second.second);
            if (e <= inlier_thresh) {
                ++inliers;
                cost += huber_cost(e, huber_delta);
            }
        }
        return cost;
    };

    size_t cur_in = 0;
    double cur_cost = eval_cost(R, t, cur_in);
    if (cur_in < 4) return;

    for (int it = 0; it < max_iters; ++it) {
        double H[36] = {};
        double g[6] = {};
        size_t used = 0;
        for (const auto& o : obs) {
            const Vec3 q = mat3_vec(R, o.first);
            const Vec3 pc = v_add(q, t);
            double u = 0, v = 0;
            if (!project_cam_point(cam, pc, u, v)) continue;
            const double rx = u - o.second.first;
            const double ry = v - o.second.second;
            const double e = std::hypot(rx, ry);
            if (e > inlier_thresh) continue;
            double Jc[2][3];
            if (!proj_jacobian_cam(cam, pc, Jc)) continue;
            // For R_new = exp([w]_x) * R, t_new = t + dt: d(pc)/d(w) = -[R*X]_x
            const double S[3][3] = {
                {0.0,   q[2], -q[1]},
                {-q[2], 0.0,   q[0]},
                {q[1], -q[0],  0.0},
            };
            double J[2][6];
            for (int r = 0; r < 2; ++r) {
                for (int c = 0; c < 3; ++c) {
                    J[r][c] = Jc[r][0]*S[0][c] + Jc[r][1]*S[1][c] + Jc[r][2]*S[2][c];
                    J[r][3 + c] = Jc[r][c];
                }
            }
            const double w = huber_weight(e, huber_delta);
            for (int a = 0; a < 6; ++a) {
                g[a] -= w * (J[0][a] * rx + J[1][a] * ry);
                for (int b = 0; b < 6; ++b) {
                    H[6*a + b] += w * (J[0][a] * J[0][b] + J[1][a] * J[1][b]);
                }
            }
            ++used;
        }
        if (used < 4) break;
        for (int a = 0; a < 6; ++a) {
            H[6*a + a] += lambda * std::max(1.0, H[6*a + a]);
        }
        double A[36];
        double rhs[6];
        // Column-major copy (symmetric).
        for (int a = 0; a < 6; ++a) {
            rhs[a] = g[a];
            for (int b = 0; b < 6; ++b) A[6*b + a] = H[6*a + b];
        }
        __LAPACK_int n = 6, nrhs = 1, lda = 6, ldb = 6, info = 0;
        dposv_("U", &n, &nrhs, A, &lda, rhs, &ldb, &info);
        if (info != 0) { lambda *= 10.0; continue; }
        const Mat3 Rn = mat3_mul(so3_exp({rhs[0], rhs[1], rhs[2]}), R);
        const Vec3 tn = v_add(t, {rhs[3], rhs[4], rhs[5]});
        size_t new_in = 0;
        const double new_cost = eval_cost(Rn, tn, new_in);
        if (new_in >= cur_in && new_cost < cur_cost) {
            R = Rn; t = tn;
            const double rel = (cur_cost - new_cost) / std::max(1e-9, cur_cost);
            cur_cost = new_cost; cur_in = new_in;
            lambda = std::max(1e-6, lambda * 0.3);
            if (rel < 1e-6) break;
        } else {
            lambda = std::min(1e6, lambda * 5.0);
        }
    }
}

// DLT triangulation using Accelerate dsyev_ (4x4 smallest eigenvector of A^T A) + 4 GN steps.
bool triangulate_point_dlt(
    const std::vector<ImageRec>& imgs,
    const std::unordered_map<uint32_t, size_t>& img_id_to_idx,
    const std::unordered_map<int32_t, size_t>& cam_id_to_idx,
    const std::vector<CameraRec>& cams,
    const std::vector<TrackElem>& track,
    Vec3& out_x) {
    if (track.size() < 2) return false;
    double AtA[16] = {};
    size_t valid = 0;
    for (const auto& te : track) {
        auto iit = img_id_to_idx.find(te.image_id);
        if (iit == img_id_to_idx.end()) continue;
        const auto& im = imgs[iit->second];
        if (te.point2d_idx >= im.pts2d.size()) continue;
        auto cit = cam_id_to_idx.find(im.camera_id);
        if (cit == cam_id_to_idx.end()) continue;
        const auto& cam = cams[cit->second];
        double xn = 0, yn = 0;
        undistort_pixel_to_normalized(cam, im.pts2d[te.point2d_idx].x, im.pts2d[te.point2d_idx].y, xn, yn);
        const Mat3 R = quat_to_mat3(im.qw, im.qx, im.qy, im.qz);
        // P = [R | t]
        const double r0[4] = {xn*R[6] - R[0], xn*R[7] - R[1], xn*R[8] - R[2], xn*im.tz - im.tx};
        const double r1[4] = {yn*R[6] - R[3], yn*R[7] - R[4], yn*R[8] - R[5], yn*im.tz - im.ty};
        for (int a = 0; a < 4; ++a) {
            for (int b = 0; b < 4; ++b) {
                AtA[4*b + a] += r0[a]*r0[b] + r1[a]*r1[b];
            }
        }
        ++valid;
    }
    if (valid < 2) return false;
    double w[4] = {}, work[64] = {};
    __LAPACK_int n = 4, lda = 4, lwork = 64, info = 0;
    dsyev_("V", "U", &n, AtA, &lda, w, work, &lwork, &info);
    if (info != 0 || std::fabs(AtA[3]) < 1e-12) return false;
    Vec3 X = {AtA[0]/AtA[3], AtA[1]/AtA[3], AtA[2]/AtA[3]};
    if (!std::isfinite(X[0]) || !std::isfinite(X[1]) || !std::isfinite(X[2])) return false;

    // 4 Gauss-Newton polish iterations on exact camera reprojection.
    for (int it = 0; it < 4; ++it) {
        double H[6] = {};
        double g[3] = {};
        for (const auto& te : track) {
            auto iit = img_id_to_idx.find(te.image_id);
            if (iit == img_id_to_idx.end()) continue;
            const auto& im = imgs[iit->second];
            if (te.point2d_idx >= im.pts2d.size()) continue;
            auto cit = cam_id_to_idx.find(im.camera_id);
            if (cit == cam_id_to_idx.end()) continue;
            const auto& cam = cams[cit->second];
            const Mat3 R = quat_to_mat3(im.qw, im.qx, im.qy, im.qz);
            const Vec3 pc = v_add(mat3_vec(R, X), {im.tx, im.ty, im.tz});
            double u = 0, v = 0;
            if (!project_cam_point(cam, pc, u, v)) continue;
            double Jc[2][3];
            if (!proj_jacobian_cam(cam, pc, Jc)) continue;
            const double rx = u - im.pts2d[te.point2d_idx].x;
            const double ry = v - im.pts2d[te.point2d_idx].y;
            double J[2][3];
            for (int r = 0; r < 2; ++r)
                for (int c = 0; c < 3; ++c)
                    J[r][c] = Jc[r][0]*R[c] + Jc[r][1]*R[3+c] + Jc[r][2]*R[6+c];
            g[0] -= J[0][0]*rx + J[1][0]*ry;
            g[1] -= J[0][1]*rx + J[1][1]*ry;
            g[2] -= J[0][2]*rx + J[1][2]*ry;
            H[0] += J[0][0]*J[0][0] + J[1][0]*J[1][0];
            H[1] += J[0][0]*J[0][1] + J[1][0]*J[1][1];
            H[2] += J[0][0]*J[0][2] + J[1][0]*J[1][2];
            H[3] += J[0][1]*J[0][1] + J[1][1]*J[1][1];
            H[4] += J[0][1]*J[0][2] + J[1][1]*J[1][2];
            H[5] += J[0][2]*J[0][2] + J[1][2]*J[1][2];
        }
        H[0] += 1e-6; H[3] += 1e-6; H[5] += 1e-6;
        double invH[6];
        if (!sym3_inv(H, invH)) break;
        const Vec3 dx = sym3_mul_vec(invH, {g[0], g[1], g[2]});
        X = v_add(X, dx);
        if (v_norm(dx) < 1e-6) break;
    }
    out_x = X;
    return std::isfinite(X[0]) && std::isfinite(X[1]) && std::isfinite(X[2]);
}

// --- Intrinsic optimization parameter layout ---

struct CamOptSpec {
    std::vector<int> param_indices;  // indices inside CameraRec::params
    std::vector<double> prior_vals;
    std::vector<double> prior_weights;
};

CamOptSpec build_cam_opt_spec(const CameraRec& cam, bool refine_pp, bool freeze_non_pp,
                              double pp_ref_x, double pp_ref_y, double pp_sigma_frac) {
    CamOptSpec spec;
    const double max_dim = double(std::max<uint64_t>(1, std::max(cam.width, cam.height)));
    const double pp_sigma = std::max(1.0, pp_sigma_frac * max_dim);
    const double pp_w = 1.0 / (pp_sigma * pp_sigma);
    const double k_w = 1.0 / (0.5 * 0.5);

    auto add_f = [&](int idx) {
        spec.param_indices.push_back(idx);
        spec.prior_vals.push_back(cam.params[idx]);
        spec.prior_weights.push_back(0.0);
    };
    auto add_pp = [&](int idx, double ref) {
        spec.param_indices.push_back(idx);
        spec.prior_vals.push_back(ref);
        spec.prior_weights.push_back(pp_w);
    };
    auto add_k = [&](int idx) {
        spec.param_indices.push_back(idx);
        spec.prior_vals.push_back(0.0);
        spec.prior_weights.push_back(k_w);
    };
    auto add_p = [&](int idx) {
        const double p_w = 1.0 / (0.05 * 0.05);
        spec.param_indices.push_back(idx);
        spec.prior_vals.push_back(0.0);
        spec.prior_weights.push_back(p_w);
    };

    int ifx = 0, ify = 0, icx = 1, icy = 2;
    get_focal_pp_indices(cam.model_id, ifx, ify, icx, icy);
    if (freeze_non_pp) {
        if (refine_pp) {
            add_pp(icx, pp_ref_x);
            add_pp(icy, pp_ref_y);
        }
        return spec;
    }

    add_f(ifx);
    if (ify != ifx) add_f(ify);
    if (refine_pp) {
        add_pp(icx, pp_ref_x);
        add_pp(icy, pp_ref_y);
    }
    if (cam.model_id == 2) {
        add_k(3);
    } else if (cam.model_id == 3) {
        add_k(3); add_k(4);
    } else if (cam.model_id == 4) {
        add_k(4); add_k(5); add_p(6); add_p(7);
    }
    return spec;
}

inline bool is_refine_cancelled(const SfmRefineOptions& opts) {
    if (opts.cancel_flag && opts.cancel_flag->load(std::memory_order_relaxed)) return true;
    if (opts.should_cancel && opts.should_cancel()) return true;
    return false;
}

double compute_mean_reproj(
    const std::vector<CameraRec>& cams,
    const std::vector<ImageRec>& imgs,
    const std::vector<Point3DRec>& pts,
    const std::unordered_map<int32_t, size_t>& cam_idx_map,
    const std::unordered_map<uint64_t, size_t>& pt_idx_map,
    size_t* out_count = nullptr) {
    double sum = 0.0;
    size_t cnt = 0;
    for (const auto& im : imgs) {
        auto cit = cam_idx_map.find(im.camera_id);
        if (cit == cam_idx_map.end()) continue;
        const auto& cam = cams[cit->second];
        const Mat3 R = quat_to_mat3(im.qw, im.qx, im.qy, im.qz);
        const Vec3 t = {im.tx, im.ty, im.tz};
        for (const auto& p2 : im.pts2d) {
            if (p2.point3d_id == kInvalidPoint3D) continue;
            auto pit = pt_idx_map.find(p2.point3d_id);
            if (pit == pt_idx_map.end()) continue;
            const auto& pt = pts[pit->second];
            const Vec3 pc = v_add(mat3_vec(R, {pt.x, pt.y, pt.z}), t);
            double u = 0, v = 0;
            if (!project_cam_point(cam, pc, u, v)) continue;
            sum += std::hypot(u - p2.x, v - p2.y);
            ++cnt;
        }
    }
    if (out_count) *out_count = cnt;
    return (cnt > 0) ? (sum / double(cnt)) : 0.0;
}

void run_schur_ba(
    std::vector<CameraRec>& cams,
    std::vector<ImageRec>& imgs,
    std::vector<Point3DRec>& pts,
    const std::vector<CamOptSpec>& cam_specs,
    const SfmRefineOptions& opts,
    uint32_t max_iters) {
    const size_t M = imgs.size();
    const size_t C = cams.size();
    const size_t P = pts.size();
    if (M < 2 || P < 6 || max_iters == 0) return;

    std::unordered_map<uint32_t, size_t> img_map;
    for (size_t i = 0; i < M; ++i) img_map[static_cast<uint32_t>(imgs[i].image_id)] = i;
    std::unordered_map<int32_t, size_t> cam_map;
    for (size_t i = 0; i < C; ++i) cam_map[cams[i].camera_id] = i;
    std::unordered_map<uint64_t, size_t> pt_map;
    for (size_t i = 0; i < P; ++i) pt_map[pts[i].point_id] = i;

    std::vector<size_t> cam_off(C, 0);
    size_t D = 6 * M;
    for (size_t c = 0; c < C; ++c) {
        cam_off[c] = D;
        D += cam_specs[c].param_indices.size();
    }
    if (D == 0 || D > 4096) return;  // guard dense reduced Hessian memory

    // Pick gauge anchors: a0 = most valid observations, a1 = farthest from a0.
    std::vector<size_t> obs_cnt(M, 0);
    for (size_t m = 0; m < M; ++m) {
        for (const auto& p2 : imgs[m].pts2d) {
            if (p2.point3d_id != kInvalidPoint3D && pt_map.count(p2.point3d_id)) ++obs_cnt[m];
        }
    }
    size_t a0 = 0;
    for (size_t m = 1; m < M; ++m) if (obs_cnt[m] > obs_cnt[a0]) a0 = m;
    const Vec3 c0 = camera_center(imgs[a0]);
    size_t a1 = (a0 == 0 && M > 1) ? 1 : 0;
    double best_dist = -1.0;
    int a1_axis = 0;
    for (size_t m = 0; m < M; ++m) {
        if (m == a0) continue;
        const Vec3 d = v_sub(camera_center(imgs[m]), c0);
        const double dn = v_norm(d);
        if (dn > best_dist) {
            best_dist = dn;
            a1 = m;
            a1_axis = 0;
            if (std::fabs(d[1]) > std::fabs(d[a1_axis])) a1_axis = 1;
            if (std::fabs(d[2]) > std::fabs(d[a1_axis])) a1_axis = 2;
        }
    }

    // Build point-grouped observation lists for Schur elimination.
    struct ObsItem {
        uint32_t img_idx;
        uint32_t cam_idx;
        double u, v;
    };
    std::vector<std::vector<ObsItem>> pt_obs(P);
    for (size_t m = 0; m < M; ++m) {
        auto cit = cam_map.find(imgs[m].camera_id);
        if (cit == cam_map.end()) continue;
        const uint32_t cidx = static_cast<uint32_t>(cit->second);
        for (const auto& p2 : imgs[m].pts2d) {
            if (p2.point3d_id == kInvalidPoint3D) continue;
            auto pit = pt_map.find(p2.point3d_id);
            if (pit == pt_map.end()) continue;
            pt_obs[pit->second].push_back({static_cast<uint32_t>(m), cidx, p2.x, p2.y});
        }
    }

    // Save initial principal points for clamping.
    std::vector<double> init_cx(C, 0.0), init_cy(C, 0.0);
    for (size_t c = 0; c < C; ++c) {
        int ifx = 0, ify = 0, icx = 1, icy = 2;
        get_focal_pp_indices(cams[c].model_id, ifx, ify, icx, icy);
        init_cx[c] = 0.5 * double(cams[c].width);
        init_cy[c] = 0.5 * double(cams[c].height);
        (void)ifx; (void)ify;
    }

    auto eval_total_cost = [&](const std::vector<CameraRec>& cv,
                               const std::vector<ImageRec>& iv,
                               const std::vector<Point3DRec>& pv) -> double {
        double cost = 0.0;
        std::vector<Mat3> Rs(M);
        for (size_t m = 0; m < M; ++m) Rs[m] = quat_to_mat3(iv[m].qw, iv[m].qx, iv[m].qy, iv[m].qz);
        for (size_t j = 0; j < P; ++j) {
            const Vec3 X = {pv[j].x, pv[j].y, pv[j].z};
            for (const auto& o : pt_obs[j]) {
                const auto& im = iv[o.img_idx];
                const Vec3 pc = v_add(mat3_vec(Rs[o.img_idx], X), {im.tx, im.ty, im.tz});
                double u = 0, v = 0;
                if (!project_cam_point(cv[o.cam_idx], pc, u, v)) {
                    cost += 100.0;
                    continue;
                }
                const double e = std::hypot(u - o.u, v - o.v);
                cost += huber_cost(e, opts.huber_delta_px);
            }
        }
        // Regularization priors
        for (size_t c = 0; c < C; ++c) {
            const auto& sp = cam_specs[c];
            for (size_t k = 0; k < sp.param_indices.size(); ++k) {
                if (sp.prior_weights[k] > 0.0) {
                    const double diff = cv[c].params[sp.param_indices[k]] - sp.prior_vals[k];
                    cost += 0.5 * sp.prior_weights[k] * diff * diff;
                }
            }
        }
        return cost;
    };

    double cur_cost = eval_total_cost(cams, imgs, pts);
    double lambda = 1e-3;
    std::vector<double> S(D * D, 0.0);
    std::vector<double> b(D, 0.0);
    std::vector<double> A(D * D, 0.0);
    std::vector<double> dtheta(D, 0.0);

    // Per-point cached Schur quantities: raw undamped (Hpp, gp, E) + per-attempt invHpp.
    struct PtCache {
        double Hpp[6];
        double invHpp[6];
        Vec3 gp;
        std::vector<std::pair<int, Vec3>> E;
        bool valid = false;
        bool inv_valid = false;
    };
    std::vector<PtCache> pt_cache(P);

    for (uint32_t it = 0; it < max_iters; ++it) {
        if (is_refine_cancelled(opts)) return;
        std::fill(S.begin(), S.end(), 0.0);
        std::fill(b.begin(), b.end(), 0.0);

        std::vector<Mat3> Rs(M);
        for (size_t m = 0; m < M; ++m) Rs[m] = quat_to_mat3(imgs[m].qw, imgs[m].qx, imgs[m].qy, imgs[m].qz);

        // Intrinsic parameter priors
        for (size_t c = 0; c < C; ++c) {
            const auto& sp = cam_specs[c];
            for (size_t k = 0; k < sp.param_indices.size(); ++k) {
                const double w = sp.prior_weights[k];
                if (w > 0.0) {
                    const size_t idx = cam_off[c] + k;
                    S[idx * D + idx] += w;
                    b[idx] -= w * (cams[c].params[sp.param_indices[k]] - sp.prior_vals[k]);
                }
            }
        }
        // Gauge fixing priors
        for (size_t k = 0; k < 6; ++k) {
            const size_t idx = 6 * a0 + k;
            S[idx * D + idx] += 1e6;
        }
        {
            const size_t idx = 6 * a1 + 3 + static_cast<size_t>(a1_axis);
            S[idx * D + idx] += 1e6;
        }

        // Accumulate raw undamped U (into S), g_theta (into b), and per-point (Hpp, gp, E).
        for (size_t j = 0; j < P; ++j) {
            auto& pc_entry = pt_cache[j];
            pc_entry.E.clear();
            pc_entry.valid = false;
            pc_entry.inv_valid = false;
            if (pt_obs[j].size() < 2) continue;

            double Hpp[6] = {};
            Vec3 gp = {0.0, 0.0, 0.0};
            const Vec3 X = {pts[j].x, pts[j].y, pts[j].z};
            std::unordered_map<int, Vec3> E_map;

            struct ParamJac { int idx; double j0, j1; };
            std::vector<ParamJac> pjs;
            pjs.reserve(16);

            for (const auto& o : pt_obs[j]) {
                const auto& im = imgs[o.img_idx];
                const auto& cam = cams[o.cam_idx];
                const auto& R = Rs[o.img_idx];
                const Vec3 q = mat3_vec(R, X);
                const Vec3 pc = v_add(q, {im.tx, im.ty, im.tz});
                double u = 0, v = 0;
                if (!project_cam_point(cam, pc, u, v)) continue;
                const double rx = u - o.u;
                const double ry = v - o.v;
                const double e = std::hypot(rx, ry);
                double Jc[2][3];
                if (!proj_jacobian_cam(cam, pc, Jc)) continue;
                const double w = huber_weight(e, opts.huber_delta_px);

                pjs.clear();
                // For R_new = exp([w]_x) * R, t_new = t + dt: d(pc)/d(w) = -[R*X]_x
                const double Sx[3][3] = {
                    {0.0,   q[2], -q[1]},
                    {-q[2], 0.0,   q[0]},
                    {q[1], -q[0],  0.0},
                };
                const int mbase = static_cast<int>(6 * o.img_idx);
                for (int c = 0; c < 3; ++c) {
                    pjs.push_back({mbase + c,
                                   Jc[0][0]*Sx[0][c] + Jc[0][1]*Sx[1][c] + Jc[0][2]*Sx[2][c],
                                   Jc[1][0]*Sx[0][c] + Jc[1][1]*Sx[1][c] + Jc[1][2]*Sx[2][c]});
                    pjs.push_back({mbase + 3 + c, Jc[0][c], Jc[1][c]});
                }

                // Intrinsic Jacobian (central finite differences)
                const auto& sp = cam_specs[o.cam_idx];
                const int cbase = static_cast<int>(cam_off[o.cam_idx]);
                CameraRec tmp_cam = cam;
                for (size_t k = 0; k < sp.param_indices.size(); ++k) {
                    const int pi = sp.param_indices[k];
                    const bool is_dist = (cam.model_id == 2 && pi >= 3) ||
                                         (cam.model_id == 3 && pi >= 3) ||
                                         (cam.model_id == 4 && pi >= 4);
                    const double eps = is_dist ? 1e-6 : 1e-4;
                    const double orig = tmp_cam.params[pi];
                    tmp_cam.params[pi] = orig + eps;
                    double up = 0, vp = 0;
                    const bool okp = project_cam_point(tmp_cam, pc, up, vp);
                    tmp_cam.params[pi] = orig - eps;
                    double um = 0, vm = 0;
                    const bool okm = project_cam_point(tmp_cam, pc, um, vm);
                    tmp_cam.params[pi] = orig;
                    if (okp && okm) {
                        pjs.push_back({cbase + static_cast<int>(k),
                                       (up - um) / (2.0 * eps),
                                       (vp - vm) / (2.0 * eps)});
                    }
                }

                // Point Jacobian (2x3)
                double Jp[2][3];
                for (int r = 0; r < 2; ++r)
                    for (int c = 0; c < 3; ++c)
                        Jp[r][c] = Jc[r][0]*R[c] + Jc[r][1]*R[3+c] + Jc[r][2]*R[6+c];

                // Update raw U (into S), g_theta (into b), Hpp, gp, and E
                for (size_t a = 0; a < pjs.size(); ++a) {
                    const auto& pa = pjs[a];
                    b[pa.idx] -= w * (pa.j0 * rx + pa.j1 * ry);
                    for (size_t b2 = 0; b2 < pjs.size(); ++b2) {
                        const auto& pb = pjs[b2];
                        S[size_t(pa.idx) * D + size_t(pb.idx)] += w * (pa.j0 * pb.j0 + pa.j1 * pb.j1);
                    }
                    Vec3& erow = E_map[pa.idx];
                    erow[0] += w * (pa.j0 * Jp[0][0] + pa.j1 * Jp[1][0]);
                    erow[1] += w * (pa.j0 * Jp[0][1] + pa.j1 * Jp[1][1]);
                    erow[2] += w * (pa.j0 * Jp[0][2] + pa.j1 * Jp[1][2]);
                }

                gp[0] -= w * (Jp[0][0]*rx + Jp[1][0]*ry);
                gp[1] -= w * (Jp[0][1]*rx + Jp[1][1]*ry);
                gp[2] -= w * (Jp[0][2]*rx + Jp[1][2]*ry);
                Hpp[0] += w * (Jp[0][0]*Jp[0][0] + Jp[1][0]*Jp[1][0]);
                Hpp[1] += w * (Jp[0][0]*Jp[0][1] + Jp[1][0]*Jp[1][1]);
                Hpp[2] += w * (Jp[0][0]*Jp[0][2] + Jp[1][0]*Jp[1][2]);
                Hpp[3] += w * (Jp[0][1]*Jp[0][1] + Jp[1][1]*Jp[1][1]);
                Hpp[4] += w * (Jp[0][1]*Jp[0][2] + Jp[1][1]*Jp[1][2]);
                Hpp[5] += w * (Jp[0][2]*Jp[0][2] + Jp[1][2]*Jp[1][2]);
            }

            std::memcpy(pc_entry.Hpp, Hpp, sizeof(Hpp));
            pc_entry.gp = gp;
            pc_entry.E.assign(E_map.begin(), E_map.end());
            pc_entry.valid = true;
        }

        // Exact Levenberg-Marquardt Schur complement damping per attempt.
        bool accepted = false;
        for (int attempt = 0; attempt < 5; ++attempt) {
            for (size_t i = 0; i < D; ++i) {
                dtheta[i] = b[i];
                for (size_t j = 0; j < D; ++j) {
                    A[j * D + i] = S[i * D + j];  // column-major
                }
                const double d = std::max(1e-4, S[i * D + i]);
                A[i * D + i] += lambda * d;
            }
            for (size_t j = 0; j < P; ++j) {
                auto& pc_entry = pt_cache[j];
                pc_entry.inv_valid = false;
                if (!pc_entry.valid) continue;
                double Hpp_d[6];
                std::memcpy(Hpp_d, pc_entry.Hpp, sizeof(Hpp_d));
                Hpp_d[0] += lambda * std::max(1e-4, Hpp_d[0]);
                Hpp_d[3] += lambda * std::max(1e-4, Hpp_d[3]);
                Hpp_d[5] += lambda * std::max(1e-4, Hpp_d[5]);
                if (!sym3_inv(Hpp_d, pc_entry.invHpp)) continue;
                pc_entry.inv_valid = true;
                const Vec3 inv_gp = sym3_mul_vec(pc_entry.invHpp, pc_entry.gp);
                for (const auto& ea : pc_entry.E) {
                    dtheta[ea.first] -= v_dot(ea.second, inv_gp);
                    const Vec3 inv_ea = sym3_mul_vec(pc_entry.invHpp, ea.second);
                    for (const auto& eb : pc_entry.E) {
                        A[size_t(eb.first) * D + size_t(ea.first)] -= v_dot(inv_ea, eb.second);
                    }
                }
            }
            __LAPACK_int n = static_cast<__LAPACK_int>(D), nrhs = 1, lda = n, ldb = n, info = 0;
            dposv_("U", &n, &nrhs, A.data(), &lda, dtheta.data(), &ldb, &info);
            if (info != 0) {
                lambda = std::min(1e8, lambda * 10.0);
                continue;
            }

            // Build trial state
            auto trial_cams = cams;
            auto trial_imgs = imgs;
            auto trial_pts = pts;
            for (size_t m = 0; m < M; ++m) {
                const Mat3 Rn = mat3_mul(so3_exp({dtheta[6*m], dtheta[6*m+1], dtheta[6*m+2]}), Rs[m]);
                mat3_to_quat(Rn, trial_imgs[m].qw, trial_imgs[m].qx, trial_imgs[m].qy, trial_imgs[m].qz);
                trial_imgs[m].tx += dtheta[6*m + 3];
                trial_imgs[m].ty += dtheta[6*m + 4];
                trial_imgs[m].tz += dtheta[6*m + 5];
            }
            for (size_t c = 0; c < C; ++c) {
                auto& tc = trial_cams[c];
                const auto& sp = cam_specs[c];
                int ifx = 0, ify = 0, icx = 1, icy = 2;
                get_focal_pp_indices(tc.model_id, ifx, ify, icx, icy);
                const double max_dim = double(std::max<uint64_t>(1, std::max(tc.width, tc.height)));
                const double max_dx = opts.max_pp_shift_frac * double(tc.width);
                const double max_dy = opts.max_pp_shift_frac * double(tc.height);
                for (size_t k = 0; k < sp.param_indices.size(); ++k) {
                    const int pi = sp.param_indices[k];
                    double val = tc.params[pi] + dtheta[cam_off[c] + k];
                    if (pi == ifx || pi == ify) {
                        val = std::clamp(val, 0.25 * max_dim, 8.0 * max_dim);
                    } else if (pi == icx) {
                        val = std::clamp(val, init_cx[c] - max_dx, init_cx[c] + max_dx);
                    } else if (pi == icy) {
                        val = std::clamp(val, init_cy[c] - max_dy, init_cy[c] + max_dy);
                    } else {
                        val = std::clamp(val, -1.5, 1.5);
                    }
                    tc.params[pi] = val;
                }
            }
            for (size_t j = 0; j < P; ++j) {
                if (!pt_cache[j].inv_valid) continue;
                Vec3 rhs_p = pt_cache[j].gp;
                for (const auto& ea : pt_cache[j].E) {
                    const double dt = dtheta[ea.first];
                    rhs_p[0] -= ea.second[0] * dt;
                    rhs_p[1] -= ea.second[1] * dt;
                    rhs_p[2] -= ea.second[2] * dt;
                }
                const Vec3 dX = sym3_mul_vec(pt_cache[j].invHpp, rhs_p);
                trial_pts[j].x += dX[0];
                trial_pts[j].y += dX[1];
                trial_pts[j].z += dX[2];
            }

            const double trial_cost = eval_total_cost(trial_cams, trial_imgs, trial_pts);
            if (std::isfinite(trial_cost) && trial_cost < cur_cost) {
                const double rel = (cur_cost - trial_cost) / std::max(1e-9, cur_cost);
                cams = std::move(trial_cams);
                imgs = std::move(trial_imgs);
                pts = std::move(trial_pts);
                cur_cost = trial_cost;
                lambda = std::max(1e-6, lambda * 0.3);
                accepted = true;
                if (rel < 1e-5) return;
                break;
            }
            lambda = std::min(1e8, lambda * 5.0);
        }
        if (!accepted && lambda >= 1e7) break;
    }
}

}  // namespace

SfmRefineResult refine_colmap_sparse_model(
    const std::string& sparse_dir_str,
    const SfmRefineOptions& opts) {
    SfmRefineResult res;
    const fs::path dir(sparse_dir_str);
    bool is_bin = false;
    if (fs::is_regular_file(dir / "cameras.bin") &&
        fs::is_regular_file(dir / "images.bin") &&
        fs::is_regular_file(dir / "points3D.bin")) {
        is_bin = true;
    } else if (fs::is_regular_file(dir / "cameras.txt") &&
               fs::is_regular_file(dir / "images.txt") &&
               fs::is_regular_file(dir / "points3D.txt")) {
        is_bin = false;
    } else {
        res.message = "COLMAP sparse model files not found in " + sparse_dir_str;
        return res;
    }

    std::vector<CameraRec> cams;
    std::vector<ImageRec> imgs;
    std::vector<Point3DRec> pts;
    const bool loaded = is_bin ? read_model_bin(dir, cams, imgs, pts) : read_model_txt(dir, cams, imgs, pts);
    if (!loaded || cams.empty() || imgs.size() < 2) {
        res.message = "Failed loading COLMAP sparse model from " + sparse_dir_str;
        return res;
    }

    std::vector<CameraRec> orig_cams = cams;
    auto rebuild_maps = [&](std::unordered_map<uint32_t, size_t>& img_map,
                            std::unordered_map<int32_t, size_t>& cam_map,
                            std::unordered_map<uint64_t, size_t>& pt_map) {
        img_map.clear(); cam_map.clear(); pt_map.clear();
        for (size_t i = 0; i < imgs.size(); ++i) img_map[static_cast<uint32_t>(imgs[i].image_id)] = i;
        for (size_t i = 0; i < cams.size(); ++i) cam_map[cams[i].camera_id] = i;
        for (size_t i = 0; i < pts.size(); ++i) pt_map[pts[i].point_id] = i;
    };

    std::unordered_map<uint32_t, size_t> img_map;
    std::unordered_map<int32_t, size_t> cam_map;
    std::unordered_map<uint64_t, size_t> pt_map;
    rebuild_maps(img_map, cam_map, pt_map);

    res.num_cameras = cams.size();
    res.num_images = imgs.size();
    res.num_points = pts.size();
    res.mean_reproj_before = compute_mean_reproj(cams, imgs, pts, cam_map, pt_map);

    // --- Pass A: Outlier Detection & Lambda-Twist P3P Pose-Retry Loop ---
    if (opts.pose_retry && !pts.empty()) {
        std::vector<bool> flagged(imgs.size(), false);
        for (size_t m = 0; m < imgs.size(); ++m) {
            auto cit = cam_map.find(imgs[m].camera_id);
            if (cit == cam_map.end()) continue;
            const auto& cam = cams[cit->second];
            const Mat3 R = quat_to_mat3(imgs[m].qw, imgs[m].qx, imgs[m].qy, imgs[m].qz);
            const Vec3 t = {imgs[m].tx, imgs[m].ty, imgs[m].tz};
            std::vector<double> errs;
            size_t inliers = 0;
            for (const auto& p2 : imgs[m].pts2d) {
                if (p2.point3d_id == kInvalidPoint3D) continue;
                auto pit = pt_map.find(p2.point3d_id);
                if (pit == pt_map.end()) continue;
                const auto& pt = pts[pit->second];
                const Vec3 pc = v_add(mat3_vec(R, {pt.x, pt.y, pt.z}), t);
                double u = 0, v = 0;
                if (!project_cam_point(cam, pc, u, v)) {
                    errs.push_back(1e6);
                    continue;
                }
                const double e = std::hypot(u - p2.x, v - p2.y);
                errs.push_back(e);
                if (e <= opts.inlier_thresh_px) ++inliers;
            }
            if (errs.size() >= 6) {
                std::sort(errs.begin(), errs.end());
                const double med = errs[errs.size() / 2];
                const double ratio = double(inliers) / double(errs.size());
                if (med > opts.outlier_reproj_px || ratio < 0.70) {
                    flagged[m] = true;
                }
            }
        }

        for (size_t m = 0; m < imgs.size(); ++m) {
            if (is_refine_cancelled(opts)) {
                res.message = "Cancelled";
                return res;
            }
            if (!flagged[m]) continue;
            auto cit = cam_map.find(imgs[m].camera_id);
            if (cit == cam_map.end()) continue;
            const auto& cam = cams[cit->second];
            ++res.retried_cameras;

            // Prefer 3D points observed by at least 1 non-flagged image.
            std::vector<std::pair<Vec3, std::pair<double, double>>> obs_clean, obs_all;
            for (const auto& p2 : imgs[m].pts2d) {
                if (p2.point3d_id == kInvalidPoint3D) continue;
                auto pit = pt_map.find(p2.point3d_id);
                if (pit == pt_map.end()) continue;
                const auto& pt = pts[pit->second];
                const Vec3 X = {pt.x, pt.y, pt.z};
                obs_all.push_back({X, {p2.x, p2.y}});
                bool has_good_other = false;
                for (const auto& te : pt.track) {
                    auto oit = img_map.find(te.image_id);
                    if (oit != img_map.end() && oit->second != m && !flagged[oit->second]) {
                        has_good_other = true;
                        break;
                    }
                }
                if (has_good_other) obs_clean.push_back({X, {p2.x, p2.y}});
            }
            const auto& obs = (obs_clean.size() >= 6) ? obs_clean : obs_all;
            if (obs.size() < 6) continue;

            // Score existing pose on obs.
            auto score_pose = [&](const Mat3& R, const Vec3& t, size_t& out_in) -> double {
                double cost = 0.0;
                out_in = 0;
                for (const auto& o : obs) {
                    const Vec3 pc = v_add(mat3_vec(R, o.first), t);
                    double u = 0, v = 0;
                    if (!project_cam_point(cam, pc, u, v)) {
                        cost += huber_cost(opts.inlier_thresh_px * 2.0, opts.huber_delta_px);
                        continue;
                    }
                    const double e = std::hypot(u - o.second.first, v - o.second.second);
                    if (e <= opts.inlier_thresh_px) {
                        ++out_in;
                        cost += huber_cost(e, opts.huber_delta_px);
                    } else {
                        cost += huber_cost(opts.inlier_thresh_px * 2.0, opts.huber_delta_px);
                    }
                }
                return cost;
            };

            size_t old_in = 0;
            const double old_cost = score_pose(quat_to_mat3(imgs[m].qw, imgs[m].qx, imgs[m].qy, imgs[m].qz),
                                               {imgs[m].tx, imgs[m].ty, imgs[m].tz}, old_in);

            // Undistort unit bearing vectors for P3P.
            std::vector<Vec3> bearings(obs.size());
            for (size_t k = 0; k < obs.size(); ++k) {
                double xn = 0, yn = 0;
                undistort_pixel_to_normalized(cam, obs[k].second.first, obs[k].second.second, xn, yn);
                bearings[k] = v_normalize({xn, yn, 1.0});
            }

            std::mt19937 rng(42u + static_cast<uint32_t>(m));
            std::uniform_int_distribution<size_t> dist(0, obs.size() - 1);
            size_t best_in = 0;
            double best_cost = std::numeric_limits<double>::max();
            Mat3 best_R = quat_to_mat3(imgs[m].qw, imgs[m].qx, imgs[m].qy, imgs[m].qz);
            Vec3 best_t = {imgs[m].tx, imgs[m].ty, imgs[m].tz};

            std::array<std::pair<Mat3, Vec3>, 4> cands;
            for (int iter = 0; iter < 250; ++iter) {
                const size_t i0 = dist(rng);
                size_t i1 = dist(rng), i2 = dist(rng);
                if (i1 == i0) i1 = (i1 + 1) % obs.size();
                if (i2 == i0 || i2 == i1) i2 = (i2 + 2) % obs.size();
                if (i2 == i0 || i2 == i1) i2 = (i2 + 1) % obs.size();
                const int ns = lambda_twist_p3p(
                    bearings[i0], bearings[i1], bearings[i2],
                    obs[i0].first, obs[i1].first, obs[i2].first, cands);
                for (int s = 0; s < ns; ++s) {
                    size_t cin = 0;
                    const double cc = score_pose(cands[s].first, cands[s].second, cin);
                    if (cin > best_in || (cin == best_in && cc < best_cost)) {
                        best_in = cin;
                        best_cost = cc;
                        best_R = cands[s].first;
                        best_t = cands[s].second;
                    }
                }
                if (best_in > obs.size() * 9 / 10 && iter >= 40) break;
            }

            if (best_in >= 6) {
                refine_pose_only(cam, obs, best_R, best_t, opts.inlier_thresh_px * 1.5, opts.huber_delta_px, 12);
                size_t new_in = 0;
                const double new_cost = score_pose(best_R, best_t, new_in);
                if (new_in >= std::max<size_t>(6, old_in) &&
                    (new_in > old_in || new_cost < old_cost * 0.95)) {
                    mat3_to_quat(best_R, imgs[m].qw, imgs[m].qx, imgs[m].qy, imgs[m].qz);
                    imgs[m].tx = best_t[0]; imgs[m].ty = best_t[1]; imgs[m].tz = best_t[2];
                    flagged[m] = false;
                    ++res.recovered_cameras;
                }
            }
        }

        // Prune gross outlier observations (> 6.0 px or behind camera).
        std::unordered_set<uint64_t> dirty_pts;
        for (size_t m = 0; m < imgs.size(); ++m) {
            auto cit = cam_map.find(imgs[m].camera_id);
            if (cit == cam_map.end()) continue;
            const auto& cam = cams[cit->second];
            const Mat3 R = quat_to_mat3(imgs[m].qw, imgs[m].qx, imgs[m].qy, imgs[m].qz);
            const Vec3 t = {imgs[m].tx, imgs[m].ty, imgs[m].tz};
            const uint32_t iid = static_cast<uint32_t>(imgs[m].image_id);
            for (uint32_t k = 0; k < static_cast<uint32_t>(imgs[m].pts2d.size()); ++k) {
                auto& p2 = imgs[m].pts2d[k];
                if (p2.point3d_id == kInvalidPoint3D) continue;
                auto pit = pt_map.find(p2.point3d_id);
                if (pit == pt_map.end()) {
                    p2.point3d_id = kInvalidPoint3D;
                    continue;
                }
                const auto& pt = pts[pit->second];
                const Vec3 pc = v_add(mat3_vec(R, {pt.x, pt.y, pt.z}), t);
                double u = 0, v = 0;
                const bool ok = project_cam_point(cam, pc, u, v);
                const double e = ok ? std::hypot(u - p2.x, v - p2.y) : 1e9;
                if (!ok || e > 6.0) {
                    const uint64_t pid = p2.point3d_id;
                    p2.point3d_id = kInvalidPoint3D;
                    auto& tr = pts[pit->second].track;
                    tr.erase(std::remove_if(tr.begin(), tr.end(),
                        [&](const TrackElem& te) { return te.image_id == iid && te.point2d_idx == k; }), tr.end());
                    dirty_pts.insert(pid);
                    ++res.pruned_observations;
                }
            }
        }

        // Re-triangulate 3D points whose mean residual > 3.0 px.
        for (auto& pt : pts) {
            if (pt.track.size() < 2) continue;
            double sum_e = 0.0;
            size_t cnt = 0;
            for (const auto& te : pt.track) {
                auto iit = img_map.find(te.image_id);
                if (iit == img_map.end()) continue;
                const auto& im = imgs[iit->second];
                if (te.point2d_idx >= im.pts2d.size()) continue;
                auto cit = cam_map.find(im.camera_id);
                if (cit == cam_map.end()) continue;
                const Mat3 R = quat_to_mat3(im.qw, im.qx, im.qy, im.qz);
                const Vec3 pc = v_add(mat3_vec(R, {pt.x, pt.y, pt.z}), {im.tx, im.ty, im.tz});
                double u = 0, v = 0;
                if (!project_cam_point(cams[cit->second], pc, u, v)) { sum_e += 100.0; ++cnt; continue; }
                sum_e += std::hypot(u - im.pts2d[te.point2d_idx].x, v - im.pts2d[te.point2d_idx].y);
                ++cnt;
            }
            if (cnt < 2 || (sum_e / double(cnt)) <= 3.0) continue;
            Vec3 new_x;
            if (!triangulate_point_dlt(imgs, img_map, cam_map, cams, pt.track, new_x)) continue;
            double new_sum = 0.0;
            bool all_front = true;
            for (const auto& te : pt.track) {
                auto iit = img_map.find(te.image_id);
                if (iit == img_map.end()) continue;
                const auto& im = imgs[iit->second];
                auto cit = cam_map.find(im.camera_id);
                if (cit == cam_map.end()) continue;
                const Mat3 R = quat_to_mat3(im.qw, im.qx, im.qy, im.qz);
                const Vec3 pc = v_add(mat3_vec(R, new_x), {im.tx, im.ty, im.tz});
                double u = 0, v = 0;
                if (!project_cam_point(cams[cit->second], pc, u, v)) { all_front = false; break; }
                new_sum += std::hypot(u - im.pts2d[te.point2d_idx].x, v - im.pts2d[te.point2d_idx].y);
            }
            if (all_front && new_sum < sum_e) {
                pt.x = new_x[0]; pt.y = new_x[1]; pt.z = new_x[2];
                ++res.retriangulated_points;
            }
        }

        // Drop points with < 2 track elements and clear dangling 2D refs.
        std::unordered_set<uint64_t> dropped;
        std::vector<Point3DRec> kept_pts;
        kept_pts.reserve(pts.size());
        for (auto& pt : pts) {
            if (pt.track.size() < 2) dropped.insert(pt.point_id);
            else kept_pts.push_back(std::move(pt));
        }
        if (!dropped.empty()) {
            for (auto& im : imgs) {
                for (auto& p2 : im.pts2d) {
                    if (p2.point3d_id != kInvalidPoint3D && dropped.count(p2.point3d_id)) {
                        p2.point3d_id = kInvalidPoint3D;
                    }
                }
            }
        }
        pts = std::move(kept_pts);
        rebuild_maps(img_map, cam_map, pt_map);
    }

    // --- Pass B: Schur-Complement Huber-LM BA with (cx, cy) Optimization ---
    if (opts.max_ba_iters > 0 && imgs.size() >= 2 && pts.size() >= 6) {
        const uint32_t stage1_iters = (opts.per_image_principal_point && opts.refine_principal_point && imgs.size() > cams.size())
            ? std::min<uint32_t>(6u, opts.max_ba_iters)
            : opts.max_ba_iters;
        std::vector<CamOptSpec> specs(cams.size());
        for (size_t c = 0; c < cams.size(); ++c) {
            specs[c] = build_cam_opt_spec(
                cams[c], opts.refine_principal_point, false,
                0.5 * double(cams[c].width), 0.5 * double(cams[c].height), 0.08);
        }
        run_schur_ba(cams, imgs, pts, specs, opts, stage1_iters);

        if (opts.per_image_principal_point && opts.refine_principal_point &&
            imgs.size() > cams.size() && opts.max_ba_iters > stage1_iters) {
            // Split each image to its own camera_id initialized from its group's refined camera.
            std::vector<CameraRec> per_img_cams;
            per_img_cams.reserve(imgs.size());
            std::vector<CamOptSpec> per_img_specs;
            per_img_specs.reserve(imgs.size());
            for (size_t m = 0; m < imgs.size(); ++m) {
                const auto& src_cam = cams[cam_map.at(imgs[m].camera_id)];
                CameraRec nc = src_cam;
                nc.camera_id = static_cast<int32_t>(m + 1);
                int ifx = 0, ify = 0, icx = 1, icy = 2;
                get_focal_pp_indices(src_cam.model_id, ifx, ify, icx, icy);
                per_img_specs.push_back(build_cam_opt_spec(
                    nc, true, true, src_cam.params[icx], src_cam.params[icy], 0.03));
                imgs[m].camera_id = nc.camera_id;
                per_img_cams.push_back(std::move(nc));
            }
            cams = std::move(per_img_cams);
            rebuild_maps(img_map, cam_map, pt_map);
            run_schur_ba(cams, imgs, pts, per_img_specs, opts, opts.max_ba_iters - stage1_iters);
        }
    }

    // Update per-point errors
    for (auto& pt : pts) {
        double sum_e = 0.0;
        size_t cnt = 0;
        for (const auto& te : pt.track) {
            auto iit = img_map.find(te.image_id);
            if (iit == img_map.end()) continue;
            const auto& im = imgs[iit->second];
            if (te.point2d_idx >= im.pts2d.size()) continue;
            auto cit = cam_map.find(im.camera_id);
            if (cit == cam_map.end()) continue;
            const Mat3 R = quat_to_mat3(im.qw, im.qx, im.qy, im.qz);
            const Vec3 pc = v_add(mat3_vec(R, {pt.x, pt.y, pt.z}), {im.tx, im.ty, im.tz});
            double u = 0, v = 0;
            if (!project_cam_point(cams[cit->second], pc, u, v)) continue;
            sum_e += std::hypot(u - im.pts2d[te.point2d_idx].x, v - im.pts2d[te.point2d_idx].y);
            ++cnt;
        }
        pt.error = (cnt > 0) ? (sum_e / double(cnt)) : 0.0;
    }

    res.num_cameras = cams.size();
    res.num_images = imgs.size();
    res.num_points = pts.size();
    size_t obs_after = 0;
    res.mean_reproj_after = compute_mean_reproj(cams, imgs, pts, cam_map, pt_map, &obs_after);

    // Compute max principal point shift vs original cameras
    std::unordered_map<int32_t, const CameraRec*> orig_map;
    for (const auto& oc : orig_cams) orig_map[oc.camera_id] = &oc;
    for (const auto& c : cams) {
        int ifx = 0, ify = 0, icx = 1, icy = 2;
        get_focal_pp_indices(c.model_id, ifx, ify, icx, icy);
        double refx = 0.5 * double(c.width), refy = 0.5 * double(c.height);
        auto oit = orig_map.find(c.camera_id);
        if (oit != orig_map.end()) {
            refx = oit->second->params[icx];
            refy = oit->second->params[icy];
        }
        const double shift = std::hypot(c.params[icx] - refx, c.params[icy] - refy);
        res.max_pp_shift_px = std::max(res.max_pp_shift_px, shift);
    }

    if (is_refine_cancelled(opts)) {
        res.message = "Cancelled";
        return res;
    }

    const bool usable = (!pts.empty() && obs_after >= 2u);
    if (!usable) {
        res.ok = false;
        res.modified = false;
        res.message = "Refinement discarded: no surviving 3D observations";
        return res;
    }

    res.ok = true;
    const bool improved = (res.mean_reproj_after <= res.mean_reproj_before + 1e-6) || (res.recovered_cameras > 0);
    if (improved) {
        const bool wrote = is_bin ? write_model_bin(dir, cams, imgs, pts) : write_model_txt(dir, cams, imgs, pts);
        if (!wrote) {
            res.ok = false;
            res.message = "Failed writing refined COLMAP sparse model";
            return res;
        }
        res.modified = true;
    }
    return res;
}

}  // namespace igs_metal
