#import <Foundation/Foundation.h>

#include "metal/cli/plinth_align.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace fs = std::filesystem;

namespace igs_metal {

namespace {

using Vec3 = std::array<double, 3>;
using Mat3 = std::array<std::array<double, 3>, 3>;

struct CamRec {
    int32_t model_id = 0;
    uint64_t width = 0;
    uint64_t height = 0;
    std::vector<double> params;
};

struct ImgRec {
    int32_t image_id = 0;
    double qw = 1.0, qx = 0.0, qy = 0.0, qz = 0.0;
    double tx = 0.0, ty = 0.0, tz = 0.0;
    int32_t camera_id = 0;
    std::string name;
    std::vector<uint8_t> pts_blob;  // raw binary 2D points (24 bytes each)
    std::string pts_line;           // raw text line
};

struct Pt3DRec {
    uint64_t point_id = 0;
    double x = 0.0, y = 0.0, z = 0.0;
    uint8_t rgb_err[11]{};  // binary: 3 uint8 + double error
    uint64_t track_len = 0;
    std::vector<uint8_t> track_blob;
    std::string txt_tail;
};

Mat3 mat3_identity() {
    return {{{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}}};
}

Mat3 mat3_transpose(const Mat3& m) {
    Mat3 r{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            r[i][j] = m[j][i];
    return r;
}

Mat3 mat3_mul(const Mat3& a, const Mat3& b) {
    Mat3 r{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            r[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
    return r;
}

Vec3 mat3_vec(const Mat3& m, const Vec3& v) {
    return {
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    };
}

Mat3 quat_wxyz_to_mat3(double qw, double qx, double qy, double qz) {
    const double n = std::sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
    if (n > 1e-12) { qw /= n; qx /= n; qy /= n; qz /= n; }
    return {{{
        1.0 - 2.0 * (qy * qy + qz * qz),
        2.0 * (qx * qy - qw * qz),
        2.0 * (qx * qz + qw * qy),
    }, {
        2.0 * (qx * qy + qw * qz),
        1.0 - 2.0 * (qx * qx + qz * qz),
        2.0 * (qy * qz - qw * qx),
    }, {
        2.0 * (qx * qz - qw * qy),
        2.0 * (qy * qz + qw * qx),
        1.0 - 2.0 * (qx * qx + qy * qy),
    }}};
}

void mat3_to_quat_wxyz(const Mat3& R, double& qw, double& qx, double& qy, double& qz) {
    const double tr = R[0][0] + R[1][1] + R[2][2];
    if (tr > 0.0) {
        const double s = std::sqrt(tr + 1.0) * 2.0;
        qw = 0.25 * s;
        qx = (R[2][1] - R[1][2]) / s;
        qy = (R[0][2] - R[2][0]) / s;
        qz = (R[1][0] - R[0][1]) / s;
    } else if (R[0][0] > R[1][1] && R[0][0] > R[2][2]) {
        const double s = std::sqrt(1.0 + R[0][0] - R[1][1] - R[2][2]) * 2.0;
        qw = (R[2][1] - R[1][2]) / s;
        qx = 0.25 * s;
        qy = (R[0][1] + R[1][0]) / s;
        qz = (R[0][2] + R[2][0]) / s;
    } else if (R[1][1] > R[2][2]) {
        const double s = std::sqrt(1.0 + R[1][1] - R[0][0] - R[2][2]) * 2.0;
        qw = (R[0][2] - R[2][0]) / s;
        qx = (R[0][1] + R[1][0]) / s;
        qy = 0.25 * s;
        qz = (R[1][2] + R[2][1]) / s;
    } else {
        const double s = std::sqrt(1.0 + R[2][2] - R[0][0] - R[1][1]) * 2.0;
        qw = (R[1][0] - R[0][1]) / s;
        qx = (R[0][2] + R[2][0]) / s;
        qy = (R[1][2] + R[2][1]) / s;
        qz = 0.25 * s;
    }
    const double n = std::sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
    if (n > 1e-12) { qw /= n; qx /= n; qy /= n; qz /= n; }
    else { qw = 1.0; qx = qy = qz = 0.0; }
}

Mat3 rotation_between_unit_vectors(const Vec3& a, const Vec3& b) {
    const double dot = std::clamp(a[0] * b[0] + a[1] * b[1] + a[2] * b[2], -1.0, 1.0);
    if (dot > 0.9999999) return mat3_identity();
    if (dot < -0.9999999) {
        const Vec3 ref = (std::abs(a[0]) < 0.9) ? Vec3{1.0, 0.0, 0.0} : Vec3{0.0, 0.0, 1.0};
        Vec3 v{
            a[1] * ref[2] - a[2] * ref[1],
            a[2] * ref[0] - a[0] * ref[2],
            a[0] * ref[1] - a[1] * ref[0],
        };
        const double vn = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        v[0] /= vn; v[1] /= vn; v[2] /= vn;
        return {{{
            2.0 * v[0] * v[0] - 1.0, 2.0 * v[0] * v[1],       2.0 * v[0] * v[2],
        }, {
            2.0 * v[1] * v[0],       2.0 * v[1] * v[1] - 1.0, 2.0 * v[1] * v[2],
        }, {
            2.0 * v[2] * v[0],       2.0 * v[2] * v[1],       2.0 * v[2] * v[2] - 1.0,
        }}};
    }
    const Vec3 v{
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    };
    const double s2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    const double k = (s2 > 1e-18) ? (1.0 - dot) / s2 : 0.0;
    const Mat3 vx{{
        {0.0, -v[2], v[1]},
        {v[2], 0.0, -v[0]},
        {-v[1], v[0], 0.0},
    }};
    const Mat3 vx2 = mat3_mul(vx, vx);
    Mat3 r = mat3_identity();
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            r[i][j] += vx[i][j] + vx2[i][j] * k;
    return r;
}

int32_t camera_model_id_from_name(const std::string& name) {
    if (name == "SIMPLE_PINHOLE") return 0;
    if (name == "PINHOLE") return 1;
    if (name == "SIMPLE_RADIAL") return 2;
    if (name == "RADIAL") return 3;
    if (name == "OPENCV") return 4;
    if (name == "OPENCV_FISHEYE") return 5;
    if (name == "FULL_OPENCV") return 6;
    return 2;
}

size_t camera_param_count(int32_t model_id) {
    switch (model_id) {
        case 0: return 3;
        case 1: return 4;
        case 2: return 4;
        case 3: return 5;
        case 4: return 8;
        case 5: return 8;
        case 6: return 12;
        case 7: return 5;
        case 8: return 4;
        case 9: return 5;
        case 10: return 12;
        default: return 4;
    }
}

bool read_npy_f32_2d(const fs::path& path, uint32_t& out_w, uint32_t& out_h, std::vector<float>& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    char magic[6]{};
    if (!f.read(magic, 6)) return false;
    const uint8_t expect[6] = {0x93, 'N', 'U', 'M', 'P', 'Y'};
    if (std::memcmp(magic, expect, 6) != 0) return false;
    uint8_t ver[2]{};
    if (!f.read(reinterpret_cast<char*>(ver), 2)) return false;
    uint32_t hdr_len = 0;
    if (ver[0] == 1) {
        uint16_t l16 = 0;
        if (!f.read(reinterpret_cast<char*>(&l16), 2)) return false;
        hdr_len = l16;
    } else if (ver[0] == 2) {
        if (!f.read(reinterpret_cast<char*>(&hdr_len), 4)) return false;
    } else {
        return false;
    }
    std::string hdr(hdr_len, '\0');
    if (!f.read(hdr.data(), hdr_len)) return false;
    if (hdr.find("'fortran_order': True") != std::string::npos ||
        hdr.find("\"fortran_order\": True") != std::string::npos) return false;
    if (hdr.find("<f4") == std::string::npos && hdr.find("=f4") == std::string::npos &&
        hdr.find("|f4") == std::string::npos) return false;
    const auto sp = hdr.find("shape");
    if (sp == std::string::npos) return false;
    const auto lp = hdr.find('(', sp);
    const auto rp = hdr.find(')', lp == std::string::npos ? 0 : lp);
    if (lp == std::string::npos || rp == std::string::npos) return false;
    std::string dims_str = hdr.substr(lp + 1, rp - lp - 1);
    std::replace(dims_str.begin(), dims_str.end(), ',', ' ');
    std::istringstream iss(dims_str);
    std::vector<uint64_t> dims;
    uint64_t d = 0;
    while (iss >> d) dims.push_back(d);
    if (dims.size() < 2 || dims[0] == 0 || dims[1] == 0) return false;
    out_h = static_cast<uint32_t>(dims[0]);
    out_w = static_cast<uint32_t>(dims[1]);
    const size_t n = size_t(out_w) * size_t(out_h);
    out.resize(n);
    return bool(f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(n * sizeof(float))));
}

bool read_cameras_any(const fs::path& model_dir, std::unordered_map<int32_t, CamRec>& out) {
    const fs::path cbin = model_dir / "cameras.bin";
    const fs::path ctxt = model_dir / "cameras.txt";
    if (fs::is_regular_file(cbin)) {
        std::ifstream f(cbin, std::ios::binary);
        if (!f) return false;
        uint64_t n = 0;
        if (!f.read(reinterpret_cast<char*>(&n), 8)) return false;
        for (uint64_t i = 0; i < n; ++i) {
            int32_t cid = 0, mid = 0;
            uint64_t w = 0, h = 0;
            if (!f.read(reinterpret_cast<char*>(&cid), 4)) return false;
            if (!f.read(reinterpret_cast<char*>(&mid), 4)) return false;
            if (!f.read(reinterpret_cast<char*>(&w), 8)) return false;
            if (!f.read(reinterpret_cast<char*>(&h), 8)) return false;
            const size_t np = camera_param_count(mid);
            std::vector<double> ps(np, 0.0);
            if (!f.read(reinterpret_cast<char*>(ps.data()), static_cast<std::streamsize>(np * sizeof(double)))) return false;
            out[cid] = CamRec{mid, w, h, std::move(ps)};
        }
        return true;
    }
    if (fs::is_regular_file(ctxt)) {
        std::ifstream f(ctxt);
        if (!f) return false;
        std::string line;
        while (std::getline(f, line)) {
            const auto first = line.find_first_not_of(" \t\r");
            if (first == std::string::npos || line[first] == '#') continue;
            std::istringstream iss(line);
            int32_t cid = 0;
            std::string mname;
            uint64_t w = 0, h = 0;
            if (!(iss >> cid >> mname >> w >> h)) continue;
            std::vector<double> ps;
            double v = 0.0;
            while (iss >> v) ps.push_back(v);
            out[cid] = CamRec{camera_model_id_from_name(mname), w, h, std::move(ps)};
        }
        return true;
    }
    return false;
}

bool read_images_any(const fs::path& model_dir, bool& is_bin, std::vector<ImgRec>& out) {
    const fs::path ibin = model_dir / "images.bin";
    const fs::path itxt = model_dir / "images.txt";
    if (fs::is_regular_file(ibin)) {
        is_bin = true;
        std::ifstream f(ibin, std::ios::binary);
        if (!f) return false;
        uint64_t n = 0;
        if (!f.read(reinterpret_cast<char*>(&n), 8)) return false;
        out.reserve(n);
        for (uint64_t i = 0; i < n; ++i) {
            ImgRec r;
            if (!f.read(reinterpret_cast<char*>(&r.image_id), 4)) return false;
            double pose[7]{};
            if (!f.read(reinterpret_cast<char*>(pose), sizeof(pose))) return false;
            r.qw = pose[0]; r.qx = pose[1]; r.qy = pose[2]; r.qz = pose[3];
            r.tx = pose[4]; r.ty = pose[5]; r.tz = pose[6];
            if (!f.read(reinterpret_cast<char*>(&r.camera_id), 4)) return false;
            char c = 0;
            while (f.read(&c, 1) && c != '\0') r.name.push_back(c);
            uint64_t n2d = 0;
            if (!f.read(reinterpret_cast<char*>(&n2d), 8)) return false;
            r.pts_blob.resize(n2d * 24u);
            if (n2d > 0 && !f.read(reinterpret_cast<char*>(r.pts_blob.data()), static_cast<std::streamsize>(n2d * 24u))) return false;
            out.push_back(std::move(r));
        }
        return true;
    }
    if (fs::is_regular_file(itxt)) {
        is_bin = false;
        std::ifstream f(itxt);
        if (!f) return false;
        std::string line;
        while (std::getline(f, line)) {
            const auto first = line.find_first_not_of(" \t\r");
            if (first == std::string::npos || line[first] == '#') continue;
            std::istringstream iss(line);
            ImgRec r;
            if (!(iss >> r.image_id >> r.qw >> r.qx >> r.qy >> r.qz >> r.tx >> r.ty >> r.tz >> r.camera_id)) continue;
            std::getline(iss, r.name);
            const auto ns = r.name.find_first_not_of(" \t\r");
            if (ns != std::string::npos) r.name = r.name.substr(ns);
            const auto ne = r.name.find_last_not_of(" \t\r");
            if (ne != std::string::npos) r.name = r.name.substr(0, ne + 1);
            if (!std::getline(f, r.pts_line)) r.pts_line.clear();
            if (!r.pts_line.empty() && r.pts_line.back() == '\r') r.pts_line.pop_back();
            out.push_back(std::move(r));
        }
        return true;
    }
    return false;
}

void extract_observed_point_ids(const ImgRec& r, bool is_bin, std::unordered_set<uint64_t>& out) {
    out.clear();
    if (is_bin) {
        const size_t n = r.pts_blob.size() / 24u;
        for (size_t i = 0; i < n; ++i) {
            uint64_t pid = 0;
            std::memcpy(&pid, r.pts_blob.data() + i * 24u + 16u, 8);
            if (pid != std::numeric_limits<uint64_t>::max()) out.insert(pid);
        }
    } else if (!r.pts_line.empty()) {
        std::istringstream iss(r.pts_line);
        double x = 0.0, y = 0.0;
        int64_t pid = -1;
        while (iss >> x >> y >> pid) {
            if (pid >= 0) out.insert(static_cast<uint64_t>(pid));
        }
    }
}

bool read_points3d_any(const fs::path& model_dir, bool& is_bin, bool& exists, std::vector<Pt3DRec>& out) {
    const fs::path pbin = model_dir / "points3D.bin";
    const fs::path ptxt = model_dir / "points3D.txt";
    exists = false;
    if (fs::is_regular_file(pbin)) {
        exists = true;
        is_bin = true;
        std::ifstream f(pbin, std::ios::binary);
        if (!f) return false;
        uint64_t n = 0;
        if (!f.read(reinterpret_cast<char*>(&n), 8)) return false;
        out.reserve(n);
        for (uint64_t i = 0; i < n; ++i) {
            Pt3DRec p;
            if (!f.read(reinterpret_cast<char*>(&p.point_id), 8)) return false;
            double xyz[3]{};
            if (!f.read(reinterpret_cast<char*>(xyz), sizeof(xyz))) return false;
            p.x = xyz[0]; p.y = xyz[1]; p.z = xyz[2];
            if (!f.read(reinterpret_cast<char*>(p.rgb_err), 11)) return false;
            if (!f.read(reinterpret_cast<char*>(&p.track_len), 8)) return false;
            p.track_blob.resize(p.track_len * 8u);
            if (p.track_len > 0 && !f.read(reinterpret_cast<char*>(p.track_blob.data()), static_cast<std::streamsize>(p.track_len * 8u))) return false;
            out.push_back(std::move(p));
        }
        return true;
    }
    if (fs::is_regular_file(ptxt)) {
        exists = true;
        is_bin = false;
        std::ifstream f(ptxt);
        if (!f) return false;
        std::string line;
        while (std::getline(f, line)) {
            const auto first = line.find_first_not_of(" \t\r");
            if (first == std::string::npos || line[first] == '#') continue;
            std::istringstream iss(line);
            Pt3DRec p;
            if (!(iss >> p.point_id >> p.x >> p.y >> p.z)) continue;
            std::getline(iss, p.txt_tail);
            if (!p.txt_tail.empty() && p.txt_tail.back() == '\r') p.txt_tail.pop_back();
            out.push_back(std::move(p));
        }
        return true;
    }
    return true;
}

bool transform_ply_file(const fs::path& ply_path, const Mat3& R_level, double scale) {
    if (!fs::is_regular_file(ply_path)) return true;
    std::ifstream f(ply_path, std::ios::binary);
    if (!f) return false;
    std::string header;
    std::string line;
    bool is_ascii = false;
    bool is_bin_le = false;
    size_t vcount = 0;
    bool in_vertex = false;
    struct Prop { std::string type; std::string name; size_t size = 0; size_t off = 0; };
    std::vector<Prop> props;
    size_t stride = 0;
    auto type_size = [](const std::string& t) -> size_t {
        if (t == "float" || t == "float32" || t == "int" || t == "int32" || t == "uint" || t == "uint32") return 4;
        if (t == "double" || t == "float64") return 8;
        if (t == "short" || t == "int16" || t == "ushort" || t == "uint16") return 2;
        return 1;
    };
    while (std::getline(f, line)) {
        header += line + "\n";
        std::string s = line;
        if (!s.empty() && s.back() == '\r') s.pop_back();
        if (s == "end_header") break;
        std::istringstream iss(s);
        std::string kw;
        iss >> kw;
        if (kw == "format") {
            std::string fmt;
            iss >> fmt;
            is_ascii = (fmt == "ascii");
            is_bin_le = (fmt == "binary_little_endian");
        } else if (kw == "element") {
            std::string ename;
            size_t cnt = 0;
            iss >> ename >> cnt;
            in_vertex = (ename == "vertex");
            if (in_vertex) vcount = cnt;
        } else if (kw == "property" && in_vertex) {
            std::string pt, pn;
            iss >> pt >> pn;
            if (pt != "list") {
                const size_t sz = type_size(pt);
                props.push_back(Prop{pt, pn, sz, stride});
                stride += sz;
            }
        }
    }
    int xi = -1, yi = -1, zi = -1;
    for (size_t i = 0; i < props.size(); ++i) {
        if (props[i].name == "x") xi = static_cast<int>(i);
        else if (props[i].name == "y") yi = static_cast<int>(i);
        else if (props[i].name == "z") zi = static_cast<int>(i);
    }
    if (xi < 0 || yi < 0 || zi < 0) return true;

    const fs::path tmp = ply_path.string() + ".tmp";
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out) return false;
    out.write(header.data(), static_cast<std::streamsize>(header.size()));

    if (is_bin_le && vcount > 0) {
        std::vector<uint8_t> buf(vcount * stride);
        if (!f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()))) return false;
        std::vector<char> tail((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        auto read_d = [&](const uint8_t* row, const Prop& pr) -> double {
            if (pr.size == 8) { double v = 0; std::memcpy(&v, row + pr.off, 8); return v; }
            float v = 0; std::memcpy(&v, row + pr.off, 4); return v;
        };
        auto write_d = [&](uint8_t* row, const Prop& pr, double val) {
            if (pr.size == 8) { std::memcpy(row + pr.off, &val, 8); }
            else { float v = static_cast<float>(val); std::memcpy(row + pr.off, &v, 4); }
        };
        for (size_t i = 0; i < vcount; ++i) {
            uint8_t* row = buf.data() + i * stride;
            const Vec3 p{read_d(row, props[xi]), read_d(row, props[yi]), read_d(row, props[zi])};
            const Vec3 q = mat3_vec(R_level, p);
            write_d(row, props[xi], q[0] * scale);
            write_d(row, props[yi], q[1] * scale);
            write_d(row, props[zi], q[2] * scale);
        }
        out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        if (!tail.empty()) out.write(tail.data(), static_cast<std::streamsize>(tail.size()));
    } else if (is_ascii && vcount > 0) {
        for (size_t i = 0; i < vcount; ++i) {
            if (!std::getline(f, line)) break;
            if (!line.empty() && line.back() == '\r') line.pop_back();
            std::istringstream iss(line);
            std::vector<std::string> toks;
            std::string tok;
            while (iss >> tok) toks.push_back(tok);
            if (toks.size() >= static_cast<size_t>(std::max({xi, yi, zi}) + 1)) {
                const Vec3 p{std::stod(toks[xi]), std::stod(toks[yi]), std::stod(toks[zi])};
                const Vec3 q = mat3_vec(R_level, p);
                toks[xi] = std::to_string(q[0] * scale);
                toks[yi] = std::to_string(q[1] * scale);
                toks[zi] = std::to_string(q[2] * scale);
                for (size_t j = 0; j < toks.size(); ++j) {
                    if (j > 0) out << ' ';
                    out << toks[j];
                }
                out << '\n';
            }
        }
        std::string rest((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        if (!rest.empty()) out.write(rest.data(), static_cast<std::streamsize>(rest.size()));
    } else {
        std::string rest((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        if (!rest.empty()) out.write(rest.data(), static_cast<std::streamsize>(rest.size()));
    }
    out.close();
    if (!out) return false;
    std::error_code ec;
    fs::rename(tmp, ply_path, ec);
    return !ec;
}

}  // namespace

PlinthAlignResult align_colmap_with_plinth_meta(
    const std::string& work_dir_str,
    const std::string& plinth_meta_path_str) {
    PlinthAlignResult res;
    @autoreleasepool {
        const fs::path work_dir(work_dir_str);
        const fs::path meta_path(plinth_meta_path_str);
        if (!fs::is_regular_file(meta_path)) {
            res.ok = true;
            return res;
        }
        NSData* data = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:meta_path.c_str()]];
        if (!data) {
            res.message = "Failed reading plinth_meta.json";
            return res;
        }
        NSDictionary* pm = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
        if (![pm isKindOfClass:[NSDictionary class]]) {
            res.message = "Malformed plinth_meta.json";
            return res;
        }

        NSDictionary* byName = [pm[@"by_name"] isKindOfClass:[NSDictionary class]] ? pm[@"by_name"] : @{};
        NSDictionary* byStem = [pm[@"by_stem"] isKindOfClass:[NSDictionary class]] ? pm[@"by_stem"] : @{};
        const fs::path dep_dir = work_dir / "depths";
        auto has_any_npy = [&]() -> bool {
            if (!fs::is_directory(dep_dir)) return false;
            for (const auto& e : fs::directory_iterator(dep_dir)) {
                if (e.is_regular_file() && e.path().extension() == ".npy") return true;
            }
            return false;
        };

        bool has_depths = [pm[@"has_depth"] boolValue] && has_any_npy();
        const bool has_any_gravity = [pm[@"has_gravity"] boolValue];

        size_t disp_count = 0, depth_count = 0;
        for (NSString* key in byStem) {
            NSDictionary* entry = byStem[key];
            if (![entry isKindOfClass:[NSDictionary class]] || ![entry[@"has_depth"] boolValue]) continue;
            if ([entry[@"is_disparity"] boolValue]) ++disp_count;
            else ++depth_count;
        }
        const bool dominant_is_disp = has_depths && (disp_count > depth_count);
        if (has_depths && disp_count > 0 && depth_count > 0) {
            for (NSString* key in byStem) {
                NSDictionary* entry = byStem[key];
                if (![entry isKindOfClass:[NSDictionary class]] || ![entry[@"has_depth"] boolValue]) continue;
                if (([entry[@"is_disparity"] boolValue] ? true : false) != dominant_is_disp) {
                    NSString* dn = entry[@"depth_name"];
                    std::string dname = dn.length ? [dn UTF8String] : (std::string([key UTF8String]) + ".npy");
                    std::error_code ec;
                    fs::remove(dep_dir / dname, ec);
                }
            }
            has_depths = has_any_npy();
        }
        const bool has_any_metric = [pm[@"has_metric_depth"] boolValue] && has_depths && !dominant_is_disp;
        const std::string fallback_mode = has_depths ? (dominant_is_disp ? "pearson_disp" : "pearson") : "";
        res.has_depths = has_depths;
        res.depth_mode = fallback_mode;

        if (!has_any_gravity && !has_depths) {
            res.ok = true;
            return res;
        }

        const fs::path model_dir = work_dir / "sparse" / "0";
        std::unordered_map<int32_t, CamRec> cams;
        bool img_is_bin = false;
        std::vector<ImgRec> images;
        if (!read_cameras_any(model_dir, cams) || !read_images_any(model_dir, img_is_bin, images)) {
            res.ok = true;
            return res;
        }

        auto lookup_entry = [&](const std::string& img_name) -> NSDictionary* {
            NSString* nsName = [NSString stringWithUTF8String:img_name.c_str()];
            NSDictionary* e = byName[nsName];
            if ([e isKindOfClass:[NSDictionary class]]) return e;
            NSString* nsStem = [NSString stringWithUTF8String:fs::path(img_name).stem().string().c_str()];
            e = byStem[nsStem];
            return [e isKindOfClass:[NSDictionary class]] ? e : nil;
        };

        // 1. Gravity-aligned world leveling: R_level maps robust mean gravity -> (0, +1, 0).
        NSMutableDictionary* gravityViews = [NSMutableDictionary dictionary];
        std::vector<Vec3> gw_samples;
        for (const auto& rec : images) {
            NSDictionary* entry = lookup_entry(rec.name);
            if (!entry || ![entry[@"has_gravity"] boolValue]) continue;
            NSArray* gc = entry[@"gravity_cam"];
            if (![gc isKindOfClass:[NSArray class]] || gc.count < 3) continue;
            Vec3 g_cam{[gc[0] doubleValue], [gc[1] doubleValue], [gc[2] doubleValue]};
            const double gn = std::sqrt(g_cam[0] * g_cam[0] + g_cam[1] * g_cam[1] + g_cam[2] * g_cam[2]);
            if (gn < 1e-6) continue;
            g_cam = {g_cam[0] / gn, g_cam[1] / gn, g_cam[2] / gn};
            gravityViews[[NSString stringWithUTF8String:rec.name.c_str()]] = @[@(g_cam[0]), @(g_cam[1]), @(g_cam[2])];
            const Mat3 R_wc = quat_wxyz_to_mat3(rec.qw, rec.qx, rec.qy, rec.qz);
            gw_samples.push_back(mat3_vec(mat3_transpose(R_wc), g_cam));
        }

        bool leveled = false;
        Mat3 R_level = mat3_identity();
        if (!gw_samples.empty()) {
            auto mean_unit = [](const std::vector<Vec3>& vecs) -> Vec3 {
                double sx = 0, sy = 0, sz = 0;
                for (const auto& v : vecs) { sx += v[0]; sy += v[1]; sz += v[2]; }
                const double n = std::sqrt(sx * sx + sy * sy + sz * sz);
                return (n > 1e-9) ? Vec3{sx / n, sy / n, sz / n} : Vec3{0.0, 1.0, 0.0};
            };
            Vec3 g_mean = mean_unit(gw_samples);
            if (gw_samples.size() >= 3) {
                const double cos25 = std::cos(25.0 * M_PI / 180.0);
                std::vector<Vec3> inliers;
                for (const auto& v : gw_samples) {
                    if (v[0] * g_mean[0] + v[1] * g_mean[1] + v[2] * g_mean[2] >= cos25) inliers.push_back(v);
                }
                if (inliers.size() >= 2) g_mean = mean_unit(inliers);
            }
            R_level = rotation_between_unit_vectors(g_mean, Vec3{0.0, 1.0, 0.0});
            const Mat3 R_level_t = mat3_transpose(R_level);
            for (auto& rec : images) {
                const Mat3 R_wc = quat_wxyz_to_mat3(rec.qw, rec.qx, rec.qy, rec.qz);
                const Mat3 R_new = mat3_mul(R_wc, R_level_t);
                mat3_to_quat_wxyz(R_new, rec.qw, rec.qx, rec.qy, rec.qz);
            }
            leveled = true;
            res.has_gravity = true;
            res.aligned_views = gw_samples.size();
        }

        // Read points3D (.bin or .txt) + build lookup
        bool p3d_is_bin = false, p3d_exists = false;
        std::vector<Pt3DRec> pts3d;
        read_points3d_any(model_dir, p3d_is_bin, p3d_exists, pts3d);
        if (leveled) {
            for (auto& pt : pts3d) {
                const Vec3 q = mat3_vec(R_level, Vec3{pt.x, pt.y, pt.z});
                pt.x = q[0]; pt.y = q[1]; pt.z = q[2];
            }
        }
        std::unordered_map<uint64_t, Vec3> pt_by_id;
        pt_by_id.reserve(pts3d.size());
        for (const auto& pt : pts3d) pt_by_id[pt.point_id] = Vec3{pt.x, pt.y, pt.z};

        // 2. Metric scale alignment against LiDAR .npy depth maps.
        bool metric_aligned = false;
        double scale = 1.0;
        const fs::path ply_path = model_dir / "points3D.ply";
        if (has_any_metric && !pts3d.empty()) {
            std::vector<size_t> metric_idx;
            for (size_t i = 0; i < images.size(); ++i) {
                NSDictionary* entry = lookup_entry(images[i].name);
                if (!entry || ![entry[@"has_depth"] boolValue] || ![entry[@"is_metric_depth"] boolValue] ||
                    [entry[@"is_disparity"] boolValue]) continue;
                NSString* dn = entry[@"depth_name"];
                const std::string dname = dn.length ? [dn UTF8String] : (fs::path(images[i].name).stem().string() + ".npy");
                if (fs::is_regular_file(dep_dir / dname)) metric_idx.push_back(i);
            }
            const size_t step = std::max<size_t>(1, metric_idx.size() / 48u);
            std::vector<size_t> sampled;
            for (size_t i = 0; i < metric_idx.size() && sampled.size() < 48u; i += step) sampled.push_back(metric_idx[i]);

            std::vector<std::unordered_set<uint64_t>> obs_sets(sampled.size());
            bool use_tracks = false;
            for (size_t s = 0; s < sampled.size(); ++s) {
                extract_observed_point_ids(images[sampled[s]], img_is_bin, obs_sets[s]);
                for (uint64_t pid : obs_sets[s]) {
                    if (pt_by_id.count(pid)) { use_tracks = true; break; }
                }
            }

            std::vector<double> ratios;
            for (size_t s = 0; s < sampled.size(); ++s) {
                const auto& rec = images[sampled[s]];
                auto cit = cams.find(rec.camera_id);
                if (cit == cams.end()) continue;
                const auto& cam = cit->second;
                if (cam.params.size() < 3) continue;
                const bool two_focal = (cam.model_id == 1 || cam.model_id == 4 || cam.model_id == 5 || cam.model_id == 6);
                const double fx = cam.params[0];
                const double fy = two_focal ? cam.params[1] : cam.params[0];
                const double cx = two_focal ? cam.params[2] : cam.params[1];
                const double cy = two_focal ? cam.params[3] : cam.params[2];

                NSDictionary* entry = lookup_entry(rec.name);
                NSString* dn = entry[@"depth_name"];
                const std::string dname = dn.length ? [dn UTF8String] : (fs::path(rec.name).stem().string() + ".npy");
                uint32_t dw = 0, dh = 0;
                std::vector<float> depth;
                if (!read_npy_f32_2d(dep_dir / dname, dw, dh, depth)) continue;
                const double sx = double(dw) / double(std::max<uint64_t>(1, cam.width));
                const double sy = double(dh) / double(std::max<uint64_t>(1, cam.height));
                const Mat3 R_wc = quat_wxyz_to_mat3(rec.qw, rec.qx, rec.qy, rec.qz);

                auto sample_pt = [&](const Vec3& pw, std::unordered_map<uint64_t, std::pair<double, double>>& zbuf) {
                    const Vec3 pc = mat3_vec(R_wc, pw);
                    const double zc = pc[2] + rec.tz;
                    if (zc <= 0.05) return;
                    const double xc = pc[0] + rec.tx;
                    const double yc = pc[1] + rec.ty;
                    const int px = static_cast<int>((fx * xc / zc + cx) * sx);
                    const int py = static_cast<int>((fy * yc / zc + cy) * sy);
                    if (px < 0 || py < 0 || px >= static_cast<int>(dw) || py >= static_cast<int>(dh)) return;
                    const float d_m = depth[size_t(py) * dw + size_t(px)];
                    if (!std::isfinite(d_m) || d_m <= 0.05f || d_m >= 50.0f) return;
                    if (use_tracks) {
                        ratios.push_back(double(d_m) / zc);
                    } else {
                        const uint64_t key = (uint64_t(py) << 32) | uint32_t(px);
                        auto it = zbuf.find(key);
                        if (it == zbuf.end() || zc < it->second.first) {
                            zbuf[key] = {zc, double(d_m) / zc};
                        }
                    }
                };

                std::unordered_map<uint64_t, std::pair<double, double>> zbuf;
                if (use_tracks) {
                    for (uint64_t pid : obs_sets[s]) {
                        auto pit = pt_by_id.find(pid);
                        if (pit != pt_by_id.end()) sample_pt(pit->second, zbuf);
                    }
                } else {
                    for (const auto& pt : pts3d) sample_pt(Vec3{pt.x, pt.y, pt.z}, zbuf);
                    for (const auto& kv : zbuf) ratios.push_back(kv.second.second);
                }
            }

            if (ratios.size() >= 10) {
                std::sort(ratios.begin(), ratios.end());
                const double med = ratios[ratios.size() / 2u];
                if (std::isfinite(med) && med >= 0.01 && med <= 100.0) {
                    scale = med;
                    metric_aligned = true;
                    for (auto& rec : images) {
                        rec.tx *= scale; rec.ty *= scale; rec.tz *= scale;
                    }
                    for (auto& pt : pts3d) {
                        pt.x *= scale; pt.y *= scale; pt.z *= scale;
                    }
                }
            }
        }

        // Write updated images.{bin,txt} atomically
        if (leveled || metric_aligned) {
            if (img_is_bin) {
                const fs::path dst = model_dir / "images.bin";
                const fs::path tmp = dst.string() + ".tmp";
                std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
                const uint64_t n = images.size();
                out.write(reinterpret_cast<const char*>(&n), 8);
                for (const auto& r : images) {
                    out.write(reinterpret_cast<const char*>(&r.image_id), 4);
                    const double pose[7] = {r.qw, r.qx, r.qy, r.qz, r.tx, r.ty, r.tz};
                    out.write(reinterpret_cast<const char*>(pose), sizeof(pose));
                    out.write(reinterpret_cast<const char*>(&r.camera_id), 4);
                    out.write(r.name.c_str(), static_cast<std::streamsize>(r.name.size() + 1));
                    const uint64_t n2d = r.pts_blob.size() / 24u;
                    out.write(reinterpret_cast<const char*>(&n2d), 8);
                    if (!r.pts_blob.empty()) out.write(reinterpret_cast<const char*>(r.pts_blob.data()), static_cast<std::streamsize>(r.pts_blob.size()));
                }
                out.close();
                fs::rename(tmp, dst);
            } else {
                const fs::path dst = model_dir / "images.txt";
                const fs::path tmp = dst.string() + ".tmp";
                std::ofstream out(tmp, std::ios::trunc);
                out << "# Image list with two lines of data per image:\n"
                    << "#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n"
                    << "#   POINTS2D[] as (X, Y, POINT3D_ID)\n"
                    << "# Number of images: " << images.size() << "\n";
                out.precision(10);
                for (const auto& r : images) {
                    out << r.image_id << ' ' << r.qw << ' ' << r.qx << ' ' << r.qy << ' ' << r.qz << ' '
                        << r.tx << ' ' << r.ty << ' ' << r.tz << ' ' << r.camera_id << ' ' << r.name << '\n'
                        << r.pts_line << '\n';
                }
                out.close();
                fs::rename(tmp, dst);
            }

            if (p3d_exists) {
                if (p3d_is_bin) {
                    const fs::path dst = model_dir / "points3D.bin";
                    const fs::path tmp = dst.string() + ".tmp";
                    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
                    const uint64_t n = pts3d.size();
                    out.write(reinterpret_cast<const char*>(&n), 8);
                    for (const auto& p : pts3d) {
                        out.write(reinterpret_cast<const char*>(&p.point_id), 8);
                        const double xyz[3] = {p.x, p.y, p.z};
                        out.write(reinterpret_cast<const char*>(xyz), sizeof(xyz));
                        out.write(reinterpret_cast<const char*>(p.rgb_err), 11);
                        out.write(reinterpret_cast<const char*>(&p.track_len), 8);
                        if (!p.track_blob.empty()) out.write(reinterpret_cast<const char*>(p.track_blob.data()), static_cast<std::streamsize>(p.track_blob.size()));
                    }
                    out.close();
                    fs::rename(tmp, dst);
                } else {
                    const fs::path dst = model_dir / "points3D.txt";
                    const fs::path tmp = dst.string() + ".tmp";
                    std::ofstream out(tmp, std::ios::trunc);
                    out << "# 3D point list with one line of data per point:\n"
                        << "# Number of points: " << pts3d.size() << "\n";
                    out.precision(10);
                    for (const auto& p : pts3d) {
                        out << p.point_id << ' ' << p.x << ' ' << p.y << ' ' << p.z << p.txt_tail << '\n';
                    }
                    out.close();
                    fs::rename(tmp, dst);
                }
            }
            if (fs::is_regular_file(ply_path)) {
                transform_ply_file(ply_path, R_level, scale);
            }
        }

        if (gravityViews.count > 0) {
            NSDictionary* gjson = @{
                @"world_gravity": @[@0.0, @1.0, @0.0],
                @"views": gravityViews,
            };
            NSData* gdata = [NSJSONSerialization dataWithJSONObject:gjson
                                                            options:NSJSONWritingPrettyPrinted | NSJSONWritingSortedKeys
                                                              error:nil];
            if (gdata) {
                [gdata writeToURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:(work_dir / "gravity.json").c_str()]]
                       atomically:YES];
            }
        }

        res.ok = true;
        res.scale = scale;
        res.metric_aligned = metric_aligned;
        res.depth_mode = metric_aligned ? "metric" : fallback_mode;
        return res;
    }
}

}  // namespace igs_metal
