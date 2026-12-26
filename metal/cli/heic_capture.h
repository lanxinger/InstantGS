#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace igs_metal {

struct HeicCaptureMeta {
    uint32_t raw_width = 0;
    uint32_t raw_height = 0;
    uint32_t oriented_width = 0;
    uint32_t oriented_height = 0;
    int exif_orientation = 1;       // 1..8 (CGImagePropertyOrientation)
    bool has_depth = false;
    bool depth_is_metric = false;   // true iff AVDepthDataAccuracyAbsolute or float/mm TIFF sidecar
    bool depth_is_disparity = false;
    uint32_t depth_width = 0;
    uint32_t depth_height = 0;
    bool has_gravity = false;
    std::array<double, 3> gravity_dev{0.0, 0.0, 0.0};  // iOS CMDeviceMotion.gravity (normalized)
    std::array<double, 3> gravity_cam{0.0, 1.0, 0.0};  // EXIF-oriented OpenCV camera frame (normalized)
    double focal_px = 0.0;          // optional from AVCameraCalibrationData or EXIF FocalLengthIn35mmFilm
    std::string camera_make;        // Wave 25: EXIF/TIFF Make
    std::string camera_model;       // Wave 25: EXIF/TIFF Model
    std::string lens_model;         // Wave 25: EXIF LensModel
    double focal_length_mm = 0.0;   // Wave 25: physical focal length (mm)
    double focal_length_35mm = 0.0; // Wave 25: 35mm equivalent focal length (mm)
    std::string lens_group_key;     // Wave 25: normalized multi-lens grouping key
    bool has_exposure = false;      // Wave 23: EXIF exposure normalization metadata
    double exposure_time = 0.0;     // seconds
    double f_number = 0.0;          // aperture N
    double iso = 0.0;               // ISO speed rating
    double ev100 = 0.0;             // log2(N^2 / t) - log2(ISO / 100)
};

// Returns true if filename (case-insensitive) ends with "_depth.tif" or "_depth.tiff".
bool is_plinth_sidecar_depth_file(const std::string& filename);

// Returns true if filename (case-insensitive) ends with "_gravity.txt".
bool is_plinth_sidecar_gravity_file(const std::string& filename);

// Transforms iOS CMDeviceMotion.gravity into the EXIF-oriented OpenCV camera frame (+X right, +Y down, +Z forward).
std::array<double, 3> device_gravity_to_opencv_camera(
    const std::array<double, 3>& g_dev,
    int exif_orientation);

// Parses Plinth gravity metadata strings (EXIF MakerNote, UserComment "GRAVITY:...",
// TIFF ImageDescription "PlinthGravity:...", optional ";PlinthFocus:..." suffix, or sidecar TXT).
bool parse_plinth_gravity_string(const std::string& raw, std::array<double, 3>& out_g_dev);

// Writes a contiguous little-endian float32 2D numpy .npy file (v1.0, '<f4', shape (H, W)).
bool write_npy_f32(const std::string& path, const float* data, uint32_t w, uint32_t h);

// Builds a normalized EXIF multi-lens calibration grouping key.
std::string make_exif_lens_group_key(
    uint32_t width,
    uint32_t height,
    const std::string& camera_model,
    const std::string& lens_model,
    double focal_length_mm,
    double focal_length_35mm,
    double focal_px);

// Fast metadata-only probe of a HEIC/JPEG/TIFF/PNG image (and Plinth sidecars in the same directory).
HeicCaptureMeta probe_heic_capture(const std::string& image_path);

// Extracts embedded Apple AVDepthData (preferred) or sibling <stem>_depth.TIF as float32 meters
// (or relative disparity if metric conversion is unavailable). Sanitizes non-finite / <=0 to 0.0f.
bool extract_heic_depth_f32(
    const std::string& image_path,
    bool apply_exif_orientation,
    uint32_t& out_w,
    uint32_t& out_h,
    std::vector<float>& out_f32,
    bool* out_is_metric = nullptr,
    bool* out_is_disparity = nullptr);

// Exports an EXIF-oriented JPEG (orientation baked into pixels, tag=1) and optional float32 .npy depth map.
bool export_oriented_jpeg_and_depth(
    const std::string& src_path,
    const std::string& dst_jpeg_path,
    const std::string& dst_depth_npy_path,
    HeicCaptureMeta& out_meta,
    int jpeg_quality = 95);

}  // namespace igs_metal
