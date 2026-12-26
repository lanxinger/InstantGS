import Foundation
import SwiftUI

enum PipelineStage: String, CaseIterable, Identifiable {
    case ingest
    case configure
    case train
    case edit
    case export

    var id: String { rawValue }

    var stepNumber: Int {
        switch self {
        case .ingest: return 1
        case .configure: return 2
        case .train: return 3
        case .edit: return 4
        case .export: return 5
        }
    }

    var title: String {
        switch self {
        case .ingest: return "Ingest"
        case .configure: return "Configure"
        case .train: return "Live Train"
        case .edit: return "Inspect & Edit"
        case .export: return "Export"
        }
    }

    var subtitle: String {
        switch self {
        case .ingest: return "Photos, video, COLMAP, Polycam or scene"
        case .configure: return "Presets, SfM, depth, 2DGS & MCMC"
        case .train: return "Real-time Metal 4.1 training"
        case .edit: return "Crop, level, decimate & inspect"
        case .export: return "SOG, SPZ, USDZ, GLB & PLY"
        }
    }

    var symbol: String {
        switch self {
        case .ingest: return "square.and.arrow.down.on.square"
        case .configure: return "slider.horizontal.3"
        case .train: return "bolt.fill"
        case .edit: return "cube.transparent"
        case .export: return "square.and.arrow.up.on.square"
        }
    }
}

enum ReadySidebarTab: String, CaseIterable, Identifiable {
    case summary = "Summary"
    case edit = "Edit"
    case export = "Export"

    var id: String { rawValue }
}

enum TrainingPreset: String, CaseIterable, Identifiable {
    case fastPreview
    case balanced3DGS
    case highQuality
    case surface2DGS
    case compactMCMC

    var id: String { rawValue }

    var title: String {
        switch self {
        case .fastPreview: return "Fast Preview"
        case .balanced3DGS: return "Balanced 3DGS"
        case .highQuality: return "High Quality"
        case .surface2DGS: return "Surface & Mesh"
        case .compactMCMC: return "Compact MCMC"
        }
    }

    var badge: String {
        switch self {
        case .fastPreview: return "1k · ~5s"
        case .balanced3DGS: return "3k · BilaGrid"
        case .highQuality: return "7k · 11×11 SSIM"
        case .surface2DGS: return "2DGS · Distort"
        case .compactMCMC: return "150k cap"
        }
    }

    var summary: String {
        switch self {
        case .fastPreview: return "Quick lookdev run with fast 3×3 SSIM and Mip-Splatting."
        case .balanced3DGS: return "Quality 3DGS with 11×11 SSIM, tail annealing, and bilateral exposure correction."
        case .highQuality: return "Full-resolution 7k Brush-parity schedule with 11×11 SSIM and standard-3DGS tails (cbm→1.0)."
        case .surface2DGS: return "Planar 2DGS + normal consistency + Welford L2 depth distortion for crisp meshes."
        case .compactMCMC: return "Gradient-weighted 3DGS-MCMC capped at 150k splats for tiny exports."
        }
    }

    var symbol: String {
        switch self {
        case .fastPreview: return "hare.fill"
        case .balanced3DGS: return "sparkles"
        case .highQuality: return "dial.high.fill"
        case .surface2DGS: return "hexagon.fill"
        case .compactMCMC: return "shippingbox.fill"
        }
    }
}

enum MonoDepthMode: String, CaseIterable, Identifiable {
    case auto = "auto"
    case on = "on"
    case off = "off"

    var id: String { rawValue }
    var title: String {
        switch self {
        case .auto: return "Auto (DA3 if no LiDAR)"
        case .on: return "Always On (DA3)"
        case .off: return "Off"
        }
    }
}

enum AutoMaskMode: String, CaseIterable, Identifiable {
    case off = "off"
    case on = "on"
    case auto = "auto"

    var id: String { rawValue }
    var title: String {
        switch self {
        case .off: return "Off"
        case .on: return "Always On"
        case .auto: return "Auto (if installed & no masks)"
        }
    }
}

enum MaskBackend: String, CaseIterable, Identifiable {
    case birefnet = "birefnet"
    case appleVision = "vision"

    var id: String { rawValue }
    var title: String {
        switch self {
        case .birefnet: return "BiRefNet"
        case .appleVision: return "Apple Vision"
        }
    }

    var detailTitle: String {
        switch self {
        case .birefnet: return "BiRefNet (Default)"
        case .appleVision: return "Apple Vision (Fast)"
        }
    }
}

enum BiRefNetPreset: String, CaseIterable, Identifiable {
    case general = "ZhengPeng7/BiRefNet"
    case lite = "ZhengPeng7/BiRefNet_lite"
    case highRes = "ZhengPeng7/BiRefNet_HR"

    var id: String { rawValue }
    var title: String {
        switch self {
        case .general: return "BiRefNet (General, 1024)"
        case .lite: return "BiRefNet Lite (Fast, 1024)"
        case .highRes: return "BiRefNet HR (Fine Edges, 2048)"
        }
    }

    var recommendedRes: Int {
        switch self {
        case .general, .lite: return 1024
        case .highRes: return 2048
        }
    }
}

enum PoseBackend: String, CaseIterable, Identifiable {
    case auto = "auto"
    case colmapSparse = "colmap-sparse"
    case colmapMetal = "colmap-metal"
    case glomap = "glomap"
    case colmap = "colmap"
    case da3 = "da3"
    case vggt = "vggt"

    var id: String { rawValue }
    var title: String {
        switch self {
        case .auto: return "Auto (Metal SfM → colmap-metal → Neural)"
        case .colmapSparse: return "Built-in Metal SfM (ColmapSparse)"
        case .colmapMetal: return "COLMAP-Metal (Global SfM)"
        case .glomap: return "GLOMAP Global SfM"
        case .colmap: return "COLMAP Incremental SfM"
        case .da3: return "DA3-Pose (Apple Silicon MPS)"
        case .vggt: return "VGGT-1B (Apple Silicon MPS)"
        }
    }
}

enum SfMCameraModel: String, CaseIterable, Identifiable {
    case opencv = "OPENCV"
    case opencvFisheye = "OPENCV_FISHEYE"
    case simpleRadial = "SIMPLE_RADIAL"
    case radial = "RADIAL"
    case pinhole = "PINHOLE"

    var id: String { rawValue }
    var title: String { rawValue }
}

enum SfMMatcher: String, CaseIterable, Identifiable {
    case auto = "auto"
    case exhaustive = "exhaustive"
    case sequential = "sequential"

    var id: String { rawValue }
    var title: String {
        switch self {
        case .auto: return "Auto"
        case .exhaustive: return "Exhaustive (unordered photos)"
        case .sequential: return "Sequential (video / walk-around)"
        }
    }
}

struct PreprocessOptions {
    var videoFPS: Double = 2.0
    var maxFrames: Int = 150
    var photoMaxFrames: Int = 0
    var poseBackend: PoseBackend = .auto
    var sfmCameraModel: SfMCameraModel = .opencv
    var sfmSharedIntrinsics: Bool = true
    var sfmMultiLensGrouping: Bool = true
    var sfmRefinePrincipalPoint: Bool = true
    var sfmPoseRetry: Bool = true
    var sfmMatcher: SfMMatcher = .auto
    var sfmBlurFilter: Bool = false
    var neuralModel: String = ""
    var neuralMaxPoints: Int = 120_000
    var neuralConfPercentile: Double = 25.0
    var monoDepthMode: MonoDepthMode = .auto
    var depthModel: String = "depth-anything/DA3MONO-LARGE"
    var coremlPath: String = ""
    var autoMaskMode: AutoMaskMode = .off
    var maskBackend: MaskBackend = .birefnet
    var maskPreset: BiRefNetPreset = .general
    var maskModel: String = "ZhengPeng7/BiRefNet"
    var maskRes: Int = 1024
    var maskThreshold: Double = 0.5
    var maskDilatePx: Int = 0
    var maskErodePx: Int = 0
    var maskCoremlPath: String = ""
    var turntableMode: Bool = false
    var minRegFrac: Double = 0.5
    var refineQuickScanPoses: Bool = false
}

struct TrainingParams {
    var preset: TrainingPreset = .balanced3DGS
    var iterations: Int = 3000
    var resolution: Int = 2   // -1=auto, 1, 2, 4, 8
    var maxSHDegree: Int = 3
    var evalSplit: Bool = true
    var progressive: Bool = true
    var whiteBackground: Bool = false
    var lowVramMB: Int = 0
    var useMipSplatting: Bool = true
    var useBilaGrid: Bool = true
    var useAppearance: Bool = false
    var use2DGS: Bool = false
    var lambdaNormal: Double = 0.05
    var lambdaDistort: Double = 2.0
    var useMCMC: Bool = false
    var mcmcCap: Int = 150_000
    var mcmcGradWeight: Double = 1.0
    var useDepthSupervision: Bool = false
    var depthsDir: String = ""
    var depthMode: Int = 3  // 0=inv, 1=metric, 2=pearson, 3=pearson_disp
    var lambdaDepth: Double = 0.1
    var masksDir: String = ""
    var undistort: Bool = true
    var alphaMasks: Bool = false
    var invertMasks: Bool = false
    var optPoses: Bool = false
    var optPP: Bool = false
    var emaFinal: Bool = false
    var colorMatch: Bool = false
    var exifExposure: Bool = false
    var visualHullCull: Bool = false
    var poseLR: Double = 1.0e-4
    var poseFromIter: Int = 100
    var poseReg: Double = 1.0e-4
    var gravityReg: Double = 0.0
    var depthScale: Double = 0.0
    var lambdaOpacityReg: Double = 0.0
    var batchSize: Int = 0
    var qualityPreset: Int = 0       // 0=Auto, 1=Fast, 2=Quality
    var useSSIM11x11: Bool = true
    var annealCompactBox: Bool = true
    var nativePrincipalPoint: Bool = false
    var evalEvery: Int = 0
    var resumePath: String = ""
    var saveResume: Bool = false
    var outputDir: String = ""

    mutating func apply(_ preset: TrainingPreset) {
        self.preset = preset
        switch preset {
        case .fastPreview:
            iterations = 1000
            resolution = 2
            qualityPreset = 1
            useSSIM11x11 = false
            annealCompactBox = false
            useMipSplatting = true
            useBilaGrid = false
            use2DGS = false
            useMCMC = false
            lambdaNormal = 0.0
            lambdaDistort = 0.0
            lambdaOpacityReg = 0.0
        case .balanced3DGS:
            iterations = 3000
            resolution = 2
            qualityPreset = 0
            useSSIM11x11 = true
            annealCompactBox = true
            useMipSplatting = true
            useBilaGrid = true
            use2DGS = false
            useMCMC = false
            lambdaNormal = 0.0
            lambdaDistort = 0.0
            lambdaOpacityReg = 0.0
        case .highQuality:
            iterations = 7000
            resolution = 1
            qualityPreset = 2
            useSSIM11x11 = true
            annealCompactBox = true
            useMipSplatting = true
            useBilaGrid = false
            use2DGS = false
            useMCMC = false
            lambdaNormal = 0.0
            lambdaDistort = 0.0
            lambdaOpacityReg = 0.0
        case .surface2DGS:
            iterations = 3000
            resolution = 2
            qualityPreset = 0
            useSSIM11x11 = true
            annealCompactBox = true
            useMipSplatting = true
            useBilaGrid = false
            use2DGS = true
            useMCMC = false
            lambdaNormal = 0.05
            lambdaDistort = 2.0
            lambdaOpacityReg = 0.0
        case .compactMCMC:
            iterations = 3000
            resolution = 2
            qualityPreset = 0
            useSSIM11x11 = true
            annealCompactBox = true
            useMipSplatting = true
            useBilaGrid = false
            use2DGS = false
            useMCMC = true
            mcmcCap = 150_000
            mcmcGradWeight = 1.0
            lambdaNormal = 0.0
            lambdaDistort = 0.0
            lambdaOpacityReg = 0.0005
        }
    }
}

struct MetricSample: Identifiable {
    let id: Int
    let iteration: Int
    let loss: Double
    let psnr: Double
    let gaussians: Int
    let elapsed: Double
}

struct EvalCurveSample: Identifiable {
    let id: Int
    let iteration: Int
    let testPSNR: Double
    let testSSIM: Double
}

struct ExportJobSelection {
    var outputDir: String = ""
    var baseName: String = "scene"
    var exportSOG: Bool = true
    var sogPaletteSize: Int = 0
    var exportSPZ: Bool = true
    var spzFractionalBits: Int = 12
    var exportSplat: Bool = false
    var exportPLY: Bool = true
    var decimateTarget: Int = 0

    var exportUSDZ: Bool = true
    var exportGLB: Bool = true
    var exportOBJ: Bool = false
    var meshResolution: Int = 192
    var meshMaxViews: Int = 48
    var meshTargetFaces: Int = 40_000
    var meshBakeTexture: Bool = true
    var meshPhotoProject: Bool = true
    var meshPhotoViews: Int = 32
    var meshAtlasRes: Int = 2048

    var exportMP4: Bool = false
    var mp4Resolution: Int = 720
    var mp4Seconds: Int = 4
}

struct BatchQueueItem: Identifiable {
    enum Status: String {
        case pending, running, done, failed, cancelled
    }
    let id = UUID()
    let url: URL
    let name: String
    var outputDir: String
    var status: Status = .pending
    var detail: String = "Queued"
    var elapsedSec: Double = 0
}

struct ExportArtifact: Identifiable {
    let id = UUID()
    let format: String
    let url: URL
    let sizeBytes: UInt64
    let elapsedSec: Double
    let summary: String
    let timestamp: Date
}

struct LogEntry: Identifiable {
    enum Level {
        case info
        case success
        case warning
        case error
    }
    let id = UUID()
    let timestamp: Date
    let level: Level
    let message: String
}

struct LocalDatasetItem: Identifiable {
    let id = UUID()
    let name: String
    let url: URL
    let kind: String
    let detail: String
}

enum PhotoDiagnosticStatus: Int {
    case waiting = 0
    case used = 1
    case doubtful = 2
    case leftOut = 3

    var symbol: String? {
        switch self {
        case .waiting: return nil
        case .used: return "checkmark.circle.fill"
        case .doubtful: return "exclamationmark.triangle.fill"
        case .leftOut: return "xmark.circle.fill"
        }
    }

    var color: Color {
        switch self {
        case .waiting: return PlinthDesign.secondaryText
        case .used: return PlinthDesign.success
        case .doubtful: return PlinthDesign.warning
        case .leftOut: return PlinthDesign.coral
        }
    }
}

struct PhotoDiagnosticItem: Identifiable {
    let id: String
    let imagePath: String
    let fileName: String
    let status: PhotoDiagnosticStatus
    let reason: String
    let supportPoints: Int
    let exposureGain: Float
    let cameraIndex: Int

    var statusTitle: String {
        switch status {
        case .waiting: return "Pending"
        case .used: return "Used"
        case .doubtful:
            return reason == "exposure" ? "Used, exposed differently" : "Used, loosely placed"
        case .leftOut:
            switch reason {
            case "no_detail": return "Left out: too little detail"
            case "no_overlap": return "Left out: no overlap"
            default: return "Left out: could not register"
            }
        }
    }

    var advice: String? {
        switch status {
        case .waiting, .used:
            return nil
        case .doubtful:
            if reason == "exposure" {
                return "More than 2× brighter or darker than the median frame. Enable EXIF Exposure Compensation or lock exposure when capturing."
            }
            return "Fewer than 40 shared 3D points hold this camera in place. Add overlapping photos nearby."
        case .leftOut:
            switch reason {
            case "no_detail":
                return "Low sharpness or plain texture (blurry, dark, or bare wall). Hold steady or include textured background."
            case "no_overlap":
                return "Apple Vision found low similarity to neighboring frames. Take smaller steps between shots."
            default:
                return "Did not align consistently with the main reconstruction. Try Turntable Mode or add bridging shots."
            }
        }
    }

    var needsAttention: Bool {
        status == .doubtful || status == .leftOut
    }
}

extension Color {
    static let igsAccent = PlinthDesign.purple
    static let igsAccentBlue = PlinthDesign.accentText
    static let igsSurface = PlinthDesign.background
    static let igsCard = PlinthDesign.card
    static let igsCardBorder = PlinthDesign.cardBorder
}

func formatBytes(_ bytes: UInt64) -> String {
    let formatter = ByteCountFormatter()
    formatter.allowedUnits = [.useKB, .useMB, .useGB]
    formatter.countStyle = .file
    return formatter.string(fromByteCount: Int64(bytes))
}

func formatCount(_ n: Int) -> String {
    if n >= 1_000_000 { return String(format: "%.2fM", Double(n) / 1_000_000.0) }
    if n >= 1_000 { return String(format: "%.1fk", Double(n) / 1_000.0) }
    return "\(n)"
}
