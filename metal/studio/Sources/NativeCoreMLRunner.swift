import Accelerate
import CoreGraphics
import CoreML
import CoreVideo
import CryptoKit
import Foundation
import ImageIO
import UniformTypeIdentifiers
import Vision

enum NativeCoreMLError: LocalizedError {
    case message(String)
    var errorDescription: String? {
        switch self { case .message(let m): return m }
    }
}

enum CoreMLModelKind: String, CaseIterable, Identifiable {
    case biRefNet
    case da3Depth
    case vggtmu

    var id: String { rawValue }

    var displayName: String {
        switch self {
        case .biRefNet: return "BiRefNet CoreML"
        case .da3Depth: return "Depth Anything 3 CoreML"
        case .vggtmu: return "VGGT-μ Rough Cameras"
        }
    }

    var subtitle: String {
        switch self {
        case .biRefNet:
            return "High-precision foreground masking for hair, whiskers, and fine edges (1024px, MIT)."
        case .da3Depth:
            return "Zero-LiDAR monocular depth supervision for regular photos and video (504px, Apache-2.0)."
        case .vggtmu:
            return "Hybrid rough → exact cameras up to 256 photos (100 keyframes + Vision/SfM; MIT + Meta DINOv3 License)."
        }
    }

    var downloadURL: URL {
        downloadURLs[0]
    }

    var downloadURLs: [URL] {
        switch self {
        case .biRefNet:
            return [
                URL(string: "https://huggingface.co/metaclass/birefnet-lite-coreml/resolve/519543b900332b0fd834ab7a40a17099b2d2e7cb/fp16compute-fp32io/r1/BiRefNetLite-1024-FP16Compute-FP32IO-iOS17-r1.mlpackage.zip")!,
                URL(string: "https://github.com/lanxinger/plinth-splat/releases/download/models-v1/BiRefNetLite-1024-FP16Compute-FP32IO-iOS17-r1.mlpackage.zip")!,
            ]
        case .da3Depth:
            return [
                URL(string: "https://huggingface.co/mlboydaisuke/coreml-zoo/resolve/c01cbd3a49a6b4a33605572fbfc0c31501de41b7/depth_anything_v3/DepthAnythingV3_small_504.mlpackage.zip")!,
                URL(string: "https://github.com/lanxinger/plinth-splat/releases/download/models-v1/DepthAnythingV3_small_504.mlpackage.zip")!,
            ]
        case .vggtmu:
            return [
                URL(string: "https://github.com/lanxinger/plinth-splat/releases/download/models-v1/VGGTMu-CoreML-v1.zip")!,
            ]
        }
    }

    var primarySourceLabel: String {
        let host = downloadURL.host?.lowercased() ?? ""
        if host.contains("github.com") { return "GitHub Releases" }
        if host.contains("huggingface.co") { return "Hugging Face" }
        return host.isEmpty ? "server" : host
    }

    var expectedSHA256: String {
        switch self {
        case .biRefNet: return "46e7f3306069d1385761c0db86d65913dc3f980bf5348eb0c3db429e3f8414b7"
        case .da3Depth: return "c10f8afa01fdc1d22682014824d8e40df67921f96c328f69118ecb725641f78d"
        case .vggtmu: return "d5c6e05d46833f196f693c8822f2a40c8151be034bf2d445371f2cfb3e7db70e"
        }
    }

    var archiveSizeMB: Int {
        switch self {
        case .biRefNet: return 82
        case .da3Depth: return 46
        case .vggtmu: return 703
        }
    }

    var isMultiPackageBundle: Bool {
        self == .vggtmu
    }

    var requiresLicenseAcceptance: Bool {
        self == .vggtmu
    }

    var licenseTitle: String {
        switch self {
        case .vggtmu: return "VGGT-μ & Meta DINOv3 License"
        default: return "\(displayName) License"
        }
    }

    var licenseLinks: [(label: String, url: URL)] {
        switch self {
        case .vggtmu:
            return [
                ("Meta DINOv3 License (LICENSE.md)", URL(string: "https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md")!),
                ("VGGT-μ MIT License", URL(string: "https://github.com/davnords/VGGT-Mu/blob/main/LICENSE")!),
            ]
        default:
            return []
        }
    }

    var packageNameInZip: String {
        switch self {
        case .biRefNet: return "BiRefNetLite-1024-FP16Compute-FP32IO.mlpackage"
        case .da3Depth: return "DepthAnythingV3_small_504.mlpackage"
        case .vggtmu: return "VGGTMu"
        }
    }

    var installFileName: String {
        switch self {
        case .biRefNet: return "BiRefNet.mlpackage"
        case .da3Depth: return "DA3MONO.mlpackage"
        case .vggtmu: return "VGGTMu"
        }
    }

    var oldInstallNames: [String] {
        switch self {
        case .biRefNet: return ["BiRefNet.mlpackage", "BiRefNet.mlmodelc"]
        case .da3Depth: return ["DA3MONO.mlpackage", "DA3MONO.mlmodelc", "DA3.mlpackage", "DA3.mlmodelc"]
        case .vggtmu: return ["VGGTMu"]
        }
    }

    var envKey: String {
        switch self {
        case .biRefNet: return "PLINTH_BIREFNET_COREML"
        case .da3Depth: return "PLINTH_DA3_COREML"
        case .vggtmu: return "PLINTH_VGGTMU_COREML"
        }
    }

    var defaultSearchNames: [String] {
        switch self {
        case .biRefNet: return ["BiRefNet.mlpackage", "BiRefNet.mlmodelc", "birefnet.mlpackage", "birefnet.mlmodelc"]
        case .da3Depth: return ["DA3MONO.mlpackage", "DA3MONO.mlmodelc", "DA3.mlpackage", "DA3.mlmodelc", "da3.mlpackage", "da3.mlmodelc"]
        case .vggtmu: return ["VGGTMu"]
        }
    }

    var licenseDirName: String {
        switch self {
        case .biRefNet: return "BiRefNet-LICENSES"
        case .da3Depth: return "DA3-LICENSES"
        case .vggtmu: return "VGGTMu-LICENSES"
        }
    }

    var preferredComputeOrder: [MLComputeUnits] {
        switch self {
        case .biRefNet, .da3Depth:
            // Verified on M4 Pro: .cpuAndGPU loads 7x-48x faster than .all with best steady-state latency and 0 NaNs.
            return [.cpuAndGPU, .cpuOnly, .all]
        case .vggtmu:
            return [.cpuAndGPU, .cpuOnly]
        }
    }

    var preferredOutputNames: [String] {
        switch self {
        case .biRefNet: return ["mask_logits", "mask", "logits", "output"]
        case .da3Depth: return ["depth", "disparity", "depth_map", "output"]
        case .vggtmu: return []
        }
    }

    var symbolName: String {
        switch self {
        case .biRefNet: return "person.crop.rectangle"
        case .da3Depth: return "waveform.path.ecg"
        case .vggtmu: return "camera.metering.matrix"
        }
    }
}

enum NativeCoreMLRunner {
    static let imageExts: Set<String> = ["jpg", "jpeg", "png", "tif", "tiff", "webp", "heic", "heif"]
    private static let imagenetMean: [Float] = [0.485, 0.456, 0.406]
    private static let imagenetStd: [Float] = [0.229, 0.224, 0.225]

    static func isValidCoreMLBundle(at url: URL) -> Bool {
        let ext = url.pathExtension.lowercased()
        guard ext == "mlpackage" || ext == "mlmodelc" else { return false }
        var isDir: ObjCBool = false
        return FileManager.default.fileExists(atPath: url.path, isDirectory: &isDir) && isDir.boolValue
    }

    static let vggtmuRequiredFiles = [
        "VGGTMu_Encoder_256x192.mlpackage",
        "VGGTMu_Encoder_192x256.mlpackage",
        "VGGTMu_Trunk.mlpackage",
        "VGGTMu_RelHead.mlpackage",
        "rope_tables.json",
    ]

    static func isValidModel(_ kind: CoreMLModelKind, at url: URL) -> Bool {
        let fm = FileManager.default
        if kind == .vggtmu {
            var isDir: ObjCBool = false
            guard fm.fileExists(atPath: url.path, isDirectory: &isDir), isDir.boolValue else {
                return false
            }
            return vggtmuRequiredFiles.allSatisfy {
                fm.fileExists(atPath: url.appendingPathComponent($0).path)
            }
        }
        return isValidCoreMLBundle(at: url)
    }

    static func findCoreMLModel(explicit: String, envKey: String, defaultNames: [String]) -> URL? {
        let fm = FileManager.default
        let trimmed = explicit.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmed.isEmpty {
            let cand = URL(fileURLWithPath: trimmed)
            if isValidCoreMLBundle(at: cand) {
                return cand
            }
        }
        if let env = ProcessInfo.processInfo.environment[envKey], !env.isEmpty {
            let cand = URL(fileURLWithPath: env)
            if isValidCoreMLBundle(at: cand) {
                return cand
            }
        }
        var roots: [URL] = []
        if let res = Bundle.main.resourceURL {
            roots.append(res.appendingPathComponent("Models", isDirectory: true))
        }
        if let appSupport = fm.urls(for: .applicationSupportDirectory, in: .userDomainMask).first {
            roots.append(appSupport.appendingPathComponent("PlinthSplat/Models", isDirectory: true))
        }
        for root in roots {
            for name in defaultNames {
                let cand = root.appendingPathComponent(name)
                if fm.fileExists(atPath: cand.path) { return cand }
            }
        }
        return nil
    }

    static let biRefNetArchiveSizeMB = CoreMLModelKind.biRefNet.archiveSizeMB

    static var defaultModelsDirectory: URL {
        let fm = FileManager.default
        let appSupport = fm.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? URL(fileURLWithPath: NSHomeDirectory()).appendingPathComponent("Library/Application Support", isDirectory: true)
        return appSupport.appendingPathComponent("PlinthSplat/Models", isDirectory: true)
    }

    static var defaultNeuralPoseVenvURL: URL {
        let fm = FileManager.default
        let appSupport = fm.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? URL(fileURLWithPath: NSHomeDirectory()).appendingPathComponent("Library/Application Support", isDirectory: true)
        return appSupport.appendingPathComponent("PlinthSplat/venv", isDirectory: true)
    }

    static var neuralPoseSetupCommand: String {
        let escaped = defaultNeuralPoseVenvURL.path.replacingOccurrences(of: "'", with: "'\\''")
        return "python3 -m venv '\(escaped)' && '\(escaped)/bin/pip' install torch torchvision transformers depth-anything-3"
    }

    static var defaultBiRefNetInstallURL: URL {
        defaultModelsDirectory.appendingPathComponent(CoreMLModelKind.biRefNet.installFileName, isDirectory: true)
    }

    static func installedModelURL(for kind: CoreMLModelKind, explicit: String = "") -> URL? {
        if kind.isMultiPackageBundle {
            var cands: [URL] = []
            let trimmed = explicit.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty { cands.append(URL(fileURLWithPath: trimmed)) }
            if let env = ProcessInfo.processInfo.environment[kind.envKey], !env.isEmpty {
                cands.append(URL(fileURLWithPath: env))
            }
            if let res = Bundle.main.resourceURL {
                for name in kind.defaultSearchNames {
                    cands.append(res.appendingPathComponent("Models/\(name)", isDirectory: true))
                }
            }
            for name in kind.defaultSearchNames {
                cands.append(defaultModelsDirectory.appendingPathComponent(name, isDirectory: true))
            }
            for cand in cands where isValidModel(kind, at: cand) {
                return cand
            }
            return nil
        }
        return findCoreMLModel(explicit: explicit, envKey: kind.envKey, defaultNames: kind.defaultSearchNames)
    }

    static func installedModelSizeBytes(at url: URL) -> UInt64 {
        guard isValidCoreMLBundle(at: url) else { return 0 }
        return directoryOrFileSizeBytes(at: url)
    }

    static func installedModelSizeBytes(for kind: CoreMLModelKind, at url: URL) -> UInt64 {
        guard isValidModel(kind, at: url) else { return 0 }
        return directoryOrFileSizeBytes(at: url)
    }

    static func installedModelSizeBytes(for kind: CoreMLModelKind, explicit: String = "") -> UInt64? {
        guard let url = installedModelURL(for: kind, explicit: explicit) else { return nil }
        return installedModelSizeBytes(for: kind, at: url)
    }

    static func isRemovableModel(_ kind: CoreMLModelKind, url: URL) -> Bool {
        let root = defaultModelsDirectory.standardizedFileURL.resolvingSymlinksInPath().path
        let target = url.standardizedFileURL.resolvingSymlinksInPath().path
        return target.hasPrefix(root + "/")
    }

    private static func directoryOrFileSizeBytes(at url: URL) -> UInt64 {
        let fm = FileManager.default
        var isDir: ObjCBool = false
        guard fm.fileExists(atPath: url.path, isDirectory: &isDir) else { return 0 }
        if !isDir.boolValue {
            let attrs = (try? fm.attributesOfItem(atPath: url.path)) ?? [:]
            return (attrs[.size] as? NSNumber)?.uint64Value ?? 0
        }
        var total: UInt64 = 0
        if let en = fm.enumerator(at: url, includingPropertiesForKeys: [.isRegularFileKey, .fileSizeKey], options: []) {
            for case let u as URL in en {
                let vals = try? u.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey])
                if vals?.isRegularFile == true {
                    total += UInt64(max(0, vals?.fileSize ?? 0))
                }
            }
        }
        return total
    }

    static func removeInstalledModel(_ kind: CoreMLModelKind, resolvedURL: URL? = nil) throws {
        let fm = FileManager.default
        let modelsDir = defaultModelsDirectory
        guard let targetURL = resolvedURL ?? installedModelURL(for: kind),
              isRemovableModel(kind, url: targetURL) else {
            throw NativeCoreMLError.message("No managed \(kind.displayName) package found to remove.")
        }
        if fm.fileExists(atPath: targetURL.path) {
            try fm.removeItem(at: targetURL)
        }
        let targetName = targetURL.lastPathComponent
        let isCanonical = kind.oldInstallNames.contains(targetName) || targetName == kind.installFileName
        if isCanonical {
            let licDir = modelsDir.appendingPathComponent(kind.licenseDirName, isDirectory: true)
            if fm.fileExists(atPath: licDir.path) {
                try? fm.removeItem(at: licDir)
            }
        }
        if let caches = fm.urls(for: .cachesDirectory, in: .userDomainMask).first {
            let cacheRoot = caches.appendingPathComponent("PlinthSplat/CoreML", isDirectory: true)
            let stem = targetURL.deletingPathExtension().lastPathComponent
            if let items = try? fm.contentsOfDirectory(at: cacheRoot, includingPropertiesForKeys: nil) {
                for item in items where item.lastPathComponent.hasPrefix("\(stem)_") {
                    try? fm.removeItem(at: item)
                }
            }
        }
    }

    static func isBiRefNetCoreMLAvailable(explicit: String = "") -> Bool {
        installedModelURL(for: .biRefNet, explicit: explicit) != nil
    }

    final class ModelDownloadHandle: @unchecked Sendable {
        private let lock = NSLock()
        private var cancelled = false
        private var task: URLSessionDownloadTask?

        var isCancelled: Bool {
            lock.lock()
            defer { lock.unlock() }
            return cancelled
        }

        func setTask(_ t: URLSessionDownloadTask?) {
            lock.lock()
            let shouldCancel = cancelled
            task = t
            lock.unlock()
            if shouldCancel { t?.cancel() }
        }

        func cancel() {
            lock.lock()
            cancelled = true
            let t = task
            lock.unlock()
            t?.cancel()
        }
    }

    private final class ModelDownloadDelegate: NSObject, URLSessionDownloadDelegate {
        let kind: CoreMLModelKind
        let urls: [URL]
        let handle: ModelDownloadHandle
        let onProgress: (Double, String) -> Void
        let completion: (Result<URL, Error>) -> Void
        private var currentIndex: Int = 0
        private var finished = false

        init(
            kind: CoreMLModelKind,
            handle: ModelDownloadHandle,
            onProgress: @escaping (Double, String) -> Void,
            completion: @escaping (Result<URL, Error>) -> Void
        ) {
            self.kind = kind
            self.urls = kind.downloadURLs
            self.handle = handle
            self.onProgress = onProgress
            self.completion = completion
        }

        private func sourceLabel(for index: Int) -> String {
            guard index < urls.count else { return "server" }
            let host = urls[index].host?.lowercased() ?? ""
            if host.contains("github.com") { return "GitHub Releases" }
            if host.contains("huggingface.co") { return "Hugging Face" }
            return host.isEmpty ? "server" : host
        }

        private func finish(_ result: Result<URL, Error>, session: URLSession?) {
            guard !finished else { return }
            finished = true
            handle.setTask(nil)
            session?.finishTasksAndInvalidate()
            completion(result)
        }

        private func retryOrFail(error: Error, session: URLSession) {
            let nsErr = error as NSError
            let cancelled = handle.isCancelled || (nsErr.domain == NSURLErrorDomain && nsErr.code == NSURLErrorCancelled)
            if cancelled {
                finish(.failure(URLError(.cancelled)), session: session)
                return
            }
            if currentIndex + 1 < urls.count {
                currentIndex += 1
                let nextURL = urls[currentIndex]
                onProgress(0.0, "Retrying from \(sourceLabel(for: currentIndex))…")
                let nextTask = session.downloadTask(with: nextURL)
                handle.setTask(nextTask)
                nextTask.resume()
                return
            }
            finish(.failure(error), session: session)
        }

        func start(session: URLSession) {
            guard let first = urls.first else {
                finish(.failure(NativeCoreMLError.message("No download URL configured for \(kind.displayName).")), session: session)
                return
            }
            onProgress(0.0, "Connecting to \(sourceLabel(for: 0))…")
            let task = session.downloadTask(with: first)
            handle.setTask(task)
            task.resume()
        }

        func urlSession(
            _ session: URLSession,
            downloadTask: URLSessionDownloadTask,
            didWriteData bytesWritten: Int64,
            totalBytesWritten: Int64,
            totalBytesExpectedToWrite: Int64
        ) {
            let expected = totalBytesExpectedToWrite > 0 ? totalBytesExpectedToWrite : Int64(kind.archiveSizeMB) * 1_000_000
            let frac = min(0.99, max(0.0, Double(totalBytesWritten) / Double(max(1, expected))))
            let doneMB = Int((Double(totalBytesWritten) / 1_000_000.0).rounded())
            let totMB = max(doneMB, Int((Double(expected) / 1_000_000.0).rounded()))
            onProgress(frac * 0.85, "Downloading \(kind.displayName) (\(doneMB) / \(totMB) MB)…")
        }

        func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask, didFinishDownloadingTo location: URL) {
            let fm = FileManager.default
            if let http = downloadTask.response as? HTTPURLResponse, !(200...299).contains(http.statusCode) {
                retryOrFail(
                    error: NativeCoreMLError.message("\(kind.displayName) download failed (HTTP \(http.statusCode))."),
                    session: session
                )
                return
            }
            let tmpZip = fm.temporaryDirectory.appendingPathComponent("PlinthModel_\(kind.rawValue)_\(UUID().uuidString).zip")
            let stageDir = fm.temporaryDirectory.appendingPathComponent("PlinthModel_stage_\(kind.rawValue)_\(UUID().uuidString)", isDirectory: true)
            defer {
                try? fm.removeItem(at: tmpZip)
                try? fm.removeItem(at: stageDir)
            }
            do {
                try fm.moveItem(at: location, to: tmpZip)
                onProgress(0.87, "Verifying SHA-256 checksum…")
                var hasher = SHA256()
                let fh = try FileHandle(forReadingFrom: tmpZip)
                defer { try? fh.close() }
                while let chunk = try fh.read(upToCount: 1024 * 1024), !chunk.isEmpty {
                    hasher.update(data: chunk)
                }
                let actualSHA = hasher.finalize().map { String(format: "%02x", $0) }.joined()
                guard actualSHA == kind.expectedSHA256 else {
                    throw NativeCoreMLError.message("\(kind.displayName) checksum mismatch (got \(actualSHA.prefix(12))…).")
                }

                onProgress(0.90, "Extracting \(kind.displayName)…")
                try fm.createDirectory(at: stageDir, withIntermediateDirectories: true)
                let ditto = Process()
                ditto.executableURL = URL(fileURLWithPath: "/usr/bin/ditto")
                ditto.arguments = ["-xk", tmpZip.path, stageDir.path]
                let errPipe = Pipe()
                ditto.standardError = errPipe
                try ditto.run()
                ditto.waitUntilExit()
                guard ditto.terminationStatus == 0 else {
                    let msg = String(data: errPipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8) ?? ""
                    throw NativeCoreMLError.message("Failed extracting \(kind.displayName) archive: \(msg.trimmingCharacters(in: .whitespacesAndNewlines))")
                }

                let modelsDir = NativeCoreMLRunner.defaultModelsDirectory
                let installURL = modelsDir.appendingPathComponent(kind.installFileName, isDirectory: true)
                var licenseFiles: [URL] = []

                if kind.isMultiPackageBundle {
                    var foundDir: URL?
                    let direct = stageDir.appendingPathComponent(kind.packageNameInZip, isDirectory: true)
                    if NativeCoreMLRunner.isValidModel(kind, at: direct) {
                        foundDir = direct
                    } else if let en = fm.enumerator(at: stageDir, includingPropertiesForKeys: [.isDirectoryKey], options: [.skipsHiddenFiles]) {
                        for case let u as URL in en {
                            if u.lastPathComponent == "VGGTMu_Trunk.mlpackage" {
                                let parent = u.deletingLastPathComponent()
                                if NativeCoreMLRunner.isValidModel(kind, at: parent) {
                                    foundDir = parent
                                    break
                                }
                            }
                        }
                    }
                    guard let bundleDir = foundDir else {
                        throw NativeCoreMLError.message("Archive did not contain a valid \(kind.displayName) bundle.")
                    }
                    if let items = try? fm.contentsOfDirectory(at: bundleDir, includingPropertiesForKeys: nil) {
                        for u in items {
                            let name = u.lastPathComponent
                            if name.hasPrefix("LICENSE") || name.hasPrefix("NOTICE") {
                                licenseFiles.append(u)
                            }
                        }
                    }
                    try fm.createDirectory(at: modelsDir, withIntermediateDirectories: true)
                    let backupURL = modelsDir.appendingPathComponent(".\(kind.installFileName).bak_\(UUID().uuidString)", isDirectory: true)
                    let hadOld = fm.fileExists(atPath: installURL.path)
                    if hadOld {
                        try fm.moveItem(at: installURL, to: backupURL)
                    }
                    do {
                        try fm.moveItem(at: bundleDir, to: installURL)
                        onProgress(0.95, "Verifying \(kind.displayName) on Apple Silicon…")
                        let relHead = installURL.appendingPathComponent("VGGTMu_RelHead.mlpackage", isDirectory: true)
                        var lastCompileErr: Error?
                        var compiledOK = false
                        for cu in kind.preferredComputeOrder {
                            do {
                                _ = try NativeCoreMLRunner.loadCompiledModel(at: relHead, computeUnits: cu)
                                compiledOK = true
                                break
                            } catch {
                                lastCompileErr = error
                            }
                        }
                        if !compiledOK {
                            throw lastCompileErr ?? NativeCoreMLError.message("Failed verifying \(kind.displayName).")
                        }
                        let licDir = modelsDir.appendingPathComponent(kind.licenseDirName, isDirectory: true)
                        try? fm.removeItem(at: licDir)
                        if !licenseFiles.isEmpty {
                            try fm.createDirectory(at: licDir, withIntermediateDirectories: true)
                            for lf in licenseFiles {
                                let installedLF = installURL.appendingPathComponent(lf.lastPathComponent)
                                let dst = licDir.appendingPathComponent(lf.lastPathComponent)
                                if fm.fileExists(atPath: installedLF.path) {
                                    try? fm.copyItem(at: installedLF, to: dst)
                                }
                            }
                        }
                        if hadOld { try? fm.removeItem(at: backupURL) }
                    } catch {
                        if fm.fileExists(atPath: installURL.path) {
                            try? fm.removeItem(at: installURL)
                        }
                        if hadOld && fm.fileExists(atPath: backupURL.path) {
                            try? fm.moveItem(at: backupURL, to: installURL)
                        }
                        throw error
                    }
                    onProgress(1.0, "\(kind.displayName) ready")
                    finish(.success(installURL), session: session)
                    return
                }

                var foundPkg: URL?
                var fallbackPkg: URL?
                if let en = fm.enumerator(at: stageDir, includingPropertiesForKeys: [.isDirectoryKey], options: [.skipsHiddenFiles]) {
                    for case let u as URL in en {
                        let name = u.lastPathComponent
                        if name == kind.packageNameInZip {
                            foundPkg = u
                            en.skipDescendants()
                        } else if fallbackPkg == nil && u.pathExtension.lowercased() == "mlpackage" {
                            fallbackPkg = u
                            en.skipDescendants()
                        } else if name.hasPrefix("LICENSE") || name.hasPrefix("NOTICE") {
                            licenseFiles.append(u)
                        }
                    }
                }
                guard let pkgURL = foundPkg ?? fallbackPkg else {
                    throw NativeCoreMLError.message("Archive did not contain \(kind.packageNameInZip).")
                }

                try fm.createDirectory(at: modelsDir, withIntermediateDirectories: true)
                for oldName in kind.oldInstallNames {
                    let oldURL = modelsDir.appendingPathComponent(oldName)
                    if fm.fileExists(atPath: oldURL.path) {
                        try fm.removeItem(at: oldURL)
                    }
                }
                try fm.moveItem(at: pkgURL, to: installURL)

                let licDir = modelsDir.appendingPathComponent(kind.licenseDirName, isDirectory: true)
                try? fm.removeItem(at: licDir)
                if !licenseFiles.isEmpty {
                    try fm.createDirectory(at: licDir, withIntermediateDirectories: true)
                    for lf in licenseFiles {
                        let dst = licDir.appendingPathComponent(lf.lastPathComponent)
                        try? fm.copyItem(at: lf, to: dst)
                    }
                }

                onProgress(0.95, "Compiling \(kind.displayName) for Apple Silicon…")
                var lastCompileErr: Error?
                var compiledOK = false
                for cu in kind.preferredComputeOrder {
                    do {
                        _ = try NativeCoreMLRunner.loadCompiledModel(at: installURL, computeUnits: cu)
                        compiledOK = true
                        break
                    } catch {
                        lastCompileErr = error
                    }
                }
                if !compiledOK {
                    throw lastCompileErr ?? NativeCoreMLError.message("Failed compiling \(kind.displayName).")
                }
                onProgress(1.0, "\(kind.displayName) ready")
                finish(.success(installURL), session: session)
            } catch {
                finish(.failure(error), session: session)
            }
        }

        func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
            if let error {
                retryOrFail(error: error, session: session)
            }
        }
    }

    @discardableResult
    static func downloadModel(
        _ kind: CoreMLModelKind,
        onProgress: @escaping (Double, String) -> Void,
        completion: @escaping (Result<URL, Error>) -> Void
    ) -> ModelDownloadHandle {
        let handle = ModelDownloadHandle()
        let delegate = ModelDownloadDelegate(kind: kind, handle: handle, onProgress: onProgress, completion: completion)
        let config = URLSessionConfiguration.default
        config.timeoutIntervalForResource = 1800
        let session = URLSession(configuration: config, delegate: delegate, delegateQueue: nil)
        delegate.start(session: session)
        return handle
    }

    @discardableResult
    static func downloadBiRefNetCoreML(
        onProgress: @escaping (Double, String) -> Void,
        completion: @escaping (Result<URL, Error>) -> Void
    ) -> ModelDownloadHandle {
        downloadModel(.biRefNet, onProgress: onProgress, completion: completion)
    }

    static func loadCompiledModel(at url: URL, computeUnits: MLComputeUnits = .all) throws -> MLModel {
        let config = MLModelConfiguration()
        config.computeUnits = computeUnits
        if url.pathExtension.lowercased() == "mlmodelc" {
            return try MLModel(contentsOf: url, configuration: config)
        }
        let fm = FileManager.default
        let caches = fm.urls(for: .cachesDirectory, in: .userDomainMask).first
            ?? fm.temporaryDirectory
        let cacheRoot = caches.appendingPathComponent("PlinthSplat/CoreML", isDirectory: true)
        try fm.createDirectory(at: cacheRoot, withIntermediateDirectories: true)

        let attrs = (try? fm.attributesOfItem(atPath: url.path)) ?? [:]
        let mtime = (attrs[.modificationDate] as? Date)?.timeIntervalSince1970 ?? 0
        let digest = SHA256.hash(data: Data("\(url.standardizedFileURL.path)|\(mtime)".utf8))
            .prefix(12).map { String(format: "%02x", $0) }.joined()
        let cachedCompiled = cacheRoot.appendingPathComponent("\(url.deletingPathExtension().lastPathComponent)_\(digest).mlmodelc", isDirectory: true)
        if fm.fileExists(atPath: cachedCompiled.path) {
            return try MLModel(contentsOf: cachedCompiled, configuration: config)
        }
        let tempCompiled = try MLModel.compileModel(at: url)
        if fm.fileExists(atPath: cachedCompiled.path) {
            try? fm.removeItem(at: cachedCompiled)
        }
        try? fm.moveItem(at: tempCompiled, to: cachedCompiled)
        let loadURL = fm.fileExists(atPath: cachedCompiled.path) ? cachedCompiled : tempCompiled
        return try MLModel(contentsOf: loadURL, configuration: config)
    }

    static func fileSignature(for url: URL) -> [String: Any] {
        let attrs = (try? FileManager.default.attributesOfItem(atPath: url.path)) ?? [:]
        let size = (attrs[.size] as? NSNumber)?.int64Value ?? 0
        var hasher = SHA256()
        if let fh = try? FileHandle(forReadingFrom: url) {
            defer { try? fh.close() }
            while let chunk = try? fh.read(upToCount: 1024 * 1024), !chunk.isEmpty {
                hasher.update(data: chunk)
            }
        }
        let hex = hasher.finalize().map { String(format: "%02x", $0) }.joined()
        return ["size": size, "sha256": hex]
    }

    private static func hasSparseColmap(at root: URL) -> Bool {
        let fm = FileManager.default
        for d in [root.appendingPathComponent("sparse/0"), root.appendingPathComponent("sparse")] {
            if fm.fileExists(atPath: d.appendingPathComponent("images.bin").path) &&
                fm.fileExists(atPath: d.appendingPathComponent("cameras.bin").path) { return true }
            if fm.fileExists(atPath: d.appendingPathComponent("images.txt").path) &&
                fm.fileExists(atPath: d.appendingPathComponent("cameras.txt").path) { return true }
        }
        return false
    }

    static func isPlinthSidecar(_ name: String) -> Bool {
        let lo = name.lowercased()
        return lo.hasSuffix("_depth.tif") || lo.hasSuffix("_depth.tiff") || lo.hasSuffix("_gravity.txt")
    }

    private static func stripRelativeExtension(_ relPath: String) -> String {
        var clean = relPath
        while clean.hasPrefix("./") { clean.removeFirst(2) }
        while clean.hasPrefix("/") { clean.removeFirst() }
        return (clean as NSString).deletingPathExtension
    }

    static func modelSignature(at url: URL) -> String {
        let fm = FileManager.default
        let canon = url.standardizedFileURL.resolvingSymlinksInPath()
        var hasher = SHA256()
        hasher.update(data: Data(canon.path.utf8))
        var isDir: ObjCBool = false
        guard fm.fileExists(atPath: canon.path, isDirectory: &isDir) else {
            return hasher.finalize().prefix(12).map { String(format: "%02x", $0) }.joined()
        }
        if !isDir.boolValue {
            let sig = fileSignature(for: canon)
            let s = "|file|\(sig["size"] ?? 0)|\(sig["sha256"] ?? "")"
            hasher.update(data: Data(s.utf8))
        } else if let en = fm.enumerator(at: canon, includingPropertiesForKeys: [.isRegularFileKey, .fileSizeKey, .contentModificationDateKey], options: [.skipsHiddenFiles]) {
            var rels: [URL] = []
            for case let u as URL in en {
                if ((try? u.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) ?? false) {
                    rels.append(u)
                }
            }
            rels.sort { $0.path < $1.path }
            let prefix = canon.path.hasSuffix("/") ? canon.path : (canon.path + "/")
            for u in rels {
                let rel = u.path.hasPrefix(prefix) ? String(u.path.dropFirst(prefix.count)) : u.lastPathComponent
                let vals = try? u.resourceValues(forKeys: [.fileSizeKey, .contentModificationDateKey])
                let sz = vals?.fileSize ?? 0
                let mt = vals?.contentModificationDate?.timeIntervalSince1970 ?? 0
                hasher.update(data: Data("|\(rel)|\(sz)|\(mt)".utf8))
                if sz <= 262_144, let raw = try? Data(contentsOf: u) {
                    hasher.update(data: raw)
                }
            }
        }
        return hasher.finalize().prefix(16).map { String(format: "%02x", $0) }.joined()
    }

    static func discoverImages(in dir: URL) -> [(relStem: String, url: URL)] {
        let fm = FileManager.default
        let dirPath = dir.standardizedFileURL.resolvingSymlinksInPath().path
        let prefix = dirPath.hasSuffix("/") ? dirPath : (dirPath + "/")
        guard let en = fm.enumerator(at: dir, includingPropertiesForKeys: [.isRegularFileKey], options: [.skipsHiddenFiles]) else {
            return []
        }
        var found: [URL] = []
        for case let u as URL in en {
            let ext = u.pathExtension.lowercased()
            if imageExts.contains(ext) && !isPlinthSidecar(u.lastPathComponent) {
                found.append(u)
            }
        }
        found.sort { $0.path < $1.path }
        var seen: Set<String> = []
        var out: [(String, URL)] = []
        for u in found {
            let uPath = u.standardizedFileURL.resolvingSymlinksInPath().path
            let rel = uPath.hasPrefix(prefix) ? String(uPath.dropFirst(prefix.count)) : u.lastPathComponent
            var stem = stripRelativeExtension(rel)
            if stem.isEmpty { stem = u.deletingPathExtension().lastPathComponent }
            if seen.contains(stem) {
                let d = SHA256.hash(data: Data(uPath.utf8)).prefix(4).map { String(format: "%02x", $0) }.joined()
                stem = "\(stem)_\(d)"
            }
            seen.insert(stem)
            out.append((stem, u))
        }
        return out
    }

    static func discoverDatasetImages(at datasetURL: URL) -> [(relStem: String, url: URL)] {
        let fm = FileManager.default
        let isJSON = datasetURL.pathExtension.lowercased() == "json"
        let baseDir = isJSON ? datasetURL.deletingLastPathComponent() : datasetURL

        if !isJSON && hasSparseColmap(at: baseDir) {
            for sub in ["images", "images_2", "images_4", "images_8"] {
                let d = baseDir.appendingPathComponent(sub, isDirectory: true)
                var isDir: ObjCBool = false
                if fm.fileExists(atPath: d.path, isDirectory: &isDir), isDir.boolValue {
                    let imgs = discoverImages(in: d)
                    if !imgs.isEmpty { return imgs }
                }
            }
        }

        let tfCandidates: [URL]
        if isJSON {
            tfCandidates = [datasetURL]
        } else if fm.fileExists(atPath: baseDir.appendingPathComponent("transforms_train.json").path) {
            var arr = [baseDir.appendingPathComponent("transforms_train.json")]
            let test = baseDir.appendingPathComponent("transforms_test.json")
            if fm.fileExists(atPath: test.path) { arr.append(test) }
            tfCandidates = arr
        } else if fm.fileExists(atPath: baseDir.appendingPathComponent("transforms.json").path) {
            tfCandidates = [baseDir.appendingPathComponent("transforms.json")]
        } else {
            tfCandidates = []
        }

        if !tfCandidates.isEmpty {
            var out: [(String, URL)] = []
            var seenURLs: Set<String> = []
            var seenStems: Set<String> = []
            for tfURL in tfCandidates {
                guard let data = try? Data(contentsOf: tfURL),
                      let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                      let frames = obj["frames"] as? [[String: Any]] else { continue }
                for f in frames {
                    guard let fp = f["file_path"] as? String, !fp.isEmpty else { continue }
                    var cand = fp.hasPrefix("/") ? URL(fileURLWithPath: fp) : baseDir.appendingPathComponent(fp)
                    if !fm.fileExists(atPath: cand.path) {
                        for ext in ["png", "jpg", "jpeg", "heic"] {
                            let alt = cand.appendingPathExtension(ext)
                            if fm.fileExists(atPath: alt.path) { cand = alt; break }
                        }
                    }
                    guard fm.fileExists(atPath: cand.path) else { continue }
                    let canon = cand.standardizedFileURL.resolvingSymlinksInPath().path
                    if seenURLs.contains(canon) { continue }
                    seenURLs.insert(canon)
                    var stem = cand.deletingPathExtension().lastPathComponent
                    if fp.contains("/") && !fp.hasPrefix("/") {
                        let relStem = stripRelativeExtension(fp)
                        if !relStem.isEmpty && !relStem.hasPrefix("..") {
                            stem = relStem
                        }
                    }
                    if seenStems.contains(stem) {
                        let d = SHA256.hash(data: Data(canon.utf8)).prefix(4).map { String(format: "%02x", $0) }.joined()
                        stem = "\(stem)_\(d)"
                    }
                    seenStems.insert(stem)
                    out.append((stem, cand))
                }
            }
            if !out.isEmpty { return out }
        }

        for sub in ["images", "keyframes/corrected_images", "keyframes/images", "rgbd"] {
            let d = baseDir.appendingPathComponent(sub, isDirectory: true)
            var isDir: ObjCBool = false
            if fm.fileExists(atPath: d.path, isDirectory: &isDir), isDir.boolValue {
                let imgs = discoverImages(in: d)
                if !imgs.isEmpty { return imgs }
            }
        }
        return discoverImages(in: baseDir)
    }

    static func loadOrientedCGImage(from url: URL) -> CGImage? {
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil) else { return nil }
        let opts: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceShouldCacheImmediately: true,
            kCGImageSourceThumbnailMaxPixelSize: 8192,
        ]
        if let cg = CGImageSourceCreateThumbnailAtIndex(src, 0, opts as CFDictionary) {
            return cg
        }
        return CGImageSourceCreateImageAtIndex(src, 0, nil)
    }

    private static func makePixelBuffer(from cg: CGImage, width: Int, height: Int) -> CVPixelBuffer? {
        var pb: CVPixelBuffer?
        let attrs: [CFString: Any] = [
            kCVPixelBufferCGImageCompatibilityKey: true,
            kCVPixelBufferCGBitmapContextCompatibilityKey: true,
        ]
        guard CVPixelBufferCreate(kCFAllocatorDefault, width, height, kCVPixelFormatType_32BGRA, attrs as CFDictionary, &pb) == kCVReturnSuccess,
              let out = pb else { return nil }
        CVPixelBufferLockBaseAddress(out, [])
        defer { CVPixelBufferUnlockBaseAddress(out, []) }
        guard let ctx = CGContext(
            data: CVPixelBufferGetBaseAddress(out),
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: CVPixelBufferGetBytesPerRow(out),
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue
        ) else { return nil }
        ctx.interpolationQuality = .medium
        ctx.draw(cg, in: CGRect(x: 0, y: 0, width: width, height: height))
        return out
    }

    private static func makeImageNetMultiArray(from cg: CGImage, width: Int, height: Int) throws -> MLMultiArray {
        var rgba = [UInt8](repeating: 0, count: width * height * 4)
        guard let ctx = CGContext(
            data: &rgba,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: width * 4,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
        ) else {
            throw NativeCoreMLError.message("Failed creating bitmap context for CoreML input")
        }
        ctx.interpolationQuality = .medium
        ctx.draw(cg, in: CGRect(x: 0, y: 0, width: width, height: height))
        let arr = try MLMultiArray(shape: [1, 3, NSNumber(value: height), NSNumber(value: width)], dataType: .float32)
        let ptr = arr.dataPointer.bindMemory(to: Float.self, capacity: 3 * height * width)
        let plane = height * width
        let inv255: Float = 1.0 / 255.0
        for i in 0..<plane {
            let r = Float(rgba[i * 4 + 0]) * inv255
            let g = Float(rgba[i * 4 + 1]) * inv255
            let b = Float(rgba[i * 4 + 2]) * inv255
            ptr[i] = (r - imagenetMean[0]) / imagenetStd[0]
            ptr[plane + i] = (g - imagenetMean[1]) / imagenetStd[1]
            ptr[2 * plane + i] = (b - imagenetMean[2]) / imagenetStd[2]
        }
        return arr
    }

    private static func extract2DFloatPlane(from value: MLFeatureValue) throws -> (data: [Float], width: Int, height: Int) {
        if let pb = value.imageBufferValue {
            CVPixelBufferLockBaseAddress(pb, .readOnly)
            defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
            let w = CVPixelBufferGetWidth(pb)
            let h = CVPixelBufferGetHeight(pb)
            let bpr = CVPixelBufferGetBytesPerRow(pb)
            let base = CVPixelBufferGetBaseAddress(pb)!
            let fmt = CVPixelBufferGetPixelFormatType(pb)
            var out = [Float](repeating: 0, count: w * h)
            if fmt == kCVPixelFormatType_OneComponent32Float {
                for y in 0..<h {
                    let row = (base + y * bpr).bindMemory(to: Float.self, capacity: w)
                    for x in 0..<w { out[y * w + x] = row[x] }
                }
            } else {
                for y in 0..<h {
                    let row = (base + y * bpr).bindMemory(to: UInt8.self, capacity: w)
                    for x in 0..<w { out[y * w + x] = Float(row[x]) / 255.0 }
                }
            }
            return (out, w, h)
        }
        guard let ma = value.multiArrayValue else {
            throw NativeCoreMLError.message("CoreML output is neither an image buffer nor an MLMultiArray")
        }
        let shape = ma.shape.map { $0.intValue }
        let nonOne = shape.filter { $0 > 1 }
        guard nonOne.count >= 2 else {
            throw NativeCoreMLError.message("Unexpected CoreML output shape: \(shape)")
        }
        let h = nonOne[nonOne.count - 2]
        let w = nonOne[nonOne.count - 1]
        let total = h * w
        let strides = ma.strides.map { $0.intValue }
        let sH = strides[strides.count - 2]
        let sW = strides[strides.count - 1]
        var out = [Float](repeating: 0, count: total)
        switch ma.dataType {
        case .float32:
            let p = ma.dataPointer.bindMemory(to: Float.self, capacity: ma.count)
            for y in 0..<h {
                for x in 0..<w { out[y * w + x] = p[y * sH + x * sW] }
            }
        case .double:
            let p = ma.dataPointer.bindMemory(to: Double.self, capacity: ma.count)
            for y in 0..<h {
                for x in 0..<w { out[y * w + x] = Float(p[y * sH + x * sW]) }
            }
        case .float16:
            let p = ma.dataPointer.bindMemory(to: Float16.self, capacity: ma.count)
            for y in 0..<h {
                for x in 0..<w { out[y * w + x] = Float(p[y * sH + x * sW]) }
            }
        default:
            for i in 0..<total {
                out[i] = ma[i].floatValue
            }
        }
        return (out, w, h)
    }

    static func resizeBilinear(_ src: [Float], srcW: Int, srcH: Int, dstW: Int, dstH: Int) -> [Float] {
        if srcW == dstW && srcH == dstH { return src }
        var dst = [Float](repeating: 0, count: dstW * dstH)
        let sx = Float(srcW) / Float(max(1, dstW))
        let sy = Float(srcH) / Float(max(1, dstH))
        for y in 0..<dstH {
            let fy = max(0, min(Float(srcH - 1), (Float(y) + 0.5) * sy - 0.5))
            let y0 = Int(fy)
            let y1 = min(srcH - 1, y0 + 1)
            let wy = fy - Float(y0)
            for x in 0..<dstW {
                let fx = max(0, min(Float(srcW - 1), (Float(x) + 0.5) * sx - 0.5))
                let x0 = Int(fx)
                let x1 = min(srcW - 1, x0 + 1)
                let wx = fx - Float(x0)
                let v00 = src[y0 * srcW + x0]
                let v01 = src[y0 * srcW + x1]
                let v10 = src[y1 * srcW + x0]
                let v11 = src[y1 * srcW + x1]
                let top = v00 + (v01 - v00) * wx
                let bot = v10 + (v11 - v10) * wx
                dst[y * dstW + x] = top + (bot - top) * wy
            }
        }
        return dst
    }

    private static func morphBox(_ mask: [UInt8], w: Int, h: Int, radius: Int, dilate: Bool) -> [UInt8] {
        if radius <= 0 { return mask }
        var tmp = [UInt8](repeating: 0, count: w * h)
        var out = [UInt8](repeating: 0, count: w * h)
        for y in 0..<h {
            let row = y * w
            for x in 0..<w {
                var acc: UInt8 = dilate ? 0 : 255
                let x0 = max(0, x - radius)
                let x1 = min(w - 1, x + radius)
                for xx in x0...x1 {
                    let v = mask[row + xx]
                    acc = dilate ? max(acc, v) : min(acc, v)
                }
                tmp[row + x] = acc
            }
        }
        for y in 0..<h {
            let y0 = max(0, y - radius)
            let y1 = min(h - 1, y + radius)
            for x in 0..<w {
                var acc: UInt8 = dilate ? 0 : 255
                for yy in y0...y1 {
                    let v = tmp[yy * w + x]
                    acc = dilate ? max(acc, v) : min(acc, v)
                }
                out[y * w + x] = acc
            }
        }
        return out
    }

    static func saveGrayscalePNG(_ pixels: [UInt8], width: Int, height: Int, to url: URL) throws {
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        var buf = pixels
        guard let provider = CGDataProvider(data: Data(bytes: &buf, count: buf.count) as CFData),
              let cg = CGImage(
                width: width,
                height: height,
                bitsPerComponent: 8,
                bitsPerPixel: 8,
                bytesPerRow: width,
                space: CGColorSpaceCreateDeviceGray(),
                bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
                provider: provider,
                decode: nil,
                shouldInterpolate: false,
                intent: .defaultIntent
              ),
              let dest = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil) else {
            throw NativeCoreMLError.message("Failed encoding grayscale PNG to \(url.path)")
        }
        CGImageDestinationAddImage(dest, cg, nil)
        if !CGImageDestinationFinalize(dest) {
            throw NativeCoreMLError.message("Failed finalizing PNG to \(url.path)")
        }
    }

    private static func runVisionForegroundMask(cgImage: CGImage) throws -> (data: [Float], width: Int, height: Int) {
        let req = VNGenerateForegroundInstanceMaskRequest()
        let handler = VNImageRequestHandler(cgImage: cgImage, orientation: .up, options: [:])
        try handler.perform([req])
        guard let obs = req.results?.first, !obs.allInstances.isEmpty else {
            return ([], 0, 0)
        }
        let pb = try obs.generateScaledMaskForImage(forInstances: obs.allInstances, from: handler)
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        let w = CVPixelBufferGetWidth(pb)
        let h = CVPixelBufferGetHeight(pb)
        let bpr = CVPixelBufferGetBytesPerRow(pb)
        let base = CVPixelBufferGetBaseAddress(pb)!
        let fmt = CVPixelBufferGetPixelFormatType(pb)
        var out = [Float](repeating: 0, count: w * h)
        if fmt == kCVPixelFormatType_OneComponent32Float {
            for y in 0..<h {
                let row = (base + y * bpr).bindMemory(to: Float.self, capacity: w)
                for x in 0..<w { out[y * w + x] = max(0, min(1, row[x])) }
            }
        } else {
            for y in 0..<h {
                let row = (base + y * bpr).bindMemory(to: UInt8.self, capacity: w)
                for x in 0..<w { out[y * w + x] = Float(row[x]) / 255.0 }
            }
        }
        return (out, w, h)
    }

    private static func runCoreMLSingleImage(
        model: MLModel,
        cgImage: CGImage,
        fallbackSize: Int,
        preferredOutputNames: [String] = []
    ) throws -> (data: [Float], width: Int, height: Int) {
        let desc = model.modelDescription
        let outNames = desc.outputDescriptionsByName
        let resolvedOutName = preferredOutputNames.first(where: { outNames[$0] != nil })
            ?? outNames.keys.sorted().first
        guard let (inName, inDesc) = desc.inputDescriptionsByName.first,
              let outName = resolvedOutName else {
            throw NativeCoreMLError.message("CoreML model missing input/output description")
        }
        var inW = max(64, fallbackSize)
        var inH = inW
        let feed: MLFeatureValue
        if let imgConstraint = inDesc.imageConstraint {
            inW = imgConstraint.pixelsWide
            inH = imgConstraint.pixelsHigh
            guard let pb = makePixelBuffer(from: cgImage, width: inW, height: inH) else {
                throw NativeCoreMLError.message("Failed creating CVPixelBuffer input")
            }
            feed = MLFeatureValue(pixelBuffer: pb)
        } else if let maConstraint = inDesc.multiArrayConstraint {
            let sh = maConstraint.shape.map { $0.intValue }
            if sh.count == 4 && sh[2] > 0 && sh[3] > 0 {
                inH = sh[2]; inW = sh[3]
            }
            let ma = try makeImageNetMultiArray(from: cgImage, width: inW, height: inH)
            feed = MLFeatureValue(multiArray: ma)
        } else {
            throw NativeCoreMLError.message("Unsupported CoreML input type for '\(inName)'")
        }
        let provider = try MLDictionaryFeatureProvider(dictionary: [inName: feed])
        let pred = try model.prediction(from: provider)
        guard let outVal = pred.featureValue(for: outName) else {
            throw NativeCoreMLError.message("CoreML prediction missing output '\(outName)'")
        }
        return try extract2DFloatPlane(from: outVal)
    }

    static func generateMasks(
        datasetURL: URL,
        outDir: URL,
        backend: MaskBackend = .birefnet,
        coremlPath: String,
        coremlOutput: String = "logits",
        resolution: Int = 1024,
        threshold: Double = 0.5,
        dilatePx: Int = 0,
        erodePx: Int = 0,
        soft: Bool = false,
        shouldCancel: () -> Bool,
        onProgress: (Int, Int, String) -> Void
    ) throws -> URL {
        let fm = FileManager.default
        let images = discoverDatasetImages(at: datasetURL)
        if images.isEmpty {
            throw NativeCoreMLError.message("No images found in \(datasetURL.path) for foreground masking")
        }
        let maskDir = outDir.appendingPathComponent("_birefnet_masks", isDirectory: true)
        try fm.createDirectory(at: maskDir, withIntermediateDirectories: true)
        let manifestURL = maskDir.appendingPathComponent(".birefnet_cache_manifest.json")

        let modelURL: URL? = (backend == .birefnet)
            ? findCoreMLModel(
                explicit: coremlPath,
                envKey: "PLINTH_BIREFNET_COREML",
                defaultNames: ["BiRefNet.mlpackage", "BiRefNet.mlmodelc", "birefnet.mlpackage", "birefnet.mlmodelc"]
            )
            : nil
        let isVision = (modelURL == nil)
        let backendTag: String
        if let murl = modelURL {
            let canonPath = murl.standardizedFileURL.resolvingSymlinksInPath().path
            backendTag = "coreml:\(canonPath)#\(modelSignature(at: murl))"
        } else {
            backendTag = "apple_vision"
        }
        let cfgDict: [String: Any] = [
            "backend": backendTag,
            "coreml_output": isVision ? "" : coremlOutput,
            "res": isVision ? 0 : resolution,
            "threshold": threshold,
            "dilate": dilatePx,
            "erode": erodePx,
            "soft": soft,
        ]

        var prevFrames: [String: [String: Any]] = [:]
        var configMatches = false
        if let data = try? Data(contentsOf: manifestURL),
           let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
           let prevCfg = obj["config"] as? [String: Any],
           NSDictionary(dictionary: prevCfg).isEqual(to: cfgDict) {
            configMatches = true
            prevFrames = (obj["frames"] as? [String: [String: Any]]) ?? [:]
        }
        if !configMatches {
            try? fm.removeItem(at: manifestURL)
            if let en = fm.enumerator(at: maskDir, includingPropertiesForKeys: nil) {
                for case let u as URL in en where u.pathExtension.lowercased() == "png" {
                    try? fm.removeItem(at: u)
                }
            }
        }

        var loadedModel: MLModel?
        var activeComputeUnits: MLComputeUnits = .cpuAndGPU
        let biRefNetComputeOrder: [MLComputeUnits] = [.cpuAndGPU, .cpuOnly, .all]
        if let murl = modelURL {
            onProgress(0, images.count, "Loading CoreML BiRefNet (\(murl.lastPathComponent))…")
            var lastLoadErr: Error?
            for cu in biRefNetComputeOrder {
                do {
                    loadedModel = try loadCompiledModel(at: murl, computeUnits: cu)
                    activeComputeUnits = cu
                    break
                } catch {
                    lastLoadErr = error
                }
            }
            if loadedModel == nil {
                throw lastLoadErr ?? NativeCoreMLError.message("Failed loading BiRefNet CoreML model")
            }
        } else {
            onProgress(0, images.count, "Using built-in Apple Vision foreground masking…")
        }

        func runBiRefNetWithFallback(cgImage: CGImage) throws -> (data: [Float], width: Int, height: Int) {
            guard let murl = modelURL else {
                throw NativeCoreMLError.message("CoreML model URL unavailable")
            }
            let startIdx = biRefNetComputeOrder.firstIndex(of: activeComputeUnits) ?? 0
            var lastError: Error?
            for cu in biRefNetComputeOrder[startIdx...] {
                do {
                    if cu != activeComputeUnits || loadedModel == nil {
                        let cuName = (cu == .cpuOnly) ? "CPU" : ((cu == .cpuAndGPU) ? "CPU+GPU" : "All")
                        onProgress(0, images.count, "Retrying BiRefNet CoreML on \(cuName)…")
                        loadedModel = try loadCompiledModel(at: murl, computeUnits: cu)
                        activeComputeUnits = cu
                    }
                    guard let ml = loadedModel else { continue }
                    let res = try runCoreMLSingleImage(
                        model: ml,
                        cgImage: cgImage,
                        fallbackSize: resolution,
                        preferredOutputNames: CoreMLModelKind.biRefNet.preferredOutputNames
                    )
                    let isFiniteAndNonDegenerate: Bool = {
                        guard !res.data.isEmpty else { return false }
                        var lo = Float.infinity
                        var hi = -Float.infinity
                        for v in res.data {
                            if !v.isFinite { return false }
                            if v < lo { lo = v }
                            if v > hi { hi = v }
                        }
                        return (hi - lo) > 1e-4
                    }()
                    if isFiniteAndNonDegenerate {
                        return res
                    }
                    lastError = NativeCoreMLError.message("BiRefNet CoreML produced non-finite or constant output")
                } catch {
                    lastError = error
                }
            }
            throw lastError ?? NativeCoreMLError.message("BiRefNet CoreML inference failed on all compute units")
        }

        var recordedFrames: [String: [String: Any]] = [:]
        var maskMap: [String: String] = [:]
        let total = images.count
        var reused = 0
        for (idx, item) in images.enumerated() {
            if shouldCancel() {
                throw NativeCoreMLError.message("Mask generation cancelled")
            }
            let sig = fileSignature(for: item.url)
            let dst = maskDir.appendingPathComponent("\(item.relStem).png")
            if configMatches,
               let prevSig = prevFrames[item.relStem],
               NSDictionary(dictionary: prevSig).isEqual(to: sig),
               fm.fileExists(atPath: dst.path) {
                recordedFrames[item.relStem] = sig
                maskMap[item.url.standardizedFileURL.resolvingSymlinksInPath().path] = "\(item.relStem).png"
                reused += 1
                onProgress(idx + 1, total, "Masks \(idx + 1)/\(total) (cached)…")
                continue
            }

            guard let cg = loadOrientedCGImage(from: item.url) else {
                throw NativeCoreMLError.message("Failed decoding image \(item.url.lastPathComponent)")
            }
            let origW = cg.width
            let origH = cg.height
            let rawPlane: [Float]
            let pw: Int
            let ph: Int
            if loadedModel != nil {
                let res = try runBiRefNetWithFallback(cgImage: cg)
                pw = res.width; ph = res.height
                if coremlOutput == "logits" {
                    rawPlane = res.data.map { v in
                        let c = max(-60.0 as Float, min(60.0 as Float, v))
                        return 1.0 / (1.0 + exp(-c))
                    }
                } else {
                    rawPlane = res.data.map { max(0, min(1, $0.isFinite ? $0 : 0)) }
                }
            } else {
                let vres = try runVisionForegroundMask(cgImage: cg)
                if vres.data.isEmpty {
                    rawPlane = [Float](repeating: 1.0, count: origW * origH)
                    pw = origW; ph = origH
                } else {
                    rawPlane = vres.data; pw = vres.width; ph = vres.height
                }
            }
            let resized = resizeBilinear(rawPlane, srcW: pw, srcH: ph, dstW: origW, dstH: origH)
            var maskU8 = [UInt8](repeating: 0, count: origW * origH)
            let thr = Float(threshold)
            if soft {
                for i in 0..<(origW * origH) {
                    maskU8[i] = UInt8(max(0, min(255, Int(round(resized[i] * 255.0)))))
                }
            } else {
                for i in 0..<(origW * origH) {
                    maskU8[i] = (resized[i] >= thr) ? 255 : 0
                }
            }
            if dilatePx > 0 { maskU8 = morphBox(maskU8, w: origW, h: origH, radius: dilatePx, dilate: true) }
            if erodePx > 0 { maskU8 = morphBox(maskU8, w: origW, h: origH, radius: erodePx, dilate: false) }
            try saveGrayscalePNG(maskU8, width: origW, height: origH, to: dst)
            recordedFrames[item.relStem] = sig
            maskMap[item.url.standardizedFileURL.resolvingSymlinksInPath().path] = "\(item.relStem).png"
            let label = (loadedModel != nil) ? "BiRefNet CoreML" : "Vision mask"
            onProgress(idx + 1, total, "\(label) \(idx + 1)/\(total)…")
        }

        let manifest: [String: Any] = [
            "version": 1,
            "config": cfgDict,
            "frames": recordedFrames,
            "mask_map": maskMap,
        ]
        let mData = try JSONSerialization.data(withJSONObject: manifest, options: [.sortedKeys])
        try mData.write(to: manifestURL, options: .atomic)
        onProgress(total, total, reused == total ? "Reused \(total) cached masks" : "Generated \(total) masks (\(backendTag))")
        return maskDir
    }

    static func generateDA3Depths(
        datasetURL: URL,
        outDir: URL,
        coremlPath: String,
        shouldCancel: () -> Bool,
        onProgress: (Int, Int, String) -> Void
    ) throws -> URL? {
        guard let modelURL = findCoreMLModel(
            explicit: coremlPath,
            envKey: "PLINTH_DA3_COREML",
            defaultNames: ["DA3MONO.mlpackage", "DA3MONO.mlmodelc", "DA3.mlpackage", "DA3.mlmodelc", "da3.mlpackage", "da3.mlmodelc"]
        ) else {
            return nil
        }
        let fm = FileManager.default
        let images = discoverDatasetImages(at: datasetURL)
        if images.isEmpty { return nil }
        let depDir = outDir.appendingPathComponent("_da3_depths", isDirectory: true)
        try fm.createDirectory(at: depDir, withIntermediateDirectories: true)
        let manifestURL = depDir.appendingPathComponent(".da3_cache_manifest.json")
        let canonModelPath = modelURL.standardizedFileURL.resolvingSymlinksInPath().path
        let cfgDict: [String: Any] = ["backend": "coreml:\(canonModelPath)#\(modelSignature(at: modelURL))"]

        var prevFrames: [String: [String: Any]] = [:]
        var configMatches = false
        if let data = try? Data(contentsOf: manifestURL),
           let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
           let prevCfg = obj["config"] as? [String: Any],
           NSDictionary(dictionary: prevCfg).isEqual(to: cfgDict) {
            configMatches = true
            prevFrames = (obj["frames"] as? [String: [String: Any]]) ?? [:]
        }

        onProgress(0, images.count, "Loading CoreML DA3 (\(modelURL.lastPathComponent))…")
        let da3ComputeOrder = CoreMLModelKind.da3Depth.preferredComputeOrder
        var activeComputeUnits = da3ComputeOrder.first ?? .cpuAndGPU
        var loadedModel: MLModel?
        var lastLoadErr: Error?
        for cu in da3ComputeOrder {
            do {
                loadedModel = try loadCompiledModel(at: modelURL, computeUnits: cu)
                activeComputeUnits = cu
                break
            } catch {
                lastLoadErr = error
            }
        }
        guard loadedModel != nil else {
            throw lastLoadErr ?? NativeCoreMLError.message("Failed loading DA3 CoreML model")
        }

        func runDA3WithFallback(cgImage: CGImage) throws -> (data: [Float], width: Int, height: Int) {
            let startIdx = da3ComputeOrder.firstIndex(of: activeComputeUnits) ?? 0
            var lastError: Error?
            for cu in da3ComputeOrder[startIdx...] {
                do {
                    if cu != activeComputeUnits || loadedModel == nil {
                        let cuName = (cu == .cpuOnly) ? "CPU" : ((cu == .cpuAndGPU) ? "CPU+GPU" : "All")
                        onProgress(0, images.count, "Retrying DA3 CoreML on \(cuName)…")
                        loadedModel = try loadCompiledModel(at: modelURL, computeUnits: cu)
                        activeComputeUnits = cu
                    }
                    guard let ml = loadedModel else { continue }
                    let res = try runCoreMLSingleImage(
                        model: ml,
                        cgImage: cgImage,
                        fallbackSize: 504,
                        preferredOutputNames: CoreMLModelKind.da3Depth.preferredOutputNames
                    )
                    var lo = Float.infinity
                    var hi = -Float.infinity
                    var allFinite = !res.data.isEmpty
                    for v in res.data {
                        if !v.isFinite { allFinite = false; break }
                        if v < lo { lo = v }
                        if v > hi { hi = v }
                    }
                    if allFinite && (hi - lo) > 1e-4 {
                        return res
                    }
                    lastError = NativeCoreMLError.message("DA3 CoreML produced non-finite or constant depth output")
                } catch {
                    lastError = error
                }
            }
            throw lastError ?? NativeCoreMLError.message("DA3 CoreML inference failed on all compute units")
        }

        var recorded: [String: [String: Any]] = [:]
        var depthMap: [String: String] = [:]
        let total = images.count
        for (idx, item) in images.enumerated() {
            if shouldCancel() {
                throw NativeCoreMLError.message("DA3 depth generation cancelled")
            }
            let sig = fileSignature(for: item.url)
            let dst = depDir.appendingPathComponent("\(item.relStem).npy")
            if configMatches,
               let prevSig = prevFrames[item.relStem],
               NSDictionary(dictionary: prevSig).isEqual(to: sig),
               fm.fileExists(atPath: dst.path) {
                recorded[item.relStem] = sig
                depthMap[item.url.standardizedFileURL.resolvingSymlinksInPath().path] = "\(item.relStem).npy"
                onProgress(idx + 1, total, "DA3 depth \(idx + 1)/\(total) (cached)…")
                continue
            }
            guard let cg = loadOrientedCGImage(from: item.url) else {
                throw NativeCoreMLError.message("Failed decoding image \(item.url.lastPathComponent)")
            }
            let res = try runDA3WithFallback(cgImage: cg)
            let full = resizeBilinear(res.data, srcW: res.width, srcH: res.height, dstW: cg.width, dstH: cg.height)
            let positives = full.filter { $0.isFinite && $0 > 0 }.sorted()
            let p1 = positives.isEmpty ? Float(1.0) : positives[max(0, positives.count / 100)]
            let floor = max(Float(1e-4), p1 * 0.1)
            let disp: [Float] = full.map { v in
                (v.isFinite && v > 0) ? (1.0 / max(v, floor)) : 0.0
            }
            try fm.createDirectory(at: dst.deletingLastPathComponent(), withIntermediateDirectories: true)
            let data = disp.withUnsafeBytes { Data($0) }
            try IGSStudioEngine.writeNpyFloat32(data, width: UInt32(cg.width), height: UInt32(cg.height), toPath: dst.path)
            recorded[item.relStem] = sig
            depthMap[item.url.standardizedFileURL.resolvingSymlinksInPath().path] = "\(item.relStem).npy"
            onProgress(idx + 1, total, "DA3 CoreML depth \(idx + 1)/\(total)…")
        }
        let manifest: [String: Any] = [
            "version": 1,
            "config": cfgDict,
            "frames": recorded,
            "depth_map": depthMap,
        ]
        let mData = try JSONSerialization.data(withJSONObject: manifest, options: [.sortedKeys])
        try mData.write(to: manifestURL, options: .atomic)
        return depDir
    }

    // MARK: - Wave 24: Apple Vision VNFeaturePrintObservation Top-K Pair Retrieval

    struct VisionPairRetrievalResult {
        let pairs: [(String, String)]
        let minDistByName: [String: Double]
        let keyframeIndices: [Int]
    }

    static func loadThumbnailCGImage(from url: URL, maxPixel: Int = 512) -> CGImage? {
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil) else { return nil }
        let opts: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: maxPixel,
            kCGImageSourceShouldCacheImmediately: false,
        ]
        return CGImageSourceCreateThumbnailAtIndex(src, 0, opts as CFDictionary)
    }

    static func computeVisionTopKPairs(
        imageURLs: [URL],
        topK: Int = 24,
        maxKeyframes: Int = 0,
        shouldCancel: () -> Bool = { false },
        onProgress: ((Int, Int, String) -> Void)? = nil
    ) throws -> VisionPairRetrievalResult {
        let n = imageURLs.count
        guard n >= 2 else {
            return VisionPairRetrievalResult(
                pairs: [],
                minDistByName: [:],
                keyframeIndices: Array(0..<n)
            )
        }

        var observations: [VNFeaturePrintObservation?] = Array(repeating: nil, count: n)
        for (i, url) in imageURLs.enumerated() {
            if shouldCancel() {
                throw NativeCoreMLError.message("Vision pair retrieval cancelled")
            }
            if let cg = loadThumbnailCGImage(from: url, maxPixel: 512) {
                let req = VNGenerateImageFeaturePrintRequest()
                let handler = VNImageRequestHandler(cgImage: cg, orientation: .up, options: [:])
                try? handler.perform([req])
                observations[i] = req.results?.first as? VNFeaturePrintObservation
            }
            if (i + 1) % 10 == 0 || i + 1 == n {
                onProgress?(i + 1, n, "Vision embeddings \(i + 1)/\(n)…")
            }
        }

        let k = max(1, min(topK, n - 1))
        var topLists = Array(repeating: [(dist: Float, idx: Int)](), count: n)
        for i in 0..<n {
            topLists[i].reserveCapacity(k + 1)
        }

        func insertTop(_ list: inout [(dist: Float, idx: Int)], dist: Float, idx: Int) {
            if list.count == k {
                let tail = list[k - 1]
                if dist > tail.dist || (dist == tail.dist && idx >= tail.idx) {
                    return
                }
            }
            var pos = list.count
            while pos > 0 {
                let prev = list[pos - 1]
                if dist < prev.dist || (dist == prev.dist && idx < prev.idx) {
                    pos -= 1
                } else {
                    break
                }
            }
            list.insert((dist: dist, idx: idx), at: pos)
            if list.count > k {
                list.removeLast()
            }
        }

        let needFPS = (maxKeyframes > 0 && maxKeyframes < n)
        var distMat: [Float] = needFPS ? Array(repeating: Float.nan, count: n * n) : []
        if needFPS {
            for i in 0..<n { distMat[i * n + i] = 0 }
        }

        for i in 0..<n {
            if shouldCancel() {
                throw NativeCoreMLError.message("Vision pair retrieval cancelled")
            }
            guard let obsI = observations[i] else { continue }
            for j in (i + 1)..<n {
                guard let obsJ = observations[j] else { continue }
                var d: Float = 0
                if (try? obsI.computeDistance(&d, to: obsJ)) != nil && d.isFinite {
                    insertTop(&topLists[i], dist: d, idx: j)
                    insertTop(&topLists[j], dist: d, idx: i)
                    if needFPS {
                        distMat[i * n + j] = d
                        distMat[j * n + i] = d
                    }
                }
            }
        }

        var pairSet = Set<Int64>()
        var pairs: [(String, String)] = []
        var minDistByName: [String: Double] = [:]
        for i in 0..<n {
            let nameI = imageURLs[i].lastPathComponent
            if let best = topLists[i].first {
                minDistByName[nameI] = Double(best.dist)
            }
            for item in topLists[i] {
                let a = min(i, item.idx), b = max(i, item.idx)
                let key = (Int64(a) << 32) | Int64(b)
                if pairSet.insert(key).inserted {
                    pairs.append((imageURLs[a].lastPathComponent, imageURLs[b].lastPathComponent))
                }
            }
        }

        let keyframeIndices: [Int]
        if needFPS {
            let firstValid = observations.firstIndex { $0 != nil } ?? 0
            var selected = [firstValid]
            var used = Array(repeating: false, count: n)
            used[firstValid] = true
            var minDist = Array(repeating: Float(-1.0), count: n)
            for j in 0..<n where !used[j] {
                let d = distMat[firstValid * n + j]
                if d.isFinite { minDist[j] = d }
            }
            while selected.count < maxKeyframes {
                var bestIdx = -1
                var bestDist: Float = -Float.infinity
                for j in 0..<n where !used[j] {
                    if minDist[j] > bestDist {
                        bestDist = minDist[j]
                        bestIdx = j
                    }
                }
                guard bestIdx >= 0 else { break }
                used[bestIdx] = true
                selected.append(bestIdx)
                for j in 0..<n where !used[j] {
                    let d = distMat[bestIdx * n + j]
                    if d.isFinite {
                        if minDist[j] < 0 || d < minDist[j] {
                            minDist[j] = d
                        }
                    }
                }
            }
            selected.sort()
            keyframeIndices = selected
        } else {
            keyframeIndices = Array(0..<n)
        }
        return VisionPairRetrievalResult(
            pairs: pairs,
            minDistByName: minDistByName,
            keyframeIndices: keyframeIndices
        )
    }
}
