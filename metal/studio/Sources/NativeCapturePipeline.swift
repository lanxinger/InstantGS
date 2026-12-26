import AVFoundation
import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers

final class NativePipelineCancelToken: @unchecked Sendable {
    private let lock = NSLock()
    private var cancelled = false
    private var activeProcess: Process?

    var isCancelled: Bool {
        lock.lock()
        defer { lock.unlock() }
        return cancelled
    }

    func setProcess(_ proc: Process?) {
        lock.lock()
        let already = cancelled
        activeProcess = proc
        lock.unlock()
        if already, let p = proc, p.isRunning {
            p.terminate()
        }
    }

    func cancel() {
        lock.lock()
        cancelled = true
        let p = activeProcess
        lock.unlock()
        if let p = p, p.isRunning {
            let pid = p.processIdentifier
            if pid > 0 { kill(pid, SIGTERM) }
            p.terminate()
        }
    }
}

struct NativePrepResult {
    let datasetDir: URL
    let depthsDir: URL?
    let depthMode: String?
    let masksDir: URL?
    let captureKind: String
    let imageCount: Int
    let registeredViews: Int
    let hasGravity: Bool
    let recommendOptPoses: Bool
    let needsPythonNeuralFallback: Bool
    let fallbackReason: String?
    var sharpnessByName: [String: Double] = [:]
    var minFeatureDistByName: [String: Double] = [:]
}

enum NativePipelineError: LocalizedError {
    case message(String)
    var errorDescription: String? {
        switch self { case .message(let m): return m }
    }
}

enum NativeCapturePipeline {
    private static let colmapSparseModels: Set<String> = ["PINHOLE", "SIMPLE_RADIAL", "RADIAL", "OPENCV"]

    static func findBundledBinary(_ name: String) -> URL? {
        let fm = FileManager.default
        var cands: [URL] = []
        if let execURL = Bundle.main.executableURL {
            cands.append(execURL.deletingLastPathComponent().appendingPathComponent(name))
        }
        let cwd = URL(fileURLWithPath: fm.currentDirectoryPath, isDirectory: true)
        cands.append(cwd.appendingPathComponent("build/\(name)"))
        return cands.first { fm.isExecutableFile(atPath: $0.path) }
    }

    static func findColmapBinary() -> URL? {
        let fm = FileManager.default
        let env = ProcessInfo.processInfo.environment
        var cands: [String] = []
        if let e = env["COLMAP_BIN"], !e.isEmpty { cands.append(e) }
        if let cm = env["COLMAP_METAL_DIR"], !cm.isEmpty {
            cands.append(cm + "/build-mac/mvs-ON/src/colmap/exe/colmap")
            cands.append(cm + "/build/src/colmap/exe/colmap")
        }
        if let bundled = findBundledBinary("colmap") { cands.append(bundled.path) }
        let home = NSHomeDirectory()
        cands.append(home + "/GIT/colmap-metal/build-mac/mvs-ON/src/colmap/exe/colmap")
        cands.append(home + "/GIT/colmap-metal/build/src/colmap/exe/colmap")
        cands.append("/opt/homebrew/bin/colmap")
        cands.append("/usr/local/bin/colmap")
        if let found = cands.first(where: { fm.isExecutableFile(atPath: $0) }) {
            return URL(fileURLWithPath: found)
        }
        if let pathEnv = env["PATH"] {
            for d in pathEnv.split(separator: ":") {
                let p = "\(d)/colmap"
                if fm.isExecutableFile(atPath: p) { return URL(fileURLWithPath: p) }
            }
        }
        return nil
    }

    static func findGlomapBinary() -> URL? {
        let fm = FileManager.default
        for p in ["/opt/homebrew/bin/glomap", "/usr/local/bin/glomap"] {
            if fm.isExecutableFile(atPath: p) { return URL(fileURLWithPath: p) }
        }
        if let pathEnv = ProcessInfo.processInfo.environment["PATH"] {
            for d in pathEnv.split(separator: ":") {
                let p = "\(d)/glomap"
                if fm.isExecutableFile(atPath: p) { return URL(fileURLWithPath: p) }
            }
        }
        return nil
    }

    private static func probeColmapCapabilities(colmap: URL) -> (isMetal: Bool, hasGlobal: Bool) {
        let proc = Process()
        proc.executableURL = colmap
        proc.arguments = ["-h"]
        let pipe = Pipe()
        proc.standardOutput = pipe
        proc.standardError = pipe
        do {
            try proc.run()
            let data = pipe.fileHandleForReading.readDataToEndOfFile()
            proc.waitUntilExit()
            let text = String(data: data, encoding: .utf8) ?? ""
            return (text.contains("with Metal"), text.contains("global_mapper"))
        } catch {
            return (false, false)
        }
    }

    @discardableResult
    static func runSubprocess(
        executable: URL,
        arguments: [String],
        cancelToken: NativePipelineCancelToken,
        onLine: ((String) -> Void)? = nil
    ) throws -> Int32 {
        if cancelToken.isCancelled {
            throw NativePipelineError.message("Cancelled")
        }
        let proc = Process()
        proc.executableURL = executable
        proc.arguments = arguments
        let pipe = Pipe()
        proc.standardOutput = pipe
        proc.standardError = pipe
        var leftover = ""
        let lineLock = NSLock()
        pipe.fileHandleForReading.readabilityHandler = { fh in
            let data = fh.availableData
            guard !data.isEmpty, let chunk = String(data: data, encoding: .utf8) else { return }
            lineLock.lock()
            leftover += chunk
            let parts = leftover.components(separatedBy: "\n")
            leftover = parts.last ?? ""
            let complete = Array(parts.dropLast())
            lineLock.unlock()
            for line in complete where !line.isEmpty {
                onLine?(line)
            }
        }
        cancelToken.setProcess(proc)
        defer {
            cancelToken.setProcess(nil)
            pipe.fileHandleForReading.readabilityHandler = nil
        }
        try proc.run()
        proc.waitUntilExit()
        lineLock.lock()
        let rem = leftover
        leftover = ""
        lineLock.unlock()
        if !rem.isEmpty { onLine?(rem) }
        return proc.terminationStatus
    }

    private static func laplacianVariance(cg: CGImage) -> Double {
        let maxSide = max(cg.width, cg.height)
        let scale = maxSide > 640 ? (640.0 / Double(maxSide)) : 1.0
        let w = max(8, Int(Double(cg.width) * scale))
        let h = max(8, Int(Double(cg.height) * scale))
        var gray = [UInt8](repeating: 0, count: w * h)
        guard let ctx = CGContext(
            data: &gray,
            width: w, height: h,
            bitsPerComponent: 8, bytesPerRow: w,
            space: CGColorSpaceCreateDeviceGray(),
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue).rawValue
        ) else { return 0 }
        ctx.interpolationQuality = .low
        ctx.draw(cg, in: CGRect(x: 0, y: 0, width: w, height: h))
        if w < 3 || h < 3 { return 0 }
        var sum = 0.0
        var sumSq = 0.0
        var count = 0.0
        for y in 1..<(h - 1) {
            let row = y * w
            for x in 1..<(w - 1) {
                let lap = 4.0 * Double(gray[row + x])
                    - Double(gray[(y - 1) * w + x])
                    - Double(gray[(y + 1) * w + x])
                    - Double(gray[row + x - 1])
                    - Double(gray[row + x + 1])
                sum += lap
                sumSq += lap * lap
                count += 1.0
            }
        }
        guard count > 0 else { return 0 }
        let mean = sum / count
        return max(0.0, sumSq / count - mean * mean)
    }

    private static func saveJPEG(_ cg: CGImage, to url: URL, quality: CGFloat = 0.95) throws {
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        guard let dest = CGImageDestinationCreateWithURL(url as CFURL, UTType.jpeg.identifier as CFString, 1, nil) else {
            throw NativePipelineError.message("Failed creating JPEG destination \(url.path)")
        }
        CGImageDestinationAddImage(dest, cg, [kCGImageDestinationLossyCompressionQuality: quality] as CFDictionary)
        if !CGImageDestinationFinalize(dest) {
            throw NativePipelineError.message("Failed writing JPEG \(url.path)")
        }
    }

    private struct ScannedVideoFrame {
        let time: CMTime
        let way: Float
        let sharpness: Float
    }

    static func selectMotionSpacedFrames(
        frames: [(time: CMTime, way: Float, sharpness: Float)],
        maxFrames: Int,
        minFrames: Int = 60
    ) -> [Int] {
        guard let totalWay = frames.last?.way, totalWay > 0 else {
            return frames.isEmpty ? [] : [0]
        }
        let spacing: Float = 0.05
        let smallestSpacing: Float = 0.015
        let hi = max(1, maxFrames)
        let lo = min(hi, minFrames)
        let count = min(hi, max(lo, Int(totalWay / spacing)), max(2, Int(totalWay / smallestSpacing)))
        let step = totalWay / Float(count)

        var chosen: [Int] = []
        var i = 0
        for k in 0...count {
            let place = Float(k) * step
            while i < frames.count && frames[i].way < place - 0.5 * step { i += 1 }
            var best: Int?
            var j = i
            while j < frames.count && frames[j].way <= place + 0.5 * step {
                if let b = best {
                    if frames[j].sharpness > frames[b].sharpness { best = j }
                } else {
                    best = j
                }
                j += 1
            }
            if best == nil && i < frames.count { best = i }
            if let b = best, (chosen.last.map { $0 < b } ?? true) {
                chosen.append(b)
            }
        }
        let filtered = chosen.filter { idx in
            var best = frames[idx].sharpness
            for dir in [-1, 1] {
                var j = idx + dir
                while frames.indices.contains(j) && abs(frames[j].way - frames[idx].way) < spacing {
                    best = max(best, frames[j].sharpness)
                    j += dir
                }
            }
            return frames[idx].sharpness > 0.5 * best
        }
        return filtered.count >= 2 ? filtered : chosen
    }

    private static func yPlaneMotionGrid(base: UnsafePointer<UInt8>, width: Int, height: Int, stride: Int, gw: Int = 64, gh: Int = 36) -> [Int32] {
        var grid = [Int32](repeating: 0, count: gw * gh)
        for gy in 0..<gh {
            let sy = min(height - 1, (gy * height) / gh)
            let row = base.advanced(by: sy * stride)
            let dst = gy * gw
            for gx in 0..<gw {
                let sx = min(width - 1, (gx * width) / gw)
                grid[dst + gx] = Int32(row[sx])
            }
        }
        return grid
    }

    private static func yPlaneLaplacianVariance(base: UnsafePointer<UInt8>, width: Int, height: Int, stride: Int) -> Float {
        guard width >= 4 && height >= 4 else { return 0 }
        let step = max(1, min(width, height) / 240)
        var sum = 0.0
        var sumSq = 0.0
        var count = 0.0
        var y = step
        while y < height - step {
            let rowC = base.advanced(by: y * stride)
            let rowU = base.advanced(by: (y - step) * stride)
            let rowD = base.advanced(by: (y + step) * stride)
            var x = step
            while x < width - step {
                let lap = 4.0 * Double(rowC[x]) - Double(rowU[x]) - Double(rowD[x]) - Double(rowC[x - step]) - Double(rowC[x + step])
                sum += lap
                sumSq += lap * lap
                count += 1.0
                x += step
            }
            y += step
        }
        guard count > 0 else { return 0 }
        let mean = sum / count
        return Float(max(0.0, sumSq / count - mean * mean))
    }

    private static func estimateGridTravel(prev: [Int32], cur: [Int32], gw: Int = 64, gh: Int = 36) -> Float {
        func sad(dx: Int, dy: Int) -> Int64 {
            var total: Int64 = 0
            var n: Int64 = 0
            let y0 = max(0, -dy), y1 = min(gh, gh - dy)
            let x0 = max(0, -dx), x1 = min(gw, gw - dx)
            for y in y0..<y1 {
                let rP = y * gw
                let rC = (y + dy) * gw
                for x in x0..<x1 {
                    total += Int64(abs(prev[rP + x] - cur[rC + x + dx]))
                    n += 1
                }
            }
            return n > 0 ? (total * 1000 / n) : Int64.max
        }
        let zeroSAD = sad(dx: 0, dy: 0)
        if zeroSAD < 1500 { return 0.0 } // nearly identical frame
        var bestDx = 0, bestDy = 0, bestSAD = zeroSAD
        // Coarse search [-6..6] x [-4..4] step 2
        for dy in stride(from: -4, through: 4, by: 2) {
            for dx in stride(from: -6, through: 6, by: 2) {
                if dx == 0 && dy == 0 { continue }
                let s = sad(dx: dx, dy: dy)
                if s < bestSAD { bestSAD = s; bestDx = dx; bestDy = dy }
            }
        }
        // Fine ±1 refinement
        let cdx = bestDx, cdy = bestDy
        for dy in (cdy - 1)...(cdy + 1) {
            for dx in (cdx - 1)...(cdx + 1) {
                guard abs(dx) <= 6 && abs(dy) <= 4 else { continue }
                let s = sad(dx: dx, dy: dy)
                if s < bestSAD { bestSAD = s; bestDx = dx; bestDy = dy }
            }
        }
        if bestDx == 0 && bestDy == 0 { return 0.0 }
        // Require at least 5% SAD reduction vs zero-shift to reject pure flicker/noise.
        if Double(bestSAD) >= Double(zeroSAD) * 0.95 { return 0.0 }
        return Float(hypot(Double(bestDx), Double(bestDy)) / Double(gw))
    }

    private static let sfmWorkMarker = ".instantgs_sfm_work"

    private static func pathsOverlap(_ a: URL, _ b: URL) -> Bool {
        let ca = a.resolvingSymlinksInPath().standardizedFileURL.pathComponents
        let cb = b.resolvingSymlinksInPath().standardizedFileURL.pathComponents
        let n = min(ca.count, cb.count)
        return n > 0 && Array(ca.prefix(n)) == Array(cb.prefix(n))
    }

    private static func validateOwnedOrEmptyDir(_ workDir: URL) throws {
        let fm = FileManager.default
        var isDir: ObjCBool = false
        guard fm.fileExists(atPath: workDir.path, isDirectory: &isDir) else { return }
        if !isDir.boolValue {
            throw NativePipelineError.message("Refusing to overwrite unowned existing path \(workDir.path). Choose a fresh output directory.")
        }
        let marker = workDir.appendingPathComponent(sfmWorkMarker)
        if fm.fileExists(atPath: marker.path) { return }
        if let items = try? fm.contentsOfDirectory(atPath: workDir.path), !items.isEmpty {
            throw NativePipelineError.message("Refusing to overwrite unowned existing directory \(workDir.path). Choose a fresh output directory.")
        }
    }

    static func extractSharpVideoFrames(
        videoURL: URL,
        outDir: URL,
        fps: Double,
        maxFrames: Int,
        cancelToken: NativePipelineCancelToken,
        onStatus: @escaping (String) -> Void,
        onLog: @escaping (String) -> Void
    ) throws -> (workDir: URL, frameCount: Int) {
        let fm = FileManager.default
        let workDir = outDir.appendingPathComponent("video_work", isDirectory: true)
        let imgDir = workDir.appendingPathComponent("images", isDirectory: true)
        if pathsOverlap(workDir, videoURL) {
            throw NativePipelineError.message("Output staging directory \(workDir.path) overlaps input video \(videoURL.path). Choose an output directory outside the input.")
        }
        if fm.fileExists(atPath: imgDir.path) { try? fm.removeItem(at: imgDir) }
        try fm.createDirectory(at: imgDir, withIntermediateDirectories: true)

        let asset = AVURLAsset(url: videoURL)
        let metaSem = DispatchSemaphore(value: 0)
        var durCM = CMTime.zero
        var videoTrack: AVAssetTrack?
        var natSize = CGSize.zero
        Task {
            durCM = (try? await asset.load(.duration)) ?? .zero
            if let t = try? await asset.loadTracks(withMediaType: .video).first {
                videoTrack = t
                natSize = (try? await t.load(.naturalSize)) ?? .zero
            }
            metaSem.signal()
        }
        metaSem.wait()
        let durSec = CMTimeGetSeconds(durCM)
        guard durSec.isFinite && durSec > 0.05 else {
            throw NativePipelineError.message("Video duration could not be read from \(videoURL.lastPathComponent)")
        }

        // Fast single-pass Y-plane motion & sharpness scan (640 px max) via AVAssetReader.
        var selectedTimes: [CMTime] = []
        var totalWay: Float = 0.0
        var scannedCount = 0
        if let track = videoTrack, natSize.width > 0, natSize.height > 0,
           let reader = try? AVAssetReader(asset: asset) {
            let scale = min(1.0, 640.0 / max(natSize.width, natSize.height))
            let rw = max(16, Int(natSize.width * scale / 2.0) * 2)
            let rh = max(16, Int(natSize.height * scale / 2.0) * 2)
            let output = AVAssetReaderTrackOutput(track: track, outputSettings: [
                kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
                kCVPixelBufferWidthKey as String: rw,
                kCVPixelBufferHeightKey as String: rh,
            ])
            if reader.canAdd(output) {
                let provider = reader.outputProvider(for: output)
                if (try? reader.start()) != nil {
                    onStatus("Scanning video motion & sharpness…")
                    var scanned: [(time: CMTime, way: Float, sharpness: Float)] = []
                    var prevGrid: [Int32]?
                    var way: Float = 0.0
                    var scanCancelled = false
                    let scanSem = DispatchSemaphore(value: 0)
                    Task {
                        defer {
                            reader.cancelReading()
                            scanSem.signal()
                        }
                        do {
                            while let sample = try await provider.next() {
                                if cancelToken.isCancelled {
                                    scanCancelled = true
                                    break
                                }
                                autoreleasepool {
                                    sample.withUnsafeSampleBuffer { sb in
                                        guard let pb = CMSampleBufferGetImageBuffer(sb) else { return }
                                        CVPixelBufferLockBaseAddress(pb, .readOnly)
                                        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
                                        guard let base = CVPixelBufferGetBaseAddressOfPlane(pb, 0) else { return }
                                        let w = CVPixelBufferGetWidthOfPlane(pb, 0)
                                        let h = CVPixelBufferGetHeightOfPlane(pb, 0)
                                        let stride = CVPixelBufferGetBytesPerRowOfPlane(pb, 0)
                                        let ptr = base.assumingMemoryBound(to: UInt8.self)
                                        let grid = yPlaneMotionGrid(base: ptr, width: w, height: h, stride: stride)
                                        let sharp = yPlaneLaplacianVariance(base: ptr, width: w, height: h, stride: stride)
                                        if let prev = prevGrid {
                                            way += estimateGridTravel(prev: prev, cur: grid)
                                        }
                                        prevGrid = grid
                                        let ts = CMSampleBufferGetPresentationTimeStamp(sb)
                                        scanned.append((time: ts, way: way, sharpness: sharp))
                                        if scanned.count % 30 == 1 {
                                            let pct = Int(min(100.0, (CMTimeGetSeconds(ts) / max(durSec, 0.01)) * 100.0))
                                            onStatus("Scanning video motion (\(pct)%)…")
                                        }
                                    }
                                }
                            }
                        } catch {
                            if cancelToken.isCancelled {
                                scanCancelled = true
                            }
                        }
                    }
                    scanSem.wait()
                    if scanCancelled {
                        throw NativePipelineError.message("Cancelled")
                    }
                    scannedCount = scanned.count
                    totalWay = way
                    if scanned.count >= 2 && totalWay >= 0.03 {
                        let idxs = selectMotionSpacedFrames(frames: scanned, maxFrames: maxFrames, minFrames: min(maxFrames, 60))
                        selectedTimes = idxs.map { scanned[$0].time }
                    }
                }
            }
        }

        let gen = AVAssetImageGenerator(asset: asset)
        gen.appliesPreferredTrackTransform = true
        gen.requestedTimeToleranceBefore = .zero
        gen.requestedTimeToleranceAfter = .zero

        var saved = 0
        if selectedTimes.count >= 2 {
            onLog(String(format: "[native] Motion-spaced video extraction: total_travel=%.2f widths, scanned=%d -> selected=%d sharp frames",
                         totalWay, scannedCount, selectedTimes.count))
            onStatus("Extracting \(selectedTimes.count) motion-spaced frames…")
            for (idx, cm) in selectedTimes.enumerated() {
                if cancelToken.isCancelled { throw NativePipelineError.message("Cancelled") }
                let sem = DispatchSemaphore(value: 0)
                var got: CGImage?
                gen.generateCGImageAsynchronously(for: cm) { cg, _, _ in
                    got = cg
                    sem.signal()
                }
                sem.wait()
                if let cg = got {
                    saved += 1
                    try saveJPEG(cg, to: imgDir.appendingPathComponent(String(format: "frame_%05d.jpg", saved)), quality: 0.95)
                }
                if saved % 10 == 0 || idx + 1 == selectedTimes.count {
                    onStatus("Extracted \(saved)/\(selectedTimes.count) motion-spaced frames…")
                }
            }
        } else {
            // Fallback for short or stationary clips: uniform time-binned sharpest frame selection.
            let targetBins = max(2, min(maxFrames, Int(ceil(durSec * max(0.25, fps)))))
            let samplesPerBin = max(1, min(3, Int(ceil((durSec * 6.0) / Double(targetBins)))))
            onStatus("Extracting \(targetBins) sharp frames via AVFoundation…")
            onLog("[native] Time-binned video extraction (travel=\(String(format: "%.3f", totalWay))): \(String(format: "%.2fs", durSec)), \(targetBins) bins × \(samplesPerBin) samples")
            for b in 0..<targetBins {
                if cancelToken.isCancelled { throw NativePipelineError.message("Cancelled") }
                let t0 = (Double(b) / Double(targetBins)) * durSec
                let t1 = (Double(b + 1) / Double(targetBins)) * durSec
                var bestCG: CGImage?
                var bestScore = -1.0
                for s in 0..<samplesPerBin {
                    let frac = (Double(s) + 0.5) / Double(samplesPerBin)
                    let t = min(max(0.0, t0 + (t1 - t0) * frac), max(0.0, durSec - 0.01))
                    let cm = CMTime(seconds: t, preferredTimescale: 600)
                    let sem = DispatchSemaphore(value: 0)
                    var got: CGImage?
                    gen.generateCGImageAsynchronously(for: cm) { cg, _, _ in
                        got = cg
                        sem.signal()
                    }
                    sem.wait()
                    if let cg = got {
                        let score = (samplesPerBin == 1) ? 1.0 : laplacianVariance(cg: cg)
                        if score > bestScore {
                            bestScore = score
                            bestCG = cg
                        }
                    }
                }
                if let cg = bestCG {
                    saved += 1
                    try saveJPEG(cg, to: imgDir.appendingPathComponent(String(format: "frame_%05d.jpg", saved)), quality: 0.95)
                }
                if saved % 10 == 0 || b + 1 == targetBins {
                    onStatus("Extracted \(saved)/\(targetBins) frames…")
                }
            }
        }
        guard saved >= 2 else {
            throw NativePipelineError.message("Video yielded fewer than 2 frames (\(saved))")
        }
        return (workDir, saved)
    }

    private static func prepareUnposedImages(
        srcDir: URL,
        outDir: URL,
        maxFrames: Int,
        blurFilter: Bool,
        cancelToken: NativePipelineCancelToken,
        onStatus: @escaping (String) -> Void,
        onLog: @escaping (String) -> Void
    ) throws -> (workDir: URL, imageCount: Int, sharpnessByName: [String: Double]) {
        let fm = FileManager.default
        let workDir = outDir.appendingPathComponent("sfm_work", isDirectory: true)

        let searchDir: URL = {
            let sub = srcDir.appendingPathComponent("images", isDirectory: true)
            var isDir: ObjCBool = false
            return (fm.fileExists(atPath: sub.path, isDirectory: &isDir) && isDir.boolValue) ? sub : srcDir
        }()
        var discovered = NativeCoreMLRunner.discoverImages(in: searchDir).map { $0.url }
        guard discovered.count >= 2 else {
            throw NativePipelineError.message("Need at least 2 images in \(srcDir.path)")
        }

        if pathsOverlap(workDir, srcDir) || pathsOverlap(workDir, searchDir) {
            throw NativePipelineError.message("Output staging directory \(workDir.path) overlaps input photos in \(srcDir.path). Choose an output directory outside the source photos.")
        }
        for u in discovered {
            if pathsOverlap(workDir, u) || pathsOverlap(workDir, u.deletingLastPathComponent()) {
                throw NativePipelineError.message("Output staging directory \(workDir.path) overlaps input photo \(u.path). Choose an output directory outside the source photos.")
            }
        }
        try validateOwnedOrEmptyDir(workDir)

        try fm.createDirectory(at: outDir, withIntermediateDirectories: true)
        let stageDir = outDir.appendingPathComponent(".sfm_work_stage_\(UUID().uuidString)", isDirectory: true)
        let imgDir = stageDir.appendingPathComponent("images", isDirectory: true)
        let depDir = stageDir.appendingPathComponent("depths", isDirectory: true)
        let metaURL = stageDir.appendingPathComponent("plinth_meta.json")
        var sharpnessByName: [String: Double] = [:]
        do {
            try fm.createDirectory(at: imgDir, withIntermediateDirectories: true)
            try Data("instantgs\n".utf8).write(to: stageDir.appendingPathComponent(sfmWorkMarker))

            if blurFilter && discovered.count >= 8 {
                onStatus("Filtering blurry photos…")
                let scored: [(URL, Double)] = discovered.map { u in
                    let score = NativeCoreMLRunner.loadOrientedCGImage(from: u).map(laplacianVariance) ?? 0
                    sharpnessByName[u.lastPathComponent] = score
                    return (u, score)
                }
                let sortedScores = scored.map { $0.1 }.sorted()
                let thr = sortedScores[max(0, Int(Double(sortedScores.count) * 0.15))]
                let kept = scored.filter { $0.1 >= thr }.map { $0.0 }
                if kept.count >= 2 {
                    onLog("[native] Blur filter dropped \(discovered.count - kept.count) outlier images")
                    discovered = kept
                }
            }
            if maxFrames > 0 && discovered.count > maxFrames {
                var sampled: [URL] = []
                for i in 0..<maxFrames {
                    let idx = Int(Double(i) * Double(discovered.count - 1) / Double(max(1, maxFrames - 1)))
                    sampled.append(discovered[idx])
                }
                discovered = sampled
            }

            if let heicTool = findBundledBinary("instantgs-heic-extract") {
                onStatus("Staging \(discovered.count) photos & extracting HEIC depth/gravity…")
                try fm.createDirectory(at: depDir, withIntermediateDirectories: true)
                var entries: [[String: Any]] = []
                for (idx, u) in discovered.enumerated() {
                    let stem = String(format: "img_%05d", idx + 1)
                    let origExt = u.pathExtension.lowercased()
                    let isHEIC = ["heic", "heif"].contains(origExt)
                    let dstExt = isHEIC ? "jpg" : (origExt.isEmpty ? "jpg" : origExt)
                    let dstName = "\(stem).\(dstExt)"
                    let dstImg = imgDir.appendingPathComponent(dstName)
                    let dstDep = depDir.appendingPathComponent("\(stem).npy")
                    if let sc = sharpnessByName[u.lastPathComponent] { sharpnessByName[dstName] = sc }
                    entries.append([
                        "src": u.path,
                        "dst_image": dstImg.path,
                        "dst_depth": dstDep.path,
                        "stem": stem,
                    ])
                }
                let manifestURL = stageDir.appendingPathComponent("_heic_manifest.json")
                let mData = try JSONSerialization.data(withJSONObject: entries, options: [])
                try mData.write(to: manifestURL)
                let rc = try runSubprocess(
                    executable: heicTool,
                    arguments: ["--batch-manifest", manifestURL.path, "--out-meta", metaURL.path, "--quality", "95"],
                    cancelToken: cancelToken,
                    onLine: onLog
                )
                try? fm.removeItem(at: manifestURL)
                if rc != 0 {
                    throw NativePipelineError.message("instantgs-heic-extract failed with status \(rc)")
                }
                if let deps = try? fm.contentsOfDirectory(at: depDir, includingPropertiesForKeys: nil),
                   deps.filter({ $0.pathExtension == "npy" }).isEmpty {
                    try? fm.removeItem(at: depDir)
                }
            } else {
                // Fallback if instantgs-heic-extract is not bundled: copy/transcode via ImageIO with unique names
                onStatus("Staging \(discovered.count) photos…")
                for (idx, u) in discovered.enumerated() {
                    if cancelToken.isCancelled { throw NativePipelineError.message("Cancelled") }
                    let stem = String(format: "img_%05d", idx + 1)
                    let ext = u.pathExtension.lowercased()
                    let dstName: String
                    if ["heic", "heif"].contains(ext), let cg = NativeCoreMLRunner.loadOrientedCGImage(from: u) {
                        dstName = "\(stem).jpg"
                        try saveJPEG(cg, to: imgDir.appendingPathComponent(dstName))
                    } else {
                        let dstExt = ext.isEmpty ? "jpg" : ext
                        dstName = "\(stem).\(dstExt)"
                        try fm.copyItem(at: u, to: imgDir.appendingPathComponent(dstName))
                    }
                    if let sc = sharpnessByName[u.lastPathComponent] { sharpnessByName[dstName] = sc }
                }
            }

            try validateOwnedOrEmptyDir(workDir)
            if fm.fileExists(atPath: workDir.path) {
                try fm.removeItem(at: workDir)
            }
            try fm.moveItem(at: stageDir, to: workDir)
            return (workDir, discovered.count, sharpnessByName)
        } catch {
            try? fm.removeItem(at: stageDir)
            throw error
        }
    }

    private static func remapPlinthAfterColmapSparse(workDir: URL, nameMapURL: URL) {
        let fm = FileManager.default
        guard let data = try? Data(contentsOf: nameMapURL),
              let nameMap = try? JSONSerialization.jsonObject(with: data) as? [String: [String: String]] else { return }

        let depDir = workDir.appendingPathComponent("depths", isDirectory: true)
        var isDir: ObjCBool = false
        if fm.fileExists(atPath: depDir.path, isDirectory: &isDir), isDir.boolValue {
            let staged = workDir.appendingPathComponent("_depths_cs_remap", isDirectory: true)
            try? fm.removeItem(at: staged)
            try? fm.createDirectory(at: staged, withIntermediateDirectories: true)
            var copied = 0
            for (pubName, info) in nameMap {
                let origStem = info["orig_stem"] ?? ""
                let pubStem = URL(fileURLWithPath: pubName).deletingPathExtension().lastPathComponent
                let src = depDir.appendingPathComponent("\(origStem).npy")
                if fm.fileExists(atPath: src.path) {
                    try? fm.copyItem(at: src, to: staged.appendingPathComponent("\(pubStem).npy"))
                    copied += 1
                }
            }
            if copied > 0 {
                let old = workDir.appendingPathComponent("_depths_pre_cs", isDirectory: true)
                try? fm.removeItem(at: old)
                try? fm.moveItem(at: depDir, to: old)
                try? fm.moveItem(at: staged, to: depDir)
                try? fm.removeItem(at: old)
            } else {
                try? fm.removeItem(at: staged)
            }
        }

        let metaURL = workDir.appendingPathComponent("plinth_meta.json")
        guard let mData = try? Data(contentsOf: metaURL),
              var pm = try? JSONSerialization.jsonObject(with: mData) as? [String: Any] else { return }
        let origByName = (pm["by_name"] as? [String: [String: Any]]) ?? [:]
        let origByStem = (pm["by_stem"] as? [String: [String: Any]]) ?? [:]
        var newByName: [String: [String: Any]] = [:]
        var newByStem: [String: [String: Any]] = [:]
        for (pubName, info) in nameMap {
            let origName = info["orig_name"] ?? ""
            let origStem = info["orig_stem"] ?? ""
            let pubStem = URL(fileURLWithPath: pubName).deletingPathExtension().lastPathComponent
            guard var entry = origByName[origName] ?? origByStem[origStem] else { continue }
            entry["image_name"] = pubName
            entry["stem"] = pubStem
            if (entry["has_depth"] as? Bool) == true,
               fm.fileExists(atPath: depDir.appendingPathComponent("\(pubStem).npy").path) {
                entry["depth_name"] = "\(pubStem).npy"
            }
            newByName[pubName] = entry
            newByStem[pubStem] = entry
        }
        pm["by_name"] = newByName
        pm["by_stem"] = newByStem
        if let outData = try? JSONSerialization.data(withJSONObject: pm, options: [.prettyPrinted, .sortedKeys]) {
            try? outData.write(to: metaURL, options: .atomic)
        }
    }

    private static func remapMasksAfterColmapSparse(workDir: URL, srcMaskDir: URL) -> URL {
        let fm = FileManager.default
        let nmURL = workDir.appendingPathComponent("_cs_name_map.json")
        guard let data = try? Data(contentsOf: nmURL),
              let nameMap = try? JSONSerialization.jsonObject(with: data) as? [String: [String: String]] else {
            return srcMaskDir
        }
        let dstMasks = workDir.appendingPathComponent("masks", isDirectory: true)
        let sameDir = srcMaskDir.standardizedFileURL.resolvingSymlinksInPath() == dstMasks.standardizedFileURL.resolvingSymlinksInPath()
        let staged = workDir.appendingPathComponent("_masks_cs_remap", isDirectory: true)
        try? fm.removeItem(at: staged)
        try? fm.createDirectory(at: staged, withIntermediateDirectories: true)

        var byStem: [String: URL] = [:]
        for item in NativeCoreMLRunner.discoverImages(in: srcMaskDir) {
            byStem[item.url.lastPathComponent.lowercased()] = item.url
            byStem[item.url.deletingPathExtension().lastPathComponent.lowercased()] = item.url
        }
        var copied = 0
        for (pubName, info) in nameMap {
            let origName = (info["orig_name"] ?? "").lowercased()
            let origStem = (info["orig_stem"] ?? "").lowercased()
            let pubStem = URL(fileURLWithPath: pubName).deletingPathExtension().lastPathComponent
            guard let mp = byStem[origName] ?? byStem[origStem] ?? byStem["\(origName).png"] else { continue }
            let dst = staged.appendingPathComponent("\(pubStem).\(mp.pathExtension)")
            if sameDir {
                try? fm.copyItem(at: mp, to: dst)
            } else {
                try? fm.createSymbolicLink(at: dst, withDestinationURL: mp)
                if !fm.fileExists(atPath: dst.path) { try? fm.copyItem(at: mp, to: dst) }
            }
            copied += 1
        }
        if copied == 0 {
            try? fm.removeItem(at: staged)
            return srcMaskDir
        }
        let old = workDir.appendingPathComponent("_masks_pre_cs", isDirectory: true)
        try? fm.removeItem(at: old)
        if fm.fileExists(atPath: dstMasks.path) { try? fm.moveItem(at: dstMasks, to: old) }
        try? fm.moveItem(at: staged, to: dstMasks)
        try? fm.removeItem(at: old)
        return dstMasks
    }

    private static func stageColmapMasks(imgDir: URL, maskDir: URL, outDir: URL, invert: Bool) throws -> URL {
        let fm = FileManager.default
        try? fm.removeItem(at: outDir)
        try fm.createDirectory(at: outDir, withIntermediateDirectories: true)
        var byStem: [String: URL] = [:]
        for item in NativeCoreMLRunner.discoverImages(in: maskDir) {
            byStem[item.url.lastPathComponent.lowercased()] = item.url
            byStem[item.url.deletingPathExtension().lastPathComponent.lowercased()] = item.url
        }
        for item in NativeCoreMLRunner.discoverImages(in: imgDir) {
            let imgURL = item.url
            guard let imgCG = NativeCoreMLRunner.loadOrientedCGImage(from: imgURL) else { continue }
            let w = imgCG.width, h = imgCG.height
            let dst = outDir.appendingPathComponent("\(imgURL.lastPathComponent).png")
            let mp = byStem[imgURL.lastPathComponent.lowercased()] ?? byStem[imgURL.deletingPathExtension().lastPathComponent.lowercased()]
            var out = [UInt8](repeating: 255, count: w * h)
            if let mp = mp, let mCG = NativeCoreMLRunner.loadOrientedCGImage(from: mp) {
                var gray = [UInt8](repeating: 0, count: w * h)
                if let ctx = CGContext(
                    data: &gray, width: w, height: h,
                    bitsPerComponent: 8, bytesPerRow: w,
                    space: CGColorSpaceCreateDeviceGray(),
                    bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue).rawValue
                ) {
                    ctx.interpolationQuality = .none
                    ctx.draw(mCG, in: CGRect(x: 0, y: 0, width: w, height: h))
                    for i in 0..<(w * h) {
                        let v = invert ? (255 - gray[i]) : gray[i]
                        out[i] = v > 127 ? 255 : 0
                    }
                }
            }
            try NativeCoreMLRunner.saveGrayscalePNG(out, width: w, height: h, to: dst)
        }
        return outDir
    }

    private static func createMaskedSfmImages(imgDir: URL, maskDir: URL, outDir: URL, invert: Bool) throws -> URL {
        let fm = FileManager.default
        try? fm.removeItem(at: outDir)
        try fm.createDirectory(at: outDir, withIntermediateDirectories: true)
        var byStem: [String: URL] = [:]
        for item in NativeCoreMLRunner.discoverImages(in: maskDir) {
            byStem[item.url.lastPathComponent.lowercased()] = item.url
            byStem[item.url.deletingPathExtension().lastPathComponent.lowercased()] = item.url
        }
        for item in NativeCoreMLRunner.discoverImages(in: imgDir) {
            let imgURL = item.url
            let dst = outDir.appendingPathComponent(imgURL.lastPathComponent)
            guard let mp = byStem[imgURL.lastPathComponent.lowercased()] ?? byStem[imgURL.deletingPathExtension().lastPathComponent.lowercased()],
                  let imgCG = NativeCoreMLRunner.loadOrientedCGImage(from: imgURL),
                  let mCG = NativeCoreMLRunner.loadOrientedCGImage(from: mp) else {
                try? fm.copyItem(at: imgURL, to: dst)
                continue
            }
            let w = imgCG.width, h = imgCG.height
            var rgba = [UInt8](repeating: 0, count: w * h * 4)
            var mask = [UInt8](repeating: 0, count: w * h)
            if let rCtx = CGContext(
                data: &rgba, width: w, height: h,
                bitsPerComponent: 8, bytesPerRow: w * 4,
                space: CGColorSpaceCreateDeviceRGB(),
                bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
            ), let mCtx = CGContext(
                data: &mask, width: w, height: h,
                bitsPerComponent: 8, bytesPerRow: w,
                space: CGColorSpaceCreateDeviceGray(),
                bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue).rawValue
            ) {
                rCtx.draw(imgCG, in: CGRect(x: 0, y: 0, width: w, height: h))
                mCtx.interpolationQuality = .none
                mCtx.draw(mCG, in: CGRect(x: 0, y: 0, width: w, height: h))
                for i in 0..<(w * h) {
                    let raw = invert ? (255 - mask[i]) : mask[i]
                    let a = Float(raw) / 255.0
                    let off = i * 4
                    rgba[off + 0] = UInt8(max(0, min(255, Int(Float(rgba[off + 0]) * a + 128.0 * (1.0 - a)))))
                    rgba[off + 1] = UInt8(max(0, min(255, Int(Float(rgba[off + 1]) * a + 128.0 * (1.0 - a)))))
                    rgba[off + 2] = UInt8(max(0, min(255, Int(Float(rgba[off + 2]) * a + 128.0 * (1.0 - a)))))
                }
                if let outCG = rCtx.makeImage() {
                    try saveJPEG(outCG, to: dst, quality: 0.95)
                    continue
                }
            }
            try? fm.copyItem(at: imgURL, to: dst)
        }
        return outDir
    }

    private static func restoreUnmaskedImages(workDir: URL, origImgDir: URL, nameMapURL: URL) {
        let fm = FileManager.default
        guard let data = try? Data(contentsOf: nameMapURL),
              let nameMap = try? JSONSerialization.jsonObject(with: data) as? [String: [String: String]] else { return }
        let pubDir = workDir.appendingPathComponent("images", isDirectory: true)
        for (pubName, info) in nameMap {
            guard let origName = info["orig_name"] else { continue }
            let src = origImgDir.appendingPathComponent(origName)
            let pub = pubDir.appendingPathComponent(pubName)
            guard fm.fileExists(atPath: src.path), fm.fileExists(atPath: pub.path),
                  let pubCG = NativeCoreMLRunner.loadOrientedCGImage(from: pub),
                  let srcCG = NativeCoreMLRunner.loadOrientedCGImage(from: src) else { continue }
            if srcCG.width == pubCG.width && srcCG.height == pubCG.height &&
                ["jpg", "jpeg"].contains(src.pathExtension.lowercased()) {
                try? fm.removeItem(at: pub)
                try? fm.copyItem(at: src, to: pub)
            } else {
                let w = pubCG.width, h = pubCG.height
                if let ctx = CGContext(
                    data: nil, width: w, height: h,
                    bitsPerComponent: 8, bytesPerRow: 0,
                    space: CGColorSpaceCreateDeviceRGB(),
                    bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
                ) {
                    ctx.interpolationQuality = .high
                    ctx.draw(srcCG, in: CGRect(x: 0, y: 0, width: w, height: h))
                    if let scaled = ctx.makeImage() {
                        try? saveJPEG(scaled, to: pub, quality: 0.95)
                    }
                }
            }
        }
    }

    private static func countRegisteredImages(sparse0: URL) -> Int {
        let bin = sparse0.appendingPathComponent("images.bin")
        if let fh = try? FileHandle(forReadingFrom: bin),
           let d = try? fh.read(upToCount: 8), d.count == 8 {
            try? fh.close()
            return Int(d.withUnsafeBytes { $0.load(as: UInt64.self) })
        }
        let txt = sparse0.appendingPathComponent("images.txt")
        if let content = try? String(contentsOf: txt, encoding: .utf8) {
            let lines = content.split(separator: "\n").filter { !$0.trimmingCharacters(in: .whitespaces).hasPrefix("#") && !$0.trimmingCharacters(in: .whitespaces).isEmpty }
            return lines.count / 2
        }
        return 0
    }

    private static func selectLargestSparseComponent(sparseDir: URL) -> Int {
        let fm = FileManager.default
        guard let entries = try? fm.contentsOfDirectory(at: sparseDir, includingPropertiesForKeys: [.isDirectoryKey]) else { return 0 }
        var bestURL: URL?
        var bestCount = 0
        for e in entries where e.lastPathComponent.allSatisfy({ $0.isNumber }) {
            let c = countRegisteredImages(sparse0: e)
            if c > bestCount { bestCount = c; bestURL = e }
        }
        guard let best = bestURL else { return 0 }
        let zero = sparseDir.appendingPathComponent("0", isDirectory: true)
        if best.lastPathComponent != "0" {
            let tmp = sparseDir.appendingPathComponent("_best_tmp", isDirectory: true)
            try? fm.removeItem(at: tmp)
            try? fm.moveItem(at: best, to: tmp)
            try? fm.removeItem(at: zero)
            try? fm.moveItem(at: tmp, to: zero)
        }
        return bestCount
    }

    private static func visionPairTopK(forImageCount count: Int) -> Int {
        guard count > 1 else { return 0 }
        return min(count - 1, min(20, max(12, count / 4)))
    }

    private static func findNeuralPosePython() -> String? {
        let fm = FileManager.default
        let cands = [
            NativeCoreMLRunner.defaultNeuralPoseVenvURL.appendingPathComponent("bin/python").path,
            "/opt/homebrew/bin/python3",
            "/usr/local/bin/python3",
        ]
        return cands.first { fm.isExecutableFile(atPath: $0) }
    }

    private static func findScript(_ name: String) -> URL? {
        let fm = FileManager.default
        var cands: [URL] = []
        if let res = Bundle.main.resourceURL {
            cands.append(res.appendingPathComponent(name))
        }
        let exeDir = URL(fileURLWithPath: CommandLine.arguments[0]).deletingLastPathComponent()
        cands.append(exeDir.appendingPathComponent("../Resources/\(name)").standardized)
        cands.append(URL(fileURLWithPath: FileManager.default.currentDirectoryPath).appendingPathComponent("metal/scripts/\(name)"))
        return cands.first { fm.isReadableFile(atPath: $0.path) }
    }

    private static func runColmapSparse(
        workDir: URL,
        cameraModel: String,
        sharedIntrinsics: Bool,
        multiLensGrouping: Bool,
        refinePP: Bool,
        poseRetry: Bool,
        matcher: String,
        minRegFrac: Double,
        sfmImagesDir: URL?,
        pairsFile: URL? = nil,
        roughPosesJSON: URL? = nil,
        cancelToken: NativePipelineCancelToken,
        onStatus: @escaping (String) -> Void,
        onLog: @escaping (String) -> Void,
        onProgress: ((String, Int, Int) -> Void)? = nil,
        onSparseSnapshot: ((URL, URL?, Bool) -> Void)? = nil
    ) throws -> (reg: Int, tag: String) {
        guard let sfmBin = findBundledBinary("instantgs-sfm-metal") else {
            throw NativePipelineError.message("instantgs-sfm-metal not found")
        }
        guard colmapSparseModels.contains(cameraModel) else {
            throw NativePipelineError.message("ColmapSparse does not support camera model '\(cameraModel)'")
        }
        let fm = FileManager.default
        let imgDir = workDir.appendingPathComponent("images", isDirectory: true)
        let csOut = workDir.appendingPathComponent("_cs_out", isDirectory: true)
        let nameMap = workDir.appendingPathComponent("_cs_name_map.json")
        try? fm.removeItem(at: csOut)
        try? fm.removeItem(at: nameMap)

        var args = [
            "--images", (sfmImagesDir ?? imgDir).path,
            "--out", csOut.path,
            "--name-map", nameMap.path,
            "--camera-model", cameraModel,
            "--shared-intrinsics", sharedIntrinsics ? "1" : "0",
            "--multi-lens", multiLensGrouping ? "1" : "0",
            "--refine-pp", refinePP ? "1" : "0",
            "--pose-retry", poseRetry ? "1" : "0",
            "--matcher", matcher,
            "--min-reg-frac", String(format: "%.3f", minRegFrac),
        ]
        let meta = workDir.appendingPathComponent("plinth_meta.json")
        if fm.fileExists(atPath: meta.path) { args += ["--plinth-meta", meta.path] }
        if let pf = pairsFile, fm.fileExists(atPath: pf.path) { args += ["--pairs-file", pf.path] }
        if let rp = roughPosesJSON, fm.fileExists(atPath: rp.path) { args += ["--rough-poses", rp.path] }

        let rc = try runSubprocess(executable: sfmBin, arguments: args, cancelToken: cancelToken) { line in
            if line.hasPrefix("SFM_PROGRESS ") {
                var stg = "", comp = "", tot = ""
                for f in line.split(separator: " ") {
                    if f.hasPrefix("stage=") { stg = String(f.dropFirst(6)) }
                    else if f.hasPrefix("completed=") { comp = String(f.dropFirst(10)) }
                    else if f.hasPrefix("total=") { tot = String(f.dropFirst(6)) }
                }
                if !stg.isEmpty && !tot.isEmpty {
                    onStatus("Metal SfM \(stg) \(comp)/\(tot)…")
                    onProgress?(stg, Int(comp) ?? 0, Int(tot) ?? 0)
                }
            } else if line.hasPrefix("SFM_SNAPSHOT ") {
                let jsonStr = String(line.dropFirst("SFM_SNAPSHOT ".count))
                if let data = jsonStr.data(using: .utf8),
                   let obj = try? JSONSerialization.jsonObject(with: data) as? [String: String],
                   let dirStr = obj["dir"], !dirStr.isEmpty {
                    let imgsStr = obj["images"] ?? ""
                    onSparseSnapshot?(URL(fileURLWithPath: dirStr), imgsStr.isEmpty ? nil : URL(fileURLWithPath: imgsStr), false)
                }
            }
            onLog(line)
        }
        guard rc == 0 else {
            try? fm.removeItem(at: csOut)
            throw NativePipelineError.message("instantgs-sfm-metal exited with status \(rc)")
        }

        let sparseDir = workDir.appendingPathComponent("sparse", isDirectory: true)
        try? fm.removeItem(at: sparseDir)
        try fm.createDirectory(at: sparseDir, withIntermediateDirectories: true)
        try fm.moveItem(at: csOut.appendingPathComponent("sparse/0"), to: sparseDir.appendingPathComponent("0"))
        let oldImgs = workDir.appendingPathComponent("_images_pre_cs", isDirectory: true)
        try? fm.removeItem(at: oldImgs)
        try fm.moveItem(at: imgDir, to: oldImgs)
        try fm.moveItem(at: csOut.appendingPathComponent("images"), to: imgDir)
        if sfmImagesDir != nil {
            restoreUnmaskedImages(workDir: workDir, origImgDir: oldImgs, nameMapURL: nameMap)
        }
        try? fm.removeItem(at: oldImgs)
        try? fm.removeItem(at: csOut)
        remapPlinthAfterColmapSparse(workDir: workDir, nameMapURL: nameMap)

        let reg = countRegisteredImages(sparse0: sparseDir.appendingPathComponent("0"))
        guard reg >= 2 else { throw NativePipelineError.message("ColmapSparse registered < 2 views (\(reg))") }
        onSparseSnapshot?(sparseDir.appendingPathComponent("0"), imgDir, false)
        return (reg, "ColmapSparse-Metal")
    }

    private static func countDistinctLensGroups(workDir: URL) -> Int {
        let metaURL = workDir.appendingPathComponent("plinth_meta.json")
        guard let data = try? Data(contentsOf: metaURL),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let byName = obj["by_name"] as? [String: [String: Any]] else {
            return 0
        }
        var keys = Set<String>()
        for (_, e) in byName {
            if let k = e["lens_group_key"] as? String, !k.isEmpty {
                keys.insert(k)
            }
        }
        return keys.count
    }

    private static func runDesktopColmap(
        colmapBin: URL,
        workDir: URL,
        nFrames: Int,
        backend: String,
        cameraModel: String,
        sharedIntrinsics: Bool,
        multiLensGrouping: Bool,
        refinePP: Bool,
        poseRetry: Bool,
        matcher: String,
        ordered: Bool,
        maskPath: URL?,
        cancelToken: NativePipelineCancelToken,
        onStatus: @escaping (String) -> Void,
        onLog: @escaping (String) -> Void,
        onProgress: ((String, Int, Int) -> Void)? = nil,
        onSparseSnapshot: ((URL, URL?, Bool) -> Void)? = nil
    ) throws -> (reg: Int, tag: String, minDistByName: [String: Double]) {
        let fm = FileManager.default
        let caps = probeColmapCapabilities(colmap: colmapBin)
        let glomap = findGlomapBinary()
        let imgDir = workDir.appendingPathComponent("images", isDirectory: true)
        let dbURL = workDir.appendingPathComponent("database.db")
        let sparseDir = workDir.appendingPathComponent("sparse", isDirectory: true)
        try? fm.removeItem(at: dbURL)
        try? fm.removeItem(at: sparseDir)
        try fm.createDirectory(at: sparseDir, withIntermediateDirectories: true)

        var useSingleCamera = sharedIntrinsics
        if sharedIntrinsics && multiLensGrouping {
            let kLenses = countDistinctLensGroups(workDir: workDir)
            if kLenses > 1 {
                useSingleCamera = false
                onLog("[native] Detected \(kLenses) distinct EXIF lenses; using per-image cameras for desktop COLMAP")
            }
        }

        onStatus("Extracting SIFT features (\(caps.isMetal ? "Metal" : "CPU"))…")
        onProgress?("extracting", 0, 1)
        var feArgs = [
            "feature_extractor",
            "--database_path", dbURL.path,
            "--image_path", imgDir.path,
            "--ImageReader.camera_model", cameraModel,
            "--ImageReader.single_camera", useSingleCamera ? "1" : "0",
        ]
        if caps.isMetal { feArgs += ["--FeatureExtraction.use_gpu", "1"] }
        if let mp = maskPath { feArgs += ["--ImageReader.mask_path", mp.path] }
        let feRC = try runSubprocess(executable: colmapBin, arguments: feArgs, cancelToken: cancelToken, onLine: onLog)
        guard feRC == 0 else { throw NativePipelineError.message("COLMAP feature_extractor failed (\(feRC))") }
        onProgress?("extracting", 1, 1)

        var minDistByName: [String: Double] = [:]
        var usedVisionPairs = false
        onProgress?("matching", 0, 1)
        let wantDesktopVision = (matcher == "vision-pairs" && nFrames >= 3) || (matcher == "auto" && !ordered && nFrames > 32)
        if wantDesktopVision {
            let urls = NativeCoreMLRunner.discoverImages(in: imgDir).map { $0.url }
            if urls.count >= 3 && (matcher == "vision-pairs" || urls.count > 32) {
                do {
                    let topK = visionPairTopK(forImageCount: urls.count)
                    onStatus("Computing Apple Vision top-\(topK) pair retrieval…")
                    let vis = try NativeCoreMLRunner.computeVisionTopKPairs(
                        imageURLs: urls, topK: topK,
                        shouldCancel: { cancelToken.isCancelled },
                        onProgress: { _, _, msg in onStatus(msg) }
                    )
                    minDistByName = vis.minDistByName
                    if !vis.pairs.isEmpty {
                        let pairsFile = workDir.appendingPathComponent("vision_pairs.txt")
                        let content = vis.pairs.map { "\($0.0) \($0.1)" }.joined(separator: "\n") + "\n"
                        try content.write(to: pairsFile, atomically: true, encoding: .utf8)
                        onLog("[native] Vision top-\(topK) retrieval generated \(vis.pairs.count) pairs (vs \(nFrames * (nFrames - 1) / 2) exhaustive)")
                        onStatus("Matching Vision-retrieved pairs (\(caps.isMetal ? "Metal" : "CPU"))…")
                        var miArgs = [
                            "matches_importer",
                            "--database_path", dbURL.path,
                            "--match_list_path", pairsFile.path,
                            "--match_type", "pairs",
                        ]
                        if caps.isMetal { miArgs += ["--FeatureMatching.use_gpu", "1", "--FeatureMatching.guided_matching", "1"] }
                        let miRC = try runSubprocess(executable: colmapBin, arguments: miArgs, cancelToken: cancelToken, onLine: onLog)
                        if miRC == 0 {
                            usedVisionPairs = true
                        } else {
                            onLog("[native] WARNING: matches_importer exited \(miRC); falling back to exhaustive_matcher")
                        }
                    }
                } catch {
                    if cancelToken.isCancelled { throw error }
                    onLog("[native] WARNING: Vision pair retrieval failed (\(error.localizedDescription)); falling back to exhaustive_matcher")
                }
            }
        }
        if !usedVisionPairs {
            let useSeq = (matcher == "sequential") || (matcher == "auto" && ordered && nFrames > 120)
            let mCmd = useSeq ? "sequential_matcher" : "exhaustive_matcher"
            onStatus("Matching features (\(caps.isMetal ? "Metal" : "CPU"))…")
            var mArgs = [mCmd, "--database_path", dbURL.path]
            if caps.isMetal { mArgs += ["--FeatureMatching.use_gpu", "1", "--FeatureMatching.guided_matching", "1"] }
            let mRC = try runSubprocess(executable: colmapBin, arguments: mArgs, cancelToken: cancelToken, onLine: onLog)
            guard mRC == 0 else { throw NativePipelineError.message("COLMAP \(mCmd) failed (\(mRC))") }
        }
        onProgress?("matching", 1, 1)

        let useGlobal = (backend == "colmap-metal" && caps.hasGlobal) || (backend == "auto" && caps.hasGlobal && glomap == nil)
        let useGlomap = !useGlobal && (backend == "glomap" || (backend == "auto" && glomap != nil))
        let tag: String
        let mapRC: Int32
        onProgress?("mapping", 0, nFrames)
        if useGlobal {
            tag = caps.isMetal ? "COLMAP-Metal-Global" : "COLMAP-Global"
            onStatus("Mapping poses (\(tag))…")
            mapRC = try runSubprocess(
                executable: colmapBin,
                arguments: ["global_mapper", "--database_path", dbURL.path, "--image_path", imgDir.path, "--output_path", sparseDir.path],
                cancelToken: cancelToken, onLine: onLog
            )
        } else if useGlomap, let g = glomap {
            tag = caps.isMetal ? "GLOMAP+MetalSIFT" : "GLOMAP"
            onStatus("Mapping poses (\(tag))…")
            mapRC = try runSubprocess(
                executable: g,
                arguments: ["mapper", "--database_path", dbURL.path, "--image_path", imgDir.path, "--output_path", sparseDir.path],
                cancelToken: cancelToken, onLine: onLog
            )
        } else {
            tag = caps.isMetal ? "COLMAP-Metal" : "COLMAP"
            onStatus("Mapping poses (\(tag))…")
            let snapDir = workDir.appendingPathComponent("_sfm_snapshots", isDirectory: true)
            try? fm.removeItem(at: snapDir)
            try? fm.createDirectory(at: snapDir, withIntermediateDirectories: true)
            var lastSeenSnap = ""
            let pollQueue = DispatchQueue(label: "com.plinth.sfm.snapshot.poll")
            let timer = DispatchSource.makeTimerSource(queue: pollQueue)
            timer.schedule(deadline: .now() + .milliseconds(400), repeating: .milliseconds(400))
            timer.setEventHandler {
                guard let subs = try? fm.contentsOfDirectory(at: snapDir, includingPropertiesForKeys: [.isDirectoryKey]) else { return }
                let ready = subs.filter { u in
                    fm.fileExists(atPath: u.appendingPathComponent("cameras.bin").path) &&
                    fm.fileExists(atPath: u.appendingPathComponent("images.bin").path) &&
                    fm.fileExists(atPath: u.appendingPathComponent("points3D.bin").path)
                }.sorted { $0.lastPathComponent < $1.lastPathComponent }
                if let newest = ready.last, newest.lastPathComponent != lastSeenSnap {
                    lastSeenSnap = newest.lastPathComponent
                    let c = countRegisteredImages(sparse0: newest)
                    if c > 0 { onProgress?("mapping", c, nFrames) }
                    onSparseSnapshot?(newest, imgDir, false)
                }
            }
            timer.resume()
            defer {
                timer.cancel()
                try? fm.removeItem(at: snapDir)
            }
            mapRC = try runSubprocess(
                executable: colmapBin,
                arguments: [
                    "mapper",
                    "--database_path", dbURL.path,
                    "--image_path", imgDir.path,
                    "--output_path", sparseDir.path,
                    "--Mapper.snapshot_path", snapDir.path,
                    "--Mapper.snapshot_images_freq", "4",
                ],
                cancelToken: cancelToken, onLine: onLog
            )
        }
        guard mapRC == 0 else { throw NativePipelineError.message("\(tag) failed (\(mapRC))") }
        let reg = selectLargestSparseComponent(sparseDir: sparseDir)
        guard reg >= 2 else { throw NativePipelineError.message("\(tag) registered < 2 views (\(reg))") }
        onProgress?("mapping", reg, nFrames)
        let sparse0 = sparseDir.appendingPathComponent("0")
        onSparseSnapshot?(sparse0, imgDir, false)

        if refinePP || poseRetry {
            if cancelToken.isCancelled { throw NativePipelineError.message("Cancelled") }
            onStatus("Refining (cx, cy) & outlier poses…")
            onProgress?("refining", 0, 1)
            if let rr = try? IGSStudioEngine.refineColmapSparse(
                atPath: workDir.path,
                refinePrincipalPoint: refinePP,
                poseRetry: poseRetry,
                shouldCancel: { cancelToken.isCancelled }
            ) {
                onLog(String(format: "[native] SfM refine: retried=%@ recovered=%@ pruned=%@ reproj=%.3f->%.3f max_pp=%.2fpx",
                             "\(rr["retried_cameras"] ?? 0)", "\(rr["recovered_cameras"] ?? 0)",
                             "\(rr["pruned_observations"] ?? 0)",
                             (rr["mean_reproj_before"] as? Double) ?? 0.0,
                             (rr["mean_reproj_after"] as? Double) ?? 0.0,
                             (rr["max_pp_shift_px"] as? Double) ?? 0.0))
                if (rr["modified"] as? Bool) == true && !cancelToken.isCancelled {
                    onSparseSnapshot?(sparse0, imgDir, false)
                }
            }
            if cancelToken.isCancelled { throw NativePipelineError.message("Cancelled") }
            onProgress?("refining", 1, 1)
        }
        return (reg, usedVisionPairs ? (tag + "+VisionPairs") : tag, minDistByName)
    }

    static func runNativePreparation(
        src: URL,
        outDir: URL,
        probeKind: String,
        isVideo: Bool,
        preprocess: PreprocessOptions,
        explicitMasksDir: String,
        invertMasks: Bool,
        cancelToken: NativePipelineCancelToken,
        onStatus: @escaping (String) -> Void,
        onLog: @escaping (String) -> Void,
        onProgress: ((String, Int, Int) -> Void)? = nil,
        onSparseSnapshot: ((URL, URL?, Bool) -> Void)? = nil
    ) throws -> NativePrepResult {
        let fm = FileManager.default
        try fm.createDirectory(at: outDir, withIntermediateDirectories: true)

        func runPostPoseMasksIfNeeded(for datasetURL: URL) throws -> URL? {
            guard preprocess.autoMaskMode != .off else { return nil }
            let trimmed = explicitMasksDir.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty && trimmed != "none" {
                return URL(fileURLWithPath: trimmed)
            }
            do {
                return try NativeCoreMLRunner.generateMasks(
                    datasetURL: datasetURL, outDir: outDir,
                    backend: preprocess.maskBackend,
                    coremlPath: preprocess.maskCoremlPath,
                    resolution: preprocess.maskRes,
                    threshold: preprocess.maskThreshold,
                    dilatePx: preprocess.maskDilatePx,
                    erodePx: preprocess.maskErodePx,
                    soft: false,
                    shouldCancel: { cancelToken.isCancelled },
                    onProgress: { _, _, msg in onStatus(msg) }
                )
            } catch {
                if cancelToken.isCancelled || preprocess.autoMaskMode == .on { throw error }
                onLog("[native] Auto-mask skipped: \(error.localizedDescription)")
                return nil
            }
        }

        // 1. ARQuickScan.json known-pose BA refinement
        if probeKind == "PlinthQuickScan" && preprocess.refineQuickScanPoses {
            let refined = outDir.appendingPathComponent("refined_quickscan", isDirectory: true)
            if src.standardizedFileURL.resolvingSymlinksInPath() == refined.standardizedFileURL.resolvingSymlinksInPath() {
                onLog("[native] Input is already refined at \(refined.path); reusing.")
                let mDir = try runPostPoseMasksIfNeeded(for: refined)
                let p = IGSStudioEngine.probeInput(atPath: refined.path)
                return NativePrepResult(
                    datasetDir: refined, depthsDir: nil, depthMode: "metric", masksDir: mDir,
                    captureKind: "PlinthQuickScan+Refined+Depth", imageCount: p.viewCount, registeredViews: p.viewCount,
                    hasGravity: true, recommendOptPoses: false, needsPythonNeuralFallback: false, fallbackReason: nil
                )
            }
            guard let sfmBin = findBundledBinary("instantgs-sfm-metal") else {
                throw NativePipelineError.message("instantgs-sfm-metal not found for ARQuickScan refinement")
            }
            let staging = outDir.appendingPathComponent(".refined_quickscan_stage_\(ProcessInfo.processInfo.processIdentifier)", isDirectory: true)
            try? fm.removeItem(at: staging)
            let rc = try runSubprocess(
                executable: sfmBin,
                arguments: ["--refine-arquickscan", src.path, "--out", staging.path],
                cancelToken: cancelToken,
                onLine: { line in
                    if line.hasPrefix("SFM_PROGRESS ") { onStatus(line) }
                    onLog(line)
                }
            )
            guard rc == 0 else {
                try? fm.removeItem(at: staging)
                throw NativePipelineError.message("ARQuickScan refinement failed (\(rc))")
            }
            try? fm.removeItem(at: refined)
            try fm.moveItem(at: staging, to: refined)
            let mDir = try runPostPoseMasksIfNeeded(for: refined)
            let p = IGSStudioEngine.probeInput(atPath: refined.path)
            return NativePrepResult(
                datasetDir: refined, depthsDir: nil, depthMode: "metric", masksDir: mDir,
                captureKind: "PlinthQuickScan+Refined+Depth", imageCount: p.viewCount, registeredViews: p.viewCount,
                hasGravity: true, recommendOptPoses: false, needsPythonNeuralFallback: false, fallbackReason: nil
            )
        }

        // 2. Stage video frames or unposed photos (+ Plinth HEIC depth/gravity extraction)
        let workDir: URL
        let nImgs: Int
        let ordered: Bool
        var sharpnessByName: [String: Double] = [:]
        var minFeatureDistByName: [String: Double] = [:]
        if isVideo {
            let res = try extractSharpVideoFrames(
                videoURL: src, outDir: outDir, fps: preprocess.videoFPS,
                maxFrames: preprocess.maxFrames, cancelToken: cancelToken,
                onStatus: onStatus, onLog: onLog
            )
            workDir = res.workDir; nImgs = res.frameCount; ordered = true
        } else {
            let res = try prepareUnposedImages(
                srcDir: src, outDir: outDir, maxFrames: preprocess.photoMaxFrames,
                blurFilter: preprocess.sfmBlurFilter, cancelToken: cancelToken,
                onStatus: onStatus, onLog: onLog
            )
            workDir = res.workDir; nImgs = res.imageCount; ordered = false
            sharpnessByName = res.sharpnessByName
        }

        // 3. Turntable mode: mask BEFORE posing (CoreML BiRefNet or built-in Apple Vision)
        var prePoseMasks: URL?
        if preprocess.turntableMode {
            let trimmed = explicitMasksDir.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty && trimmed != "none" && fm.fileExists(atPath: trimmed) {
                prePoseMasks = URL(fileURLWithPath: trimmed)
                onLog("[native] Turntable mode: reusing explicit masks from \(trimmed)")
            } else {
                prePoseMasks = try NativeCoreMLRunner.generateMasks(
                    datasetURL: workDir, outDir: outDir,
                    backend: preprocess.maskBackend,
                    coremlPath: preprocess.maskCoremlPath,
                    resolution: preprocess.maskRes,
                    threshold: preprocess.maskThreshold,
                    dilatePx: preprocess.maskDilatePx,
                    erodePx: preprocess.maskErodePx,
                    soft: false,
                    shouldCancel: { cancelToken.isCancelled },
                    onProgress: { _, _, msg in onStatus(msg) }
                )
            }
        }

        // 4. Pose estimation (ColmapSparse-Metal / desktop colmap-metal / GLOMAP / COLMAP)
        let sfmMetal = findBundledBinary("instantgs-sfm-metal")
        let colmapBin = findColmapBinary()
        let camModel = preprocess.sfmCameraModel.rawValue
        let minRequired = max(2, Int(ceil(Double(nImgs) * preprocess.minRegFrac)))
        var finalMasksDir: URL? = prePoseMasks
        var regViews = 0
        var usedTag = ""
        let ttSuffix = preprocess.turntableMode ? "+Turntable" : ""

        let maskedImgDir = workDir.appendingPathComponent("_images_masked_sfm", isDirectory: true)
        let colmapMaskDir = workDir.appendingPathComponent("_colmap_masks", isDirectory: true)
        defer {
            try? fm.removeItem(at: maskedImgDir)
            try? fm.removeItem(at: colmapMaskDir)
        }

        let candidates: [String]
        switch preprocess.poseBackend {
        case .colmapSparse:
            candidates = ["colmap-sparse"]
        case .vggtmuHybrid:
            candidates = ["vggtmu-hybrid"]
        case .colmapMetal, .glomap, .colmap:
            candidates = ["desktop"]
        case .auto:
            let csOK = (sfmMetal != nil) && colmapSparseModels.contains(camModel) && (2...256).contains(nImgs)
            let preferDesktop = (preprocess.turntableMode && colmapBin != nil) || (!ordered && nImgs > 128 && colmapBin != nil)
            var c: [String] = []
            if preferDesktop {
                if colmapBin != nil { c.append("desktop") }
                if csOK { c.append("colmap-sparse") }
            } else {
                if csOK { c.append("colmap-sparse") }
                if colmapBin != nil { c.append("desktop") }
            }
            candidates = c
        case .da3, .vggt:
            candidates = []
        }

        var lastErr: Error?
        var bestPartial = 0
        var bestPartialTag = ""
        var bestPartialMasks: URL?
        let partialBak = workDir.appendingPathComponent("_sparse_partial_bak", isDirectory: true)
        defer { try? fm.removeItem(at: partialBak) }

        for cand in candidates {
            if cancelToken.isCancelled { throw NativePipelineError.message("Cancelled") }
            do {
                if cand == "vggtmu-hybrid" {
                    let sfmDir: URL? = try prePoseMasks.map {
                        try createMaskedSfmImages(imgDir: workDir.appendingPathComponent("images"), maskDir: $0, outDir: maskedImgDir, invert: invertMasks)
                    }
                    let srcImgDir = sfmDir ?? workDir.appendingPathComponent("images")
                    let imgURLs = NativeCoreMLRunner.discoverImages(in: srcImgDir).map { $0.url }
                    let roughJSON = workDir.appendingPathComponent("_vggtmu_rough_poses.json")
                    let pairsFile = workDir.appendingPathComponent("_vggtmu_pairs.txt")
                    let kfStageDir = workDir.appendingPathComponent("_vggtmu_kf_stage", isDirectory: true)
                    let kfPairsFile = workDir.appendingPathComponent("_vggtmu_kf_pairs.txt")
                    defer {
                        try? fm.removeItem(at: roughJSON)
                        try? fm.removeItem(at: pairsFile)
                        try? fm.removeItem(at: kfStageDir)
                        try? fm.removeItem(at: kfPairsFile)
                    }
                    guard imgURLs.count <= 256 else {
                        throw NativePipelineError.message("VGGT-μ Hybrid supports up to 256 photos (got \(imgURLs.count)).")
                    }
                    let isPartial = imgURLs.count > VGGTMuRunner.maxViews
                    var targetURLs = imgURLs
                    var visionPairs: [(String, String)] = []
                    if isPartial {
                        let topK = visionPairTopK(forImageCount: imgURLs.count)
                        onStatus("Selecting \(VGGTMuRunner.maxViews) keyframes & Vision top-\(topK) pairs…")
                        let vis = try NativeCoreMLRunner.computeVisionTopKPairs(
                            imageURLs: imgURLs, topK: topK,
                            maxKeyframes: VGGTMuRunner.maxViews,
                            shouldCancel: { cancelToken.isCancelled },
                            onProgress: { _, _, msg in onStatus(msg) }
                        )
                        if !vis.minDistByName.isEmpty { minFeatureDistByName = vis.minDistByName }
                        visionPairs = vis.pairs
                        targetURLs = vis.keyframeIndices.map { imgURLs[$0] }
                        onLog("[native] VGGT-μ partial mode: \(targetURLs.count) FPS keyframes out of \(imgURLs.count) photos (\(visionPairs.count) Vision pairs)")
                    }

                    var rawPairs: [(String, String)] = []
                    if VGGTMuRunner.isCoreMLAvailable {
                        onLog("[native] Running zero-Python VGGT-μ CoreML rough cameras (\(targetURLs.count) \(isPartial ? "keyframes" : "photos"))…")
                        let rough = try VGGTMuRunner.predictRoughCameras(
                            imageURLs: targetURLs,
                            topK: min(20, max(2, targetURLs.count - 1)),
                            shouldCancel: { cancelToken.isCancelled },
                            onStatus: onStatus
                        )
                        try VGGTMuRunner.writeRoughPosesJSON(rough, to: roughJSON)
                        rawPairs = rough.pairs.map { (rough.cameras[$0.0].name, rough.cameras[$0.1].name) }
                        onLog("[native] VGGT-μ CoreML finished in \(String(format: "%.2f", rough.elapsedSeconds))s (\(rawPairs.count) proximity pairs)")
                    } else if let py = findNeuralPosePython(), let script = findScript("neural_pose.py") {
                        let pyImgDir: URL
                        if isPartial {
                            try? fm.removeItem(at: kfStageDir)
                            try fm.createDirectory(at: kfStageDir, withIntermediateDirectories: true)
                            for kf in targetURLs {
                                let dst = kfStageDir.appendingPathComponent(kf.lastPathComponent)
                                try? fm.createSymbolicLink(at: dst, withDestinationURL: kf)
                                if !fm.fileExists(atPath: dst.path) { try fm.copyItem(at: kf, to: dst) }
                            }
                            pyImgDir = kfStageDir
                        } else {
                            pyImgDir = srcImgDir
                        }
                        onStatus("Running VGGT-μ rough cameras (Python MPS)…")
                        onLog("[native] VGGT-μ CoreML bundle not found; using Python MPS fallback (\(targetURLs.count) images)")
                        let pyRC = try runSubprocess(
                            executable: URL(fileURLWithPath: py),
                            arguments: [script.path, workDir.path, "-o", roughJSON.path, "--backend", "vggtmu",
                                        "--images-dir", pyImgDir.path,
                                        "--top-k", String(min(20, max(2, targetURLs.count - 1))),
                                        "--pairs-out", kfPairsFile.path],
                            cancelToken: cancelToken,
                            onLine: onLog
                        )
                        guard pyRC == 0, fm.fileExists(atPath: roughJSON.path) else {
                            throw NativePipelineError.message("VGGT-μ Python MPS exited with status \(pyRC)")
                        }
                        if let pfText = try? String(contentsOf: kfPairsFile, encoding: .utf8) {
                            for line in pfText.split(separator: "\n") {
                                let cols = line.split(whereSeparator: { $0.isWhitespace })
                                if cols.count >= 2 && !cols[0].hasPrefix("#") {
                                    rawPairs.append((String(cols[0]), String(cols[1])))
                                }
                            }
                        }
                    } else {
                        throw NativePipelineError.message("VGGT-μ requires the CoreML bundle in Models/VGGTMu (see Models & Add-ons) or the optional Python vggtmu environment.")
                    }

                    // Merge keyframe proximity pairs with Vision retrieval pairs (deduped, capped at 8192).
                    var indexByName: [String: Int] = [:]
                    for (idx, u) in imgURLs.enumerated() {
                        indexByName[u.lastPathComponent] = idx
                    }
                    var seenPairs = Set<Int64>()
                    var combinedPairs: [String] = []
                    combinedPairs.reserveCapacity(min(8192, rawPairs.count + visionPairs.count))
                    func appendPair(_ a: String, _ b: String) {
                        guard combinedPairs.count < 8192,
                              let ia = indexByName[a], let ib = indexByName[b], ia != ib else { return }
                        let lo = min(ia, ib), hi = max(ia, ib)
                        let key = (Int64(lo) << 32) | Int64(hi)
                        if seenPairs.insert(key).inserted {
                            combinedPairs.append("\(imgURLs[lo].lastPathComponent) \(imgURLs[hi].lastPathComponent)")
                        }
                    }
                    for p in rawPairs { appendPair(p.0, p.1) }
                    for p in visionPairs { appendPair(p.0, p.1) }
                    let effectivePairsFile: URL?
                    if !combinedPairs.isEmpty {
                        try (combinedPairs.joined(separator: "\n") + "\n").write(to: pairsFile, atomically: true, encoding: .utf8)
                        effectivePairsFile = pairsFile
                    } else {
                        effectivePairsFile = nil
                    }
                    onLog("[native] VGGT-μ combined pairs: \(combinedPairs.count) (proximity=\(rawPairs.count), vision=\(visionPairs.count))")

                    let res = try runColmapSparse(
                        workDir: workDir, cameraModel: camModel,
                        sharedIntrinsics: preprocess.sfmSharedIntrinsics,
                        multiLensGrouping: preprocess.sfmMultiLensGrouping,
                        refinePP: preprocess.sfmRefinePrincipalPoint,
                        poseRetry: preprocess.sfmPoseRetry,
                        matcher: preprocess.sfmMatcher.rawValue,
                        minRegFrac: preprocess.minRegFrac,
                        sfmImagesDir: sfmDir,
                        pairsFile: effectivePairsFile,
                        roughPosesJSON: roughJSON,
                        cancelToken: cancelToken, onStatus: onStatus, onLog: onLog,
                        onProgress: onProgress, onSparseSnapshot: onSparseSnapshot
                    )
                    let remapped = prePoseMasks.map { remapMasksAfterColmapSparse(workDir: workDir, srcMaskDir: $0) }
                    regViews = res.reg
                    usedTag = isPartial ? "VGGTmu(\(targetURLs.count))+ColmapSparse" : "VGGTmu+ColmapSparse"
                    finalMasksDir = remapped
                    break
                } else if cand == "colmap-sparse" {
                    let sfmDir: URL? = try prePoseMasks.map {
                        try createMaskedSfmImages(imgDir: workDir.appendingPathComponent("images"), maskDir: $0, outDir: maskedImgDir, invert: invertMasks)
                    }
                    var visionPairsURL: URL? = nil
                    let wantVisionPairs = (preprocess.sfmMatcher == .visionPairs) ||
                        (preprocess.sfmMatcher == .auto && !ordered && nImgs > 32)
                    if wantVisionPairs && nImgs >= 3 {
                        let urls = NativeCoreMLRunner.discoverImages(in: sfmDir ?? workDir.appendingPathComponent("images")).map { $0.url }
                        if urls.count >= 3 {
                            do {
                                let topK = visionPairTopK(forImageCount: urls.count)
                                onStatus("Computing Apple Vision top-\(topK) pair retrieval…")
                                let vis = try NativeCoreMLRunner.computeVisionTopKPairs(
                                    imageURLs: urls, topK: topK,
                                    shouldCancel: { cancelToken.isCancelled },
                                    onProgress: { _, _, msg in onStatus(msg) }
                                )
                                if !vis.minDistByName.isEmpty { minFeatureDistByName = vis.minDistByName }
                                if !vis.pairs.isEmpty {
                                    let pf = workDir.appendingPathComponent("_vision_pairs.txt")
                                    let content = vis.pairs.map { "\($0.0) \($0.1)" }.joined(separator: "\n") + "\n"
                                    try content.write(to: pf, atomically: true, encoding: .utf8)
                                    visionPairsURL = pf
                                    onLog("[native] Vision top-\(topK) retrieval generated \(vis.pairs.count) pairs for built-in Metal SfM")
                                }
                            } catch {
                                if cancelToken.isCancelled { throw error }
                                onLog("[native] WARNING: Vision pair retrieval failed (\(error.localizedDescription)); using default pair schedule")
                            }
                        }
                    }
                    defer { if let pf = visionPairsURL { try? fm.removeItem(at: pf) } }
                    let res = try runColmapSparse(
                        workDir: workDir, cameraModel: camModel,
                        sharedIntrinsics: preprocess.sfmSharedIntrinsics,
                        multiLensGrouping: preprocess.sfmMultiLensGrouping,
                        refinePP: preprocess.sfmRefinePrincipalPoint,
                        poseRetry: preprocess.sfmPoseRetry,
                        matcher: preprocess.sfmMatcher.rawValue,
                        minRegFrac: preprocess.minRegFrac,
                        sfmImagesDir: sfmDir,
                        pairsFile: visionPairsURL,
                        cancelToken: cancelToken, onStatus: onStatus, onLog: onLog,
                        onProgress: onProgress, onSparseSnapshot: onSparseSnapshot
                    )
                    let remapped = prePoseMasks.map { remapMasksAfterColmapSparse(workDir: workDir, srcMaskDir: $0) }
                    if res.reg >= minRequired || preprocess.poseBackend == .colmapSparse {
                        regViews = res.reg
                        usedTag = (visionPairsURL != nil) ? "ColmapSparse-Metal+VisionPairs" : res.tag
                        finalMasksDir = remapped
                        break
                    }
                    if res.reg > bestPartial {
                        bestPartial = res.reg; bestPartialTag = res.tag; bestPartialMasks = remapped
                    }
                    lastErr = NativePipelineError.message("\(res.tag) registered \(res.reg)/\(nImgs) views (< \(minRequired))")
                } else {
                    guard let cm = colmapBin else {
                        throw NativePipelineError.message("COLMAP / colmap-metal binary not found")
                    }
                    let mPath: URL? = try prePoseMasks.map {
                        try stageColmapMasks(imgDir: workDir.appendingPathComponent("images"), maskDir: $0, outDir: colmapMaskDir, invert: invertMasks)
                    }
                    let res = try runDesktopColmap(
                        colmapBin: cm, workDir: workDir, nFrames: nImgs,
                        backend: preprocess.poseBackend.rawValue,
                        cameraModel: camModel,
                        sharedIntrinsics: preprocess.sfmSharedIntrinsics,
                        multiLensGrouping: preprocess.sfmMultiLensGrouping,
                        refinePP: preprocess.sfmRefinePrincipalPoint,
                        poseRetry: preprocess.sfmPoseRetry,
                        matcher: preprocess.sfmMatcher.rawValue,
                        ordered: ordered, maskPath: mPath,
                        cancelToken: cancelToken, onStatus: onStatus, onLog: onLog,
                        onProgress: onProgress, onSparseSnapshot: onSparseSnapshot
                    )
                    if !res.minDistByName.isEmpty { minFeatureDistByName = res.minDistByName }
                    if res.reg >= minRequired || preprocess.poseBackend != .auto {
                        regViews = res.reg; usedTag = res.tag; finalMasksDir = prePoseMasks; break
                    }
                    if res.reg > bestPartial {
                        bestPartial = res.reg; bestPartialTag = res.tag; bestPartialMasks = prePoseMasks
                    }
                    lastErr = NativePipelineError.message("\(res.tag) registered \(res.reg)/\(nImgs) views (< \(minRequired))")
                }
            } catch {
                if cancelToken.isCancelled { throw error }
                lastErr = error
                onLog("[native] SfM candidate '\(cand)' failed: \(error.localizedDescription)")
            }
        }

        if regViews == 0 {
            if preprocess.poseBackend == .auto && nImgs <= 64 {
                onLog("[native] SfM did not reach \(minRequired)/\(nImgs) views; requesting neural pose fallback if Python is installed.")
                return NativePrepResult(
                    datasetDir: workDir, depthsDir: nil, depthMode: nil, masksDir: prePoseMasks,
                    captureKind: "", imageCount: nImgs, registeredViews: bestPartial,
                    hasGravity: false, recommendOptPoses: true,
                    needsPythonNeuralFallback: true, fallbackReason: lastErr?.localizedDescription
                )
            }
            if bestPartial >= 2 {
                regViews = bestPartial; usedTag = bestPartialTag; finalMasksDir = bestPartialMasks
                onLog("[native] WARNING: Keeping partial SfM \(usedTag) (\(regViews)/\(nImgs) views)")
            } else {
                throw lastErr ?? NativePipelineError.message("No pose backend succeeded for \(nImgs) images.")
            }
        }

        // 5. Native C++ Plinth gravity leveling & metric LiDAR scale alignment
        var kind = (isVideo ? "Video+" : "UnposedImages+") + usedTag + ttSuffix
        var depthsDir: URL?
        var depthMode: String?
        var hasGravity = false
        let plinthMeta = workDir.appendingPathComponent("plinth_meta.json")
        if fm.fileExists(atPath: plinthMeta.path) {
            onStatus("Aligning Plinth gravity & LiDAR scale…")
            if let aligned = try? IGSStudioEngine.alignColmap(atPath: workDir.path, plinthMetaPath: plinthMeta.path) {
                let hasDep = (aligned["has_depths"] as? Bool) ?? false
                let dm = (aligned["depth_mode"] as? String) ?? ""
                hasGravity = (aligned["has_gravity"] as? Bool) ?? false
                if hasDep {
                    depthsDir = workDir.appendingPathComponent("depths", isDirectory: true)
                    depthMode = dm.isEmpty ? "pearson" : dm
                    kind += (dm == "metric") ? "+Depth" : ((dm == "pearson_disp") ? "+RelDisparity" : "+UnalignedDepth")
                }
                if hasGravity { kind += "+Gravity" }
                if let sc = aligned["scale"] as? Double, (aligned["metric_aligned"] as? Bool) == true {
                    onLog(String(format: "[native] Plinth metric scale aligned (scale=%.4f)", sc))
                }
                onSparseSnapshot?(workDir.appendingPathComponent("sparse/0"), workDir.appendingPathComponent("images"), true)
            }
        }

        // 6. Optional CoreML DA3 monocular depth when no sensor depth is present
        if depthsDir == nil && preprocess.monoDepthMode != .off {
            if let da3Dir = try NativeCoreMLRunner.generateDA3Depths(
                datasetURL: workDir, outDir: outDir, coremlPath: preprocess.coremlPath,
                shouldCancel: { cancelToken.isCancelled },
                onProgress: { _, _, msg in onStatus(msg) }
            ) {
                depthsDir = da3Dir
                depthMode = "pearson_disp"
                kind += "+DA3Depth"
            }
        }

        // 7. Post-pose masking (if autoMask != .off and not already masked by turntable)
        if finalMasksDir == nil {
            finalMasksDir = try runPostPoseMasksIfNeeded(for: workDir)
        }

        // Persist _prepared_dataset.json for consistency with CLI runs
        let prepObj: [String: Any] = [
            "dataset_dir": workDir.path,
            "depths_dir": depthsDir?.path as Any,
            "depth_mode": depthMode as Any,
            "masks_dir": finalMasksDir?.path as Any,
            "capture_kind": kind,
            "image_count": nImgs,
            "registered_views": regViews,
            "recommend_opt_poses": false,
            "has_gravity": hasGravity,
        ]
        if let pd = try? JSONSerialization.data(withJSONObject: prepObj, options: [.sortedKeys]) {
            try? pd.write(to: outDir.appendingPathComponent("_prepared_dataset.json"), options: .atomic)
        }

        return NativePrepResult(
            datasetDir: workDir, depthsDir: depthsDir, depthMode: depthMode, masksDir: finalMasksDir,
            captureKind: kind, imageCount: nImgs, registeredViews: regViews,
            hasGravity: hasGravity, recommendOptPoses: false,
            needsPythonNeuralFallback: false, fallbackReason: nil,
            sharpnessByName: sharpnessByName,
            minFeatureDistByName: minFeatureDistByName
        )
    }
}
