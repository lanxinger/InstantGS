import Accelerate
import CoreGraphics
import CoreML
import Foundation
import ImageIO

struct VGGTMuRoughCamera {
    let name: String
    let index: Int
    /// OpenCV column-major 4x4 camera-to-world transform (x right, y down, z forward).
    let c2wColMajor: [Double]
    let fx: Double
    let fy: Double
    let cx: Double
    let cy: Double
    let width: Int
    let height: Int
}

struct VGGTMuRoughResult {
    let cameras: [VGGTMuRoughCamera]
    /// 0-based canonicalized (a < b) closest-camera pairs.
    let pairs: [(Int, Int)]
    let scale: Double
    let elapsedSeconds: Double
    let backend: String
}

enum VGGTMuError: LocalizedError {
    case message(String)
    var errorDescription: String? {
        switch self { case .message(let m): return m }
    }
}

enum VGGTMuRunner {
    static let maxViews = 100
    static let patchesPerFrame = 192
    static let tokenDim = 384
    static let featDim = 768
    static let headDim = 64

    static var defaultBundleDirectory: URL {
        NativeCoreMLRunner.defaultModelsDirectory.appendingPathComponent("VGGTMu", isDirectory: true)
    }

    static func installedBundleURL() -> URL? {
        let fm = FileManager.default
        let dir = defaultBundleDirectory
        let required = [
            "VGGTMu_Encoder_256x192.mlpackage",
            "VGGTMu_Encoder_192x256.mlpackage",
            "VGGTMu_Trunk.mlpackage",
            "VGGTMu_RelHead.mlpackage",
            "rope_tables.json",
        ]
        for name in required {
            if !fm.fileExists(atPath: dir.appendingPathComponent(name).path) {
                return nil
            }
        }
        return dir
    }

    static var isCoreMLAvailable: Bool { installedBundleURL() != nil }

    static let localExportCommand =
        "python3 metal/scripts/export_vggtmu_coreml.py --out-dir \"$HOME/Library/Application Support/PlinthSplat/Models/VGGTMu\" --precision fp16 --max-views 100"

    static func loadModel(_ url: URL) throws -> MLModel {
        let compiled = try MLModel.compileModel(at: url)
        let cfg = MLModelConfiguration()
        cfg.computeUnits = .cpuAndGPU
        do {
            return try MLModel(contentsOf: compiled, configuration: cfg)
        } catch {
            let cpuCfg = MLModelConfiguration()
            cpuCfg.computeUnits = .cpuOnly
            return try MLModel(contentsOf: compiled, configuration: cpuCfg)
        }
    }

    // MARK: - Public CoreML Inference Entry Point

    static func predictRoughCameras(
        imageURLs: [URL],
        bundleURL: URL? = nil,
        topK: Int = 20,
        shouldCancel: (() -> Bool)? = nil,
        onStatus: ((String) -> Void)? = nil
    ) throws -> VGGTMuRoughResult {
        guard imageURLs.count >= 2 else {
            throw VGGTMuError.message("VGGT-μ requires at least 2 images.")
        }
        guard imageURLs.count <= maxViews else {
            throw VGGTMuError.message("VGGT-μ rough cameras supports up to \(maxViews) images (got \(imageURLs.count)).")
        }
        guard let dir = bundleURL ?? installedBundleURL() else {
            throw VGGTMuError.message("VGGT-μ CoreML bundle not installed at \(defaultBundleDirectory.path).")
        }

        let t0 = CFAbsoluteTimeGetCurrent()
        let n = imageURLs.count

        // Determine majority orientation (portrait 256x192 vs landscape 192x256).
        var portraitCount = 0
        var origSizes: [(Int, Int)] = []
        origSizes.reserveCapacity(n)
        for url in imageURLs {
            let sz = probeImageSize(url)
            origSizes.append(sz)
            if sz.1 >= sz.0 { portraitCount += 1 }
        }
        let isPortrait = portraitCount >= (n - portraitCount)
        let targetH = isPortrait ? 256 : 192
        let targetW = isPortrait ? 192 : 256
        let encName = isPortrait ? "VGGTMu_Encoder_256x192.mlpackage" : "VGGTMu_Encoder_192x256.mlpackage"
        let ropeKey = isPortrait ? "port" : "land"

        // Load RoPE tables.
        let ropeData = try Data(contentsOf: dir.appendingPathComponent("rope_tables.json"))
        guard let ropeRoot = try JSONSerialization.jsonObject(with: ropeData) as? [String: Any],
              let ropeObj = ropeRoot[ropeKey] as? [String: Any],
              let sinRows = ropeObj["sin"] as? [[Double]],
              let cosRows = ropeObj["cos"] as? [[Double]] else {
            throw VGGTMuError.message("Invalid rope_tables.json in VGGT-μ bundle.")
        }
        let sinArr = try MLMultiArray(shape: [patchesPerFrame, headDim] as [NSNumber], dataType: .float32)
        let cosArr = try MLMultiArray(shape: [patchesPerFrame, headDim] as [NSNumber], dataType: .float32)
        let sinPtr = sinArr.dataPointer.bindMemory(to: Float.self, capacity: patchesPerFrame * headDim)
        let cosPtr = cosArr.dataPointer.bindMemory(to: Float.self, capacity: patchesPerFrame * headDim)
        for r in 0..<min(patchesPerFrame, sinRows.count) {
            let sr = sinRows[r], cr = cosRows[r]
            for c in 0..<min(headDim, sr.count) {
                sinPtr[r * headDim + c] = Float(sr[c])
                cosPtr[r * headDim + c] = Float(cr[c])
            }
        }

        onStatus?("Loading VGGT-μ CoreML models…")
        let encModel = try loadModel(dir.appendingPathComponent(encName))
        let trunkModel = try loadModel(dir.appendingPathComponent("VGGTMu_Trunk.mlpackage"))
        let relModel = try loadModel(dir.appendingPathComponent("VGGTMu_RelHead.mlpackage"))

        // 1. Encode each image -> tokens (1, N, 192, 384)
        let allTokens = try MLMultiArray(shape: [1, n, patchesPerFrame, tokenDim] as [NSNumber], dataType: .float32)
        let dstBase = allTokens.dataPointer.bindMemory(to: Float.self, capacity: n * patchesPerFrame * tokenDim)
        let frameStride = patchesPerFrame * tokenDim
        var cropSizes = [(Int, Int)](repeating: (targetW, targetH), count: n)

        for i in 0..<n {
            if shouldCancel?() == true { throw VGGTMuError.message("VGGT-μ cancelled") }
            if i == 0 || (i + 1) % 8 == 0 || i + 1 == n {
                onStatus?("VGGT-μ encoding \(i + 1)/\(n)…")
            }
            let (imgArr, cw, ch) = try preprocessImageToCHW(url: imageURLs[i], targetW: targetW, targetH: targetH)
            cropSizes[i] = (cw, ch)
            let input = try MLDictionaryFeatureProvider(dictionary: ["image": imgArr])
            let out = try encModel.prediction(from: input)
            guard let tokOut = out.featureValue(for: "tokens")?.multiArrayValue else {
                throw VGGTMuError.message("VGGT-μ encoder missing 'tokens' output.")
            }
            copyFloatArray(tokOut, to: dstBase.advanced(by: i * frameStride), count: frameStride)
        }

        if shouldCancel?() == true { throw VGGTMuError.message("VGGT-μ cancelled") }

        // 2. Trunk (12-step looped frame + global attention + CameraHead + ScaleHead)
        onStatus?("VGGT-μ estimating rough cameras (\(n) photos)…")
        let trunkInput = try MLDictionaryFeatureProvider(dictionary: [
            "tokens": allTokens,
            "rope_sin": sinArr,
            "rope_cos": cosArr,
        ])
        let trunkOut = try trunkModel.prediction(from: trunkInput)
        guard let poseEncArr = trunkOut.featureValue(for: "pose_enc")?.multiArrayValue,
              let featArr = trunkOut.featureValue(for: "feat")?.multiArrayValue,
              let scaleArr = trunkOut.featureValue(for: "log_scale")?.multiArrayValue else {
            throw VGGTMuError.message("VGGT-μ trunk missing expected outputs.")
        }

        let poseEnc = readFloats(poseEncArr, count: n * 9)
        let feat = readFloats(featArr, count: n * featDim)
        let logScale = Double(readFloats(scaleArr, count: 1)[0])
        let scale = exp(logScale)

        // 3. RelHead on ordered pairs (i != j) in chunks <= 4096
        let totalPairs = n * (n - 1)
        var pairI = [Int](); pairI.reserveCapacity(totalPairs)
        var pairJ = [Int](); pairJ.reserveCapacity(totalPairs)
        for i in 0..<n {
            for j in 0..<n where i != j {
                pairI.append(i)
                pairJ.append(j)
            }
        }

        var relPoseT = [Double](repeating: 0, count: n * n * 3)
        var relPoseQ = [Double](repeating: 0, count: n * n * 4)
        var relInfoParams = [Double](repeating: 0, count: n * n * 21)
        var relConf = [Double](repeating: -1e9, count: n * n)
        for i in 0..<n {
            relPoseQ[(i * n + i) * 4 + 3] = 1.0
        }

        let chunkSize = 4096
        var offset = 0
        while offset < totalPairs {
            if shouldCancel?() == true { throw VGGTMuError.message("VGGT-μ cancelled") }
            let count = min(chunkSize, totalPairs - offset)
            let pfArr = try MLMultiArray(shape: [count, 2 * featDim] as [NSNumber], dataType: .float32)
            let pfPtr = pfArr.dataPointer.bindMemory(to: Float.self, capacity: count * 2 * featDim)
            for k in 0..<count {
                let ii = pairI[offset + k]
                let jj = pairJ[offset + k]
                let row = pfPtr.advanced(by: k * 2 * featDim)
                feat.withUnsafeBufferPointer { fbuf in
                    memcpy(row, fbuf.baseAddress!.advanced(by: ii * featDim), featDim * MemoryLayout<Float>.stride)
                    memcpy(row.advanced(by: featDim), fbuf.baseAddress!.advanced(by: jj * featDim), featDim * MemoryLayout<Float>.stride)
                }
            }
            let rIn = try MLDictionaryFeatureProvider(dictionary: ["pair_feats": pfArr])
            let rOut = try relModel.prediction(from: rIn)
            guard let relArr = rOut.featureValue(for: "rel_out")?.multiArrayValue else {
                throw VGGTMuError.message("VGGT-μ RelHead missing 'rel_out' output.")
            }
            let rv = readFloats(relArr, count: count * 29)
            for k in 0..<count {
                let ii = pairI[offset + k]
                let jj = pairJ[offset + k]
                let base = k * 29
                let matIdx = ii * n + jj
                relPoseT[matIdx * 3 + 0] = Double(rv[base + 0])
                relPoseT[matIdx * 3 + 1] = Double(rv[base + 1])
                relPoseT[matIdx * 3 + 2] = Double(rv[base + 2])
                relPoseQ[matIdx * 4 + 0] = Double(rv[base + 3])
                relPoseQ[matIdx * 4 + 1] = Double(rv[base + 4])
                relPoseQ[matIdx * 4 + 2] = Double(rv[base + 5])
                relPoseQ[matIdx * 4 + 3] = Double(rv[base + 6])
                for p in 0..<21 {
                    relInfoParams[matIdx * 21 + p] = Double(rv[base + 7 + p])
                }
                relConf[matIdx] = 1.0 / (1.0 + exp(-Double(rv[base + 28])))
            }
            offset += count
        }

        // 4. Anisotropic pose averaging (rotation coordinate descent + weighted LS translation)
        onStatus?("VGGT-μ solving global camera graph…")
        let (absR, absT) = solveAnisotropicPoseGraph(
            n: n, relT: relPoseT, relQ: relPoseQ, infoParams: relInfoParams, conf: relConf
        )

        // Confidence-weighted FoV (frame 0 uses poseEnc directly or column-weighted mean)
        var fovH = [Double](repeating: 0, count: n)
        var fovW = [Double](repeating: 0, count: n)
        for j in 0..<n {
            fovH[j] = max(0.05, min(2.8, Double(poseEnc[j * 9 + 7])))
            fovW[j] = max(0.05, min(2.8, Double(poseEnc[j * 9 + 8])))
        }

        var cameras: [VGGTMuRoughCamera] = []
        cameras.reserveCapacity(n)
        for i in 0..<n {
            let (ow, oh) = origSizes[i]
            let (cw, ch) = cropSizes[i]
            let fxAtRes = Double(targetW) * 0.5 / tan(fovW[i] * 0.5)
            let fyAtRes = Double(targetH) * 0.5 / tan(fovH[i] * 0.5)
            // Invert the center-crop + resize transform using cropped dimensions (not full original dimensions).
            let fx = fxAtRes * Double(cw) / Double(targetW)
            let fy = fyAtRes * Double(ch) / Double(targetH)
            let R = absR[i] // 3x3 row-major w2c
            let t = absT[i] // 3 w2c
            // c2w: R^T, c = -R^T t
            let c0 = -(R[0]*t[0] + R[3]*t[1] + R[6]*t[2])
            let c1 = -(R[1]*t[0] + R[4]*t[1] + R[7]*t[2])
            let c2 = -(R[2]*t[0] + R[5]*t[1] + R[8]*t[2])
            // Column-major 4x4: col c, row r -> R^T(r, c) = R(c, r)
            let c2w: [Double] = [
                R[0], R[1], R[2], 0,
                R[3], R[4], R[5], 0,
                R[6], R[7], R[8], 0,
                c0,   c1,   c2,   1,
            ]
            cameras.append(VGGTMuRoughCamera(
                name: imageURLs[i].lastPathComponent,
                index: i,
                c2wColMajor: c2w,
                fx: fx, fy: fy,
                cx: Double(ow) * 0.5,
                cy: Double(oh) * 0.5,
                width: ow, height: oh
            ))
        }

        let pairs = computeCameraProximityPairs(absR: absR, absT: absT, topK: topK)
        let elapsed = CFAbsoluteTimeGetCurrent() - t0
        return VGGTMuRoughResult(cameras: cameras, pairs: pairs, scale: scale, elapsedSeconds: elapsed, backend: "CoreML")
    }

    // MARK: - Camera-Proximity Pairs

    static func computeCameraProximityPairs(
        absR: [[Double]],
        absT: [[Double]],
        topK: Int = 20
    ) -> [(Int, Int)] {
        let n = absR.count
        guard n >= 2 else { return [] }
        var centers = [[Double]](repeating: [0, 0, 0], count: n)
        var fwds = [[Double]](repeating: [0, 0, 1], count: n)
        for i in 0..<n {
            let R = absR[i], t = absT[i]
            centers[i] = [
                -(R[0]*t[0] + R[3]*t[1] + R[6]*t[2]),
                -(R[1]*t[0] + R[4]*t[1] + R[7]*t[2]),
                -(R[2]*t[0] + R[5]*t[1] + R[8]*t[2]),
            ]
            let fx = R[6], fy = R[7], fz = R[8]
            let fn = max(1e-8, sqrt(fx*fx + fy*fy + fz*fz))
            fwds[i] = [fx/fn, fy/fn, fz/fn]
        }
        var dmat = [Double](repeating: 0, count: n * n)
        var posDists: [Double] = []
        posDists.reserveCapacity(n * (n - 1) / 2)
        for i in 0..<n {
            for j in (i+1)..<n {
                let dx = centers[i][0] - centers[j][0]
                let dy = centers[i][1] - centers[j][1]
                let dz = centers[i][2] - centers[j][2]
                let d = sqrt(dx*dx + dy*dy + dz*dz)
                dmat[i * n + j] = d
                dmat[j * n + i] = d
                if d > 1e-6 { posDists.append(d) }
            }
        }
        posDists.sort()
        let dScale = posDists.isEmpty ? 1.0 : max(1e-6, posDists[posDists.count / 2])
        let k = max(1, min(n - 1, topK))
        var pairSet = Set<Int64>()
        for i in 0..<n {
            var cands: [(Int, Double)] = []
            cands.reserveCapacity(n - 1)
            for j in 0..<n where j != i {
                let dot = max(-1.0, min(1.0, fwds[i][0]*fwds[j][0] + fwds[i][1]*fwds[j][1] + fwds[i][2]*fwds[j][2]))
                let ang = acos(dot)
                let cost = dmat[i * n + j] / dScale + 1.5 * ang
                cands.append((j, cost))
            }
            cands.sort { $0.1 < $1.1 }
            for idx in 0..<min(k, cands.count) {
                let j = cands[idx].0
                let a = min(i, j), b = max(i, j)
                pairSet.insert((Int64(a) << 32) | Int64(b))
            }
        }
        return pairSet.sorted().map { (Int($0 >> 32), Int($0 & 0xFFFFFFFF)) }
    }

    // MARK: - Artifact Writers

    static func writeRoughPosesJSON(_ result: VGGTMuRoughResult, to url: URL) throws {
        let cams: [[String: Any]] = result.cameras.map { c in
            [
                "name": c.name,
                "index": c.index,
                "c2w_colmajor": c.c2wColMajor,
                "fx": c.fx,
                "fy": c.fy,
                "cx": c.cx,
                "cy": c.cy,
            ]
        }
        let payload: [String: Any] = [
            "backend": "vggtmu_\(result.backend.lowercased())",
            "scale": result.scale,
            "cameras": cams,
            "pairs": result.pairs.map { [$0.0, $0.1] },
        ]
        let data = try JSONSerialization.data(withJSONObject: payload, options: [.prettyPrinted])
        try data.write(to: url, options: .atomic)
    }

    static func writePairsFile(_ result: VGGTMuRoughResult, to url: URL) throws {
        let lines = result.pairs.map { "\(result.cameras[$0.0].name) \(result.cameras[$0.1].name)" }
        try (lines.joined(separator: "\n") + "\n").write(to: url, atomically: true, encoding: .utf8)
    }

    // MARK: - Anisotropic Pose Averaging (matches davnords/VGGT-Mu solver.py)

    private static func quatToMat(_ q0: Double, _ q1: Double, _ q2: Double, _ q3: Double) -> [Double] {
        let n2 = max(1e-12, q0*q0 + q1*q1 + q2*q2 + q3*q3)
        let s = 2.0 / n2
        return [
            1 - s*(q1*q1 + q2*q2), s*(q0*q1 - q2*q3),     s*(q0*q2 + q1*q3),
            s*(q0*q1 + q2*q3),     1 - s*(q0*q0 + q2*q2), s*(q1*q2 - q0*q3),
            s*(q0*q2 - q1*q3),     s*(q1*q2 + q0*q3),     1 - s*(q0*q0 + q1*q1),
        ]
    }

    private static func mat3Mul(_ A: [Double], _ B: [Double]) -> [Double] {
        var C = [Double](repeating: 0, count: 9)
        for r in 0..<3 {
            for c in 0..<3 {
                C[r*3+c] = A[r*3+0]*B[0*3+c] + A[r*3+1]*B[1*3+c] + A[r*3+2]*B[2*3+c]
            }
        }
        return C
    }

    private static func mat3T(_ A: [Double]) -> [Double] {
        [A[0], A[3], A[6], A[1], A[4], A[7], A[2], A[5], A[8]]
    }

    private static func mat3Inv(_ M: [Double]) -> [Double] {
        let a = M[0], b = M[1], c = M[2]
        let d = M[3], e = M[4], f = M[5]
        let g = M[6], h = M[7], i = M[8]
        let A = e*i - f*h, B = -(d*i - f*g), C = d*h - e*g
        let D = -(b*i - c*h), E = a*i - c*g, F = -(a*h - b*g)
        let G = b*f - c*e, H = -(a*f - c*d), I = a*e - b*d
        let det = a*A + b*B + c*C
        if abs(det) < 1e-12 { return [1,0,0, 0,1,0, 0,0,1] }
        let invDet = 1.0 / det
        return [A*invDet, D*invDet, G*invDet, B*invDet, E*invDet, H*invDet, C*invDet, F*invDet, I*invDet]
    }

    private static func svd3x3ClosestRotation(_ M: [Double]) -> [Double] {
        // Column-major 3x3 for LAPACK dgesdd_
        var a = [M[0], M[3], M[6], M[1], M[4], M[7], M[2], M[5], M[8]]
        var m: __CLPK_integer = 3, n: __CLPK_integer = 3, lda: __CLPK_integer = 3
        var ldu: __CLPK_integer = 3, ldvt: __CLPK_integer = 3
        var s = [Double](repeating: 0, count: 3)
        var u = [Double](repeating: 0, count: 9)
        var vt = [Double](repeating: 0, count: 9)
        var work = [Double](repeating: 0, count: 256)
        var lwork: __CLPK_integer = 256
        var iwork = [__CLPK_integer](repeating: 0, count: 32)
        var info: __CLPK_integer = 0
        var jobz: Int8 = Int8(Character("A").asciiValue!)
        dgesdd_(&jobz, &m, &n, &a, &lda, &s, &u, &ldu, &vt, &ldvt, &work, &lwork, &iwork, &info)
        if info != 0 { return [1,0,0, 0,1,0, 0,0,1] }
        // Convert U, Vt back to row-major and enforce det(U*Vt) = +1
        let Ur = [u[0], u[3], u[6], u[1], u[4], u[7], u[2], u[5], u[8]]
        let Vtr = [vt[0], vt[3], vt[6], vt[1], vt[4], vt[7], vt[2], vt[5], vt[8]]
        var R = mat3Mul(Ur, Vtr)
        let det = R[0]*(R[4]*R[8]-R[5]*R[7]) - R[1]*(R[3]*R[8]-R[5]*R[6]) + R[2]*(R[3]*R[7]-R[4]*R[6])
        if det < 0 {
            var Ufix = Ur
            Ufix[2] = -Ufix[2]; Ufix[5] = -Ufix[5]; Ufix[8] = -Ufix[8]
            R = mat3Mul(Ufix, Vtr)
        }
        return R
    }

    private static func solveAnisotropicPoseGraph(
        n: Int,
        relT: [Double],
        relQ: [Double],
        infoParams: [Double],
        conf: [Double],
        confThreshold: Double = 0.9
    ) -> ([[Double]], [[Double]]) {
        // 1. Connected valid graph (threshold + Kruskal MST fallback)
        var valid = [Bool](repeating: false, count: n * n)
        for i in 0..<n {
            for j in 0..<n where i != j {
                if conf[i * n + j] > confThreshold { valid[i * n + j] = true }
            }
        }
        var parent = Array(0..<n)
        func find(_ x: Int) -> Int {
            var v = x
            while parent[v] != v { parent[v] = parent[parent[v]]; v = parent[v] }
            return v
        }
        for i in 0..<n {
            for j in (i+1)..<n where valid[i*n+j] || valid[j*n+i] {
                let ra = find(i), rb = find(j)
                if ra != rb { parent[rb] = ra }
            }
        }
        // Check connectivity; add highest-confidence bridging edges if disconnected.
        var cands: [(Int, Int, Double)] = []
        for i in 0..<n {
            for j in (i+1)..<n {
                if find(i) != find(j) {
                    cands.append((i, j, conf[i*n+j]))
                }
            }
        }
        if !cands.isEmpty {
            cands.sort { $0.2 > $1.2 }
            for (i, j, _) in cands {
                let ra = find(i), rb = find(j)
                if ra != rb {
                    parent[rb] = ra
                    valid[i*n+j] = true
                    valid[j*n+i] = true
                }
            }
        }

        // 2. Build relative rotations & marginal precisions for valid edges
        var relR = [[Double]](repeating: [1,0,0, 0,1,0, 0,0,1], count: n * n)
        var precR = [[Double]](repeating: [Double](repeating: 0, count: 9), count: n * n)
        var precT = [[Double]](repeating: [Double](repeating: 0, count: 9), count: n * n)

        // Tril indices for 6x6
        var trilIdx: [(Int, Int)] = []
        for r in 0..<6 { for c in 0...r { trilIdx.append((r, c)) } }

        for i in 0..<n {
            for j in 0..<n where valid[i*n+j] {
                let idx = i * n + j
                let R = quatToMat(relQ[idx*4+0], relQ[idx*4+1], relQ[idx*4+2], relQ[idx*4+3])
                relR[idx] = R
                // Build L (6x6)
                var L = [Double](repeating: 0, count: 36)
                for p in 0..<21 {
                    let (r, c) = trilIdx[p]
                    let v = infoParams[idx*21 + p]
                    if r == c {
                        // softplus(v) + 1e-6
                        L[r*6+c] = (v > 20 ? v : log(1.0 + exp(v))) + 1e-6
                    } else {
                        L[r*6+c] = v
                    }
                }
                // P = L * L^T
                var P = [Double](repeating: 0, count: 36)
                for r in 0..<6 {
                    for c in 0..<6 {
                        var sum = 0.0
                        for k in 0...min(r, c) { sum += L[r*6+k] * L[c*6+k] }
                        P[r*6+c] = sum
                    }
                }
                var Ptt = [Double](repeating: 0, count: 9)
                var Prr = [Double](repeating: 0, count: 9)
                var Prt = [Double](repeating: 0, count: 9)
                var Ptr = [Double](repeating: 0, count: 9)
                for r in 0..<3 {
                    for c in 0..<3 {
                        Ptt[r*3+c] = P[r*6+c] + (r == c ? 1e-6 : 0)
                        Prr[r*3+c] = P[(r+3)*6+(c+3)]
                        Prt[r*3+c] = P[(r+3)*6+c]
                        Ptr[r*3+c] = P[r*6+(c+3)]
                    }
                }
                let invPtt = mat3Inv(Ptt)
                let schur = mat3Mul(mat3Mul(Prt, invPtt), Ptr)
                var margR = [Double](repeating: 0, count: 9)
                for k in 0..<9 { margR[k] = Prr[k] - schur[k] }
                let Rt = mat3T(R)
                precR[idx] = mat3Mul(mat3Mul(R, margR), Rt)
                precT[idx] = mat3Mul(mat3Mul(R, Ptt), Rt)
            }
        }

        // 3. Rotation averaging: cost matrix blocks C[i, j] (3x3) over all accepted directed edges.
        var directedCount = 0
        for i in 0..<n {
            for j in 0..<n where i != j && valid[i*n+j] { directedCount += 1 }
        }
        let normDiv = Double(max(1, directedCount))
        var cost = [[Double]](repeating: [Double](repeating: 0, count: 9), count: n * n)
        for i in 0..<n {
            for j in 0..<n where i != j && valid[i*n+j] {
                let pr = precR[i*n+j]
                let tr = pr[0] + pr[4] + pr[8]
                var w = [Double](repeating: 0, count: 9)
                for r in 0..<3 {
                    for c in 0..<3 {
                        w[r*3+c] = ((r == c ? 0.5 * tr : 0.0) - pr[r*3+c])
                    }
                }
                let block = mat3Mul(w, relR[i*n+j])
                let bt = mat3T(block)
                for k in 0..<9 {
                    let v = 0.5 * block[k] / normDiv
                    cost[i*n+j][k] += v
                    cost[j*n+i][k] += 0.5 * bt[k] / normDiv
                }
            }
        }
        // Symmetrize properly for coordinate descent sum_j C_{kj} R_j
        // Initial rotations: identity
        var absR = [[Double]](repeating: [1,0,0, 0,1,0, 0,0,1], count: n)
        for _ in 0..<250 {
            var maxDelta = 0.0
            for k in 0..<n {
                var M = [Double](repeating: 0, count: 9)
                var hasAny = false
                for j in 0..<n where j != k && (valid[k*n+j] || valid[j*n+k]) {
                    hasAny = true
                    // Match: maximize tr(R_k^T * (R_kj^T * W_kj * R_j))
                    let cj = mat3Mul(mat3T(cost[k*n+j]), absR[j])
                    for p in 0..<9 { M[p] += cj[p] }
                }
                if !hasAny { continue }
                let Rnew = svd3x3ClosestRotation(M)
                for p in 0..<9 { maxDelta = max(maxDelta, abs(Rnew[p] - absR[k][p])) }
                absR[k] = Rnew
            }
            if maxDelta < 1e-8 { break }
        }
        // Gauge: frame 0 -> identity (R_i * R_0^T)
        let R0T = mat3T(absR[0])
        for i in 0..<n { absR[i] = mat3Mul(absR[i], R0T) }

        // 4. Weighted least-squares translation averaging: t_j - R_ij t_i = t_ij, t_0 = 0
        let dim = 3 * (n - 1)
        var absT = [[Double]](repeating: [0, 0, 0], count: n)
        if dim > 0 {
            var H = [Double](repeating: 0, count: dim * dim) // column-major for dgesv_
            var rhs = [Double](repeating: 0, count: dim)
            for i in 0..<n {
                for j in 0..<n where i != j && valid[i*n+j] {
                    let R_ij = mat3Mul(absR[j], mat3T(absR[i]))
                    let mR_ij = R_ij.map { -$0 }
                    let lamRaw = precT[i*n+j]
                    var Lam = [Double](repeating: 0, count: 9)
                    for r in 0..<3 {
                        for c in 0..<3 {
                            Lam[r*3+c] = 0.5 * (lamRaw[r*3+c] + lamRaw[c*3+r]) + (r == c ? 1e-6 : 0.0)
                        }
                    }
                    let b = [relT[(i*n+j)*3+0], relT[(i*n+j)*3+1], relT[(i*n+j)*3+2]]
                    let nodes = [i, j]
                    let Js: [[Double]] = [mR_ij, [1,0,0, 0,1,0, 0,0,1]]
                    for a in 0..<2 {
                        let na = nodes[a]
                        if na == 0 { continue }
                        let JTa = mat3T(Js[a])
                        let JTaLam = mat3Mul(JTa, Lam)
                        let ra = (na - 1) * 3
                        // rhs[na] += JTaLam * b
                        for r in 0..<3 {
                            rhs[ra + r] += JTaLam[r*3+0]*b[0] + JTaLam[r*3+1]*b[1] + JTaLam[r*3+2]*b[2]
                        }
                        for c in 0..<2 {
                            let nc = nodes[c]
                            if nc == 0 { continue }
                            let blk = mat3Mul(JTaLam, Js[c])
                            let cc = (nc - 1) * 3
                            for r in 0..<3 {
                                for q in 0..<3 {
                                    H[(cc + q) * dim + (ra + r)] += blk[r*3+q]
                                }
                            }
                        }
                    }
                }
            }
            for d in 0..<dim { H[d * dim + d] += 1e-6 }
            var nVar = __CLPK_integer(dim)
            var nrhs: __CLPK_integer = 1
            var lda = nVar
            var ldb = nVar
            var ipiv = [__CLPK_integer](repeating: 0, count: dim)
            var info: __CLPK_integer = 0
            dgesv_(&nVar, &nrhs, &H, &lda, &ipiv, &rhs, &ldb, &info)
            if info == 0 {
                for i in 1..<n {
                    let off = (i - 1) * 3
                    absT[i] = [rhs[off], rhs[off+1], rhs[off+2]]
                }
            }
        }
        return (absR, absT)
    }

    // MARK: - Image Preprocessing Helpers

    private static func probeImageSize(_ url: URL) -> (Int, Int) {
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
              let props = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [CFString: Any] else {
            return (1, 1)
        }
        let w = (props[kCGImagePropertyPixelWidth] as? NSNumber)?.intValue ?? 1
        let h = (props[kCGImagePropertyPixelHeight] as? NSNumber)?.intValue ?? 1
        return (max(1, w), max(1, h))
    }

    private static func preprocessImageToCHW(url: URL, targetW: Int, targetH: Int) throws -> (MLMultiArray, Int, Int) {
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
              let cg = CGImageSourceCreateImageAtIndex(src, 0, nil) else {
            throw VGGTMuError.message("Failed decoding image \(url.lastPathComponent)")
        }
        // Center-crop to match target aspect ratio, then resize to targetW x targetH
        let sw = cg.width, sh = cg.height
        let targetAspect = Double(targetW) / Double(targetH)
        let srcAspect = Double(sw) / Double(sh)
        let cropRect: CGRect
        if srcAspect > targetAspect {
            let cw = Double(sh) * targetAspect
            cropRect = CGRect(x: (Double(sw) - cw) * 0.5, y: 0, width: cw, height: Double(sh))
        } else {
            let ch = Double(sw) / targetAspect
            cropRect = CGRect(x: 0, y: (Double(sh) - ch) * 0.5, width: Double(sw), height: ch)
        }
        let cropped = cg.cropping(to: cropRect.integral) ?? cg

        let colorSpace = CGColorSpaceCreateDeviceRGB()
        var rgba = [UInt8](repeating: 0, count: targetW * targetH * 4)
        guard let ctx = CGContext(
            data: &rgba, width: targetW, height: targetH,
            bitsPerComponent: 8, bytesPerRow: targetW * 4,
            space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue
        ) else {
            throw VGGTMuError.message("Failed allocating CGContext for \(url.lastPathComponent)")
        }
        ctx.interpolationQuality = .medium
        ctx.draw(cropped, in: CGRect(x: 0, y: 0, width: targetW, height: targetH))

        let arr = try MLMultiArray(shape: [1, 3, targetH, targetW] as [NSNumber], dataType: .float32)
        let ptr = arr.dataPointer.bindMemory(to: Float.self, capacity: 3 * targetH * targetW)
        let plane = targetH * targetW
        let inv255: Float = 1.0 / 255.0
        for p in 0..<plane {
            ptr[0 * plane + p] = Float(rgba[p * 4 + 0]) * inv255
            ptr[1 * plane + p] = Float(rgba[p * 4 + 1]) * inv255
            ptr[2 * plane + p] = Float(rgba[p * 4 + 2]) * inv255
        }
        return (arr, cropped.width, cropped.height)
    }

    private static func copyFloatArray(_ src: MLMultiArray, to dst: UnsafeMutablePointer<Float>, count: Int) {
        if src.dataType == .float32 {
            let s = src.dataPointer.bindMemory(to: Float.self, capacity: count)
            memcpy(dst, s, count * MemoryLayout<Float>.stride)
        } else if src.dataType == .float16 {
            let s = src.dataPointer.bindMemory(to: Float16.self, capacity: count)
            for i in 0..<count { dst[i] = Float(s[i]) }
        } else {
            for i in 0..<count { dst[i] = src[i].floatValue }
        }
    }

    private static func readFloats(_ src: MLMultiArray, count: Int) -> [Float] {
        var out = [Float](repeating: 0, count: count)
        out.withUnsafeMutableBufferPointer { buf in
            copyFloatArray(src, to: buf.baseAddress!, count: count)
        }
        return out
    }
}
