import AppKit
import Combine
import Foundation
import Metal
import SwiftUI
import UniformTypeIdentifiers

// All IGSStudioEngine methods synchronize through std::recursive_mutex.
extension IGSStudioEngine: @unchecked Sendable {}
extension IGSTrainConfig: @unchecked Sendable {}
extension IGSTrainingSnapshot: @unchecked Sendable {}
extension IGSEvalResult: @unchecked Sendable {}
extension IGSSceneBounds: @unchecked Sendable {}
extension IGSMeshExportConfig: @unchecked Sendable {}
extension IGSExportResult: @unchecked Sendable {}

private final class SessionEpochBox: @unchecked Sendable {
    private let lock = NSLock()
    private var value: UInt64 = 0

    func set(_ newValue: UInt64) -> UInt64 {
        lock.lock()
        value = newValue
        let v = value
        lock.unlock()
        return v
    }

    func get() -> UInt64 {
        lock.lock()
        let v = value
        lock.unlock()
        return v
    }
}

@MainActor
final class StudioViewModel: ObservableObject {
    let engine: IGSStudioEngine
    let workerQueue = DispatchQueue(label: "com.instantgs.studio.worker", qos: .userInitiated)

    // Navigation & layout
    @Published var stage: PipelineStage = .ingest
    @Published var readyTab: ReadySidebarTab = .summary
    @Published var showLiveExportSheet: Bool = false
    @Published var showLogDrawer: Bool = false
    @Published var showChartsStrip: Bool = false
    @Published var statusMessage: String = "Ready"
    @Published var lastError: String?

    // Input & preprocessing
    @Published var selectedURL: URL?
    @Published var probe: IGSProbeResult?
    @Published var selectedPhotoIndex: Int? = nil
    @Published var maskPreviewMode: MaskPreviewMode = .cutout
    @Published var trainPhotoPaths: [String] = []
    @Published var localSamples: [LocalDatasetItem] = []
    @Published var preprocess = PreprocessOptions()
    @Published var isPreprocessing: Bool = false
    @Published var preprocessingProgress: Double? = nil
    @Published var isMaskingPreview: Bool = false
    @Published var preprocessedDepthsDir: String = ""
    @Published var preprocessedMasksDir: String = ""
    @Published var masksRevision: UInt64 = 0
    @Published var lastMaskBackendLabel: String = ""
    @Published var installedModels: [CoreMLModelKind: URL] = [:]
    @Published var installedModelSizes: [CoreMLModelKind: UInt64] = [:]
    @Published var modelDownloads: [CoreMLModelKind: ModelDownloadState] = [:]
    @Published var showModelsSheet: Bool = false
    @Published var modelsSheetHighlight: CoreMLModelKind? = nil
    @Published var modelsSheetBanner: String? = nil
    @Published var localTools: [String: Bool] = [:]
    private var modelDownloadTasks: [CoreMLModelKind: NativeCoreMLRunner.ModelDownloadHandle] = [:]
    private var modelDownloadEpochs: [CoreMLModelKind: UInt64] = [:]
    private var modelRefreshEpoch: UInt64 = 0

    var hasBiRefNetCoreML: Bool { installedModels[.biRefNet] != nil }
    var hasDA3CoreML: Bool { installedModels[.da3Depth] != nil }
    var hasVGGTMuCoreML: Bool { installedModels[.vggtmu] != nil }
    var isDownloadingBiRefNet: Bool { downloadState(for: .biRefNet).isDownloading }
    var biRefNetDownloadProgress: Double { downloadState(for: .biRefNet).progress }
    var biRefNetDownloadStatus: String { downloadState(for: .biRefNet).status }

    var hasNeuralPoseVenv: Bool {
        let fm = FileManager.default
        let cwd = URL(fileURLWithPath: fm.currentDirectoryPath)
        let appParent = Bundle.main.bundleURL.deletingLastPathComponent()
        let cands = [
            NativeCoreMLRunner.defaultNeuralPoseVenvURL.appendingPathComponent("bin/python").path,
            cwd.appendingPathComponent("build/venv/bin/python").path,
            appParent.appendingPathComponent("venv/bin/python").path,
        ]
        return cands.contains(where: { fm.isExecutableFile(atPath: $0) })
    }

    func downloadState(for kind: CoreMLModelKind) -> ModelDownloadState {
        modelDownloads[kind] ?? ModelDownloadState()
    }

    func isDownloading(_ kind: CoreMLModelKind) -> Bool {
        downloadState(for: kind).isDownloading
    }
    private var preprocessTask: Process?
    private var nativeCancelToken: NativePipelineCancelToken?
    private var inputEpoch: UInt64 = 0

    // Batch queue (Wave 23)
    @Published var showBatchQueue: Bool = false
    @Published var batchItems: [BatchQueueItem] = []
    @Published var isRunningBatch: Bool = false
    private var batchCancelToken: NativePipelineCancelToken?

    // Training config & telemetry
    @Published var captureMode: CaptureMode = .object
    @Published var params = TrainingParams()

    var activeModeSummary: String {
        let modeLabel: String
        switch captureMode {
        case .object:
            modeLabel = preprocess.turntableMode ? "Object (Turntable)" : "Object (Masked)"
        case .environment:
            modeLabel = "Environment"
        }
        let iterLabel = params.iterations % 1000 == 0
            ? "\(params.iterations / 1000)K"
            : "\(params.iterations)"
        return "\(modeLabel) · \(params.preset.title) \(iterLabel)"
    }

    func applyCaptureMode(_ mode: CaptureMode) {
        captureMode = mode
        switch mode {
        case .object:
            preprocess.autoMaskMode = .on
            params.visualHullCull = true
            if params.masksDir.trimmingCharacters(in: .whitespacesAndNewlines) == "none" {
                params.masksDir = preprocessedMasksDir
            }
        case .environment:
            preprocess.autoMaskMode = .off
            preprocess.turntableMode = false
            params.visualHullCull = false
            params.alphaMasks = false
            params.masksDir = "none"
        }
    }
    @Published var snapshot = IGSTrainingSnapshot()
    @Published var evalResult: IGSEvalResult?
    @Published var metricsHistory: [MetricSample] = []
    @Published var evalCurveHistory: [EvalCurveSample] = []
    private var lastRecordedEvalIter: UInt32 = 0
    @Published var isLoadingScene: Bool = false
    @Published var isRunningTraining: Bool = false
    @Published var isEvaluating: Bool = false
    @Published var hasFinishedTraining: Bool = false
    private var sampleCounter: Int = 0
    private var lastChartSampleTime: TimeInterval = 0
    private var trainingEpoch: UInt64 = 0
    private var trainingSessionEpoch: UInt64 = 0
    private var trainingBatchInFlight: Bool = false
    private let sessionEpochBox = SessionEpochBox()

    @discardableResult
    private func bumpSessionEpoch() -> UInt64 {
        trainingSessionEpoch &+= 1
        return sessionEpochBox.set(trainingSessionEpoch)
    }

    nonisolated private func currentLatestSessionEpoch() -> UInt64 {
        sessionEpochBox.get()
    }

    // Viewport state
    @Published var renderMode: Int = 0      // 0 = RGB, 1 = Depth
    @Published var splatScale: Float = 1.0
    @Published var splitGT: Bool = false
    @Published var splitPosition: Double = 0.5
    @Published var turntable: Bool = false
    @Published var showCameras: Bool = true
    @Published var compactFP16: Bool = true
    @Published var fovDegrees: Double = 55.0
    @Published var frameMs: Double = 0.0
    @Published var viewportRevision: UInt64 = 0
    @Published var isSparsePreviewOnly: Bool = false
    @Published var sfmStage: String = ""
    @Published var sfmProgress: Double? = nil
    @Published var liveSfmCameras: Int = 0
    @Published var liveSfmPoints: Int = 0
    @Published var photoDiagnostics: [PhotoDiagnosticItem] = []
    @Published var showNeedsAttentionOnly: Bool = false

    // Edit state
    @Published var bounds = IGSSceneBounds()
    @Published var cropMinX: Float = -1
    @Published var cropMinY: Float = -1
    @Published var cropMinZ: Float = -1
    @Published var cropMaxX: Float = 1
    @Published var cropMaxY: Float = 1
    @Published var cropMaxZ: Float = 1
    @Published var keepInsideBox: Bool = true
    @Published var sphereRadius: Float = 1.0
    @Published var keepInsideSphere: Bool = true
    @Published var decimateEditTarget: Int = 100_000
    @Published var isProcessingEdit: Bool = false

    // Export state
    @Published var exportSelection = ExportJobSelection()
    @Published var isExporting: Bool = false
    @Published var exportStatusText: String = ""
    @Published var artifacts: [ExportArtifact] = []

    // Logs
    @Published var logs: [LogEntry] = []

    // Quick Look
    let quickLook = QuickLookController()

    init() {
        do {
            let eng = try IGSStudioEngine(metallibPath: nil)
            self.engine = eng
            self.compactFP16 = eng.compactFP16
            let rawTools = IGSStudioEngine.detectLocalTools()
            var tools: [String: Bool] = [:]
            for (k, v) in rawTools { tools[k] = v.boolValue }
            self.localTools = tools
            self.refreshModelAvailability()
            self.log(.info, "Initialized Metal 4.1 engine on \(eng.deviceName)")
            self.discoverLocalDatasets()
        } catch {
            fatalError("Failed to initialize Metal 4.1 studio engine: \(error.localizedDescription)")
        }
    }

    var hasScene: Bool { engine.hasScene }

    var displayPhotoPaths: [String] {
        !trainPhotoPaths.isEmpty ? trainPhotoPaths : (probe?.previewImagePaths ?? [])
    }

    var isWorkingPhase: Bool {
        isLoadingScene || isPreprocessing || (snapshot.isLiveTraining && !snapshot.isFinished)
    }

    var isReadyPhase: Bool {
        hasScene && !isLoadingScene && (hasFinishedTraining || snapshot.isFinished || snapshot.isEditing)
    }

    var selectedCameraIndexForOverlay: Int {
        guard let idx = selectedPhotoIndex else { return -1 }
        if idx >= 0 && idx < photoDiagnostics.count {
            return photoDiagnostics[idx].cameraIndex
        }
        return idx
    }

    func selectPhoto(_ index: Int?) {
        selectedPhotoIndex = index
        guard let i = index, hasScene else {
            bumpViewport()
            return
        }
        let camIdx: Int
        if i >= 0 && i < photoDiagnostics.count {
            camIdx = photoDiagnostics[i].cameraIndex
        } else {
            camIdx = i
        }
        if camIdx >= 0 && camIdx < Int(snapshot.cameraCount) {
            engine.jump(toCameraIndex: camIdx)
            snapshot = engine.currentSnapshot()
        }
        bumpViewport()
    }

    func pickCameraAt(px: Float, py: Float, width: UInt32, height: UInt32, radius: Float) {
        guard hasScene, snapshot.cameraCount > 0 else { return }
        let camIdx = engine.pickCamera(atScreenX: px, y: py, width: width, height: height, radiusPx: radius)
        guard camIdx >= 0 else { return }
        if let diagIdx = photoDiagnostics.firstIndex(where: { $0.cameraIndex == camIdx }) {
            selectPhoto(diagIdx)
        } else {
            selectPhoto(camIdx)
        }
    }

    func refreshDiagnostics(
        forDatasetDir datasetDir: URL,
        inputPaths: [String]? = nil,
        sharpnessByName: [String: Double]? = nil,
        minDistByName: [String: Double]? = nil
    ) {
        let dsPath = datasetDir.path
        let expectedEpoch = inputEpoch
        let shDict = sharpnessByName?.mapValues { NSNumber(value: $0) }
        let mdDict = minDistByName?.mapValues { NSNumber(value: $0) }
        workerQueue.async { [weak self] in
            let raw = IGSStudioEngine.inspectColmapDiagnostics(
                atPath: dsPath,
                inputImagePaths: inputPaths,
                sharpnessByName: shDict,
                minFeatureDistByName: mdDict
            )
            let items = raw.map { d in
                PhotoDiagnosticItem(
                    id: d.imagePath,
                    imagePath: d.imagePath,
                    fileName: d.fileName,
                    status: PhotoDiagnosticStatus(rawValue: d.status) ?? .waiting,
                    reason: d.reason,
                    supportPoints: d.supportPoints,
                    exposureGain: d.exposureGain,
                    cameraIndex: d.cameraIndex
                )
            }
            Task { @MainActor [weak self] in
                guard let self, expectedEpoch == self.inputEpoch else { return }
                self.photoDiagnostics = items
            }
        }
    }

    private func loadSparsePreview(forColmapURL url: URL) {
        let epoch = bumpSessionEpoch()
        let eng = engine
        workerQueue.async { [weak self] in
            guard let self, epoch == self.currentLatestSessionEpoch() else { return }
            var ok = false
            do {
                try eng.loadSparsePreview(atColmapDir: url.path)
                ok = true
            } catch {
                ok = false
            }
            guard ok, epoch == self.currentLatestSessionEpoch() else { return }
            let snap = eng.currentSnapshot()
            Task { @MainActor [weak self] in
                guard let self, epoch == self.trainingSessionEpoch else { return }
                self.snapshot = snap
                self.isSparsePreviewOnly = true
                self.bumpViewport()
            }
        }
    }

    func stepPhoto(_ delta: Int) {
        let count = !photoDiagnostics.isEmpty ? photoDiagnostics.count : max(displayPhotoPaths.count, Int(snapshot.cameraCount))
        guard count > 0 else { return }
        let cur = selectedPhotoIndex ?? (hasScene ? Int(snapshot.currentCameraIndex) : 0)
        let next = ((cur + delta) % count + count) % count
        selectPhoto(next)
    }

    func resetCameraOverview() {
        selectedPhotoIndex = nil
        if hasScene {
            engine.resetCamera()
            snapshot = engine.currentSnapshot()
            bumpViewport()
        }
    }

    func cancelWork() {
        if isPreprocessing {
            cancelPreprocess()
        }
        isLoadingScene = false
        isRunningTraining = false
        isEvaluating = false
        showLiveExportSheet = false
        trainingEpoch &+= 1
        let cancelEpoch = bumpSessionEpoch()
        let eng = engine
        workerQueue.async { [weak self] in
            guard let self, cancelEpoch == self.currentLatestSessionEpoch() else { return }
            eng.closeScene()
        }
        trainPhotoPaths = []
        photoDiagnostics = []
        showNeedsAttentionOnly = false
        isSparsePreviewOnly = false
        sfmStage = ""
        sfmProgress = nil
        liveSfmCameras = 0
        liveSfmPoints = 0
        selectedPhotoIndex = nil
        splitGT = false
        hasFinishedTraining = false
        snapshot = IGSTrainingSnapshot()
        stage = .configure
        statusMessage = "Ready"
        bumpViewport()
    }

    func changeSettings() {
        cancelWork()
    }

    func startOver() {
        cancelWork()
        inputEpoch &+= 1
        selectedURL = nil
        probe = nil
        preprocessedDepthsDir = ""
        preprocessedMasksDir = ""
        lastMaskBackendLabel = ""
        evalResult = nil
        metricsHistory = []
        evalCurveHistory = []
        lastRecordedEvalIter = 0
        artifacts = []
        params.resumePath = ""
        lastError = nil
        stage = .ingest
        statusMessage = "Ready"
    }

    func bumpViewport() {
        viewportRevision &+= 1
    }

    func log(_ level: LogEntry.Level, _ msg: String) {
        let entry = LogEntry(timestamp: Date(), level: level, message: msg)
        logs.append(entry)
        if logs.count > 400 {
            logs.removeFirst(logs.count - 400)
        }
    }

    func stageStatus(_ s: PipelineStage) -> StageDotState {
        switch s {
        case .ingest:
            return probe != nil ? .done : (stage == .ingest ? .active : .idle)
        case .configure:
            if probe?.isTrainedScene == true { return .done }
            if snapshot.isLiveTraining || hasFinishedTraining || snapshot.isEditing { return .done }
            return stage == .configure ? .active : .idle
        case .train:
            if isRunningTraining { return .running }
            if hasFinishedTraining || snapshot.isFinished { return .done }
            return stage == .train ? .active : .idle
        case .edit:
            if snapshot.isEditing { return stage == .edit ? .active : .done }
            return stage == .edit ? .active : .idle
        case .export:
            if isExporting { return .running }
            if !artifacts.isEmpty { return .done }
            return stage == .export ? .active : .idle
        }
    }

    enum StageDotState {
        case idle, active, running, done
    }

    // MARK: - Local Dataset Discovery

    func discoverLocalDatasets() {
        let fm = FileManager.default
        var roots: [URL] = []
        let cwd = URL(fileURLWithPath: fm.currentDirectoryPath)
        roots.append(cwd.appendingPathComponent("build/datasets"))
        let appParent = Bundle.main.bundleURL.deletingLastPathComponent()
        roots.append(appParent.appendingPathComponent("datasets"))
        roots.append(appParent.deletingLastPathComponent().appendingPathComponent("build/datasets"))

        var found: [LocalDatasetItem] = []
        var seen = Set<String>()
        for root in roots {
            guard let items = try? fm.contentsOfDirectory(
                at: root,
                includingPropertiesForKeys: [.isDirectoryKey],
                options: [.skipsHiddenFiles]
            ) else { continue }
            for u in items.sorted(by: { $0.lastPathComponent < $1.lastPathComponent }) {
                let key = u.resolvingSymlinksInPath().path
                if seen.contains(key) { continue }
                let pr = IGSStudioEngine.probeInput(atPath: u.path)
                if pr.kind != "Unknown" {
                    seen.insert(key)
                    found.append(LocalDatasetItem(name: u.lastPathComponent, url: u, kind: pr.kind, detail: pr.detailSummary))
                }
            }
        }
        localSamples = found
    }

    // MARK: - Ingest & Open

    func openPanelForInput() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = true
        panel.message = "Select a capture folder, unposed photos, video, or trained splat scene"
        panel.allowedContentTypes = [
            .folder, .image, .json, .movie, .mpeg4Movie, .quickTimeMovie,
            UTType(filenameExtension: "heic") ?? .image,
            UTType(filenameExtension: "sog") ?? .data,
            UTType(filenameExtension: "spz") ?? .data,
            UTType(filenameExtension: "splat") ?? .data,
            UTType(filenameExtension: "ply") ?? .data,
        ]
        if panel.runModal() == .OK, !panel.urls.isEmpty {
            ingestMultiple(urls: panel.urls)
        }
    }

    func ingestMultiple(urls: [URL]) {
        guard !urls.isEmpty else { return }
        if urls.count == 1 {
            ingest(url: urls[0])
            return
        }
        let imageExts: Set<String> = ["jpg", "jpeg", "png", "heic", "heif", "webp", "tif", "tiff"]
        let imgURLs = urls.filter { imageExts.contains($0.pathExtension.lowercased()) }
        // Ignore Live Photo companion .mov files when paired images are dropped.
        let imageStems = Set(imgURLs.map { $0.deletingPathExtension().lastPathComponent.lowercased() })
        let droppedMovies = urls.filter { $0.pathExtension.lowercased() == "mov" && imageStems.contains($0.deletingPathExtension().lastPathComponent.lowercased()) }
        if !droppedMovies.isEmpty {
            log(.info, "Ignored \(droppedMovies.count) Live Photo companion .mov file(s)")
        }
        guard imgURLs.count >= 2 else {
            ingest(url: urls[0])
            return
        }
        let fm = FileManager.default
        let stamp = Int(Date().timeIntervalSince1970)
        let stageDir = fm.temporaryDirectory.appendingPathComponent("InstantGS_Photos_\(stamp)", isDirectory: true)
        do {
            try fm.createDirectory(at: stageDir, withIntermediateDirectories: true)
            var usedStems = Set<String>()
            for (idx, u) in imgURLs.enumerated() {
                let ext = u.pathExtension
                let stem = u.deletingPathExtension().lastPathComponent
                var candStem = stem
                if usedStems.contains(candStem.lowercased()) {
                    candStem = "\(stem)_\(idx)"
                    var dup = 1
                    while usedStems.contains(candStem.lowercased()) {
                        candStem = "\(stem)_\(idx)_\(dup)"
                        dup += 1
                    }
                }
                usedStems.insert(candStem.lowercased())
                let name = ext.isEmpty ? candStem : "\(candStem).\(ext)"
                let dst = stageDir.appendingPathComponent(name)
                try fm.createSymbolicLink(at: dst, withDestinationURL: u.standardizedFileURL)
            }
            log(.info, "Staged \(imgURLs.count) selected photos -> \(stageDir.path)")
            ingest(url: stageDir)
        } catch {
            lastError = "Failed to stage selected images: \(error.localizedDescription)"
            log(.error, lastError!)
        }
    }

    func chooseOutputFolder(forExport: Bool) {
        let panel = NSOpenPanel()
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.canCreateDirectories = true
        panel.allowsMultipleSelection = false
        panel.message = "Choose output directory"
        if panel.runModal() == .OK, let url = panel.url {
            if forExport {
                exportSelection.outputDir = url.path
            } else {
                params.outputDir = url.path
                exportSelection.outputDir = url.path
            }
        }
    }

    func chooseResumeCheckpoint() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = false
        panel.message = "Choose a checkpoint folder or point_cloud.ply to resume"
        panel.allowedContentTypes = [
            .folder,
            UTType(filenameExtension: "ply") ?? .data,
        ]
        if panel.runModal() == .OK, let url = panel.url {
            params.resumePath = url.path
        }
    }

    func effectiveMasksDirForPreview(probe pr: IGSProbeResult) -> String {
        let explicit = params.masksDir.trimmingCharacters(in: .whitespacesAndNewlines)
        if explicit == "none" { return "" }
        if !preprocessedMasksDir.isEmpty { return preprocessedMasksDir }
        if !explicit.isEmpty { return explicit }
        if pr.hasMasks {
            let base = URL(fileURLWithPath: pr.path)
            let dir = base.hasDirectoryPath ? base : base.deletingLastPathComponent()
            let sibling = dir.appendingPathComponent("masks").path
            if FileManager.default.fileExists(atPath: sibling) { return sibling }
        }
        return ""
    }

    func ingest(url: URL) {
        inputEpoch &+= 1
        lastError = nil
        selectedURL = url
        let pr = IGSStudioEngine.probeInput(atPath: url.path)
        probe = pr
        params.outputDir = pr.recommendedOutputDir
        exportSelection.outputDir = pr.recommendedOutputDir
        exportSelection.baseName = url.deletingPathExtension().lastPathComponent
        preprocessedDepthsDir = ""
        preprocessedMasksDir = ""
        lastMaskBackendLabel = ""
        trainPhotoPaths = []
        photoDiagnostics = []
        showNeedsAttentionOnly = false
        isSparsePreviewOnly = false
        sfmStage = ""
        sfmProgress = nil
        liveSfmCameras = 0
        liveSfmPoints = 0
        selectedPhotoIndex = nil
        hasFinishedTraining = false
        evalResult = nil
        metricsHistory = []
        evalCurveHistory = []
        lastRecordedEvalIter = 0
        params.depthsDir = ""
        params.masksDir = ""
        params.resumePath = ""
        applyCaptureMode(captureMode)

        if pr.hasSensorDepth {
            params.useDepthSupervision = true
            params.depthMode = pr.hasMetricDepth ? 1 : 3
            params.lambdaDepth = 0.1
        } else {
            params.useDepthSupervision = false
            params.depthMode = 3
        }
        params.gravityReg = pr.hasGravity ? 0.02 : 0.0
        log(.info, "Loaded input '\(url.lastPathComponent)' — \(pr.kind): \(pr.detailSummary)")
        statusMessage = "\(pr.kind) · \(pr.detailSummary)"

        if pr.isTrainedScene {
            loadTrainedScene(url: url)
        } else if pr.kind == "COLMAP" {
            splitGT = false
            stage = .configure
            loadSparsePreview(forColmapURL: url)
            refreshDiagnostics(forDatasetDir: url)
        } else {
            if hasScene {
                isRunningTraining = false
                trainingEpoch &+= 1
                bumpSessionEpoch()
                engine.closeScene()
                snapshot = IGSTrainingSnapshot()
            }
            splitGT = false
            stage = .configure
        }
    }

    func loadTrainedScene(url: URL) {
        isLoadingScene = true
        isRunningTraining = false
        trainingEpoch &+= 1
        let loadEpoch = bumpSessionEpoch()
        lastError = nil
        statusMessage = "Opening \(url.lastPathComponent)..."
        let eng = engine
        workerQueue.async { [weak self] in
            guard let self else { return }
            if loadEpoch != self.currentLatestSessionEpoch() { return }
            var loadErr: String?
            do {
                try eng.loadTrainedScene(atPath: url.path)
            } catch {
                loadErr = error.localizedDescription
            }
            if loadEpoch != self.currentLatestSessionEpoch() { return }
            let snap = eng.currentSnapshot()
            let b = eng.sceneBounds()
            Task { @MainActor [weak self] in
                guard let self, loadEpoch == self.trainingSessionEpoch else { return }
                self.isLoadingScene = false
                if loadErr == nil {
                    self.snapshot = snap
                    self.compactFP16 = snap.compactFP16
                    self.applyBounds(b)
                    self.hasFinishedTraining = true
                    self.splitGT = false
                    self.trainPhotoPaths = []
                    self.selectedPhotoIndex = nil
                    self.evalResult = nil
                    self.metricsHistory = []
                    self.readyTab = .summary
                    self.stage = .edit
                    self.statusMessage = "Opened \(url.lastPathComponent) (\(formatCount(Int(snap.gaussianCount))) splats)"
                    self.log(.success, self.statusMessage)
                    self.bumpViewport()
                } else {
                    let msg = loadErr ?? "Failed to open scene"
                    self.lastError = msg
                    self.statusMessage = "Open failed"
                    self.log(.error, msg)
                }
            }
        }
    }

    // MARK: - Preprocessing (Video / Depth Anything V3 via capture_to_splat.py)

    nonisolated private static func pythonHasBiRefNet(pythonPath: String, requiredExts: Set<String>) -> Bool {
        let heifExts = requiredExts.intersection(["heic", "heif"]).sorted()
        let script: String
        if heifExts.isEmpty {
            script = "import torch, transformers"
        } else {
            let extList = heifExts.map { "'.\($0)'" }.joined(separator: ", ")
            script = "import torch, transformers; from PIL import Image; exts = {k.lower() for k in Image.registered_extensions()}; assert all(e in exts for e in [\(extList)])"
        }
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: pythonPath)
        proc.arguments = ["-c", script]
        proc.standardOutput = Pipe()
        proc.standardError = Pipe()
        do {
            try proc.run()
            proc.waitUntilExit()
            return proc.terminationStatus == 0
        } catch {
            return false
        }
    }

    private func findPythonBinary() -> String? {
        let fm = FileManager.default
        let cwd = URL(fileURLWithPath: fm.currentDirectoryPath)
        let cands = [
            NativeCoreMLRunner.defaultNeuralPoseVenvURL.appendingPathComponent("bin/python").path,
            cwd.appendingPathComponent("build/venv/bin/python").path,
            Bundle.main.bundleURL.deletingLastPathComponent().appendingPathComponent("venv/bin/python").path,
            "/opt/homebrew/bin/python3",
            "/usr/bin/python3",
        ]
        return cands.first(where: { fm.isExecutableFile(atPath: $0) })
    }

    private func findCaptureScript() -> String? {
        if let bundled = Bundle.main.url(forResource: "capture_to_splat", withExtension: "py")?.path,
           FileManager.default.isReadableFile(atPath: bundled) {
            return bundled
        }
        let repo = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
            .appendingPathComponent("metal/scripts/capture_to_splat.py").path
        if FileManager.default.isReadableFile(atPath: repo) {
            return repo
        }
        return nil
    }

    private func findAutoMaskScript() -> String? {
        if let bundled = Bundle.main.url(forResource: "auto_mask", withExtension: "py")?.path,
           FileManager.default.isReadableFile(atPath: bundled) {
            return bundled
        }
        let repo = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
            .appendingPathComponent("metal/scripts/auto_mask.py").path
        if FileManager.default.isReadableFile(atPath: repo) {
            return repo
        }
        return nil
    }

    private func findTrainBinary() -> String? {
        let fm = FileManager.default
        let appParent = Bundle.main.bundleURL.deletingLastPathComponent()
        let execParent = Bundle.main.executableURL?.deletingLastPathComponent()
        let cwd = URL(fileURLWithPath: fm.currentDirectoryPath)
        var cands: [String] = [
            appParent.appendingPathComponent("instantgs-train").path,
            cwd.appendingPathComponent("build/instantgs-train").path,
            "/opt/homebrew/bin/instantgs-train",
            "/usr/local/bin/instantgs-train",
        ]
        if let ep = execParent {
            cands.insert(ep.appendingPathComponent("instantgs-train").path, at: 0)
        }
        if let found = cands.first(where: { fm.isExecutableFile(atPath: $0) }) {
            return found
        }
        if let pathEnv = ProcessInfo.processInfo.environment["PATH"] {
            for dir in pathEnv.split(separator: ":") {
                let p = String(dir) + "/instantgs-train"
                if fm.isExecutableFile(atPath: p) { return p }
            }
        }
        return nil
    }

    nonisolated private func launchInProcessGroup(executable: String, arguments: [String]) -> Process {
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: executable)
        // Use a tiny Python trampoline so the pipeline and all child subprocesses (ffmpeg/COLMAP/train)
        // share a dedicated session/process group that cancelPreprocess() can terminate atomically.
        let trampoline = """
        import os, signal, subprocess, sys
        os.setsid()
        child = subprocess.Popen(sys.argv[1:])
        def _fwd(signum, frame):
            try:
                os.killpg(os.getpgid(child.pid), signal.SIGTERM)
            except OSError:
                pass
        signal.signal(signal.SIGTERM, _fwd)
        signal.signal(signal.SIGINT, _fwd)
        rc = child.wait()
        sys.exit(rc)
        """
        proc.arguments = ["-c", trampoline, executable] + arguments
        return proc
    }

    func openModelsSheet(highlight: CoreMLModelKind? = nil, banner: String? = nil) {
        modelsSheetHighlight = highlight
        modelsSheetBanner = banner
        refreshModelAvailability()
        showModelsSheet = true
    }

    func copyCommand(_ text: String, label: String) {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(text, forType: .string)
        statusMessage = "Copied \(label) command"
        log(.info, "Copied command for \(label): \(text)")
    }

    func refreshModelAvailability() {
        modelRefreshEpoch &+= 1
        let refreshEpoch = modelRefreshEpoch
        let explicitPaths: [CoreMLModelKind: String] = [
            .biRefNet: preprocess.maskCoremlPath,
            .da3Depth: preprocess.coremlPath,
        ]
        let rawTools = IGSStudioEngine.detectLocalTools()
        var tools: [String: Bool] = [:]
        for (k, v) in rawTools { tools[k] = v.boolValue }
        localTools = tools

        workerQueue.async { [weak self] in
            var urls: [CoreMLModelKind: URL] = [:]
            var sizes: [CoreMLModelKind: UInt64] = [:]
            for kind in CoreMLModelKind.allCases {
                let explicit = explicitPaths[kind] ?? ""
                if let u = NativeCoreMLRunner.installedModelURL(for: kind, explicit: explicit) {
                    urls[kind] = u
                    sizes[kind] = NativeCoreMLRunner.installedModelSizeBytes(for: kind, at: u)
                }
            }
            Task { @MainActor [weak self] in
                guard let self, refreshEpoch == self.modelRefreshEpoch else { return }
                self.installedModels = urls
                self.installedModelSizes = sizes
            }
        }
    }

    func refreshBiRefNetAvailability() {
        refreshModelAvailability()
    }

    func acceptLicenseAndDownload(_ kind: CoreMLModelKind) {
        UserDefaults.standard.set(Date().timeIntervalSince1970, forKey: "plinth.licenseAccepted.\(kind.rawValue)")
        log(.info, "Accepted license terms for \(kind.displayName)")
        downloadModel(kind)
    }

    func downloadModel(_ kind: CoreMLModelKind) {
        guard !isDownloading(kind) else { return }
        let nextEpoch = (modelDownloadEpochs[kind] ?? 0) &+ 1
        modelDownloadEpochs[kind] = nextEpoch
        lastError = nil
        let sourceLabel = kind.primarySourceLabel
        modelDownloads[kind] = ModelDownloadState(
            isDownloading: true,
            progress: 0.0,
            status: "Connecting to \(sourceLabel)…"
        )
        log(.info, "Downloading \(kind.displayName) (\(kind.archiveSizeMB) MB) from \(sourceLabel)…")
        modelDownloadTasks[kind] = NativeCoreMLRunner.downloadModel(
            kind,
            onProgress: { [weak self] frac, status in
                Task { @MainActor [weak self] in
                    guard let self,
                          nextEpoch == self.modelDownloadEpochs[kind],
                          self.isDownloading(kind) else { return }
                    self.modelDownloads[kind] = ModelDownloadState(
                        isDownloading: true,
                        progress: frac,
                        status: status
                    )
                }
            },
            completion: { [weak self] result in
                Task { @MainActor [weak self] in
                    guard let self, nextEpoch == self.modelDownloadEpochs[kind] else { return }
                    self.modelDownloadTasks[kind] = nil
                    switch result {
                    case .success(let url):
                        self.modelDownloads[kind] = ModelDownloadState(
                            isDownloading: false,
                            progress: 1.0,
                            status: "\(kind.displayName) ready"
                        )
                        self.refreshModelAvailability()
                        self.statusMessage = "\(kind.displayName) installed"
                        self.log(.success, "Installed \(kind.displayName) at \(url.path)")
                    case .failure(let error):
                        let nsErr = error as NSError
                        self.modelDownloads[kind] = ModelDownloadState()
                        if nsErr.domain == NSURLErrorDomain && nsErr.code == NSURLErrorCancelled {
                            self.log(.info, "\(kind.displayName) download cancelled")
                        } else {
                            self.lastError = error.localizedDescription
                            self.log(.error, "\(kind.displayName) download failed: \(error.localizedDescription)")
                        }
                    }
                }
            }
        )
    }

    func cancelModelDownload(_ kind: CoreMLModelKind) {
        guard isDownloading(kind) || modelDownloadTasks[kind] != nil else { return }
        modelDownloadEpochs[kind] = (modelDownloadEpochs[kind] ?? 0) &+ 1
        modelDownloadTasks[kind]?.cancel()
        modelDownloadTasks[kind] = nil
        modelDownloads[kind] = ModelDownloadState()
        log(.info, "\(kind.displayName) download cancelled")
    }

    func removeModel(_ kind: CoreMLModelKind) {
        guard !isPreprocessing, !isDownloading(kind), !isRunningTraining, !isLoadingScene else { return }
        guard let url = installedModels[kind], NativeCoreMLRunner.isRemovableModel(kind, url: url) else { return }
        do {
            try NativeCoreMLRunner.removeInstalledModel(kind, resolvedURL: url)
            if kind == .biRefNet {
                let exp = preprocess.maskCoremlPath.trimmingCharacters(in: .whitespacesAndNewlines)
                if !exp.isEmpty && URL(fileURLWithPath: exp).standardizedFileURL.resolvingSymlinksInPath().path == url.standardizedFileURL.resolvingSymlinksInPath().path {
                    preprocess.maskCoremlPath = ""
                }
            } else if kind == .da3Depth {
                let exp = preprocess.coremlPath.trimmingCharacters(in: .whitespacesAndNewlines)
                if !exp.isEmpty && URL(fileURLWithPath: exp).standardizedFileURL.resolvingSymlinksInPath().path == url.standardizedFileURL.resolvingSymlinksInPath().path {
                    preprocess.coremlPath = ""
                }
            }
            modelDownloads[kind] = ModelDownloadState()
            refreshModelAvailability()
            statusMessage = "Removed \(kind.displayName)"
            log(.info, "Removed \(kind.displayName) from \(url.path)")
        } catch {
            lastError = "Failed removing \(kind.displayName): \(error.localizedDescription)"
            log(.error, lastError!)
        }
    }

    func downloadBiRefNetCoreML() {
        downloadModel(.biRefNet)
    }

    func cancelBiRefNetDownload() {
        cancelModelDownload(.biRefNet)
    }

    func pickCoreMLModel(forMask: Bool) {
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = false
        panel.message = forMask
            ? "Select a BiRefNet CoreML .mlpackage or .mlmodelc bundle"
            : "Select a Depth Anything V3 CoreML .mlpackage or .mlmodelc bundle"
        if panel.runModal() == .OK, let url = panel.url {
            if forMask {
                preprocess.maskCoremlPath = url.path
            } else {
                preprocess.coremlPath = url.path
            }
            refreshModelAvailability()
        }
    }

    func runDA3MonoDepthOnly() {
        guard let src = selectedURL else { return }
        let outDir = params.outputDir.isEmpty ? (probe?.recommendedOutputDir ?? src.path + "_instantgs") : params.outputDir
        // capture_to_splat.generate_monocular_depths expects the dataset directory when a direct transforms JSON is opened.
        let datasetURL = (src.pathExtension.lowercased() == "json") ? src.deletingLastPathComponent() : src
        let hasCoreML = NativeCoreMLRunner.findCoreMLModel(
            explicit: preprocess.coremlPath,
            envKey: "PLINTH_DA3_COREML",
            defaultNames: ["DA3MONO.mlpackage", "DA3MONO.mlmodelc", "DA3.mlpackage", "DA3.mlmodelc", "da3.mlpackage", "da3.mlmodelc"]
        ) != nil
        if hasCoreML {
            let token = NativePipelineCancelToken()
            nativeCancelToken = token
            lastError = nil
            isPreprocessing = true
            statusMessage = "Running CoreML DA3 depth estimation…"
            log(.info, "Starting native CoreML DA3 depth on \(src.lastPathComponent)…")
            let opts = preprocess
            workerQueue.async { [weak self] in
                do {
                    let depURL = try NativeCoreMLRunner.generateDA3Depths(
                        datasetURL: datasetURL,
                        outDir: URL(fileURLWithPath: outDir),
                        coremlPath: opts.coremlPath,
                        shouldCancel: { token.isCancelled },
                        onProgress: { _, _, msg in
                            Task { @MainActor [weak self] in self?.statusMessage = msg }
                        }
                    )
                    Task { @MainActor [weak self] in
                        guard let self else { return }
                        self.isPreprocessing = false
                        self.nativeCancelToken = nil
                        if let u = depURL {
                            self.preprocessedDepthsDir = u.path
                            self.params.depthsDir = u.path
                            self.params.useDepthSupervision = true
                            self.params.depthMode = 3
                            self.statusMessage = "CoreML DA3 disparity ready"
                            self.log(.success, "CoreML DA3 disparity maps saved to \(u.path)")
                        }
                    }
                } catch {
                    Task { @MainActor [weak self] in
                        guard let self else { return }
                        self.isPreprocessing = false
                        self.nativeCancelToken = nil
                        self.lastError = error.localizedDescription
                        self.statusMessage = "CoreML DA3 failed"
                        self.log(.error, error.localizedDescription)
                    }
                }
            }
            return
        }

        guard let py = findPythonBinary(), let script = findCaptureScript() else {
            log(.info, "Depth Anything 3 CoreML model is not installed; opening Models & Add-ons.")
            openModelsSheet(
                highlight: .da3Depth,
                banner: "Download Depth Anything 3 CoreML (46 MB) to generate depth maps natively without Python."
            )
            return
        }
        isPreprocessing = true
        statusMessage = "Generating Depth Anything V3 disparity maps..."
        log(.info, "Starting DA3 mono depth on \(src.lastPathComponent)...")

        let opts = preprocess
        workerQueue.async { [weak self] in
            let code = """
            import sys
            from pathlib import Path
            sys.path.insert(0, str(Path(\(self?.pyQuote(script) ?? "''")).parent))
            import capture_to_splat as c2s
            c_path = Path(\(self?.pyQuote(opts.coremlPath) ?? "''")) if \(self?.pyQuote(opts.coremlPath) ?? "''") else None
            out = c2s.generate_monocular_depths(
                Path(\(self?.pyQuote(datasetURL.path) ?? "''")),
                Path(\(self?.pyQuote(outDir) ?? "''")),
                mode='on',
                model_id=\(self?.pyQuote(opts.depthModel) ?? "'depth-anything/DA3MONO-LARGE'"),
                coreml_path=c_path,
            )
            print('DA3_OUT_DIR=' + (str(out) if out else ''))
            """
            guard let proc = self?.launchInProcessGroup(executable: py, arguments: ["-c", code]) else { return }
            let pipe = Pipe()
            proc.standardOutput = pipe
            proc.standardError = pipe
            Task { @MainActor [weak self] in self?.preprocessTask = proc }

            var discoveredDir = ""
            pipe.fileHandleForReading.readabilityHandler = { [weak self] fh in
                let data = fh.availableData
                guard !data.isEmpty, let text = String(data: data, encoding: .utf8) else { return }
                for line in text.split(separator: "\n") {
                    let s = String(line)
                    if s.hasPrefix("DA3_OUT_DIR=") {
                        discoveredDir = String(s.dropFirst("DA3_OUT_DIR=".count))
                    }
                    Task { @MainActor [weak self] in self?.log(.info, s) }
                }
            }
            do {
                try proc.run()
                proc.waitUntilExit()
                pipe.fileHandleForReading.readabilityHandler = nil
                let rc = proc.terminationStatus
                Task { @MainActor [weak self] in
                    guard let self else { return }
                    self.isPreprocessing = false
                    self.preprocessTask = nil
                    if rc == 0 && !discoveredDir.isEmpty {
                        self.preprocessedDepthsDir = discoveredDir
                        self.params.depthsDir = discoveredDir
                        self.params.useDepthSupervision = true
                        self.params.depthMode = 3 // pearson_disp
                        self.statusMessage = "DA3 disparity ready"
                        self.log(.success, "DA3 disparity maps saved to \(discoveredDir)")
                    } else {
                        self.lastError = "DA3 exited with status \(rc). See Log Drawer for install hints."
                        self.statusMessage = "DA3 failed"
                        self.log(.warning, self.lastError!)
                    }
                }
            } catch {
                pipe.fileHandleForReading.readabilityHandler = nil
                Task { @MainActor [weak self] in
                    self?.isPreprocessing = false
                    self?.preprocessTask = nil
                    self?.lastError = error.localizedDescription
                    self?.log(.error, error.localizedDescription)
                }
            }
        }
    }

    func runBiRefNetAutoMaskOnly() {
        runMaskGeneration(thenStartTraining: false)
    }

    func runMaskGeneration(thenStartTraining: Bool = false) {
        guard let src = selectedURL else { return }
        if snapshot.isLiveTraining || isRunningTraining || isLoadingScene {
            lastError = "Finish or close the active live training session before regenerating masks."
            log(.warning, lastError!)
            return
        }
        let outDir = params.outputDir.isEmpty ? (probe?.recommendedOutputDir ?? src.path + "_instantgs") : params.outputDir
        let jobEpoch = inputEpoch
        let token = NativePipelineCancelToken()
        nativeCancelToken = token
        lastError = nil
        isPreprocessing = true
        isMaskingPreview = !thenStartTraining
        preprocessingProgress = 0.0
        if thenStartTraining {
            stage = .train
        }
        let opts = preprocess
        let coremlURL: URL? = (opts.maskBackend == .birefnet)
            ? NativeCoreMLRunner.findCoreMLModel(
                explicit: opts.maskCoremlPath,
                envKey: "PLINTH_BIREFNET_COREML",
                defaultNames: ["BiRefNet.mlpackage", "BiRefNet.mlmodelc", "birefnet.mlpackage", "birefnet.mlmodelc"]
            )
            : nil
        let pyBin = findPythonBinary()
        let maskScript = findAutoMaskScript()

        if opts.maskBackend == .appleVision {
            statusMessage = "Generating Apple Vision foreground masks…"
            log(.info, "Starting native Apple Vision masking on \(src.lastPathComponent)…")
        } else if coremlURL != nil {
            statusMessage = "Generating CoreML BiRefNet masks…"
            log(.info, "Starting native CoreML BiRefNet masking on \(src.lastPathComponent)…")
        } else {
            statusMessage = "Checking BiRefNet environment…"
            log(.info, "Starting BiRefNet masking on \(src.lastPathComponent)…")
        }

        workerQueue.async { [weak self] in
            do {
                let maskURL: URL
                let backendLabel: String
                if opts.maskBackend == .appleVision {
                    maskURL = try NativeCoreMLRunner.generateMasks(
                        datasetURL: src,
                        outDir: URL(fileURLWithPath: outDir),
                        backend: .appleVision,
                        coremlPath: "",
                        resolution: opts.maskRes,
                        threshold: opts.maskThreshold,
                        dilatePx: opts.maskDilatePx,
                        erodePx: opts.maskErodePx,
                        soft: false,
                        shouldCancel: { token.isCancelled },
                        onProgress: { done, total, msg in
                            let frac = total > 0 ? min(1.0, max(0.0, Double(done) / Double(total))) : nil
                            Task { @MainActor [weak self] in
                                self?.preprocessingProgress = frac
                                self?.statusMessage = msg
                            }
                        }
                    )
                    backendLabel = "Apple Vision"
                } else if coremlURL != nil {
                    maskURL = try NativeCoreMLRunner.generateMasks(
                        datasetURL: src,
                        outDir: URL(fileURLWithPath: outDir),
                        backend: .birefnet,
                        coremlPath: opts.maskCoremlPath,
                        resolution: opts.maskRes,
                        threshold: opts.maskThreshold,
                        dilatePx: opts.maskDilatePx,
                        erodePx: opts.maskErodePx,
                        soft: false,
                        shouldCancel: { token.isCancelled },
                        onProgress: { done, total, msg in
                            let frac = total > 0 ? min(1.0, max(0.0, Double(done) / Double(total))) : nil
                            Task { @MainActor [weak self] in
                                self?.preprocessingProgress = frac
                                self?.statusMessage = msg
                            }
                        }
                    )
                    backendLabel = "BiRefNet CoreML"
                } else if let py = pyBin, let script = maskScript,
                          Self.pythonHasBiRefNet(
                              pythonPath: py,
                              requiredExts: Set(NativeCoreMLRunner.discoverDatasetImages(at: src).map { $0.url.pathExtension.lowercased() })
                          ) {
                    Task { @MainActor [weak self] in
                        self?.statusMessage = "Generating BiRefNet masks (PyTorch MPS)…"
                    }
                    let args = [
                        script, src.path, "-o", outDir,
                        "--backend", "birefnet",
                        "--model", opts.maskModel,
                        "--res", "\(opts.maskRes)",
                        "--threshold", String(format: "%.3f", opts.maskThreshold),
                        "--dilate", "\(opts.maskDilatePx)",
                        "--erode", "\(opts.maskErodePx)",
                        "--mode", "on",
                    ]
                    var outMaskPath = ""
                    let rc = try NativeCapturePipeline.runSubprocess(
                        executable: URL(fileURLWithPath: py),
                        arguments: args,
                        cancelToken: token,
                        onLine: { [weak self] line in
                            if line.hasPrefix("BIREFNET_OUT_DIR=") {
                                outMaskPath = String(line.dropFirst("BIREFNET_OUT_DIR=".count))
                            }
                            Task { @MainActor [weak self] in
                                self?.log(.info, line)
                            }
                        }
                    )
                    if token.isCancelled {
                        throw NativeCoreMLError.message("Mask generation cancelled")
                    }
                    guard rc == 0, !outMaskPath.isEmpty else {
                        throw NativeCoreMLError.message("BiRefNet masking failed (exit code \(rc))")
                    }
                    maskURL = URL(fileURLWithPath: outMaskPath)
                    backendLabel = "BiRefNet"
                } else {
                    Task { @MainActor [weak self] in
                        self?.log(.info, "Using built-in Apple Vision foreground masking (download BiRefNet CoreML in Configure for finer edges).")
                        self?.statusMessage = "Generating Apple Vision foreground masks…"
                    }
                    maskURL = try NativeCoreMLRunner.generateMasks(
                        datasetURL: src,
                        outDir: URL(fileURLWithPath: outDir),
                        backend: .appleVision,
                        coremlPath: "",
                        resolution: opts.maskRes,
                        threshold: opts.maskThreshold,
                        dilatePx: opts.maskDilatePx,
                        erodePx: opts.maskErodePx,
                        soft: false,
                        shouldCancel: { token.isCancelled },
                        onProgress: { done, total, msg in
                            let frac = total > 0 ? min(1.0, max(0.0, Double(done) / Double(total))) : nil
                            Task { @MainActor [weak self] in
                                self?.preprocessingProgress = frac
                                self?.statusMessage = msg
                            }
                        }
                    )
                    backendLabel = "Apple Vision"
                }
                Task { @MainActor [weak self] in
                    guard let self else { return }
                    self.isPreprocessing = false
                    self.isMaskingPreview = false
                    self.preprocessingProgress = nil
                    self.nativeCancelToken = nil
                    guard jobEpoch == self.inputEpoch else {
                        self.log(.warning, "Discarded stale mask result for previous input")
                        return
                    }
                    self.preprocessedMasksDir = maskURL.path
                    self.masksRevision &+= 1
                    self.lastMaskBackendLabel = backendLabel
                    if self.captureMode == .object {
                        self.params.masksDir = maskURL.path
                        self.maskPreviewMode = .cutout
                        if !thenStartTraining && !self.hasScene && self.selectedPhotoIndex == nil && !self.displayPhotoPaths.isEmpty {
                            self.selectedPhotoIndex = 0
                        }
                        self.statusMessage = "\(backendLabel) masks ready"
                        self.log(.success, "\(backendLabel) masks saved to \(maskURL.path)")
                        if thenStartTraining && !token.isCancelled {
                            self.startLiveTraining(at: src)
                        }
                    } else {
                        self.statusMessage = "\(backendLabel) masks generated (inactive in Environment mode)"
                        self.log(.info, "Kept Environment mode unmasked after \(backendLabel) mask generation finished")
                        if thenStartTraining {
                            self.stage = .configure
                        }
                    }
                }
            } catch {
                Task { @MainActor [weak self] in
                    guard let self else { return }
                    self.isPreprocessing = false
                    self.isMaskingPreview = false
                    self.preprocessingProgress = nil
                    self.nativeCancelToken = nil
                    guard jobEpoch == self.inputEpoch else { return }
                    if thenStartTraining {
                        self.stage = .configure
                    }
                    self.lastError = token.isCancelled ? nil : error.localizedDescription
                    self.statusMessage = token.isCancelled ? "Mask generation cancelled" : "Mask generation failed"
                    if !token.isCancelled {
                        self.log(.warning, error.localizedDescription)
                    }
                }
            }
        }
    }

    private static func studioPathsOverlap(_ a: URL, _ b: URL) -> Bool {
        let ca = a.resolvingSymlinksInPath().standardizedFileURL.pathComponents
        let cb = b.resolvingSymlinksInPath().standardizedFileURL.pathComponents
        let n = min(ca.count, cb.count)
        return n > 0 && Array(ca.prefix(n)) == Array(cb.prefix(n))
    }

    func runPosePreparationAndTrain() {
        guard let src = selectedURL else { return }
        let outDir = params.outputDir.isEmpty ? (probe?.recommendedOutputDir ?? src.path + "_instantgs") : params.outputDir
        let isVideo = probe?.isVideo == true
        let stagingWorkURL = URL(fileURLWithPath: outDir)
            .appendingPathComponent(isVideo ? "video_work" : "sfm_work", isDirectory: true)
        let srcImagesURL = src.appendingPathComponent("images", isDirectory: true)
        if Self.studioPathsOverlap(stagingWorkURL, src) || Self.studioPathsOverlap(stagingWorkURL, srcImagesURL) {
            lastError = "Output staging directory \(stagingWorkURL.path) overlaps input \(src.path). Choose an output directory outside the source photos."
            log(.error, lastError!)
            stage = .configure
            return
        }
        params.resumePath = ""
        let probeKind = probe?.kind ?? ""
        let opts = preprocess
        let explicitMasks = params.masksDir.trimmingCharacters(in: .whitespacesAndNewlines)
        let invMasks = params.invertMasks

        // Native Zero-Python path for auto, ColmapSparse, colmap-metal, GLOMAP, COLMAP, video, HEIC, & QuickScan
        if opts.poseBackend != .da3 && opts.poseBackend != .vggt {
            let token = NativePipelineCancelToken()
            nativeCancelToken = token
            let prepEpoch = bumpSessionEpoch()
            let eng = engine
            lastError = nil
            isPreprocessing = true
            sfmStage = ""
            sfmProgress = nil
            liveSfmCameras = 0
            liveSfmPoints = 0
            stage = .train
            statusMessage = opts.turntableMode
                ? "Turntable mode: masking background & estimating poses…"
                : (isVideo
                    ? "Extracting frames & estimating camera poses…"
                    : "Estimating camera poses natively…")
            log(.info, "Starting native zero-Python pipeline (\(opts.poseBackend.rawValue))…")

            workerQueue.async { [weak self] in
                guard let self else { return }
                do {
                    let prep = try NativeCapturePipeline.runNativePreparation(
                        src: src,
                        outDir: URL(fileURLWithPath: outDir),
                        probeKind: probeKind,
                        isVideo: isVideo,
                        preprocess: opts,
                        explicitMasksDir: explicitMasks,
                        invertMasks: invMasks,
                        cancelToken: token,
                        onStatus: { [weak self] msg in
                            Task { @MainActor [weak self] in self?.statusMessage = msg }
                        },
                        onLog: { [weak self] line in
                            Task { @MainActor [weak self] in self?.log(.info, line) }
                        },
                        onProgress: { [weak self] stg, completed, total in
                            let frac: Double? = total > 0 ? min(1.0, max(0.0, Double(completed) / Double(total))) : nil
                            Task { @MainActor [weak self] in
                                guard let self, prepEpoch == self.trainingSessionEpoch else { return }
                                self.sfmStage = stg
                                self.sfmProgress = frac
                            }
                        },
                        onSparseSnapshot: { [weak self] snapURL, imgURL, forceReset in
                            guard let self else { return }
                            guard prepEpoch == self.currentLatestSessionEpoch() else { return }
                            let shouldReset = forceReset || !eng.isSparsePreviewOnly
                            var ok = false
                            do {
                                try eng.updateSparsePreview(
                                    atSparseDir: snapURL.path,
                                    imagesDir: imgURL?.path,
                                    resetCamera: shouldReset
                                )
                                ok = true
                            } catch {
                                ok = false
                            }
                            guard ok, prepEpoch == self.currentLatestSessionEpoch() else { return }
                            let snap = eng.currentSnapshot()
                            let pts = eng.sparsePointCount
                            Task { @MainActor [weak self] in
                                guard let self, self.isPreprocessing, prepEpoch == self.trainingSessionEpoch else { return }
                                self.snapshot = snap
                                self.isSparsePreviewOnly = true
                                self.liveSfmCameras = Int(snap.cameraCount)
                                self.liveSfmPoints = Int(pts)
                                self.bumpViewport()
                            }
                        }
                    )
                    Task { @MainActor [weak self] in
                        guard let self else { return }
                        guard prepEpoch == self.trainingSessionEpoch else { return }
                        self.isPreprocessing = false
                        if self.nativeCancelToken === token { self.nativeCancelToken = nil }
                        if token.isCancelled {
                            self.stage = .configure
                            self.statusMessage = "Pose estimation cancelled"
                            return
                        }
                        if prep.needsPythonNeuralFallback {
                            if self.findPythonBinary() != nil && self.findCaptureScript() != nil {
                                self.log(.warning, "Native SfM under-registered (\(prep.fallbackReason ?? "few views")); trying Python neural pose fallback…")
                                self.runPythonPosePreparationFallback(src: src, outDir: outDir, isVideo: isVideo)
                            } else {
                                self.stage = .configure
                                self.statusMessage = "Pose estimation needs more overlap or neural fallback"
                                self.log(.warning, "Metal SfM failed to register enough views (\(prep.fallbackReason ?? "no matches")).")
                                self.openModelsSheet(
                                    highlight: nil,
                                    banner: "Metal SfM under-registered (\(prep.fallbackReason ?? "few matches")). Enable Turntable Capture for rotating objects, or install the optional Python neural pose fallback below."
                                )
                            }
                            return
                        }
                        self.selectedURL = prep.datasetDir
                        self.probe = IGSStudioEngine.probeInput(atPath: prep.datasetDir.path)
                        if let depURL = prep.depthsDir {
                            self.preprocessedDepthsDir = depURL.path
                            self.params.depthsDir = depURL.path
                            self.params.useDepthSupervision = true
                            switch prep.depthMode ?? "pearson_disp" {
                            case "inv": self.params.depthMode = 0
                            case "metric": self.params.depthMode = 1
                            case "pearson": self.params.depthMode = 2
                            default: self.params.depthMode = 3
                            }
                        }
                        if let mURL = prep.masksDir {
                            self.preprocessedMasksDir = mURL.path
                            self.masksRevision &+= 1
                            self.params.masksDir = mURL.path
                        }
                        if prep.recommendOptPoses { self.params.optPoses = true }
                        if prep.hasGravity { self.params.gravityReg = max(self.params.gravityReg, 0.02) }
                        if prep.captureKind.contains("Turntable") { self.params.visualHullCull = true }
                        if prep.captureKind.contains("Refined") { self.preprocess.refineQuickScanPoses = false }
                        self.refreshDiagnostics(
                            forDatasetDir: prep.datasetDir,
                            sharpnessByName: prep.sharpnessByName.isEmpty ? nil : prep.sharpnessByName,
                            minDistByName: prep.minFeatureDistByName.isEmpty ? nil : prep.minFeatureDistByName
                        )
                        self.log(.success, "Native prep complete (\(prep.captureKind), \(prep.registeredViews) views) -> Live Metal 4.1 training")
                        self.startLiveTraining(at: prep.datasetDir)
                    }
                } catch {
                    Task { @MainActor [weak self] in
                        guard let self else { return }
                        guard prepEpoch == self.trainingSessionEpoch else { return }
                        self.isPreprocessing = false
                        if self.nativeCancelToken === token { self.nativeCancelToken = nil }
                        self.lastError = token.isCancelled ? nil : error.localizedDescription
                        self.stage = .configure
                        self.statusMessage = token.isCancelled ? "Pose estimation cancelled" : "Pose estimation failed"
                        if !token.isCancelled {
                            self.log(.error, error.localizedDescription)
                        }
                    }
                }
            }
            return
        }

        runPythonPosePreparationFallback(src: src, outDir: outDir, isVideo: isVideo)
    }

    private func runPythonPosePreparationFallback(src: URL, outDir: String, isVideo: Bool) {
        guard let py = findPythonBinary(), let script = findCaptureScript() else {
            log(.error, "Could not locate Python or capture_to_splat.py for neural pose backend.")
            stage = .configure
            openModelsSheet(
                highlight: nil,
                banner: "Neural pose estimation (DA3-Pose / VGGT-1B) needs the optional Python environment — or enable Turntable Capture for rotating objects."
            )
            return
        }
        lastError = nil
        isPreprocessing = true
        stage = .train
        statusMessage = preprocess.turntableMode
            ? "Turntable mode: masking background & estimating poses..."
            : (isVideo
                ? "Extracting frames & estimating camera poses..."
                : "Estimating camera poses for \(probe?.viewCount ?? 0) unposed photos...")

        var args = [
            script, src.path, "-o", outDir,
            "--prepare-only",
            "--pose-backend", preprocess.poseBackend.rawValue,
            "--min-reg-frac", String(format: "%.2f", preprocess.minRegFrac),
            "--camera-model", preprocess.sfmCameraModel.rawValue,
            "--matcher", (preprocess.sfmMatcher == .visionPairs ? "auto" : preprocess.sfmMatcher.rawValue),
            "--video-fps", "\(preprocess.videoFPS)",
            "--max-frames", "\(preprocess.maxFrames)",
            "--photo-max-frames", "\(preprocess.photoMaxFrames)",
            "--neural-max-points", "\(preprocess.neuralMaxPoints)",
            "--neural-conf-percentile", "\(preprocess.neuralConfPercentile)",
            "--mono-depth", preprocess.monoDepthMode.rawValue,
            "--depth-model", preprocess.depthModel,
        ]
        if preprocess.turntableMode { args.append("--turntable") }
        if params.invertMasks { args.append("--invert-masks") }
        if !preprocess.sfmSharedIntrinsics { args.append("--per-image-intrinsics") }
        if preprocess.sfmBlurFilter { args.append("--blur-filter") }
        if !preprocess.neuralModel.isEmpty { args += ["--neural-model", preprocess.neuralModel] }
        if !preprocess.coremlPath.isEmpty { args += ["--depth-coreml", preprocess.coremlPath] }
        args += [
            "--auto-mask", preprocess.autoMaskMode.rawValue,
            "--mask-backend", preprocess.maskBackend.rawValue,
            "--mask-model", preprocess.maskModel,
            "--mask-res", "\(preprocess.maskRes)",
            "--mask-threshold", String(format: "%.3f", preprocess.maskThreshold),
            "--mask-dilate", "\(preprocess.maskDilatePx)",
            "--mask-erode", "\(preprocess.maskErodePx)",
        ]
        if !preprocess.maskCoremlPath.isEmpty { args += ["--mask-coreml", preprocess.maskCoremlPath] }
        if probe?.kind == "PlinthQuickScan" && preprocess.refineQuickScanPoses {
            args.append("--refine-arquickscan")
        }
        let trimmedMasksDir = params.masksDir.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmedMasksDir.isEmpty {
            args += ["--masks", trimmedMasksDir]
        }

        log(.info, "Launching pose estimation (\(preprocess.poseBackend.rawValue)) via capture_to_splat.py --prepare-only...")
        workerQueue.async { [weak self] in
            guard let proc = self?.launchInProcessGroup(executable: py, arguments: args) else { return }
            let pipe = Pipe()
            proc.standardOutput = pipe
            proc.standardError = pipe
            Task { @MainActor [weak self] in self?.preprocessTask = proc }
            var preparedJsonPath = ""
            pipe.fileHandleForReading.readabilityHandler = { [weak self] fh in
                let data = fh.availableData
                guard !data.isEmpty, let text = String(data: data, encoding: .utf8) else { return }
                for line in text.split(separator: "\n") {
                    let s = String(line)
                    if s.hasPrefix("PREPARED_JSON=") {
                        preparedJsonPath = String(s.dropFirst("PREPARED_JSON=".count))
                    } else if s.hasPrefix("SFM_PROGRESS ") {
                        let fields = s.split(separator: " ")
                        var stg = ""
                        var comp = ""
                        var tot = ""
                        for f in fields {
                            if f.hasPrefix("stage=") { stg = String(f.dropFirst(6)) }
                            else if f.hasPrefix("completed=") { comp = String(f.dropFirst(10)) }
                            else if f.hasPrefix("total=") { tot = String(f.dropFirst(6)) }
                        }
                        if !stg.isEmpty && !tot.isEmpty {
                            let label = "Metal SfM \(stg) \(comp)/\(tot)…"
                            Task { @MainActor [weak self] in self?.statusMessage = label }
                        }
                    }
                    Task { @MainActor [weak self] in self?.log(.info, s) }
                }
            }
            do {
                try proc.run()
                proc.waitUntilExit()
                pipe.fileHandleForReading.readabilityHandler = nil
                let rc = proc.terminationStatus
                Task { @MainActor [weak self] in
                    guard let self else { return }
                    self.isPreprocessing = false
                    self.preprocessTask = nil
                    if rc == 0 {
                        let jsonURL = preparedJsonPath.isEmpty
                            ? URL(fileURLWithPath: outDir).appendingPathComponent("_prepared_dataset.json")
                            : URL(fileURLWithPath: preparedJsonPath)
                        guard let data = try? Data(contentsOf: jsonURL),
                              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                              let dsPath = obj["dataset_dir"] as? String else {
                            self.lastError = "Pose preparation finished but _prepared_dataset.json was missing."
                            self.stage = .configure
                            self.log(.error, self.lastError!)
                            return
                        }
                        let dsURL = URL(fileURLWithPath: dsPath)
                        let newProbe = IGSStudioEngine.probeInput(atPath: dsPath)
                        self.selectedURL = dsURL
                        self.probe = newProbe
                        if let depPath = obj["depths_dir"] as? String, !depPath.isEmpty {
                            self.preprocessedDepthsDir = depPath
                            self.params.depthsDir = depPath
                            self.params.useDepthSupervision = true
                            let dm = (obj["depth_mode"] as? String) ?? "pearson_disp"
                            switch dm {
                            case "inv": self.params.depthMode = 0
                            case "metric": self.params.depthMode = 1
                            case "pearson": self.params.depthMode = 2
                            default: self.params.depthMode = 3
                            }
                        }
                        if let maskPath = obj["masks_dir"] as? String, !maskPath.isEmpty {
                            if maskPath.hasSuffix("_birefnet_masks") || maskPath.hasSuffix("/masks") {
                                self.preprocessedMasksDir = maskPath
                            }
                            self.masksRevision &+= 1
                            self.params.masksDir = maskPath
                        }
                        if let recOpt = obj["recommend_opt_poses"] as? Bool, recOpt {
                            self.params.optPoses = true
                        }
                        if let hasGrav = obj["has_gravity"] as? Bool, hasGrav {
                            self.params.gravityReg = max(self.params.gravityReg, 0.02)
                        }
                        let kindStr = (obj["capture_kind"] as? String) ?? newProbe.kind
                        if kindStr.contains("Refined") {
                            self.preprocess.refineQuickScanPoses = false
                        }
                        let reg = (obj["registered_views"] as? Int) ?? newProbe.viewCount
                        self.log(.success, "Pose estimation complete (\(kindStr), \(reg) views) -> handing off to Live Metal 4.1 training")
                        self.startLiveTraining(at: dsURL)
                    } else {
                        self.lastError = "Pose estimation exited with status \(rc). See Log Drawer for details."
                        self.stage = .configure
                        self.statusMessage = "Pose estimation failed"
                        self.log(.error, self.lastError!)
                    }
                }
            } catch {
                pipe.fileHandleForReading.readabilityHandler = nil
                Task { @MainActor [weak self] in
                    self?.isPreprocessing = false
                    self?.preprocessTask = nil
                    self?.stage = .configure
                    self?.lastError = error.localizedDescription
                    self?.log(.error, error.localizedDescription)
                }
            }
        }
    }

    func cancelPreprocess() {
        if let token = nativeCancelToken {
            statusMessage = "Stopping native pipeline…"
            log(.warning, "Cancelling native preprocessing pipeline…")
            token.cancel()
            return
        }
        guard let proc = preprocessTask else { return }
        statusMessage = "Stopping pipeline subprocesses..."
        log(.warning, "Cancelling pipeline process group (PID \(proc.processIdentifier))...")
        let pid = proc.processIdentifier
        if pid > 0 {
            kill(-pid, SIGTERM)
        }
        proc.terminate()
        // Keep isPreprocessing = true until the worker queue observes waitUntilExit() complete,
        // preventing another job from overwriting the same output directory while children exit.
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            let deadline = Date().addingTimeInterval(3.0)
            while proc.isRunning && Date() < deadline {
                usleep(50_000)
            }
            if proc.isRunning && pid > 0 {
                kill(-pid, SIGKILL)
            }
            Task { @MainActor [weak self] in
                guard let self else { return }
                self.statusMessage = "Preprocessing cancelled"
                self.log(.warning, "Preprocessing process group stopped")
            }
        }
    }

    nonisolated private func pyQuote(_ s: String) -> String {
        let escaped = s
            .replacingOccurrences(of: "\\", with: "\\\\")
            .replacingOccurrences(of: "'", with: "\\'")
        return "'\(escaped)'"
    }

    // MARK: - Live Training

    func startTraining() {
        guard let src = selectedURL else {
            lastError = "Select a capture dataset first."
            return
        }
        if probe?.kind == "Unknown" {
            lastError = probe?.detailSummary ?? "Unsupported capture format."
            log(.error, lastError!)
            return
        }
        if probe?.isVideo == true || probe?.isUnposedImages == true ||
            (probe?.kind == "PlinthQuickScan" && preprocess.refineQuickScanPoses) {
            runPosePreparationAndTrain()
            return
        }
        if captureMode == .object,
           let pr = probe,
           !pr.hasMasks,
           !params.alphaMasks,
           effectiveMasksDirForPreview(probe: pr).isEmpty,
           params.masksDir.trimmingCharacters(in: .whitespacesAndNewlines) != "none" {
            runMaskGeneration(thenStartTraining: true)
            return
        }
        startLiveTraining(at: src)
    }

    private func startLiveTraining(at src: URL) {
        lastError = nil
        isLoadingScene = true
        isRunningTraining = false
        trainingEpoch &+= 1
        let startEpoch = bumpSessionEpoch()
        hasFinishedTraining = false
        evalResult = nil
        metricsHistory = []
        evalCurveHistory = []
        lastRecordedEvalIter = 0
        sampleCounter = 0
        lastChartSampleTime = 0
        stage = .train
        statusMessage = "Loading dataset on Metal 4.1..."

        let cfg = IGSTrainConfig()
        cfg.sourcePath = src.path
        cfg.outputDir = params.outputDir.isEmpty ? (probe?.recommendedOutputDir ?? src.path + "_instantgs") : params.outputDir
        cfg.iterations = UInt32(max(100, params.iterations))
        cfg.resolution = Int32(params.resolution)
        cfg.maxSHDegree = UInt32(min(3, max(0, params.maxSHDegree)))
        cfg.evalSplit = params.evalSplit
        cfg.progressive = params.progressive
        cfg.whiteBackground = params.whiteBackground
        cfg.lowVramMB = UInt64(max(0, params.lowVramMB))
        cfg.useMipSplatting = params.useMipSplatting
        cfg.use2DGS = params.use2DGS
        cfg.lambdaNormal = params.use2DGS ? Float(params.lambdaNormal) : 0.0
        cfg.lambdaDistort = params.use2DGS ? Float(params.lambdaDistort) : 0.0
        cfg.useBilaGrid = params.useBilaGrid
        cfg.useAppearance = params.useAppearance
        cfg.useMCMC = params.useMCMC
        cfg.mcmcCap = UInt32(max(1000, params.mcmcCap))
        cfg.mcmcGradWeight = Float(params.mcmcGradWeight)
        cfg.depthsDir = params.useDepthSupervision ? params.depthsDir : "none"
        cfg.depthMode = UInt32(params.depthMode)
        cfg.lambdaDepth = params.useDepthSupervision ? Float(params.lambdaDepth) : 0.0
        cfg.masksDir = params.masksDir
        cfg.undistort = params.undistort
        cfg.alphaMasks = params.alphaMasks
        cfg.invertMasks = params.invertMasks
        cfg.optPoses = params.optPoses
        cfg.optPP = params.optPP
        cfg.emaFinal = params.emaFinal
        cfg.colorMatch = params.colorMatch
        cfg.exifExposure = params.exifExposure
        cfg.visualHullCull = params.visualHullCull
        cfg.poseLR = Float(params.poseLR)
        cfg.poseFromIter = UInt32(max(0, params.poseFromIter))
        cfg.poseReg = Float(max(0.0, params.poseReg))
        cfg.gravityReg = Float(max(0.0, params.gravityReg))
        cfg.depthScale = Float(max(0.0, params.depthScale))
        cfg.lambdaOpacityReg = Float(max(0.0, params.lambdaOpacityReg))
        cfg.batchSize = UInt32(max(0, params.batchSize))
        cfg.qualityPreset = UInt32(min(2, max(0, params.qualityPreset)))
        cfg.useSSIM11x11 = params.useSSIM11x11
        cfg.annealCompactBox = params.annealCompactBox
        cfg.bgNoise = -1.0
        cfg.nativePrincipalPoint = params.nativePrincipalPoint
        cfg.evalEvery = UInt32(max(0, params.evalEvery))
        cfg.resumePath = params.resumePath.trimmingCharacters(in: .whitespacesAndNewlines)
        cfg.saveResume = params.saveResume

        let eng = engine
        workerQueue.async { [weak self] in
            guard let self else { return }
            if startEpoch != self.currentLatestSessionEpoch() { return }
            var startErr: String?
            do {
                try eng.startTraining(with: cfg)
            } catch {
                startErr = error.localizedDescription
            }
            if startEpoch != self.currentLatestSessionEpoch() { return }
            let snap = eng.currentSnapshot()
            let photoPaths = eng.trainViewImagePaths()
            Task { @MainActor [weak self] in
                guard let self, startEpoch == self.trainingSessionEpoch else { return }
                self.isLoadingScene = false
                if startErr == nil {
                    self.isSparsePreviewOnly = false
                    self.sfmStage = ""
                    self.sfmProgress = nil
                    self.liveSfmCameras = 0
                    self.liveSfmPoints = 0
                    self.snapshot = snap
                    self.compactFP16 = snap.compactFP16
                    self.trainPhotoPaths = photoPaths
                    self.selectedPhotoIndex = nil
                    self.readyTab = .summary
                    self.exportSelection.outputDir = cfg.outputDir
                    self.isRunningTraining = true
                    let liveRaw = eng.currentViewDiagnostics()
                    if self.photoDiagnostics.isEmpty && !liveRaw.isEmpty {
                        self.photoDiagnostics = liveRaw.map { d in
                            PhotoDiagnosticItem(
                                id: d.imagePath, imagePath: d.imagePath, fileName: d.fileName,
                                status: PhotoDiagnosticStatus(rawValue: d.status) ?? .used,
                                reason: d.reason, supportPoints: d.supportPoints,
                                exposureGain: d.exposureGain, cameraIndex: d.cameraIndex
                            )
                        }
                    } else if !liveRaw.isEmpty {
                        let byName = Dictionary(uniqueKeysWithValues: liveRaw.map { ($0.fileName, $0) })
                        self.photoDiagnostics = self.photoDiagnostics.map { item in
                            guard let live = byName[item.fileName] else {
                                // Clear stale sparse-preview camera index for held-out test views or dropped items.
                                return PhotoDiagnosticItem(
                                    id: item.id, imagePath: item.imagePath, fileName: item.fileName,
                                    status: item.status, reason: item.reason,
                                    supportPoints: item.supportPoints, exposureGain: item.exposureGain,
                                    cameraIndex: -1
                                )
                            }
                            let g = live.exposureGain
                            let st: PhotoDiagnosticStatus = (item.status == .doubtful && item.reason == "few_points")
                                ? .doubtful
                                : ((g > 2.0 || g < 0.5) ? .doubtful : .used)
                            let rsn = (st == .doubtful)
                                ? (item.reason == "few_points" ? "few_points" : "exposure")
                                : ""
                            return PhotoDiagnosticItem(
                                id: item.id, imagePath: item.imagePath, fileName: item.fileName,
                                status: st, reason: rsn,
                                supportPoints: max(item.supportPoints, live.supportPoints),
                                exposureGain: g, cameraIndex: live.cameraIndex
                            )
                        }
                    }
                    self.log(.success, "Live training started (\(cfg.iterations) iters, \(snap.cameraCount) cameras, \(formatCount(Int(snap.gaussianCount))) initial pts)")
                    self.statusMessage = "Training live..."
                    self.bumpViewport()
                    self.scheduleTrainingBatch()
                } else {
                    let msg = startErr ?? "Failed to start training"
                    self.lastError = msg
                    self.stage = .configure
                    self.statusMessage = "Training failed to start"
                    self.log(.error, msg)
                }
            }
        }
    }

    func togglePauseTraining() {
        guard snapshot.isLiveTraining && !snapshot.isFinished && !isEvaluating && !isLoadingScene && !isProcessingEdit else { return }
        isRunningTraining.toggle()
        if !isRunningTraining {
            trainingEpoch &+= 1
            statusMessage = "Paused at iter \(snapshot.iteration)"
        } else {
            statusMessage = "Training live..."
            scheduleTrainingBatch()
        }
    }

    private func scheduleTrainingBatch() {
        guard isRunningTraining && !trainingBatchInFlight && !isLoadingScene && !isEvaluating && !isProcessingEdit else { return }
        trainingBatchInFlight = true
        let epoch = trainingEpoch
        let sessionEpoch = trainingSessionEpoch
        let eng = engine
        workerQueue.async { [weak self] in
            var stepErr: String?
            var snap: IGSTrainingSnapshot?
            do {
                snap = try eng.stepTrainingChecked(4)
            } catch {
                stepErr = error.localizedDescription
            }
            Task { @MainActor [weak self] in
                guard let self else { return }
                self.trainingBatchInFlight = false
                if let stepErr {
                    if epoch == self.trainingEpoch {
                        self.isRunningTraining = false
                        self.trainingEpoch &+= 1
                        self.lastError = "Training step failed: \(stepErr)"
                        self.statusMessage = "Training halted (error)"
                        self.log(.error, self.lastError!)
                    } else if self.isRunningTraining && !self.isLoadingScene && !self.isEvaluating && !self.isProcessingEdit {
                        self.scheduleTrainingBatch()
                    }
                    return
                }
                if sessionEpoch != self.trainingSessionEpoch {
                    if self.isRunningTraining && !self.isLoadingScene && !self.isEvaluating && !self.isProcessingEdit {
                        self.scheduleTrainingBatch()
                    }
                    return
                }
                guard let snap else { return }
                self.snapshot = snap
                if snap.lastEvalIter > self.lastRecordedEvalIter {
                    self.lastRecordedEvalIter = snap.lastEvalIter
                    self.evalCurveHistory.append(EvalCurveSample(
                        id: Int(snap.lastEvalIter),
                        iteration: Int(snap.lastEvalIter),
                        testPSNR: Double(snap.lastEvalPSNR),
                        testSSIM: Double(snap.lastEvalSSIM)
                    ))
                    self.log(.info, String(format: "[EVAL iter=%u] test_PSNR=%.2f dB · test_SSIM=%.4f",
                                           snap.lastEvalIter, snap.lastEvalPSNR, snap.lastEvalSSIM))
                }
                let now = CACurrentMediaTime()
                if now - self.lastChartSampleTime >= 0.06 || snap.isFinished {
                    self.lastChartSampleTime = now
                    self.sampleCounter += 1
                    self.metricsHistory.append(MetricSample(
                        id: self.sampleCounter,
                        iteration: Int(snap.iteration),
                        loss: Double(snap.loss),
                        psnr: Double(snap.psnr),
                        gaussians: Int(snap.gaussianCount),
                        elapsed: snap.elapsedSec
                    ))
                    if self.metricsHistory.count > 300 {
                        self.metricsHistory.removeFirst(self.metricsHistory.count - 300)
                    }
                    self.bumpViewport()
                }
                if snap.isFinished {
                    self.isRunningTraining = false
                    self.trainingEpoch &+= 1
                    self.hasFinishedTraining = true
                    self.statusMessage = String(format: "Finished %u iters in %.2fs (%.1f it/s)",
                                                snap.iteration, snap.elapsedSec, snap.itersPerSec)
                    self.log(.success, self.statusMessage)
                } else if self.isRunningTraining && !self.isLoadingScene && !self.isEvaluating && !self.isProcessingEdit {
                    self.scheduleTrainingBatch()
                }
            }
        }
    }

    func runEvaluation() {
        guard snapshot.isLiveTraining else { return }
        let wasRunning = isRunningTraining
        let evalSession = trainingSessionEpoch
        isRunningTraining = false
        trainingEpoch &+= 1
        isEvaluating = true
        statusMessage = "Evaluating Train/Test PSNR & SSIM..."
        let eng = engine
        workerQueue.async { [weak self] in
            var res: IGSEvalResult?
            var errMsg: String?
            do {
                res = try eng.evaluateSession()
            } catch {
                errMsg = error.localizedDescription
            }
            Task { @MainActor [weak self] in
                guard let self else { return }
                self.isEvaluating = false
                guard evalSession == self.trainingSessionEpoch else { return }
                if let res {
                    self.evalResult = res
                    self.statusMessage = String(format: "Test PSNR %.2f dB · SSIM %.4f", res.testPSNR, res.testSSIM)
                    self.log(.success, String(format: "Eval (%.2fs): Train %.2f dB / %.4f (%ld views) · Test %.2f dB / %.4f (%ld views)",
                                              res.elapsedSec, res.trainPSNR, res.trainSSIM, res.trainViews,
                                              res.testPSNR, res.testSSIM, res.testViews))
                } else {
                    self.lastError = errMsg ?? "Evaluation failed"
                    self.log(.error, self.lastError!)
                }
                if wasRunning && !self.snapshot.isFinished {
                    self.isRunningTraining = true
                    self.scheduleTrainingBatch()
                }
            }
        }
    }

    // MARK: - Live -> Edit Handoff & Edit Tools

    func handoffToEdit() {
        guard snapshot.isLiveTraining else {
            stage = .edit
            return
        }
        isRunningTraining = false
        trainingEpoch &+= 1
        bumpSessionEpoch()
        isProcessingEdit = true
        statusMessage = "Handing off to Edit Scene..."
        let eng = engine
        workerQueue.async { [weak self] in
            var errMsg: String?
            do {
                try eng.handoffLiveToEdit()
            } catch {
                errMsg = error.localizedDescription
            }
            let snap = eng.currentSnapshot()
            let b = eng.sceneBounds()
            let photoPaths = eng.trainViewImagePaths()
            Task { @MainActor [weak self] in
                guard let self else { return }
                self.isProcessingEdit = false
                if errMsg == nil {
                    self.snapshot = snap
                    self.compactFP16 = snap.compactFP16
                    self.splitGT = false
                    self.trainPhotoPaths = photoPaths
                    self.applyBounds(b)
                    self.hasFinishedTraining = true
                    self.readyTab = .edit
                    self.stage = .edit
                    self.statusMessage = "Editing \(formatCount(Int(snap.aliveCount))) splats"
                    self.log(.success, "Handed off live session to Edit Scene (3D Mip & 2DGS baked)")
                    self.bumpViewport()
                } else {
                    self.lastError = errMsg ?? "Handoff failed"
                    self.log(.error, self.lastError!)
                }
            }
        }
    }

    private func applyBounds(_ b: IGSSceneBounds) {
        bounds = b
        cropMinX = b.minX; cropMinY = b.minY; cropMinZ = b.minZ
        cropMaxX = b.maxX; cropMaxY = b.maxY; cropMaxZ = b.maxZ
        sphereRadius = max(0.1, b.extent * 0.45)
        decimateEditTarget = max(1000, min(b.aliveCount, b.aliveCount / 2))
    }

    func toggleFP16() {
        guard !snapshot.isLiveTraining else { return }
        let next = !compactFP16
        compactFP16 = next
        engine.setCompactFP16(next)
        snapshot = engine.currentSnapshot()
        bumpViewport()
    }

    func applyBoxCrop() {
        guard snapshot.isEditing else { return }
        engine.cropBoxMinX(cropMinX, minY: cropMinY, minZ: cropMinZ,
                           maxX: cropMaxX, maxY: cropMaxY, maxZ: cropMaxZ,
                           keepInside: keepInsideBox)
        refreshAfterEdit("Box crop applied")
    }

    func applySphereCrop() {
        guard snapshot.isEditing else { return }
        let cx = 0.5 * (bounds.minX + bounds.maxX)
        let cy = 0.5 * (bounds.minY + bounds.maxY)
        let cz = 0.5 * (bounds.minZ + bounds.maxZ)
        engine.cropSphereCenterX(cx, cy: cy, cz: cz, radius: sphereRadius, keepInside: keepInsideSphere)
        refreshAfterEdit("Sphere crop applied")
    }

    func autoLevel() {
        guard snapshot.isEditing else { return }
        engine.autoLevelPCA()
        refreshAfterEdit("PCA auto-level applied")
    }

    func recenter() {
        guard snapshot.isEditing else { return }
        engine.recenterScene()
        refreshAfterEdit("Scene recentered")
    }

    func scaleScene(_ factor: Float) {
        guard snapshot.isEditing else { return }
        engine.scaleScene(by: factor)
        refreshAfterEdit(String(format: "Scaled %.2gx", factor))
    }

    func rotateScene(axis: Int, degrees: Float) {
        guard snapshot.isEditing else { return }
        engine.rotateSceneAxis(axis, degrees: degrees)
        refreshAfterEdit("Rotated \(Int(degrees))°")
    }

    func decimateInPlace() {
        guard snapshot.isEditing else { return }
        isProcessingEdit = true
        let target = UInt32(max(100, decimateEditTarget))
        let eng = engine
        statusMessage = "GPU Morton decimating to \(formatCount(Int(target)))..."
        workerQueue.async { [weak self] in
            var errMsg: String?
            do {
                try eng.decimate(toCount: target)
            } catch {
                errMsg = error.localizedDescription
            }
            let snap = eng.currentSnapshot()
            let b = eng.sceneBounds()
            Task { @MainActor [weak self] in
                guard let self else { return }
                self.isProcessingEdit = false
                if errMsg == nil {
                    self.snapshot = snap
                    self.applyBounds(b)
                    self.statusMessage = "Decimated to \(formatCount(Int(snap.aliveCount))) splats"
                    self.log(.success, self.statusMessage)
                    self.bumpViewport()
                } else {
                    self.lastError = errMsg ?? "Decimation failed"
                    self.log(.error, self.lastError!)
                }
            }
        }
    }

    func undo() {
        guard snapshot.canUndo else { return }
        engine.undoEdit()
        refreshAfterEdit("Undo")
    }

    func redo() {
        guard snapshot.canRedo else { return }
        engine.redoEdit()
        refreshAfterEdit("Redo")
    }

    private func refreshAfterEdit(_ msg: String) {
        snapshot = engine.currentSnapshot()
        applyBounds(engine.sceneBounds())
        statusMessage = "\(msg) · \(formatCount(Int(snapshot.aliveCount))) alive"
        bumpViewport()
    }

    func saveSnapshotPNG() {
        guard hasScene && !isSparsePreviewOnly else { return }
        let panel = NSSavePanel()
        panel.allowedContentTypes = [.png]
        panel.nameFieldStringValue = "\(exportSelection.baseName)_render.png"
        guard panel.runModal() == .OK, let url = panel.url else { return }
        let mode = renderMode
        let sc = splatScale
        let eng = engine
        workerQueue.async { [weak self] in
            var errMsg: String?
            do {
                try eng.saveViewportPNG(toPath: url.path, width: 1920, height: 1080,
                                        renderMode: mode, splatScale: sc)
            } catch {
                errMsg = error.localizedDescription
            }
            Task { @MainActor [weak self] in
                if errMsg == nil {
                    self?.log(.success, "Saved 1080p PNG snapshot to \(url.lastPathComponent)")
                    self?.statusMessage = "Saved \(url.lastPathComponent)"
                } else {
                    self?.lastError = errMsg ?? "PNG save failed"
                    self?.log(.error, self?.lastError ?? "PNG save failed")
                }
            }
        }
    }

    // MARK: - Exports

    func runSelectedExports() {
        guard hasScene else {
            lastError = "No scene loaded to export."
            return
        }
        let sel = exportSelection
        let baseDir = URL(fileURLWithPath: sel.outputDir.isEmpty
            ? (probe?.recommendedOutputDir ?? NSHomeDirectory() + "/Desktop/PlinthSplat_Export")
            : sel.outputDir)
        let base = sel.baseName.isEmpty ? "scene" : sel.baseName

        isExporting = true
        lastError = nil
        exportStatusText = "Preparing export jobs..."
        let eng = engine

        workerQueue.async { [weak self] in
            var jobs: [(String, () throws -> IGSExportResult)] = []
            let dec = UInt32(max(0, sel.decimateTarget))

            if sel.exportSOG {
                let p = baseDir.appendingPathComponent("\(base).sog").path
                jobs.append(("SOG v3", {
                    try eng.exportSOG(toPath: p, paletteSize: UInt32(max(0, sel.sogPaletteSize)), decimateCount: dec)
                }))
            }
            if sel.exportSPZ {
                let p = baseDir.appendingPathComponent("\(base).spz").path
                jobs.append(("SPZ v2", {
                    try eng.exportSPZ(toPath: p, fractionalBits: UInt8(sel.spzFractionalBits), decimateCount: dec)
                }))
            }
            if sel.exportSplat {
                let p = baseDir.appendingPathComponent("\(base).splat").path
                jobs.append(("SPLAT", {
                    try eng.exportSplat(toPath: p, decimateCount: dec)
                }))
            }
            if sel.exportPLY {
                let p = baseDir.path
                jobs.append(("PLY Checkpoint", {
                    try eng.exportPLYCheckpoint(toDir: p)
                }))
            }

            let mcfg = IGSMeshExportConfig()
            mcfg.resolution = UInt32(max(64, sel.meshResolution))
            mcfg.maxViews = UInt32(max(8, sel.meshMaxViews))
            mcfg.targetFaces = UInt32(max(0, sel.meshTargetFaces))
            mcfg.bakeTexture = sel.meshBakeTexture
            mcfg.photoProject = sel.meshPhotoProject
            mcfg.photoViews = UInt32(max(4, sel.meshPhotoViews))
            mcfg.atlasRes = UInt32(max(512, sel.meshAtlasRes))

            for (label, ext, enabled) in [
                ("USDZ Mesh", "usdz", sel.exportUSDZ),
                ("GLB Mesh", "glb", sel.exportGLB),
                ("OBJ Mesh", "obj", sel.exportOBJ),
            ] where enabled {
                let p = baseDir.appendingPathComponent("\(base).\(ext)").path
                jobs.append((label, {
                    try eng.exportMesh(toPath: p, config: mcfg)
                }))
            }

            if sel.exportMP4 {
                let p = baseDir.appendingPathComponent("\(base)_turntable.mp4").path
                let h: UInt32 = sel.mp4Resolution >= 1080 ? 1080 : 720
                let w: UInt32 = sel.mp4Resolution >= 1080 ? 1920 : 1280
                let fps: UInt32 = 30
                let frames: UInt32 = UInt32(max(2, sel.mp4Seconds)) * fps
                jobs.append(("Turntable MP4", {
                    try eng.exportTurntableMP4(toPath: p, width: w, height: h, frames: frames, fps: fps)
                }))
            }

            var completed = 0
            for (label, work) in jobs {
                let jobNum = completed + 1
                let totalJobs = jobs.count
                Task { @MainActor [weak self] in
                    self?.exportStatusText = "Exporting \(label) (\(jobNum)/\(totalJobs))..."
                }
                do {
                    let r = try work()
                    let art = ExportArtifact(
                        format: label,
                        url: URL(fileURLWithPath: r.outputPath),
                        sizeBytes: r.fileSizeBytes,
                        elapsedSec: r.elapsedSec,
                        summary: r.summary,
                        timestamp: Date()
                    )
                    Task { @MainActor [weak self] in
                        self?.artifacts.insert(art, at: 0)
                        self?.log(.success, String(format: "Exported %@: %@ (%.2fs) — %@",
                                                   label, formatBytes(r.fileSizeBytes), r.elapsedSec, r.summary))
                    }
                } catch {
                    Task { @MainActor [weak self] in
                        self?.lastError = "\(label): \(error.localizedDescription)"
                        self?.log(.error, "\(label) failed: \(error.localizedDescription)")
                    }
                }
                completed += 1
            }

            Task { @MainActor [weak self] in
                guard let self else { return }
                self.isExporting = false
                self.exportStatusText = jobs.isEmpty ? "No formats selected" : "Completed \(completed) export job\(completed == 1 ? "" : "s")"
                self.statusMessage = self.exportStatusText
            }
        }
    }

    func revealInFinder(_ url: URL) {
        NSWorkspace.shared.activateFileViewerSelecting([url])
    }

    func copyPath(_ url: URL) {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(url.path, forType: .string)
        statusMessage = "Copied path"
    }

    func previewArtifact(_ url: URL) {
        quickLook.preview(url: url)
    }

    // MARK: - Batch Queue (Wave 23)

    func pickBatchCaptures(captureMode: CaptureMode = .object, turntable: Bool = false) {
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = true
        panel.message = "Select multiple Plinth capture folders, videos, or datasets"
        if panel.runModal() == .OK {
            addBatchItems(urls: panel.urls, captureMode: captureMode, turntable: turntable)
        }
    }

    func addBatchItems(urls: [URL], captureMode: CaptureMode = .object, turntable: Bool = false) {
        var used = Set(batchItems.map { $0.outputDir.lowercased() })
        for u in urls {
            let base = u.deletingPathExtension().path + "_plinth_splat"
            var candidate = base
            if used.contains(candidate.lowercased()) {
                let withExt = u.path + "_plinth_splat"
                candidate = withExt
            }
            var suffix = 2
            let stem = candidate
            while used.contains(candidate.lowercased()) {
                candidate = "\(stem)_\(suffix)"
                suffix += 1
            }
            used.insert(candidate.lowercased())
            batchItems.append(BatchQueueItem(
                url: u,
                name: u.lastPathComponent,
                outputDir: candidate,
                captureMode: captureMode,
                turntable: (captureMode == .object) && turntable
            ))
        }
    }

    func removeBatchItem(id: UUID) {
        batchItems.removeAll { $0.id == id }
    }

    func cancelBatchQueue() {
        batchCancelToken?.cancel()
    }

    func runBatchQueue(
        preset: TrainingPreset,
        exportSOG: Bool,
        exportUSDZ: Bool,
        exportMP4: Bool
    ) {
        guard !isRunningBatch, !batchItems.isEmpty else { return }
        let token = NativePipelineCancelToken()
        batchCancelToken = token
        isRunningBatch = true
        let itemsSnapshot = batchItems
        let basePreprocess = preprocess

        workerQueue.async { [weak self] in
            for idx in itemsSnapshot.indices {
                if token.isCancelled {
                    Task { @MainActor [weak self] in
                        guard let self, idx < self.batchItems.count else { return }
                        self.batchItems[idx].status = .cancelled
                        self.batchItems[idx].detail = "Cancelled"
                    }
                    continue
                }
                let item = itemsSnapshot[idx]
                let t0 = Date()
                Task { @MainActor [weak self] in
                    guard let self, idx < self.batchItems.count else { return }
                    self.batchItems[idx].status = .running
                    self.batchItems[idx].detail = "Preparing capture…"
                }
                do {
                    let outURL = URL(fileURLWithPath: item.outputDir, isDirectory: true)
                    try FileManager.default.createDirectory(at: outURL, withIntermediateDirectories: true)
                    let probe = IGSStudioEngine.probeInput(atPath: item.url.path)
                    var datasetURL = item.url
                    var depthsDir = ""
                    var masksDir = ""
                    var depthMode: UInt32 = 3
                    var hasGravity = probe.hasGravity
                    if probe.isVideo || probe.isUnposedImages {
                        var pp = basePreprocess
                        pp.autoMaskMode = (item.captureMode == .object) ? .on : .off
                        pp.turntableMode = (item.captureMode == .object) && item.turntable
                        let prep = try NativeCapturePipeline.runNativePreparation(
                            src: item.url,
                            outDir: outURL,
                            probeKind: probe.kind,
                            isVideo: probe.isVideo,
                            preprocess: pp,
                            explicitMasksDir: (item.captureMode == .environment) ? "none" : "",
                            invertMasks: false,
                            cancelToken: token,
                            onStatus: { msg in
                                Task { @MainActor [weak self] in
                                    guard let self, idx < self.batchItems.count else { return }
                                    self.batchItems[idx].detail = msg
                                }
                            },
                            onLog: { _ in }
                        )
                        if prep.needsPythonNeuralFallback {
                            throw NativePipelineError.message("SfM under-registered (\(prep.fallbackReason ?? "few views"))")
                        }
                        datasetURL = prep.datasetDir
                        depthsDir = prep.depthsDir?.path ?? ""
                        masksDir = (item.captureMode == .object) ? (prep.masksDir?.path ?? "") : "none"
                        hasGravity = prep.hasGravity
                        switch prep.depthMode ?? "pearson_disp" {
                        case "inv": depthMode = 0
                        case "metric": depthMode = 1
                        case "pearson": depthMode = 2
                        default: depthMode = 3
                        }
                    } else if item.captureMode == .object && !probe.hasMasks {
                        let backend: MaskBackend
                        if basePreprocess.maskBackend == .birefnet,
                           NativeCoreMLRunner.findCoreMLModel(
                               explicit: basePreprocess.maskCoremlPath,
                               envKey: "PLINTH_BIREFNET_COREML",
                               defaultNames: ["BiRefNet.mlpackage", "BiRefNet.mlmodelc", "birefnet.mlpackage", "birefnet.mlmodelc"]
                           ) != nil {
                            backend = .birefnet
                        } else {
                            backend = .appleVision
                        }
                        let mURL = try NativeCoreMLRunner.generateMasks(
                            datasetURL: item.url,
                            outDir: outURL,
                            backend: backend,
                            coremlPath: backend == .birefnet ? basePreprocess.maskCoremlPath : "",
                            resolution: basePreprocess.maskRes,
                            threshold: basePreprocess.maskThreshold,
                            dilatePx: basePreprocess.maskDilatePx,
                            erodePx: basePreprocess.maskErodePx,
                            soft: false,
                            shouldCancel: { token.isCancelled },
                            onProgress: { _, _, msg in
                                Task { @MainActor [weak self] in
                                    guard let self, idx < self.batchItems.count else { return }
                                    self.batchItems[idx].detail = msg
                                }
                            }
                        )
                        masksDir = mURL.path
                    } else if item.captureMode == .environment {
                        masksDir = "none"
                    }

                    if token.isCancelled { throw NativePipelineError.message("Cancelled") }
                    var tp = TrainingParams()
                    tp.apply(preset)
                    tp.exifExposure = true
                    tp.visualHullCull = (item.captureMode == .object)
                    if hasGravity { tp.gravityReg = 0.02 }

                    let metallibURL = Bundle.main.executableURL?.deletingLastPathComponent().appendingPathComponent("instantgs_metal.metallib")
                    let batchEngine = try IGSStudioEngine(metallibPath: metallibURL?.path)
                    let cfg = IGSTrainConfig()
                    cfg.sourcePath = datasetURL.path
                    cfg.outputDir = outURL.appendingPathComponent("model").path
                    cfg.iterations = UInt32(tp.iterations)
                    cfg.resolution = Int32(tp.resolution)
                    cfg.evalSplit = tp.evalSplit
                    cfg.progressive = tp.progressive
                    cfg.useMipSplatting = tp.useMipSplatting
                    cfg.useBilaGrid = tp.useBilaGrid
                    cfg.use2DGS = tp.use2DGS
                    cfg.lambdaOpacityReg = Float(tp.lambdaOpacityReg)
                    cfg.lambdaNormal = Float(tp.lambdaNormal)
                    cfg.lambdaDistort = Float(tp.lambdaDistort)
                    cfg.useMCMC = tp.useMCMC
                    cfg.mcmcCap = UInt32(tp.mcmcCap)
                    cfg.mcmcGradWeight = Float(tp.mcmcGradWeight)
                    cfg.depthsDir = depthsDir
                    cfg.depthMode = depthMode
                    cfg.lambdaDepth = Float(depthsDir.isEmpty ? 0.0 : tp.lambdaDepth)
                    cfg.masksDir = masksDir
                    cfg.useSSIM11x11 = tp.useSSIM11x11
                    cfg.annealCompactBox = tp.annealCompactBox
                    cfg.qualityPreset = UInt32(tp.qualityPreset)
                    cfg.emaFinal = tp.emaFinal
                    cfg.optPP = tp.optPP
                    cfg.exifExposure = tp.exifExposure
                    cfg.visualHullCull = tp.visualHullCull
                    cfg.gravityReg = Float(tp.gravityReg)

                    try batchEngine.startTraining(with: cfg)
                    let total = UInt32(tp.iterations)
                    var cur: UInt32 = 0
                    while cur < total && !token.isCancelled {
                        let snap = try batchEngine.stepTrainingChecked(25)
                        let stepIter = snap.iteration
                        let stepPSNR = snap.psnr
                        cur = stepIter
                        Task { @MainActor [weak self] in
                            guard let self, idx < self.batchItems.count else { return }
                            self.batchItems[idx].detail = "Training \(stepIter)/\(total) (\(String(format: "%.1f", stepPSNR)) dB)…"
                        }
                    }
                    if token.isCancelled { throw NativePipelineError.message("Cancelled") }

                    let base = item.url.deletingPathExtension().lastPathComponent
                    if exportSOG {
                        Task { @MainActor [weak self] in
                            guard let self, idx < self.batchItems.count else { return }
                            self.batchItems[idx].detail = "Exporting SOG v3…"
                        }
                        _ = try batchEngine.exportSOG(toPath: outURL.appendingPathComponent("\(base).sog").path, paletteSize: 0, decimateCount: 0)
                    }
                    if exportUSDZ {
                        Task { @MainActor [weak self] in
                            guard let self, idx < self.batchItems.count else { return }
                            self.batchItems[idx].detail = "Exporting USDZ mesh…"
                        }
                        let mcfg = IGSMeshExportConfig()
                        mcfg.resolution = 192; mcfg.maxViews = 48; mcfg.targetFaces = 40_000
                        mcfg.bakeTexture = true; mcfg.photoProject = true; mcfg.photoViews = 32; mcfg.atlasRes = 2048
                        _ = try batchEngine.exportMesh(toPath: outURL.appendingPathComponent("\(base).usdz").path, config: mcfg)
                    }
                    if exportMP4 {
                        Task { @MainActor [weak self] in
                            guard let self, idx < self.batchItems.count else { return }
                            self.batchItems[idx].detail = "Rendering 360° turntable MP4…"
                        }
                        _ = try batchEngine.exportTurntableMP4(toPath: outURL.appendingPathComponent("\(base)_turntable.mp4").path, width: 1280, height: 720, frames: 120, fps: 30)
                    }
                    if !exportSOG && !exportUSDZ && !exportMP4 {
                        Task { @MainActor [weak self] in
                            guard let self, idx < self.batchItems.count else { return }
                            self.batchItems[idx].detail = "Saving PLY checkpoint…"
                        }
                        _ = try batchEngine.exportPLYCheckpoint(toDir: outURL.path)
                    }
                    batchEngine.closeScene()
                    let dt = Date().timeIntervalSince(t0)
                    Task { @MainActor [weak self] in
                        guard let self, idx < self.batchItems.count else { return }
                        self.batchItems[idx].status = .done
                        self.batchItems[idx].elapsedSec = dt
                        self.batchItems[idx].detail = "Saved to \(outURL.lastPathComponent)"
                    }
                } catch {
                    let dt = Date().timeIntervalSince(t0)
                    let cancelled = token.isCancelled
                    Task { @MainActor [weak self] in
                        guard let self, idx < self.batchItems.count else { return }
                        self.batchItems[idx].status = cancelled ? .cancelled : .failed
                        self.batchItems[idx].elapsedSec = dt
                        self.batchItems[idx].detail = cancelled ? "Cancelled" : error.localizedDescription
                    }
                }
            }
            Task { @MainActor [weak self] in
                guard let self else { return }
                self.isRunningBatch = false
                self.batchCancelToken = nil
            }
        }
    }
}
