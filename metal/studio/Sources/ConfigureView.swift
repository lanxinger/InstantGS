import SwiftUI

struct ConfigureInspectorView: View {
    @ObservedObject var vm: StudioViewModel
    @State private var showAdvanced = false
    @State private var showCalibrationSection = false
    @State private var showPoseSection = false
    @State private var showDepthMaskSection = false
    @State private var showTrainingSection = false
    @State private var licensePromptKind: CoreMLModelKind? = nil

    var body: some View {
        let pr = vm.probe
        let isUnposedOrVideo = (pr?.isVideo == true || pr?.isUnposedImages == true)
        let supportsTurntable = isUnposedOrVideo || pr?.kind == "PlinthQuickScan"
        let hasMasks = pr.map {
            let explicit = vm.params.masksDir.trimmingCharacters(in: .whitespacesAndNewlines)
            if explicit == "none" { return false }
            return $0.hasMasks || !vm.effectiveMasksDirForPreview(probe: $0).isEmpty
        } ?? !vm.preprocessedMasksDir.isEmpty

        VStack(alignment: .leading, spacing: 14) {
            // Header
            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 8) {
                    PlinthLogoView(size: 22, style: .badge)
                    Text(headerTitle)
                        .font(PlinthDesign.titleFont(18))
                        .foregroundStyle(PlinthDesign.text)
                        .lineLimit(1)
                        .truncationMode(.middle)
                }
                if let pr {
                    Text(pr.detailSummary)
                        .font(PlinthDesign.bodyFont(11.5))
                        .foregroundStyle(PlinthDesign.secondaryText)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }

            // Scrollable settings
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    // 1. Capture Type (Object vs Environment, with Turntable option under Object)
                    VStack(alignment: .leading, spacing: 8) {
                        Text("Capture Type")
                            .font(PlinthDesign.titleFont(13))
                            .foregroundStyle(PlinthDesign.text)
                        PlinthSegmentedPicker(
                            selection: Binding(
                                get: { vm.captureMode },
                                set: { vm.applyCaptureMode($0) }
                            ),
                            items: Array(CaptureMode.allCases),
                            label: { $0.title }
                        )
                        .disabled(vm.isPreprocessing)
                        gossamerNote(vm.captureMode.description)

                        if vm.captureMode == .object {
                            VStack(alignment: .leading, spacing: 6) {
                                Toggle("Turntable capture", isOn: $vm.preprocess.turntableMode)
                                    .font(PlinthDesign.bodyMediumFont(12))
                                    .disabled(!supportsTurntable || vm.isPreprocessing)
                                gossamerNote(
                                    !supportsTurntable
                                        ? "Already posed — foreground masks applied during training."
                                        : (vm.preprocess.turntableMode
                                            ? "Masks background before estimating poses."
                                            : "Uses full background to align photos, then masks during training.")
                                )

                                VStack(alignment: .leading, spacing: 6) {
                                    Button {
                                        vm.runBiRefNetAutoMaskOnly()
                                    } label: {
                                        let title = vm.isPreprocessing
                                            ? "Generating Masks…"
                                            : (hasMasks ? "Regenerate Masks" : "Preview Masks")
                                        Text(title)
                                            .frame(maxWidth: .infinity)
                                    }
                                    .buttonStyle(PlinthSecondaryButtonStyle(compact: true))
                                    .disabled(vm.isPreprocessing || pr?.isVideo == true || vm.snapshot.isLiveTraining || vm.isRunningTraining || vm.isLoadingScene)

                                    if hasMasks {
                                        let readyText = vm.lastMaskBackendLabel.isEmpty
                                            ? "Masks ready"
                                            : "Masks ready (\(vm.lastMaskBackendLabel))"
                                        Label(readyText, systemImage: "checkmark.circle.fill")
                                            .font(PlinthDesign.bodyFont(11))
                                            .foregroundStyle(PlinthDesign.success)
                                    }

                                    modelDownloadControl(for: .biRefNet)
                                }
                            }
                            .padding(.top, 2)
                        }
                    }

                    // 2. Quality (Quick 3K / Standard 15K / High Quality 30K)
                    VStack(alignment: .leading, spacing: 6) {
                        Text("Quality")
                            .font(PlinthDesign.titleFont(13))
                            .foregroundStyle(PlinthDesign.text)
                        PlinthSegmentedPicker(
                            selection: Binding(
                                get: { vm.params.preset },
                                set: { vm.params.apply($0) }
                            ),
                            items: Array(TrainingPreset.allCases),
                            label: { $0.title }
                        )
                        gossamerNote("\(vm.params.preset.badge) — \(vm.params.preset.summary)")
                    }

                    // 3. Video Frames (only when input is video)
                    if pr?.isVideo == true {
                        VStack(alignment: .leading, spacing: 6) {
                            HStack {
                                Text("Video Frames")
                                    .font(PlinthDesign.titleFont(13))
                                    .foregroundStyle(PlinthDesign.text)
                                Spacer()
                                Text("\(vm.preprocess.maxFrames)")
                                    .font(PlinthDesign.monoFont(11.5))
                                    .foregroundStyle(PlinthDesign.secondaryText)
                            }
                            Slider(
                                value: Binding(
                                    get: { Double(min(300, max(30, vm.preprocess.maxFrames))) },
                                    set: { vm.preprocess.maxFrames = Int($0) }
                                ),
                                in: 30...300,
                                step: 10
                            )
                            gossamerNote("Motion-spaced sharp frames extracted from video.")
                        }
                    }

                    if let pr, pr.viewCount > 0 && pr.viewCount < 50 {
                        gossamerNote("With fewer than 50 photos, parts of the scene may be missing or blurry.")
                    }

                    Divider()

                    // Single collapsed Advanced Settings group preserving all power-user controls
                    DisclosureGroup("Advanced Settings", isExpanded: $showAdvanced) {
                        VStack(alignment: .leading, spacing: 12) {
                            Button {
                                vm.openModelsSheet()
                            } label: {
                                Label("Manage Models & Add-ons…", systemImage: "square.and.arrow.down")
                                    .frame(maxWidth: .infinity)
                            }
                            .buttonStyle(PlinthSecondaryButtonStyle(compact: true))

                            DisclosureGroup("Resolution & Calibration", isExpanded: $showCalibrationSection) {
                                calibrationControls
                                    .padding(.top, 6)
                            }
                            .font(.subheadline.weight(.medium))

                            if isUnposedOrVideo || pr?.kind == "PlinthQuickScan" {
                                DisclosureGroup("Pose Estimation (SfM / Neural)", isExpanded: $showPoseSection) {
                                    poseEstimationControls
                                        .padding(.top, 6)
                                }
                                .font(.subheadline.weight(.medium))
                            }

                            if pr != nil && pr?.isTrainedScene == false {
                                DisclosureGroup("Masking & Depth", isExpanded: $showDepthMaskSection) {
                                    maskingAndDepthControls
                                        .padding(.top, 6)
                                }
                                .font(.subheadline.weight(.medium))
                            }

                            DisclosureGroup("Training & Geometry", isExpanded: $showTrainingSection) {
                                trainingControls
                                    .padding(.top, 6)
                            }
                            .font(.subheadline.weight(.medium))
                        }
                        .padding(.top, 8)
                    }
                    .font(.subheadline.weight(.medium))
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(.trailing, 2)
            }
            .scrollBounceBehavior(.basedOnSize)

            // Pinned bottom actions
            VStack(spacing: 8) {
                if let err = vm.lastError {
                    Text(err)
                        .font(PlinthDesign.bodyFont(11))
                        .foregroundStyle(PlinthDesign.coral)
                        .lineLimit(2)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }

                Button {
                    vm.startTraining()
                } label: {
                    Text(primaryButtonTitle)
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(PlinthPrimaryButtonStyle())
                .keyboardShortcut(.defaultAction)
                .disabled(vm.selectedURL == nil || vm.isLoadingScene || vm.isPreprocessing)

                if vm.isPreprocessing {
                    Button("Cancel", role: .destructive) {
                        vm.cancelPreprocess()
                    }
                    .buttonStyle(PlinthDestructiveButtonStyle(compact: true))
                    .frame(maxWidth: .infinity)
                }

                Button {
                    vm.openPanelForInput()
                } label: {
                    Text("Change Input")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(PlinthTextButtonStyle())
                .disabled(vm.isPreprocessing)
            }
        }
        .padding(18)
        .frame(maxHeight: .infinity, alignment: .top)
        .sheet(item: $licensePromptKind) { kind in
            ModelLicenseSheet(
                kind: kind,
                onCopyLocalExport: kind == .vggtmu ? {
                    vm.copyCommand(VGGTMuRunner.localExportCommand, label: kind.displayName)
                } : nil,
                onAccept: {
                    licensePromptKind = nil
                    vm.acceptLicenseAndDownload(kind)
                },
                onCancel: {
                    licensePromptKind = nil
                }
            )
        }
    }

    private var headerTitle: String {
        guard let pr = vm.probe else { return "Configure" }
        if pr.viewCount > 0 && !pr.isVideo {
            return "\(pr.viewCount.formatted()) \(pr.viewCount == 1 ? "photo" : "photos")"
        }
        return URL(fileURLWithPath: pr.path).lastPathComponent
    }

    private var imageSizeNote: String {
        switch vm.params.resolution {
        case 4: return "Fastest preview at quarter resolution."
        case 2: return "Balanced speed and detail at half resolution."
        case 1: return "Full native resolution for sharpest results."
        default: return "Caps longest side at 1600 px automatically."
        }
    }

    private var primaryButtonTitle: String {
        if vm.probe?.isVideo == true { return "Extract & Make Splat" }
        if vm.probe?.isUnposedImages == true { return "Pose & Make Splat" }
        return "Make Splat"
    }

    @ViewBuilder
    private var calibrationControls: some View {
        VStack(alignment: .leading, spacing: 10) {
            gossamerChoice(
                "Image Size",
                $vm.params.resolution,
                [4, 2, 1, -1],
                imageSizeNote
            ) { r in
                switch r {
                case 4: return "Quarter"
                case 2: return "Half"
                case 1: return "Full"
                default: return "Auto"
                }
            }

            Toggle("Match Color", isOn: $vm.params.colorMatch)
                .font(.caption)
            gossamerNote("Evens out exposure and white balance between photos.")

            Toggle("Refine Principal Point", isOn: $vm.params.optPP)
                .font(.caption)
            gossamerNote("Refines per-camera optical center (cx, cy) within ±1%.")

            Toggle("EXIF Exposure Compensation", isOn: $vm.params.exifExposure)
                .font(.caption)
            gossamerNote("Normalizes exposure drift across iOS photos using EV100 EXIF tags.")

            Toggle("Visual-Hull Floater Culling", isOn: $vm.params.visualHullCull)
                .font(.caption)
            gossamerNote("Prunes background floaters outside masked silhouettes during training.")

            Divider()

            Text("Output Directory")
                .font(PlinthDesign.bodyMediumFont(11))
                .foregroundStyle(PlinthDesign.secondaryText)
            TextField("Output path", text: $vm.params.outputDir)
                .plinthTextFieldStyle(compact: true)
            Button("Choose Folder…") {
                vm.chooseOutputFolder(forExport: false)
            }
            .buttonStyle(PlinthSecondaryButtonStyle(compact: true))
        }
    }

    @ViewBuilder
    private var poseEstimationControls: some View {
        VStack(alignment: .leading, spacing: 10) {
            if vm.probe?.kind == "PlinthQuickScan" && vm.localTools["colmap_sparse"] == true {
                Toggle("Refine ARKit Poses", isOn: $vm.preprocess.refineQuickScanPoses)
                    .font(.caption.weight(.medium))
                gossamerNote("Runs Metal SIFT bundle adjustment on ARKit poses before training.")
                Divider()
            }

            if vm.probe?.isVideo == true {
                HStack {
                    Text("Sample FPS")
                        .font(.caption)
                    Spacer()
                    Text(String(format: "%.1f", vm.preprocess.videoFPS))
                        .font(.caption.monospacedDigit())
                }
                Slider(value: $vm.preprocess.videoFPS, in: 0.5...6.0, step: 0.5)
                Stepper("Max frames: \(vm.preprocess.maxFrames)", value: $vm.preprocess.maxFrames, in: 20...400, step: 10)
                    .font(.caption)
                Divider()
            }

            Picker("Backend", selection: $vm.preprocess.poseBackend) {
                ForEach(PoseBackend.allCases) { b in
                    Text(b.title).tag(b)
                }
            }
            .font(.caption)

            if vm.preprocess.poseBackend == .auto {
                gossamerNote("Tries Metal SfM first (with Vision pairs on unordered sets > 32); automatically falls back to DA3-Pose / VGGT-1B if SfM fails or registers < \(Int(vm.preprocess.minRegFrac * 100))% (≤ 64 views).")
            }

            if vm.preprocess.poseBackend == .vggtmuHybrid {
                modelDownloadControl(for: .vggtmu)
            }

            if vm.probe != nil && vm.probe!.viewCount > 0 && vm.probe!.viewCount <= 16 {
                gossamerNote("Sparse capture (≤ 16 photos): consider VGGT-μ Hybrid, DA3-Pose, or VGGT-1B for glossy or low-texture objects.")
            }

            if vm.preprocess.poseBackend == .auto || vm.preprocess.poseBackend == .colmapSparse ||
                vm.preprocess.poseBackend == .vggtmuHybrid ||
                vm.preprocess.poseBackend == .colmapMetal || vm.preprocess.poseBackend == .glomap ||
                vm.preprocess.poseBackend == .colmap {
                Picker("Camera Model", selection: $vm.preprocess.sfmCameraModel) {
                    ForEach(SfMCameraModel.allCases) { m in
                        Text(m.title).tag(m)
                    }
                }
                .font(.caption)

                Picker("Matcher", selection: $vm.preprocess.sfmMatcher) {
                    ForEach(SfMMatcher.allCases) { m in
                        Text(m.title).tag(m)
                    }
                }
                .font(.caption)

                Toggle("Shared Camera Intrinsics", isOn: $vm.preprocess.sfmSharedIntrinsics)
                    .font(.caption)

                if vm.preprocess.sfmSharedIntrinsics {
                    Toggle("Multi-Lens EXIF Grouping", isOn: $vm.preprocess.sfmMultiLensGrouping)
                        .font(.caption)
                }

                Toggle("In-SfM Principal Point (cx, cy)", isOn: $vm.preprocess.sfmRefinePrincipalPoint)
                    .font(.caption)

                Toggle("Outlier Pose Retry", isOn: $vm.preprocess.sfmPoseRetry)
                    .font(.caption)
            }

            if vm.preprocess.poseBackend == .da3 || vm.preprocess.poseBackend == .vggt {
                TextField("Model override (optional)", text: $vm.preprocess.neuralModel)
                    .plinthTextFieldStyle(compact: true)
                Stepper("Init Points: \(formatCount(vm.preprocess.neuralMaxPoints))",
                        value: $vm.preprocess.neuralMaxPoints, in: 20_000...500_000, step: 20_000)
                    .font(.caption)
            }

            if vm.probe?.isUnposedImages == true {
                Toggle("Drop Blurry Outlier Photos", isOn: $vm.preprocess.sfmBlurFilter)
                    .font(.caption)
                Stepper("Photo Limit: \(vm.preprocess.photoMaxFrames == 0 ? "All" : "\(vm.preprocess.photoMaxFrames)")",
                        value: $vm.preprocess.photoMaxFrames, in: 0...400, step: 25)
                    .font(.caption)
            }

            HStack(spacing: 8) {
                toolLabel("Native", available: vm.localTools["native_pipeline"] ?? true)
                toolLabel("Metal SfM", available: vm.localTools["colmap_sparse"] == true)
                toolLabel("colmap-metal", available: vm.localTools["colmap_metal"] == true)
                toolLabel("Vision", available: vm.localTools["vision_mask"] ?? true)
            }
        }
    }

    @ViewBuilder
    private var maskingAndDepthControls: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Auto-Masking")
                .font(.caption.weight(.semibold))
                .foregroundStyle(.secondary)
            PlinthSegmentedPicker(
                selection: $vm.preprocess.maskBackend,
                items: Array(MaskBackend.allCases),
                label: { $0.title },
                compact: true
            )
            gossamerNote(
                vm.preprocess.maskBackend == .birefnet
                    ? "High-precision BiRefNet matting (CoreML .mlpackage when set, else PyTorch MPS, or Apple Vision fallback)."
                    : "Built-in macOS Vision foreground masking on Apple Neural Engine — fast, zero downloads, zero Python."
            )
            if vm.preprocess.maskBackend == .birefnet {
                HStack(spacing: 6) {
                    TextField("BiRefNet CoreML .mlpackage (optional)", text: $vm.preprocess.maskCoremlPath)
                        .plinthTextFieldStyle(compact: true)
                        .onChange(of: vm.preprocess.maskCoremlPath) { _, _ in
                            vm.refreshBiRefNetAvailability()
                        }
                    Button("Choose…") { vm.pickCoreMLModel(forMask: true) }
                        .buttonStyle(PlinthSecondaryButtonStyle(compact: true))
                }
                if !vm.hasBiRefNetCoreML || vm.isDownloadingBiRefNet {
                    modelDownloadControl(for: .biRefNet)
                }
            }
            if vm.probe?.isVideo == true || vm.probe?.isUnposedImages == true {
                Picker("Auto-Mask", selection: $vm.preprocess.autoMaskMode) {
                    ForEach(AutoMaskMode.allCases) { m in
                        Text(m.title).tag(m)
                    }
                }
                .font(.caption)
            }
            if vm.preprocess.maskBackend == .birefnet {
                Picker("Preset", selection: $vm.preprocess.maskPreset) {
                    ForEach(BiRefNetPreset.allCases) { p in
                        Text(p.title).tag(p)
                    }
                }
                .font(.caption)
                .onChange(of: vm.preprocess.maskPreset) { _, newPreset in
                    vm.preprocess.maskModel = newPreset.rawValue
                    vm.preprocess.maskRes = newPreset.recommendedRes
                }
                TextField("Model ID", text: $vm.preprocess.maskModel)
                    .plinthTextFieldStyle(compact: true)
                PlinthSegmentedPicker(
                    selection: $vm.preprocess.maskRes,
                    items: [512, 1024, 2048],
                    label: { "\($0)" },
                    compact: true
                )
            }
            HStack {
                Text("Threshold")
                    .font(.caption)
                Spacer()
                Text(String(format: "%.2f", vm.preprocess.maskThreshold))
                    .font(.caption.monospacedDigit())
            }
            Slider(value: $vm.preprocess.maskThreshold, in: 0.05...0.95, step: 0.05)
            Stepper("Dilate: \(vm.preprocess.maskDilatePx) px", value: $vm.preprocess.maskDilatePx, in: 0...16)
                .font(.caption)
            Stepper("Erode: \(vm.preprocess.maskErodePx) px", value: $vm.preprocess.maskErodePx, in: 0...16)
                .font(.caption)
            TextField("Masks dir (blank = auto, 'none' = off)", text: $vm.params.masksDir)
                .plinthTextFieldStyle(compact: true)
            Toggle("Alpha Channel Masks", isOn: $vm.params.alphaMasks)
                .font(.caption)
            Toggle("Invert Masks", isOn: $vm.params.invertMasks)
                .font(.caption)
            if !vm.preprocessedMasksDir.isEmpty {
                let readyName = vm.lastMaskBackendLabel.isEmpty ? "Foreground" : vm.lastMaskBackendLabel
                Label("\(readyName) masks ready", systemImage: "checkmark.circle.fill")
                    .font(PlinthDesign.bodyFont(11))
                    .foregroundStyle(PlinthDesign.success)
            }
            if vm.probe?.isVideo == false && vm.probe?.isUnposedImages == false {
                Button {
                    vm.runBiRefNetAutoMaskOnly()
                } label: {
                    let backendName = vm.preprocess.maskBackend.title
                    let label = vm.isPreprocessing
                        ? "Running \(backendName)…"
                        : (vm.preprocessedMasksDir.isEmpty ? "Generate \(backendName) Masks" : "Regenerate \(backendName) Masks")
                    Label(label, systemImage: "sparkles")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(PlinthSecondaryButtonStyle(compact: true))
                .disabled(vm.isPreprocessing || vm.snapshot.isLiveTraining || vm.isRunningTraining || vm.isLoadingScene)
            }

            Divider()

            Text("Zero-LiDAR Depth (DA3)")
                .font(.caption.weight(.semibold))
                .foregroundStyle(.secondary)
            Picker("Mode", selection: $vm.preprocess.monoDepthMode) {
                ForEach(MonoDepthMode.allCases) { m in
                    Text(m.title).tag(m)
                }
            }
            .font(.caption)
            TextField("Model ID", text: $vm.preprocess.depthModel)
                .plinthTextFieldStyle(compact: true)
            HStack(spacing: 6) {
                TextField("CoreML .mlpackage (optional)", text: $vm.preprocess.coremlPath)
                    .plinthTextFieldStyle(compact: true)
                    .onChange(of: vm.preprocess.coremlPath) { _, _ in
                        vm.refreshModelAvailability()
                    }
                Button("Choose…") { vm.pickCoreMLModel(forMask: false) }
                    .buttonStyle(PlinthSecondaryButtonStyle(compact: true))
            }
            if !vm.hasDA3CoreML || vm.isDownloading(.da3Depth) {
                modelDownloadControl(for: .da3Depth)
            } else {
                Label("Depth Anything 3 CoreML ready", systemImage: "cpu")
                    .font(PlinthDesign.bodyFont(10.5))
                    .foregroundStyle(PlinthDesign.secondaryText)
            }
            if !vm.preprocessedDepthsDir.isEmpty {
                Label("Depth maps ready", systemImage: "checkmark.circle.fill")
                    .font(PlinthDesign.bodyFont(11))
                    .foregroundStyle(PlinthDesign.success)
            } else if vm.probe?.isVideo == false && vm.probe?.isUnposedImages == false {
                Button {
                    vm.runDA3MonoDepthOnly()
                } label: {
                    Label(vm.isPreprocessing ? "Running DA3…" : "Generate DA3 Depths", systemImage: "sparkles")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(PlinthSecondaryButtonStyle(compact: true))
                .disabled(vm.isPreprocessing || vm.snapshot.isLiveTraining || vm.isRunningTraining || vm.isLoadingScene)
            }

            Divider()

            Toggle("Depth Supervision", isOn: $vm.params.useDepthSupervision)
                .font(.caption)
            if vm.params.useDepthSupervision {
                Picker("Depth Mode", selection: $vm.params.depthMode) {
                    Text("Inverse").tag(0)
                    Text("Metric (m)").tag(1)
                    Text("Pearson").tag(2)
                    Text("Pearson Disp").tag(3)
                }
                .font(.caption)
                HStack {
                    Text("Weight (λ_depth)")
                        .font(.caption)
                    Spacer()
                    Text(String(format: "%.2f", vm.params.lambdaDepth))
                        .font(.caption.monospacedDigit())
                }
                Slider(value: $vm.params.lambdaDepth, in: 0.01...1.0, step: 0.01)
                TextField("Depths dir (blank = auto)", text: $vm.params.depthsDir)
                    .plinthTextFieldStyle(compact: true)
                HStack {
                    Text("Depth Scale (0 = auto)")
                        .font(.caption)
                    Spacer()
                    TextField("0", value: $vm.params.depthScale, format: .number)
                        .plinthTextFieldStyle(compact: true)
                        .frame(width: 72)
                }
            }
        }
    }

    @ViewBuilder
    private var trainingControls: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text("Iterations")
                    .font(.caption)
                Spacer()
                Text("\(vm.params.iterations)")
                    .font(.caption.monospacedDigit().weight(.medium))
            }
            Slider(
                value: Binding(
                    get: { Double(vm.params.iterations) },
                    set: { vm.params.iterations = Int($0) }
                ),
                in: 500...30_000,
                step: 500
            )

            PlinthSegmentedPicker(
                selection: $vm.params.qualityPreset,
                items: [0, 1, 2],
                label: { $0 == 0 ? "Auto" : ($0 == 1 ? "Fast" : "Quality") },
                compact: true
            )

            PlinthSegmentedPicker(
                selection: $vm.params.maxSHDegree,
                items: [0, 1, 2, 3],
                label: { "SH \($0)" },
                compact: true
            )

            Toggle("Eval Holdout Split (every 8th)", isOn: $vm.params.evalSplit)
                .font(.caption)
            Toggle("Progressive Mips", isOn: $vm.params.progressive)
                .font(.caption)
            Toggle("White Background", isOn: $vm.params.whiteBackground)
                .font(.caption)

            Divider()

            Toggle("Mip-Splatting Anti-Aliasing", isOn: $vm.params.useMipSplatting)
                .font(.caption)
            Toggle("11×11 Gaussian D-SSIM", isOn: $vm.params.useSSIM11x11)
                .font(.caption)
            Toggle("Tail Annealing (cbm → 1.0)", isOn: $vm.params.annealCompactBox)
                .font(.caption)
            Toggle("Bilateral Grid Exposure", isOn: $vm.params.useBilaGrid)
                .font(.caption)
            Toggle("Per-View Affine Appearance", isOn: $vm.params.useAppearance)
                .font(.caption)
            Toggle("Final-Quarter Scale/Opacity EMA", isOn: $vm.params.emaFinal)
                .font(.caption)

            Toggle("Joint Camera Pose (SE3)", isOn: $vm.params.optPoses)
                .font(.caption.weight(.medium))
            if vm.params.optPoses {
                HStack {
                    Text("Pose LR")
                        .font(.caption)
                    Spacer()
                    Text(String(format: "%.1e", vm.params.poseLR))
                        .font(.caption.monospacedDigit())
                }
                Slider(value: $vm.params.poseLR, in: 1e-5...1e-3, step: 1e-5)
                Stepper("Start Iter: \(vm.params.poseFromIter)",
                        value: $vm.params.poseFromIter, in: 0...1000, step: 50)
                    .font(.caption)
                HStack {
                    Text("Pose Prior Reg")
                        .font(.caption)
                    Spacer()
                    Text(String(format: "%.1e", vm.params.poseReg))
                        .font(.caption.monospacedDigit())
                }
                Slider(value: $vm.params.poseReg, in: 0.0...1e-2, step: 1e-4)
                if vm.probe?.hasGravity == true {
                    HStack {
                        Text("Gravity Prior")
                            .font(.caption)
                        Spacer()
                        Text(String(format: "%.3f", vm.params.gravityReg))
                            .font(.caption.monospacedDigit())
                    }
                    Slider(value: $vm.params.gravityReg, in: 0.0...0.2, step: 0.005)
                }
            }

            Divider()

            Toggle("2DGS Planar Surface Disks", isOn: $vm.params.use2DGS)
                .font(.caption.weight(.medium))
            if vm.params.use2DGS {
                HStack {
                    Text("Normal Weight (λ_n)")
                        .font(.caption)
                    Spacer()
                    Text(String(format: "%.3f", vm.params.lambdaNormal))
                        .font(.caption.monospacedDigit())
                }
                Slider(value: $vm.params.lambdaNormal, in: 0.0...0.2, step: 0.005)
                HStack {
                    Text("Depth Distortion (L2)")
                        .font(.caption)
                    Spacer()
                    Text(String(format: "%.1f", vm.params.lambdaDistort))
                        .font(.caption.monospacedDigit())
                }
                Slider(value: $vm.params.lambdaDistort, in: 0.0...10.0, step: 0.5)
            }

            Toggle("Gradient-Weighted 3DGS-MCMC", isOn: $vm.params.useMCMC)
                .font(.caption.weight(.medium))
            if vm.params.useMCMC {
                Stepper("Splat Cap: \(formatCount(vm.params.mcmcCap))", value: $vm.params.mcmcCap, in: 25_000...1_000_000, step: 25_000)
                    .font(.caption)
                HStack {
                    Text("Gradient Weight")
                        .font(.caption)
                    Spacer()
                    Text(String(format: "%.2f", vm.params.mcmcGradWeight))
                        .font(.caption.monospacedDigit())
                }
                Slider(value: $vm.params.mcmcGradWeight, in: 0.0...2.0, step: 0.1)
            }

            Divider()

            Toggle("Lens Undistortion", isOn: $vm.params.undistort)
                .font(.caption)
            Toggle("Native Principal Point (cx, cy)", isOn: $vm.params.nativePrincipalPoint)
                .font(.caption)
            Stepper("LRU Cache: \(vm.params.lowVramMB == 0 ? "Off" : "\(vm.params.lowVramMB) MB")",
                    value: $vm.params.lowVramMB, in: 0...4096, step: 256)
                .font(.caption)
            HStack {
                Text("Opacity Reg (λ_op)")
                    .font(.caption)
                Spacer()
                Text(String(format: "%.4f", vm.params.lambdaOpacityReg))
                    .font(.caption.monospacedDigit())
            }
            Slider(value: $vm.params.lambdaOpacityReg, in: 0.0...0.05, step: 0.0005)
            Stepper("Batch Size: \(vm.params.batchSize == 0 ? "Auto" : "\(vm.params.batchSize)")",
                    value: $vm.params.batchSize, in: 0...8, step: 1)
                .font(.caption)
            Stepper("Test Eval: \(vm.params.evalEvery == 0 ? "Off" : "every \(vm.params.evalEvery)")",
                    value: $vm.params.evalEvery, in: 0...5000, step: 250)
                .font(.caption)

            Divider()

            Toggle("Save Optimizer State for Resume", isOn: $vm.params.saveResume)
                .font(.caption)
            HStack(spacing: 6) {
                TextField("Resume dir / PLY", text: $vm.params.resumePath)
                    .plinthTextFieldStyle(compact: true)
                Button("Browse…") {
                    vm.chooseResumeCheckpoint()
                }
                .buttonStyle(PlinthSecondaryButtonStyle(compact: true))
            }
        }
    }

    @ViewBuilder
    private func modelDownloadControl(for kind: CoreMLModelKind) -> some View {
        let dl = vm.downloadState(for: kind)
        let isInstalled = vm.installedModels[kind] != nil
        if dl.isDownloading {
            VStack(alignment: .leading, spacing: 4) {
                ProgressView(value: min(max(dl.progress, 0), 1))
                    .tint(PlinthDesign.purple)
                HStack(spacing: 6) {
                    Text(dl.status.isEmpty ? "Downloading \(kind.displayName)…" : dl.status)
                        .font(PlinthDesign.bodyFont(10.5))
                        .foregroundStyle(PlinthDesign.secondaryText)
                        .lineLimit(1)
                        .truncationMode(.tail)
                    Spacer()
                    Button("Cancel") {
                        vm.cancelModelDownload(kind)
                    }
                    .buttonStyle(PlinthToolbarButtonStyle())
                }
            }
        } else if !isInstalled {
            VStack(alignment: .leading, spacing: 3) {
                Button {
                    if kind.requiresLicenseAcceptance {
                        licensePromptKind = kind
                    } else {
                        vm.downloadModel(kind)
                    }
                } label: {
                    Label(
                        kind.requiresLicenseAcceptance
                            ? "Review Terms & Download (\(kind.archiveSizeMB) MB)"
                            : "Download \(kind.displayName) (\(kind.archiveSizeMB) MB)",
                        systemImage: kind.requiresLicenseAcceptance ? "doc.text.magnifyingglass" : "arrow.down.circle"
                    )
                    .frame(maxWidth: .infinity)
                }
                .buttonStyle(PlinthSecondaryButtonStyle(compact: true))
                .disabled(vm.isPreprocessing)
                if kind == .biRefNet {
                    gossamerNote("Optional — uses Apple Vision until downloaded.")
                } else if kind == .da3Depth {
                    gossamerNote("Optional — adds zero-LiDAR depth supervision on-device.")
                } else {
                    gossamerNote("MIT + Meta DINOv3 License — rough cameras on ≤ 100 keyframes (≤ 256 photos via Vision + SfM).")
                }
            }
        } else {
            if kind == .vggtmu {
                gossamerNote("VGGT-μ CoreML ready (zero-Python): rough cameras on up to 100 keyframes (up to 256 photos via Vision + incremental SfM) → joint BA.")
            } else {
                Label("\(kind.displayName) ready", systemImage: "cpu")
                    .font(PlinthDesign.bodyFont(10.5))
                    .foregroundStyle(PlinthDesign.secondaryText)
            }
        }
    }

    private func toolLabel(_ name: String, available: Bool) -> some View {
        Label(name, systemImage: available ? "checkmark.circle.fill" : "minus.circle")
            .font(PlinthDesign.bodyFont(10.5))
            .foregroundStyle(available ? PlinthDesign.success : PlinthDesign.secondaryText)
    }
}
