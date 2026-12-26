import SwiftUI

struct ConfigureInspectorView: View {
    @ObservedObject var vm: StudioViewModel
    @State private var showPoseSection = false
    @State private var showPreprocessSection = false
    @State private var showTrainingSection = false
    @State private var showDepthMaskSection = false

    var body: some View {
        let isUnposedOrVideo = (vm.probe?.isVideo == true || vm.probe?.isUnposedImages == true)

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
                if let pr = vm.probe {
                    Text(pr.detailSummary)
                        .font(PlinthDesign.bodyFont(11.5))
                        .foregroundStyle(PlinthDesign.secondaryText)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }

            // Scrollable settings
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    // Preset selector
                    VStack(alignment: .leading, spacing: 6) {
                        Text("Preset")
                            .font(PlinthDesign.titleFont(13))
                        Picker("Preset", selection: Binding(
                            get: { vm.params.preset },
                            set: { vm.params.apply($0) }
                        )) {
                            ForEach(TrainingPreset.allCases) { p in
                                Text(p.title).tag(p)
                            }
                        }
                        .pickerStyle(.menu)
                        .labelsHidden()
                        gossamerNote(vm.params.preset.summary)
                    }

                    // Image Size (segmented like Gossamer)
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

                    // Key Plinth-styled quick toggles
                    VStack(alignment: .leading, spacing: 4) {
                        Toggle("Match Color", isOn: $vm.params.colorMatch)
                            .font(PlinthDesign.bodyMediumFont(12))
                        gossamerNote("Evens out exposure and white balance between photos.")
                    }

                    VStack(alignment: .leading, spacing: 4) {
                        Toggle("Refine Principal Point", isOn: $vm.params.optPP)
                            .font(PlinthDesign.bodyMediumFont(12))
                        gossamerNote("Refines per-camera optical center (cx, cy) within ±1%.")
                    }

                    VStack(alignment: .leading, spacing: 4) {
                        Toggle("EXIF Exposure Compensation", isOn: $vm.params.exifExposure)
                            .font(PlinthDesign.bodyMediumFont(12))
                        gossamerNote("Normalizes exposure drift across iOS photos using EV100 EXIF tags.")
                    }

                    VStack(alignment: .leading, spacing: 4) {
                        Toggle("Visual-Hull Floater Culling", isOn: $vm.params.visualHullCull)
                            .font(PlinthDesign.bodyMediumFont(12))
                        gossamerNote("Prunes background floaters outside masked silhouettes during training.")
                    }

                    if vm.probe != nil && vm.probe!.viewCount > 0 && vm.probe!.viewCount < 50 {
                        gossamerNote("With fewer than 50 photos, parts of the scene may be missing or blurry.")
                    }

                    Divider()

                    // Quick Scan pose refinement toggle when built-in Metal SfM is available
                    if vm.probe?.kind == "PlinthQuickScan" && vm.localTools["colmap_sparse"] == true {
                        VStack(alignment: .leading, spacing: 4) {
                            Toggle("Refine ARKit Poses", isOn: $vm.preprocess.refineQuickScanPoses)
                                .font(PlinthDesign.bodyMediumFont(12))
                            gossamerNote("Runs Metal SIFT bundle adjustment on ARKit poses before training.")
                        }
                    }

                    // Pose Estimation (shown when video or unposed photos)
                    if isUnposedOrVideo {
                        DisclosureGroup("Pose Estimation (SfM / Neural)", isExpanded: $showPoseSection) {
                            poseEstimationControls
                                .padding(.top, 6)
                        }
                        .font(.subheadline.weight(.medium))
                    }

                    // Preprocessing (DA3 Depth & Auto-Masking)
                    if vm.probe != nil && vm.probe?.isTrainedScene == false {
                        DisclosureGroup("DA3 Depth & Auto-Masking", isExpanded: $showPreprocessSection) {
                            preprocessControls
                                .padding(.top, 6)
                        }
                        .font(.subheadline.weight(.medium))
                    }

                    // Training & Geometry
                    DisclosureGroup("Training & Geometry", isExpanded: $showTrainingSection) {
                        trainingControls
                            .padding(.top, 6)
                    }
                    .font(.subheadline.weight(.medium))

                    // Depth, Masks, Resume & Output
                    DisclosureGroup("Depth, Masks, Resume & Output", isExpanded: $showDepthMaskSection) {
                        depthMaskResumeControls
                            .padding(.top, 6)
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

                Button {
                    vm.openPanelForInput()
                } label: {
                    Text("Choose Different Input…")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(PlinthSecondaryButtonStyle(compact: true))
                .disabled(vm.isPreprocessing)

                Button {
                    vm.startOver()
                } label: {
                    Text("Remove All")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(PlinthTextButtonStyle())
                .disabled(vm.isPreprocessing)
            }
        }
        .padding(18)
        .frame(maxHeight: .infinity, alignment: .top)
        .onAppear {
            if isUnposedOrVideo {
                showPoseSection = true
            }
        }
        .onChange(of: vm.probe?.path) { _, _ in
            showPoseSection = (vm.probe?.isVideo == true || vm.probe?.isUnposedImages == true)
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
    private var poseEstimationControls: some View {
        VStack(alignment: .leading, spacing: 10) {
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
                gossamerNote("Tries Metal SfM first; automatically falls back to DA3-Pose / VGGT-1B if SfM fails or registers < \(Int(vm.preprocess.minRegFrac * 100))% (≤ 64 views).")
            }

            if vm.probe != nil && vm.probe!.viewCount > 0 && vm.probe!.viewCount <= 16 {
                gossamerNote("Sparse capture (≤ 16 photos): consider DA3-Pose or VGGT-1B for glossy or low-texture objects.")
            }

            Toggle("Turntable Capture (Mask Before Posing)", isOn: $vm.preprocess.turntableMode)
                .font(.caption.weight(.medium))
            if vm.preprocess.turntableMode {
                gossamerNote("Runs \(vm.preprocess.maskBackend.title) (or explicit masks) before posing to exclude static background features, then reuses those masks for training.")
            }

            if vm.preprocess.poseBackend == .auto || vm.preprocess.poseBackend == .colmapSparse ||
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
    private var preprocessControls: some View {
        VStack(alignment: .leading, spacing: 10) {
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
                Button("Choose…") { vm.pickCoreMLModel(forMask: false) }
                    .buttonStyle(PlinthSecondaryButtonStyle(compact: true))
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
                    Button("Choose…") { vm.pickCoreMLModel(forMask: true) }
                        .buttonStyle(PlinthSecondaryButtonStyle(compact: true))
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
            if vm.isPreprocessing {
                Button("Cancel", role: .destructive) {
                    vm.cancelPreprocess()
                }
                .buttonStyle(PlinthDestructiveButtonStyle(compact: true))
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
                in: 500...15000,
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
        }
    }

    @ViewBuilder
    private var depthMaskResumeControls: some View {
        VStack(alignment: .leading, spacing: 10) {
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

            Divider()

            Toggle("Lens Undistortion", isOn: $vm.params.undistort)
                .font(.caption)
            Toggle("Native Principal Point (cx, cy)", isOn: $vm.params.nativePrincipalPoint)
                .font(.caption)
            TextField("Masks dir (blank = auto, 'none' = off)", text: $vm.params.masksDir)
                .plinthTextFieldStyle(compact: true)
            Toggle("Alpha Channel Masks", isOn: $vm.params.alphaMasks)
                .font(.caption)
            Toggle("Invert Masks", isOn: $vm.params.invertMasks)
                .font(.caption)

            Divider()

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

    private func toolLabel(_ name: String, available: Bool) -> some View {
        Label(name, systemImage: available ? "checkmark.circle.fill" : "minus.circle")
            .font(PlinthDesign.bodyFont(10.5))
            .foregroundStyle(available ? PlinthDesign.success : PlinthDesign.secondaryText)
    }
}
