import SwiftUI

struct ConfigureInspectorView: View {
    @ObservedObject var vm: StudioViewModel

    var body: some View {
        VStack(spacing: 0) {
            ScrollView {
                VStack(alignment: .leading, spacing: 14) {
                    // Presets
                    inspectorCard("Preset", icon: "wand.and.stars") {
                        LazyVGrid(columns: [GridItem(.flexible()), GridItem(.flexible())], spacing: 8) {
                            ForEach(TrainingPreset.allCases) { p in
                                Button {
                                    vm.params.apply(p)
                                } label: {
                                    VStack(alignment: .leading, spacing: 4) {
                                        HStack {
                                            Image(systemName: p.symbol)
                                                .font(.caption)
                                                .foregroundStyle(vm.params.preset == p ? Color.igsAccent : .secondary)
                                            Spacer()
                                        }
                                        Text(p.title)
                                            .font(.caption.weight(.semibold))
                                            .foregroundStyle(.primary)
                                            .lineLimit(1)
                                        Text(p.badge)
                                            .font(.caption2.monospacedDigit())
                                            .foregroundStyle(.secondary)
                                    }
                                    .padding(9)
                                    .frame(maxWidth: .infinity, alignment: .leading)
                                    .background(
                                        vm.params.preset == p ? Color.igsAccent.opacity(0.16) : Color.white.opacity(0.03),
                                        in: RoundedRectangle(cornerRadius: 10, style: .continuous)
                                    )
                                    .overlay(
                                        RoundedRectangle(cornerRadius: 10, style: .continuous)
                                            .stroke(vm.params.preset == p ? Color.igsAccent : Color.igsCardBorder, lineWidth: 1)
                                    )
                                }
                                .buttonStyle(.plain)
                            }
                        }
                        Text(vm.params.preset.summary)
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                    }

                    // Unposed / Video Pose Estimation (GLOMAP / COLMAP / Neural MPS)
                    if vm.probe?.isUnposedImages == true || vm.probe?.isVideo == true {
                        inspectorCard("Pose Estimation (SfM / Neural)", icon: "camera.metering.matrix") {
                            Picker("Backend", selection: $vm.preprocess.poseBackend) {
                                ForEach(PoseBackend.allCases) { b in
                                    Text(b.title).tag(b)
                                }
                            }
                            .font(.caption)

                            if vm.preprocess.poseBackend == .auto || vm.preprocess.poseBackend == .glomap || vm.preprocess.poseBackend == .colmap {
                                Picker("Camera Model", selection: $vm.preprocess.sfmCameraModel) {
                                    ForEach(SfMCameraModel.allCases) { m in
                                        Text(m.title).tag(m)
                                    }
                                }
                                .font(.caption2)

                                Picker("Matcher", selection: $vm.preprocess.sfmMatcher) {
                                    ForEach(SfMMatcher.allCases) { m in
                                        Text(m.title).tag(m)
                                    }
                                }
                                .font(.caption2)

                                Toggle("Shared Camera Intrinsics", isOn: $vm.preprocess.sfmSharedIntrinsics)
                                    .font(.caption)
                            }

                            if vm.preprocess.poseBackend == .da3 || vm.preprocess.poseBackend == .vggt {
                                TextField("Model override (optional)", text: $vm.preprocess.neuralModel)
                                    .textFieldStyle(.roundedBorder)
                                    .font(.caption2.monospaced())
                                Stepper("Init Points: \(formatCount(vm.preprocess.neuralMaxPoints))",
                                        value: $vm.preprocess.neuralMaxPoints, in: 20_000...500_000, step: 20_000)
                                    .font(.caption2)
                            }

                            if vm.probe?.isUnposedImages == true {
                                Toggle("Drop Blurry Outlier Photos", isOn: $vm.preprocess.sfmBlurFilter)
                                    .font(.caption)
                                Stepper("Photo Limit: \(vm.preprocess.photoMaxFrames == 0 ? "All" : "\(vm.preprocess.photoMaxFrames)")",
                                        value: $vm.preprocess.photoMaxFrames, in: 0...400, step: 25)
                                    .font(.caption2)
                            }

                            HStack(spacing: 6) {
                                toolBadge("GLOMAP", available: vm.localTools["glomap"] == true)
                                toolBadge("COLMAP", available: vm.localTools["colmap"] == true)
                                toolBadge("FFmpeg", available: vm.localTools["ffmpeg"] == true)
                            }
                        }
                    }

                    // Core schedule
                    inspectorCard("Training Schedule", icon: "timer") {
                        HStack {
                            Text("Iterations")
                                .font(.caption)
                            Spacer()
                            Text("\(vm.params.iterations)")
                                .font(.caption.monospacedDigit().weight(.semibold))
                        }
                        Slider(
                            value: Binding(
                                get: { Double(vm.params.iterations) },
                                set: { vm.params.iterations = Int($0) }
                            ),
                            in: 500...15000,
                            step: 500
                        )

                        Picker("Quality Profile", selection: $vm.params.qualityPreset) {
                            Text("Auto").tag(0)
                            Text("Fast").tag(1)
                            Text("Quality").tag(2)
                        }
                        .pickerStyle(.segmented)
                        .font(.caption)

                        Picker("Resolution", selection: $vm.params.resolution) {
                            Text("Auto").tag(-1)
                            Text("Full (-r 1)").tag(1)
                            Text("Half (-r 2)").tag(2)
                            Text("Quarter (-r 4)").tag(4)
                        }
                        .font(.caption)

                        Picker("Max SH Degree", selection: $vm.params.maxSHDegree) {
                            Text("0 (DC)").tag(0)
                            Text("1").tag(1)
                            Text("2").tag(2)
                            Text("3 (Full)").tag(3)
                        }
                        .pickerStyle(.segmented)
                        .font(.caption)

                        Toggle("Eval Holdout Split (every 8th view)", isOn: $vm.params.evalSplit)
                            .font(.caption)
                        Toggle("Progressive Coarse-to-Fine Mips", isOn: $vm.params.progressive)
                            .font(.caption)
                        Toggle("White Background", isOn: $vm.params.whiteBackground)
                            .font(.caption)
                    }

                    // Quality & Geometry
                    inspectorCard("Quality & Geometry", icon: "cube.transparent") {
                        Toggle("Mip-Splatting Anti-Aliasing", isOn: $vm.params.useMipSplatting)
                            .font(.caption)
                        Toggle("11×11 Gaussian D-SSIM Loss", isOn: $vm.params.useSSIM11x11)
                            .font(.caption)
                        Toggle("Standard-3DGS Tail Annealing (cbm → 1.0)", isOn: $vm.params.annealCompactBox)
                            .font(.caption)
                        Toggle("Bilateral Grid Exposure Correction", isOn: $vm.params.useBilaGrid)
                            .font(.caption)
                        Toggle("Linear-Light ColorMatch Pre-Pass", isOn: $vm.params.colorMatch)
                            .font(.caption)
                        Toggle("Final-Quarter Scale/Opacity EMA", isOn: $vm.params.emaFinal)
                            .font(.caption)
                        Toggle("Per-View Affine Appearance", isOn: $vm.params.useAppearance)
                            .font(.caption)
                        Toggle("Joint Camera Pose Refinement (SE3)", isOn: $vm.params.optPoses)
                            .font(.caption.weight(.medium))
                        Toggle("Per-View Principal Point (cx, cy)", isOn: $vm.params.optPP)
                            .font(.caption)
                        if vm.params.optPoses {
                            HStack {
                                Text("Pose LR")
                                    .font(.caption2)
                                Spacer()
                                Text(String(format: "%.1e", vm.params.poseLR))
                                    .font(.caption2.monospacedDigit())
                            }
                            Slider(value: $vm.params.poseLR, in: 1e-5...1e-3, step: 1e-5)
                            Stepper("Start Iter: \(vm.params.poseFromIter)",
                                    value: $vm.params.poseFromIter, in: 0...1000, step: 50)
                                .font(.caption2)
                            HStack {
                                Text("Pose Prior Reg")
                                    .font(.caption2)
                                Spacer()
                                Text(String(format: "%.1e", vm.params.poseReg))
                                    .font(.caption2.monospacedDigit())
                            }
                            Slider(value: $vm.params.poseReg, in: 0.0...1e-2, step: 1e-4)
                        }

                        Divider()

                        Toggle("2DGS Planar Surface Disks", isOn: $vm.params.use2DGS)
                            .font(.caption.weight(.medium))
                        if vm.params.use2DGS {
                            HStack {
                                Text("Normal Weight (λ_n)")
                                    .font(.caption2)
                                Spacer()
                                Text(String(format: "%.3f", vm.params.lambdaNormal))
                                    .font(.caption2.monospacedDigit())
                            }
                            Slider(value: $vm.params.lambdaNormal, in: 0.0...0.2, step: 0.005)
                            HStack {
                                Text("Depth Distortion (L2)")
                                    .font(.caption2)
                                Spacer()
                                Text(String(format: "%.1f", vm.params.lambdaDistort))
                                    .font(.caption2.monospacedDigit())
                            }
                            Slider(value: $vm.params.lambdaDistort, in: 0.0...10.0, step: 0.5)
                        }

                        Divider()

                        Toggle("Gradient-Weighted 3DGS-MCMC", isOn: $vm.params.useMCMC)
                            .font(.caption.weight(.medium))
                        if vm.params.useMCMC {
                            Stepper("Splat Cap: \(formatCount(vm.params.mcmcCap))", value: $vm.params.mcmcCap, in: 25_000...1_000_000, step: 25_000)
                                .font(.caption2)
                            HStack {
                                Text("Gradient Weight")
                                    .font(.caption2)
                                Spacer()
                                Text(String(format: "%.2f", vm.params.mcmcGradWeight))
                                    .font(.caption2.monospacedDigit())
                            }
                            Slider(value: $vm.params.mcmcGradWeight, in: 0.0...2.0, step: 0.1)
                        }
                    }

                    // Depth & Masks
                    inspectorCard("Depth & Masks", icon: "waveform.path.ecg") {
                        Toggle("Depth Supervision", isOn: $vm.params.useDepthSupervision)
                            .font(.caption)
                        if vm.params.useDepthSupervision {
                            Picker("Depth Mode", selection: $vm.params.depthMode) {
                                Text("Inverse Depth").tag(0)
                                Text("Metric (m)").tag(1)
                                Text("Pearson Depth").tag(2)
                                Text("Pearson Disp (DA3)").tag(3)
                            }
                            .font(.caption2)
                            HStack {
                                Text("Weight (λ_depth)")
                                    .font(.caption2)
                                Spacer()
                                Text(String(format: "%.2f", vm.params.lambdaDepth))
                                    .font(.caption2.monospacedDigit())
                            }
                            Slider(value: $vm.params.lambdaDepth, in: 0.01...1.0, step: 0.01)
                            TextField("Depths dir (blank = auto)", text: $vm.params.depthsDir)
                                .textFieldStyle(.roundedBorder)
                                .font(.caption2.monospaced())
                            HStack {
                                Text("Depth Scale (0 = auto)")
                                    .font(.caption2)
                                Spacer()
                                TextField("0", value: $vm.params.depthScale, format: .number)
                                    .textFieldStyle(.roundedBorder)
                                    .frame(width: 72)
                                    .font(.caption2.monospacedDigit())
                            }
                        }
                        Toggle("Lens Undistortion", isOn: $vm.params.undistort)
                            .font(.caption)
                        Toggle("Native Principal Point (cx, cy)", isOn: $vm.params.nativePrincipalPoint)
                            .font(.caption)
                        TextField("Masks dir (blank = auto, 'none' = off)", text: $vm.params.masksDir)
                            .textFieldStyle(.roundedBorder)
                            .font(.caption2.monospaced())
                        Toggle("Use Alpha Channel Masks", isOn: $vm.params.alphaMasks)
                            .font(.caption)
                        Toggle("Invert Masks", isOn: $vm.params.invertMasks)
                            .font(.caption)
                        if !vm.preprocessedMasksDir.isEmpty {
                            Label("BiRefNet masks ready", systemImage: "checkmark.circle.fill")
                                .font(.caption2)
                                .foregroundStyle(Color.igsAccent)
                        }
                        if vm.probe?.isVideo == true || vm.probe?.isUnposedImages == true {
                            Picker("Auto-Mask (BiRefNet)", selection: $vm.preprocess.autoMaskMode) {
                                ForEach(AutoMaskMode.allCases) { m in
                                    Text(m.title).tag(m)
                                }
                            }
                            .font(.caption2)
                        } else if vm.probe != nil && vm.probe?.isTrainedScene == false {
                            DisclosureGroup("Auto-Mask with BiRefNet") {
                                VStack(alignment: .leading, spacing: 8) {
                                    Picker("Preset", selection: $vm.preprocess.maskPreset) {
                                        ForEach(BiRefNetPreset.allCases) { p in
                                            Text(p.title).tag(p)
                                        }
                                    }
                                    .font(.caption2)
                                    .onChange(of: vm.preprocess.maskPreset) { _, newPreset in
                                        vm.preprocess.maskModel = newPreset.rawValue
                                        vm.preprocess.maskRes = newPreset.recommendedRes
                                    }
                                    HStack {
                                        Text("Threshold")
                                            .font(.caption2)
                                        Spacer()
                                        Text(String(format: "%.2f", vm.preprocess.maskThreshold))
                                            .font(.caption2.monospacedDigit())
                                    }
                                    Slider(value: $vm.preprocess.maskThreshold, in: 0.05...0.95, step: 0.05)
                                    Stepper("Dilate: \(vm.preprocess.maskDilatePx) px", value: $vm.preprocess.maskDilatePx, in: 0...16)
                                        .font(.caption2)
                                    Stepper("Erode: \(vm.preprocess.maskErodePx) px", value: $vm.preprocess.maskErodePx, in: 0...16)
                                        .font(.caption2)
                                    Button {
                                        vm.runBiRefNetAutoMaskOnly()
                                    } label: {
                                        let label = vm.isPreprocessing
                                            ? "Running BiRefNet…"
                                            : (vm.preprocessedMasksDir.isEmpty ? "Generate BiRefNet Masks" : "Regenerate BiRefNet Masks")
                                        Label(label, systemImage: "sparkles")
                                            .frame(maxWidth: .infinity)
                                    }
                                    .disabled(vm.isPreprocessing || vm.snapshot.isLiveTraining || vm.isRunningTraining || vm.isLoadingScene)
                                    .controlSize(.small)
                                }
                                .padding(.top, 4)
                            }
                            .font(.caption2.weight(.medium))
                        }
                        Stepper("LRU Cache: \(vm.params.lowVramMB == 0 ? "Off" : "\(vm.params.lowVramMB) MB")",
                                value: $vm.params.lowVramMB, in: 0...4096, step: 256)
                            .font(.caption2)

                        DisclosureGroup("Advanced Regularization & Batching") {
                            VStack(alignment: .leading, spacing: 8) {
                                HStack {
                                    Text("Opacity Reg (λ_op)")
                                        .font(.caption2)
                                    Spacer()
                                    Text(String(format: "%.4f", vm.params.lambdaOpacityReg))
                                        .font(.caption2.monospacedDigit())
                                }
                                Slider(value: $vm.params.lambdaOpacityReg, in: 0.0...0.05, step: 0.0005)
                                Stepper("Batch Size: \(vm.params.batchSize == 0 ? "Auto" : "\(vm.params.batchSize)")",
                                        value: $vm.params.batchSize, in: 0...8, step: 1)
                                    .font(.caption2)
                                Stepper("Test Eval Interval: \(vm.params.evalEvery == 0 ? "Off" : "every \(vm.params.evalEvery)")",
                                        value: $vm.params.evalEvery, in: 0...5000, step: 250)
                                    .font(.caption2)
                                Toggle("Save Optimizer State for Resume", isOn: $vm.params.saveResume)
                                    .font(.caption2)
                                HStack(spacing: 6) {
                                    TextField("Resume checkpoint dir/PLY (optional)", text: $vm.params.resumePath)
                                        .textFieldStyle(.roundedBorder)
                                        .font(.caption2.monospaced())
                                    Button("Browse…") {
                                        vm.chooseResumeCheckpoint()
                                    }
                                    .controlSize(.mini)
                                }
                            }
                            .padding(.top, 4)
                        }
                        .font(.caption2.weight(.medium))
                    }
                }
                .padding(14)
            }

            Divider()
            VStack(spacing: 8) {
                if let err = vm.lastError {
                    Text(err)
                        .font(.caption2)
                        .foregroundStyle(.red)
                        .lineLimit(2)
                }
                Button {
                    vm.startTraining()
                } label: {
                    let btnTitle: String = {
                        if vm.probe?.isVideo == true { return "Extract, Pose & Live Train" }
                        if vm.probe?.isUnposedImages == true { return "Estimate Poses & Live Train" }
                        return "Start Live Training"
                    }()
                    Label(btnTitle, systemImage: "play.fill")
                        .frame(maxWidth: .infinity)
                        .fontWeight(.semibold)
                }
                .buttonStyle(.borderedProminent)
                .tint(Color.igsAccent)
                .foregroundStyle(.black)
                .controlSize(.large)
                .disabled(vm.selectedURL == nil || vm.isLoadingScene || vm.isPreprocessing)
            }
            .padding(14)
        }
    }

    private func toolBadge(_ name: String, available: Bool) -> some View {
        Label(name, systemImage: available ? "checkmark.circle.fill" : "minus.circle")
            .font(.caption2.weight(.medium))
            .padding(.horizontal, 6)
            .padding(.vertical, 2)
            .background((available ? Color.igsAccent : Color.secondary).opacity(0.14), in: Capsule())
            .foregroundStyle(available ? Color.igsAccent : .secondary)
    }
}
