import SwiftUI

struct ReadySidebarView: View {
    @ObservedObject var vm: StudioViewModel

    var body: some View {
        let s = vm.snapshot
        let isOpenedScene = (vm.probe?.isTrainedScene == true)

        VStack(alignment: .leading, spacing: 14) {
            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 8) {
                    PlinthLogoView(size: 22, style: .badge)
                    Text(isOpenedScene ? (s.sceneName.isEmpty ? "Scene Ready" : s.sceneName) : "Your splat is ready")
                        .font(PlinthDesign.titleFont(18))
                        .foregroundStyle(PlinthDesign.text)
                        .lineLimit(1)
                        .truncationMode(.middle)
                }
                let camCount = max(Int(s.cameraCount), vm.displayPhotoPaths.count)
                if camCount > 0 && !isOpenedScene {
                    Text("\(Int(s.aliveCount).formatted()) splats from \(camCount.formatted()) photos")
                        .font(PlinthDesign.bodyFont(11.5))
                        .foregroundStyle(PlinthDesign.secondaryText)
                } else {
                    Text("\(Int(s.aliveCount).formatted()) splats")
                        .font(PlinthDesign.bodyFont(11.5))
                        .foregroundStyle(PlinthDesign.secondaryText)
                }
                if !isOpenedScene {
                    Text(vm.activeModeSummary)
                        .font(PlinthDesign.bodyFont(11))
                        .foregroundStyle(PlinthDesign.secondaryText)
                }
            }

            PlinthSegmentedPicker(
                selection: $vm.readyTab,
                items: Array(ReadySidebarTab.allCases),
                label: { $0.rawValue }
            )
            .onChange(of: vm.readyTab) { _, tab in
                if tab == .edit && vm.snapshot.isLiveTraining && !vm.isProcessingEdit {
                    vm.handoffToEdit()
                }
            }

            switch vm.readyTab {
            case .summary:
                summaryContent
            case .edit:
                InspectEditInspectorView(vm: vm)
            case .export:
                ExportStudioInspectorView(vm: vm)
            }
        }
        .padding(18)
        .frame(maxHeight: .infinity, alignment: .top)
    }

    @ViewBuilder
    private var summaryContent: some View {
        let s = vm.snapshot
        let isOpenedScene = (vm.probe?.isTrainedScene == true)

        Grid(alignment: .leadingFirstTextBaseline, horizontalSpacing: 12, verticalSpacing: 6) {
            if let e = vm.evalResult {
                detailGridRow("Photo match", String(format: "%.2f dB", e.trainPSNR))
                detailGridRow("Train SSIM", String(format: "%.4f", e.trainSSIM))
                if e.testViews > 0 {
                    detailGridRow("Test PSNR", String(format: "%.2f dB", e.testPSNR))
                    detailGridRow("Test SSIM", String(format: "%.4f", e.testSSIM))
                }
            } else if s.psnr > 0 {
                detailGridRow("Photo match", String(format: "%.1f dB", s.psnr))
            }
            if let lastEval = vm.evalCurveHistory.last, vm.evalResult == nil {
                detailGridRow("Test PSNR", String(format: "%.2f dB", lastEval.testPSNR))
                detailGridRow("Test SSIM", String(format: "%.4f", lastEval.testSSIM))
            }
            detailGridRow("SH degree", "L\(s.shDegree)")
            if s.elapsedSec > 0 {
                detailGridRow("Time", Duration.seconds(s.elapsedSec).formatted(.units(allowed: [.minutes, .seconds], width: .abbreviated)))
            }
            detailGridRow("Memory", String(format: "%.0f MB", s.memoryMB))
        }
        .font(.callout)

        if s.isLiveTraining {
            Button {
                vm.runEvaluation()
            } label: {
                HStack {
                    if vm.isEvaluating { ProgressView().controlSize(.small) }
                    Text(vm.isEvaluating ? "Evaluating…" : "Evaluate Train / Test")
                }
                .frame(maxWidth: .infinity)
            }
            .buttonStyle(PlinthSecondaryButtonStyle(compact: true))
            .disabled(vm.isEvaluating)
        }

        HStack(spacing: 8) {
            if !vm.metricsHistory.isEmpty {
                Toggle("Charts", isOn: $vm.showChartsStrip)
                    .toggleStyle(.checkbox)
            }
            Spacer()
            Toggle("Logs", isOn: $vm.showLogDrawer)
                .toggleStyle(.checkbox)
        }
        .font(.callout)

        Spacer()

        gossamerNote("Click a photo to look through it. Drag to orbit, pinch to zoom, scroll to pan.")

        VStack(spacing: 8) {
            Button {
                vm.readyTab = .export
            } label: {
                Text("Export…")
                    .frame(maxWidth: .infinity)
            }
            .buttonStyle(PlinthPrimaryButtonStyle())
            .keyboardShortcut(.defaultAction)

            Button {
                if s.isLiveTraining {
                    vm.handoffToEdit()
                } else {
                    vm.readyTab = .edit
                }
            } label: {
                Text("Edit Scene")
                    .frame(maxWidth: .infinity)
            }
            .buttonStyle(PlinthSecondaryButtonStyle(compact: true))
            .disabled(vm.isProcessingEdit)

            if !isOpenedScene {
                Button {
                    vm.changeSettings()
                } label: {
                    Text("Change Settings and Redo")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(PlinthSecondaryButtonStyle(compact: true))
            }

            Button {
                vm.startOver()
            } label: {
                Text("New Splat")
                    .frame(maxWidth: .infinity)
            }
            .buttonStyle(PlinthTextButtonStyle())
        }
    }
}

struct InspectEditInspectorView: View {
    @ObservedObject var vm: StudioViewModel
    @State private var showBoxCrop = false
    @State private var showSphereCrop = false

    var body: some View {
        let isEditing = vm.snapshot.isEditing

        VStack(alignment: .leading, spacing: 12) {
            ScrollView {
                VStack(alignment: .leading, spacing: 14) {
                    if vm.snapshot.isLiveTraining {
                        if vm.isProcessingEdit {
                            HStack(spacing: 8) {
                                ProgressView()
                                    .controlSize(.small)
                                    .tint(PlinthDesign.purple)
                                Text("Preparing edit scene…")
                                    .font(PlinthDesign.bodyFont(11.5))
                                    .foregroundStyle(PlinthDesign.secondaryText)
                            }
                            .padding(.vertical, 4)
                        } else {
                            VStack(alignment: .leading, spacing: 8) {
                                gossamerNote("Hand off the live session to bake the 3D Mip filter and enable cropping, leveling, and decimation.")
                                Button {
                                    vm.handoffToEdit()
                                } label: {
                                    Text("Hand Off to Edit Scene")
                                        .frame(maxWidth: .infinity)
                                }
                                .buttonStyle(PlinthPrimaryButtonStyle())
                            }
                            Divider()
                        }
                    }

                    // Viewport
                    VStack(alignment: .leading, spacing: 8) {
                        Text("Display")
                            .font(.headline)
                        HStack {
                            Text("Splat Scale")
                                .font(.caption)
                            Spacer()
                            Text(String(format: "%.2fx", vm.splatScale))
                                .font(.caption.monospacedDigit())
                        }
                        Slider(value: $vm.splatScale, in: 0.25...2.0, step: 0.05)
                            .onChange(of: vm.splatScale) { _, _ in vm.bumpViewport() }

                        HStack {
                            Text("Field of View")
                                .font(.caption)
                            Spacer()
                            Text("\(Int(vm.fovDegrees))°")
                                .font(.caption.monospacedDigit())
                        }
                        Slider(value: $vm.fovDegrees, in: 25...95, step: 1)
                            .onChange(of: vm.fovDegrees) { _, v in
                                vm.engine.setCameraFovY(Float(v))
                                vm.bumpViewport()
                            }
                    }

                    Divider()

                    // Transform & Level
                    VStack(alignment: .leading, spacing: 8) {
                        Text("Transform")
                            .font(PlinthDesign.titleFont(13))
                        HStack(spacing: 8) {
                            Button("Auto-Level") { vm.autoLevel() }.frame(maxWidth: .infinity)
                            Button("Recenter") { vm.recenter() }.frame(maxWidth: .infinity)
                        }
                        .buttonStyle(PlinthSecondaryButtonStyle(compact: true))
                        .disabled(!isEditing)

                        HStack(spacing: 8) {
                            Button("Scale 0.5×") { vm.scaleScene(0.5) }.frame(maxWidth: .infinity)
                            Button("Scale 2×") { vm.scaleScene(2.0) }.frame(maxWidth: .infinity)
                        }
                        .buttonStyle(PlinthSecondaryButtonStyle(compact: true))
                        .disabled(!isEditing)

                        HStack(spacing: 6) {
                            Button("Rx +90°") { vm.rotateScene(axis: 0, degrees: 90) }.frame(maxWidth: .infinity)
                            Button("Ry +90°") { vm.rotateScene(axis: 1, degrees: 90) }.frame(maxWidth: .infinity)
                            Button("Rz +90°") { vm.rotateScene(axis: 2, degrees: 90) }.frame(maxWidth: .infinity)
                        }
                        .buttonStyle(PlinthSecondaryButtonStyle(compact: true))
                        .disabled(!isEditing)
                    }

                    Divider()

                    DisclosureGroup("AABB Box Crop", isExpanded: $showBoxCrop) {
                        VStack(alignment: .leading, spacing: 6) {
                            let pad = max(0.5, vm.bounds.extent * 0.15)
                            axisSlider("X min", value: $vm.cropMinX, range: (vm.bounds.minX - pad)...vm.bounds.maxX)
                            axisSlider("X max", value: $vm.cropMaxX, range: vm.bounds.minX...(vm.bounds.maxX + pad))
                            axisSlider("Y min", value: $vm.cropMinY, range: (vm.bounds.minY - pad)...vm.bounds.maxY)
                            axisSlider("Y max", value: $vm.cropMaxY, range: vm.bounds.minY...(vm.bounds.maxY + pad))
                            axisSlider("Z min", value: $vm.cropMinZ, range: (vm.bounds.minZ - pad)...vm.bounds.maxZ)
                            axisSlider("Z max", value: $vm.cropMaxZ, range: vm.bounds.minZ...(vm.bounds.maxZ + pad))
                            PlinthSegmentedPicker(
                                selection: $vm.keepInsideBox,
                                items: [true, false],
                                label: { $0 ? "Keep Inside" : "Delete Inside" },
                                compact: true
                            )
                            Button("Apply Box Crop") { vm.applyBoxCrop() }
                                .frame(maxWidth: .infinity)
                                .buttonStyle(PlinthSecondaryButtonStyle(compact: true))
                                .disabled(!isEditing)
                        }
                        .padding(.top, 6)
                    }
                    .font(.subheadline.weight(.medium))

                    DisclosureGroup("Sphere Crop", isExpanded: $showSphereCrop) {
                        VStack(alignment: .leading, spacing: 6) {
                            axisSlider("Radius", value: $vm.sphereRadius, range: 0.05...max(0.5, vm.bounds.extent * 1.2))
                            PlinthSegmentedPicker(
                                selection: $vm.keepInsideSphere,
                                items: [true, false],
                                label: { $0 ? "Keep Inside" : "Delete Inside" },
                                compact: true
                            )
                            Button("Apply Sphere Crop") { vm.applySphereCrop() }
                                .frame(maxWidth: .infinity)
                                .buttonStyle(PlinthSecondaryButtonStyle(compact: true))
                                .disabled(!isEditing)
                        }
                        .padding(.top, 6)
                    }
                    .font(.subheadline.weight(.medium))

                    Divider()

                    // GPU Morton Decimation
                    VStack(alignment: .leading, spacing: 8) {
                        Text("Decimate")
                            .font(.headline)
                        let maxT = max(1000, Int(vm.snapshot.aliveCount))
                        HStack {
                            Text("Target splats")
                                .font(.caption)
                            Spacer()
                            Text(formatCount(vm.decimateEditTarget))
                                .font(.caption.monospacedDigit().weight(.medium))
                        }
                        Slider(
                            value: Binding(
                                get: { Double(min(vm.decimateEditTarget, maxT)) },
                                set: { vm.decimateEditTarget = Int($0) }
                            ),
                            in: 1000...Double(maxT),
                            step: max(500, Double(maxT) / 100.0)
                        )
                        Button("Decimate Scene (GPU)") { vm.decimateInPlace() }
                            .frame(maxWidth: .infinity)
                            .buttonStyle(PlinthSecondaryButtonStyle(compact: true))
                            .disabled(!isEditing || vm.isProcessingEdit || vm.decimateEditTarget >= vm.snapshot.aliveCount)
                    }

                    // History
                    HStack(spacing: 8) {
                        Button("Undo") { vm.undo() }
                            .frame(maxWidth: .infinity)
                            .disabled(!vm.snapshot.canUndo)
                        Button("Redo") { vm.redo() }
                            .frame(maxWidth: .infinity)
                            .disabled(!vm.snapshot.canRedo)
                    }
                    .buttonStyle(PlinthSecondaryButtonStyle(compact: true))
                }
                .padding(.trailing, 2)
            }
            .scrollBounceBehavior(.basedOnSize)

            Button {
                vm.readyTab = .export
            } label: {
                Text("Continue to Export…")
                    .frame(maxWidth: .infinity)
            }
            .buttonStyle(PlinthPrimaryButtonStyle())
        }
    }

    private func axisSlider(_ label: String, value: Binding<Float>, range: ClosedRange<Float>) -> some View {
        let lo = range.lowerBound
        let hi = max(lo + 0.01, range.upperBound)
        return HStack(spacing: 8) {
            Text(label)
                .font(.caption)
                .foregroundStyle(.secondary)
                .frame(width: 40, alignment: .leading)
            Slider(value: value, in: lo...hi)
            Text(String(format: "%.2f", value.wrappedValue))
                .font(.caption.monospacedDigit())
                .frame(width: 44, alignment: .trailing)
        }
    }
}
