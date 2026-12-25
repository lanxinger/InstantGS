import SwiftUI

struct InspectEditInspectorView: View {
    @ObservedObject var vm: StudioViewModel

    var body: some View {
        let isEditing = vm.snapshot.isEditing

        VStack(spacing: 0) {
            ScrollView {
                VStack(alignment: .leading, spacing: 14) {
                    if vm.snapshot.isLiveTraining {
                        inspectorCard("Edit Mode Locked", icon: "lock.fill") {
                            Text("Hand off the live training session to Edit Scene to bake the 3D Mip filter and enable cropping, leveling, and GPU decimation.")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                            Button {
                                vm.handoffToEdit()
                            } label: {
                                Label("Hand Off to Edit Scene", systemImage: "arrow.right.circle.fill")
                                    .frame(maxWidth: .infinity)
                            }
                            .buttonStyle(.borderedProminent)
                            .tint(Color.igsAccent)
                            .foregroundStyle(.black)
                            .controlSize(.regular)
                        }
                    }

                    // Viewport display
                    inspectorCard("Viewport Controls", icon: "eye") {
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

                        if isEditing {
                            Toggle("FP16 Compact Layout (24 B/G)", isOn: Binding(
                                get: { vm.compactFP16 },
                                set: { _ in vm.toggleFP16() }
                            ))
                            .font(.caption)
                        }
                    }

                    // Scene transform
                    inspectorCard("Transform & Level", icon: "move.3d") {
                        HStack(spacing: 8) {
                            Button { vm.autoLevel() } label: {
                                Label("Auto-Level", systemImage: "level")
                                    .frame(maxWidth: .infinity)
                            }
                            Button { vm.recenter() } label: {
                                Label("Recenter", systemImage: "dot.scope")
                                    .frame(maxWidth: .infinity)
                            }
                        }
                        .controlSize(.small)
                        .disabled(!isEditing)

                        HStack(spacing: 8) {
                            Button("Scale 0.5×") { vm.scaleScene(0.5) }.frame(maxWidth: .infinity)
                            Button("Scale 2×") { vm.scaleScene(2.0) }.frame(maxWidth: .infinity)
                        }
                        .controlSize(.small)
                        .disabled(!isEditing)

                        HStack(spacing: 6) {
                            Button("Rx +90°") { vm.rotateScene(axis: 0, degrees: 90) }.frame(maxWidth: .infinity)
                            Button("Ry +90°") { vm.rotateScene(axis: 1, degrees: 90) }.frame(maxWidth: .infinity)
                            Button("Rz +90°") { vm.rotateScene(axis: 2, degrees: 90) }.frame(maxWidth: .infinity)
                        }
                        .controlSize(.small)
                        .disabled(!isEditing)
                    }

                    // Box crop
                    inspectorCard("AABB Box Crop", icon: "crop") {
                        let pad = max(0.5, vm.bounds.extent * 0.15)
                        axisSlider("X min", value: $vm.cropMinX, range: (vm.bounds.minX - pad)...vm.bounds.maxX)
                        axisSlider("X max", value: $vm.cropMaxX, range: vm.bounds.minX...(vm.bounds.maxX + pad))
                        axisSlider("Y min", value: $vm.cropMinY, range: (vm.bounds.minY - pad)...vm.bounds.maxY)
                        axisSlider("Y max", value: $vm.cropMaxY, range: vm.bounds.minY...(vm.bounds.maxY + pad))
                        axisSlider("Z min", value: $vm.cropMinZ, range: (vm.bounds.minZ - pad)...vm.bounds.maxZ)
                        axisSlider("Z max", value: $vm.cropMaxZ, range: vm.bounds.minZ...(vm.bounds.maxZ + pad))
                        Picker("", selection: $vm.keepInsideBox) {
                            Text("Keep Inside").tag(true)
                            Text("Delete Inside").tag(false)
                        }
                        .pickerStyle(.segmented)
                        Button {
                            vm.applyBoxCrop()
                        } label: {
                            Label("Apply Box Crop", systemImage: "scissors")
                                .frame(maxWidth: .infinity)
                        }
                        .controlSize(.small)
                        .disabled(!isEditing)
                    }

                    // Sphere crop
                    inspectorCard("Sphere Crop", icon: "circle.dashed") {
                        axisSlider("Radius", value: $vm.sphereRadius, range: 0.05...max(0.5, vm.bounds.extent * 1.2))
                        Picker("", selection: $vm.keepInsideSphere) {
                            Text("Keep Inside").tag(true)
                            Text("Delete Inside").tag(false)
                        }
                        .pickerStyle(.segmented)
                        Button {
                            vm.applySphereCrop()
                        } label: {
                            Label("Apply Sphere Crop", systemImage: "scissors")
                                .frame(maxWidth: .infinity)
                        }
                        .controlSize(.small)
                        .disabled(!isEditing)
                    }

                    // GPU Morton Decimation
                    inspectorCard("GPU Morton Decimation", icon: "arrow.down.right.and.arrow.up.left") {
                        infoRow("Current Splats", formatCount(Int(vm.snapshot.aliveCount)))
                        let maxT = max(1000, Int(vm.snapshot.aliveCount))
                        HStack {
                            Text("Target")
                                .font(.caption)
                            Spacer()
                            Text(formatCount(vm.decimateEditTarget))
                                .font(.caption.monospacedDigit().weight(.semibold))
                        }
                        Slider(
                            value: Binding(
                                get: { Double(min(vm.decimateEditTarget, maxT)) },
                                set: { vm.decimateEditTarget = Int($0) }
                            ),
                            in: 1000...Double(maxT),
                            step: max(500, Double(maxT) / 100.0)
                        )
                        Button {
                            vm.decimateInPlace()
                        } label: {
                            Label("Decimate Scene (GPU)", systemImage: "bolt")
                                .frame(maxWidth: .infinity)
                        }
                        .controlSize(.small)
                        .disabled(!isEditing || vm.isProcessingEdit || vm.decimateEditTarget >= vm.snapshot.aliveCount)
                    }

                    // History
                    inspectorCard("History", icon: "clock.arrow.circlepath") {
                        HStack(spacing: 8) {
                            Button { vm.undo() } label: {
                                Label("Undo", systemImage: "arrow.uturn.backward")
                                    .frame(maxWidth: .infinity)
                            }
                            .disabled(!vm.snapshot.canUndo)
                            Button { vm.redo() } label: {
                                Label("Redo", systemImage: "arrow.uturn.forward")
                                    .frame(maxWidth: .infinity)
                            }
                            .disabled(!vm.snapshot.canRedo)
                        }
                        .controlSize(.small)
                    }
                }
                .padding(14)
            }

            Divider()
            Button {
                vm.stage = .export
            } label: {
                Label("Continue to Export Studio", systemImage: "square.and.arrow.up")
                    .frame(maxWidth: .infinity)
                    .fontWeight(.semibold)
            }
            .buttonStyle(.borderedProminent)
            .tint(Color.igsAccent)
            .foregroundStyle(.black)
            .controlSize(.large)
            .padding(14)
        }
    }

    private func axisSlider(_ label: String, value: Binding<Float>, range: ClosedRange<Float>) -> some View {
        let lo = range.lowerBound
        let hi = max(lo + 0.01, range.upperBound)
        return HStack(spacing: 8) {
            Text(label)
                .font(.caption2)
                .foregroundStyle(.secondary)
                .frame(width: 40, alignment: .leading)
            Slider(value: value, in: lo...hi)
            Text(String(format: "%.2f", value.wrappedValue))
                .font(.caption2.monospacedDigit())
                .frame(width: 44, alignment: .trailing)
        }
    }
}
