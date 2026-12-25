import SwiftUI

struct ExportStudioInspectorView: View {
    @ObservedObject var vm: StudioViewModel

    var body: some View {
        VStack(spacing: 0) {
            ScrollView {
                VStack(alignment: .leading, spacing: 14) {
                    // Destination
                    inspectorCard("Destination", icon: "folder") {
                        TextField("File base name", text: $vm.exportSelection.baseName)
                            .textFieldStyle(.roundedBorder)
                            .font(.caption.monospaced())
                        TextField("Output folder", text: $vm.exportSelection.outputDir)
                            .textFieldStyle(.roundedBorder)
                            .font(.caption2.monospaced())
                        Button("Choose Folder…") {
                            vm.chooseOutputFolder(forExport: true)
                        }
                        .controlSize(.small)
                    }

                    // Gaussian Splat formats
                    inspectorCard("Gaussian Splat Formats", icon: "sparkles") {
                        Toggle("PlayCanvas SOG v3 (.sog)", isOn: $vm.exportSelection.exportSOG)
                            .font(.caption.weight(.medium))
                        if vm.exportSelection.exportSOG {
                            Picker("SOG SH Palette", selection: $vm.exportSelection.sogPaletteSize) {
                                Text("Auto").tag(0)
                                Text("1k").tag(1024)
                                Text("4k").tag(4096)
                                Text("16k").tag(16384)
                                Text("64k").tag(65536)
                            }
                            .pickerStyle(.segmented)
                            .font(.caption2)
                        }
                        Toggle("Scaniverse SPZ v2 (.spz)", isOn: $vm.exportSelection.exportSPZ)
                            .font(.caption.weight(.medium))
                        Toggle("Web-Viewer Splat (.splat)", isOn: $vm.exportSelection.exportSplat)
                            .font(.caption.weight(.medium))
                        Toggle(vm.snapshot.isLiveTraining ? "Full Checkpoint (PLY + cameras)" : "Standard 3DGS PLY (.ply)",
                               isOn: $vm.exportSelection.exportPLY)
                            .font(.caption.weight(.medium))

                        Divider()
                        HStack {
                            Text("Optional Decimate")
                                .font(.caption2)
                            Spacer()
                            Text(vm.exportSelection.decimateTarget == 0 ? "Off" : formatCount(vm.exportSelection.decimateTarget))
                                .font(.caption2.monospacedDigit())
                        }
                        Slider(
                            value: Binding(
                                get: { Double(vm.exportSelection.decimateTarget) },
                                set: { vm.exportSelection.decimateTarget = Int($0) }
                            ),
                            in: 0...500_000,
                            step: 25_000
                        )
                    }

                    // Textured Mesh formats
                    inspectorCard("TSDF Textured Mesh", icon: "cube.fill") {
                        Toggle("Apple Quick Look (.usdz)", isOn: $vm.exportSelection.exportUSDZ)
                            .font(.caption.weight(.medium))
                        Toggle("glTF Binary (.glb)", isOn: $vm.exportSelection.exportGLB)
                            .font(.caption.weight(.medium))
                        Toggle("Wavefront OBJ (.obj)", isOn: $vm.exportSelection.exportOBJ)
                            .font(.caption.weight(.medium))

                        Divider()
                        Toggle("Photo-Projected UV Atlas (Wave 11)", isOn: $vm.exportSelection.meshPhotoProject)
                            .font(.caption)
                        Toggle("Bake Texture Atlas", isOn: $vm.exportSelection.meshBakeTexture)
                            .font(.caption)
                        Stepper("TSDF Res: \(vm.exportSelection.meshResolution)",
                                value: $vm.exportSelection.meshResolution, in: 128...384, step: 64)
                            .font(.caption2)
                        Stepper("Target Faces: \(formatCount(vm.exportSelection.meshTargetFaces))",
                                value: $vm.exportSelection.meshTargetFaces, in: 5_000...150_000, step: 5_000)
                            .font(.caption2)
                        Picker("Atlas Size", selection: $vm.exportSelection.meshAtlasRes) {
                            Text("1024").tag(1024)
                            Text("2048").tag(2048)
                            Text("4096").tag(4096)
                        }
                        .pickerStyle(.segmented)
                        .font(.caption2)
                    }

                    // Exported artifacts
                    if !vm.artifacts.isEmpty {
                        inspectorCard("Recent Outputs", icon: "shippingbox.fill") {
                            ForEach(vm.artifacts) { art in
                                VStack(alignment: .leading, spacing: 5) {
                                    HStack {
                                        Text(art.format)
                                            .font(.caption.weight(.semibold))
                                            .foregroundStyle(Color.igsAccent)
                                        Spacer()
                                        Text(formatBytes(art.sizeBytes))
                                            .font(.caption2.monospacedDigit())
                                            .foregroundStyle(.secondary)
                                    }
                                    Text(art.summary)
                                        .font(.caption2)
                                        .foregroundStyle(.secondary)
                                    HStack(spacing: 6) {
                                        Button("Quick Look") { vm.previewArtifact(art.url) }
                                        Button("Finder") { vm.revealInFinder(art.url) }
                                        Button("Copy") { vm.copyPath(art.url) }
                                        Spacer()
                                        Text(String(format: "%.2fs", art.elapsedSec))
                                            .font(.caption2.monospacedDigit())
                                            .foregroundStyle(.tertiary)
                                    }
                                    .controlSize(.mini)
                                }
                                .padding(8)
                                .background(Color.white.opacity(0.035), in: RoundedRectangle(cornerRadius: 8, style: .continuous))
                            }
                        }
                    }
                }
                .padding(14)
            }

            Divider()
            VStack(spacing: 8) {
                if !vm.exportStatusText.isEmpty {
                    HStack(spacing: 6) {
                        if vm.isExporting { ProgressView().controlSize(.small) }
                        Text(vm.exportStatusText)
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                        Spacer()
                    }
                }
                Button {
                    vm.runSelectedExports()
                } label: {
                    Label(vm.isExporting ? "Exporting…" : "Export Selected Formats",
                          systemImage: "square.and.arrow.up.fill")
                        .frame(maxWidth: .infinity)
                        .fontWeight(.semibold)
                }
                .buttonStyle(.borderedProminent)
                .tint(Color.igsAccent)
                .foregroundStyle(.black)
                .controlSize(.large)
                .disabled(!vm.hasScene || vm.isExporting)
            }
            .padding(14)
        }
    }
}
