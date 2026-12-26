import SwiftUI

struct ExportStudioInspectorView: View {
    @ObservedObject var vm: StudioViewModel
    @State private var showMeshOptions = true

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            ScrollView {
                VStack(alignment: .leading, spacing: 14) {
                    // Destination
                    VStack(alignment: .leading, spacing: 6) {
                        Text("Destination")
                            .font(.headline)
                        TextField("File base name", text: $vm.exportSelection.baseName)
                            .textFieldStyle(.roundedBorder)
                            .font(.callout.monospaced())
                        TextField("Output folder", text: $vm.exportSelection.outputDir)
                            .textFieldStyle(.roundedBorder)
                            .font(.caption.monospaced())
                        Button("Choose Folder…") {
                            vm.chooseOutputFolder(forExport: true)
                        }
                        .controlSize(.small)
                    }

                    Divider()

                    // Splat formats
                    VStack(alignment: .leading, spacing: 8) {
                        Text("Splat Formats")
                            .font(.headline)
                        Toggle("PlayCanvas SOG v3 (.sog)", isOn: $vm.exportSelection.exportSOG)
                            .font(.callout)
                        if vm.exportSelection.exportSOG {
                            Picker("SOG SH Palette", selection: $vm.exportSelection.sogPaletteSize) {
                                Text("Auto").tag(0)
                                Text("1k").tag(1024)
                                Text("4k").tag(4096)
                                Text("16k").tag(16384)
                                Text("64k").tag(65536)
                            }
                            .pickerStyle(.segmented)
                            .font(.caption)
                        }
                        Toggle("Scaniverse SPZ v2 (.spz)", isOn: $vm.exportSelection.exportSPZ)
                            .font(.callout)
                        Toggle("Web-Viewer Splat (.splat)", isOn: $vm.exportSelection.exportSplat)
                            .font(.callout)
                        Toggle(vm.snapshot.isLiveTraining ? "Checkpoint (PLY + cameras)" : "Standard 3DGS (.ply)",
                               isOn: $vm.exportSelection.exportPLY)
                            .font(.callout)

                        HStack {
                            Text("Optional Decimate")
                                .font(.caption)
                            Spacer()
                            Text(vm.exportSelection.decimateTarget == 0 ? "Off" : formatCount(vm.exportSelection.decimateTarget))
                                .font(.caption.monospacedDigit())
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

                    Divider()

                    // Textured Mesh formats
                    DisclosureGroup("TSDF Textured Mesh", isExpanded: $showMeshOptions) {
                        VStack(alignment: .leading, spacing: 8) {
                            Toggle("Apple Quick Look (.usdz)", isOn: $vm.exportSelection.exportUSDZ)
                                .font(.callout)
                            Toggle("glTF Binary (.glb)", isOn: $vm.exportSelection.exportGLB)
                                .font(.callout)
                            Toggle("Wavefront OBJ (.obj)", isOn: $vm.exportSelection.exportOBJ)
                                .font(.callout)

                            Toggle("Photo-Projected UV Atlas", isOn: $vm.exportSelection.meshPhotoProject)
                                .font(.caption)
                            Toggle("Bake Texture Atlas", isOn: $vm.exportSelection.meshBakeTexture)
                                .font(.caption)
                            Stepper("TSDF Res: \(vm.exportSelection.meshResolution)",
                                    value: $vm.exportSelection.meshResolution, in: 128...384, step: 64)
                                .font(.caption)
                            Stepper("Target Faces: \(formatCount(vm.exportSelection.meshTargetFaces))",
                                    value: $vm.exportSelection.meshTargetFaces, in: 5_000...150_000, step: 5_000)
                                .font(.caption)
                            Picker("Atlas Size", selection: $vm.exportSelection.meshAtlasRes) {
                                Text("1024").tag(1024)
                                Text("2048").tag(2048)
                                Text("4096").tag(4096)
                            }
                            .pickerStyle(.segmented)
                            .font(.caption)
                        }
                        .padding(.top, 6)
                    }
                    .font(.subheadline.weight(.medium))

                    Divider()

                    // Turntable Video
                    VStack(alignment: .leading, spacing: 8) {
                        Text("Turntable Preview Video")
                            .font(.headline)
                        Toggle("360° Turntable Video (.mp4)", isOn: $vm.exportSelection.exportMP4)
                            .font(.callout)
                        if vm.exportSelection.exportMP4 {
                            Picker("Video Res", selection: $vm.exportSelection.mp4Resolution) {
                                Text("720p").tag(720)
                                Text("1080p").tag(1080)
                            }
                            .pickerStyle(.segmented)
                            .font(.caption)
                            Picker("Duration", selection: $vm.exportSelection.mp4Seconds) {
                                Text("4s").tag(4)
                                Text("6s").tag(6)
                                Text("8s").tag(8)
                            }
                            .pickerStyle(.segmented)
                            .font(.caption)
                        }
                    }

                    // Recent outputs
                    if !vm.artifacts.isEmpty {
                        Divider()
                        VStack(alignment: .leading, spacing: 8) {
                            Text("Recent Outputs")
                                .font(.headline)
                            ForEach(vm.artifacts) { art in
                                VStack(alignment: .leading, spacing: 4) {
                                    HStack {
                                        Text(art.format)
                                            .font(.caption.weight(.semibold))
                                        Spacer()
                                        Text(formatBytes(art.sizeBytes))
                                            .font(.caption.monospacedDigit())
                                            .foregroundStyle(.secondary)
                                    }
                                    Text(art.summary)
                                        .font(.caption)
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
                                .background(Color.igsCard, in: RoundedRectangle(cornerRadius: 8))
                                .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.igsCardBorder, lineWidth: 1))
                            }
                        }
                    }
                }
                .padding(.trailing, 2)
            }
            .scrollBounceBehavior(.basedOnSize)

            VStack(spacing: 8) {
                if !vm.exportStatusText.isEmpty {
                    HStack(spacing: 6) {
                        if vm.isExporting { ProgressView().controlSize(.small) }
                        Text(vm.exportStatusText)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                        Spacer()
                    }
                }
                Button {
                    vm.runSelectedExports()
                } label: {
                    Text(vm.isExporting ? "Exporting…" : "Export Selected Formats")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent)
                .tint(.blue)
                .controlSize(.large)
                .disabled(!vm.hasScene || vm.isExporting)
            }
        }
    }
}
