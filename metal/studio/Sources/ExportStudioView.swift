import SwiftUI

struct ExportStudioInspectorView: View {
    @ObservedObject var vm: StudioViewModel
    @State private var showExportOptions = false
    @State private var showMeshOptions = false

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            ScrollView {
                VStack(alignment: .leading, spacing: 14) {
                    // Destination
                    VStack(alignment: .leading, spacing: 6) {
                        Text("Destination")
                            .font(PlinthDesign.titleFont(13))
                        TextField("File base name", text: $vm.exportSelection.baseName)
                            .plinthTextFieldStyle(compact: true)
                        TextField("Output folder", text: $vm.exportSelection.outputDir)
                            .plinthTextFieldStyle(compact: true)
                        Button("Choose Folder…") {
                            vm.chooseOutputFolder(forExport: true)
                        }
                        .buttonStyle(PlinthSecondaryButtonStyle(compact: true))
                    }

                    Divider()

                    // Splat formats
                    VStack(alignment: .leading, spacing: 8) {
                        Text("Splat Formats")
                            .font(PlinthDesign.titleFont(13))
                        Toggle("PlayCanvas SOG v3 (.sog)", isOn: $vm.exportSelection.exportSOG)
                            .font(PlinthDesign.bodyFont(11.5))
                        Toggle("Scaniverse SPZ v2 (.spz)", isOn: $vm.exportSelection.exportSPZ)
                            .font(.callout)
                        Toggle("Web-Viewer Splat (.splat)", isOn: $vm.exportSelection.exportSplat)
                            .font(.callout)
                        Toggle(vm.snapshot.isLiveTraining ? "Checkpoint (PLY + cameras)" : "Standard 3DGS (.ply)",
                               isOn: $vm.exportSelection.exportPLY)
                            .font(.callout)

                        DisclosureGroup("Export Options", isExpanded: $showExportOptions) {
                            VStack(alignment: .leading, spacing: 8) {
                                if vm.exportSelection.exportSOG {
                                    Text("SOG Palette Size")
                                        .font(.caption)
                                        .foregroundStyle(.secondary)
                                    PlinthSegmentedPicker(
                                        selection: $vm.exportSelection.sogPaletteSize,
                                        items: [0, 1024, 4096, 16384, 65536],
                                        label: {
                                            switch $0 {
                                            case 1024: return "1k"
                                            case 4096: return "4k"
                                            case 16384: return "16k"
                                            case 65536: return "64k"
                                            default: return "Auto"
                                            }
                                        },
                                        compact: true
                                    )
                                }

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
                            .padding(.top, 6)
                        }
                        .font(.caption.weight(.medium))
                    }

                    Divider()

                    // Textured Mesh formats
                    VStack(alignment: .leading, spacing: 8) {
                        Text("Textured Mesh")
                            .font(PlinthDesign.titleFont(13))
                        Toggle("Apple Quick Look (.usdz)", isOn: $vm.exportSelection.exportUSDZ)
                            .font(.callout)
                        Toggle("glTF Binary (.glb)", isOn: $vm.exportSelection.exportGLB)
                            .font(.callout)
                        Toggle("Wavefront OBJ (.obj)", isOn: $vm.exportSelection.exportOBJ)
                            .font(.callout)

                        if vm.exportSelection.exportUSDZ || vm.exportSelection.exportGLB || vm.exportSelection.exportOBJ {
                            DisclosureGroup("Mesh Options", isExpanded: $showMeshOptions) {
                                VStack(alignment: .leading, spacing: 8) {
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
                                    PlinthSegmentedPicker(
                                        selection: $vm.exportSelection.meshAtlasRes,
                                        items: [1024, 2048, 4096],
                                        label: { "\($0)" },
                                        compact: true
                                    )
                                }
                                .padding(.top, 6)
                            }
                            .font(.caption.weight(.medium))
                        }
                    }

                    Divider()

                    // Turntable Video
                    VStack(alignment: .leading, spacing: 8) {
                        Text("Turntable Preview Video")
                            .font(PlinthDesign.titleFont(13))
                        Toggle("360° Turntable Video (.mp4)", isOn: $vm.exportSelection.exportMP4)
                            .font(PlinthDesign.bodyFont(11.5))
                        if vm.exportSelection.exportMP4 {
                            PlinthSegmentedPicker(
                                selection: $vm.exportSelection.mp4Resolution,
                                items: [720, 1080],
                                label: { "\($0)p" },
                                compact: true
                            )
                            PlinthSegmentedPicker(
                                selection: $vm.exportSelection.mp4Seconds,
                                items: [4, 6, 8],
                                label: { "\($0)s" },
                                compact: true
                            )
                        }
                    }

                    // Recent outputs
                    if !vm.artifacts.isEmpty {
                        Divider()
                        VStack(alignment: .leading, spacing: 8) {
                            Text("Recent Outputs")
                                .font(PlinthDesign.titleFont(13))
                            ForEach(vm.artifacts) { art in
                                VStack(alignment: .leading, spacing: 4) {
                                    HStack {
                                        PlinthBadge(text: art.format, color: PlinthDesign.purple)
                                        Spacer()
                                        Text(formatBytes(art.sizeBytes))
                                            .font(PlinthDesign.monoFont(11))
                                            .foregroundStyle(PlinthDesign.secondaryText)
                                    }
                                    Text(art.summary)
                                        .font(PlinthDesign.bodyFont(10.5))
                                        .foregroundStyle(PlinthDesign.secondaryText)
                                    HStack(spacing: 6) {
                                        Button("Quick Look") { vm.previewArtifact(art.url) }
                                        Button("Finder") { vm.revealInFinder(art.url) }
                                        Button("Copy") { vm.copyPath(art.url) }
                                        Spacer()
                                        Text(String(format: "%.2fs", art.elapsedSec))
                                            .font(PlinthDesign.monoFont(10))
                                            .foregroundStyle(PlinthDesign.tertiaryText)
                                    }
                                    .buttonStyle(PlinthToolbarButtonStyle())
                                }
                                .padding(8)
                                .background(PlinthDesign.card, in: RoundedRectangle(cornerRadius: PlinthDesign.cornerRadius, style: .continuous))
                                .overlay(RoundedRectangle(cornerRadius: PlinthDesign.cornerRadius, style: .continuous).strokeBorder(PlinthDesign.cardBorder, lineWidth: 1))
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
                        if vm.isExporting { ProgressView().controlSize(.small).tint(PlinthDesign.purple) }
                        Text(vm.exportStatusText)
                            .font(PlinthDesign.bodyFont(11))
                            .foregroundStyle(PlinthDesign.secondaryText)
                        Spacer()
                    }
                }
                Button {
                    vm.runSelectedExports()
                } label: {
                    Text(vm.isExporting ? "Exporting…" : "Export Selected Formats")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(PlinthPrimaryButtonStyle())
                .disabled(!vm.hasScene || vm.isExporting)
            }
        }
    }
}
