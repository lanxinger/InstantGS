import SwiftUI

struct ModelsManagerView: View {
    @ObservedObject var vm: StudioViewModel
    @Environment(\.dismiss) private var dismiss

    private let brewCommand = "brew install colmap glomap"
    private let pythonCommand = NativeCoreMLRunner.neuralPoseSetupCommand

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack(spacing: 10) {
                PlinthLogoView(size: 28, style: .badge)
                VStack(alignment: .leading, spacing: 2) {
                    Text("Models & Add-ons")
                        .font(PlinthDesign.titleFont(18))
                        .foregroundStyle(PlinthDesign.text)
                    Text("Optional on-device CoreML models and external tools.")
                        .font(PlinthDesign.bodyFont(11))
                        .foregroundStyle(PlinthDesign.secondaryText)
                }
                Spacer()
                Button("Refresh") {
                    vm.refreshModelAvailability()
                }
                .buttonStyle(PlinthSecondaryButtonStyle(compact: true))
                Button("Done") {
                    vm.showModelsSheet = false
                    vm.modelsSheetHighlight = nil
                    vm.modelsSheetBanner = nil
                    dismiss()
                }
                .buttonStyle(PlinthPrimaryButtonStyle(compact: true))
                .keyboardShortcut(.cancelAction)
            }

            Divider()

            ScrollView {
                VStack(alignment: .leading, spacing: 14) {
                    if let banner = vm.modelsSheetBanner, !banner.isEmpty {
                        HStack(alignment: .top, spacing: 8) {
                            Image(systemName: "info.circle.fill")
                                .foregroundStyle(PlinthDesign.accentText)
                                .padding(.top, 1)
                            Text(banner)
                                .font(PlinthDesign.bodyFont(11))
                                .foregroundStyle(PlinthDesign.text)
                                .fixedSize(horizontal: false, vertical: true)
                            Spacer(minLength: 4)
                            Button {
                                vm.modelsSheetBanner = nil
                            } label: {
                                Image(systemName: "xmark")
                                    .font(.system(size: 10, weight: .semibold))
                                    .foregroundStyle(PlinthDesign.secondaryText)
                            }
                            .buttonStyle(.plain)
                        }
                        .padding(10)
                        .background(PlinthDesign.purple.opacity(0.10), in: RoundedRectangle(cornerRadius: PlinthDesign.cornerRadius, style: .continuous))
                        .overlay(
                            RoundedRectangle(cornerRadius: PlinthDesign.cornerRadius, style: .continuous)
                                .strokeBorder(PlinthDesign.purple.opacity(0.45), lineWidth: 1)
                        )
                    }

                    // On-Device CoreML Models
                    VStack(alignment: .leading, spacing: 8) {
                        Text("ON-DEVICE COREML MODELS")
                            .font(PlinthDesign.bodyMediumFont(10.5))
                            .tracking(0.8)
                            .foregroundStyle(PlinthDesign.secondaryText)

                        ForEach(CoreMLModelKind.allCases) { kind in
                            coreMLCard(kind)
                        }

                        extraToolCard(
                            title: "VGGT-μ Rough Cameras (CoreML)",
                            subtitle: "Hybrid rough → exact cameras for up to 256 photos (100 keyframes + Vision/SfM; MIT + Meta DINOv3 License — export locally).",
                            statusText: VGGTMuRunner.isCoreMLAvailable ? "Installed" : "Local export",
                            isInstalled: VGGTMuRunner.isCoreMLAvailable,
                            command: VGGTMuRunner.localExportCommand,
                            buttonTitle: "Copy Export Command"
                        )
                    }

                    // Built-in Native Pipeline
                    VStack(alignment: .leading, spacing: 8) {
                        Text("BUILT-IN (ALWAYS AVAILABLE)")
                            .font(PlinthDesign.bodyMediumFont(10.5))
                            .tracking(0.8)
                            .foregroundStyle(PlinthDesign.secondaryText)

                        HStack(spacing: 8) {
                            builtinPill("Metal 4.1 Trainer")
                            builtinPill("Metal SfM")
                            builtinPill("Apple Vision")
                            builtinPill("HEIC & Video")
                        }
                    }

                    // Optional CLI & Python Extras
                    VStack(alignment: .leading, spacing: 8) {
                        Text("OPTIONAL CLI & PYTHON EXTRAS")
                            .font(PlinthDesign.bodyMediumFont(10.5))
                            .tracking(0.8)
                            .foregroundStyle(PlinthDesign.secondaryText)

                        let hasColmap = (vm.localTools["colmap_metal"] == true) || (vm.localTools["colmap"] == true)
                        extraToolCard(
                            title: "COLMAP / GLOMAP",
                            subtitle: "Optional desktop SfM backend for very large unordered photo sets.",
                            statusText: hasColmap ? "Installed" : "Optional",
                            isInstalled: hasColmap,
                            command: brewCommand,
                            buttonTitle: "Copy Brew Command"
                        )

                        let hasVenv = vm.hasNeuralPoseVenv
                        extraToolCard(
                            title: "Neural Pose Fallback (DA3-Pose / VGGT-1B)",
                            subtitle: "Python MPS fallback when Metal SfM under-registers sparse or glossy captures.",
                            statusText: hasVenv ? "Venv found" : "Not configured",
                            isInstalled: hasVenv,
                            command: pythonCommand,
                            buttonTitle: "Copy Setup Command"
                        )
                    }
                }
                .padding(.trailing, 2)
            }
            .scrollBounceBehavior(.basedOnSize)
        }
        .padding(18)
        .frame(width: 620, height: 530)
        .onAppear {
            vm.refreshModelAvailability()
        }
    }

    @ViewBuilder
    private func coreMLCard(_ kind: CoreMLModelKind) -> some View {
        let installedURL = vm.installedModels[kind]
        let sizeBytes = vm.installedModelSizes[kind]
        let dl = vm.downloadState(for: kind)
        let isHighlighted = (vm.modelsSheetHighlight == kind)
        let removable = installedURL.map { NativeCoreMLRunner.isRemovableModel(kind, url: $0) } ?? false

        VStack(alignment: .leading, spacing: 8) {
            HStack(alignment: .top, spacing: 10) {
                Image(systemName: kind.symbolName)
                    .font(.system(size: 16, weight: .semibold))
                    .foregroundStyle(PlinthDesign.accentText)
                    .frame(width: 24, height: 24)
                    .padding(.top, 1)

                VStack(alignment: .leading, spacing: 2) {
                    HStack(spacing: 8) {
                        Text(kind.displayName)
                            .font(PlinthDesign.titleFont(13.5))
                            .foregroundStyle(PlinthDesign.text)
                        if let installedURL {
                            let sz = sizeBytes.map { formatBytes($0) } ?? "Ready"
                            let label = NativeCoreMLRunner.isRemovableModel(kind, url: installedURL)
                                ? "Installed · \(sz)"
                                : "Custom · \(sz)"
                            PlinthBadge(text: label, icon: "checkmark.circle.fill", color: PlinthDesign.success)
                        } else {
                            PlinthBadge(text: "Not Installed", color: PlinthDesign.secondaryText)
                        }
                    }
                    Text(kind.subtitle)
                        .font(PlinthDesign.bodyFont(10.5))
                        .foregroundStyle(PlinthDesign.secondaryText)
                        .fixedSize(horizontal: false, vertical: true)
                }

                Spacer(minLength: 6)
            }

            if dl.isDownloading {
                VStack(alignment: .leading, spacing: 4) {
                    ProgressView(value: min(max(dl.progress, 0), 1))
                        .tint(PlinthDesign.purple)
                    HStack(spacing: 8) {
                        Text(dl.status.isEmpty ? "Downloading \(kind.displayName)…" : dl.status)
                            .font(PlinthDesign.bodyFont(10.5))
                            .foregroundStyle(PlinthDesign.secondaryText)
                            .lineLimit(1)
                        Spacer()
                        Button("Cancel") {
                            vm.cancelModelDownload(kind)
                        }
                        .buttonStyle(PlinthSecondaryButtonStyle(compact: true))
                    }
                }
            } else {
                HStack(spacing: 8) {
                    if let installedURL {
                        Button("Reveal in Finder") {
                            vm.revealInFinder(installedURL)
                        }
                        .buttonStyle(PlinthToolbarButtonStyle())

                        Spacer()

                        if removable {
                            Button("Remove") {
                                vm.removeModel(kind)
                            }
                            .buttonStyle(PlinthDestructiveButtonStyle(compact: true))
                            .disabled(vm.isPreprocessing || vm.isRunningTraining || vm.isLoadingScene)
                        } else {
                            Text("Managed externally")
                                .font(PlinthDesign.bodyFont(10))
                                .foregroundStyle(PlinthDesign.tertiaryText)
                        }
                    } else {
                        Spacer()
                        Button {
                            vm.downloadModel(kind)
                        } label: {
                            Label("Download (\(kind.archiveSizeMB) MB)", systemImage: "arrow.down.circle")
                        }
                        .buttonStyle(PlinthPrimaryButtonStyle(compact: true))
                        .disabled(vm.isPreprocessing)
                    }
                }
            }
        }
        .padding(12)
        .background(PlinthDesign.card, in: RoundedRectangle(cornerRadius: PlinthDesign.cornerRadius, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: PlinthDesign.cornerRadius, style: .continuous)
                .strokeBorder(isHighlighted ? PlinthDesign.purple : PlinthDesign.cardBorder, lineWidth: isHighlighted ? 2 : 1)
        )
    }

    private func extraToolCard(
        title: String,
        subtitle: String,
        statusText: String,
        isInstalled: Bool,
        command: String,
        buttonTitle: String
    ) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 8) {
                Text(title)
                    .font(PlinthDesign.titleFont(12.5))
                    .foregroundStyle(PlinthDesign.text)
                PlinthBadge(
                    text: statusText,
                    icon: isInstalled ? "checkmark.circle.fill" : nil,
                    color: isInstalled ? PlinthDesign.success : PlinthDesign.secondaryText
                )
                Spacer()
            }
            Text(subtitle)
                .font(PlinthDesign.bodyFont(10.5))
                .foregroundStyle(PlinthDesign.secondaryText)
                .fixedSize(horizontal: false, vertical: true)
            HStack(spacing: 8) {
                Text(command)
                    .font(.system(size: 10.5, design: .monospaced))
                    .foregroundStyle(PlinthDesign.text.opacity(0.85))
                    .lineLimit(1)
                    .truncationMode(.middle)
                    .padding(.horizontal, 8)
                    .padding(.vertical, 5)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(PlinthDesign.background, in: RoundedRectangle(cornerRadius: PlinthDesign.smallCornerRadius, style: .continuous))
                    .overlay(
                        RoundedRectangle(cornerRadius: PlinthDesign.smallCornerRadius, style: .continuous)
                            .strokeBorder(PlinthDesign.cardBorder, lineWidth: 1)
                    )
                Button(buttonTitle) {
                    vm.copyCommand(command, label: title)
                }
                .buttonStyle(PlinthSecondaryButtonStyle(compact: true))
            }
        }
        .padding(12)
        .background(PlinthDesign.card, in: RoundedRectangle(cornerRadius: PlinthDesign.cornerRadius, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: PlinthDesign.cornerRadius, style: .continuous)
                .strokeBorder(PlinthDesign.cardBorder, lineWidth: 1)
        )
    }

    private func builtinPill(_ text: String) -> some View {
        PlinthBadge(text: text, icon: "checkmark.circle.fill", color: PlinthDesign.success)
    }
}
