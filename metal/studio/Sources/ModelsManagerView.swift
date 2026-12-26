import SwiftUI

struct ModelsManagerView: View {
    @ObservedObject var vm: StudioViewModel
    @Environment(\.dismiss) private var dismiss
    @State private var licensePromptKind: CoreMLModelKind? = nil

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
        .frame(width: 620, height: 560)
        .onAppear {
            vm.refreshModelAvailability()
        }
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
                            if kind.requiresLicenseAcceptance {
                                licensePromptKind = kind
                            } else {
                                vm.downloadModel(kind)
                            }
                        } label: {
                            Label(
                                kind.requiresLicenseAcceptance
                                    ? "Review Terms & Download (\(kind.archiveSizeMB) MB)"
                                    : "Download (\(kind.archiveSizeMB) MB)",
                                systemImage: kind.requiresLicenseAcceptance ? "doc.text.magnifyingglass" : "arrow.down.circle"
                            )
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

struct ModelLicenseSheet: View {
    let kind: CoreMLModelKind
    let onCopyLocalExport: (() -> Void)?
    let onAccept: () -> Void
    let onCancel: () -> Void
    @State private var showLocalExport = false

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack(spacing: 10) {
                PlinthLogoView(size: 28, style: .badge)
                VStack(alignment: .leading, spacing: 2) {
                    Text(kind.licenseTitle)
                        .font(PlinthDesign.titleFont(17))
                        .foregroundStyle(PlinthDesign.text)
                    HStack(spacing: 8) {
                        Text("Please review and accept before downloading (\(kind.archiveSizeMB) MB).")
                            .font(PlinthDesign.bodyFont(11))
                            .foregroundStyle(PlinthDesign.secondaryText)
                        if kind == .vggtmu {
                            PlinthBadge(text: "Built with DINOv3", color: PlinthDesign.accentText)
                        }
                    }
                }
                Spacer()
            }

            Divider()

            ScrollView {
                VStack(alignment: .leading, spacing: 10) {
                    if kind == .vggtmu {
                        Text("This CoreML bundle packages converted weights from:")
                            .font(PlinthDesign.bodyMediumFont(11.5))
                            .foregroundStyle(PlinthDesign.text)

                        VStack(alignment: .leading, spacing: 6) {
                            bullet("VGGT-μ (davnords/VGGT-Mu) — licensed under the MIT License.")
                            bullet("DINOv3 ViT-B/16 encoder weights (facebookresearch/dinov3) — governed by and redistributed under Meta's DINOv3 License (Last Updated August 19, 2025).")
                        }

                        Text("Key terms (summary — see full upstream licenses below):")
                            .font(PlinthDesign.bodyMediumFont(11.5))
                            .foregroundStyle(PlinthDesign.text)
                            .padding(.top, 4)

                        VStack(alignment: .leading, spacing: 5) {
                            bullet("Commercial use, modification, and derivative works are permitted.")
                            bullet("Redistributing the weights or derivative weights is subject to the DINOv3 License and must include a copy of that agreement.")
                            bullet("Research publications using these weights must acknowledge DINOv3 (\"Built with DINOv3\").")
                            bullet("Use must comply with Trade Controls and applicable laws; prohibited end-uses include ITAR, military/warfare, nuclear industries, espionage, and guns or illegal weapons.")
                            bullet("Do not reverse engineer, decompile, or attempt to discover underlying components.")
                            bullet("Provided \"AS IS\" without warranties of any kind. Verbatim LICENSE-DINOV3.md, LICENSE-VGGTMU.txt, and NOTICE.txt are saved alongside the installed model.")
                        }
                    } else {
                        Text("By downloading \(kind.displayName), you agree to its upstream license terms.")
                            .font(PlinthDesign.bodyFont(11.5))
                            .foregroundStyle(PlinthDesign.text)
                    }

                    if !kind.licenseLinks.isEmpty {
                        VStack(alignment: .leading, spacing: 4) {
                            Text("Full license texts:")
                                .font(PlinthDesign.bodyMediumFont(11))
                                .foregroundStyle(PlinthDesign.secondaryText)
                            ForEach(kind.licenseLinks, id: \.label) { item in
                                Link(destination: item.url) {
                                    Label(item.label, systemImage: "arrow.up.right.square")
                                        .font(PlinthDesign.bodyFont(11))
                                }
                            }
                        }
                        .padding(.top, 4)
                    }

                    if kind == .vggtmu, let onCopyLocalExport {
                        DisclosureGroup("Export locally instead (Python)", isExpanded: $showLocalExport) {
                            HStack(spacing: 8) {
                                Text(VGGTMuRunner.localExportCommand)
                                    .font(.system(size: 10, design: .monospaced))
                                    .foregroundStyle(PlinthDesign.text.opacity(0.85))
                                    .lineLimit(2)
                                    .padding(6)
                                    .frame(maxWidth: .infinity, alignment: .leading)
                                    .background(PlinthDesign.background, in: RoundedRectangle(cornerRadius: PlinthDesign.smallCornerRadius, style: .continuous))
                                Button("Copy") {
                                    onCopyLocalExport()
                                }
                                .buttonStyle(PlinthSecondaryButtonStyle(compact: true))
                            }
                            .padding(.top, 6)
                        }
                        .font(PlinthDesign.bodyFont(11))
                        .foregroundStyle(PlinthDesign.secondaryText)
                        .padding(.top, 4)
                    }
                }
                .padding(12)
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            .background(PlinthDesign.card, in: RoundedRectangle(cornerRadius: PlinthDesign.cornerRadius, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: PlinthDesign.cornerRadius, style: .continuous)
                    .strokeBorder(PlinthDesign.cardBorder, lineWidth: 1)
            )

            HStack {
                Button("Cancel", action: onCancel)
                    .buttonStyle(PlinthSecondaryButtonStyle(compact: true))
                    .keyboardShortcut(.cancelAction)
                Spacer()
                Button(action: onAccept) {
                    Label("I Accept & Download (\(kind.archiveSizeMB) MB)", systemImage: "arrow.down.circle.fill")
                }
                .buttonStyle(PlinthPrimaryButtonStyle(compact: true))
                .keyboardShortcut(.defaultAction)
            }
        }
        .padding(18)
        .frame(width: 540, height: 470)
    }

    private func bullet(_ text: String) -> some View {
        HStack(alignment: .top, spacing: 6) {
            Text("•")
                .font(PlinthDesign.bodyFont(11))
                .foregroundStyle(PlinthDesign.secondaryText)
            Text(text)
                .font(PlinthDesign.bodyFont(11))
                .foregroundStyle(PlinthDesign.secondaryText)
                .fixedSize(horizontal: false, vertical: true)
        }
    }
}
