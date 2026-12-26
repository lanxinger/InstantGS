import AppKit
import ImageIO
import SwiftUI

struct EmptyScreen: View {
    @ObservedObject var vm: StudioViewModel

    var body: some View {
        VStack(spacing: 16) {
            PlinthLogoView(size: 84, style: .badge)
                .padding(.bottom, 4)

            Text("Plinth Splat")
                .font(PlinthDesign.titleFont(28))
                .foregroundStyle(PlinthDesign.text)

            Text("Drop photos, a capture folder, video, or an existing .sog / .spz / .splat / .ply scene.")
                .font(PlinthDesign.bodyFont(12.5))
                .foregroundStyle(PlinthDesign.secondaryText)
                .multilineTextAlignment(.center)
                .frame(maxWidth: 460)

            if vm.isLoadingScene {
                HStack(spacing: 8) {
                    ProgressView()
                        .controlSize(.small)
                        .tint(PlinthDesign.purple)
                    Text(vm.statusMessage)
                        .font(PlinthDesign.bodyFont(12))
                        .foregroundStyle(PlinthDesign.secondaryText)
                }
                .padding(.top, 4)
            } else {
                HStack(spacing: 10) {
                    Button("Choose Photos, Video, or Scene…") {
                        vm.openPanelForInput()
                    }
                    .buttonStyle(PlinthPrimaryButtonStyle())
                    .keyboardShortcut(.defaultAction)

                    Button("Batch Queue…") {
                        vm.showBatchQueue = true
                    }
                    .buttonStyle(PlinthSecondaryButtonStyle())
                }
                .padding(.top, 6)
            }

            if !vm.localSamples.isEmpty {
                Divider()
                    .frame(maxWidth: 460)
                    .padding(.vertical, 8)

                VStack(spacing: 10) {
                    Text("WORKSPACE CAPTURES")
                        .font(PlinthDesign.bodyMediumFont(10.5))
                        .tracking(1.0)
                        .foregroundStyle(PlinthDesign.secondaryText)

                    LazyVGrid(
                        columns: [GridItem(.adaptive(minimum: 180, maximum: 240), spacing: 8)],
                        spacing: 8
                    ) {
                        ForEach(vm.localSamples.prefix(6)) { item in
                            Button {
                                vm.ingest(url: item.url)
                            } label: {
                                HStack(spacing: 8) {
                                    Image(systemName: "folder.fill")
                                        .font(.system(size: 12))
                                        .foregroundStyle(PlinthDesign.accentText)
                                    Text(item.name)
                                        .font(PlinthDesign.bodyFont(11.5))
                                        .foregroundStyle(PlinthDesign.text)
                                        .lineLimit(1)
                                        .truncationMode(.middle)
                                    Spacer(minLength: 4)
                                    PlinthBadge(text: item.kind, color: PlinthDesign.purple)
                                }
                                .padding(.horizontal, 10)
                                .padding(.vertical, 8)
                                .background(PlinthDesign.card, in: RoundedRectangle(cornerRadius: PlinthDesign.cornerRadius, style: .continuous))
                                .overlay(
                                    RoundedRectangle(cornerRadius: PlinthDesign.cornerRadius, style: .continuous)
                                        .strokeBorder(PlinthDesign.cardBorder, lineWidth: 1)
                                )
                            }
                            .buttonStyle(.plain)
                            .help("\(item.kind) · \(item.detail)")
                        }
                    }
                    .frame(maxWidth: 680)
                }
            }

            Text("COLMAP · Polycam · Record3D · Plinth HEIC / Quick Scan · Nerfstudio · Unposed Photos · Video")
                .font(PlinthDesign.bodyFont(10.5))
                .foregroundStyle(PlinthDesign.tertiaryText)
                .multilineTextAlignment(.center)
                .padding(.top, 8)
        }
        .padding(40)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(PlinthDesign.background)
    }
}

/// All photos in sequential order, styled cleanly after Gossamer's PhotoArea.
struct PhotoArea: View {
    @ObservedObject var vm: StudioViewModel

    var body: some View {
        let paths = vm.displayPhotoPaths
        let diags = vm.photoDiagnostics
        let hasDiags = !diags.isEmpty
        let problemIndices: [Int] = diags.enumerated().compactMap { $0.element.needsAttention ? $0.offset : nil }
        let usedCount = diags.filter { $0.status == .used }.count
        let doubtfulCount = diags.filter { $0.status == .doubtful }.count
        let leftOutCount = diags.filter { $0.status == .leftOut }.count
        let shownIndices: [Int] = {
            if hasDiags {
                return vm.showNeedsAttentionOnly ? problemIndices : Array(diags.indices)
            }
            return Array(paths.indices)
        }()
        let pr = vm.probe
        let hasMasks = (pr?.hasMasks == true) || !vm.preprocessedMasksDir.isEmpty
        let masksDir = (vm.showMaskOverlay && pr != nil) ? vm.effectiveMasksDirForPreview(probe: pr!) : ""

        VStack(spacing: 0) {
            HStack(spacing: 10) {
                if hasDiags {
                    PlinthSegmentedPicker(
                        selection: $vm.showNeedsAttentionOnly,
                        items: [false, true],
                        label: { $0 ? "Needs Attention \(problemIndices.count.formatted())" : "All \(diags.count.formatted())" },
                        compact: true
                    )
                    .frame(width: 220)
                    .disabled(problemIndices.isEmpty && !vm.showNeedsAttentionOnly)

                    HStack(spacing: 8) {
                        if usedCount > 0 {
                            Label("\(usedCount)", systemImage: "checkmark.circle.fill")
                                .font(PlinthDesign.monoFont(11))
                                .foregroundStyle(PlinthDesign.success)
                                .help("\(usedCount) used")
                        }
                        if doubtfulCount > 0 {
                            Label("\(doubtfulCount)", systemImage: "exclamationmark.triangle.fill")
                                .font(PlinthDesign.monoFont(11))
                                .foregroundStyle(PlinthDesign.warning)
                                .help("\(doubtfulCount) used with doubts")
                        }
                        if leftOutCount > 0 {
                            Label("\(leftOutCount)", systemImage: "xmark.circle.fill")
                                .font(PlinthDesign.monoFont(11))
                                .foregroundStyle(PlinthDesign.coral)
                                .help("\(leftOutCount) left out")
                        }
                    }
                } else {
                    Text("\(paths.count.formatted()) \(paths.count == 1 ? "photo" : "photos")")
                        .font(PlinthDesign.bodyMediumFont(12))
                        .foregroundStyle(PlinthDesign.text)
                }

                if pr?.hasSensorDepth == true {
                    PlinthBadge(text: pr?.hasMetricDepth == true ? "LiDAR" : "Depth", icon: "waveform.path.ecg", color: PlinthDesign.cyan)
                }
                if pr?.hasGravity == true {
                    PlinthBadge(text: "Gravity", icon: "level", color: PlinthDesign.accentText)
                }
                if hasMasks {
                    PlinthBadge(text: "Masks", icon: "theatermasks", color: PlinthDesign.teal)
                }
                if pr?.hasSparsePoints == true {
                    PlinthBadge(text: "Sparse PCD", icon: "circle.dotted", color: PlinthDesign.purple)
                }

                Spacer()

                if hasMasks {
                    Toggle("Mask Overlay", isOn: $vm.showMaskOverlay)
                        .toggleStyle(.checkbox)
                        .font(PlinthDesign.bodyFont(11))
                        .controlSize(.small)
                }

                if !vm.metricsHistory.isEmpty {
                    Button("Charts") {
                        vm.showChartsStrip.toggle()
                    }
                    .buttonStyle(PlinthToolbarButtonStyle(isActive: vm.showChartsStrip))
                }

                Button("Logs") {
                    vm.showLogDrawer.toggle()
                }
                .buttonStyle(PlinthToolbarButtonStyle(isActive: vm.showLogDrawer))
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 7)

            Divider()

            ScrollViewReader { reader in
                ScrollView {
                    LazyVGrid(columns: [GridItem(.adaptive(minimum: 96, maximum: 140), spacing: 6)], spacing: 6) {
                        ForEach(shownIndices, id: \.self) { idx in
                            let path = hasDiags ? diags[idx].imagePath : paths[idx]
                            let diag: PhotoDiagnosticItem? = hasDiags ? diags[idx] : nil
                            Button {
                                vm.selectPhoto(idx)
                            } label: {
                                FastThumbnailTile(
                                    path: path,
                                    masksDir: masksDir,
                                    isSelected: vm.selectedPhotoIndex == idx,
                                    longestSide: 320,
                                    diagStatus: diag?.status
                                )
                            }
                            .buttonStyle(.plain)
                            .id(idx)
                            .help(diag.map { "\($0.fileName) — \($0.statusTitle)" } ?? URL(fileURLWithPath: path).lastPathComponent)
                        }
                    }
                    .padding(10)
                }
                .onChange(of: vm.selectedPhotoIndex) { _, newIdx in
                    if let i = newIdx {
                        withAnimation(.easeInOut(duration: 0.18)) {
                            reader.scrollTo(i)
                        }
                    }
                }
            }
        }
        .background(PlinthDesign.background)
    }
}

/// Floating bottom-left preview card for the currently selected photo.
struct PhotoCard: View {
    @ObservedObject var vm: StudioViewModel
    let index: Int

    var body: some View {
        let diags = vm.photoDiagnostics
        let hasDiag = index < diags.count
        let diag = hasDiag ? diags[index] : nil
        let paths = vm.displayPhotoPaths
        let path = diag?.imagePath ?? paths[min(index, max(0, paths.count - 1))]
        let totalCount = hasDiag ? diags.count : paths.count
        let name = diag?.fileName ?? URL(fileURLWithPath: path).lastPathComponent
        let pr = vm.probe
        let masksDir = (vm.showMaskOverlay && pr != nil) ? vm.effectiveMasksDirForPreview(probe: pr!) : ""

        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 4) {
                Button {
                    vm.stepPhoto(-1)
                } label: {
                    Image(systemName: "chevron.left")
                }
                .buttonStyle(PlinthIconButtonStyle(size: 24))
                .help("Previous photo (⌘←)")

                Button {
                    vm.stepPhoto(1)
                } label: {
                    Image(systemName: "chevron.right")
                }
                .buttonStyle(PlinthIconButtonStyle(size: 24))
                .help("Next photo (⌘→)")

                Text(name)
                    .font(PlinthDesign.bodyMediumFont(11.5))
                    .lineLimit(1)
                    .truncationMode(.middle)

                Spacer(minLength: 4)

                Button {
                    vm.selectPhoto(nil)
                } label: {
                    Image(systemName: "xmark")
                }
                .buttonStyle(PlinthIconButtonStyle(size: 22))
                .keyboardShortcut(vm.isWorkingPhase ? nil : .cancelAction)
                .help("Close")
            }

            FastThumbnailTile(
                path: path,
                masksDir: masksDir,
                isSelected: false,
                longestSide: 640,
                diagStatus: diag?.status
            )
            .id(path)

            if let diag, let sym = diag.status.symbol {
                Label(diag.statusTitle, systemImage: sym)
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(diag.status.color)
                if diag.supportPoints > 0 {
                    let g = diag.exposureGain
                    let expNote = abs(g - 1.0) > 0.02
                        ? String(format: " · exposure %.2f×", g)
                        : ""
                    Text("Held in place by \(diag.supportPoints.formatted()) points\(expNote)")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
                if let adv = diag.advice {
                    Text(adv)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }

            HStack {
                Text("Photo \(index + 1) of \(totalCount)")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .monospacedDigit()
                Spacer()
                if vm.snapshot.splitGTAvailable {
                    Toggle("Split GT", isOn: $vm.splitGT)
                        .toggleStyle(.button)
                        .controlSize(.mini)
                        .onChange(of: vm.splitGT) { _, _ in vm.bumpViewport() }
                }
            }
        }
        .padding(10)
        .frame(width: 264)
        .background(.regularMaterial, in: RoundedRectangle(cornerRadius: PlinthDesign.cornerRadius, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: PlinthDesign.cornerRadius, style: .continuous)
                .strokeBorder(PlinthDesign.separator.opacity(0.55), lineWidth: 1)
        )
    }
}

struct FastThumbnailTile: View {
    let path: String
    let masksDir: String
    let isSelected: Bool
    var longestSide: Int = 320
    var diagStatus: PhotoDiagnosticStatus? = nil

    @State private var image: CGImage?
    @State private var maskImage: CGImage?
    @State private var loadedKey: String = ""

    private static let queue: OperationQueue = {
        let q = OperationQueue()
        q.name = "com.instantgs.studio.thumbnails"
        q.maxConcurrentOperationCount = 4
        q.qualityOfService = .utility
        return q
    }()

    var body: some View {
        Color.secondary.opacity(0.12)
            .aspectRatio(4 / 3, contentMode: .fit)
            .overlay {
                if let image {
                    Image(decorative: image, scale: 1)
                        .resizable()
                        .scaledToFill()
                }
                if let maskImage {
                    Image(decorative: maskImage, scale: 1)
                        .resizable()
                        .scaledToFill()
                        .colorMultiply(Color(red: 0.15, green: 0.90, blue: 0.62))
                        .opacity(0.38)
                        .blendMode(.screen)
                }
            }
            .overlay(alignment: .topTrailing) {
                if let st = diagStatus, let sym = st.symbol {
                    Image(systemName: sym)
                        .font(.system(size: 13, weight: .semibold))
                        .foregroundStyle(st.color)
                        .padding(2)
                        .background(Circle().fill(Color.black.opacity(0.65)))
                        .padding(4)
                }
            }
            .clipShape(RoundedRectangle(cornerRadius: PlinthDesign.smallCornerRadius, style: .continuous))
            .overlay {
                if isSelected {
                    RoundedRectangle(cornerRadius: PlinthDesign.smallCornerRadius, style: .continuous)
                        .strokeBorder(PlinthDesign.purple, lineWidth: 3)
                } else if maskImage != nil {
                    RoundedRectangle(cornerRadius: PlinthDesign.smallCornerRadius, style: .continuous)
                        .strokeBorder(PlinthDesign.teal.opacity(0.75), lineWidth: 1.5)
                }
            }
            .contentShape(Rectangle())
            .task(id: "\(path)|\(masksDir)|\(longestSide)") {
                let p = path
                let md = masksDir
                let maxPx = longestSide
                let key = "\(p)|\(md)|\(maxPx)"
                if loadedKey != key {
                    image = nil
                    maskImage = nil
                }
                let loaded = await withCheckedContinuation { (cont: CheckedContinuation<(CGImage?, CGImage?), Never>) in
                    Self.queue.addOperation {
                        let base = Self.loadCGThumb(path: p, maxPixel: maxPx)
                        var mThumb: CGImage? = nil
                        if !md.isEmpty {
                            let url = URL(fileURLWithPath: p)
                            let stem = url.deletingPathExtension().lastPathComponent
                            let name = url.lastPathComponent
                            let fm = FileManager.default
                            let cands = [
                                "\(md)/\(stem).png",
                                "\(md)/\(name).png",
                                "\(md)/\(stem).jpg",
                                "\(md)/\(name)",
                            ]
                            if let mPath = cands.first(where: { fm.isReadableFile(atPath: $0) }) {
                                mThumb = Self.loadCGThumb(path: mPath, maxPixel: maxPx)
                            }
                        }
                        cont.resume(returning: (base, mThumb))
                    }
                }
                guard !Task.isCancelled else { return }
                loadedKey = key
                image = loaded.0
                maskImage = loaded.1
            }
    }

    private static func loadCGThumb(path: String, maxPixel: Int) -> CGImage? {
        let url = URL(fileURLWithPath: path)
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil) else { return nil }
        let opts: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: maxPixel,
            kCGImageSourceShouldCacheImmediately: true,
        ]
        return CGImageSourceCreateThumbnailAtIndex(src, 0, opts as CFDictionary)
    }
}

// Shared Plinth sidebar helpers
func gossamerChoice<Value: Hashable>(
    _ title: String,
    _ selection: Binding<Value>,
    _ items: [Value],
    _ description: String,
    label: @escaping (Value) -> String
) -> some View {
    VStack(alignment: .leading, spacing: 6) {
        Text(title)
            .font(PlinthDesign.titleFont(13))
            .foregroundStyle(PlinthDesign.text)
        PlinthSegmentedPicker(selection: selection, items: items, label: label)
        gossamerNote(description)
    }
}

func gossamerNote(_ text: String) -> some View {
    Text(text)
        .font(PlinthDesign.bodyFont(11))
        .foregroundStyle(PlinthDesign.secondaryText)
        .fixedSize(horizontal: false, vertical: true)
}

func detailGridRow(_ name: String, _ value: String) -> some View {
    GridRow {
        Text(name)
            .font(PlinthDesign.bodyFont(11))
            .foregroundStyle(PlinthDesign.secondaryText)
        Text(value)
            .font(PlinthDesign.monoFont(11.5))
            .foregroundStyle(PlinthDesign.text)
    }
}

func inspectorCard<Content: View>(_ title: String, icon: String, @ViewBuilder content: () -> Content) -> some View {
    VStack(alignment: .leading, spacing: 10) {
        Label(title, systemImage: icon)
            .font(PlinthDesign.titleFont(13))
            .foregroundStyle(PlinthDesign.text)
        content()
    }
    .frame(maxWidth: .infinity, alignment: .leading)
}

func infoRow(_ label: String, _ value: String) -> some View {
    HStack {
        Text(label)
            .font(PlinthDesign.bodyFont(11))
            .foregroundStyle(PlinthDesign.secondaryText)
        Spacer()
        Text(value)
            .font(PlinthDesign.monoFont(11.5))
            .foregroundStyle(PlinthDesign.text)
            .lineLimit(1)
    }
}
