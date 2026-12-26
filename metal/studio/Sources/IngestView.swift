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

                    Button("Models & Add-ons…") {
                        vm.openModelsSheet()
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
        let masksDir = pr.map { vm.effectiveMasksDirForPreview(probe: $0) } ?? ""
        let hasMasks = !masksDir.isEmpty || (pr?.hasMasks == true && vm.captureMode == .object)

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

                if !masksDir.isEmpty {
                    PlinthSegmentedPicker(
                        selection: $vm.maskPreviewMode,
                        items: Array(MaskPreviewMode.allCases),
                        label: { $0.rawValue },
                        compact: true
                    )
                    .frame(width: 174)
                }

                if !vm.metricsHistory.isEmpty {
                    Toggle("Charts", isOn: $vm.showChartsStrip)
                        .toggleStyle(PlinthToolbarToggleStyle())
                }

                Toggle("Logs", isOn: $vm.showLogDrawer)
                    .toggleStyle(PlinthToolbarToggleStyle())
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
                                    diagStatus: diag?.status,
                                    maskPreviewMode: vm.maskPreviewMode,
                                    masksRevision: vm.masksRevision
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
        let masksDir = pr.map { vm.effectiveMasksDirForPreview(probe: $0) } ?? ""

        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 4) {
                Button("Previous Photo", systemImage: "chevron.left") {
                    vm.stepPhoto(-1)
                }
                .labelStyle(.iconOnly)
                .buttonStyle(PlinthIconButtonStyle(size: 24))
                .help("Previous photo (⌘←)")

                Button("Next Photo", systemImage: "chevron.right") {
                    vm.stepPhoto(1)
                }
                .labelStyle(.iconOnly)
                .buttonStyle(PlinthIconButtonStyle(size: 24))
                .help("Next photo (⌘→)")

                Text(name)
                    .font(PlinthDesign.bodyMediumFont(11.5))
                    .lineLimit(1)
                    .truncationMode(.middle)

                Spacer(minLength: 4)

                Button("Close", systemImage: "xmark") {
                    vm.selectPhoto(nil)
                }
                .labelStyle(.iconOnly)
                .buttonStyle(PlinthIconButtonStyle(size: 22))
                .keyboardShortcut(vm.isWorkingPhase ? nil : .cancelAction)
                .help("Close")
            }

            FastThumbnailTile(
                path: path,
                masksDir: masksDir,
                isSelected: false,
                longestSide: 640,
                diagStatus: diag?.status,
                maskPreviewMode: vm.maskPreviewMode,
                masksRevision: vm.masksRevision
            )
            .id("\(path)|\(vm.maskPreviewMode.rawValue)|\(vm.masksRevision)")

            if !masksDir.isEmpty {
                PlinthSegmentedPicker(
                    selection: $vm.maskPreviewMode,
                    items: Array(MaskPreviewMode.allCases),
                    label: { $0.rawValue },
                    compact: true
                )
            }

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

/// Full-viewport pre-training inspector for inspecting photos, cutouts, and masks clearly.
struct PreTrainingPhotoPreview: View {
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
        let masksDir = pr.map { vm.effectiveMasksDirForPreview(probe: $0) } ?? ""

        VStack(spacing: 0) {
            HStack(spacing: 8) {
                Button("Previous Photo", systemImage: "chevron.left") {
                    vm.stepPhoto(-1)
                }
                .labelStyle(.iconOnly)
                .buttonStyle(PlinthIconButtonStyle(size: 26))
                .help("Previous photo (⌘←)")

                Button("Next Photo", systemImage: "chevron.right") {
                    vm.stepPhoto(1)
                }
                .labelStyle(.iconOnly)
                .buttonStyle(PlinthIconButtonStyle(size: 26))
                .help("Next photo (⌘→)")

                Text(name)
                    .font(PlinthDesign.bodyMediumFont(12))
                    .foregroundStyle(.white.opacity(0.92))
                    .lineLimit(1)
                    .truncationMode(.middle)

                Text("\(index + 1) of \(totalCount)")
                    .font(PlinthDesign.monoFont(11))
                    .foregroundStyle(.white.opacity(0.55))

                Spacer()

                if !masksDir.isEmpty {
                    PlinthSegmentedPicker(
                        selection: $vm.maskPreviewMode,
                        items: Array(MaskPreviewMode.allCases),
                        label: { $0.rawValue },
                        compact: true
                    )
                    .frame(width: 186)
                }

                Button("Close Preview", systemImage: "xmark") {
                    vm.selectPhoto(nil)
                }
                .labelStyle(.iconOnly)
                .buttonStyle(PlinthIconButtonStyle(size: 26))
                .keyboardShortcut(.cancelAction)
                .help("Close preview")
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 8)
            .background(Color.black.opacity(0.32))

            if vm.isPreprocessing && vm.isMaskingPreview {
                HStack(spacing: 10) {
                    if let frac = vm.preprocessingProgress {
                        ProgressView(value: min(max(frac, 0), 1))
                            .tint(PlinthDesign.purple)
                            .frame(width: 140)
                    } else {
                        ProgressView()
                            .controlSize(.small)
                            .tint(PlinthDesign.purple)
                    }
                    Text(vm.statusMessage)
                        .font(PlinthDesign.bodyFont(11))
                        .foregroundStyle(.white.opacity(0.88))
                        .lineLimit(1)
                        .truncationMode(.tail)
                    Spacer()
                    Button("Stop") {
                        vm.cancelPreprocess()
                    }
                    .buttonStyle(PlinthDestructiveButtonStyle(compact: true))
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 6)
                .background(Color.black.opacity(0.45))
            }

            GeometryReader { _ in
                FastThumbnailTile(
                    path: path,
                    masksDir: masksDir,
                    isSelected: false,
                    longestSide: 1400,
                    diagStatus: diag?.status,
                    maskPreviewMode: vm.maskPreviewMode,
                    masksRevision: vm.masksRevision,
                    contentMode: .fit,
                    aspectRatio: nil
                )
                .padding(18)
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            }
        }
        .background(PlinthDesign.viewportBackground)
    }
}

struct FastThumbnailTile: View {
    let path: String
    let masksDir: String
    let isSelected: Bool
    var longestSide: Int = 320
    var diagStatus: PhotoDiagnosticStatus? = nil
    var maskPreviewMode: MaskPreviewMode = .photo
    var masksRevision: UInt64 = 0
    var contentMode: ContentMode = .fill
    var aspectRatio: CGFloat? = 4 / 3

    @State private var image: CGImage?
    @State private var loadedKey: String = ""

    private static let queue: OperationQueue = {
        let q = OperationQueue()
        q.name = "com.instantgs.studio.thumbnails"
        q.maxConcurrentOperationCount = 4
        q.qualityOfService = .utility
        return q
    }()

    var body: some View {
        Group {
            if let aspectRatio {
                Color.secondary.opacity(0.12)
                    .aspectRatio(aspectRatio, contentMode: .fit)
                    .overlay { renderedImage }
                    .clipShape(RoundedRectangle(cornerRadius: PlinthDesign.smallCornerRadius, style: .continuous))
                    .overlay(alignment: .topTrailing) { diagBadge }
                    .overlay { selectionBorder }
            } else {
                ZStack {
                    renderedImage
                }
                .clipShape(RoundedRectangle(cornerRadius: PlinthDesign.smallCornerRadius, style: .continuous))
                .overlay(alignment: .topTrailing) { diagBadge }
            }
        }
        .contentShape(Rectangle())
        .task(id: "\(path)|\(masksDir)|\(longestSide)|\(maskPreviewMode.rawValue)|\(masksRevision)") {
            let p = path
            let md = masksDir
            let maxPx = longestSide
            let mode = maskPreviewMode
            let rev = masksRevision
            let key = "\(p)|\(md)|\(maxPx)|\(mode.rawValue)|\(rev)"
            if loadedKey != key {
                image = nil
            }
            let loaded = await withCheckedContinuation { (cont: CheckedContinuation<CGImage?, Never>) in
                Self.queue.addOperation {
                    if md.isEmpty || mode == .photo {
                        cont.resume(returning: Self.loadCGThumb(path: p, maxPixel: maxPx))
                        return
                    }
                    let mPath = Self.resolveMaskPath(imagePath: p, masksDir: md)
                    let mThumb = mPath.flatMap { Self.loadCGThumb(path: $0, maxPixel: maxPx) }
                    if mode == .mask {
                        cont.resume(returning: mThumb ?? Self.loadCGThumb(path: p, maxPixel: maxPx))
                        return
                    }
                    // .cutout
                    guard let base = Self.loadCGThumb(path: p, maxPixel: maxPx) else {
                        cont.resume(returning: nil)
                        return
                    }
                    guard let mThumb else {
                        cont.resume(returning: base)
                        return
                    }
                    cont.resume(returning: Self.compositeCutout(image: base, mask: mThumb) ?? base)
                }
            }
            guard !Task.isCancelled else { return }
            loadedKey = key
            image = loaded
        }
    }

    @ViewBuilder
    private var renderedImage: some View {
        if let image {
            Image(decorative: image, scale: 1)
                .resizable()
                .aspectRatio(contentMode: contentMode)
        }
    }

    @ViewBuilder
    private var diagBadge: some View {
        if let st = diagStatus, let sym = st.symbol {
            Image(systemName: sym)
                .font(.system(size: 13, weight: .semibold))
                .foregroundStyle(st.color)
                .padding(2)
                .background(Circle().fill(Color.black.opacity(0.65)))
                .padding(4)
        }
    }

    @ViewBuilder
    private var selectionBorder: some View {
        if isSelected {
            RoundedRectangle(cornerRadius: PlinthDesign.smallCornerRadius, style: .continuous)
                .strokeBorder(PlinthDesign.purple, lineWidth: 3)
        }
    }

    private static func resolveMaskPath(imagePath: String, masksDir: String) -> String? {
        let url = URL(fileURLWithPath: imagePath)
        let stem = url.deletingPathExtension().lastPathComponent
        let name = url.lastPathComponent
        let fm = FileManager.default
        let cands = [
            "\(masksDir)/\(stem).png",
            "\(masksDir)/\(name).png",
            "\(masksDir)/\(stem).jpg",
            "\(masksDir)/\(name)",
        ]
        return cands.first(where: { fm.isReadableFile(atPath: $0) })
    }

    private static func compositeCutout(image: CGImage, mask: CGImage) -> CGImage? {
        let w = image.width
        let h = image.height
        guard w > 0, h > 0 else { return nil }
        let count = w * h

        var rgba = [UInt8](repeating: 0, count: count * 4)
        guard let imgCtx = CGContext(
            data: &rgba,
            width: w,
            height: h,
            bitsPerComponent: 8,
            bytesPerRow: w * 4,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
        ) else { return nil }
        imgCtx.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))

        var gray = [UInt8](repeating: 255, count: count)
        guard let maskCtx = CGContext(
            data: &gray,
            width: w,
            height: h,
            bitsPerComponent: 8,
            bytesPerRow: w,
            space: CGColorSpaceCreateDeviceGray(),
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue).rawValue
        ) else { return nil }
        maskCtx.interpolationQuality = .medium
        maskCtx.draw(mask, in: CGRect(x: 0, y: 0, width: w, height: h))

        let cell = max(8, min(w, h) / 22)
        for y in 0..<h {
            let cy = (y / cell) & 1
            let row = y * w
            for x in 0..<w {
                let i = row + x
                let a = Int(gray[i])
                if a >= 254 { continue }
                let light = (((x / cell) & 1) ^ cy) == 0
                let bgR = light ? 38 : 27
                let bgG = light ? 44 : 31
                let bgB = light ? 52 : 36
                let off = i * 4
                if a <= 1 {
                    rgba[off] = UInt8(bgR)
                    rgba[off + 1] = UInt8(bgG)
                    rgba[off + 2] = UInt8(bgB)
                } else {
                    let inv = 255 - a
                    rgba[off] = UInt8((Int(rgba[off]) * a + bgR * inv + 127) / 255)
                    rgba[off + 1] = UInt8((Int(rgba[off + 1]) * a + bgG * inv + 127) / 255)
                    rgba[off + 2] = UInt8((Int(rgba[off + 2]) * a + bgB * inv + 127) / 255)
                }
            }
        }
        return imgCtx.makeImage()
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
