import AppKit
import ImageIO
import SwiftUI

struct EmptyScreen: View {
    @ObservedObject var vm: StudioViewModel

    var body: some View {
        VStack(spacing: 14) {
            Image(systemName: "photo.on.rectangle.angled")
                .font(.system(size: 52))
                .foregroundStyle(.secondary)

            Text("Drop photos, a capture folder, video, or splat")
                .font(.title2.weight(.semibold))

            Text("Use COLMAP, Polycam, Record3D, Plinth HEIC / Quick Scan, Nerfstudio, unposed photos, a walkthrough movie, or an existing .sog / .spz / .splat / .ply scene.")
                .foregroundStyle(.secondary)
                .multilineTextAlignment(.center)
                .frame(maxWidth: 440)

            if vm.isLoadingScene {
                HStack(spacing: 8) {
                    ProgressView().controlSize(.small)
                    Text(vm.statusMessage)
                        .font(.callout)
                        .foregroundStyle(.secondary)
                }
                .padding(.top, 4)
            } else {
                HStack(spacing: 10) {
                    Button("Choose Photos, Video, or Scene…") {
                        vm.openPanelForInput()
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(.blue)
                    .controlSize(.large)
                    .keyboardShortcut(.defaultAction)

                    Button("Batch Queue…") {
                        vm.showBatchQueue = true
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.large)
                }
                .padding(.top, 4)
            }

            if !vm.localSamples.isEmpty {
                Divider()
                    .frame(maxWidth: 420)
                    .padding(.vertical, 8)

                VStack(spacing: 8) {
                    Text("Workspace Captures")
                        .font(.caption.weight(.medium))
                        .foregroundStyle(.secondary)

                    HStack(spacing: 8) {
                        ForEach(vm.localSamples.prefix(6)) { item in
                            Button {
                                vm.ingest(url: item.url)
                            } label: {
                                Label(item.name, systemImage: "folder")
                                    .font(.callout)
                            }
                            .buttonStyle(.bordered)
                            .controlSize(.small)
                            .help("\(item.kind) · \(item.detail)")
                        }
                    }
                    .frame(maxWidth: 680)
                }
            }
        }
        .padding(40)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(Color(nsColor: .windowBackgroundColor))
    }
}

/// All photos in sequential order, styled cleanly after Gossamer's PhotoArea.
struct PhotoArea: View {
    @ObservedObject var vm: StudioViewModel

    var body: some View {
        let paths = vm.displayPhotoPaths
        let pr = vm.probe
        let hasMasks = (pr?.hasMasks == true) || !vm.preprocessedMasksDir.isEmpty
        let masksDir = (vm.showMaskOverlay && pr != nil) ? vm.effectiveMasksDirForPreview(probe: pr!) : ""

        VStack(spacing: 0) {
            HStack(spacing: 10) {
                Text("\(paths.count.formatted()) \(paths.count == 1 ? "photo" : "photos")")
                    .font(.callout.weight(.medium))
                    .foregroundStyle(.primary)

                if pr?.hasSensorDepth == true {
                    metaLabel(pr?.hasMetricDepth == true ? "LiDAR" : "Depth", systemImage: "waveform.path.ecg")
                }
                if pr?.hasGravity == true {
                    metaLabel("Gravity", systemImage: "level")
                }
                if hasMasks {
                    metaLabel("Masks", systemImage: "theatermasks")
                }
                if pr?.hasSparsePoints == true {
                    metaLabel("Sparse PCD", systemImage: "circle.dotted")
                }

                Spacer()

                if hasMasks {
                    Toggle("Mask Overlay", isOn: $vm.showMaskOverlay)
                        .toggleStyle(.checkbox)
                        .controlSize(.small)
                }

                if !vm.metricsHistory.isEmpty {
                    Toggle("Charts", isOn: $vm.showChartsStrip)
                        .toggleStyle(.button)
                        .controlSize(.small)
                }

                Toggle("Logs", isOn: $vm.showLogDrawer)
                    .toggleStyle(.button)
                    .controlSize(.small)
            }
            .font(.callout)
            .padding(.horizontal, 12)
            .padding(.vertical, 7)

            Divider()

            ScrollViewReader { reader in
                ScrollView {
                    LazyVGrid(columns: [GridItem(.adaptive(minimum: 96, maximum: 140), spacing: 6)], spacing: 6) {
                        ForEach(Array(paths.enumerated()), id: \.offset) { idx, path in
                            Button {
                                vm.selectPhoto(idx)
                            } label: {
                                FastThumbnailTile(
                                    path: path,
                                    masksDir: masksDir,
                                    isSelected: vm.selectedPhotoIndex == idx,
                                    longestSide: 320
                                )
                            }
                            .buttonStyle(.plain)
                            .id(idx)
                            .help(URL(fileURLWithPath: path).lastPathComponent)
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
        .background(Color(nsColor: .windowBackgroundColor))
    }

    private func metaLabel(_ text: String, systemImage: String) -> some View {
        Label(text, systemImage: systemImage)
            .font(.caption)
            .foregroundStyle(.secondary)
    }
}

/// Floating bottom-left preview card for the currently selected photo.
struct PhotoCard: View {
    @ObservedObject var vm: StudioViewModel
    let index: Int

    var body: some View {
        let paths = vm.displayPhotoPaths
        let path = paths[index]
        let name = URL(fileURLWithPath: path).lastPathComponent
        let pr = vm.probe
        let masksDir = (vm.showMaskOverlay && pr != nil) ? vm.effectiveMasksDirForPreview(probe: pr!) : ""

        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 6) {
                Button("Previous Photo", systemImage: "chevron.left") {
                    vm.stepPhoto(-1)
                }
                .help("Previous photo (⌘←)")

                Button("Next Photo", systemImage: "chevron.right") {
                    vm.stepPhoto(1)
                }
                .help("Next photo (⌘→)")

                Text(name)
                    .font(.callout.weight(.medium))
                    .lineLimit(1)
                    .truncationMode(.middle)

                Spacer(minLength: 4)

                Button("Close", systemImage: "xmark") {
                    vm.selectPhoto(nil)
                }
                .keyboardShortcut(vm.isWorkingPhase ? nil : .cancelAction)
                .help("Close")
            }
            .labelStyle(.iconOnly)
            .buttonStyle(.borderless)

            FastThumbnailTile(
                path: path,
                masksDir: masksDir,
                isSelected: false,
                longestSide: 640
            )
            .id(path)

            HStack {
                Text("Photo \(index + 1) of \(paths.count)")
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
        .frame(width: 256)
        .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 10))
    }
}

struct FastThumbnailTile: View {
    let path: String
    let masksDir: String
    let isSelected: Bool
    var longestSide: Int = 320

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
            .clipShape(RoundedRectangle(cornerRadius: 6))
            .overlay {
                if isSelected {
                    RoundedRectangle(cornerRadius: 6)
                        .strokeBorder(Color.blue, lineWidth: 3)
                } else if maskImage != nil {
                    RoundedRectangle(cornerRadius: 6)
                        .strokeBorder(Color.green.opacity(0.65), lineWidth: 1)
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

// Shared Gossamer-style sidebar helpers
func gossamerChoice<Value: Hashable>(
    _ title: String,
    _ selection: Binding<Value>,
    _ items: [Value],
    _ description: String,
    label: @escaping (Value) -> String
) -> some View {
    VStack(alignment: .leading, spacing: 6) {
        Text(title)
            .font(.headline)
        Picker(title, selection: selection) {
            ForEach(items, id: \.self) { item in
                Text(label(item)).tag(item)
            }
        }
        .pickerStyle(.segmented)
        .labelsHidden()
        gossamerNote(description)
    }
}

func gossamerNote(_ text: String) -> some View {
    Text(text)
        .font(.callout)
        .foregroundStyle(.secondary)
        .fixedSize(horizontal: false, vertical: true)
}

func detailGridRow(_ name: String, _ value: String) -> some View {
    GridRow {
        Text(name)
            .foregroundStyle(.secondary)
        Text(value)
            .monospacedDigit()
    }
}

func inspectorCard<Content: View>(_ title: String, icon: String, @ViewBuilder content: () -> Content) -> some View {
    VStack(alignment: .leading, spacing: 10) {
        Label(title, systemImage: icon)
            .font(.subheadline.weight(.semibold))
        content()
    }
    .frame(maxWidth: .infinity, alignment: .leading)
}

func infoRow(_ label: String, _ value: String) -> some View {
    HStack {
        Text(label)
            .font(.callout)
            .foregroundStyle(.secondary)
        Spacer()
        Text(value)
            .font(.callout.monospacedDigit())
            .lineLimit(1)
    }
}
