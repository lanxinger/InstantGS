import AppKit
import SwiftUI
import UniformTypeIdentifiers

struct IngestCanvasView: View {
    @ObservedObject var vm: StudioViewModel
    @State private var isDropTargeted = false
    @State private var showMaskOverlay = true

    var body: some View {
        ScrollView {
            VStack(spacing: 24) {
                // Hero header
                VStack(spacing: 8) {
                    HStack(spacing: 10) {
                        Image(systemName: "cube.transparent.fill")
                            .font(.system(size: 28))
                            .foregroundStyle(
                                LinearGradient(
                                    colors: [.igsAccent, .igsAccentBlue],
                                    startPoint: .topLeading,
                                    endPoint: .bottomTrailing
                                )
                            )
                        Text("InstantGS Studio")
                            .font(.system(size: 30, weight: .bold, design: .rounded))
                    }
                    Text("Apple Silicon Metal 4.1 · End-to-End 3D Gaussian Splatting & Textured Mesh Pipeline")
                        .font(.callout)
                        .foregroundStyle(.secondary)
                }
                .padding(.top, 28)

                // Dropzone
                VStack(spacing: 14) {
                    ZStack {
                        RoundedRectangle(cornerRadius: 20, style: .continuous)
                            .fill(isDropTargeted ? Color.igsAccent.opacity(0.14) : Color.igsCard)
                            .overlay(
                                RoundedRectangle(cornerRadius: 20, style: .continuous)
                                    .strokeBorder(
                                        isDropTargeted ? Color.igsAccent : Color.igsCardBorder,
                                        style: StrokeStyle(lineWidth: isDropTargeted ? 2.5 : 1.5, dash: [8, 6])
                                    )
                            )

                        VStack(spacing: 14) {
                            Image(systemName: isDropTargeted ? "arrow.down.circle.fill" : "square.and.arrow.down.on.square")
                                .font(.system(size: 40, weight: .light))
                                .foregroundStyle(isDropTargeted ? Color.igsAccent : Color.secondary)

                            VStack(spacing: 4) {
                                Text("Drop unposed photos, a capture folder, video, or trained splat scene")
                                    .font(.headline)
                                Text("Unposed Photos (.jpg/.png/.heic) · COLMAP · Polycam · Record3D · transforms.json · .mov / .mp4 · .sog · .spz · .ply")
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
                            }

                            HStack(spacing: 12) {
                                Button {
                                    vm.openPanelForInput()
                                } label: {
                                    Label("Choose Input…", systemImage: "folder.badge.plus")
                                        .fontWeight(.semibold)
                                        .padding(.horizontal, 8)
                                }
                                .buttonStyle(.borderedProminent)
                                .tint(Color.igsAccent)
                                .foregroundStyle(.black)
                                .controlSize(.large)
                            }
                        }
                        .padding(.vertical, 44)
                        .padding(.horizontal, 28)
                    }
                    .frame(maxWidth: 740)
                    .onDrop(of: [.fileURL], isTargeted: $isDropTargeted) { providers in
                        guard !providers.isEmpty else { return false }
                        let group = DispatchGroup()
                        let lock = NSLock()
                        var collected: [URL] = []
                        for p in providers {
                            group.enter()
                            _ = p.loadObject(ofClass: URL.self) { url, _ in
                                if let url {
                                    lock.lock()
                                    collected.append(url)
                                    lock.unlock()
                                }
                                group.leave()
                            }
                        }
                        group.notify(queue: .main) {
                            let sorted = collected.sorted { $0.lastPathComponent < $1.lastPathComponent }
                            Task { @MainActor in vm.ingestMultiple(urls: sorted) }
                        }
                        return true
                    }
                }

                // Active probe summary & thumbnail strip
                if let pr = vm.probe {
                    VStack(alignment: .leading, spacing: 14) {
                        HStack {
                            Label(pr.kind, systemImage: pr.isTrainedScene ? "cube.fill" : (pr.isVideo ? "film" : "photo.stack"))
                                .font(.headline)
                                .foregroundStyle(Color.igsAccent)
                            Spacer()
                            if pr.hasSensorDepth { badge("LiDAR / Depth", icon: "waveform.path.ecg") }
                            if pr.hasMasks { badge("Masks", icon: "theatermasks") }
                            if pr.hasSparsePoints { badge("Sparse PCD", icon: "circle.dotted") }
                        }
                        Text(pr.path)
                            .font(.caption.monospaced())
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                            .truncationMode(.middle)
                        Text(pr.detailSummary)
                            .font(.subheadline)

                        if !pr.previewImagePaths.isEmpty {
                            let hasAvailableMasks = pr.hasMasks || !vm.preprocessedMasksDir.isEmpty
                            if hasAvailableMasks {
                                HStack {
                                    Toggle(isOn: $showMaskOverlay) {
                                        Label("Mask Overlay", systemImage: "theatermasks")
                                            .font(.caption2.weight(.medium))
                                    }
                                    .toggleStyle(.switch)
                                    .controlSize(.mini)
                                    Spacer()
                                }
                            }
                            ScrollView(.horizontal, showsIndicators: false) {
                                HStack(spacing: 8) {
                                    ForEach(pr.previewImagePaths, id: \.self) { imgPath in
                                        ThumbnailTile(
                                            path: imgPath,
                                            masksDir: showMaskOverlay ? vm.effectiveMasksDirForPreview(probe: pr) : ""
                                        )
                                    }
                                }
                            }
                        }
                    }
                    .padding(18)
                    .frame(maxWidth: 740, alignment: .leading)
                    .background(Color.igsCard, in: RoundedRectangle(cornerRadius: 16, style: .continuous))
                    .overlay(RoundedRectangle(cornerRadius: 16, style: .continuous).stroke(Color.igsCardBorder, lineWidth: 1))
                }

                // Quick-start local datasets
                if !vm.localSamples.isEmpty {
                    VStack(alignment: .leading, spacing: 10) {
                        Text("Local Workspace Captures")
                            .font(.caption.weight(.semibold))
                            .foregroundStyle(.secondary)
                            .textCase(.uppercase)
                        LazyVGrid(columns: [GridItem(.adaptive(minimum: 185), spacing: 12)], spacing: 12) {
                            ForEach(vm.localSamples) { item in
                                Button {
                                    vm.ingest(url: item.url)
                                } label: {
                                    VStack(alignment: .leading, spacing: 5) {
                                        HStack {
                                            Image(systemName: "photo.on.rectangle.angled")
                                                .foregroundStyle(Color.igsAccent)
                                            Text(item.name)
                                                .font(.subheadline.weight(.semibold))
                                                .foregroundStyle(.primary)
                                            Spacer()
                                            Text(item.kind)
                                                .font(.caption2.weight(.bold))
                                                .foregroundStyle(Color.igsAccentBlue)
                                        }
                                        Text(item.detail)
                                            .font(.caption2)
                                            .foregroundStyle(.secondary)
                                            .lineLimit(1)
                                    }
                                    .padding(12)
                                    .frame(maxWidth: .infinity, alignment: .leading)
                                    .background(Color.igsCard, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
                                    .overlay(RoundedRectangle(cornerRadius: 12, style: .continuous).stroke(Color.igsCardBorder, lineWidth: 1))
                                }
                                .buttonStyle(.plain)
                            }
                        }
                    }
                    .frame(maxWidth: 740, alignment: .leading)
                }
            }
            .padding(28)
            .frame(maxWidth: .infinity)
        }
        .background(
            LinearGradient(
                colors: [Color(red: 0.055, green: 0.068, blue: 0.088), Color(red: 0.04, green: 0.048, blue: 0.065)],
                startPoint: .top,
                endPoint: .bottom
            )
        )
    }

    private func badge(_ text: String, icon: String) -> some View {
        Label(text, systemImage: icon)
            .font(.caption2.weight(.semibold))
            .padding(.horizontal, 8)
            .padding(.vertical, 3)
            .background(Color.igsAccent.opacity(0.16), in: Capsule())
            .foregroundStyle(Color.igsAccent)
    }
}

private struct ThumbnailTile: View {
    let path: String
    let masksDir: String
    @State private var img: NSImage?
    @State private var maskImg: NSImage?

    var body: some View {
        ZStack {
            if let img {
                Image(nsImage: img)
                    .resizable()
                    .scaledToFill()
                if let maskImg {
                    Image(nsImage: maskImg)
                        .resizable()
                        .scaledToFill()
                        .colorMultiply(Color(red: 0.15, green: 0.95, blue: 0.65))
                        .opacity(0.42)
                        .blendMode(.screen)
                }
            } else {
                Color.white.opacity(0.06)
                    .overlay(ProgressView().controlSize(.mini))
            }
        }
        .frame(width: 112, height: 76)
        .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 8, style: .continuous)
                .stroke(maskImg != nil ? Color.igsAccent.opacity(0.65) : Color.white.opacity(0.12), lineWidth: 1)
        )
        .task(id: "\(path)|\(masksDir)") {
            let p = path
            let md = masksDir
            let result = await Task.detached(priority: .utility) { () -> (NSImage?, NSImage?) in
                guard let full = NSImage(contentsOfFile: p) else { return (nil, nil) }
                let target = NSSize(width: 224, height: 152)
                let thumb = NSImage(size: target)
                thumb.lockFocus()
                full.draw(in: NSRect(origin: .zero, size: target), from: .zero, operation: .copy, fraction: 1.0)
                thumb.unlockFocus()

                var mThumb: NSImage? = nil
                if !md.isEmpty {
                    let stem = URL(fileURLWithPath: p).deletingPathExtension().lastPathComponent
                    let baseName = URL(fileURLWithPath: p).lastPathComponent
                    let fm = FileManager.default
                    let cands = [
                        "\(md)/\(stem).png",
                        "\(md)/\(baseName).png",
                        "\(md)/\(stem).jpg",
                        "\(md)/\(baseName)",
                    ]
                    if let mPath = cands.first(where: { fm.isReadableFile(atPath: $0) }),
                       let mFull = NSImage(contentsOfFile: mPath) {
                        let mt = NSImage(size: target)
                        mt.lockFocus()
                        mFull.draw(in: NSRect(origin: .zero, size: target), from: .zero, operation: .copy, fraction: 1.0)
                        mt.unlockFocus()
                        mThumb = mt
                    }
                }
                return (thumb, mThumb)
            }.value
            img = result.0
            maskImg = result.1
        }
    }
}

struct IngestInspectorView: View {
    @ObservedObject var vm: StudioViewModel

    var body: some View {
        VStack(spacing: 0) {
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    inspectorCard("Input Source", icon: "tray.and.arrow.down") {
                        if let pr = vm.probe {
                            infoRow("Type", pr.kind)
                            infoRow("Views", pr.isVideo ? "Extract frames" : "\(pr.viewCount)")
                            infoRow("Depth", pr.hasSensorDepth ? "Detected" : "None (DA3 available)")
                            infoRow("Masks", !vm.preprocessedMasksDir.isEmpty ? "BiRefNet ready" : (pr.hasMasks ? "Detected" : "None (BiRefNet available)"))
                            infoRow("Points", pr.hasSparsePoints ? "Sparse cloud" : "Random init")
                        } else {
                            Text("Choose or drop a capture dataset, video, or trained splat file.")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                        Button {
                            vm.openPanelForInput()
                        } label: {
                            Label("Browse…", systemImage: "folder")
                                .frame(maxWidth: .infinity)
                        }
                        .controlSize(.small)
                    }

                    if vm.probe?.isVideo == true {
                        inspectorCard("Video Extraction", icon: "film.stack") {
                            HStack {
                                Text("Sample FPS")
                                    .font(.caption)
                                Spacer()
                                Text(String(format: "%.1f", vm.preprocess.videoFPS))
                                    .font(.caption.monospacedDigit())
                            }
                            Slider(value: $vm.preprocess.videoFPS, in: 0.5...6.0, step: 0.5)
                            Stepper("Max frames: \(vm.preprocess.maxFrames)", value: $vm.preprocess.maxFrames, in: 20...400, step: 10)
                                .font(.caption)
                        }
                    }

                    if vm.probe != nil && vm.probe?.isTrainedScene == false {
                        inspectorCard("Zero-LiDAR Depth (DA3)", icon: "waveform.path.ecg") {
                            Picker("Mode", selection: $vm.preprocess.monoDepthMode) {
                                ForEach(MonoDepthMode.allCases) { m in
                                    Text(m.title).tag(m)
                                }
                            }
                            .font(.caption)
                            TextField("Model ID", text: $vm.preprocess.depthModel)
                                .textFieldStyle(.roundedBorder)
                                .font(.caption2.monospaced())
                            if !vm.preprocessedDepthsDir.isEmpty {
                                Label("Depth maps ready", systemImage: "checkmark.circle.fill")
                                    .font(.caption)
                                    .foregroundStyle(Color.igsAccent)
                            } else if vm.probe?.isVideo == false && vm.probe?.isUnposedImages == false {
                                Button {
                                    vm.runDA3MonoDepthOnly()
                                } label: {
                                    Label(vm.isPreprocessing ? "Running DA3…" : "Generate DA3 Depths", systemImage: "sparkles")
                                        .frame(maxWidth: .infinity)
                                }
                                .disabled(vm.isPreprocessing || vm.snapshot.isLiveTraining || vm.isRunningTraining || vm.isLoadingScene)
                                .controlSize(.small)
                            }
                            if vm.isPreprocessing {
                                Button("Cancel", role: .destructive) {
                                    vm.cancelPreprocess()
                                }
                                .controlSize(.small)
                            }
                        }

                        inspectorCard("Auto-Masking (BiRefNet)", icon: "theatermasks") {
                            if vm.probe?.isVideo == true || vm.probe?.isUnposedImages == true {
                                Picker("Mode", selection: $vm.preprocess.autoMaskMode) {
                                    ForEach(AutoMaskMode.allCases) { m in
                                        Text(m.title).tag(m)
                                    }
                                }
                                .font(.caption)
                            }
                            Picker("Preset", selection: $vm.preprocess.maskPreset) {
                                ForEach(BiRefNetPreset.allCases) { p in
                                    Text(p.title).tag(p)
                                }
                            }
                            .font(.caption)
                            .onChange(of: vm.preprocess.maskPreset) { _, newPreset in
                                vm.preprocess.maskModel = newPreset.rawValue
                                vm.preprocess.maskRes = newPreset.recommendedRes
                            }
                            TextField("Model ID", text: $vm.preprocess.maskModel)
                                .textFieldStyle(.roundedBorder)
                                .font(.caption2.monospaced())
                            Picker("Resolution", selection: $vm.preprocess.maskRes) {
                                Text("512 (Fast)").tag(512)
                                Text("1024 (Default)").tag(1024)
                                Text("2048 (HR)").tag(2048)
                            }
                            .font(.caption2)
                            HStack {
                                Text("Threshold")
                                    .font(.caption2)
                                Spacer()
                                Text(String(format: "%.2f", vm.preprocess.maskThreshold))
                                    .font(.caption2.monospacedDigit())
                            }
                            Slider(value: $vm.preprocess.maskThreshold, in: 0.05...0.95, step: 0.05)
                            Stepper("Dilate: \(vm.preprocess.maskDilatePx) px", value: $vm.preprocess.maskDilatePx, in: 0...16)
                                .font(.caption2)
                            Stepper("Erode: \(vm.preprocess.maskErodePx) px", value: $vm.preprocess.maskErodePx, in: 0...16)
                                .font(.caption2)
                            if !vm.preprocessedMasksDir.isEmpty {
                                Label("BiRefNet masks ready", systemImage: "checkmark.circle.fill")
                                    .font(.caption)
                                    .foregroundStyle(Color.igsAccent)
                            }
                            if vm.probe?.isVideo == false && vm.probe?.isUnposedImages == false {
                                Button {
                                    vm.runBiRefNetAutoMaskOnly()
                                } label: {
                                    let label = vm.isPreprocessing
                                        ? "Running BiRefNet…"
                                        : (vm.preprocessedMasksDir.isEmpty ? "Generate BiRefNet Masks" : "Regenerate BiRefNet Masks")
                                    Label(label, systemImage: "sparkles")
                                        .frame(maxWidth: .infinity)
                                }
                                .disabled(vm.isPreprocessing || vm.snapshot.isLiveTraining || vm.isRunningTraining || vm.isLoadingScene)
                                .controlSize(.small)
                            }
                            if vm.isPreprocessing {
                                Button("Cancel", role: .destructive) {
                                    vm.cancelPreprocess()
                                }
                                .controlSize(.small)
                            }
                        }
                    }

                    inspectorCard("Output Directory", icon: "folder.badge.gearshape") {
                        TextField("Output path", text: $vm.params.outputDir)
                            .textFieldStyle(.roundedBorder)
                            .font(.caption2.monospaced())
                        Button("Choose Folder…") {
                            vm.chooseOutputFolder(forExport: false)
                        }
                        .controlSize(.small)
                    }
                }
                .padding(14)
            }

            Divider()
            VStack(spacing: 8) {
                if let pr = vm.probe, !pr.isTrainedScene {
                    Button {
                        vm.stage = .configure
                    } label: {
                        Label("Continue to Configure", systemImage: "arrow.right")
                            .frame(maxWidth: .infinity)
                            .fontWeight(.semibold)
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(Color.igsAccent)
                    .foregroundStyle(.black)
                    .controlSize(.large)
                } else if vm.probe?.isTrainedScene == true {
                    Button {
                        vm.stage = .edit
                    } label: {
                        Label("Inspect & Edit Scene", systemImage: "cube.transparent")
                            .frame(maxWidth: .infinity)
                            .fontWeight(.semibold)
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(Color.igsAccent)
                    .foregroundStyle(.black)
                    .controlSize(.large)
                }
            }
            .padding(14)
        }
    }
}

func inspectorCard<Content: View>(_ title: String, icon: String, @ViewBuilder content: () -> Content) -> some View {
    VStack(alignment: .leading, spacing: 10) {
        Label(title, systemImage: icon)
            .font(.caption.weight(.semibold))
            .foregroundStyle(.secondary)
            .textCase(.uppercase)
        content()
    }
    .padding(12)
    .frame(maxWidth: .infinity, alignment: .leading)
    .background(Color.igsCard, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
    .overlay(RoundedRectangle(cornerRadius: 12, style: .continuous).stroke(Color.igsCardBorder, lineWidth: 1))
}

func infoRow(_ label: String, _ value: String) -> some View {
    HStack {
        Text(label)
            .font(.caption)
            .foregroundStyle(.secondary)
        Spacer()
        Text(value)
            .font(.caption.monospacedDigit().weight(.medium))
            .lineLimit(1)
    }
}
