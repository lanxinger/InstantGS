import AppKit
import SwiftUI
import UniformTypeIdentifiers

struct BatchQueueView: View {
    @ObservedObject var vm: StudioViewModel
    @State private var dropTargeted = false
    @State private var batchCaptureMode: CaptureMode = .object
    @State private var batchPreset: TrainingPreset = .standard
    @State private var batchTurntable = false
    @State private var batchExportSOG = true
    @State private var batchExportUSDZ = true
    @State private var batchExportMP4 = true

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(spacing: 10) {
                PlinthLogoView(size: 28, style: .badge)
                VStack(alignment: .leading, spacing: 2) {
                    Text("Batch Queue")
                        .font(PlinthDesign.titleFont(18))
                        .foregroundStyle(PlinthDesign.text)
                    Text("Process multiple Plinth captures, videos, or photo folders sequentially.")
                        .font(PlinthDesign.bodyFont(11))
                        .foregroundStyle(PlinthDesign.secondaryText)
                }
                Spacer()
                Button("Done") { vm.showBatchQueue = false }
                    .buttonStyle(PlinthSecondaryButtonStyle(compact: true))
                    .keyboardShortcut(.cancelAction)
                    .disabled(vm.isRunningBatch)
            }

            Divider()

            VStack(alignment: .leading, spacing: 8) {
                HStack(spacing: 12) {
                    PlinthSegmentedPicker(
                        selection: $batchCaptureMode,
                        items: Array(CaptureMode.allCases),
                        label: { $0.title },
                        compact: true
                    )
                    .frame(width: 200)
                    .onChange(of: batchCaptureMode) { _, mode in
                        if mode == .environment { batchTurntable = false }
                    }

                    PlinthSegmentedPicker(
                        selection: $batchPreset,
                        items: Array(TrainingPreset.allCases),
                        label: { $0.title },
                        compact: true
                    )
                    .frame(width: 270)

                    Spacer()

                    if batchCaptureMode == .object {
                        Toggle("Turntable", isOn: $batchTurntable)
                            .font(.caption)
                    }
                }

                HStack(spacing: 14) {
                    Toggle("SOG v3", isOn: $batchExportSOG)
                    Toggle("USDZ", isOn: $batchExportUSDZ)
                    Toggle("360° MP4", isOn: $batchExportMP4)
                    Spacer()
                }
                .font(.caption)
            }
            .disabled(vm.isRunningBatch)

            List {
                if vm.batchItems.isEmpty {
                    VStack(spacing: 8) {
                        Image(systemName: "tray.and.arrow.down")
                            .font(.title2)
                            .foregroundStyle(.secondary)
                        Text("Drop capture folders or videos here, or click Add Captures…")
                            .font(.callout)
                            .foregroundStyle(.secondary)
                    }
                    .frame(maxWidth: .infinity, minHeight: 160)
                } else {
                    ForEach(vm.batchItems) { item in
                        HStack(spacing: 10) {
                            statusIcon(item.status)
                            VStack(alignment: .leading, spacing: 2) {
                                Text(item.name)
                                    .font(.callout.weight(.medium))
                                Text(item.detail)
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
                                    .lineLimit(1)
                            }
                            Spacer()
                            if item.elapsedSec > 0 {
                                Text(String(format: "%.1fs", item.elapsedSec))
                                    .font(.caption.monospacedDigit())
                                    .foregroundStyle(.tertiary)
                            }
                            if item.status == .done {
                                Button("Finder") {
                                    vm.revealInFinder(URL(fileURLWithPath: item.outputDir))
                                }
                                .buttonStyle(PlinthToolbarButtonStyle())
                            } else if !vm.isRunningBatch {
                                Button {
                                    vm.removeBatchItem(id: item.id)
                                } label: {
                                    Image(systemName: "xmark.circle.fill")
                                        .foregroundStyle(PlinthDesign.secondaryText)
                                }
                                .buttonStyle(.plain)
                            }
                        }
                        .padding(.vertical, 2)
                    }
                }
            }
            .frame(minHeight: 220)
            .overlay {
                if dropTargeted {
                    RoundedRectangle(cornerRadius: PlinthDesign.cornerRadius, style: .continuous)
                        .strokeBorder(PlinthDesign.purple, lineWidth: 2)
                        .background(
                            RoundedRectangle(cornerRadius: PlinthDesign.cornerRadius, style: .continuous)
                                .fill(PlinthDesign.purple.opacity(0.08))
                        )
                }
            }
            .onDrop(of: [.fileURL], isTargeted: $dropTargeted) { providers in
                guard !vm.isRunningBatch else { return false }
                let group = DispatchGroup()
                let lock = NSLock()
                var urls: [URL] = []
                for p in providers {
                    group.enter()
                    _ = p.loadObject(ofClass: URL.self) { url, _ in
                        if let url {
                            lock.lock()
                            urls.append(url)
                            lock.unlock()
                        }
                        group.leave()
                    }
                }
                group.notify(queue: .main) {
                    let sorted = urls.sorted { $0.lastPathComponent < $1.lastPathComponent }
                    Task { @MainActor in vm.addBatchItems(urls: sorted) }
                }
                return true
            }

            HStack {
                Button("Add Captures…") {
                    vm.pickBatchCaptures()
                }
                .buttonStyle(PlinthSecondaryButtonStyle(compact: true))
                .disabled(vm.isRunningBatch)

                if !vm.batchItems.isEmpty && !vm.isRunningBatch {
                    Button("Clear") { vm.batchItems.removeAll() }
                        .buttonStyle(PlinthTextButtonStyle())
                }

                Spacer()

                if vm.isRunningBatch {
                    Button("Stop Queue", role: .destructive) {
                        vm.cancelBatchQueue()
                    }
                    .buttonStyle(PlinthDestructiveButtonStyle(compact: true))
                } else {
                    Button("Run Queue") {
                        vm.runBatchQueue(
                            captureMode: batchCaptureMode,
                            preset: batchPreset,
                            turntable: batchTurntable,
                            exportSOG: batchExportSOG,
                            exportUSDZ: batchExportUSDZ,
                            exportMP4: batchExportMP4
                        )
                    }
                    .buttonStyle(PlinthPrimaryButtonStyle(compact: true))
                    .disabled(vm.batchItems.isEmpty || (!batchExportSOG && !batchExportUSDZ && !batchExportMP4))
                }
            }
        }
        .padding(18)
        .frame(width: 640, height: 420)
    }

    @ViewBuilder
    private func statusIcon(_ st: BatchQueueItem.Status) -> some View {
        switch st {
        case .pending:
            Image(systemName: "clock").foregroundStyle(PlinthDesign.secondaryText)
        case .running:
            ProgressView().controlSize(.small).tint(PlinthDesign.purple)
        case .done:
            Image(systemName: "checkmark.circle.fill").foregroundStyle(PlinthDesign.success)
        case .failed:
            Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(PlinthDesign.coral)
        case .cancelled:
            Image(systemName: "slash.circle").foregroundStyle(PlinthDesign.warning)
        }
    }
}
