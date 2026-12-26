import AppKit
import SwiftUI
import UniformTypeIdentifiers

struct BatchQueueView: View {
    @ObservedObject var vm: StudioViewModel
    @State private var dropTargeted = false
    @State private var batchPreset: TrainingPreset = .balanced3DGS
    @State private var batchTurntable = false
    @State private var batchExportSOG = true
    @State private var batchExportUSDZ = true
    @State private var batchExportMP4 = true

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Batch Queue")
                        .font(.title3.weight(.semibold))
                    Text("Process multiple Plinth captures, videos, or photo folders sequentially.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                Spacer()
                Button("Done") { vm.showBatchQueue = false }
                    .keyboardShortcut(.cancelAction)
                    .disabled(vm.isRunningBatch)
            }

            Divider()

            HStack(spacing: 12) {
                Picker("Preset", selection: $batchPreset) {
                    ForEach(TrainingPreset.allCases) { p in
                        Text(p.title).tag(p)
                    }
                }
                .frame(maxWidth: 210)
                Toggle("Turntable", isOn: $batchTurntable)
                Toggle("SOG v3", isOn: $batchExportSOG)
                Toggle("USDZ", isOn: $batchExportUSDZ)
                Toggle("360° MP4", isOn: $batchExportMP4)
            }
            .font(.caption)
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
                                .controlSize(.small)
                            } else if !vm.isRunningBatch {
                                Button {
                                    vm.removeBatchItem(id: item.id)
                                } label: {
                                    Image(systemName: "xmark.circle.fill")
                                        .foregroundStyle(.secondary)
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
                    RoundedRectangle(cornerRadius: 8)
                        .strokeBorder(Color.accentColor, lineWidth: 2)
                        .background(Color.accentColor.opacity(0.06))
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
                .disabled(vm.isRunningBatch)

                if !vm.batchItems.isEmpty && !vm.isRunningBatch {
                    Button("Clear") { vm.batchItems.removeAll() }
                }

                Spacer()

                if vm.isRunningBatch {
                    Button("Stop Queue", role: .destructive) {
                        vm.cancelBatchQueue()
                    }
                } else {
                    Button("Run Queue") {
                        vm.runBatchQueue(
                            preset: batchPreset,
                            turntable: batchTurntable,
                            exportSOG: batchExportSOG,
                            exportUSDZ: batchExportUSDZ,
                            exportMP4: batchExportMP4
                        )
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(.blue)
                    .disabled(vm.batchItems.isEmpty)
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
            Image(systemName: "clock").foregroundStyle(.secondary)
        case .running:
            ProgressView().controlSize(.small)
        case .done:
            Image(systemName: "checkmark.circle.fill").foregroundStyle(.green)
        case .failed:
            Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(.red)
        case .cancelled:
            Image(systemName: "slash.circle").foregroundStyle(.orange)
        }
    }
}
