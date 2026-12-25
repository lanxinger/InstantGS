import SwiftUI
import UniformTypeIdentifiers

struct ContentView: View {
    @ObservedObject var vm: StudioViewModel
    @State private var globalDropTargeted = false

    var body: some View {
        NavigationSplitView {
            sidebar
                .navigationSplitViewColumnWidth(min: 210, ideal: 228, max: 260)
        } detail: {
            HSplitView {
                // Center workspace + optional charts strip + optional log drawer
                VStack(spacing: 0) {
                    ZStack {
                        if vm.stage == .ingest && !vm.hasScene {
                            IngestCanvasView(vm: vm)
                        } else {
                            MetalViewportView(vm: vm)
                        }
                    }
                    .frame(maxWidth: .infinity, maxHeight: .infinity)

                    if vm.stage == .train && vm.showChartsStrip && !vm.metricsHistory.isEmpty {
                        Divider()
                        LiveChartsStripView(vm: vm)
                    }

                    if vm.showLogDrawer {
                        Divider()
                        logDrawer
                    }
                }
                .frame(minWidth: 520, maxWidth: .infinity, maxHeight: .infinity)

                // Right stage inspector
                stageInspector
                    .frame(minWidth: 300, idealWidth: 332, maxWidth: 390)
                    .background(Color(red: 0.065, green: 0.075, blue: 0.095))
            }
        }
        .preferredColorScheme(.dark)
        .onDrop(of: [.fileURL], isTargeted: $globalDropTargeted) { providers in
            guard let p = providers.first else { return false }
            _ = p.loadObject(ofClass: URL.self) { url, _ in
                guard let url else { return }
                Task { @MainActor in vm.ingest(url: url) }
            }
            return true
        }
        .toolbar {
            ToolbarItem(placement: .navigation) {
                HStack(spacing: 6) {
                    Image(systemName: vm.stage.symbol)
                        .foregroundStyle(Color.igsAccent)
                    Text(vm.stage.title)
                        .font(.headline)
                    if !vm.snapshot.sceneName.isEmpty {
                        Text("·")
                            .foregroundStyle(.secondary)
                        Text(vm.snapshot.sceneName)
                            .font(.subheadline)
                            .foregroundStyle(.secondary)
                    }
                }
            }

            ToolbarItemGroup(placement: .primaryAction) {
                Button {
                    vm.openPanelForInput()
                } label: {
                    Label("Open", systemImage: "folder")
                }
                .help("Open capture or splat scene (Cmd+O)")

                if vm.snapshot.isLiveTraining && !vm.snapshot.isFinished {
                    Button {
                        vm.togglePauseTraining()
                    } label: {
                        Label(vm.isRunningTraining ? "Pause" : "Resume",
                              systemImage: vm.isRunningTraining ? "pause.fill" : "play.fill")
                    }
                    .help("Pause/Resume training (Space)")
                }

                if vm.snapshot.isLiveTraining {
                    Button {
                        vm.runEvaluation()
                    } label: {
                        Label("Evaluate", systemImage: "chart.bar.xaxis")
                    }
                    .disabled(vm.isEvaluating)
                }

                Button {
                    vm.stage = .export
                } label: {
                    Label("Export", systemImage: "square.and.arrow.up")
                }
                .disabled(!vm.hasScene)

                Toggle(isOn: $vm.showLogDrawer) {
                    Label("Logs", systemImage: "terminal")
                }
                .help("Toggle Log Drawer")
            }
        }
    }

    private var sidebar: some View {
        VStack(alignment: .leading, spacing: 0) {
            // Brand header
            HStack(spacing: 10) {
                ZStack {
                    RoundedRectangle(cornerRadius: 10, style: .continuous)
                        .fill(
                            LinearGradient(
                                colors: [Color.igsAccent.opacity(0.28), Color.igsAccentBlue.opacity(0.24)],
                                startPoint: .topLeading,
                                endPoint: .bottomTrailing
                            )
                        )
                        .frame(width: 34, height: 34)
                    Image(systemName: "cube.transparent.fill")
                        .font(.system(size: 17))
                        .foregroundStyle(Color.igsAccent)
                }
                VStack(alignment: .leading, spacing: 1) {
                    Text("InstantGS")
                        .font(.system(size: 14, weight: .bold, design: .rounded))
                    Text("STUDIO · METAL 4.1")
                        .font(.system(size: 9, weight: .semibold))
                        .foregroundStyle(Color.igsAccent.opacity(0.9))
                        .tracking(0.8)
                }
            }
            .padding(.horizontal, 14)
            .padding(.top, 14)
            .padding(.bottom, 16)

            // Vertical 5-stage pipeline stepper
            VStack(spacing: 4) {
                ForEach(PipelineStage.allCases) { s in
                    Button {
                        vm.stage = s
                    } label: {
                        HStack(spacing: 10) {
                            stageIndicator(s)
                            VStack(alignment: .leading, spacing: 1) {
                                Text("\(s.stepNumber). \(s.title)")
                                    .font(.system(size: 13, weight: vm.stage == s ? .semibold : .medium))
                                    .foregroundStyle(vm.stage == s ? .primary : .secondary)
                                Text(s.subtitle)
                                    .font(.system(size: 10))
                                    .foregroundStyle(.tertiary)
                                    .lineLimit(1)
                            }
                            Spacer()
                        }
                        .padding(.horizontal, 10)
                        .padding(.vertical, 8)
                        .background(
                            vm.stage == s ? Color.igsAccent.opacity(0.14) : Color.clear,
                            in: RoundedRectangle(cornerRadius: 10, style: .continuous)
                        )
                        .overlay(
                            RoundedRectangle(cornerRadius: 10, style: .continuous)
                                .stroke(vm.stage == s ? Color.igsAccent.opacity(0.35) : Color.clear, lineWidth: 1)
                        )
                    }
                    .buttonStyle(.plain)
                }
            }
            .padding(.horizontal, 10)

            Spacer()

            // Status summary card
            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 6) {
                    Circle()
                        .fill(vm.isRunningTraining ? Color.igsAccent : (vm.hasScene ? Color.igsAccentBlue : .gray))
                        .frame(width: 6, height: 6)
                    Text(vm.engine.deviceName)
                        .font(.caption2.weight(.semibold))
                }
                Text(vm.statusMessage)
                    .font(.caption2)
                    .foregroundStyle(.secondary)
                    .lineLimit(2)
                if vm.hasScene {
                    Divider()
                    HStack {
                        Text(formatCount(Int(vm.snapshot.aliveCount)) + " splats")
                        Spacer()
                        Text(String(format: "%.0f MB", vm.snapshot.memoryMB))
                    }
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(.tertiary)
                }
            }
            .padding(11)
            .background(Color.igsCard, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
            .overlay(RoundedRectangle(cornerRadius: 12, style: .continuous).stroke(Color.igsCardBorder, lineWidth: 1))
            .padding(12)
        }
        .background(Color(red: 0.055, green: 0.062, blue: 0.08))
    }

    @ViewBuilder
    private func stageIndicator(_ s: PipelineStage) -> some View {
        let st = vm.stageStatus(s)
        ZStack {
            Circle()
                .fill(st == .done ? Color.igsAccent.opacity(0.22) : (st == .running ? Color.igsAccentBlue.opacity(0.25) : Color.white.opacity(0.06)))
                .frame(width: 24, height: 24)
            switch st {
            case .done:
                Image(systemName: "checkmark")
                    .font(.system(size: 10, weight: .bold))
                    .foregroundStyle(Color.igsAccent)
            case .running:
                ProgressView()
                    .controlSize(.mini)
            case .active:
                Image(systemName: s.symbol)
                    .font(.system(size: 10, weight: .semibold))
                    .foregroundStyle(Color.igsAccent)
            case .idle:
                Text("\(s.stepNumber)")
                    .font(.system(size: 10, weight: .semibold).monospacedDigit())
                    .foregroundStyle(.secondary)
            }
        }
    }

    @ViewBuilder
    private var stageInspector: some View {
        switch vm.stage {
        case .ingest:
            IngestInspectorView(vm: vm)
        case .configure:
            ConfigureInspectorView(vm: vm)
        case .train:
            LiveTrainingInspectorView(vm: vm)
        case .edit:
            InspectEditInspectorView(vm: vm)
        case .export:
            ExportStudioInspectorView(vm: vm)
        }
    }

    private var logDrawer: some View {
        VStack(spacing: 0) {
            HStack {
                Label("Pipeline Console", systemImage: "terminal")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.secondary)
                Spacer()
                Button("Clear") { vm.logs.removeAll() }
                    .controlSize(.mini)
                Button {
                    vm.showLogDrawer = false
                } label: {
                    Image(systemName: "xmark")
                }
                .buttonStyle(.plain)
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 6)
            .background(Color.white.opacity(0.03))

            ScrollViewReader { proxy in
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 2) {
                        ForEach(vm.logs) { entry in
                            HStack(alignment: .top, spacing: 8) {
                                Text(entry.timestamp, style: .time)
                                    .font(.system(size: 10, design: .monospaced))
                                    .foregroundStyle(.tertiary)
                                Text(entry.message)
                                    .font(.system(size: 11, design: .monospaced))
                                    .foregroundStyle(logColor(entry.level))
                                    .textSelection(.enabled)
                                Spacer()
                            }
                            .id(entry.id)
                        }
                    }
                    .padding(.horizontal, 12)
                    .padding(.vertical, 6)
                }
                .onChange(of: vm.logs.count) { _, _ in
                    if let last = vm.logs.last {
                        proxy.scrollTo(last.id, anchor: .bottom)
                    }
                }
            }
        }
        .frame(height: 150)
        .background(Color(red: 0.035, green: 0.04, blue: 0.055))
    }

    private func logColor(_ level: LogEntry.Level) -> Color {
        switch level {
        case .info: return .primary.opacity(0.88)
        case .success: return .igsAccent
        case .warning: return .orange
        case .error: return .red
        }
    }
}
