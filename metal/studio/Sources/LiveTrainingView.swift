import Charts
import SwiftUI

struct WorkingSidebarView: View {
    @ObservedObject var vm: StudioViewModel

    var body: some View {
        let s = vm.snapshot
        let frac = s.maxIterations > 0 ? min(1.0, Double(s.iteration) / Double(s.maxIterations)) : 0.0
        let remaining = max(0, Double(s.maxIterations) - Double(s.iteration))
        let eta = (s.itersPerSec > 0.1 && !s.isFinished) ? (remaining / s.itersPerSec) : 0.0
        let activeStep = vm.isPreprocessing ? 0 : (vm.isLoadingScene ? 1 : 2)

        VStack(alignment: .leading, spacing: 18) {
            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 8) {
                    PlinthLogoView(size: 22, style: .badge)
                    Text("Making your splat")
                        .font(PlinthDesign.titleFont(18))
                        .foregroundStyle(PlinthDesign.text)
                }
                Text(vm.activeModeSummary)
                    .font(PlinthDesign.bodyFont(11))
                    .foregroundStyle(PlinthDesign.secondaryText)
            }

            // Gossamer-style step checklist
            VStack(alignment: .leading, spacing: 14) {
                stepRow(
                    title: "Preparing photos & poses",
                    stepIndex: 0,
                    activeStep: activeStep,
                    fraction: activeStep == 0 ? vm.sfmProgress : nil
                )
                stepRow(
                    title: "Loading on Metal 4.1",
                    stepIndex: 1,
                    activeStep: activeStep,
                    fraction: nil
                )
                stepRow(
                    title: "Training",
                    stepIndex: 2,
                    activeStep: activeStep,
                    fraction: frac
                )
            }

            if activeStep == 2 {
                VStack(alignment: .leading, spacing: 4) {
                    if eta > 0.1 {
                        Text("\(formatDuration(eta)) left")
                            .foregroundStyle(.secondary)
                            .monospacedDigit()
                    }
                    if s.gaussianCount > 0 {
                        Text("\(Int(s.gaussianCount).formatted()) splats")
                            .foregroundStyle(.secondary)
                            .monospacedDigit()
                    }
                }

                Grid(alignment: .leadingFirstTextBaseline, horizontalSpacing: 12, verticalSpacing: 5) {
                    detailGridRow("Iteration", "\(s.iteration) / \(s.maxIterations)")
                    detailGridRow("Loss", String(format: "%.4f", s.loss))
                    detailGridRow("Train PSNR", String(format: "%.2f dB", s.psnr))
                    if let e = vm.evalResult {
                        detailGridRow("Eval Train", String(format: "%.2f dB / %.4f", e.trainPSNR, e.trainSSIM))
                        if e.testViews > 0 {
                            detailGridRow("Eval Test", String(format: "%.2f dB / %.4f", e.testPSNR, e.testSSIM))
                        }
                    } else if let lastEval = vm.evalCurveHistory.last {
                        detailGridRow("Test PSNR", String(format: "%.2f dB / %.4f", lastEval.testPSNR, lastEval.testSSIM))
                    }
                    detailGridRow("Speed", String(format: "%.1f it/s", s.itersPerSec))
                    detailGridRow("Memory", String(format: "%.0f MB", s.memoryMB))
                }
                .font(.callout)
            } else {
                VStack(alignment: .leading, spacing: 4) {
                    Text(vm.statusMessage)
                        .font(.callout)
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                    if activeStep == 0 && vm.liveSfmCameras > 0 {
                        Text("\(vm.liveSfmCameras) cameras · \(formatCount(vm.liveSfmPoints)) sparse points")
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(.tertiary)
                    }
                }
            }

            HStack(spacing: 8) {
                Toggle("Live Charts", isOn: $vm.showChartsStrip)
                    .toggleStyle(.checkbox)
                    .disabled(vm.metricsHistory.isEmpty)
                Spacer()
                Toggle("Logs", isOn: $vm.showLogDrawer)
                    .toggleStyle(.checkbox)
            }
            .font(.callout)

            Spacer()

            if vm.hasScene {
                gossamerNote("Click a photo to look through it. Drag to orbit, pinch to zoom, scroll to pan.")
            }

            VStack(spacing: 8) {
                if s.isLiveTraining && !s.isFinished {
                    Button {
                        vm.togglePauseTraining()
                    } label: {
                        Text(vm.isRunningTraining ? "Pause" : "Resume")
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(PlinthSecondaryButtonStyle(compact: true))
                    .disabled(vm.isEvaluating || vm.isLoadingScene)

                    if vm.params.evalSplit {
                        Button {
                            vm.runEvaluation()
                        } label: {
                            Text(vm.isEvaluating ? "Evaluating…" : "Evaluate Train / Test")
                                .frame(maxWidth: .infinity)
                        }
                        .buttonStyle(PlinthSecondaryButtonStyle(compact: true))
                        .disabled(vm.isEvaluating)
                    }

                    Button {
                        vm.showLiveExportSheet = true
                    } label: {
                        Text("Export Checkpoint…")
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(PlinthSecondaryButtonStyle(compact: true))
                    .disabled(!vm.hasScene || vm.isExporting)
                }

                Button {
                    vm.cancelWork()
                } label: {
                    Text("Cancel")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(PlinthDestructiveButtonStyle(compact: true))
                .keyboardShortcut(.cancelAction)
            }
        }
        .padding(18)
        .frame(maxHeight: .infinity, alignment: .top)
    }

    @ViewBuilder
    private func stepRow(title: String, stepIndex: Int, activeStep: Int, fraction: Double?) -> some View {
        let isDone = stepIndex < activeStep
        let isCurrent = stepIndex == activeStep
        VStack(alignment: .leading, spacing: 5) {
            Label {
                Text(title)
                    .font(isCurrent ? PlinthDesign.bodyMediumFont(12) : PlinthDesign.bodyFont(12))
            } icon: {
                Image(systemName: isDone ? "checkmark.circle.fill" : (isCurrent ? "circle.dotted" : "circle"))
                    .foregroundStyle(isDone ? PlinthDesign.success : (isCurrent ? PlinthDesign.accentText : PlinthDesign.secondaryText))
            }
            .foregroundStyle(isCurrent || isDone ? PlinthDesign.text : PlinthDesign.secondaryText)

            if isCurrent {
                if let fraction {
                    ProgressView(value: min(max(fraction, 0), 1))
                        .tint(PlinthDesign.purple)
                        .accessibilityLabel(title)
                } else {
                    ProgressView()
                        .tint(PlinthDesign.purple)
                        .controlSize(.small)
                }
            }
        }
        .accessibilityElement(children: .combine)
        .accessibilityValue(isDone ? "Done" : (isCurrent ? "In progress" : "Waiting"))
    }

    private func formatDuration(_ seconds: Double) -> String {
        if seconds < 10 { return "A few seconds" }
        if seconds < 55 { return "About \(Int((seconds / 5).rounded(.up)) * 5) seconds" }
        let minutes = (seconds / 30).rounded() / 2
        return minutes == 1 ? "About 1 minute" : "About \(minutes.formatted()) minutes"
    }
}

struct LiveChartsStripView: View {
    @ObservedObject var vm: StudioViewModel

    var body: some View {
        HStack(spacing: 10) {
            chartCard("Loss") {
                Chart(vm.metricsHistory) { s in
                    LineMark(x: .value("Iter", s.iteration), y: .value("Loss", s.loss))
                        .foregroundStyle(PlinthDesign.warning)
                        .interpolationMethod(.catmullRom)
                }
            }
            chartCard("PSNR (dB)") {
                Chart {
                    ForEach(vm.metricsHistory) { s in
                        LineMark(x: .value("Iter", s.iteration), y: .value("PSNR", s.psnr))
                            .foregroundStyle(PlinthDesign.purple)
                            .interpolationMethod(.catmullRom)
                    }
                    ForEach(vm.evalCurveHistory) { e in
                        LineMark(x: .value("Iter", e.iteration), y: .value("Test PSNR", e.testPSNR))
                            .foregroundStyle(PlinthDesign.success)
                            .lineStyle(StrokeStyle(lineWidth: 1.5, dash: [4, 2]))
                        PointMark(x: .value("Iter", e.iteration), y: .value("Test PSNR", e.testPSNR))
                            .foregroundStyle(PlinthDesign.success)
                            .symbolSize(18)
                    }
                }
            }
            chartCard("Gaussians") {
                Chart(vm.metricsHistory) { s in
                    AreaMark(x: .value("Iter", s.iteration), y: .value("Count", s.gaussians))
                        .foregroundStyle(PlinthDesign.cyan.opacity(0.20))
                    LineMark(x: .value("Iter", s.iteration), y: .value("Count", s.gaussians))
                        .foregroundStyle(PlinthDesign.cyan)
                }
            }
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 8)
        .frame(height: 118)
        .background(PlinthDesign.background)
    }

    private func chartCard<C: View>(_ title: String, @ViewBuilder chart: () -> C) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(title)
                .font(PlinthDesign.bodyMediumFont(10.5))
                .foregroundStyle(PlinthDesign.secondaryText)
            chart()
                .chartXAxis(.hidden)
                .chartYAxis {
                    AxisMarks(position: .leading, values: .automatic(desiredCount: 3)) {
                        AxisValueLabel().font(.system(size: 9, design: .monospaced))
                    }
                }
        }
        .padding(8)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(PlinthDesign.card, in: RoundedRectangle(cornerRadius: PlinthDesign.cornerRadius, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: PlinthDesign.cornerRadius, style: .continuous).strokeBorder(PlinthDesign.cardBorder, lineWidth: 1))
    }
}
