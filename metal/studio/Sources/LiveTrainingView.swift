import Charts
import SwiftUI

struct LiveTrainingInspectorView: View {
    @ObservedObject var vm: StudioViewModel

    var body: some View {
        let s = vm.snapshot
        let frac = s.maxIterations > 0 ? min(1.0, Double(s.iteration) / Double(s.maxIterations)) : 0.0
        let remaining = max(0, Double(s.maxIterations) - Double(s.iteration))
        let eta = (s.itersPerSec > 0.1 && !s.isFinished) ? (remaining / s.itersPerSec) : 0.0

        VStack(spacing: 0) {
            ScrollView {
                VStack(alignment: .leading, spacing: 14) {
                    // Progress card
                    inspectorCard("Training Progress", icon: "bolt.fill") {
                        HStack(alignment: .firstTextBaseline) {
                            Text("\(s.iteration)")
                                .font(.system(size: 26, weight: .bold, design: .rounded).monospacedDigit())
                            Text("/ \(s.maxIterations)")
                                .font(.callout.monospacedDigit())
                                .foregroundStyle(.secondary)
                            Spacer()
                            if s.isFinished {
                                Label("Done", systemImage: "checkmark.circle.fill")
                                    .font(.caption.weight(.semibold))
                                    .foregroundStyle(Color.igsAccent)
                            } else if vm.isRunningTraining {
                                Text(String(format: "ETA %.1fs", eta))
                                    .font(.caption.monospacedDigit())
                                    .foregroundStyle(Color.igsAccentBlue)
                            } else {
                                Text("Paused")
                                    .font(.caption.weight(.semibold))
                                    .foregroundStyle(.orange)
                            }
                        }

                        ProgressView(value: frac)
                            .tint(Color.igsAccent)

                        LazyVGrid(columns: [GridItem(.flexible()), GridItem(.flexible())], spacing: 8) {
                            kpiTile("Loss", String(format: "%.4f", s.loss), color: .orange)
                            kpiTile("Train PSNR", String(format: "%.2f dB", s.psnr), color: .igsAccent)
                            kpiTile("Speed", String(format: "%.1f it/s", s.itersPerSec), color: .igsAccentBlue)
                            kpiTile("Gaussians", formatCount(Int(s.gaussianCount)), color: .primary)
                            kpiTile("SH Degree", "L\(s.shDegree)", color: .primary)
                            kpiTile("RSS Memory", String(format: "%.0f MB", s.memoryMB), color: .secondary)
                        }
                        HStack {
                            Text("Mip Lvl: \(s.mipLevel) · Batch: \(s.batchSize)")
                                .font(.caption2.monospacedDigit())
                                .foregroundStyle(.secondary)
                            Spacer()
                            Text(String(format: "%.2fs elapsed", s.elapsedSec))
                                .font(.caption2.monospacedDigit())
                                .foregroundStyle(.secondary)
                        }
                    }

                    // Evaluation metrics
                    inspectorCard("Quality Evaluation", icon: "checkmark.seal.fill") {
                        if let e = vm.evalResult {
                            infoRow("Train PSNR", String(format: "%.2f dB (%ld)", e.trainPSNR, e.trainViews))
                            infoRow("Train SSIM", String(format: "%.4f", e.trainSSIM))
                            if e.testViews > 0 {
                                Divider()
                                infoRow("Test PSNR", String(format: "%.2f dB (%ld)", e.testPSNR, e.testViews))
                                infoRow("Test SSIM", String(format: "%.4f", e.testSSIM))
                            }
                            Text(String(format: "Evaluated in %.2fs", e.elapsedSec))
                                .font(.caption2)
                                .foregroundStyle(.secondary)
                        } else {
                            Text("Run exact GPU PSNR & 11×11 SSIM evaluation across train and holdout test views.")
                                .font(.caption2)
                                .foregroundStyle(.secondary)
                        }
                        Button {
                            vm.runEvaluation()
                        } label: {
                            HStack {
                                if vm.isEvaluating {
                                    ProgressView().controlSize(.small)
                                } else {
                                    Image(systemName: "chart.bar.xaxis")
                                }
                                Text(vm.isEvaluating ? "Evaluating…" : "Evaluate Train / Test")
                            }
                            .frame(maxWidth: .infinity)
                        }
                        .controlSize(.small)
                        .disabled(!s.isLiveTraining || vm.isEvaluating)
                    }

                    // Display toggle
                    inspectorCard("Live Telemetry", icon: "waveform.path.ecg") {
                        Toggle("Show Charts Strip", isOn: $vm.showChartsStrip)
                            .font(.caption)
                    }
                }
                .padding(14)
            }

            Divider()
            VStack(spacing: 8) {
                HStack(spacing: 8) {
                    Button {
                        vm.togglePauseTraining()
                    } label: {
                        Label(vm.isRunningTraining ? "Pause" : "Resume",
                              systemImage: vm.isRunningTraining ? "pause.fill" : "play.fill")
                            .frame(maxWidth: .infinity)
                    }
                    .disabled(!s.isLiveTraining || s.isFinished)
                    .controlSize(.large)

                    Button {
                        vm.stage = .export
                    } label: {
                        Label("Export", systemImage: "square.and.arrow.up")
                            .frame(maxWidth: .infinity)
                    }
                    .controlSize(.large)
                }

                Button {
                    vm.handoffToEdit()
                } label: {
                    Label("Hand Off to Edit Scene", systemImage: "cube.transparent")
                        .frame(maxWidth: .infinity)
                        .fontWeight(.semibold)
                }
                .buttonStyle(.borderedProminent)
                .tint(Color.igsAccent)
                .foregroundStyle(.black)
                .controlSize(.large)
                .disabled(!vm.hasScene || vm.isProcessingEdit)
            }
            .padding(14)
        }
    }

    private func kpiTile(_ label: String, _ value: String, color: Color) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(label)
                .font(.caption2)
                .foregroundStyle(.secondary)
            Text(value)
                .font(.system(size: 14, weight: .semibold, design: .rounded).monospacedDigit())
                .foregroundStyle(color)
        }
        .padding(8)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color.white.opacity(0.035), in: RoundedRectangle(cornerRadius: 8, style: .continuous))
    }
}

struct LiveChartsStripView: View {
    @ObservedObject var vm: StudioViewModel

    var body: some View {
        HStack(spacing: 12) {
            chartCard("Loss", color: .orange) {
                Chart(vm.metricsHistory) { s in
                    LineMark(x: .value("Iter", s.iteration), y: .value("Loss", s.loss))
                        .foregroundStyle(Color.orange)
                        .interpolationMethod(.catmullRom)
                }
            }
            chartCard("PSNR (dB)", color: .igsAccent) {
                Chart {
                    ForEach(vm.metricsHistory) { s in
                        LineMark(x: .value("Iter", s.iteration), y: .value("PSNR", s.psnr))
                            .foregroundStyle(Color.igsAccent)
                            .interpolationMethod(.catmullRom)
                    }
                    ForEach(vm.evalCurveHistory) { e in
                        LineMark(x: .value("Iter", e.iteration), y: .value("Test PSNR", e.testPSNR))
                            .foregroundStyle(Color.yellow)
                            .lineStyle(StrokeStyle(lineWidth: 1.5, dash: [4, 2]))
                        PointMark(x: .value("Iter", e.iteration), y: .value("Test PSNR", e.testPSNR))
                            .foregroundStyle(Color.yellow)
                            .symbolSize(18)
                    }
                }
            }
            chartCard("Gaussians", color: .igsAccentBlue) {
                Chart(vm.metricsHistory) { s in
                    AreaMark(x: .value("Iter", s.iteration), y: .value("Count", s.gaussians))
                        .foregroundStyle(Color.igsAccentBlue.opacity(0.28))
                    LineMark(x: .value("Iter", s.iteration), y: .value("Count", s.gaussians))
                        .foregroundStyle(Color.igsAccentBlue)
                }
            }
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 10)
        .frame(height: 128)
        .background(Color(red: 0.055, green: 0.065, blue: 0.085))
    }

    private func chartCard<C: View>(_ title: String, color: Color, @ViewBuilder chart: () -> C) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(title)
                .font(.caption2.weight(.semibold))
                .foregroundStyle(.secondary)
            chart()
                .chartXAxis(.hidden)
                .chartYAxis {
                    AxisMarks(position: .leading, values: .automatic(desiredCount: 3)) {
                        AxisValueLabel().font(.system(size: 9))
                    }
                }
        }
        .padding(8)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(Color.igsCard, in: RoundedRectangle(cornerRadius: 10, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: 10, style: .continuous).stroke(Color.igsCardBorder, lineWidth: 1))
    }
}
