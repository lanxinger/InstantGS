import AppKit
import SwiftUI

final class StudioAppDelegate: NSObject, NSApplicationDelegate {
    var onOpenURLs: (([URL]) -> Void)?
    var pendingURLs: [URL] = []

    func application(_ application: NSApplication, open urls: [URL]) {
        if let handler = onOpenURLs {
            handler(urls)
        } else {
            pendingURLs.append(contentsOf: urls)
        }
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        true
    }
}

@main
struct InstantGSStudioApp: App {
    @NSApplicationDelegateAdaptor(StudioAppDelegate.self) private var appDelegate
    @StateObject private var vm = StudioViewModel()

    var body: some Scene {
        WindowGroup("InstantGS Studio") {
            ContentView(vm: vm)
                .onAppear {
                    appDelegate.onOpenURLs = { urls in
                        guard let first = urls.first else { return }
                        Task { @MainActor in vm.ingest(url: first) }
                    }
                    if let first = appDelegate.pendingURLs.first {
                        appDelegate.pendingURLs.removeAll()
                        vm.ingest(url: first)
                    }
                    // Also support CLI argument launch: InstantGSStudio.app/Contents/MacOS/InstantGSStudio <path>
                    let args = Array(CommandLine.arguments.dropFirst())
                    if let pathArg = args.first(where: { !$0.hasPrefix("-") }),
                       FileManager.default.fileExists(atPath: pathArg) {
                        vm.ingest(url: URL(fileURLWithPath: pathArg))
                    }
                }
        }
        .defaultSize(width: 1440, height: 900)
        .windowStyle(.titleBar)
        .windowToolbarStyle(.unified)
        .commands {
            CommandGroup(replacing: .newItem) {
                Button("Open Input or Scene…") {
                    vm.openPanelForInput()
                }
                .keyboardShortcut("o", modifiers: .command)
            }
            CommandGroup(replacing: .undoRedo) {
                Button("Undo Edit") { vm.undo() }
                    .keyboardShortcut("z", modifiers: .command)
                    .disabled(!vm.snapshot.canUndo)
                Button("Redo Edit") { vm.redo() }
                    .keyboardShortcut("z", modifiers: [.command, .shift])
                    .disabled(!vm.snapshot.canRedo)
            }
            CommandMenu("Pipeline") {
                Button("Start Training") { vm.startTraining() }
                    .keyboardShortcut("r", modifiers: .command)
                    .disabled(vm.selectedURL == nil || vm.probe?.isTrainedScene == true)
                Button(vm.isRunningTraining ? "Pause Training" : "Resume Training") {
                    vm.togglePauseTraining()
                }
                .disabled(!vm.snapshot.isLiveTraining || vm.snapshot.isFinished)
                Divider()
                Button("Evaluate Train / Test") { vm.runEvaluation() }
                    .disabled(!vm.snapshot.isLiveTraining)
                Button("Hand Off to Edit Scene") { vm.handoffToEdit() }
                    .disabled(!vm.hasScene)
                Divider()
                Button("Open Export Studio") { vm.stage = .export }
                    .keyboardShortcut("e", modifiers: .command)
                    .disabled(!vm.hasScene)
            }
        }
    }
}
