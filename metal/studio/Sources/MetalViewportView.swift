import AppKit
import Metal
import MetalKit
import SwiftUI

struct MetalViewportView: View {
    @ObservedObject var vm: StudioViewModel

    var body: some View {
        ZStack {
            MetalViewportRepresentable(vm: vm)
                .ignoresSafeArea()

            // Draggable Split-GT divider handle
            if vm.splitGT && vm.snapshot.splitGTAvailable && vm.renderMode == 0 {
                GeometryReader { geo in
                    let x = geo.size.width * vm.splitPosition
                    ZStack {
                        Rectangle()
                            .fill(Color.white.opacity(0.85))
                            .frame(width: 2)
                            .shadow(color: .black.opacity(0.6), radius: 3)
                        Circle()
                            .fill(.ultraThinMaterial)
                            .frame(width: 28, height: 28)
                            .overlay(
                                Image(systemName: "arrow.left.and.right")
                                    .font(.system(size: 11, weight: .bold))
                                    .foregroundStyle(.white)
                            )
                            .overlay(Circle().stroke(Color.white.opacity(0.45), lineWidth: 1))
                    }
                    .position(x: x, y: geo.size.height * 0.5)
                    .gesture(
                        DragGesture(minimumDistance: 0)
                            .onChanged { value in
                                let clamped = min(max(value.location.x / max(1, geo.size.width), 0.05), 0.95)
                                vm.splitPosition = clamped
                                vm.bumpViewport()
                            }
                    )

                    // Left / Right labels
                    HStack {
                        pillLabel("Ground Truth")
                        Spacer()
                        pillLabel("InstantGS Render")
                    }
                    .padding(.horizontal, 14)
                    .padding(.top, 52)
                    .allowsHitTesting(false)
                }
            }

            // Top-left live status badge
            VStack {
                HStack {
                    topBadge
                    Spacer()
                    if vm.isLoadingScene || vm.isProcessingEdit {
                        HStack(spacing: 6) {
                            ProgressView().controlSize(.small)
                            Text(vm.statusMessage)
                                .font(.caption.weight(.medium))
                        }
                        .padding(.horizontal, 10)
                        .padding(.vertical, 6)
                        .background(.ultraThinMaterial, in: Capsule())
                        .overlay(Capsule().stroke(Color.white.opacity(0.14), lineWidth: 1))
                    }
                }
                .padding(12)
                Spacer()
                bottomHUD
                    .padding(.bottom, 14)
                    .padding(.horizontal, 14)
            }
        }
        .background(Color(red: 0.05, green: 0.06, blue: 0.08))
    }

    private func pillLabel(_ text: String) -> some View {
        Text(text)
            .font(.system(size: 10, weight: .semibold))
            .foregroundStyle(.white.opacity(0.92))
            .padding(.horizontal, 8)
            .padding(.vertical, 3)
            .background(.black.opacity(0.55), in: Capsule())
    }

    private var topBadge: some View {
        HStack(spacing: 8) {
            Circle()
                .fill(vm.isRunningTraining ? Color.igsAccent : Color.igsAccentBlue)
                .frame(width: 7, height: 7)
                .shadow(color: vm.isRunningTraining ? .igsAccent : .clear, radius: 4)
            Text("Metal 4.1")
                .font(.caption.weight(.semibold))
            Text("·")
                .foregroundStyle(.secondary)
            Text(vm.engine.deviceName)
                .font(.caption)
                .foregroundStyle(.secondary)
            if vm.hasScene {
                Text("·")
                    .foregroundStyle(.secondary)
                Text("\(formatCount(Int(vm.snapshot.aliveCount))) splats")
                    .font(.caption.monospacedDigit().weight(.medium))
                if vm.frameMs > 0 {
                    Text("·")
                        .foregroundStyle(.secondary)
                    Text(String(format: "%.1f ms", vm.frameMs))
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(Color.igsAccent)
                }
            }
        }
        .padding(.horizontal, 11)
        .padding(.vertical, 6)
        .background(.ultraThinMaterial, in: Capsule())
        .overlay(Capsule().stroke(Color.white.opacity(0.14), lineWidth: 1))
    }

    private var bottomHUD: some View {
        HStack(spacing: 10) {
            // Render mode
            Picker("", selection: $vm.renderMode) {
                Label("RGB", systemImage: "photo").tag(0)
                Label("Depth", systemImage: "waveform.path.ecg.rectangle").tag(1)
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            .frame(width: 132)
            .onChange(of: vm.renderMode) { _, _ in vm.bumpViewport() }

            Divider().frame(height: 18)

            // Split-GT toggle
            if vm.snapshot.splitGTAvailable {
                Toggle(isOn: $vm.splitGT) {
                    Label("Split GT", systemImage: "rectangle.split.2x1")
                        .font(.caption.weight(.medium))
                }
                .toggleStyle(.button)
                .controlSize(.small)
                .onChange(of: vm.splitGT) { _, _ in vm.bumpViewport() }
            }

            // Turntable toggle
            Toggle(isOn: $vm.turntable) {
                Image(systemName: "arrow.trianglehead.2.clockwise.rotate.90")
            }
            .toggleStyle(.button)
            .controlSize(.small)
            .help("Turntable orbit")

            // FP16 compact toggle (Edit/View mode only)
            if !vm.snapshot.isLiveTraining && vm.hasScene {
                Button {
                    vm.toggleFP16()
                } label: {
                    Text(vm.compactFP16 ? "FP16" : "FP32")
                        .font(.caption2.weight(.bold).monospaced())
                        .foregroundStyle(vm.compactFP16 ? Color.igsAccent : Color.primary)
                }
                .controlSize(.small)
                .help("Toggle compact 24B FP16 inference layout")
            }

            if vm.snapshot.cameraCount > 0 {
                Divider().frame(height: 18)
                HStack(spacing: 4) {
                    Button {
                        vm.engine.stepCameraDelta(-1)
                        vm.snapshot = vm.engine.currentSnapshot()
                        vm.bumpViewport()
                    } label: {
                        Image(systemName: "chevron.left")
                    }
                    .controlSize(.small)
                    Text("\(vm.snapshot.currentCameraIndex + 1)/\(vm.snapshot.cameraCount)")
                        .font(.caption.monospacedDigit())
                        .frame(minWidth: 50)
                    Button {
                        vm.engine.stepCameraDelta(1)
                        vm.snapshot = vm.engine.currentSnapshot()
                        vm.bumpViewport()
                    } label: {
                        Image(systemName: "chevron.right")
                    }
                    .controlSize(.small)
                }
            }

            Divider().frame(height: 18)

            Button {
                vm.engine.resetCamera()
                vm.snapshot = vm.engine.currentSnapshot()
                vm.bumpViewport()
            } label: {
                Image(systemName: "scope")
            }
            .controlSize(.small)
            .help("Reset camera (R)")

            Button {
                vm.saveSnapshotPNG()
            } label: {
                Image(systemName: "camera.fill")
            }
            .controlSize(.small)
            .help("Save 1080p PNG snapshot")
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 7)
        .background(.ultraThinMaterial, in: Capsule())
        .overlay(Capsule().stroke(Color.white.opacity(0.14), lineWidth: 1))
        .shadow(color: .black.opacity(0.35), radius: 12, y: 4)
    }
}

struct MetalViewportRepresentable: NSViewRepresentable {
    @ObservedObject var vm: StudioViewModel

    func makeNSView(context: Context) -> InteractiveMTKView {
        let view = InteractiveMTKView(frame: .zero, device: vm.engine.device)
        view.vm = vm
        view.colorPixelFormat = .bgra8Unorm
        view.framebufferOnly = false
        view.isPaused = false
        view.enableSetNeedsDisplay = false
        view.preferredFramesPerSecond = 60
        view.clearColor = MTLClearColor(red: 0.05, green: 0.06, blue: 0.08, alpha: 1.0)
        view.delegate = context.coordinator
        return view
    }

    func updateNSView(_ nsView: InteractiveMTKView, context: Context) {
        nsView.vm = vm
        context.coordinator.vm = vm
    }

    func makeCoordinator() -> Coordinator {
        Coordinator(vm: vm)
    }

    final class Coordinator: NSObject, MTKViewDelegate {
        weak var vm: StudioViewModel?
        private let ringSize = 3
        private var offscreenRing: [MTLTexture?] = [nil, nil, nil]
        private var slotLastBlitVal: [UInt64] = [0, 0, 0]
        private var presentEvent: MTLSharedEvent?
        private var nextEventVal: UInt64 = 1
        private var lastRenderedSlot: Int = 0
        private var texW: Int = 0
        private var texH: Int = 0
        private var lastTick: CFTimeInterval = CACurrentMediaTime()
        private var lastDrawnRevision: UInt64 = UInt64.max
        private var lastMsReport: CFTimeInterval = 0

        init(vm: StudioViewModel) {
            self.vm = vm
            self.presentEvent = vm.engine.device.makeSharedEvent()
        }

        func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {
            texW = 0
            texH = 0
            lastDrawnRevision = UInt64.max
        }

        private func ensureOffscreenRing(device: MTLDevice, width: Int, height: Int) -> Bool {
            if texW == width && texH == height && offscreenRing[0] != nil {
                return true
            }
            guard width > 0, height > 0 else { return false }
            let desc = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: .bgra8Unorm,
                width: width,
                height: height,
                mipmapped: false
            )
            desc.usage = [.shaderWrite, .shaderRead]
            desc.storageMode = .private
            var ring: [MTLTexture?] = []
            ring.reserveCapacity(ringSize)
            for _ in 0..<ringSize {
                guard let tex = device.makeTexture(descriptor: desc) else { return false }
                ring.append(tex)
            }
            offscreenRing = ring
            slotLastBlitVal = [0, 0, 0]
            lastRenderedSlot = 0
            texW = width
            texH = height
            lastDrawnRevision = UInt64.max
            return true
        }

        func draw(in view: MTKView) {
            guard let vm, let drawable = view.currentDrawable else { return }
            let now = CACurrentMediaTime()
            let dt = Float(min(0.1, max(0.0, now - lastTick)))
            lastTick = now

            if vm.turntable && vm.hasScene {
                vm.engine.turntableStepDt(dt)
                vm.viewportRevision &+= 1
            }

            if let mv = view as? InteractiveMTKView {
                mv.stepKeyboardFly(dt: dt)
            }

            let dstTex = drawable.texture
            let w = dstTex.width
            let h = dstTex.height
            guard w > 0, h > 0 else { return }

            guard vm.hasScene else {
                // Present clear dark slate when no scene is loaded
                if let rpd = view.currentRenderPassDescriptor,
                   let cb = vm.engine.commandQueue.makeCommandBuffer(),
                   let enc = cb.makeRenderCommandEncoder(descriptor: rpd) {
                    enc.endEncoding()
                    cb.present(drawable)
                    cb.commit()
                }
                return
            }

            guard ensureOffscreenRing(device: vm.engine.device, width: w, height: h) else {
                return
            }

            let rev = vm.viewportRevision
            let needsRender = (rev != lastDrawnRevision) || vm.isRunningTraining
            var useSlot = lastRenderedSlot
            if needsRender {
                let signaled = presentEvent?.signaledValue ?? UInt64.max
                var freeSlot: Int?
                for off in 1...ringSize {
                    let cand = (lastRenderedSlot + off) % ringSize
                    if signaled >= slotLastBlitVal[cand] {
                        freeSlot = cand
                        break
                    }
                }
                if let targetSlot = freeSlot, let targetTex = offscreenRing[targetSlot] {
                    var ms: Double = 0
                    let ok: Bool
                    do {
                        try vm.engine.render(
                            to: targetTex,
                            width: UInt32(w),
                            height: UInt32(h),
                            renderMode: vm.renderMode,
                            splatScale: vm.splatScale,
                            frameMs: &ms
                        )
                        ok = true
                    } catch {
                        ok = false
                    }
                    if ok {
                        lastRenderedSlot = targetSlot
                        useSlot = targetSlot
                        lastDrawnRevision = rev
                        if now - lastMsReport >= 0.15 {
                            lastMsReport = now
                            let capturedMs = ms
                            Task { @MainActor in vm.frameMs = capturedMs }
                        }
                    }
                }
            }

            guard let splatTex = offscreenRing[useSlot],
                  let cb = vm.engine.commandQueue.makeCommandBuffer(),
                  let blit = cb.makeBlitCommandEncoder() else { return }

            if vm.splitGT && vm.renderMode == 0,
               let gtTex = vm.engine.gtTextureForCurrentCamera(withWidth: UInt32(w), height: UInt32(h)) {
                let splitX = max(1, min(w - 1, Int(Double(w) * vm.splitPosition)))
                // Right side: InstantGS render
                blit.copy(
                    from: splatTex,
                    sourceSlice: 0,
                    sourceLevel: 0,
                    sourceOrigin: MTLOrigin(x: splitX, y: 0, z: 0),
                    sourceSize: MTLSize(width: w - splitX, height: h, depth: 1),
                    to: dstTex,
                    destinationSlice: 0,
                    destinationLevel: 0,
                    destinationOrigin: MTLOrigin(x: splitX, y: 0, z: 0)
                )
                // Left side: viewport-resampled GT texture (exact framing & full coverage)
                blit.copy(
                    from: gtTex,
                    sourceSlice: 0,
                    sourceLevel: 0,
                    sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
                    sourceSize: MTLSize(width: min(splitX, gtTex.width), height: min(h, gtTex.height), depth: 1),
                    to: dstTex,
                    destinationSlice: 0,
                    destinationLevel: 0,
                    destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0)
                )
            } else {
                blit.copy(
                    from: splatTex,
                    sourceSlice: 0,
                    sourceLevel: 0,
                    sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
                    sourceSize: MTLSize(width: w, height: h, depth: 1),
                    to: dstTex,
                    destinationSlice: 0,
                    destinationLevel: 0,
                    destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0)
                )
            }

            blit.endEncoding()
            if let ev = presentEvent {
                let sig = nextEventVal
                nextEventVal &+= 1
                cb.encodeSignalEvent(ev, value: sig)
                slotLastBlitVal[useSlot] = sig
            }
            cb.present(drawable)
            cb.commit()
        }
    }
}

final class InteractiveMTKView: MTKView {
    weak var vm: StudioViewModel?
    private var lastMouse: NSPoint = .zero
    private var heldKeys = Set<UInt16>()

    override var acceptsFirstResponder: Bool { true }

    override func mouseDown(with event: NSEvent) {
        window?.makeFirstResponder(self)
        lastMouse = convert(event.locationInWindow, from: nil)
    }

    override func mouseDragged(with event: NSEvent) {
        guard let vm else { return }
        let p = convert(event.locationInWindow, from: nil)
        let dx = Float(p.x - lastMouse.x)
        let dy = Float(lastMouse.y - p.y)
        lastMouse = p
        if event.modifierFlags.contains(.option) {
            vm.engine.panDeltaX(dx, dy: dy)
        } else {
            vm.engine.orbitDeltaX(dx, dy: dy)
        }
        vm.bumpViewport()
    }

    override func otherMouseDown(with event: NSEvent) {
        lastMouse = convert(event.locationInWindow, from: nil)
    }

    override func otherMouseDragged(with event: NSEvent) {
        guard let vm else { return }
        let p = convert(event.locationInWindow, from: nil)
        vm.engine.panDeltaX(Float(p.x - lastMouse.x), dy: Float(lastMouse.y - p.y))
        lastMouse = p
        vm.bumpViewport()
    }

    override func rightMouseDown(with event: NSEvent) {
        window?.makeFirstResponder(self)
        lastMouse = convert(event.locationInWindow, from: nil)
    }

    override func rightMouseDragged(with event: NSEvent) {
        guard let vm else { return }
        let p = convert(event.locationInWindow, from: nil)
        vm.engine.orbitDeltaX(Float(p.x - lastMouse.x) * 0.75, dy: Float(lastMouse.y - p.y) * 0.75)
        lastMouse = p
        vm.bumpViewport()
    }

    override func scrollWheel(with event: NSEvent) {
        guard let vm else { return }
        vm.engine.zoomDelta(Float(event.scrollingDeltaY) * (event.hasPreciseScrollingDeltas ? 0.12 : 0.8))
        vm.bumpViewport()
    }

    override func magnify(with event: NSEvent) {
        guard let vm else { return }
        vm.engine.zoomDelta(Float(event.magnification) * 8.0)
        vm.bumpViewport()
    }

    override func keyDown(with event: NSEvent) {
        heldKeys.insert(event.keyCode)
        guard let vm else { return }
        switch event.charactersIgnoringModifiers?.lowercased() {
        case "r":
            vm.engine.resetCamera()
            vm.snapshot = vm.engine.currentSnapshot()
            vm.bumpViewport()
        case "[":
            vm.engine.stepCameraDelta(-1)
            vm.snapshot = vm.engine.currentSnapshot()
            vm.bumpViewport()
        case "]":
            vm.engine.stepCameraDelta(1)
            vm.snapshot = vm.engine.currentSnapshot()
            vm.bumpViewport()
        case " ":
            vm.togglePauseTraining()
        default:
            super.keyDown(with: event)
        }
    }

    override func keyUp(with event: NSEvent) {
        heldKeys.remove(event.keyCode)
    }

    func stepKeyboardFly(dt: Float) {
        guard let vm, !heldKeys.isEmpty else { return }
        var fwd: Float = 0, right: Float = 0, up: Float = 0
        if heldKeys.contains(13) { fwd += 1 }    // W
        if heldKeys.contains(1)  { fwd -= 1 }    // S
        if heldKeys.contains(2)  { right += 1 }  // D
        if heldKeys.contains(0)  { right -= 1 }  // A
        if heldKeys.contains(14) { up += 1 }     // E
        if heldKeys.contains(12) { up -= 1 }     // Q
        if fwd != 0 || right != 0 || up != 0 {
            let fast = NSEvent.modifierFlags.contains(.shift)
            vm.engine.flyForward(fwd, right: right, up: up, dt: dt, fast: fast)
            vm.bumpViewport()
        }
    }
}
