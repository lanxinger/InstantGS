import AppKit
import Metal
import MetalKit
import SwiftUI

struct MetalViewportView: View {
    @ObservedObject var vm: StudioViewModel

    var body: some View {
        ZStack {
            MetalViewportRepresentable(vm: vm)

            // Draggable Split-GT divider handle
            if vm.splitGT && vm.snapshot.splitGTAvailable && vm.renderMode == 0 {
                GeometryReader { geo in
                    let x = geo.size.width * vm.splitPosition
                    ZStack {
                        Rectangle()
                            .fill(Color.white.opacity(0.85))
                            .frame(width: 2)
                            .shadow(color: .black.opacity(0.55), radius: 2)
                        Circle()
                            .fill(.regularMaterial)
                            .frame(width: 26, height: 26)
                            .overlay(
                                Image(systemName: "arrow.left.and.right")
                                    .font(.system(size: 10, weight: .bold))
                                    .foregroundStyle(.primary)
                            )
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

                    HStack {
                        Text("Ground Truth")
                            .font(PlinthDesign.bodyMediumFont(10.5))
                            .padding(.horizontal, 8)
                            .padding(.vertical, 3)
                            .background(.regularMaterial, in: Capsule())
                        Spacer()
                        Text("Render")
                            .font(PlinthDesign.bodyMediumFont(10.5))
                            .padding(.horizontal, 8)
                            .padding(.vertical, 3)
                            .background(.regularMaterial, in: Capsule())
                    }
                    .padding(.horizontal, 12)
                    .padding(.top, 12)
                    .allowsHitTesting(false)
                }
            }
        }
        .background(PlinthDesign.viewportBackground)
        .overlay(alignment: .topLeading) {
            if vm.isLoadingScene || vm.isProcessingEdit || (vm.isPreprocessing && vm.isSparsePreviewOnly) {
                HStack(spacing: 6) {
                    ProgressView().controlSize(.small)
                    if vm.isPreprocessing && vm.isSparsePreviewOnly {
                        Text("\(vm.statusMessage) · \(vm.liveSfmCameras) cams · \(formatCount(vm.liveSfmPoints)) pts")
                            .font(PlinthDesign.bodyFont(11.5))
                    } else {
                        Text(vm.statusMessage)
                            .font(PlinthDesign.bodyFont(11.5))
                    }
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 6)
                .background(.regularMaterial, in: RoundedRectangle(cornerRadius: PlinthDesign.cornerRadius, style: .continuous))
                .overlay(RoundedRectangle(cornerRadius: PlinthDesign.cornerRadius, style: .continuous).strokeBorder(PlinthDesign.separator.opacity(0.5), lineWidth: 0.75))
                .padding(10)
            }
        }
        .overlay(alignment: .topTrailing) {
            if vm.hasScene {
                HStack(spacing: 6) {
                    PlinthSegmentedPicker(
                        selection: $vm.renderMode,
                        items: [0, 1],
                        label: { $0 == 0 ? "RGB" : "Depth" },
                        compact: true
                    )
                    .frame(width: 108)
                    .onChange(of: vm.renderMode) { _, _ in vm.bumpViewport() }

                    if vm.snapshot.splitGTAvailable {
                        Toggle("Split GT", isOn: $vm.splitGT)
                            .toggleStyle(PlinthToolbarToggleStyle())
                            .help("Compare against Ground Truth (⌘G)")
                            .onChange(of: vm.splitGT) { _, _ in vm.bumpViewport() }
                    }

                    if vm.snapshot.cameraCount > 0 {
                        Toggle("Cameras", systemImage: "camera.viewfinder", isOn: $vm.showCameras)
                            .toggleStyle(PlinthToolbarToggleStyle())
                            .labelStyle(.iconOnly)
                            .help("Show or hide 3D camera frustums (⌘K)")
                            .onChange(of: vm.showCameras) { _, _ in vm.bumpViewport() }
                    }

                    if !vm.snapshot.isLiveTraining {
                        Button(vm.compactFP16 ? "FP16" : "FP32") {
                            vm.toggleFP16()
                        }
                        .buttonStyle(PlinthToolbarButtonStyle(isActive: vm.compactFP16))
                        .accessibilityLabel("Compact FP16 Layout")
                        .accessibilityValue(vm.compactFP16 ? "On" : "Off")
                        .accessibilityAddTraits(vm.compactFP16 ? .isSelected : [])
                        .accessibilityRemoveTraits(vm.compactFP16 ? [] : .isSelected)
                        .help("Toggle compact 24B FP16 inference layout")
                    }

                    Toggle("Auto-Orbit", systemImage: "arrow.trianglehead.2.clockwise.rotate.90", isOn: $vm.turntable)
                        .toggleStyle(PlinthToolbarToggleStyle())
                        .labelStyle(.iconOnly)
                        .help("Auto-orbit camera")

                    Button("Show Everything", systemImage: "arrow.up.left.and.arrow.down.right") {
                        vm.resetCameraOverview()
                    }
                    .buttonStyle(PlinthToolbarButtonStyle())
                    .labelStyle(.iconOnly)
                    .help("Reset camera view (⌘0)")

                    Button("Snapshot", systemImage: "camera") {
                        vm.saveSnapshotPNG()
                    }
                    .buttonStyle(PlinthToolbarButtonStyle())
                    .labelStyle(.iconOnly)
                    .disabled(vm.isSparsePreviewOnly)
                    .help("Save 1080p PNG snapshot (⇧⌘S)")
                }
                .padding(6)
                .background(.regularMaterial, in: RoundedRectangle(cornerRadius: PlinthDesign.cornerRadius, style: .continuous))
                .overlay(RoundedRectangle(cornerRadius: PlinthDesign.cornerRadius, style: .continuous).strokeBorder(PlinthDesign.separator.opacity(0.5), lineWidth: 0.75))
                .padding(10)
            }
        }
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
        view.clearColor = MTLClearColor(red: 14.0 / 255.0, green: 19.0 / 255.0, blue: 20.0 / 255.0, alpha: 1.0)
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
                if let rpd = view.currentRenderPassDescriptor,
                   let cb = vm.engine.commandQueue.makeCommandBuffer(),
                   let enc = cb.makeRenderCommandEncoder(descriptor: rpd) {
                    enc.endEncoding()
                    cb.present(drawable)
                    cb.commit()
                }
                return
            }

            // Sparse COLMAP preview mode (3D camera frustums + sparse points before training starts).
            if vm.isSparsePreviewOnly {
                guard let cb = vm.engine.commandQueue.makeCommandBuffer() else { return }
                vm.engine.renderOverlays(
                    to: cb,
                    texture: dstTex,
                    width: UInt32(w),
                    height: UInt32(h),
                    clearBackground: true,
                    showCameras: vm.showCameras,
                    showSparsePoints: true,
                    selectedCamera: vm.selectedCameraIndexForOverlay
                )
                cb.present(drawable)
                cb.commit()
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
            if vm.showCameras && vm.snapshot.cameraCount > 0 {
                vm.engine.renderOverlays(
                    to: cb,
                    texture: dstTex,
                    width: UInt32(w),
                    height: UInt32(h),
                    clearBackground: false,
                    showCameras: true,
                    showSparsePoints: false,
                    selectedCamera: vm.selectedCameraIndexForOverlay
                )
            }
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
    private var mouseDownPoint: NSPoint?
    private var heldKeys = Set<UInt16>()

    override var acceptsFirstResponder: Bool { true }

    override func mouseDown(with event: NSEvent) {
        window?.makeFirstResponder(self)
        let p = convert(event.locationInWindow, from: nil)
        lastMouse = p
        mouseDownPoint = p
    }

    override func mouseUp(with event: NSEvent) {
        defer { mouseDownPoint = nil }
        guard let vm, let start = mouseDownPoint, vm.showCameras, vm.snapshot.cameraCount > 0 else { return }
        let p = convert(event.locationInWindow, from: nil)
        guard hypot(p.x - start.x, p.y - start.y) <= 3.5 else { return }
        let scale = Float(window?.backingScaleFactor ?? 2.0)
        let pw = UInt32(max(1, Int((bounds.width * CGFloat(scale)).rounded())))
        let ph = UInt32(max(1, Int((bounds.height * CGFloat(scale)).rounded())))
        let px = Float(p.x) * scale
        let py = Float(bounds.height - p.y) * scale
        vm.pickCameraAt(px: px, py: py, width: pw, height: ph, radius: 14.0 * scale)
    }

    override func mouseDragged(with event: NSEvent) {
        guard let vm else { return }
        let p = convert(event.locationInWindow, from: nil)
        if let start = mouseDownPoint, hypot(p.x - start.x, p.y - start.y) > 3.5 {
            mouseDownPoint = nil
        }
        let dx = Float(p.x - lastMouse.x)
        let dy = Float(lastMouse.y - p.y)
        lastMouse = p
        let flags = event.modifierFlags
        if flags.contains(.option) || flags.contains(.shift) {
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
        vm.engine.panDeltaX(Float(p.x - lastMouse.x), dy: Float(lastMouse.y - p.y))
        lastMouse = p
        vm.bumpViewport()
    }

    override func scrollWheel(with event: NSEvent) {
        guard let vm else { return }
        if event.hasPreciseScrollingDeltas {
            vm.engine.panDeltaX(Float(event.scrollingDeltaX), dy: Float(event.scrollingDeltaY))
        } else {
            vm.engine.zoomDelta(Float(event.scrollingDeltaY) * 0.8)
        }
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
            vm.resetCameraOverview()
        case "[":
            vm.stepPhoto(-1)
        case "]":
            vm.stepPhoto(1)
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
