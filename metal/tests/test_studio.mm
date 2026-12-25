#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#import "metal/studio/Bridge/IGSStudioEngine.h"

namespace fs = std::filesystem;

namespace {

void check(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("ASSERT FAILED: " + msg);
}

void verify_texture_has_signal(id<MTLTexture> tex, const std::string& label) {
    const NSUInteger w = tex.width, h = tex.height;
    std::vector<uint8_t> buf(w * h * 4u, 0);
    [tex getBytes:buf.data() bytesPerRow:w * 4u fromRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:0];
    size_t nonzero = 0;
    for (size_t i = 0; i < w * h; ++i) {
        if (buf[4 * i + 0] > 2 || buf[4 * i + 1] > 2 || buf[4 * i + 2] > 2) ++nonzero;
    }
    std::printf("[Studio Test] %s texture: %zu/%lu non-black pixels\n",
                label.c_str(), nonzero, static_cast<unsigned long>(w * h));
    check(nonzero > (w * h) / 20u, label + " render must contain visible scene pixels");
}

}  // namespace

int main() {
    @autoreleasepool {
        try {
            const std::string dataset = fs::is_directory("build/datasets/playroom")
                ? "build/datasets/playroom"
                : "";
            if (dataset.empty()) {
                std::printf("[Studio Test] Skipping real-scene playroom test (dataset not found)\n");
                return 0;
            }

            const std::string outDir = "/tmp/igs_studio_test";
            fs::remove_all(outDir);
            fs::create_directories(outDir);

            // 1. Initialize engine
            NSError* err = nil;
            IGSStudioEngine* eng = [[IGSStudioEngine alloc] initWithMetallibPath:@"build/instantgs_metal.metallib"
                                                                           error:&err];
            check(eng != nil, err ? [err.localizedDescription UTF8String] : "engine init failed");
            std::printf("[Studio Test] Device: %s\n", [eng.deviceName UTF8String]);

            // 2. Probe input
            IGSProbeResult* pr = [IGSStudioEngine probeInputAtPath:[NSString stringWithUTF8String:dataset.c_str()]];
            check([pr.kind isEqualToString:@"COLMAP"], "playroom should probe as COLMAP");
            check(pr.viewCount > 50, "playroom should have > 50 views");
            check(pr.previewImagePaths.count >= 4, "playroom should provide preview thumbnails");
            std::printf("[Studio Test] Probe: %s (%ld views, %lu thumbs)\n",
                        [pr.kind UTF8String], (long)pr.viewCount,
                        static_cast<unsigned long>(pr.previewImagePaths.count));

            // 3. Start live training (2DGS + distortion + Mip + evalSplit)
            IGSTrainConfig* cfg = [[IGSTrainConfig alloc] init];
            cfg.sourcePath = [NSString stringWithUTF8String:dataset.c_str()];
            cfg.outputDir = [NSString stringWithUTF8String:outDir.c_str()];
            cfg.iterations = 100;
            cfg.resolution = 2;
            cfg.evalSplit = YES;
            cfg.useMipSplatting = YES;
            cfg.use2DGS = YES;
            cfg.lambdaNormal = 0.05f;
            cfg.lambdaDistort = 2.0f;
            cfg.depthsDir = @"none";
            check([eng startTrainingWithConfig:cfg error:&err],
                  err ? [err.localizedDescription UTF8String] : "startTraining failed");
            check(eng.isLiveTraining, "engine must report live training");

            IGSTrainingSnapshot* snap = [eng stepTraining:100];
            check(snap.isFinished && snap.iteration == 100, "should reach iter 100");
            std::printf("[Studio Test] Live train: iter=%u  P=%u  loss=%.4f  psnr=%.2f dB  %.2fs (%.1f it/s)\n",
                        snap.iteration, snap.gaussianCount, snap.loss, snap.psnr,
                        snap.elapsedSec, snap.itersPerSec);

            // 4. Render RGB & Depth to real bgra8Unorm MTLTextures + GT texture + PNG snapshot
            const uint32_t W = 320, H = 240;
            MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                          width:W height:H mipmapped:NO];
            td.usage = MTLTextureUsageShaderWrite | MTLTextureUsageShaderRead;
            id<MTLTexture> texRGB = [eng.device newTextureWithDescriptor:td];
            id<MTLTexture> texDepth = [eng.device newTextureWithDescriptor:td];
            double msRGB = 0, msDepth = 0;
            check([eng renderToTexture:texRGB width:W height:H renderMode:0 splatScale:1.0f frameMs:&msRGB error:&err],
                  err ? [err.localizedDescription UTF8String] : "RGB render failed");
            check([eng renderToTexture:texDepth width:W height:H renderMode:1 splatScale:1.0f frameMs:&msDepth error:&err],
                  err ? [err.localizedDescription UTF8String] : "Depth render failed");
            verify_texture_has_signal(texRGB, "RGB");
            verify_texture_has_signal(texDepth, "Depth");

            id<MTLTexture> gtTex = [eng gtTextureForCurrentCamera];
            check(gtTex != nil && gtTex.width > 0 && gtTex.height > 0, "GT texture upload failed");

            NSString* pngPath = [NSString stringWithUTF8String:(outDir + "/viewport.png").c_str()];
            check([eng saveViewportPNGToPath:pngPath width:W height:H renderMode:0 splatScale:1.0f error:&err],
                  err ? [err.localizedDescription UTF8String] : "saveViewportPNG failed");
            check(fs::file_size(outDir + "/viewport.png") > 1000, "viewport PNG is empty");

            // 5. Evaluate Train / Test PSNR & SSIM
            IGSEvalResult* ev = [eng evaluateSession:&err];
            check(ev != nil, err ? [err.localizedDescription UTF8String] : "evaluateSession failed");
            check(std::isfinite(ev.trainPSNR) && ev.trainPSNR > 5.0f && ev.trainViews > 0, "invalid train eval");
            check(std::isfinite(ev.testPSNR) && ev.testPSNR > 5.0f && ev.testViews > 0, "invalid test eval");
            std::printf("[Studio Test] Eval: Train=%.2f dB / %.4f (%ld)  Test=%.2f dB / %.4f (%ld)  %.2fs\n",
                        ev.trainPSNR, ev.trainSSIM, (long)ev.trainViews,
                        ev.testPSNR, ev.testSSIM, (long)ev.testViews, ev.elapsedSec);

            // 6. Export live checkpoint + photo-projected textured USDZ/GLB
            IGSMeshExportConfig* mcfg = [[IGSMeshExportConfig alloc] init];
            mcfg.resolution = 128;
            mcfg.maxViews = 24;
            mcfg.targetFaces = 12000;
            mcfg.bakeTexture = YES;
            mcfg.photoProject = YES;
            mcfg.photoViews = 12;
            mcfg.atlasRes = 1024;
            IGSExportResult* rUsdz = [eng exportMeshToPath:[NSString stringWithUTF8String:(outDir + "/scene.usdz").c_str()]
                                                    config:mcfg error:&err];
            check(rUsdz != nil && rUsdz.fileSizeBytes > 1000 && rUsdz.faceCount > 100,
                  err ? [err.localizedDescription UTF8String] : "USDZ export failed");
            if (fs::exists("/usr/bin/usdchecker")) {
                const std::string cmd = "/usr/bin/usdchecker \"" + outDir + "/scene.usdz\" > /dev/null 2>&1";
                check(std::system(cmd.c_str()) == 0, "usdchecker failed on Studio USDZ export");
            }
            IGSExportResult* rGlb = [eng exportMeshToPath:[NSString stringWithUTF8String:(outDir + "/scene.glb").c_str()]
                                                   config:mcfg error:&err];
            check(rGlb != nil && rGlb.fileSizeBytes > 1000, "GLB export failed");
            IGSExportResult* rCkpt = [eng exportPLYCheckpointToDir:[NSString stringWithUTF8String:(outDir + "/ckpt").c_str()]
                                                             error:&err];
            check(rCkpt != nil && rCkpt.fileSizeBytes > 1000, "Checkpoint export failed");

            // 7. Live -> Edit handoff + edit operations + undo/redo + GPU Morton decimation
            check([eng handoffLiveToEdit:&err], err ? [err.localizedDescription UTF8String] : "handoff failed");
            check(eng.isEditing && !eng.isLiveTraining, "must be in Edit mode after handoff");

            IGSSceneBounds* b0 = [eng sceneBounds];
            [eng autoLevelPCA];
            [eng recenterScene];
            const NSInteger beforeCrop = [eng sceneBounds].aliveCount;
            IGSSceneBounds* b1 = [eng sceneBounds];
            [eng cropBoxMinX:b1.minX * 0.5f minY:b1.minY * 0.5f minZ:b1.minZ * 0.5f
                        maxX:b1.maxX * 0.5f maxY:b1.maxY * 0.5f maxZ:b1.maxZ * 0.5f
                  keepInside:YES];
            const NSInteger afterCrop = [eng sceneBounds].aliveCount;
            check(afterCrop < beforeCrop && afterCrop > 0, "box crop should remove outer splats");
            [eng undoEdit];
            check([eng sceneBounds].aliveCount == beforeCrop, "undo must restore cropped splats");
            [eng redoEdit];
            check([eng sceneBounds].aliveCount == afterCrop, "redo must reapply crop");
            [eng undoEdit];
            check([eng decimateToCount:15000 error:&err], err ? [err.localizedDescription UTF8String] : "decimate failed");
            check([eng sceneBounds].aliveCount == 15000, "GPU Morton decimate must reach exact target");
            std::printf("[Studio Test] Edit: bounds_ext=%.2f  crop %ld->%ld  undo/redo OK  decimate->%ld\n",
                        b0.extent, (long)beforeCrop, (long)afterCrop, (long)[eng sceneBounds].aliveCount);

            // 8. Export SOG v3, SPZ v2, .splat from edited scene
            IGSExportResult* rSog = [eng exportSOGToPath:[NSString stringWithUTF8String:(outDir + "/edited.sog").c_str()]
                                             paletteSize:0 decimateCount:0 error:&err];
            check(rSog != nil && rSog.fileSizeBytes > 1000, err ? [err.localizedDescription UTF8String] : "SOG export failed");
            IGSExportResult* rSpz = [eng exportSPZToPath:[NSString stringWithUTF8String:(outDir + "/edited.spz").c_str()]
                                          fractionalBits:12 decimateCount:0 error:&err];
            check(rSpz != nil && rSpz.fileSizeBytes > 1000, err ? [err.localizedDescription UTF8String] : "SPZ export failed");
            IGSExportResult* rSplat = [eng exportSplatToPath:[NSString stringWithUTF8String:(outDir + "/edited.splat").c_str()]
                                               decimateCount:0 error:&err];
            check(rSplat != nil && rSplat.fileSizeBytes > 1000, err ? [err.localizedDescription UTF8String] : "SPLAT export failed");

            std::printf("[Studio Test] Exports: SOG=%llu B  SPZ=%llu B  SPLAT=%llu B  USDZ=%llu B  GLB=%llu B (usdchecker OK)\n",
                        rSog.fileSizeBytes, rSpz.fileSizeBytes, rSplat.fileSizeBytes,
                        rUsdz.fileSizeBytes, rGlb.fileSizeBytes);

            // 9. Round-trip reload of exported .sog
            check([eng loadTrainedSceneAtPath:rSog.outputPath error:&err],
                  err ? [err.localizedDescription UTF8String] : "reload SOG failed");
            check([eng sceneBounds].aliveCount == 15000, "reloaded SOG must have 15000 splats");

            fs::remove_all(outDir);
            std::printf("ALL STUDIO ENGINE TESTS PASSED\n");
            return 0;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "STUDIO TEST FAILURE: %s\n", e.what());
            return 1;
        }
    }
}
