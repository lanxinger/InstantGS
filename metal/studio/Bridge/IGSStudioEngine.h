#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

NS_ASSUME_NONNULL_BEGIN

@interface IGSProbeResult : NSObject
@property (nonatomic, copy) NSString *path;
@property (nonatomic, copy) NSString *kind;  // Video, UnposedImages, COLMAP, Polycam, Record3D, ARKit, Nerfstudio, SOG, SPZ, Splat, PLY, ModelFolder, Unknown
@property (nonatomic, assign) NSInteger viewCount;
@property (nonatomic, assign) BOOL hasSensorDepth;
@property (nonatomic, assign) BOOL hasMetricDepth;
@property (nonatomic, assign) BOOL hasGravity;
@property (nonatomic, assign) BOOL hasMasks;
@property (nonatomic, assign) BOOL hasSparsePoints;
@property (nonatomic, assign) BOOL isTrainedScene;
@property (nonatomic, assign) BOOL isVideo;
@property (nonatomic, assign) BOOL isUnposedImages;
@property (nonatomic, copy) NSArray<NSString *> *previewImagePaths;
@property (nonatomic, copy) NSString *recommendedOutputDir;
@property (nonatomic, copy) NSString *detailSummary;
@end

@interface IGSTrainConfig : NSObject
@property (nonatomic, copy) NSString *sourcePath;
@property (nonatomic, copy) NSString *outputDir;
@property (nonatomic, assign) uint32_t iterations;
@property (nonatomic, assign) int32_t resolution;        // -1=auto, 1/2/4/8=downsample
@property (nonatomic, assign) BOOL evalSplit;
@property (nonatomic, assign) BOOL progressive;
@property (nonatomic, assign) BOOL whiteBackground;
@property (nonatomic, assign) uint64_t lowVramMB;
@property (nonatomic, assign) BOOL useMipSplatting;
@property (nonatomic, assign) BOOL use2DGS;
@property (nonatomic, assign) float lambdaNormal;
@property (nonatomic, assign) float lambdaDistort;
@property (nonatomic, assign) BOOL useBilaGrid;
@property (nonatomic, assign) BOOL useAppearance;
@property (nonatomic, assign) BOOL useMCMC;
@property (nonatomic, assign) uint32_t mcmcCap;
@property (nonatomic, assign) float mcmcGradWeight;
@property (nonatomic, copy) NSString *depthsDir;         // @"" = auto, @"none" = off, or explicit path
@property (nonatomic, assign) uint32_t depthMode;        // 0=inv, 1=metric, 2=pearson, 3=pearson_disp
@property (nonatomic, assign) float lambdaDepth;
@property (nonatomic, copy) NSString *masksDir;          // @"" = auto, @"none" = off, or explicit path
@property (nonatomic, assign) BOOL undistort;
@property (nonatomic, assign) BOOL alphaMasks;
@property (nonatomic, assign) BOOL invertMasks;
@property (nonatomic, assign) uint32_t maxSHDegree;
@property (nonatomic, assign) BOOL optPoses;
@property (nonatomic, assign) float poseLR;
@property (nonatomic, assign) uint32_t poseFromIter;
@property (nonatomic, assign) float poseReg;
@property (nonatomic, assign) float gravityReg;
@property (nonatomic, assign) float depthScale;
@property (nonatomic, assign) float lambdaOpacityReg;
@property (nonatomic, assign) uint32_t batchSize;        // 0 = auto/progressive
@property (nonatomic, assign) uint32_t qualityPreset;    // 0 = Auto, 1 = Fast, 2 = Quality
@property (nonatomic, assign) BOOL useSSIM11x11;
@property (nonatomic, assign) BOOL annealCompactBox;
@property (nonatomic, assign) float bgNoise;             // < 0 = auto (preset default)
@property (nonatomic, assign) BOOL nativePrincipalPoint;
@property (nonatomic, assign) BOOL optPP;
@property (nonatomic, assign) BOOL emaFinal;
@property (nonatomic, assign) BOOL colorMatch;
@property (nonatomic, assign) BOOL exifExposure;
@property (nonatomic, assign) BOOL visualHullCull;
@property (nonatomic, copy) NSString *resumePath;
@property (nonatomic, assign) BOOL saveResume;
@property (nonatomic, assign) uint32_t evalEvery;
@end

@interface IGSTrainingSnapshot : NSObject
@property (nonatomic, assign) uint32_t iteration;
@property (nonatomic, assign) uint32_t maxIterations;
@property (nonatomic, assign) uint32_t gaussianCount;
@property (nonatomic, assign) uint32_t aliveCount;
@property (nonatomic, assign) uint32_t shDegree;
@property (nonatomic, assign) int32_t mipLevel;
@property (nonatomic, assign) uint32_t batchSize;
@property (nonatomic, assign) float loss;
@property (nonatomic, assign) float psnr;
@property (nonatomic, assign) double elapsedSec;
@property (nonatomic, assign) double itersPerSec;
@property (nonatomic, assign) double memoryMB;
@property (nonatomic, assign) BOOL isFinished;
@property (nonatomic, assign) BOOL isLiveTraining;
@property (nonatomic, assign) BOOL isEditing;
@property (nonatomic, assign) BOOL canUndo;
@property (nonatomic, assign) BOOL canRedo;
@property (nonatomic, assign) BOOL compactFP16;
@property (nonatomic, assign) BOOL is2DGS;
@property (nonatomic, assign) BOOL splitGTAvailable;
@property (nonatomic, assign) NSInteger cameraCount;
@property (nonatomic, assign) NSInteger currentCameraIndex;
@property (nonatomic, copy) NSString *sceneName;
@property (nonatomic, assign) uint32_t lastEvalIter;
@property (nonatomic, assign) float lastEvalPSNR;
@property (nonatomic, assign) float lastEvalSSIM;
@property (nonatomic, assign) BOOL resumed;
@end

@interface IGSEvalResult : NSObject
@property (nonatomic, assign) float trainPSNR;
@property (nonatomic, assign) float trainSSIM;
@property (nonatomic, assign) NSInteger trainViews;
@property (nonatomic, assign) float testPSNR;
@property (nonatomic, assign) float testSSIM;
@property (nonatomic, assign) NSInteger testViews;
@property (nonatomic, assign) double elapsedSec;
@end

@interface IGSSceneBounds : NSObject
@property (nonatomic, assign) float minX;
@property (nonatomic, assign) float minY;
@property (nonatomic, assign) float minZ;
@property (nonatomic, assign) float maxX;
@property (nonatomic, assign) float maxY;
@property (nonatomic, assign) float maxZ;
@property (nonatomic, assign) float extent;
@property (nonatomic, assign) NSInteger aliveCount;
@property (nonatomic, assign) NSInteger totalCount;
@end

@interface IGSMeshExportConfig : NSObject
@property (nonatomic, assign) uint32_t resolution;
@property (nonatomic, assign) uint32_t maxViews;
@property (nonatomic, assign) uint32_t targetFaces;
@property (nonatomic, assign) BOOL bakeTexture;
@property (nonatomic, assign) BOOL photoProject;
@property (nonatomic, assign) uint32_t photoViews;
@property (nonatomic, assign) uint32_t atlasRes;
@end

@interface IGSPhotoDiagnostic : NSObject
@property (nonatomic, copy) NSString *imagePath;
@property (nonatomic, copy) NSString *fileName;
@property (nonatomic, assign) NSInteger status;       // 0=waiting, 1=used, 2=doubtful, 3=leftOut
@property (nonatomic, copy) NSString *reason;         // @"", @"few_points", @"exposure", @"no_detail", @"no_overlap", @"unregistered"
@property (nonatomic, assign) NSInteger supportPoints;
@property (nonatomic, assign) float exposureGain;
@property (nonatomic, assign) NSInteger cameraIndex;  // -1 if unregistered
@end

@interface IGSExportResult : NSObject
@property (nonatomic, copy) NSString *outputPath;
@property (nonatomic, assign) uint64_t fileSizeBytes;
@property (nonatomic, assign) double elapsedSec;
@property (nonatomic, assign) NSInteger faceCount;
@property (nonatomic, assign) NSInteger vertexCount;
@property (nonatomic, assign) NSInteger gaussianCount;
@property (nonatomic, copy) NSString *summary;
@end

@interface IGSStudioEngine : NSObject

@property (nonatomic, readonly) id<MTLDevice> device;
@property (nonatomic, readonly) id<MTLCommandQueue> commandQueue;
@property (nonatomic, readonly, copy) NSString *deviceName;
@property (nonatomic, readonly) BOOL hasScene;
@property (nonatomic, readonly) BOOL isLiveTraining;
@property (nonatomic, readonly) BOOL isEditing;
@property (nonatomic, readonly) BOOL isSparsePreviewOnly;
@property (nonatomic, readonly) NSInteger sparsePointCount;
@property (nonatomic, readonly) BOOL compactFP16;

- (nullable instancetype)initWithMetallibPath:(nullable NSString *)metallibPath
                                        error:(NSError * _Nullable * _Nullable)error;

+ (IGSProbeResult *)probeInputAtPath:(NSString *)path;
+ (NSDictionary<NSString *, NSNumber *> *)detectLocalTools;
+ (nullable NSDictionary<NSString *, id> *)alignColmapAtPath:(NSString *)workDir
                                             plinthMetaPath:(NSString *)metaPath
                                                      error:(NSError * _Nullable * _Nullable)error;
+ (nullable NSDictionary<NSString *, id> *)refineColmapSparseAtPath:(NSString *)workDir
                                               refinePrincipalPoint:(BOOL)refinePP
                                                          poseRetry:(BOOL)poseRetry
                                                              error:(NSError * _Nullable * _Nullable)error;
+ (nullable NSDictionary<NSString *, id> *)refineColmapSparseAtPath:(NSString *)workDir
                                               refinePrincipalPoint:(BOOL)refinePP
                                                          poseRetry:(BOOL)poseRetry
                                                       shouldCancel:(BOOL (^ _Nullable)(void))shouldCancel
                                                              error:(NSError * _Nullable * _Nullable)error;
+ (BOOL)writeNpyFloat32:(NSData *)floatData
                  width:(uint32_t)width
                 height:(uint32_t)height
                 toPath:(NSString *)path
                  error:(NSError * _Nullable * _Nullable)error;
+ (NSArray<IGSPhotoDiagnostic *> *)inspectColmapDiagnosticsAtPath:(NSString *)datasetDir
                                                  inputImagePaths:(nullable NSArray<NSString *> *)inputPaths
                                                  sharpnessByName:(nullable NSDictionary<NSString *, NSNumber *> *)sharpnessByName
                                            minFeatureDistByName:(nullable NSDictionary<NSString *, NSNumber *> *)minDistByName;

// Scene & Training lifecycle
- (BOOL)loadSparsePreviewAtColmapDir:(NSString *)dir error:(NSError * _Nullable * _Nullable)error;
- (BOOL)updateSparsePreviewAtSparseDir:(NSString *)sparseDir
                             imagesDir:(nullable NSString *)imagesDir
                           resetCamera:(BOOL)resetCamera
                                 error:(NSError * _Nullable * _Nullable)error;
- (NSArray<IGSPhotoDiagnostic *> *)currentViewDiagnostics;
- (BOOL)loadTrainedSceneAtPath:(NSString *)path error:(NSError * _Nullable * _Nullable)error;
- (BOOL)startTrainingWithConfig:(IGSTrainConfig *)config error:(NSError * _Nullable * _Nullable)error;
- (IGSTrainingSnapshot *)stepTraining:(uint32_t)steps;
- (nullable IGSTrainingSnapshot *)stepTraining:(uint32_t)steps error:(NSError * _Nullable * _Nullable)error NS_SWIFT_NAME(stepTrainingChecked(_:));
- (IGSTrainingSnapshot *)currentSnapshot;
- (nullable IGSEvalResult *)evaluateSession:(NSError * _Nullable * _Nullable)error;
- (BOOL)handoffLiveToEdit:(NSError * _Nullable * _Nullable)error;
- (void)setCompactFP16:(BOOL)enabled;
- (void)closeScene;
- (NSArray<NSString *> *)trainViewImagePaths;

// Rendering & Camera
// renderMode: 0 = RGB Splats, 1 = Turbo Depth
- (BOOL)renderToTexture:(id<MTLTexture>)texture
                  width:(uint32_t)width
                 height:(uint32_t)height
             renderMode:(NSInteger)renderMode
             splatScale:(float)splatScale
                frameMs:(double * _Nullable)outMs
                  error:(NSError * _Nullable * _Nullable)error;
- (BOOL)renderOverlaysToCommandBuffer:(id<MTLCommandBuffer>)cb
                              texture:(id<MTLTexture>)texture
                                width:(uint32_t)width
                               height:(uint32_t)height
                      clearBackground:(BOOL)clearBG
                          showCameras:(BOOL)showCameras
                     showSparsePoints:(BOOL)showSparsePoints
                       selectedCamera:(NSInteger)selectedCamera;
- (NSInteger)pickCameraAtScreenX:(float)px
                               y:(float)py
                           width:(uint32_t)width
                          height:(uint32_t)height
                        radiusPx:(float)radiusPx;
- (nullable id<MTLTexture>)gtTextureForCurrentCamera;
- (nullable id<MTLTexture>)gtTextureForCurrentCameraWithWidth:(uint32_t)width height:(uint32_t)height;
- (void)orbitDeltaX:(float)dx dy:(float)dy;
- (void)panDeltaX:(float)dx dy:(float)dy;
- (void)zoomDelta:(float)delta;
- (void)flyForward:(float)forward right:(float)right up:(float)up dt:(float)dt fast:(BOOL)fast;
- (void)turntableStepDt:(float)dt;
- (void)jumpToCameraIndex:(NSInteger)index;
- (void)stepCameraDelta:(NSInteger)delta;
- (void)resetCamera;
- (void)setCameraFovY:(float)degrees;
- (BOOL)saveViewportPNGToPath:(NSString *)path
                        width:(uint32_t)width
                       height:(uint32_t)height
                   renderMode:(NSInteger)renderMode
                   splatScale:(float)splatScale
                        error:(NSError * _Nullable * _Nullable)error;

// Post-training Edit operations (Edit mode, 10-level undo/redo)
- (IGSSceneBounds *)sceneBounds;
- (void)cropBoxMinX:(float)minX minY:(float)minY minZ:(float)minZ
               maxX:(float)maxX maxY:(float)maxY maxZ:(float)maxZ
         keepInside:(BOOL)keepInside;
- (void)cropSphereCenterX:(float)cx cy:(float)cy cz:(float)cz
                   radius:(float)radius
               keepInside:(BOOL)keepInside;
- (void)autoLevelPCA;
- (void)recenterScene;
- (void)scaleSceneBy:(float)factor;
- (void)rotateSceneAxis:(NSInteger)axis degrees:(float)degrees;
- (BOOL)decimateToCount:(uint32_t)targetCount error:(NSError * _Nullable * _Nullable)error;
- (void)undoEdit;
- (void)redoEdit;

// Exports (supported in both Live Training and Edit/View modes)
- (nullable IGSExportResult *)exportSOGToPath:(NSString *)path
                                  paletteSize:(uint32_t)paletteSize
                                decimateCount:(uint32_t)decimateCount
                                        error:(NSError * _Nullable * _Nullable)error;
- (nullable IGSExportResult *)exportSPZToPath:(NSString *)path
                               fractionalBits:(uint8_t)fractionalBits
                                decimateCount:(uint32_t)decimateCount
                                        error:(NSError * _Nullable * _Nullable)error;
- (nullable IGSExportResult *)exportSplatToPath:(NSString *)path
                                  decimateCount:(uint32_t)decimateCount
                                          error:(NSError * _Nullable * _Nullable)error;
- (nullable IGSExportResult *)exportPLYCheckpointToDir:(NSString *)pathOrDir
                                                 error:(NSError * _Nullable * _Nullable)error;
- (nullable IGSExportResult *)exportMeshToPath:(NSString *)path
                                        config:(IGSMeshExportConfig *)config
                                         error:(NSError * _Nullable * _Nullable)error;
- (nullable IGSExportResult *)exportTurntableMP4ToPath:(NSString *)path
                                                 width:(uint32_t)width
                                                height:(uint32_t)height
                                                frames:(uint32_t)numFrames
                                                   fps:(uint32_t)fps
                                                 error:(NSError * _Nullable * _Nullable)error;

@end

NS_ASSUME_NONNULL_END
