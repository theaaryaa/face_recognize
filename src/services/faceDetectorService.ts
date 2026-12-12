import { FaceDetector, FaceLandmarker, FilesetResolver } from '@mediapipe/tasks-vision';
import {
  BlendshapeMap,
  blendshapesToMap,
  classifyEmotionFromBlendshapes,
} from '../utils/emotion';
import {
  assignUniqueIdentities,
  combineFaceDescriptors,
  DEFAULT_MATCH_THRESHOLD,
  extractAppearanceDescriptor,
  extractLandmarkGeometryDescriptor,
  KnownFaceRecord,
  NormalizedLandmark3D,
} from '../utils/faceRecognition';
import {
  BoundingBox,
  clampBoundingBox,
  computeIoU,
  Keypoint,
  nonMaxSuppression,
  RawFaceDetection,
} from '../utils/tracker';

export type DetectorProfile = 'short-range-fast' | 'high-recall';

export interface DetectorConfig {
  minDetectionConfidence: number; // 0.2..0.95
  minSuppressionThreshold: number; // 0.1..0.7
  profile: DetectorProfile;
}

export interface DetectionRunOptions {
  isVideoFrame?: boolean;
  neutralBaseline?: BlendshapeMap | null;
  enableIdentification?: boolean;
  knownFaces?: ReadonlyArray<KnownFaceRecord>;
  recognitionThreshold?: number;
}

export interface DetectionRunResult {
  detections: RawFaceDetection[];
  inferenceMs: number;
  engineLabel: string;
}

export interface FaceEnrollmentResult {
  descriptor: number[];
  thumbnailDataUrl: string;
  detectedFaces: number;
}

interface TileRect {
  sx: number;
  sy: number;
  sw: number;
  sh: number;
}

interface LandmarkerFace {
  bbox: BoundingBox;
  cx: number;
  cy: number;
  keypoints: Keypoint[];
  landmarks: NormalizedLandmark3D[];
  rawBlendshapes: BlendshapeMap;
  prediction: ReturnType<typeof classifyEmotionFromBlendshapes>;
}

/**
 * Browser-side pretrained neural face detection, 12-emotion classification, and local
 * face identification powered by MediaPipe BlazeFace + MediaPipe FaceLandmarker (478 landmarks & 52 blendshapes).
 */
class FaceDetectorService {
  private detector: FaceDetector | null = null;
  private landmarker: FaceLandmarker | null = null;
  private initPromise: Promise<void> | null = null;
  private tileCanvas: HTMLCanvasElement | null = null;
  private cropCanvas: HTMLCanvasElement | null = null;
  private appearanceCanvas: HTMLCanvasElement | null = null;
  private currentConfig: DetectorConfig = {
    minDetectionConfidence: 0.4,
    minSuppressionThreshold: 0.35,
    profile: 'short-range-fast',
  };
  private ready = false;
  private emotionReady = false;
  private loadError: string | null = null;

  get isReady(): boolean {
    return this.ready;
  }

  get isEmotionReady(): boolean {
    return this.emotionReady;
  }

  get error(): string | null {
    return this.loadError;
  }

  getModelDisplayName(
    profile: DetectorProfile,
    withEmotions = false,
    withIdentification = false
  ): string {
    const base =
      profile === 'high-recall'
        ? 'BlazeFace (High-Recall)'
        : 'BlazeFace (Fast Fusion)';
    const parts = [base];
    if (withEmotions && this.emotionReady) parts.push('12 Emotions');
    if (withIdentification) parts.push('Face ID');
    return parts.join(' + ');
  }

  async initialize(config?: Partial<DetectorConfig>): Promise<void> {
    if (config) {
      this.currentConfig = { ...this.currentConfig, ...config };
    }
    if (this.ready && this.detector) {
      return;
    }
    if (this.initPromise) {
      await this.initPromise;
      return;
    }

    this.initPromise = (async () => {
      const originalConsoleError = console.error;
      try {
        this.loadError = null;
        const vision = await FilesetResolver.forVisionTasks('/wasm');

        // Route benign TFLite XNNPACK startup INFO lines from stderr to console.info so real errors still surface
        console.error = (...args: unknown[]) => {
          const first = typeof args[0] === 'string' ? args[0] : '';
          if (first.startsWith('INFO:') && first.includes('TensorFlow Lite')) {
            console.info(...args);
            return;
          }
          originalConsoleError(...args);
        };

        this.detector = await FaceDetector.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath: '/models/blaze_face_short_range.tflite',
            delegate: 'CPU',
          },
          runningMode: 'IMAGE',
          minDetectionConfidence: 0.2,
          minSuppressionThreshold: 0.3,
        });

        try {
          this.landmarker = await FaceLandmarker.createFromOptions(vision, {
            baseOptions: {
              modelAssetPath: '/models/face_landmarker.task',
              delegate: 'CPU',
            },
            runningMode: 'IMAGE',
            numFaces: 6,
            outputFaceBlendshapes: true,
            outputFacialTransformationMatrixes: false,
            minFaceDetectionConfidence: 0.25,
            minFacePresenceConfidence: 0.25,
            minTrackingConfidence: 0.25,
          });
          this.emotionReady = true;
        } catch {
          this.landmarker = null;
          this.emotionReady = false;
        }

        this.ready = true;
      } catch (err) {
        this.ready = false;
        this.loadError =
          err instanceof Error ? err.message : 'Failed to load pretrained face detection model.';
        this.initPromise = null;
        throw err;
      } finally {
        console.error = originalConsoleError;
      }
    })();

    await this.initPromise;
  }

  updateOptions(config: Partial<DetectorConfig>): void {
    this.currentConfig = { ...this.currentConfig, ...config };
  }

  /**
   * Extract a 188-D face descriptor + crisp 160x160 portrait thumbnail from an uploaded image
   * for enrolling a named person into the Known Faces gallery.
   */
  async enrollFaceFromImage(sourceImage: HTMLImageElement): Promise<FaceEnrollmentResult> {
    if (!this.ready) {
      await this.initialize();
    }
    const maxDim = 960;
    const scale = Math.min(1, maxDim / Math.max(sourceImage.naturalWidth, sourceImage.naturalHeight));
    const w = Math.max(120, Math.round(sourceImage.naturalWidth * scale));
    const h = Math.max(120, Math.round(sourceImage.naturalHeight * scale));

    const canvas = document.createElement('canvas');
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext('2d');
    if (!ctx) {
      throw new Error('Unable to create offscreen canvas for face enrollment.');
    }
    ctx.drawImage(sourceImage, 0, 0, w, h);

    const run = this.detectOnImage(canvas, 0.25, true, {
      isVideoFrame: false,
      enableIdentification: true,
    });

    if (run.detections.length === 0) {
      throw new Error('No clear human face was detected in that photo. Please try a well-lit front-facing picture.');
    }

    // Pick the largest prominent face in the enrollment photo
    const primary = [...run.detections].sort((a, b) => {
      const areaA = (a.bbox.x2 - a.bbox.x1) * (a.bbox.y2 - a.bbox.y1);
      const areaB = (b.bbox.x2 - b.bbox.x1) * (b.bbox.y2 - b.bbox.y1);
      return areaB - areaA;
    })[0];

    const descriptor =
      primary.faceDescriptor && primary.faceDescriptor.length > 0
        ? primary.faceDescriptor
        : combineFaceDescriptors(null, this.computeAppearanceForBbox(canvas, primary.bbox));

    // Create crisp 160x160 square portrait thumbnail
    const { x1, y1, x2, y2 } = primary.bbox;
    const bw = x2 - x1;
    const bh = y2 - y1;
    const cx = x1 + bw / 2;
    const cy = y1 + bh / 2;
    const side = Math.max(bw, bh) * 1.45;
    const sx = Math.max(0, Math.round(cx - side / 2));
    const sy = Math.max(0, Math.round(cy - side / 2));
    const sw = Math.min(w - sx, Math.round(side));
    const sh = Math.min(h - sy, Math.round(side));

    const thumb = document.createElement('canvas');
    thumb.width = 160;
    thumb.height = 160;
    const tCtx = thumb.getContext('2d');
    if (tCtx && sw > 0 && sh > 0) {
      tCtx.fillStyle = '#070D19';
      tCtx.fillRect(0, 0, 160, 160);
      const thumbScale = Math.min(160 / sw, 160 / sh);
      const dw = Math.round(sw * thumbScale);
      const dh = Math.round(sh * thumbScale);
      tCtx.drawImage(canvas, sx, sy, sw, sh, Math.round((160 - dw) / 2), Math.round((160 - dh) / 2), dw, dh);
    }

    return {
      descriptor,
      thumbnailDataUrl: thumb.toDataURL('image/jpeg', 0.84),
      detectedFaces: run.detections.length,
    };
  }

  detectOnImage(
    source: HTMLCanvasElement,
    minConfidence: number,
    enableEmotions = true,
    options?: DetectionRunOptions
  ): DetectionRunResult {
    const isVideoFrame = options?.isVideoFrame ?? false;
    const baseline = options?.neutralBaseline ?? null;
    const enableIdentification = options?.enableIdentification ?? false;
    const knownFaces = options?.knownFaces ?? [];
    const recognitionThreshold = options?.recognitionThreshold ?? DEFAULT_MATCH_THRESHOLD;
    const needsLandmarks = enableEmotions || enableIdentification;

    const engineLabel = this.getModelDisplayName(
      this.currentConfig.profile,
      enableEmotions,
      enableIdentification && knownFaces.length > 0
    );

    if (!this.ready || !this.detector) {
      return { detections: [], inferenceMs: 0, engineLabel };
    }

    const width = source.width;
    const height = source.height;
    if (width <= 0 || height <= 0) {
      return { detections: [], inferenceMs: 0, engineLabel };
    }

    const t0 = performance.now();
    const collected: RawFaceDetection[] = [];

    // 1. Full-frame BlazeFace pass
    const fullRaw = this.detector.detect(source);
    this.appendNormalized(
      collected,
      fullRaw.detections,
      { sx: 0, sy: 0, sw: width, sh: height },
      width,
      height,
      minConfidence
    );

    // 2. Overlapping square tiles for wide 16:9 multi-face scenes
    const shouldRunTiles =
      width > height * 1.15 &&
      (!isVideoFrame ||
        this.currentConfig.profile === 'high-recall' ||
        collected.length === 0);

    if (shouldRunTiles) {
      const tileSize = height;
      const midX = Math.round((width - tileSize) / 2);
      const tiles: TileRect[] = [
        { sx: 0, sy: 0, sw: tileSize, sh: tileSize },
        { sx: midX, sy: 0, sw: tileSize, sh: tileSize },
        { sx: width - tileSize, sy: 0, sw: tileSize, sh: tileSize },
      ];

      if (this.currentConfig.profile === 'high-recall') {
        const sub = Math.round(height * 0.65);
        const stepX = Math.round((width - sub) / 3);
        const subY = Math.round(height * 0.08);
        for (let i = 0; i < 4; i++) {
          tiles.push({
            sx: Math.min(width - sub, i * stepX),
            sy: subY,
            sw: sub,
            sh: sub,
          });
        }
      }

      if (!this.tileCanvas) {
        this.tileCanvas = document.createElement('canvas');
      }
      const tc = this.tileCanvas;
      const tCtx = tc.getContext('2d');

      if (tCtx) {
        for (const tile of tiles) {
          const outDim = Math.min(384, tile.sw);
          if (tc.width !== outDim || tc.height !== outDim) {
            tc.width = outDim;
            tc.height = outDim;
          }
          tCtx.drawImage(source, tile.sx, tile.sy, tile.sw, tile.sh, 0, 0, outDim, outDim);
          const tileRaw = this.detector.detect(tc);
          this.appendNormalized(
            collected,
            tileRaw.detections,
            tile,
            width,
            height,
            minConfidence,
            outDim
          );
        }
      }
    }

    const merged = nonMaxSuppression(collected, this.currentConfig.minSuppressionThreshold);

    // 3. Full-frame FaceLandmarker pass on live close-up webcam frames or recall rescue when BlazeFace finds 0 faces
    const hasLargeCloseUpFace = merged.some((d) => d.bbox.y2 - d.bbox.y1 >= height * 0.28);
    const shouldRunFullFrameLandmarker =
      needsLandmarks &&
      Boolean(this.landmarker) &&
      (merged.length === 0 || (isVideoFrame && hasLargeCloseUpFace));

    if (shouldRunFullFrameLandmarker) {
      const fullFrameLandmarks = this.detectLandmarksOnCanvas(source, width, height, baseline);
      const usedLandmarks = new Set<number>();

      for (const det of merged) {
        if (det.bbox.y2 - det.bbox.y1 < height * 0.24) continue;
        let bestIdx = -1;
        let bestScore = 0;

        for (let i = 0; i < fullFrameLandmarks.length; i++) {
          if (usedLandmarks.has(i)) continue;
          const lm = fullFrameLandmarks[i];
          const iou = computeIoU(det.bbox, lm.bbox);
          const centerInside =
            lm.cx >= det.bbox.x1 &&
            lm.cx <= det.bbox.x2 &&
            lm.cy >= det.bbox.y1 &&
            lm.cy <= det.bbox.y2;
          const matchScore = iou + (centerInside ? 0.25 : 0);
          if (matchScore >= 0.28 && matchScore > bestScore) {
            bestScore = matchScore;
            bestIdx = i;
          }
        }

        if (bestIdx >= 0) {
          usedLandmarks.add(bestIdx);
          const lm = fullFrameLandmarks[bestIdx];
          if (enableEmotions) {
            det.emotion = lm.prediction.emotion;
            det.emotionConfidence = lm.prediction.confidence;
            det.emotionScores = lm.prediction.scores;
            det.rawBlendshapes = lm.rawBlendshapes;
          }
          const geom = extractLandmarkGeometryDescriptor(lm.landmarks);
          const app = this.computeAppearanceForBbox(source, det.bbox);
          det.faceDescriptor = combineFaceDescriptors(geom, app);
        }
      }

      if (0.82 >= minConfidence) {
        for (let i = 0; i < fullFrameLandmarks.length; i++) {
          if (usedLandmarks.has(i)) continue;
          const lm = fullFrameLandmarks[i];
          const overlapsExisting = merged.some(
            (existing) => computeIoU(existing.bbox, lm.bbox) >= 0.25
          );
          if (!overlapsExisting) {
            const geom = extractLandmarkGeometryDescriptor(lm.landmarks);
            const app = this.computeAppearanceForBbox(source, lm.bbox);
            merged.push({
              bbox: lm.bbox,
              confidence: 0.82,
              keypoints: lm.keypoints,
              emotion: enableEmotions ? lm.prediction.emotion : undefined,
              emotionConfidence: enableEmotions ? lm.prediction.confidence : undefined,
              emotionScores: enableEmotions ? lm.prediction.scores : undefined,
              rawBlendshapes: enableEmotions ? lm.rawBlendshapes : undefined,
              faceDescriptor: combineFaceDescriptors(geom, app),
            });
          }
        }
      }
    }

    // 4. High-resolution 1:1 letterboxed 256x256 crop inference for remaining faces
    let finalDetections = merged;
    if (needsLandmarks && this.landmarker) {
      const missingLandmarks = merged.filter((d) => !d.faceDescriptor);
      if (missingLandmarks.length > 0) {
        const verifiedSet = this.attachByLetterboxedCrop(
          source,
          missingLandmarks,
          baseline,
          enableEmotions
        );
        // Reject moderate-confidence BlazeFace false positives (e.g. hands/patterns) that fail landmark verification
        finalDetections = merged.filter((d) => {
          if (!missingLandmarks.includes(d)) return true;
          return verifiedSet.has(d) || d.confidence >= 0.76;
        });
      }
    }

    // 5. Match face descriptors 1-to-1 against Known Faces gallery
    if (enableIdentification && knownFaces.length > 0) {
      for (const det of finalDetections) {
        if (!det.faceDescriptor) {
          det.faceDescriptor = combineFaceDescriptors(
            null,
            this.computeAppearanceForBbox(source, det.bbox)
          );
        }
      }
      const matches = assignUniqueIdentities(
        finalDetections.map((d) => d.faceDescriptor),
        knownFaces,
        recognitionThreshold
      );
      matches.forEach((match, idx) => {
        if (match) {
          finalDetections[idx].personName = match.name;
          finalDetections[idx].matchScore = match.similarity;
        }
      });
    }

    const inferenceMs = performance.now() - t0;

    return {
      detections: finalDetections,
      inferenceMs,
      engineLabel,
    };
  }

  private computeAppearanceForBbox(source: HTMLCanvasElement, bbox: BoundingBox): number[] {
    if (!this.appearanceCanvas) {
      this.appearanceCanvas = document.createElement('canvas');
      this.appearanceCanvas.width = 32;
      this.appearanceCanvas.height = 32;
    }
    const ac = this.appearanceCanvas;
    const ctx = ac.getContext('2d', { willReadFrequently: true });
    if (!ctx) return new Array<number>(128).fill(0);

    const bw = bbox.x2 - bbox.x1;
    const bh = bbox.y2 - bbox.y1;
    // Focus tightly on inner face region (inset 8% horizontally) to reduce hair/background drift
    const sx = Math.max(0, Math.round(bbox.x1 + bw * 0.08));
    const sy = Math.max(0, Math.round(bbox.y1 + bh * 0.04));
    const sw = Math.max(8, Math.min(source.width - sx, Math.round(bw * 0.84)));
    const sh = Math.max(8, Math.min(source.height - sy, Math.round(bh * 0.92)));

    ctx.drawImage(source, sx, sy, sw, sh, 0, 0, 32, 32);
    const imgData = ctx.getImageData(0, 0, 32, 32);
    return extractAppearanceDescriptor(imgData.data, 32, 32);
  }

  private detectLandmarksOnCanvas(
    canvas: HTMLCanvasElement,
    frameW: number,
    frameH: number,
    baseline: BlendshapeMap | null
  ): LandmarkerFace[] {
    if (!this.landmarker) return [];
    const results: LandmarkerFace[] = [];

    try {
      const lmRes = this.landmarker.detect(canvas);
      const faceCount = lmRes.faceLandmarks?.length ?? 0;

      for (let i = 0; i < faceCount; i++) {
        const landmarks = lmRes.faceLandmarks[i];
        const categories = lmRes.faceBlendshapes?.[i]?.categories;
        if (!landmarks || landmarks.length === 0 || !categories || categories.length === 0) {
          continue;
        }

        let minX = 1;
        let minY = 1;
        let maxX = 0;
        let maxY = 0;
        for (const pt of landmarks) {
          if (pt.x < minX) minX = pt.x;
          if (pt.y < minY) minY = pt.y;
          if (pt.x > maxX) maxX = pt.x;
          if (pt.y > maxY) maxY = pt.y;
        }

        const rawW = (maxX - minX) * frameW;
        const rawH = (maxY - minY) * frameH;
        const bbox = clampBoundingBox(
          {
            x1: minX * frameW - rawW * 0.06,
            y1: minY * frameH - rawH * 0.1,
            x2: maxX * frameW + rawW * 0.06,
            y2: maxY * frameH + rawH * 0.04,
          },
          frameW,
          frameH
        );
        if (bbox.x2 - bbox.x1 < 16 || bbox.y2 - bbox.y1 < 16) continue;

        const kpIndices = [33, 263, 1, 13, 234, 454];
        const keypoints: Keypoint[] = kpIndices
          .filter((idx) => idx < landmarks.length)
          .map((idx) => ({
            x: Math.round(landmarks[idx].x * frameW),
            y: Math.round(landmarks[idx].y * frameH),
          }));

        results.push({
          bbox,
          cx: (bbox.x1 + bbox.x2) / 2,
          cy: (bbox.y1 + bbox.y2) / 2,
          keypoints,
          landmarks,
          rawBlendshapes: blendshapesToMap(categories),
          prediction: classifyEmotionFromBlendshapes(categories, baseline),
        });
      }
    } catch {
      // Ignore transient MediaPipe frame errors
    }

    return results;
  }

  private attachByLetterboxedCrop(
    source: HTMLCanvasElement,
    detections: RawFaceDetection[],
    baseline: BlendshapeMap | null,
    enableEmotions: boolean
  ): Set<RawFaceDetection> {
    const verified = new Set<RawFaceDetection>();
    if (!this.landmarker) return verified;

    if (!this.cropCanvas) {
      this.cropCanvas = document.createElement('canvas');
      this.cropCanvas.width = 256;
      this.cropCanvas.height = 256;
    }
    const cc = this.cropCanvas;
    const ctx = cc.getContext('2d');
    if (!ctx) return verified;

    const frameW = source.width;
    const frameH = source.height;

    for (const det of detections) {
      const { x1, y1, x2, y2 } = det.bbox;
      const bw = x2 - x1;
      const bh = y2 - y1;
      const cx = x1 + bw / 2;
      const cy = y1 + bh / 2;
      const side = Math.max(bw, bh) * 1.85;

      const idealX1 = cx - side / 2;
      const idealY1 = cy - side / 2;
      const sx = Math.max(0, Math.round(idealX1));
      const sy = Math.max(0, Math.round(idealY1));
      const ex = Math.min(frameW, Math.round(idealX1 + side));
      const ey = Math.min(frameH, Math.round(idealY1 + side));
      const sw = ex - sx;
      const sh = ey - sy;
      if (sw < 20 || sh < 20) continue;

      // Exact 1:1 letterboxed crop
      const scale = cc.width / side;
      const dx = Math.round((sx - idealX1) * scale);
      const dy = Math.round((sy - idealY1) * scale);
      const dw = Math.max(1, Math.round(sw * scale));
      const dh = Math.max(1, Math.round(sh * scale));

      ctx.fillStyle = '#050912';
      ctx.fillRect(0, 0, cc.width, cc.height);
      ctx.drawImage(source, sx, sy, sw, sh, dx, dy, dw, dh);

      const appearance = this.computeAppearanceForBbox(source, det.bbox);

      try {
        const lmResult = this.landmarker.detect(cc);
        const faceCount = lmResult.faceLandmarks?.length ?? 0;

        let bestIdx = -1;
        let bestDist = Infinity;
        for (let i = 0; i < faceCount; i++) {
          const pts = lmResult.faceLandmarks[i];
          if (!pts || pts.length === 0) continue;
          const nose = pts[1] ?? pts[0];
          const dist = Math.hypot(nose.x - 0.5, nose.y - 0.5);
          if (dist < bestDist) {
            bestDist = dist;
            bestIdx = i;
          }
        }

        const landmarks = bestIdx >= 0 ? lmResult.faceLandmarks[bestIdx] : undefined;
        const blendshapes =
          bestIdx >= 0 ? lmResult.faceBlendshapes?.[bestIdx]?.categories : undefined;

        if (landmarks && landmarks.length > 0 && bestDist < 0.35) {
          verified.add(det);
        }

        const geom = landmarks ? extractLandmarkGeometryDescriptor(landmarks) : null;
        det.faceDescriptor = combineFaceDescriptors(geom, appearance);

        if (enableEmotions && blendshapes && blendshapes.length > 0) {
          const prediction = classifyEmotionFromBlendshapes(blendshapes, baseline);
          det.emotion = prediction.emotion;
          det.emotionConfidence = prediction.confidence;
          det.emotionScores = prediction.scores;
          det.rawBlendshapes = blendshapesToMap(blendshapes);
        }
      } catch {
        det.faceDescriptor = combineFaceDescriptors(null, appearance);
      }
    }

    return verified;
  }

  private appendNormalized(
    target: RawFaceDetection[],
    mpDetections: ReturnType<FaceDetector['detect']>['detections'],
    tile: TileRect,
    fullWidth: number,
    fullHeight: number,
    minConfidence: number,
    tileCanvasDim?: number
  ): void {
    const scaleX = tileCanvasDim ? tile.sw / tileCanvasDim : 1;
    const scaleY = tileCanvasDim ? tile.sh / tileCanvasDim : 1;

    for (const det of mpDetections) {
      const score = det.categories?.[0]?.score ?? 0;
      if (score < minConfidence) continue;
      const box = det.boundingBox;
      if (!box) continue;

      const x1 = tile.sx + box.originX * scaleX;
      const y1 = tile.sy + box.originY * scaleY;
      const x2 = tile.sx + (box.originX + box.width) * scaleX;
      const y2 = tile.sy + (box.originY + box.height) * scaleY;

      const clamped = clampBoundingBox({ x1, y1, x2, y2 }, fullWidth, fullHeight);
      if (clamped.x2 - clamped.x1 < 12 || clamped.y2 - clamped.y1 < 12) continue;

      const keypoints: Keypoint[] = (det.keypoints ?? []).map((kp) => ({
        x: Math.round(tile.sx + kp.x * tile.sw),
        y: Math.round(tile.sy + kp.y * tile.sh),
      }));

      target.push({
        bbox: clamped,
        confidence: score,
        keypoints,
      });
    }
  }
}

export const faceDetectorService = new FaceDetectorService();
