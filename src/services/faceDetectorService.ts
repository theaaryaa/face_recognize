import { FaceDetector, FilesetResolver } from '@mediapipe/tasks-vision';
import {
  clampBoundingBox,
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

export interface DetectionRunResult {
  detections: RawFaceDetection[];
  inferenceMs: number;
  engineLabel: string;
}

interface TileRect {
  sx: number;
  sy: number;
  sw: number;
  sh: number;
}

/**
 * Browser-side pretrained neural face detector powered by MediaPipe BlazeFace.
 * Uses multi-scale overlapping square tiling + Non-Maximum Suppression (NMS)
 * so wide 16:9 multi-person frames achieve high recall alongside close-up webcams.
 * Performs face detection only (no face recognition or identity matching).
 */
class FaceDetectorService {
  private detector: FaceDetector | null = null;
  private initPromise: Promise<void> | null = null;
  private tileCanvas: HTMLCanvasElement | null = null;
  private currentConfig: DetectorConfig = {
    minDetectionConfidence: 0.45,
    minSuppressionThreshold: 0.35,
    profile: 'short-range-fast',
  };
  private ready = false;
  private loadError: string | null = null;

  get isReady(): boolean {
    return this.ready;
  }

  get error(): string | null {
    return this.loadError;
  }

  getModelDisplayName(profile: DetectorProfile): string {
    return profile === 'high-recall'
      ? 'BlazeFace Neural (Tiled High-Recall)'
      : 'BlazeFace Neural (Multi-Tile Fast)';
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
      try {
        this.loadError = null;
        const vision = await FilesetResolver.forVisionTasks('/wasm');
        const modelAssetPath = '/models/blaze_face_short_range.tflite';

        // Single IMAGE-mode detector with low internal floor so UI threshold slider filters instantaneously
        this.detector = await FaceDetector.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath,
            delegate: 'CPU',
          },
          runningMode: 'IMAGE',
          minDetectionConfidence: 0.2,
          minSuppressionThreshold: 0.3,
        });

        this.ready = true;
      } catch (err) {
        this.ready = false;
        this.loadError =
          err instanceof Error ? err.message : 'Failed to load pretrained face detection model.';
        this.initPromise = null;
        throw err;
      }
    })();

    await this.initPromise;
  }

  updateOptions(config: Partial<DetectorConfig>): void {
    this.currentConfig = { ...this.currentConfig, ...config };
  }

  detectOnImage(
    source: HTMLCanvasElement,
    minConfidence: number
  ): DetectionRunResult {
    const engineLabel = this.getModelDisplayName(this.currentConfig.profile);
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

    // 1. Full-frame pass (handles large close-up single-person webcam faces)
    const fullRaw = this.detector.detect(source);
    this.appendNormalized(
      collected,
      fullRaw.detections,
      { sx: 0, sy: 0, sw: width, sh: height },
      width,
      height,
      minConfidence
    );

    // 2. Overlapping square tiles for 16:9 multi-face scenes (matches BlazeFace 1:1 128x128 receptive field)
    if (width > height * 1.15) {
      const tileSize = height;
      const midX = Math.round((width - tileSize) / 2);
      const tiles: TileRect[] = [
        { sx: 0, sy: 0, sw: tileSize, sh: tileSize },
        { sx: midX, sy: 0, sw: tileSize, sh: tileSize },
        { sx: width - tileSize, sy: 0, sw: tileSize, sh: tileSize },
      ];

      // In high-recall mode, also scan tighter upper-row sub-tiles for smaller/distant lab faces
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
    const inferenceMs = performance.now() - t0;

    return {
      detections: merged,
      inferenceMs,
      engineLabel,
    };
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
