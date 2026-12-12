import type { BlendshapeMap, EmotionLabel } from './emotion';

export interface BoundingBox {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

export interface Keypoint {
  x: number;
  y: number;
}

export interface RawFaceDetection {
  bbox: BoundingBox;
  confidence: number;
  keypoints?: Keypoint[];
  emotion?: EmotionLabel;
  emotionConfidence?: number;
  emotionScores?: Record<EmotionLabel, number>;
  rawBlendshapes?: BlendshapeMap;
  faceDescriptor?: number[];
  personName?: string;
  matchScore?: number;
}

export interface TrackedFaceDetection extends RawFaceDetection {
  trackId: number;
}

interface InternalTrack {
  id: number;
  bbox: BoundingBox;
  missed: number;
}

/**
 * Clamp a bounding box strictly inside [0, width] x [0, height].
 */
export function clampBoundingBox(
  box: BoundingBox,
  frameWidth: number,
  frameHeight: number
): BoundingBox {
  const x1 = Math.max(0, Math.min(frameWidth, Math.round(box.x1)));
  const y1 = Math.max(0, Math.min(frameHeight, Math.round(box.y1)));
  const x2 = Math.max(x1, Math.min(frameWidth, Math.round(box.x2)));
  const y2 = Math.max(y1, Math.min(frameHeight, Math.round(box.y2)));
  return { x1, y1, x2, y2 };
}

/**
 * Compute Intersection-over-Union (IoU) between two bounding boxes.
 */
export function computeIoU(a: BoundingBox, b: BoundingBox): number {
  const ix1 = Math.max(a.x1, b.x1);
  const iy1 = Math.max(a.y1, b.y1);
  const ix2 = Math.min(a.x2, b.x2);
  const iy2 = Math.min(a.y2, b.y2);

  const interW = Math.max(0, ix2 - ix1);
  const interH = Math.max(0, iy2 - iy1);
  const interArea = interW * interH;
  if (interArea <= 0) return 0;

  const areaA = Math.max(0, a.x2 - a.x1) * Math.max(0, a.y2 - a.y1);
  const areaB = Math.max(0, b.x2 - b.x1) * Math.max(0, b.y2 - b.y1);
  const unionArea = areaA + areaB - interArea;
  return unionArea > 0 ? interArea / unionArea : 0;
}

/**
 * Filter detections by minimum confidence score.
 */
export function filterByConfidence<T extends { confidence: number }>(
  detections: T[],
  minConfidence: number
): T[] {
  return detections.filter((d) => d.confidence >= minConfidence);
}

/**
 * Greedy Non-Maximum Suppression (NMS) to merge overlapping detections from multi-scale tiles.
 */
export function nonMaxSuppression<T extends RawFaceDetection>(
  detections: T[],
  iouThreshold = 0.35
): T[] {
  if (detections.length <= 1) return detections;
  const sorted = [...detections].sort((a, b) => b.confidence - a.confidence);
  const kept: T[] = [];

  for (const candidate of sorted) {
    let suppressed = false;
    for (const existing of kept) {
      if (computeIoU(candidate.bbox, existing.bbox) >= iouThreshold) {
        suppressed = true;
        break;
      }
    }
    if (!suppressed) {
      kept.push(candidate);
    }
  }
  return kept;
}

/**
 * Compute average and peak confidence for a list of detections.
 */
export function computeConfidenceStats(detections: { confidence: number }[]): {
  avgConfidence: number;
  maxConfidence: number;
} {
  if (detections.length === 0) {
    return { avgConfidence: 0, maxConfidence: 0 };
  }
  let sum = 0;
  let max = 0;
  for (const d of detections) {
    sum += d.confidence;
    if (d.confidence > max) max = d.confidence;
  }
  return {
    avgConfidence: sum / detections.length,
    maxConfidence: max,
  };
}

/**
 * Pure geometric IoU face tracker.
 * Preserves temporary numeric IDs (Face #1, Face #2) across consecutive frames
 * purely from bounding box overlap — performs NO identity recognition.
 */
export class IoUFaceTracker {
  private nextId = 1;
  private tracks: Map<number, InternalTrack> = new Map();
  private readonly iouThreshold: number;
  private readonly maxMissedFrames: number;

  constructor(iouThreshold = 0.3, maxMissedFrames = 12) {
    this.iouThreshold = iouThreshold;
    this.maxMissedFrames = maxMissedFrames;
  }

  reset(): void {
    this.nextId = 1;
    this.tracks.clear();
  }

  update(detections: RawFaceDetection[]): TrackedFaceDetection[] {
    if (detections.length === 0) {
      for (const [id, track] of this.tracks.entries()) {
        track.missed += 1;
        if (track.missed > this.maxMissedFrames) {
          this.tracks.delete(id);
        }
      }
      return [];
    }

    const candidates: Array<{ iou: number; trackId: number; detIdx: number }> = [];
    for (const [trackId, track] of this.tracks.entries()) {
      for (let detIdx = 0; detIdx < detections.length; detIdx++) {
        const iou = computeIoU(track.bbox, detections[detIdx].bbox);
        if (iou >= this.iouThreshold) {
          candidates.push({ iou, trackId, detIdx });
        }
      }
    }

    candidates.sort((a, b) => b.iou - a.iou);

    const matchedTracks = new Set<number>();
    const matchedDets = new Set<number>();
    const assignedIds = new Array<number>(detections.length).fill(0);

    for (const c of candidates) {
      if (matchedTracks.has(c.trackId) || matchedDets.has(c.detIdx)) continue;
      matchedTracks.add(c.trackId);
      matchedDets.add(c.detIdx);
      assignedIds[c.detIdx] = c.trackId;

      const track = this.tracks.get(c.trackId);
      if (track) {
        track.bbox = detections[c.detIdx].bbox;
        track.missed = 0;
      }
    }

    for (const [trackId, track] of this.tracks.entries()) {
      if (!matchedTracks.has(trackId)) {
        track.missed += 1;
        if (track.missed > this.maxMissedFrames) {
          this.tracks.delete(trackId);
        }
      }
    }

    const results: TrackedFaceDetection[] = [];
    for (let i = 0; i < detections.length; i++) {
      let id = assignedIds[i];
      if (id === 0) {
        id = this.nextId++;
        this.tracks.set(id, {
          id,
          bbox: detections[i].bbox,
          missed: 0,
        });
      }
      results.push({
        ...detections[i],
        trackId: id,
      });
    }

    return results;
  }
}

/**
 * Sliding-window FPS monitor over a 1000ms window.
 */
export class FpsMonitor {
  private timestamps: number[] = [];
  private readonly windowMs: number;

  constructor(windowMs = 1000) {
    this.windowMs = windowMs;
  }

  reset(): void {
    this.timestamps = [];
  }

  tick(nowMs: number): number {
    this.timestamps.push(nowMs);
    const cutoff = nowMs - this.windowMs;
    while (this.timestamps.length > 0 && this.timestamps[0] < cutoff) {
      this.timestamps.shift();
    }
    if (this.timestamps.length <= 1) return this.timestamps.length;
    const span = nowMs - this.timestamps[0];
    if (span <= 0) return this.timestamps.length;
    return Number((((this.timestamps.length - 1) / span) * 1000).toFixed(1));
  }
}
