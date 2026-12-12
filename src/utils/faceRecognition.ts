export interface NormalizedLandmark3D {
  x: number;
  y: number;
  z?: number;
}

export interface KnownFaceRecord {
  id: string;
  name: string;
  thumbnailDataUrl: string;
  descriptor: number[];
  addedAt: string;
  sourceLabel: string;
}

export interface FaceMatchResult {
  name: string;
  similarity: number; // 0..1 clamped cosine similarity
  matchedRecordId: string;
}

export const KNOWN_FACES_STORAGE_KEY = 'visiontrack_known_faces_v1';
export const DEFAULT_MATCH_THRESHOLD = 0.72;

/**
 * Canonical bone-structure landmark indices from MediaPipe's 478-point FaceLandmarker.
 * Focuses on rigid structural proportions (eye orbits, nose bridge/wings, cheekbones,
 * jaw contour, chin, forehead) so expressions like smiling or frowning still match the same person.
 */
const STRUCTURAL_LANDMARKS: ReadonlyArray<{
  index: number;
  meanX: number;
  meanY: number;
  meanZ: number;
}> = [
  { index: 33, meanX: -0.5, meanY: 0.0, meanZ: 0.0 }, // Left eye outer
  { index: 133, meanX: -0.19, meanY: 0.01, meanZ: -0.05 }, // Left eye inner
  { index: 159, meanX: -0.34, meanY: -0.06, meanZ: -0.04 }, // Left upper eyelid
  { index: 145, meanX: -0.34, meanY: 0.05, meanZ: -0.04 }, // Left lower eyelid
  { index: 263, meanX: 0.5, meanY: 0.0, meanZ: 0.0 }, // Right eye outer
  { index: 362, meanX: 0.19, meanY: 0.01, meanZ: -0.05 }, // Right eye inner
  { index: 386, meanX: 0.34, meanY: -0.06, meanZ: -0.04 }, // Right upper eyelid
  { index: 374, meanX: 0.34, meanY: 0.05, meanZ: -0.04 }, // Right lower eyelid
  { index: 168, meanX: 0.0, meanY: -0.04, meanZ: -0.08 }, // Nose bridge top
  { index: 1, meanX: 0.0, meanY: 0.36, meanZ: -0.26 }, // Nose tip
  { index: 98, meanX: -0.18, meanY: 0.38, meanZ: -0.08 }, // Left nostril wing
  { index: 327, meanX: 0.18, meanY: 0.38, meanZ: -0.08 }, // Right nostril wing
  { index: 234, meanX: -0.78, meanY: 0.16, meanZ: 0.36 }, // Left temple/cheek edge
  { index: 454, meanX: 0.78, meanY: 0.16, meanZ: 0.36 }, // Right temple/cheek edge
  { index: 172, meanX: -0.58, meanY: 0.72, meanZ: 0.24 }, // Left jaw angle
  { index: 397, meanX: 0.58, meanY: 0.72, meanZ: 0.24 }, // Right jaw angle
  { index: 152, meanX: 0.0, meanY: 1.08, meanZ: -0.02 }, // Chin bottom
  { index: 10, meanX: 0.0, meanY: -0.66, meanZ: 0.08 }, // Forehead top
  { index: 70, meanX: -0.54, meanY: -0.22, meanZ: -0.02 }, // Left brow outer
  { index: 300, meanX: 0.54, meanY: -0.22, meanZ: -0.02 }, // Right brow outer
];

function l2Normalize(vec: number[]): number[] {
  let sumSq = 0;
  for (let i = 0; i < vec.length; i++) {
    sumSq += vec[i] * vec[i];
  }
  const norm = Math.sqrt(sumSq);
  if (norm < 1e-8) return vec.map(() => 0);
  return vec.map((v) => v / norm);
}

/**
 * Extract a pose-normalized, mean-centered 3D facial geometry vector (60 dims)
 * from MediaPipe's 478 landmarks.
 */
export function extractLandmarkGeometryDescriptor(
  landmarks: ReadonlyArray<NormalizedLandmark3D>
): number[] | null {
  if (!landmarks || landmarks.length < 460) return null;

  const leftOuter = landmarks[33];
  const rightOuter = landmarks[263];
  if (!leftOuter || !rightOuter) return null;

  const dx = rightOuter.x - leftOuter.x;
  const dy = rightOuter.y - leftOuter.y;
  const iod = Math.hypot(dx, dy);
  if (iod < 1e-4) return null;

  const cx = (leftOuter.x + rightOuter.x) / 2;
  const cy = (leftOuter.y + rightOuter.y) / 2;
  const cz = ((leftOuter.z ?? 0) + (rightOuter.z ?? 0)) / 2;

  const angle = Math.atan2(dy, dx);
  const cosA = Math.cos(-angle);
  const sinA = Math.sin(-angle);

  const features: number[] = [];

  for (const spec of STRUCTURAL_LANDMARKS) {
    const pt = landmarks[spec.index];
    if (!pt) {
      features.push(0, 0, 0);
      continue;
    }
    const rx = (pt.x - cx) / iod;
    const ry = (pt.y - cy) / iod;
    const rz = ((pt.z ?? 0) - cz) / iod;

    const alignedX = rx * cosA - ry * sinA;
    const alignedY = rx * sinA + ry * cosA;

    // Subtract mean face anchor so the vector captures individual bone-structure deviations
    features.push(
      (alignedX - spec.meanX) * 2.4,
      (alignedY - spec.meanY) * 2.4,
      (rz - spec.meanZ) * 1.6
    );
  }

  return l2Normalize(features);
}

/**
 * Extract a lighting-normalized spatial luminance + gradient + chrominance descriptor (128 dims)
 * from tightly cropped face RGBA pixels (width x height, typically 32x32).
 */
export function extractAppearanceDescriptor(
  rgba: Uint8ClampedArray,
  width: number,
  height: number
): number[] {
  const totalPixels = width * height;
  if (totalPixels === 0 || rgba.length < totalPixels * 4) {
    return new Array<number>(128).fill(0);
  }

  const luma = new Float32Array(totalPixels);
  const rg = new Float32Array(totalPixels);
  const by = new Float32Array(totalPixels);

  let lumaSum = 0;
  let rgSum = 0;
  let bySum = 0;

  for (let i = 0; i < totalPixels; i++) {
    const r = rgba[i * 4] / 255;
    const g = rgba[i * 4 + 1] / 255;
    const b = rgba[i * 4 + 2] / 255;
    const l = 0.299 * r + 0.587 * g + 0.114 * b;
    const cRg = r - g;
    const cBy = 0.5 * (r + g) - b;
    luma[i] = l;
    rg[i] = cRg;
    by[i] = cBy;
    lumaSum += l;
    rgSum += cRg;
    bySum += cBy;
  }

  const lumaMean = lumaSum / totalPixels;
  const rgMean = rgSum / totalPixels;
  const byMean = bySum / totalPixels;

  let lumaVar = 0;
  for (let i = 0; i < totalPixels; i++) {
    const d = luma[i] - lumaMean;
    lumaVar += d * d;
  }
  const lumaStd = Math.sqrt(lumaVar / totalPixels) || 1;

  for (let i = 0; i < totalPixels; i++) {
    luma[i] = (luma[i] - lumaMean) / lumaStd;
    rg[i] = rg[i] - rgMean;
    by[i] = by[i] - byMean;
  }

  const features: number[] = [];

  // 1. 8x8 normalized luminance grid (64 dims)
  const grid8 = 8;
  for (let gy = 0; gy < grid8; gy++) {
    const yStart = Math.floor((gy * height) / grid8);
    const yEnd = Math.max(yStart + 1, Math.floor(((gy + 1) * height) / grid8));
    for (let gx = 0; gx < grid8; gx++) {
      const xStart = Math.floor((gx * width) / grid8);
      const xEnd = Math.max(xStart + 1, Math.floor(((gx + 1) * width) / grid8));
      let acc = 0;
      let cnt = 0;
      for (let y = yStart; y < yEnd; y++) {
        for (let x = xStart; x < xEnd; x++) {
          acc += luma[y * width + x];
          cnt++;
        }
      }
      features.push(cnt > 0 ? acc / cnt : 0);
    }
  }

  // 2. 4x4 directional edge gradients (32 dims) + 4x4 centered chrominance (32 dims)
  const grid4 = 4;
  for (let gy = 0; gy < grid4; gy++) {
    const yStart = Math.floor((gy * height) / grid4);
    const yEnd = Math.max(yStart + 1, Math.floor(((gy + 1) * height) / grid4));
    for (let gx = 0; gx < grid4; gx++) {
      const xStart = Math.floor((gx * width) / grid4);
      const xEnd = Math.max(xStart + 1, Math.floor(((gx + 1) * width) / grid4));
      let gxAcc = 0;
      let gyAcc = 0;
      let rgAcc = 0;
      let byAcc = 0;
      let cnt = 0;
      for (let y = yStart; y < yEnd; y++) {
        const yNext = Math.min(height - 1, y + 1);
        for (let x = xStart; x < xEnd; x++) {
          const xNext = Math.min(width - 1, x + 1);
          const idx = y * width + x;
          gxAcc += luma[y * width + xNext] - luma[idx];
          gyAcc += luma[yNext * width + x] - luma[idx];
          rgAcc += rg[idx];
          byAcc += by[idx];
          cnt++;
        }
      }
      const inv = cnt > 0 ? 1 / cnt : 0;
      features.push(gxAcc * inv * 1.4, gyAcc * inv * 1.4);
      features.push(rgAcc * inv * 3.0, byAcc * inv * 3.0);
    }
  }

  return l2Normalize(features);
}

/**
 * Combine 60-dim 3D geometry descriptor and 128-dim appearance descriptor into a unified
 * 188-dim L2-normalized face embedding.
 */
export function combineFaceDescriptors(
  geometry: number[] | null,
  appearance: number[]
): number[] {
  const geomLen = STRUCTURAL_LANDMARKS.length * 3; // 60
  const geomPart =
    geometry && geometry.length === geomLen ? geometry : new Array<number>(geomLen).fill(0);
  const geomWeight = geometry && geometry.length === geomLen ? 0.58 : 0;
  const appWeight = geometry && geometry.length === geomLen ? 0.42 : 1.0;

  const combined = new Array<number>(geomLen + appearance.length);
  for (let i = 0; i < geomLen; i++) {
    combined[i] = geomPart[i] * geomWeight;
  }
  for (let i = 0; i < appearance.length; i++) {
    combined[geomLen + i] = appearance[i] * appWeight;
  }

  return l2Normalize(combined).map((v) => Number(v.toFixed(5)));
}

export function cosineSimilarity(a: ReadonlyArray<number>, b: ReadonlyArray<number>): number {
  if (a.length === 0 || a.length !== b.length) return 0;
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }
  const denom = Math.sqrt(normA) * Math.sqrt(normB);
  if (denom < 1e-8) return 0;
  return dot / denom;
}

/**
 * Match a live face descriptor against all enrolled KnownFaceRecords.
 * Supports multiple reference photos per person by picking the highest-similarity sample per identity.
 */
export function matchFaceDescriptor(
  descriptor: ReadonlyArray<number>,
  knownFaces: ReadonlyArray<KnownFaceRecord>,
  threshold = DEFAULT_MATCH_THRESHOLD
): FaceMatchResult | null {
  if (descriptor.length === 0 || knownFaces.length === 0) {
    return null;
  }

  let bestScore = -1;
  let bestRecord: KnownFaceRecord | null = null;

  for (const record of knownFaces) {
    if (!record.descriptor || record.descriptor.length !== descriptor.length) continue;
    const sim = cosineSimilarity(descriptor, record.descriptor);
    if (sim > bestScore) {
      bestScore = sim;
      bestRecord = record;
    }
  }

  if (!bestRecord || bestScore < threshold) {
    return null;
  }

  return {
    name: bestRecord.name,
    similarity: Number(Math.max(0, Math.min(1, bestScore)).toFixed(4)),
    matchedRecordId: bestRecord.id,
  };
}

/**
 * Assign known identities 1-to-1 across all faces in a single frame using greedy
 * highest-similarity matching so one person's name is never assigned to two faces simultaneously.
 */
export function assignUniqueIdentities(
  descriptors: ReadonlyArray<ReadonlyArray<number> | undefined>,
  knownFaces: ReadonlyArray<KnownFaceRecord>,
  threshold = DEFAULT_MATCH_THRESHOLD
): Array<FaceMatchResult | null> {
  const results: Array<FaceMatchResult | null> = descriptors.map(() => null);
  if (descriptors.length === 0 || knownFaces.length === 0) {
    return results;
  }

  interface CandidatePair {
    faceIdx: number;
    nameKey: string;
    name: string;
    similarity: number;
    matchedRecordId: string;
  }

  const candidates: CandidatePair[] = [];

  for (let faceIdx = 0; faceIdx < descriptors.length; faceIdx++) {
    const desc = descriptors[faceIdx];
    if (!desc || desc.length === 0) continue;

    // Best score per distinct person name for this detected face
    const bestPerName = new Map<string, CandidatePair>();
    for (const record of knownFaces) {
      if (!record.descriptor || record.descriptor.length !== desc.length) continue;
      const sim = cosineSimilarity(desc, record.descriptor);
      if (sim < threshold) continue;

      const nameKey = record.name.trim().toLowerCase();
      const prev = bestPerName.get(nameKey);
      if (!prev || sim > prev.similarity) {
        bestPerName.set(nameKey, {
          faceIdx,
          nameKey,
          name: record.name,
          similarity: Number(Math.max(0, Math.min(1, sim)).toFixed(4)),
          matchedRecordId: record.id,
        });
      }
    }

    for (const cand of bestPerName.values()) {
      candidates.push(cand);
    }
  }

  candidates.sort((a, b) => b.similarity - a.similarity);

  const usedFaces = new Set<number>();
  const usedNames = new Set<string>();

  for (const cand of candidates) {
    if (usedFaces.has(cand.faceIdx) || usedNames.has(cand.nameKey)) continue;
    usedFaces.add(cand.faceIdx);
    usedNames.add(cand.nameKey);
    results[cand.faceIdx] = {
      name: cand.name,
      similarity: cand.similarity,
      matchedRecordId: cand.matchedRecordId,
    };
  }

  return results;
}
