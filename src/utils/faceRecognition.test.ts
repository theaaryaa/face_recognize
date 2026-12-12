import test from 'node:test';
import assert from 'node:assert/strict';
import {
  assignUniqueIdentities,
  combineFaceDescriptors,
  cosineSimilarity,
  extractAppearanceDescriptor,
  extractLandmarkGeometryDescriptor,
  KnownFaceRecord,
  matchFaceDescriptor,
  NormalizedLandmark3D,
} from './faceRecognition';

function makeSyntheticLandmarks(offsetSeed: number): NormalizedLandmark3D[] {
  const pts: NormalizedLandmark3D[] = Array.from({ length: 478 }, () => ({
    x: 0.5,
    y: 0.5,
    z: 0,
  }));
  pts[33] = { x: 0.35, y: 0.42, z: 0 };
  pts[263] = { x: 0.65, y: 0.42, z: 0 };
  pts[1] = { x: 0.5, y: 0.53 + offsetSeed * 0.03, z: -0.08 - offsetSeed * 0.02 };
  pts[152] = { x: 0.5, y: 0.74 + offsetSeed * 0.04, z: 0 };
  pts[234] = { x: 0.27 - offsetSeed * 0.03, y: 0.47, z: 0.1 };
  pts[454] = { x: 0.73 + offsetSeed * 0.03, y: 0.47, z: 0.1 };
  pts[172] = { x: 0.33 - offsetSeed * 0.02, y: 0.64, z: 0.07 };
  pts[397] = { x: 0.67 + offsetSeed * 0.02, y: 0.64, z: 0.07 };
  return pts;
}

function makeSyntheticFaceRgba(pattern: 'A' | 'B'): Uint8ClampedArray {
  const w = 32;
  const h = 32;
  const data = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const idx = (y * w + x) * 4;
      if (pattern === 'A') {
        data[idx] = (x * 7 + y * 2) % 255;
        data[idx + 1] = (x * 5 + 40) % 255;
        data[idx + 2] = (y * 6 + 20) % 255;
      } else {
        data[idx] = ((31 - x) * 6 + 90) % 255;
        data[idx + 1] = ((31 - y) * 7) % 255;
        data[idx + 2] = (x * 4 + 120) % 255;
      }
      data[idx + 3] = 255;
    }
  }
  return data;
}

test('face descriptors separate distinct identities and match the same person closely', () => {
  const geomA1 = extractLandmarkGeometryDescriptor(makeSyntheticLandmarks(0.4));
  const geomA2 = extractLandmarkGeometryDescriptor(makeSyntheticLandmarks(0.42));
  const geomB = extractLandmarkGeometryDescriptor(makeSyntheticLandmarks(-0.5));

  assert.ok(geomA1 && geomA2 && geomB);

  const appA = extractAppearanceDescriptor(makeSyntheticFaceRgba('A'), 32, 32);
  const appB = extractAppearanceDescriptor(makeSyntheticFaceRgba('B'), 32, 32);

  const descA1 = combineFaceDescriptors(geomA1, appA);
  const descA2 = combineFaceDescriptors(geomA2, appA);
  const descB = combineFaceDescriptors(geomB, appB);

  const sameSim = cosineSimilarity(descA1, descA2);
  const diffSim = cosineSimilarity(descA1, descB);

  assert.ok(sameSim > 0.9, `expected same person similarity > 0.9, got ${sameSim}`);
  assert.ok(sameSim > diffSim + 0.3, `expected clear separation: same=${sameSim}, diff=${diffSim}`);

  const known: KnownFaceRecord[] = [
    {
      id: 'k1',
      name: 'Aarya',
      thumbnailDataUrl: '',
      descriptor: descA1,
      addedAt: '2026-12-12 01:55:00',
      sourceLabel: 'Photo',
    },
    {
      id: 'k2',
      name: 'Alex',
      thumbnailDataUrl: '',
      descriptor: descB,
      addedAt: '2026-12-12 01:55:00',
      sourceLabel: 'Photo',
    },
  ];

  const matched = matchFaceDescriptor(descA2, known, 0.62);
  assert.ok(matched);
  assert.equal(matched.name, 'Aarya');
  assert.ok(matched.similarity > 0.9);
});

test('matchFaceDescriptor returns null below threshold or when gallery is empty', () => {
  const desc = combineFaceDescriptors(
    extractLandmarkGeometryDescriptor(makeSyntheticLandmarks(0.5)),
    extractAppearanceDescriptor(makeSyntheticFaceRgba('A'), 32, 32)
  );
  assert.equal(matchFaceDescriptor(desc, [], 0.62), null);

  const otherDesc = combineFaceDescriptors(
    extractLandmarkGeometryDescriptor(makeSyntheticLandmarks(-0.6)),
    extractAppearanceDescriptor(makeSyntheticFaceRgba('B'), 32, 32)
  );
  const known: KnownFaceRecord[] = [
    {
      id: 'k1',
      name: 'Jordan',
      thumbnailDataUrl: '',
      descriptor: otherDesc,
      addedAt: '2026-12-12 01:55:00',
      sourceLabel: 'Photo',
    },
  ];
  assert.equal(matchFaceDescriptor(desc, known, 0.85), null);
});

test('assignUniqueIdentities assigns each enrolled person to at most one face per frame', () => {
  const descA = combineFaceDescriptors(
    extractLandmarkGeometryDescriptor(makeSyntheticLandmarks(0.4)),
    extractAppearanceDescriptor(makeSyntheticFaceRgba('A'), 32, 32)
  );
  const descAWeak = combineFaceDescriptors(
    extractLandmarkGeometryDescriptor(makeSyntheticLandmarks(0.25)),
    extractAppearanceDescriptor(makeSyntheticFaceRgba('A'), 32, 32)
  );
  const known: KnownFaceRecord[] = [
    {
      id: 'k1',
      name: 'Maya',
      thumbnailDataUrl: '',
      descriptor: descA,
      addedAt: '2026-12-12 02:00:00',
      sourceLabel: 'Photo',
    },
  ];
  const matches = assignUniqueIdentities([descAWeak, descA], known, 0.5);
  assert.equal(matches[0], null);
  assert.equal(matches[1]?.name, 'Maya');
});
