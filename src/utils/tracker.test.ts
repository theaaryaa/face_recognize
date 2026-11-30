import test from 'node:test';
import assert from 'node:assert/strict';
import {
  clampBoundingBox,
  computeConfidenceStats,
  computeIoU,
  filterByConfidence,
  FpsMonitor,
  IoUFaceTracker,
  nonMaxSuppression,
} from './tracker';

test('computeIoU returns 1 for identical boxes and 0 for disjoint boxes', () => {
  const box = { x1: 10, y1: 20, x2: 110, y2: 120 };
  assert.equal(computeIoU(box, box), 1);
  assert.equal(computeIoU(box, { x1: 200, y1: 200, x2: 300, y2: 300 }), 0);
});

test('computeIoU calculates partial overlap accurately', () => {
  const a = { x1: 0, y1: 0, x2: 100, y2: 100 };
  const b = { x1: 50, y1: 0, x2: 150, y2: 100 };
  // Intersection = 5000, Union = 10000 + 10000 - 5000 = 15000 => 1/3
  assert.ok(Math.abs(computeIoU(a, b) - 1 / 3) < 1e-6);
});

test('clampBoundingBox keeps boxes inside frame bounds', () => {
  const clamped = clampBoundingBox({ x1: -20, y1: -5, x2: 1400, y2: 900 }, 1280, 720);
  assert.deepEqual(clamped, { x1: 0, y1: 0, x2: 1280, y2: 720 });
});

test('IoUFaceTracker preserves IDs across shifted frames and expires stale tracks', () => {
  const tracker = new IoUFaceTracker(0.3, 2);

  const frame1 = tracker.update([
    { bbox: { x1: 100, y1: 100, x2: 200, y2: 200 }, confidence: 0.92 },
    { bbox: { x1: 400, y1: 100, x2: 500, y2: 200 }, confidence: 0.88 },
  ]);
  assert.equal(frame1[0].trackId, 1);
  assert.equal(frame1[1].trackId, 2);

  // Shifted slightly in reverse order — track IDs must still match original boxes
  const frame2 = tracker.update([
    { bbox: { x1: 408, y1: 104, x2: 508, y2: 204 }, confidence: 0.9 },
    { bbox: { x1: 105, y1: 102, x2: 205, y2: 202 }, confidence: 0.95 },
  ]);
  assert.equal(frame2[0].trackId, 2);
  assert.equal(frame2[1].trackId, 1);

  // Miss 3 frames -> tracks expire (maxMissedFrames = 2)
  tracker.update([]);
  tracker.update([]);
  tracker.update([]);

  const frameAfterExpiry = tracker.update([
    { bbox: { x1: 105, y1: 102, x2: 205, y2: 202 }, confidence: 0.91 },
  ]);
  assert.equal(frameAfterExpiry[0].trackId, 3);
});

test('filterByConfidence and computeConfidenceStats work reliably', () => {
  const dets = [
    { confidence: 0.95 },
    { confidence: 0.62 },
    { confidence: 0.35 },
  ];
  const filtered = filterByConfidence(dets, 0.5);
  assert.equal(filtered.length, 2);
  const stats = computeConfidenceStats(filtered);
  assert.ok(Math.abs(stats.avgConfidence - 0.785) < 1e-6);
  assert.equal(stats.maxConfidence, 0.95);
});

test('FpsMonitor calculates steady 30 FPS over 1 second', () => {
  const monitor = new FpsMonitor(1000);
  let fps = 0;
  for (let i = 0; i <= 30; i++) {
    fps = monitor.tick(i * (1000 / 30));
  }
  assert.ok(fps >= 29 && fps <= 31, `Expected ~30 FPS, got ${fps}`);
});

test('nonMaxSuppression merges overlapping detections and retains distinct faces', () => {
  const merged = nonMaxSuppression(
    [
      { bbox: { x1: 100, y1: 100, x2: 200, y2: 200 }, confidence: 0.78 },
      { bbox: { x1: 104, y1: 102, x2: 204, y2: 202 }, confidence: 0.94 },
      { bbox: { x1: 420, y1: 110, x2: 520, y2: 210 }, confidence: 0.89 },
    ],
    0.35
  );
  assert.equal(merged.length, 2);
  assert.equal(merged[0].confidence, 0.94);
  assert.equal(merged[1].confidence, 0.89);
});
