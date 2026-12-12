import test from 'node:test';
import assert from 'node:assert/strict';
import {
  DetectionHistoryRecord,
  filterHistoryRecords,
  serializeHistoryToCsv,
  serializeHistoryToSql,
  summarizeHistory,
} from './history';

const SAMPLE_RECORDS: DetectionHistoryRecord[] = [
  {
    id: 'rec-1',
    timestamp: '2026-11-30 09:00:00',
    eventType: 'live_log',
    sourceLabel: 'Study Group (3 Faces)',
    faceCount: 3,
    dominantEmotion: 'Happy',
    identifiedNames: ['Maya', 'Liam'],
    avgConfidence: 0.94,
    maxConfidence: 0.97,
    modelName: 'BlazeFace Neural (Short-Range)',
    fps: 28.4,
  },
  {
    id: 'rec-2',
    timestamp: '2026-11-30 09:02:10',
    eventType: 'screenshot',
    sourceLabel: 'Webcam, HD "Pro"',
    faceCount: 1,
    dominantEmotion: 'Neutral',
    avgConfidence: 0.86,
    maxConfidence: 0.86,
    modelName: 'BlazeFace Neural (Short-Range)',
    fps: 30.0,
    screenshotFilename: 'screenshot_090210.png',
  },
];

test('filterHistoryRecords filters by event type, minFaces, emotion, and identified names', () => {
  assert.equal(
    filterHistoryRecords(SAMPLE_RECORDS, { search: '', eventType: 'screenshot', minFaces: 0 })
      .length,
    1
  );
  assert.equal(
    filterHistoryRecords(SAMPLE_RECORDS, { search: '', eventType: 'all', minFaces: 2 }).length,
    1
  );
  assert.equal(
    filterHistoryRecords(SAMPLE_RECORDS, { search: 'happy', eventType: 'all', minFaces: 0 })
      .length,
    1
  );
  assert.equal(
    filterHistoryRecords(SAMPLE_RECORDS, { search: 'maya', eventType: 'all', minFaces: 0 })
      .length,
    1
  );
});

test('summarizeHistory computes peak faces, mean confidence, and screenshot count', () => {
  const summary = summarizeHistory(SAMPLE_RECORDS);
  assert.equal(summary.totalRecords, 2);
  assert.equal(summary.peakFaces, 3);
  assert.ok(Math.abs(summary.meanConfidence - 0.9) < 1e-6);
  assert.equal(summary.screenshotsCount, 1);
});

test('serializeHistoryToCsv escapes commas and quotes properly and includes emotion & identified_faces', () => {
  const csv = serializeHistoryToCsv(SAMPLE_RECORDS);
  const lines = csv.split('\n');
  assert.equal(lines.length, 3);
  assert.ok(
    lines[0].startsWith('id,timestamp,event_type,source,face_count,dominant_emotion,identified_faces')
  );
  assert.ok(lines[1].includes(',Happy,Maya; Liam,'));
  assert.ok(lines[2].includes('"Webcam, HD ""Pro"""'));
});

test('serializeHistoryToSql produces valid SQLite table and insert statements with dominant_emotion and identified_faces', () => {
  const sql = serializeHistoryToSql(SAMPLE_RECORDS);
  assert.ok(sql.includes('CREATE TABLE IF NOT EXISTS detection_history'));
  assert.ok(sql.includes('dominant_emotion TEXT'));
  assert.ok(sql.includes('identified_faces TEXT'));
  assert.ok(sql.includes("'Happy'"));
  assert.ok(sql.includes("'Maya, Liam'"));
});
