import type { EmotionLabel } from './emotion';

export type DetectionEventType = 'live_log' | 'screenshot' | 'saved_faces';

export interface DetectionHistoryRecord {
  id: string;
  timestamp: string;
  eventType: DetectionEventType;
  sourceLabel: string;
  faceCount: number;
  avgConfidence: number; // 0..1
  maxConfidence: number; // 0..1
  dominantEmotion?: EmotionLabel | '';
  identifiedNames?: string[];
  modelName: string;
  fps: number;
  screenshotDataUrl?: string;
  screenshotFilename?: string;
}

export interface HistoryFilter {
  search: string;
  eventType: 'all' | DetectionEventType;
  minFaces: number;
}

export interface HistorySummary {
  totalRecords: number;
  peakFaces: number;
  meanConfidence: number;
  screenshotsCount: number;
}

export function formatTimestamp(date: Date = new Date()): string {
  const pad = (n: number) => String(n).padStart(2, '0');
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())} ${pad(
    date.getHours()
  )}:${pad(date.getMinutes())}:${pad(date.getSeconds())}`;
}

export function filterHistoryRecords(
  records: DetectionHistoryRecord[],
  filter: HistoryFilter
): DetectionHistoryRecord[] {
  const query = filter.search.trim().toLowerCase();
  return records.filter((rec) => {
    if (filter.eventType !== 'all' && rec.eventType !== filter.eventType) {
      return false;
    }
    if (rec.faceCount < filter.minFaces) {
      return false;
    }
    if (query) {
      const haystack = `${rec.timestamp} ${rec.sourceLabel} ${rec.modelName} ${rec.eventType} ${
        rec.dominantEmotion ?? ''
      } ${(rec.identifiedNames ?? []).join(' ')} ${rec.screenshotFilename ?? ''}`.toLowerCase();
      if (!haystack.includes(query)) return false;
    }
    return true;
  });
}

export function summarizeHistory(records: DetectionHistoryRecord[]): HistorySummary {
  if (records.length === 0) {
    return {
      totalRecords: 0,
      peakFaces: 0,
      meanConfidence: 0,
      screenshotsCount: 0,
    };
  }
  let peakFaces = 0;
  let confidenceSum = 0;
  let screenshotsCount = 0;
  for (const r of records) {
    if (r.faceCount > peakFaces) peakFaces = r.faceCount;
    confidenceSum += r.avgConfidence;
    if (r.eventType === 'screenshot' || Boolean(r.screenshotDataUrl)) {
      screenshotsCount += 1;
    }
  }
  return {
    totalRecords: records.length,
    peakFaces,
    meanConfidence: confidenceSum / records.length,
    screenshotsCount,
  };
}

function escapeCsvCell(value: string | number): string {
  const str = String(value);
  if (/[",\r\n]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

/**
 * Serialize detection history records to RFC 4180 CSV.
 */
export function serializeHistoryToCsv(records: DetectionHistoryRecord[]): string {
  const headers = [
    'id',
    'timestamp',
    'event_type',
    'source',
    'face_count',
    'dominant_emotion',
    'identified_faces',
    'avg_confidence_pct',
    'max_confidence_pct',
    'model_name',
    'fps',
    'screenshot_file',
  ];

  const lines = [headers.join(',')];
  for (const rec of records) {
    const row = [
      rec.id,
      rec.timestamp,
      rec.eventType,
      rec.sourceLabel,
      rec.faceCount,
      rec.dominantEmotion || '',
      (rec.identifiedNames ?? []).join('; '),
      (rec.avgConfidence * 100).toFixed(1),
      (rec.maxConfidence * 100).toFixed(1),
      rec.modelName,
      rec.fps.toFixed(1),
      rec.screenshotFilename ?? '',
    ].map(escapeCsvCell);
    lines.push(row.join(','));
  }

  return lines.join('\n');
}

/**
 * Generate SQLite-compatible INSERT script matching the Python database.py schema.
 */
export function serializeHistoryToSql(records: DetectionHistoryRecord[]): string {
  const header = [
    '-- VisionTrack / RealTimeAIFaceDetection SQLite Export',
    'CREATE TABLE IF NOT EXISTS detection_history (',
    '    id INTEGER PRIMARY KEY AUTOINCREMENT,',
    '    timestamp TEXT NOT NULL,',
    '    event_type TEXT NOT NULL,',
    '    face_count INTEGER NOT NULL,',
    '    dominant_emotion TEXT DEFAULT "",',
    '    identified_faces TEXT DEFAULT "",',
    '    avg_confidence REAL NOT NULL,',
    '    max_confidence REAL NOT NULL,',
    '    model_name TEXT NOT NULL,',
    '    camera_index INTEGER NOT NULL,',
    '    fps REAL NOT NULL,',
    '    screenshot_path TEXT DEFAULT ""',
    ');',
    '',
  ];

  const sqlEsc = (s: string) => s.replace(/'/g, "''");
  const inserts = records.map(
    (r) =>
      `INSERT INTO detection_history (timestamp, event_type, face_count, dominant_emotion, identified_faces, avg_confidence, max_confidence, model_name, camera_index, fps, screenshot_path) VALUES ('${sqlEsc(
        r.timestamp
      )}', '${sqlEsc(r.eventType)}', ${r.faceCount}, '${sqlEsc(
        r.dominantEmotion ?? ''
      )}', '${sqlEsc((r.identifiedNames ?? []).join(', '))}', ${r.avgConfidence.toFixed(
        4
      )}, ${r.maxConfidence.toFixed(4)}, '${sqlEsc(r.modelName)}', 0, ${r.fps.toFixed(
        2
      )}, '${sqlEsc(r.screenshotFilename ?? '')}');`
  );

  return [...header, ...inserts].join('\n');
}
