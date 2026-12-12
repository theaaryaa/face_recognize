import { useMemo, useState } from 'react';
import { Download, FileSpreadsheet, Database, Trash2, Search, Image as ImageIcon } from 'lucide-react';
import {
  DetectionEventType,
  DetectionHistoryRecord,
  filterHistoryRecords,
  serializeHistoryToCsv,
  serializeHistoryToSql,
  summarizeHistory,
} from '../utils/history';

interface HistoryViewProps {
  records: DetectionHistoryRecord[];
  onClearHistory: () => void;
  onStartDetecting: () => void;
  onNotify: (message: string) => void;
}

const EVENT_LABELS: Record<DetectionEventType, string> = {
  live_log: 'Auto Log',
  screenshot: 'Screenshot',
  saved_faces: 'Saved Faces',
};

export function HistoryView({
  records,
  onClearHistory,
  onStartDetecting,
  onNotify,
}: HistoryViewProps) {
  const [search, setSearch] = useState('');
  const [eventType, setEventType] = useState<'all' | DetectionEventType>('all');
  const [minFaces, setMinFaces] = useState<number>(0);
  const [previewRecord, setPreviewRecord] = useState<DetectionHistoryRecord | null>(null);

  const summary = useMemo(() => summarizeHistory(records), [records]);
  const filtered = useMemo(
    () => filterHistoryRecords(records, { search, eventType, minFaces }),
    [records, search, eventType, minFaces]
  );

  const handleExportCsv = () => {
    const csv = serializeHistoryToCsv(filtered);
    const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `face_detection_history_${new Date().toISOString().slice(0, 10)}.csv`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
    onNotify(`Exported ${filtered.length} history record(s) to CSV.`);
  };

  const handleExportSql = () => {
    const sql = serializeHistoryToSql(filtered);
    const blob = new Blob([sql], { type: 'application/sql;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `detection_history_sqlite_${new Date().toISOString().slice(0, 10)}.sql`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
    onNotify(`Exported ${filtered.length} record(s) as SQLite SQL script.`);
  };

  const handleDownloadScreenshot = (rec: DetectionHistoryRecord) => {
    if (!rec.screenshotDataUrl) return;
    const a = document.createElement('a');
    a.href = rec.screenshotDataUrl;
    a.download = rec.screenshotFilename ?? `screenshot_${rec.id}.png`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
  };

  return (
    <section aria-labelledby="history-heading" className="space-y-6">
      {/* Header & Exports */}
      <div className="flex flex-col gap-4 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <h1 id="history-heading" className="text-2xl font-bold tracking-tight text-slate-100">
            Detection History & Exports
          </h1>
          <p className="mt-1 text-sm text-slate-400">
            Local session records stored in browser persistence with SQLite-compatible CSV and SQL exports.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <button
            type="button"
            onClick={handleExportCsv}
            disabled={filtered.length === 0}
            className="inline-flex items-center gap-2 rounded-lg bg-blue-600 px-4 py-2 text-sm font-semibold text-white whitespace-nowrap shrink-0 transition-colors hover:bg-blue-500 disabled:opacity-50"
          >
            <FileSpreadsheet className="h-4 w-4" aria-hidden="true" />
            <span>Export CSV</span>
          </button>
          <button
            type="button"
            onClick={handleExportSql}
            disabled={filtered.length === 0}
            className="inline-flex items-center gap-2 rounded-lg border border-[#1E2D4A] bg-[#0E1729] px-4 py-2 text-sm font-medium text-slate-200 whitespace-nowrap shrink-0 transition-colors hover:bg-[#16233D] disabled:opacity-50"
          >
            <Database className="h-4 w-4" aria-hidden="true" />
            <span>Export SQLite SQL</span>
          </button>
          <button
            type="button"
            onClick={onClearHistory}
            disabled={records.length === 0}
            className="inline-flex items-center gap-2 rounded-lg border border-[#1E2D4A] bg-[#0E1729] px-4 py-2 text-sm font-medium text-red-400 whitespace-nowrap shrink-0 transition-colors hover:bg-red-950/40 disabled:opacity-50"
          >
            <Trash2 className="h-4 w-4" aria-hidden="true" />
            <span>Clear History</span>
          </button>
        </div>
      </div>

      {/* Summary KPI Strip */}
      <div className="grid grid-cols-2 gap-4 lg:grid-cols-4 rounded-xl border border-[#1E2D4A] bg-[#0E1729] p-5">
        <div className="space-y-1">
          <p className="text-xs text-slate-400">Logged Events</p>
          <p className="font-mono text-2xl font-semibold tabular-nums text-slate-100">
            {summary.totalRecords}
          </p>
        </div>
        <div className="space-y-1">
          <p className="text-xs text-slate-400">Peak Faces Detected</p>
          <p className="font-mono text-2xl font-semibold tabular-nums text-emerald-400">
            {summary.peakFaces}
          </p>
        </div>
        <div className="space-y-1">
          <p className="text-xs text-slate-400">Mean Confidence</p>
          <p className="font-mono text-2xl font-semibold tabular-nums text-emerald-400">
            {(summary.meanConfidence * 100).toFixed(1)}%
          </p>
        </div>
        <div className="space-y-1">
          <p className="text-xs text-slate-400">Captured Screenshots</p>
          <p className="font-mono text-2xl font-semibold tabular-nums text-slate-100">
            {summary.screenshotsCount}
          </p>
        </div>
      </div>

      {/* Filters & Table */}
      <div className="rounded-xl border border-[#1E2D4A] bg-[#0E1729] overflow-hidden">
        <div className="flex flex-col gap-3 border-b border-[#1E2D4A] p-4 sm:flex-row sm:items-center sm:justify-between">
          <div className="relative flex-1 max-w-sm">
            <Search
              className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-400"
              aria-hidden="true"
            />
            <label htmlFor="history-search" className="sr-only">
              Search detection history
            </label>
            <input
              id="history-search"
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search timestamp, source, or model..."
              className="w-full rounded-lg border border-[#1E2D4A] bg-[#09101F] py-2 pl-9 pr-3 text-sm text-slate-100 placeholder:text-slate-500 focus:border-blue-500 focus:outline-none"
            />
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <div className="flex items-center gap-1 rounded-lg bg-[#09101F] p-1 border border-[#1E2D4A]">
              {(['all', 'live_log', 'screenshot', 'saved_faces'] as const).map((type) => (
                <button
                  key={type}
                  type="button"
                  onClick={() => setEventType(type)}
                  className={`rounded-md px-3 py-1.5 text-xs font-medium whitespace-nowrap shrink-0 transition-colors ${
                    eventType === type
                      ? 'bg-blue-600 text-white'
                      : 'text-slate-400 hover:text-slate-100'
                  }`}
                >
                  {type === 'all' ? 'All Events' : EVENT_LABELS[type]}
                </button>
              ))}
            </div>

            <div className="flex items-center gap-2 text-xs text-slate-300">
              <label htmlFor="min-faces-select" className="whitespace-nowrap text-slate-400">
                Min Faces
              </label>
              <select
                id="min-faces-select"
                value={minFaces}
                onChange={(e) => setMinFaces(Number(e.target.value))}
                className="rounded-lg border border-[#1E2D4A] bg-[#09101F] px-2.5 py-1.5 text-xs text-slate-100 focus:border-blue-500 focus:outline-none"
              >
                <option value={0}>Any</option>
                <option value={1}>1+</option>
                <option value={2}>2+</option>
                <option value={3}>3+</option>
                <option value={4}>4+</option>
              </select>
            </div>
          </div>
        </div>

        {filtered.length === 0 ? (
          <div className="px-6 py-14 text-center">
            <p className="text-sm font-medium text-slate-200">
              {records.length === 0
                ? 'No detection events have been recorded yet.'
                : 'No records match your active filters.'}
            </p>
            <p className="mt-1 text-xs text-slate-400">
              {records.length === 0
                ? 'Run the live webcam or a test scene and capture screenshots or face crops to build your history log.'
                : 'Try clearing the search query or lowering the minimum faces filter.'}
            </p>
            {records.length === 0 && (
              <button
                type="button"
                onClick={onStartDetecting}
                className="mt-4 rounded-lg bg-blue-600 px-4 py-2 text-sm font-semibold text-white hover:bg-blue-500 transition-colors"
              >
                Open Live Detector
              </button>
            )}
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead>
                <tr className="border-b border-[#1E2D4A] bg-[#0A1221] text-xs font-medium text-slate-400">
                  <th className="px-4 py-3">Timestamp</th>
                  <th className="px-4 py-3">Event</th>
                  <th className="px-4 py-3">Source</th>
                  <th className="px-4 py-3 text-right">Faces</th>
                  <th className="px-4 py-3">Identified</th>
                  <th className="px-4 py-3">Emotion</th>
                  <th className="px-4 py-3 text-right">Avg Conf</th>
                  <th className="px-4 py-3 text-right">Max Conf</th>
                  <th className="px-4 py-3 text-right">FPS</th>
                  <th className="px-4 py-3">Model</th>
                  <th className="px-4 py-3 text-right">Capture</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#1E2D4A]/70">
                {filtered.map((rec) => (
                  <tr key={rec.id} className="hover:bg-[#131F36]/60 transition-colors">
                    <td className="px-4 py-3 font-mono text-xs tabular-nums text-slate-300 whitespace-nowrap">
                      {rec.timestamp}
                    </td>
                    <td className="px-4 py-3 text-xs font-medium text-slate-200 whitespace-nowrap">
                      {EVENT_LABELS[rec.eventType]}
                    </td>
                    <td className="px-4 py-3 text-xs text-slate-300 whitespace-nowrap">
                      {rec.sourceLabel}
                    </td>
                    <td className="px-4 py-3 text-right font-mono text-xs font-semibold tabular-nums text-emerald-400">
                      {rec.faceCount}
                    </td>
                    <td className="px-4 py-3 text-xs font-medium text-slate-200 whitespace-nowrap">
                      {rec.identifiedNames && rec.identifiedNames.length > 0
                        ? rec.identifiedNames.join(', ')
                        : '—'}
                    </td>
                    <td className="px-4 py-3 text-xs font-medium text-sky-300 whitespace-nowrap">
                      {rec.dominantEmotion || '—'}
                    </td>
                    <td className="px-4 py-3 text-right font-mono text-xs tabular-nums text-emerald-400">
                      {(rec.avgConfidence * 100).toFixed(1)}%
                    </td>
                    <td className="px-4 py-3 text-right font-mono text-xs tabular-nums text-slate-300">
                      {(rec.maxConfidence * 100).toFixed(1)}%
                    </td>
                    <td className="px-4 py-3 text-right font-mono text-xs tabular-nums text-slate-300">
                      {rec.fps.toFixed(1)}
                    </td>
                    <td className="px-4 py-3 text-xs text-slate-400 whitespace-nowrap">
                      {rec.modelName}
                    </td>
                    <td className="px-4 py-3 text-right whitespace-nowrap">
                      {rec.screenshotDataUrl ? (
                        <div className="inline-flex items-center gap-2">
                          <button
                            type="button"
                            onClick={() => setPreviewRecord(rec)}
                            className="inline-flex items-center gap-1 text-xs font-medium text-blue-400 hover:text-blue-300"
                          >
                            <ImageIcon className="h-3.5 w-3.5" aria-hidden="true" />
                            <span>View</span>
                          </button>
                          <button
                            type="button"
                            onClick={() => handleDownloadScreenshot(rec)}
                            aria-label={`Download capture from ${rec.timestamp}`}
                            className="inline-flex items-center gap-1 text-xs font-medium text-slate-300 hover:text-white"
                          >
                            <Download className="h-3.5 w-3.5" aria-hidden="true" />
                          </button>
                        </div>
                      ) : (
                        <span className="text-xs text-slate-500">
                          {rec.screenshotFilename || '—'}
                        </span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Screenshot Preview Modal */}
      {previewRecord && previewRecord.screenshotDataUrl && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label="Captured screenshot preview"
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4"
          onClick={() => setPreviewRecord(null)}
        >
          <div
            className="w-full max-w-3xl rounded-xl border border-[#1E2D4A] bg-[#0E1729] p-4 space-y-3"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between gap-4">
              <div className="text-sm text-slate-200">
                <span className="font-semibold">{previewRecord.sourceLabel}</span>
                <span className="mx-2 text-slate-500">·</span>
                <span className="font-mono text-xs text-slate-400">{previewRecord.timestamp}</span>
                <span className="mx-2 text-slate-500">·</span>
                <span className="font-mono text-xs text-emerald-400">
                  {previewRecord.faceCount} face(s)
                </span>
                {previewRecord.dominantEmotion && (
                  <>
                    <span className="mx-2 text-slate-500">·</span>
                    <span className="text-xs font-medium text-sky-300">
                      {previewRecord.dominantEmotion}
                    </span>
                  </>
                )}
                {previewRecord.identifiedNames && previewRecord.identifiedNames.length > 0 && (
                  <>
                    <span className="mx-2 text-slate-500">·</span>
                    <span className="text-xs font-medium text-emerald-300">
                      {previewRecord.identifiedNames.join(', ')}
                    </span>
                  </>
                )}
              </div>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => handleDownloadScreenshot(previewRecord)}
                  className="rounded-lg bg-blue-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-blue-500"
                >
                  Download PNG
                </button>
                <button
                  type="button"
                  onClick={() => setPreviewRecord(null)}
                  className="rounded-lg border border-[#1E2D4A] px-3 py-1.5 text-xs font-medium text-slate-300 hover:text-white"
                >
                  Close
                </button>
              </div>
            </div>
            <img
              src={previewRecord.screenshotDataUrl}
              alt={`Captured detection frame from ${previewRecord.timestamp}`}
              referrerPolicy="no-referrer"
              className="w-full rounded-lg border border-[#1E2D4A] object-contain max-h-[70vh] bg-[#050912]"
            />
          </div>
        </div>
      )}
    </section>
  );
}
