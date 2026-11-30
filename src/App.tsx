import { useCallback, useEffect, useState } from 'react';
import { HistoryView } from './components/HistoryView';
import { LiveDetectorView } from './components/LiveDetectorView';
import { PythonProjectView } from './components/PythonProjectView';
import { SetupGuideView } from './components/SetupGuideView';
import { TopBar, WorkspaceTab } from './components/TopBar';
import { downloadPythonProjectZip } from './data/pythonProjectFiles';
import { DetectionHistoryRecord } from './utils/history';

const STORAGE_KEY = 'visiontrack_detection_history_v1';

function loadSavedHistory(): DetectionHistoryRecord[] {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

export default function App() {
  const [activeTab, setActiveTab] = useState<WorkspaceTab>('live');
  const [history, setHistory] = useState<DetectionHistoryRecord[]>(() => loadSavedHistory());
  const [isDownloadingZip, setIsDownloadingZip] = useState(false);
  const [toastMessage, setToastMessage] = useState<string | null>(null);

  const showToast = useCallback((message: string) => {
    setToastMessage(message);
  }, []);

  useEffect(() => {
    if (!toastMessage) return;
    const timer = window.setTimeout(() => setToastMessage(null), 3200);
    return () => window.clearTimeout(timer);
  }, [toastMessage]);

  useEffect(() => {
    try {
      // Limit stored screenshot data URLs so localStorage stays compact and fast
      const compact = history.slice(0, 80).map((item, idx) =>
        idx > 12 && item.screenshotDataUrl
          ? { ...item, screenshotDataUrl: undefined }
          : item
      );
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(compact));
    } catch {
      // Ignore quota errors cleanly
    }
  }, [history]);

  const handleLogHistory = useCallback((record: DetectionHistoryRecord) => {
    setHistory((prev) => [record, ...prev].slice(0, 100));
  }, []);

  const handleClearHistory = useCallback(() => {
    setHistory([]);
    try {
      window.localStorage.removeItem(STORAGE_KEY);
    } catch {
      // Ignore storage error
    }
    showToast('Cleared detection history.');
  }, [showToast]);

  const handleDownloadZip = useCallback(async () => {
    setIsDownloadingZip(true);
    try {
      await downloadPythonProjectZip();
      showToast('Downloaded RealTimeAIFaceDetection.zip with all Python modules.');
    } catch {
      showToast('Failed to generate ZIP archive.');
    } finally {
      setIsDownloadingZip(false);
    }
  }, [showToast]);

  return (
    <div className="min-h-screen bg-[#070D19] text-slate-100 flex flex-col">
      <TopBar
        activeTab={activeTab}
        onTabChange={setActiveTab}
        onDownloadZip={handleDownloadZip}
        isDownloadingZip={isDownloadingZip}
      />

      <main className="mx-auto w-full max-w-[1440px] flex-1 px-4 py-6 sm:px-6 lg:px-8">
        {activeTab === 'live' && (
          <LiveDetectorView
            history={history}
            onLogHistory={handleLogHistory}
            onOpenFullHistory={() => setActiveTab('history')}
            onNotify={showToast}
          />
        )}

        {activeTab === 'history' && (
          <HistoryView
            records={history}
            onClearHistory={handleClearHistory}
            onStartDetecting={() => setActiveTab('live')}
            onNotify={showToast}
          />
        )}

        {activeTab === 'python' && (
          <PythonProjectView
            onDownloadZip={handleDownloadZip}
            isDownloadingZip={isDownloadingZip}
            onNotify={showToast}
          />
        )}

        {activeTab === 'setup' && (
          <SetupGuideView
            onDownloadZip={handleDownloadZip}
            isDownloadingZip={isDownloadingZip}
          />
        )}
      </main>

      <footer className="border-t border-[#1E2D4A] bg-[#070D19]">
        <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-4 px-4 py-4 text-xs text-slate-500 sm:px-6 lg:px-8">
          <span>VisionTrack · Real-Time AI Face Detection &amp; Python Project Suite</span>
          <span>Pretrained face detection only — no identity recognition</span>
        </div>
      </footer>

      {toastMessage && (
        <div
          role="status"
          aria-live="polite"
          className="fixed bottom-5 right-5 z-50 rounded-lg border border-[#1E2D4A] bg-[#0E1729] px-4 py-2.5 text-xs font-medium text-slate-100 shadow-lg"
        >
          {toastMessage}
        </div>
      )}
    </div>
  );
}
