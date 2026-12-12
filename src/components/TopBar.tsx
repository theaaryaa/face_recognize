import { Download } from 'lucide-react';

export type WorkspaceTab = 'live' | 'known' | 'history' | 'python' | 'setup';

interface TopBarProps {
  activeTab: WorkspaceTab;
  onTabChange: (tab: WorkspaceTab) => void;
  onDownloadZip: () => void;
  isDownloadingZip: boolean;
}

const NAV_ITEMS: Array<{ id: WorkspaceTab; label: string }> = [
  { id: 'live', label: 'Live Detector' },
  { id: 'known', label: 'Known Faces' },
  { id: 'history', label: 'History & Exports' },
  { id: 'python', label: 'Python Project' },
  { id: 'setup', label: 'Setup Guide' },
];

export function TopBar({
  activeTab,
  onTabChange,
  onDownloadZip,
  isDownloadingZip,
}: TopBarProps) {
  return (
    <header className="sticky top-0 z-30 border-b border-[#1E2D4A] bg-[#070D19]/95 backdrop-blur-sm">
      <div className="mx-auto flex max-w-[1440px] flex-wrap md:flex-nowrap items-center justify-between gap-x-8 gap-y-2 px-4 py-3 sm:px-6 lg:px-8">
        {/* Zone 1: Single-element brand wordmark */}
        <button
          type="button"
          onClick={() => onTabChange('live')}
          className="order-1 text-left font-display text-lg font-bold tracking-tight text-slate-100 whitespace-nowrap shrink-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-500 rounded"
        >
          VisionTrack
        </button>

        {/* Zone 2: Single semantic nav (desktop center, compact horizontal strip on mobile) */}
        <nav
          aria-label="Primary navigation"
          className="order-3 md:order-2 flex w-full md:w-auto items-center gap-5 md:gap-7 overflow-x-auto border-t border-[#1E2D4A] md:border-t-0 pt-2 md:pt-0 text-xs sm:text-sm font-medium"
        >
          {NAV_ITEMS.map((item) => {
            const isActive = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => onTabChange(item.id)}
                aria-current={isActive ? 'page' : undefined}
                className={`relative py-1 whitespace-nowrap shrink-0 transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-500 rounded ${
                  isActive
                    ? 'text-slate-100'
                    : 'text-slate-400 hover:text-slate-100'
                }`}
              >
                {item.label}
                {isActive && (
                  <span
                    aria-hidden="true"
                    className="absolute inset-x-0 -bottom-[9px] md:-bottom-[13px] h-[2px] bg-blue-500"
                  />
                )}
              </button>
            );
          })}
        </nav>

        {/* Zone 3: Single primary action */}
        <div className="order-2 md:order-3 shrink-0">
          <button
            type="button"
            onClick={onDownloadZip}
            disabled={isDownloadingZip}
            className="inline-flex items-center gap-2 rounded-lg bg-blue-600 px-3.5 py-2 text-xs sm:text-sm font-semibold text-white whitespace-nowrap shrink-0 transition-colors hover:bg-blue-500 disabled:opacity-60 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-400 focus-visible:ring-offset-2 focus-visible:ring-offset-[#070D19]"
          >
            <Download className="h-4 w-4 shrink-0" aria-hidden="true" />
            <span>{isDownloadingZip ? 'Packaging...' : 'Download Python ZIP'}</span>
          </button>
        </div>
      </div>
    </header>
  );
}
