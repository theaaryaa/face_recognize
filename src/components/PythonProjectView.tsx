import { useState } from 'react';
import { Check, Copy, Download, FileCode, Folder, FileText } from 'lucide-react';
import {
  PYTHON_PROJECT_DIRECTORIES,
  PYTHON_PROJECT_FILES,
  PythonProjectFile,
} from '../data/pythonProjectFiles';

interface PythonProjectViewProps {
  onDownloadZip: () => void;
  isDownloadingZip: boolean;
  onNotify: (message: string) => void;
}

export function PythonProjectView({
  onDownloadZip,
  isDownloadingZip,
  onNotify,
}: PythonProjectViewProps) {
  const [selectedPath, setSelectedPath] = useState<string>('main.py');
  const [copiedPath, setCopiedPath] = useState<string | null>(null);

  const activeFile: PythonProjectFile =
    PYTHON_PROJECT_FILES.find((f) => f.path === selectedPath) ?? PYTHON_PROJECT_FILES[0];

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(activeFile.content);
      setCopiedPath(activeFile.path);
      onNotify(`Copied ${activeFile.name} to clipboard.`);
      setTimeout(() => setCopiedPath(null), 1800);
    } catch {
      onNotify('Clipboard copy was blocked by the browser.');
    }
  };

  const handleDownloadSingle = () => {
    const blob = new Blob([activeFile.content], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = activeFile.name;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
    onNotify(`Downloaded ${activeFile.name}.`);
  };

  const lines = activeFile.content.split('\n');

  return (
    <section aria-labelledby="python-project-heading" className="space-y-6">
      <div className="flex flex-col gap-4 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <h1 id="python-project-heading" className="text-2xl font-bold tracking-tight text-slate-100">
            RealTimeAIFaceDetection Python Project
          </h1>
          <p className="mt-1 text-sm text-slate-400">
            Complete modular source code for Python, OpenCV, Ultralytics YOLO / YuNet / MediaPipe, CustomTkinter, and SQLite.
          </p>
        </div>

        <button
          type="button"
          onClick={onDownloadZip}
          disabled={isDownloadingZip}
          className="inline-flex items-center gap-2 rounded-lg bg-blue-600 px-4 py-2 text-sm font-semibold text-white whitespace-nowrap shrink-0 transition-colors hover:bg-blue-500 disabled:opacity-60"
        >
          <Download className="h-4 w-4" aria-hidden="true" />
          <span>{isDownloadingZip ? 'Packaging ZIP...' : 'Download Full Project (.zip)'}</span>
        </button>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12 items-start">
        {/* Left Project Tree */}
        <aside
          aria-label="Python project file tree"
          className="lg:col-span-3 rounded-xl border border-[#1E2D4A] bg-[#0E1729] p-4"
        >
          <p className="text-xs font-semibold text-slate-400 px-2 pb-2 border-b border-[#1E2D4A]">
            RealTimeAIFaceDetection/
          </p>

          <ul className="mt-2 space-y-1">
            {PYTHON_PROJECT_FILES.map((file) => {
              const isSelected = file.path === activeFile.path;
              const Icon = file.language === 'python' ? FileCode : FileText;
              return (
                <li key={file.path}>
                  <button
                    type="button"
                    onClick={() => setSelectedPath(file.path)}
                    aria-current={isSelected ? 'true' : undefined}
                    className={`flex w-full items-center gap-2.5 rounded-lg px-2.5 py-2 text-left text-sm transition-colors ${
                      isSelected
                        ? 'bg-blue-600/20 text-blue-300 font-semibold'
                        : 'text-slate-300 hover:bg-[#131F36] hover:text-white'
                    }`}
                  >
                    <Icon className="h-4 w-4 shrink-0 text-slate-400" aria-hidden="true" />
                    <span className="truncate font-mono text-xs">{file.name}</span>
                  </button>
                </li>
              );
            })}
          </ul>

          <div className="mt-4 pt-3 border-t border-[#1E2D4A]">
            <p className="px-2 pb-2 text-xs font-medium text-slate-500">Runtime Directories</p>
            <ul className="space-y-1">
              {PYTHON_PROJECT_DIRECTORIES.map((dir) => (
                <li
                  key={dir}
                  className="flex items-center gap-2.5 px-2.5 py-1.5 text-xs font-mono text-slate-400"
                >
                  <Folder className="h-3.5 w-3.5 shrink-0 text-slate-500" aria-hidden="true" />
                  <span>{dir}/</span>
                </li>
              ))}
            </ul>
          </div>
        </aside>

        {/* Right Code Viewer */}
        <div className="lg:col-span-9 rounded-xl border border-[#1E2D4A] bg-[#0E1729] overflow-hidden">
          <div className="flex flex-col gap-3 border-b border-[#1E2D4A] px-5 py-4 sm:flex-row sm:items-center sm:justify-between">
            <div className="min-w-0">
              <div className="flex items-center gap-2 text-sm text-slate-100">
                <span className="font-mono font-semibold">{activeFile.name}</span>
                <span className="text-slate-500" aria-hidden="true">·</span>
                <span className="font-mono text-xs text-slate-400 tabular-nums">
                  {lines.length} lines
                </span>
              </div>
              <p className="mt-0.5 text-xs text-slate-400">{activeFile.summary}</p>
            </div>

            <div className="flex items-center gap-2 shrink-0">
              <button
                type="button"
                onClick={handleCopy}
                className="inline-flex items-center gap-1.5 rounded-lg border border-[#1E2D4A] bg-[#09101F] px-3 py-1.5 text-xs font-medium text-slate-200 whitespace-nowrap hover:bg-[#16233D] transition-colors"
              >
                {copiedPath === activeFile.path ? (
                  <Check className="h-3.5 w-3.5 text-emerald-400" aria-hidden="true" />
                ) : (
                  <Copy className="h-3.5 w-3.5" aria-hidden="true" />
                )}
                <span>{copiedPath === activeFile.path ? 'Copied' : 'Copy Code'}</span>
              </button>
              <button
                type="button"
                onClick={handleDownloadSingle}
                className="inline-flex items-center gap-1.5 rounded-lg bg-blue-600 px-3 py-1.5 text-xs font-semibold text-white whitespace-nowrap hover:bg-blue-500 transition-colors"
              >
                <Download className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Download File</span>
              </button>
            </div>
          </div>

          <div className="max-h-[68vh] overflow-auto bg-[#060B14] p-4">
            <pre className="font-mono text-xs leading-6 text-slate-200">
              <code>
                {lines.map((line, idx) => (
                  <div key={idx} className="table-row">
                    <span className="table-cell select-none pr-4 text-right text-slate-600 tabular-nums w-10">
                      {idx + 1}
                    </span>
                    <span className="table-cell whitespace-pre">{line}</span>
                  </div>
                ))}
              </code>
            </pre>
          </div>
        </div>
      </div>
    </section>
  );
}
