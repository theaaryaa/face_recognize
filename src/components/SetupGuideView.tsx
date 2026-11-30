import { useState } from 'react';
import { Check, Copy, Download } from 'lucide-react';

interface SetupGuideViewProps {
  onDownloadZip: () => void;
  isDownloadingZip: boolean;
}

function CommandBlock({ code, label }: { code: string; label: string }) {
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(code);
      setCopied(true);
      setTimeout(() => setCopied(false), 1600);
    } catch {
      // Ignore clipboard permission errors
    }
  };

  return (
    <div className="rounded-lg border border-[#1E2D4A] bg-[#060B14] overflow-hidden">
      <div className="flex items-center justify-between border-b border-[#1E2D4A] px-3.5 py-2">
        <span className="text-xs text-slate-400">{label}</span>
        <button
          type="button"
          onClick={handleCopy}
          className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-300 hover:text-white"
        >
          {copied ? (
            <Check className="h-3.5 w-3.5 text-emerald-400" aria-hidden="true" />
          ) : (
            <Copy className="h-3.5 w-3.5" aria-hidden="true" />
          )}
          <span>{copied ? 'Copied' : 'Copy'}</span>
        </button>
      </div>
      <pre className="overflow-x-auto p-3.5 font-mono text-xs leading-6 text-slate-200">
        <code>{code}</code>
      </pre>
    </div>
  );
}

export function SetupGuideView({ onDownloadZip, isDownloadingZip }: SetupGuideViewProps) {
  return (
    <section aria-labelledby="setup-guide-heading" className="space-y-8">
      <div className="flex flex-col gap-4 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <h1 id="setup-guide-heading" className="text-2xl font-bold tracking-tight text-slate-100">
            Installation, Model Setup & Troubleshooting
          </h1>
          <p className="mt-1 text-sm text-slate-400">
            Step-by-step instructions to deploy and run the Python OpenCV + YOLO desktop application locally.
          </p>
        </div>

        <button
          type="button"
          onClick={onDownloadZip}
          disabled={isDownloadingZip}
          className="inline-flex items-center gap-2 rounded-lg bg-blue-600 px-4 py-2 text-sm font-semibold text-white whitespace-nowrap shrink-0 transition-colors hover:bg-blue-500 disabled:opacity-60"
        >
          <Download className="h-4 w-4" aria-hidden="true" />
          <span>{isDownloadingZip ? 'Packaging ZIP...' : 'Download Python ZIP'}</span>
        </button>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        {/* Step 1 & 2 */}
        <div className="rounded-xl border border-[#1E2D4A] bg-[#0E1729] p-6 space-y-5">
          <div>
            <h2 className="text-lg font-semibold text-slate-100">
              01. Environment & Dependency Setup
            </h2>
            <p className="mt-1 text-sm text-slate-400">
              Python 3.10 or 3.11 is recommended for OpenCV, Ultralytics YOLO, CustomTkinter, and optional MediaPipe.
            </p>
          </div>

          <CommandBlock
            label="Unzip & create virtual environment"
            code={`unzip RealTimeAIFaceDetection.zip
cd RealTimeAIFaceDetection
python -m venv venv

# Windows (PowerShell)
.\\venv\\Scripts\\Activate.ps1

# macOS / Linux
source venv/bin/activate`}
          />

          <CommandBlock
            label="Install Python packages"
            code={`pip install --upgrade pip
pip install -r requirements.txt`}
          />
        </div>

        {/* Step 3 & 4 */}
        <div className="rounded-xl border border-[#1E2D4A] bg-[#0E1729] p-6 space-y-5">
          <div>
            <h2 className="text-lg font-semibold text-slate-100">
              02. Pretrained Face Detection Model Setup
            </h2>
            <p className="mt-1 text-sm text-slate-400">
              Uses pretrained face detection weights exclusively—never face recognition or biometric identity models.
            </p>
          </div>

          <div className="space-y-3 text-sm text-slate-300 leading-relaxed">
            <p>
              <strong className="text-slate-100">Option A — YOLO Face (Primary):</strong> Place a
              pretrained YOLOv8 face detection checkpoint at{' '}
              <code className="font-mono text-xs text-emerald-400">models/yolov8n-face.pt</code>.
              When present, <code className="font-mono text-xs text-slate-200">detector.py</code>{' '}
              loads it automatically via Ultralytics.
            </p>
            <p>
              <strong className="text-slate-100">Option B — OpenCV YuNet ONNX (Automatic):</strong>{' '}
              If <code className="font-mono text-xs text-slate-200">yolov8n-face.pt</code> is not
              yet in <code className="font-mono text-xs text-slate-200">models/</code>, the app
              automatically downloads OpenCV&apos;s official{' '}
              <code className="font-mono text-xs text-emerald-400">
                face_detection_yunet_2023mar.onnx
              </code>{' '}
              on first startup.
            </p>
            <p>
              <strong className="text-slate-100">Option C — MediaPipe BlazeFace:</strong> Select{' '}
              <span className="text-slate-100">MediaPipe BlazeFace</span> directly in the dashboard
              dropdown for full-range CPU detection with facial keypoints.
            </p>
          </div>

          <CommandBlock
            label="Launch the desktop dashboard"
            code={`python main.py`}
          />
        </div>
      </div>

      {/* Architecture & Troubleshooting */}
      <div className="rounded-xl border border-[#1E2D4A] bg-[#0E1729] p-6">
        <h2 className="text-lg font-semibold text-slate-100">
          03. Common Camera & Runtime Troubleshooting
        </h2>
        <div className="mt-4 divide-y divide-[#1E2D4A]">
          {[
            {
              issue: 'Camera fails to open or shows black frames',
              resolution:
                'Close other apps holding the webcam (Zoom, Teams, browser tabs), confirm OS camera privacy permissions for Terminal/VS Code, and click Refresh Cameras to probe active indices.',
            },
            {
              issue: 'Low FPS on laptop CPU during multi-face detection',
              resolution:
                'Lower Inference Resolution Scale to 50% (Max FPS) in the right settings panel, or switch to OpenCV YuNet (ONNX) or MediaPipe BlazeFace which run 25–45 FPS on standard CPUs.',
            },
            {
              issue: 'Missing yolov8n-face.pt notice in header bar',
              resolution:
                'This is expected until you place a pretrained YOLO face weight file in models/yolov8n-face.pt. Detection still runs immediately using the built-in OpenCV YuNet fallback.',
            },
            {
              issue: 'ModuleNotFoundError: No module named _tkinter on Ubuntu/Debian',
              resolution:
                'Install system Tk bindings with sudo apt-get install python3-tk and re-run python main.py inside your virtual environment.',
            },
            {
              issue: 'AttributeError: module cv2 has no attribute FaceDetectorYN',
              resolution:
                'Upgrade OpenCV inside your virtual environment using pip install --upgrade opencv-python>=4.9.0.80.',
            },
          ].map((row) => (
            <div
              key={row.issue}
              className="grid grid-cols-1 gap-2 py-4 md:grid-cols-12 md:gap-6"
            >
              <p className="md:col-span-4 text-sm font-semibold text-slate-100">{row.issue}</p>
              <p className="md:col-span-8 text-sm text-slate-400 leading-relaxed">
                {row.resolution}
              </p>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
}
