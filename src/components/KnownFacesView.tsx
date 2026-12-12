import { ChangeEvent, FormEvent, useRef, useState } from 'react';
import {
  UserPlus,
  Upload,
  Trash2,
  FolderOpen,
  CheckCircle2,
  AlertCircle,
  Users,
  ArrowRight,
} from 'lucide-react';
import { faceDetectorService } from '../services/faceDetectorService';
import { KnownFaceRecord } from '../utils/faceRecognition';
import { formatTimestamp } from '../utils/history';

interface KnownFacesViewProps {
  knownFaces: KnownFaceRecord[];
  onAddKnownFace: (record: KnownFaceRecord) => void;
  onRemoveKnownFace: (id: string) => void;
  onClearAllKnownFaces: () => void;
  onOpenLiveDetector: () => void;
  onNotify: (message: string) => void;
}

export function KnownFacesView({
  knownFaces,
  onAddKnownFace,
  onRemoveKnownFace,
  onClearAllKnownFaces,
  onOpenLiveDetector,
  onNotify,
}: KnownFacesViewProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const [personName, setPersonName] = useState('');
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [isEnrolling, setIsEnrolling] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const uniquePeople = new Set(knownFaces.map((f) => f.name.trim().toLowerCase())).size;

  const handleFileChange = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setErrorMsg(null);
    setSelectedFile(file);

    // Pre-fill person name from filename if the input is currently empty (e.g., "Aarya.jpg" -> "Aarya")
    if (!personName.trim()) {
      const base = file.name.replace(/\.[^/.]+$/, '').replace(/[_-]+/g, ' ').trim();
      if (base) setPersonName(base);
    }

    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === 'string') {
        setPreviewUrl(reader.result);
      }
    };
    reader.readAsDataURL(file);
    e.target.value = '';
  };

  const handleEnrollSubmit = async (e: FormEvent) => {
    e.preventDefault();
    const cleanedName = personName.trim();
    if (!cleanedName) {
      setErrorMsg('Enter a name for this person before saving.');
      return;
    }
    if (!previewUrl) {
      setErrorMsg('Select a clear face photo to enroll.');
      return;
    }

    setErrorMsg(null);
    setIsEnrolling(true);

    try {
      const img = await new Promise<HTMLImageElement>((resolve, reject) => {
        const el = new Image();
        el.onload = () => resolve(el);
        el.onerror = () => reject(new Error('Could not decode the selected image file.'));
        el.src = previewUrl;
      });

      const result = await faceDetectorService.enrollFaceFromImage(img);
      const record: KnownFaceRecord = {
        id: `known-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
        name: cleanedName,
        thumbnailDataUrl: result.thumbnailDataUrl,
        descriptor: result.descriptor,
        addedAt: formatTimestamp(new Date()),
        sourceLabel: selectedFile?.name || 'Uploaded Photo',
      };

      onAddKnownFace(record);
      setPersonName('');
      setSelectedFile(null);
      setPreviewUrl(null);
      onNotify(`Enrolled "${cleanedName}" into Known Faces gallery.`);
    } catch (err) {
      setErrorMsg(
        err instanceof Error ? err.message : 'Unable to extract a face from the uploaded photo.'
      );
    } finally {
      setIsEnrolling(false);
    }
  };

  return (
    <section aria-labelledby="known-faces-heading" className="space-y-6">
      {/* Header */}
      <div className="flex flex-col gap-4 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <h1 id="known-faces-heading" className="text-2xl font-bold tracking-tight text-slate-100">
            Known Faces Gallery
          </h1>
          <p className="mt-1 text-sm text-slate-400">
            Add pictures with names to identify people in real time on the Live Detector. You can add multiple angles per person for higher accuracy.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <button
            type="button"
            onClick={onOpenLiveDetector}
            className="inline-flex items-center gap-2 rounded-lg bg-blue-600 px-4 py-2 text-sm font-semibold text-white whitespace-nowrap shrink-0 transition-colors hover:bg-blue-500"
          >
            <span>Test in Live Detector</span>
            <ArrowRight className="h-4 w-4" aria-hidden="true" />
          </button>
          {knownFaces.length > 0 && (
            <button
              type="button"
              onClick={onClearAllKnownFaces}
              className="inline-flex items-center gap-2 rounded-lg border border-[#1E2D4A] bg-[#0E1729] px-4 py-2 text-sm font-medium text-red-400 whitespace-nowrap shrink-0 transition-colors hover:bg-red-950/40"
            >
              <Trash2 className="h-4 w-4" aria-hidden="true" />
              <span>Clear All</span>
            </button>
          )}
        </div>
      </div>

      {/* Main 2-Column Layout: Enrollment Form Left + Enrolled People Grid Right */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12 items-start">
        {/* Left: Add Picture with Name Form */}
        <div className="lg:col-span-5 rounded-xl border border-[#1E2D4A] bg-[#0E1729] p-5 space-y-5">
          <div className="flex items-center gap-2.5">
            <UserPlus className="h-4 w-4 text-blue-400" aria-hidden="true" />
            <h2 className="text-sm font-semibold text-slate-100">Add Person Photo</h2>
          </div>

          <form onSubmit={handleEnrollSubmit} className="space-y-4">
            <div className="space-y-1.5">
              <label htmlFor="known-person-name" className="text-xs font-medium text-slate-300">
                Person Name
              </label>
              <input
                id="known-person-name"
                type="text"
                value={personName}
                onChange={(e) => setPersonName(e.target.value)}
                placeholder="e.g., Aarya, Alex, Dr. Patel"
                className="w-full rounded-lg border border-[#1E2D4A] bg-[#09101F] px-3.5 py-2 text-sm text-slate-100 placeholder:text-slate-500 focus:border-blue-500 focus:outline-none"
              />
            </div>

            <div className="space-y-2">
              <span className="text-xs font-medium text-slate-300 block">Reference Face Photo</span>
              <input
                ref={fileInputRef}
                type="file"
                accept="image/*"
                onChange={handleFileChange}
                className="hidden"
                aria-label="Choose photo for known person"
              />
              <div className="rounded-lg border border-dashed border-[#273B60] bg-[#070D19] p-4 text-center space-y-3">
                {previewUrl ? (
                  <div className="space-y-2.5">
                    <img
                      src={previewUrl}
                      alt="Selected face preview"
                      referrerPolicy="no-referrer"
                      className="mx-auto h-40 w-40 rounded-lg object-cover border border-[#1E2D4A]"
                    />
                    <p className="text-xs text-slate-400 truncate">
                      {selectedFile?.name || 'Photo ready'}
                    </p>
                  </div>
                ) : (
                  <div className="py-4 space-y-1.5">
                    <Upload className="mx-auto h-6 w-6 text-slate-500" aria-hidden="true" />
                    <p className="text-xs text-slate-300">
                      Upload a clear front-facing photo (JPG, PNG, or WEBP)
                    </p>
                    <p className="text-[11px] text-slate-500">
                      Processed locally in your browser — never uploaded to a server.
                    </p>
                  </div>
                )}
                <button
                  type="button"
                  onClick={() => fileInputRef.current?.click()}
                  className="inline-flex items-center gap-2 rounded-lg border border-[#1E2D4A] bg-[#0E1729] px-3.5 py-1.5 text-xs font-medium text-slate-200 hover:bg-[#16233D] transition-colors"
                >
                  <Upload className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>{previewUrl ? 'Choose Different Photo' : 'Select Picture'}</span>
                </button>
              </div>
            </div>

            {errorMsg && (
              <div className="flex items-start gap-2 rounded-lg border border-red-500/30 bg-red-950/30 px-3 py-2 text-xs text-red-300">
                <AlertCircle className="h-4 w-4 shrink-0 mt-0.5" aria-hidden="true" />
                <span>{errorMsg}</span>
              </div>
            )}

            <button
              type="submit"
              disabled={isEnrolling}
              className="w-full inline-flex items-center justify-center gap-2 rounded-lg bg-blue-600 px-4 py-2.5 text-sm font-semibold text-white transition-colors hover:bg-blue-500 disabled:opacity-50"
            >
              <CheckCircle2 className="h-4 w-4" aria-hidden="true" />
              <span>{isEnrolling ? 'Analyzing Face...' : 'Save Person to Gallery'}</span>
            </button>
          </form>

          {/* Python Desktop App Parity Info */}
          <div className="border-t border-[#1E2D4A] pt-4 space-y-1.5 text-xs text-slate-400 leading-relaxed">
            <div className="flex items-center gap-2 font-medium text-slate-300">
              <FolderOpen className="h-3.5 w-3.5 text-emerald-400" aria-hidden="true" />
              <span>Using in the Python Desktop App</span>
            </div>
            <p>
              Drop photos directly into <code className="text-sky-300">RealTimeAIFaceDetection/known_faces/</code> named like <code className="text-sky-300">Aarya.jpg</code> (or a folder <code className="text-sky-300">known_faces/Aarya/</code>), or click <strong>Add Known Face</strong> inside the desktop GUI.
            </p>
          </div>
        </div>

        {/* Right: Enrolled People Cards */}
        <div className="lg:col-span-7 rounded-xl border border-[#1E2D4A] bg-[#0E1729] p-5 space-y-4">
          <div className="flex items-center justify-between gap-4 border-b border-[#1E2D4A] pb-3.5">
            <div className="flex items-center gap-2.5">
              <Users className="h-4 w-4 text-emerald-400" aria-hidden="true" />
              <h2 className="text-sm font-semibold text-slate-100">
                Enrolled Faces ({knownFaces.length})
              </h2>
            </div>
            <span className="text-xs text-slate-400">
              {uniquePeople} unique {uniquePeople === 1 ? 'person' : 'people'}
            </span>
          </div>

          {knownFaces.length === 0 ? (
            <div className="py-12 text-center space-y-2">
              <p className="text-sm font-medium text-slate-300">No known faces enrolled yet.</p>
              <p className="text-xs text-slate-500 max-w-md mx-auto">
                Upload a picture with a name on the left, or click <strong>Save Detected Faces</strong> in the Live Detector to enroll any face directly from your webcam or sample scenes.
              </p>
            </div>
          ) : (
            <div
              data-testid="known-faces-grid"
              className="grid grid-cols-2 gap-4 sm:grid-cols-3 md:grid-cols-4"
            >
              {knownFaces.map((face) => (
                <div
                  key={face.id}
                  className="overflow-hidden rounded-lg border border-[#1E2D4A] bg-[#070D19] flex flex-col"
                >
                  <img
                    src={face.thumbnailDataUrl}
                    alt={face.name}
                    referrerPolicy="no-referrer"
                    className="aspect-square w-full object-cover"
                  />
                  <div className="p-2.5 space-y-1 flex-1 flex flex-col justify-between">
                    <div className="min-w-0">
                      <p className="text-sm font-semibold text-slate-100 truncate">{face.name}</p>
                      <p className="text-[11px] text-slate-500 truncate">{face.sourceLabel}</p>
                    </div>
                    <div className="flex items-center justify-between pt-1.5 border-t border-[#1E2D4A]/60">
                      <span className="font-mono text-[10px] text-emerald-400">
                        {face.descriptor.length}D ID
                      </span>
                      <button
                        type="button"
                        onClick={() => onRemoveKnownFace(face.id)}
                        aria-label={`Remove ${face.name}`}
                        className="text-slate-500 hover:text-red-400 transition-colors"
                      >
                        <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                      </button>
                    </div>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
